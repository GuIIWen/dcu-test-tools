#!/usr/bin/env python3
"""Multi-process pinned host memory allocation probe for DCU / ROCm / CUDA nodes.

Reproduces and isolates pinned-memory allocation failures (e.g., hipErrorOutOfMemory
or CUDA out of memory during large CPU-offloaded table initialization) by inspecting
host/container limits (RLIMIT_MEMLOCK, cgroup memory, TTM, KFD system memory) and
incrementally allocating pinned host tensors across concurrent worker processes.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import threading
import time
from typing import Any

DTYPE_BYTES: dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "uint8": 1,
}

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _read_text(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def parse_shape(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("shape must be a comma-separated list of positive integers")
    dims: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid dimension {part!r} in shape {raw!r}") from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(f"dimension must be > 0, got {val}")
        dims.append(val)
    return tuple(dims)


def parse_devices(raw: str | None, workers: int) -> list[int]:
    if raw is None:
        return list(range(workers))
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    devices: list[int] = []
    for part in parts:
        try:
            idx = int(part)
        except ValueError as exc:
            raise ValueError(f"invalid device index: {part!r}") from exc
        if idx < 0:
            raise ValueError(f"device index must be >= 0, got {idx}")
        devices.append(idx)
    if not devices:
        raise ValueError("--devices cannot be empty")
    if len(devices) != workers:
        raise ValueError(
            f"--devices specifies {len(devices)} device(s) ({devices}), "
            f"which does not match --workers={workers}"
        )
    return devices


def resolve_chunk_spec(
    shape: tuple[int, ...] | None,
    chunk_mb: float,
    dtype: str,
) -> tuple[tuple[int, ...], int]:
    elem_bytes = DTYPE_BYTES[dtype]
    if shape is not None:
        numel = math.prod(shape)
        return shape, numel * elem_bytes
    if chunk_mb <= 0:
        raise ValueError(f"--chunk-mb must be > 0, got {chunk_mb}")
    target_bytes = int(round(chunk_mb * MIB))
    numel = max(1, target_bytes // elem_bytes)
    return (numel,), numel * elem_bytes


def collect_sys_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "memlock": None,
        "meminfo": {},
        "cgroup": {},
        "ttm": {},
        "kfd": {},
        "driver_params": {},
    }

    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        info["memlock"] = {"soft": soft, "hard": hard}
    except (ImportError, AttributeError, OSError):
        info["memlock"] = None

    meminfo_text = _read_text("/proc/meminfo")
    if meminfo_text:
        wanted = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Mlocked")
        for line in meminfo_text.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            if key in wanted:
                info["meminfo"][key] = val.strip()

    for label, path in (
        ("v2_memory_max", "/sys/fs/cgroup/memory.max"),
        ("v2_memory_current", "/sys/fs/cgroup/memory.current"),
        ("v1_memory_limit", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ("v1_memory_usage", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        val = _read_text(path)
        if val is not None:
            info["cgroup"][label] = val

    for path in (
        "/sys/module/ttm/parameters/pages_limit",
        "/sys/module/ttm/parameters/page_pool_size",
    ):
        val = _read_text(path)
        if val is not None:
            info["ttm"][path] = val

    kfd_limit = _read_text("/sys/kernel/debug/kfd/mem_limit")
    if kfd_limit is not None:
        info["kfd"]["/sys/kernel/debug/kfd/mem_limit"] = kfd_limit.splitlines()

    for module_name in ("amdgpu", "hycu", "hydcu"):
        for param in ("no_system_mem_limit", "gttsize"):
            path = f"/sys/module/{module_name}/parameters/{param}"
            val = _read_text(path)
            if val is not None:
                info["driver_params"][path] = val

    return info


def print_sys_info(info: dict[str, Any]) -> None:
    mem = info.get("meminfo") or {}
    if mem:
        print(
            "[host] "
            f"MemTotal={mem.get('MemTotal')} "
            f"MemFree={mem.get('MemFree')} "
            f"MemAvailable={mem.get('MemAvailable')} "
            f"Cached={mem.get('Cached')} "
            f"Mlocked={mem.get('Mlocked')}",
            flush=True,
        )
    else:
        print(f"[host] platform={info['platform']} (/proc/meminfo unavailable)", flush=True)

    if info.get("memlock") is not None:
        ml = info["memlock"]
        print(f"[host] RLIMIT_MEMLOCK soft={ml['soft']} hard={ml['hard']}", flush=True)

    if info.get("cgroup"):
        cg = " ".join(f"{k}={v}" for k, v in info["cgroup"].items())
        print(f"[host] cgroup {cg}", flush=True)

    if info.get("ttm"):
        ttm = " ".join(f"{k}={v}" for k, v in info["ttm"].items())
        print(f"[host] TTM {ttm}", flush=True)

    if info.get("driver_params"):
        dp = " ".join(f"{k}={v}" for k, v in info["driver_params"].items())
        print(f"[host] driver {dp}", flush=True)

    kfd_lines = (info.get("kfd") or {}).get("/sys/kernel/debug/kfd/mem_limit")
    if kfd_lines:
        print("[host] KFD /sys/kernel/debug/kfd/mem_limit:", flush=True)
        for line in kfd_lines:
            print(f"       {line}", flush=True)


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> Any:
    mapping = {
        "bf16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "uint8": torch_mod.uint8,
    }
    return mapping[dtype_name]


def worker(
    rank: int,
    device_id: int,
    chunks: int,
    shape: tuple[int, ...],
    chunk_bytes: int,
    dtype_name: str,
    hold_seconds: float,
    log_interval: int,
    barrier: Any,
    result_queue: Any,
) -> None:
    record: dict[str, Any] = {
        "rank": rank,
        "device_id": device_id,
        "pid": os.getpid(),
        "allocated_chunks": 0,
        "target_chunks": chunks,
        "held_gib": 0.0,
        "ok": False,
        "stage": "init",
        "error": None,
    }

    try:
        import torch
    except ImportError as exc:
        record["error"] = f"ImportError: {exc}"
        print(f"[rank {rank}] PyTorch is required for GPU pinned-memory allocation: {exc}", flush=True)
        barrier.abort()
        result_queue.put(record)
        raise

    memlock_str = "n/a"
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        memlock_str = f"({soft}, {hard})"
    except (ImportError, AttributeError, OSError):
        pass

    if not torch.cuda.is_available():
        msg = "torch.cuda.is_available() is False (no visible GPU/DCU device)"
        record["error"] = msg
        print(f"[rank {rank}] FAILED: {msg}", flush=True)
        barrier.abort()
        result_queue.put(record)
        raise RuntimeError(msg)

    torch.cuda.set_device(device_id)
    free_b, total_b = torch.cuda.mem_get_info(device_id)
    device_name = torch.cuda.get_device_name(device_id)
    print(
        f"[rank {rank}] pid={os.getpid()} device=cuda:{device_id} ({device_name}) "
        f"memlock={memlock_str} vram_free={free_b / GIB:.2f}/{total_b / GIB:.2f} GiB",
        flush=True,
    )

    torch_dtype = _resolve_torch_dtype(torch, dtype_name)
    chunk_gib = chunk_bytes / GIB

    # Stage 1: tiny 4 KiB pinned allocation distinguishes 64 KiB memlock / broken driver
    # from aggregate host/KFD/TTM quota exhaustion.
    record["stage"] = "tiny_probe"
    try:
        tiny = torch.empty((2048,), dtype=torch.bfloat16, device="cpu", pin_memory=True)
        del tiny
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[rank {rank}] FAILED at 4 KiB tiny probe: {record['error']}", flush=True)
        barrier.abort()
        result_queue.put(record)
        raise

    # Stage 2: incremental allocation of target pinned chunks.
    record["stage"] = "bulk_alloc"
    bufs = []
    try:
        with torch.device(f"cuda:{device_id}"):
            for i in range(1, chunks + 1):
                tensor = torch.empty(shape, dtype=torch_dtype, device="cpu", pin_memory=True)
                bufs.append(tensor)
                record["allocated_chunks"] = i
                record["held_gib"] = round(i * chunk_gib, 4)
                if i % log_interval == 0 or i == chunks:
                    print(
                        f"[rank {rank}] allocated {i}/{chunks} ({i * chunk_gib:.2f} GiB)",
                        flush=True,
                    )
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        print(
            f"[rank {rank}] FAILED at chunk {len(bufs) + 1}/{chunks} "
            f"(already held ~{len(bufs) * chunk_gib:.2f} GiB): {record['error']}",
            flush=True,
        )
        barrier.abort()
        result_queue.put(record)
        raise

    # Stage 3: hold all pinned buffers simultaneously across workers.
    record["stage"] = "barrier"
    try:
        barrier.wait()
        if hold_seconds > 0:
            time.sleep(hold_seconds)
        record["ok"] = True
        record["stage"] = "done"
        print(
            f"[rank {rank}] ALL {chunks} chunks ({chunks * chunk_gib:.2f} GiB) held concurrently OK",
            flush=True,
        )
    except threading.BrokenBarrierError:
        record["error"] = "peer worker failed before barrier"
    finally:
        result_queue.put(record)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-process pinned host memory allocation probe for DCU / ROCm / CUDA."
    )
    parser.add_argument(
        "--workers",
        "--tp",
        dest="workers",
        type=int,
        default=4,
        help="Concurrent worker count (1=single-process cap probe, 4/8=TP launch simulation; default: 4)",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default=None,
        help="Comma-separated logical device IDs matching --workers (default: 0..workers-1)",
    )
    parser.add_argument(
        "--chunks",
        "--tables",
        dest="chunks",
        type=int,
        default=128,
        help="Number of pinned tensor chunks per worker (default: 128)",
    )
    parser.add_argument(
        "--chunk-mb",
        type=float,
        default=256.0,
        help="Size of each pinned tensor chunk in MiB when --shape is not set (default: 256.0)",
    )
    parser.add_argument(
        "--shape",
        type=parse_shape,
        default=None,
        help="Explicit comma-separated tensor shape per chunk, e.g. 1250028,128 (overrides --chunk-mb)",
    )
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_BYTES.keys()),
        default="bf16",
        help="Tensor dtype (default: bf16)",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=0.0,
        help="Seconds to hold all pinned chunks after all workers reach barrier (default: 0)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=32,
        help="Progress print interval in chunks (default: 32)",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Inspect host/container memory limits and print allocation plan without allocating GPU memory",
    )
    parser.add_argument(
        "--json",
        dest="emit_json",
        action="store_true",
        help="Emit structured JSON summary at the end",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.workers <= 0:
        parser.error("--workers must be >= 1")
    if args.chunks <= 0:
        parser.error("--chunks must be >= 1")
    if args.hold_seconds < 0:
        parser.error("--hold-seconds must be >= 0")
    if args.log_interval <= 0:
        parser.error("--log-interval must be >= 1")

    try:
        devices = parse_devices(args.devices, args.workers)
        shape, chunk_bytes = resolve_chunk_spec(args.shape, args.chunk_mb, args.dtype)
    except ValueError as exc:
        parser.error(str(exc))

    per_worker_gib = (chunk_bytes * args.chunks) / GIB
    total_gib = per_worker_gib * args.workers
    plan = {
        "workers": args.workers,
        "devices": devices,
        "chunks_per_worker": args.chunks,
        "shape": list(shape),
        "dtype": args.dtype,
        "chunk_mib": round(chunk_bytes / MIB, 4),
        "per_worker_gib": round(per_worker_gib, 4),
        "total_target_gib": round(total_gib, 4),
        "probe_only": args.probe_only,
    }

    sys_info = collect_sys_info()
    print_sys_info(sys_info)
    print(
        f"[plan] workers={args.workers} devices={devices} chunks={args.chunks} "
        f"shape={shape} dtype={args.dtype} "
        f"per_worker={per_worker_gib:.2f} GiB total={total_gib:.2f} GiB",
        flush=True,
    )

    if args.probe_only:
        if args.emit_json:
            print(json.dumps({"sys_info": sys_info, "plan": plan}, indent=2, ensure_ascii=False))
        return 0

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(args.workers)
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=worker,
            args=(
                rank,
                device_id,
                args.chunks,
                shape,
                chunk_bytes,
                args.dtype,
                args.hold_seconds,
                args.log_interval,
                barrier,
                result_queue,
            ),
        )
        for rank, device_id in enumerate(devices)
    ]

    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()

    records: list[dict[str, Any]] = []
    while not result_queue.empty():
        records.append(result_queue.get())
    records.sort(key=lambda item: item["rank"])

    exit_codes = [proc.exitcode for proc in procs]
    print(f"[main] exit_codes={exit_codes}", flush=True)

    if args.emit_json:
        summary = {
            "sys_info": sys_info,
            "plan": plan,
            "exit_codes": exit_codes,
            "workers": records,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    return 0 if all(code == 0 for code in exit_codes) else 1


if __name__ == "__main__":
    sys.exit(main())
