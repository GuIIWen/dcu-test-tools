#!/usr/bin/env python3
"""Whitelist-only redacted environment & 1Hz CPU telemetry collector (single-file, stdlib-only, Python 3.6+).

Can be copied directly onto bare-metal Linux hosts (including RHEL/CentOS 8 Python 3.6.8)
or into containers (Python 3.8-3.12+) with zero external imports:
  python3 collect_env.py --mode preflight --work-dir /work --out env_preflight.json
  python3 collect_env.py --mode in-window --work-dir /work --out env_runtime.json \
    --cpu-telemetry-out cpu_telemetry.csv --sample-cpu-sec 10

Strictly enforces field whitelisting: NEVER dumps os.environ, raw cmdlines, or raw docker inspect.
Supports --mock-root <dir> for deterministic offline testing.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

WHITELIST_THREAD_ENVS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TORCH_NUM_THREADS",
)

WHITELIST_PACKAGES = (
    "torch",
    "numpy",
    "ml_dtypes",
    "vllm",
    "sglang",
    "aiter",
    "flash_attn",
    "mooncake",
)


def _monotonic_ns() -> int:
    if hasattr(time, "monotonic_ns"):
        return int(time.monotonic_ns())
    return int(round(time.monotonic() * 1e9))


def _utc_now_rfc3339() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name("{0}.tmp.{1}.{2}".format(path.name, os.getpid(), threading.get_ident()))
    tmp_path.write_bytes(text.encode("utf-8"))
    os.replace(str(tmp_path), str(path))


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _hash_id(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _resolve_cgroup_dirs(root: Path) -> Dict[str, Path]:
    """Resolve cgroup v2 and v1 (cpu, cpuset, memory) directories via /proc/self/cgroup."""
    base = root / "sys" / "fs" / "cgroup"
    dirs: Dict[str, Path] = {
        "v2": base,
        "cpu": base / "cpu",
        "cpuset": base / "cpuset",
        "memory": base / "memory",
    }
    cg_self = _read_text(root / "proc" / "self" / "cgroup")
    if not cg_self:
        return dirs
    for line in cg_self.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hid, subsys, rel_path = parts[0], parts[1], parts[2].lstrip("/")
        if hid == "0" and subsys == "":
            cand = (base / rel_path) if rel_path else base
            if cand.is_dir():
                dirs["v2"] = cand
        else:
            for sub in subsys.split(","):
                if sub in ("cpu", "cpuset", "memory"):
                    for mount_name in (sub, subsys):
                        cand = (base / mount_name / rel_path) if rel_path else (base / mount_name)
                        if cand.is_dir():
                            dirs[sub] = cand
                            break
    return dirs


def _collect_cpu_env(root: Path, env_map: Dict[str, str]) -> Dict[str, Any]:
    cpuinfo = _read_text(root / "proc" / "cpuinfo") or ""
    cpu_model: Optional[str] = None
    logical_from_proc = 0
    for line in cpuinfo.splitlines():
        if line.startswith("processor"):
            logical_from_proc += 1
        elif cpu_model is None and line.lower().startswith("model name") and ":" in line:
            cpu_model = line.split(":", 1)[1].strip()

    logical_cpus = logical_from_proc if logical_from_proc > 0 else (os.cpu_count() or None)

    numa_online = _read_text(root / "sys" / "devices" / "system" / "node" / "online")
    numa_nodes: Optional[int] = None
    if numa_online:
        total = 0
        for part in numa_online.split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                if a.isdigit() and b.isdigit():
                    total += int(b) - int(a) + 1
            elif part.isdigit():
                total += 1
        numa_nodes = total if total > 0 else None

    gov_dir = root / "sys" / "devices" / "system" / "cpu"
    govs = set()
    if gov_dir.is_dir():
        for p in sorted(gov_dir.glob("cpu[0-9]*/cpufreq/scaling_governor")):
            val = _read_text(p)
            if val:
                govs.add(val)

    nb_raw = _read_text(root / "proc" / "sys" / "kernel" / "numa_balancing")
    numa_balancing = int(nb_raw) if nb_raw is not None and nb_raw.isdigit() else None

    # cgroup v2 or v1 cpu quota & cpuset via /proc/self/cgroup
    cg = _resolve_cgroup_dirs(root)
    cg_cpu_max = _read_text(cg["v2"] / "cpu.max") or _read_text(root / "sys" / "fs" / "cgroup" / "cpu.max")
    if cg_cpu_max is None:
        q = _read_text(cg["cpu"] / "cpu.cfs_quota_us") or _read_text(root / "sys" / "fs" / "cgroup" / "cpu" / "cpu.cfs_quota_us")
        p_us = _read_text(cg["cpu"] / "cpu.cfs_period_us") or _read_text(root / "sys" / "fs" / "cgroup" / "cpu" / "cpu.cfs_period_us")
        if q is not None and p_us is not None:
            cg_cpu_max = "{0} {1}".format("max" if q == "-1" else q, p_us)

    cpuset_eff = (
        _read_text(cg["v2"] / "cpuset.cpus.effective")
        or _read_text(root / "sys" / "fs" / "cgroup" / "cpuset.cpus.effective")
        or _read_text(cg["cpuset"] / "cpuset.cpus")
        or _read_text(root / "sys" / "fs" / "cgroup" / "cpuset" / "cpuset.cpus")
    )

    thread_env = {k: env_map.get(k) for k in WHITELIST_THREAD_ENVS}

    return {
        "cpu_model": cpu_model or platform.processor() or None,
        "logical_cpus": logical_cpus,
        "numa_nodes": numa_nodes,
        "scaling_governors": sorted(govs) if govs else None,
        "numa_balancing": numa_balancing,
        "cgroup_cpu_max": cg_cpu_max,
        "cpuset_cpus_effective": cpuset_eff,
        "thread_env_whitelist": thread_env,
    }


def _to_mib(val: float, line_lower: str) -> float:
    if "byte" in line_lower or val > 1_000_000_000.0:
        return val / (1024.0 * 1024.0)
    if "gib" in line_lower or "gb" in line_lower:
        return val * 1024.0
    return val


def _collect_memory_kfd(root: Path) -> Dict[str, Any]:
    kfd_raw = _read_text(root / "sys" / "kernel" / "debug" / "kfd" / "mem_limit")
    max_mib: Optional[float] = None
    used_mib: Optional[float] = None
    if kfd_raw:
        m_single = re.search(
            r"system\s+mem\s+used\s+([0-9]+(?:\.[0-9]+)?)\s+out\s+of\s+([0-9]+(?:\.[0-9]+)?)",
            kfd_raw,
            re.IGNORECASE,
        )
        if m_single:
            low_all = kfd_raw.lower()
            used_mib = _to_mib(float(m_single.group(1)), low_all)
            max_mib = _to_mib(float(m_single.group(2)), low_all)
        else:
            for line in kfd_raw.splitlines():
                low = line.lower()
                parts = [tok for tok in line.replace(":", " ").replace("=", " ").split() if tok]
                nums = []
                for tok in parts:
                    try:
                        nums.append(float(tok))
                    except ValueError:
                        pass
                if not nums:
                    continue
                if "system" in low and ("max" in low or "limit" in low):
                    max_mib = _to_mib(nums[0], low) if max_mib is None else max_mib
                elif "system" in low and ("used" in low or "alloc" in low):
                    used_mib = _to_mib(nums[0], low) if used_mib is None else used_mib

    avail_gib: Optional[float] = None
    if max_mib is not None:
        avail_mib = max(0.0, max_mib - (used_mib or 0.0))
        avail_gib = round(avail_mib / 1024.0, 2)

    cg = _resolve_cgroup_dirs(root)
    cg_mem = (
        _read_text(cg["v2"] / "memory.max")
        or _read_text(root / "sys" / "fs" / "cgroup" / "memory.max")
        or _read_text(cg["memory"] / "memory.limit_in_bytes")
        or _read_text(root / "sys" / "fs" / "cgroup" / "memory" / "memory.limit_in_bytes")
    )

    thp_enabled = _read_text(root / "sys" / "kernel" / "mm" / "transparent_hugepage" / "enabled")
    thp_defrag = _read_text(root / "sys" / "kernel" / "mm" / "transparent_hugepage" / "defrag")

    return {
        "kfd_max_system_mem_mib": max_mib,
        "kfd_used_system_mem_mib": used_mib,
        "kfd_available_gib": avail_gib,
        "cgroup_memory_max": cg_mem,
        "thp_enabled": thp_enabled,
        "thp_defrag": thp_defrag,
    }


def _disk_free_gib(path: Path) -> Optional[float]:
    try:
        usage = shutil.disk_usage(str(path))
        return round(usage.free / (1024.0 ** 3), 2)
    except OSError:
        return None


def _collect_disks(root: Path, work_dir: Optional[Path], mock_mode: bool) -> Dict[str, Optional[float]]:
    if mock_mode:
        mock_disks = _read_text(root / "mock_disks.json")
        if mock_disks:
            try:
                parsed = json.loads(mock_disks)
                return {
                    "root_free_gib": parsed.get("root_free_gib"),
                    "docker_root_free_gib": parsed.get("docker_root_free_gib"),
                    "work_free_gib": parsed.get("work_free_gib"),
                }
            except json.JSONDecodeError:
                pass
    root_path = Path("/") if os.name != "nt" else Path(os.path.abspath(os.sep))
    docker_path = Path("/var/lib/docker")
    if not docker_path.exists():
        docker_path = Path("/var/lib/containerd")
    eff_work = work_dir if work_dir is not None else Path.cwd()
    return {
        "root_free_gib": _disk_free_gib(root_path),
        "docker_root_free_gib": _disk_free_gib(docker_path) if docker_path.exists() else None,
        "work_free_gib": _disk_free_gib(eff_work) if eff_work.exists() else None,
    }


def _collect_interconnect(root: Path) -> List[Dict[str, Any]]:
    ib_dir = root / "sys" / "class" / "infiniband"
    out: List[Dict[str, Any]] = []
    if not ib_dir.is_dir():
        return out
    for hca_dir in sorted(ib_dir.iterdir()):
        if not hca_dir.is_dir():
            continue
        numa_raw = _read_text(hca_dir / "device" / "numa_node")
        numa = int(numa_raw) if numa_raw and numa_raw.lstrip("-").isdigit() else None
        ports_dir = hca_dir / "ports"
        port_dirs = sorted(p for p in ports_dir.iterdir() if p.is_dir()) if ports_dir.is_dir() else []
        for pdir in port_dirs:
            state = _read_text(pdir / "state")
            rate = _read_text(pdir / "rate")
            counters: Dict[str, Optional[int]] = {}
            for cname in ("port_xmit_data", "port_rcv_data", "port_xmit_discards", "port_rcv_errors"):
                raw = _read_text(pdir / "counters" / cname)
                counters[cname] = int(raw) if raw and raw.isdigit() else None
            out.append(
                {
                    "hca": hca_dir.name,
                    "port": pdir.name,
                    "numa_node": numa,
                    "port_state": state,
                    "rate": rate,
                    "counters": counters,
                }
            )
    return out


def _collect_packages(mock_mode: bool, root: Path) -> Dict[str, Optional[str]]:
    if mock_mode:
        mp = _read_text(root / "mock_packages.json")
        if mp:
            try:
                parsed = json.loads(mp)
                return {k: parsed.get(k) for k in WHITELIST_PACKAGES}
            except json.JSONDecodeError:
                pass
    versions: Dict[str, Optional[str]] = {}
    try:
        import importlib.metadata as importlib_metadata  # type: ignore
    except ImportError:
        importlib_metadata = None
    for pkg in WHITELIST_PACKAGES:
        ver: Optional[str] = None
        if importlib_metadata is not None:
            for candidate in (pkg, pkg.replace("_", "-")):
                try:
                    ver = importlib_metadata.version(candidate)
                    break
                except Exception:
                    continue
        versions[pkg] = ver
    return versions


def _run_cmd_text(argv: Sequence[str], timeout: float = 5.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            list(argv),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
    except Exception:
        pass
    return None


def parse_hy_rocm_smi_outputs(
    driver_out: Optional[str] = None,
    product_out: Optional[str] = None,
    vbios_out: Optional[str] = None,
    perf_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse real hy-smi / rocm-smi tabular outputs into normalized accelerator fields."""
    info: Dict[str, Any] = {
        "driver_version": None,
        "device_model": None,
        "device_count": None,
        "clock_policy": None,
        "vbios": None,
    }
    if driver_out:
        m = re.search(r"Driver\s+Version\s*:\s*([^\r\n]+)", driver_out, re.IGNORECASE)
        if m:
            info["driver_version"] = m.group(1).strip()

    if product_out:
        series_map: Dict[str, str] = {}
        for m in re.finditer(
            r"(?:HCU|GPU)\[(\d+)\]\s*:\s*Card\s+(?:Series|Model)\s*:\s*([^\r\n]+)",
            product_out,
            re.IGNORECASE,
        ):
            idx, val = m.group(1), m.group(2).strip()
            if idx not in series_map and val:
                series_map[idx] = val
        if series_map:
            info["device_count"] = len(series_map)
            uniq_models = sorted(set(series_map.values()))
            info["device_model"] = uniq_models[0] if len(uniq_models) == 1 else ",".join(uniq_models)

    if vbios_out:
        vbios_vals = sorted(
            {
                m.group(1).strip()
                for m in re.finditer(r"VBIOS\s+version\s*:\s*([^\r\n]+)", vbios_out, re.IGNORECASE)
                if m.group(1).strip()
            }
        )
        if vbios_vals:
            info["vbios"] = vbios_vals[0] if len(vbios_vals) == 1 else ",".join(vbios_vals)

    if perf_out:
        perf_vals = sorted(
            {
                m.group(1).strip().lower()
                for m in re.finditer(r"Performance\s+Level\s*:\s*([^\r\n]+)", perf_out, re.IGNORECASE)
                if m.group(1).strip()
            }
        )
        if perf_vals:
            info["clock_policy"] = perf_vals[0] if len(perf_vals) == 1 else ",".join(perf_vals)
            if info["device_count"] is None:
                idxs = {m.group(1) for m in re.finditer(r"(?:HCU|GPU)\[(\d+)\]", perf_out, re.IGNORECASE)}
                if idxs:
                    info["device_count"] = len(idxs)
    return info


def _collect_accelerator(
    mock_mode: bool, root: Path, probe_only: bool, clock_policy_override: Optional[str] = None
) -> Dict[str, Any]:
    if mock_mode:
        ma = _read_text(root / "mock_accelerator.json")
        if ma:
            try:
                res = json.loads(ma)
                if clock_policy_override is not None:
                    res["clock_policy"] = clock_policy_override
                return res
            except json.JSONDecodeError:
                pass
    info: Dict[str, Any] = {
        "driver_version": None,
        "device_model": None,
        "device_count": None,
        "clock_policy": clock_policy_override,
        "vbios": None,
    }
    if probe_only:
        return info

    for tool in ("hy-smi", "rocm-smi"):
        if shutil.which(tool):
            parsed = parse_hy_rocm_smi_outputs(
                driver_out=_run_cmd_text([tool, "--showdriverversion"]),
                product_out=_run_cmd_text([tool, "--showproductname"]),
                vbios_out=_run_cmd_text([tool, "--showvbios"]),
                perf_out=_run_cmd_text([tool, "--showperflevel"]),
            )
            for k, v in parsed.items():
                if v is not None:
                    info[k] = v
            if clock_policy_override is not None:
                info["clock_policy"] = clock_policy_override
            return info

    if shutil.which("nvidia-smi"):
        out = _run_cmd_text(
            ["nvidia-smi", "--query-gpu=driver_version,name,vbios_version,pstate", "--format=csv,noheader"]
        )
        if out:
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if lines:
                info["device_count"] = len(lines)
                drivers, models, vbios_set, pstates = set(), set(), set(), set()
                for ln in lines:
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 1 and parts[0]:
                        drivers.add(parts[0])
                    if len(parts) >= 2 and parts[1]:
                        models.add(parts[1])
                    if len(parts) >= 3 and parts[2]:
                        vbios_set.add(parts[2])
                    if len(parts) >= 4 and parts[3]:
                        pstates.add(parts[3])
                if drivers:
                    s_drv = sorted(drivers)
                    info["driver_version"] = s_drv[0] if len(s_drv) == 1 else ",".join(s_drv)
                if models:
                    s_mod = sorted(models)
                    info["device_model"] = s_mod[0] if len(s_mod) == 1 else ",".join(s_mod)
                if vbios_set:
                    s_vb = sorted(vbios_set)
                    info["vbios"] = s_vb[0] if len(s_vb) == 1 else ",".join(s_vb)
                if pstates and clock_policy_override is None:
                    s_ps = sorted(pstates)
                    info["clock_policy"] = s_ps[0] if len(s_ps) == 1 else ",".join(s_ps)
    return info


def _read_proc_stat_all(root: Path) -> Tuple[Optional[Tuple[int, ...]], Dict[str, Tuple[int, ...]]]:
    """Read aggregate 'cpu' and per-core 'cpuN' ticks from /proc/stat."""
    raw = _read_text(root / "proc" / "stat")
    if not raw:
        return None, {}
    agg: Optional[Tuple[int, ...]] = None
    cores: Dict[str, Tuple[int, ...]] = {}
    for line in raw.splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        label = parts[0]
        vals = []
        ok = True
        for p in parts[1:9]:
            try:
                vals.append(int(p))
            except ValueError:
                ok = False
                break
        if not ok or len(vals) < 4:
            continue
        while len(vals) < 8:
            vals.append(0)
        tup = tuple(vals)
        if label == "cpu":
            agg = tup
        elif label[3:].isdigit():
            cores[label] = tup
    return agg, cores


def _read_cgroup_throttled(root: Path) -> Optional[Tuple[int, int]]:
    cg = _resolve_cgroup_dirs(root)
    raw = (
        _read_text(cg["v2"] / "cpu.stat")
        or _read_text(root / "sys" / "fs" / "cgroup" / "cpu.stat")
        or _read_text(cg["cpu"] / "cpu.stat")
        or _read_text(root / "sys" / "fs" / "cgroup" / "cpu" / "cpu.stat")
    )
    if not raw:
        return None
    nr_periods = None
    nr_throttled = None
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            if parts[0] == "nr_periods":
                nr_periods = int(parts[1])
            elif parts[0] == "nr_throttled":
                nr_throttled = int(parts[1])
    if nr_periods is not None and nr_throttled is not None:
        return (nr_throttled, nr_periods)
    return None


def _read_process_thread_ticks(root: Path, pid: int) -> Dict[str, int]:
    """Read utime+stime ticks for every thread under /proc/<pid>/task/*/stat."""
    task_dir = root / "proc" / str(pid) / "task"
    out: Dict[str, int] = {}
    if not task_dir.is_dir():
        return out
    try:
        entries = list(task_dir.iterdir())
    except OSError:
        return out
    for tdir in entries:
        raw = _read_text(tdir / "stat")
        if not raw:
            continue
        rparen = raw.rfind(")")
        if rparen < 0:
            continue
        fields = raw[rparen + 2 :].split()
        # After '(comm) ', field index 11 is utime, 12 is stime (0-based from state=0)
        if len(fields) > 12:
            try:
                out[tdir.name] = int(fields[11]) + int(fields[12])
            except ValueError:
                continue
    return out


def _top_thread_cpu_pct(
    prev_ticks: Dict[str, int], cur_ticks: Dict[str, int], dt_s: float, clk_tck: float
) -> Optional[float]:
    if not prev_ticks or not cur_ticks or dt_s <= 0 or clk_tck <= 0:
        return None
    max_delta = 0
    found = False
    for tid, cur_v in cur_ticks.items():
        if tid in prev_ticks:
            d = max(0, cur_v - prev_ticks[tid])
            if d > max_delta or not found:
                max_delta = d
                found = True
    if not found:
        return None
    return round(100.0 * (max_delta / clk_tck) / dt_s, 3)


def sample_cpu_telemetry_csv(
    out_csv: Path,
    *,
    boot_id: str,
    root: Path,
    mock_mode: bool,
    duration_s: float = 1.0,
    interval_s: float = 1.0,
    client_pid: Optional[int] = None,
    server_pid: Optional[int] = None,
    stop_file: Optional[Path] = None,
    stop_flag: Optional[List[bool]] = None,
) -> int:
    """Sample 1Hz host /proc/stat (per-core + aggregate), cgroup cpu.stat, and optional client/server top-thread CPU."""
    cols = [
        "ts_ns",
        "boot_id",
        "host_busy_pct",
        "host_iowait_pct",
        "host_steal_pct",
        "max_core_busy_pct",
        "client_top_thread_cpu_pct",
        "server_top_thread_cpu_pct",
        "cgroup_throttled_ratio",
    ]
    rows: List[List[Any]] = []
    if mock_mode:
        mock_cpu = _read_text(root / "mock_cpu_telemetry.json")
        if mock_cpu:
            parsed = json.loads(mock_cpu)
            for item in parsed:
                rows.append(
                    [
                        int(item.get("ts_ns", _monotonic_ns())),
                        item.get("boot_id", boot_id),
                        item.get("host_busy_pct", 20.0),
                        item.get("host_iowait_pct", 0.2),
                        item.get("host_steal_pct", 0.0),
                        item.get("max_core_busy_pct", ""),
                        item.get("client_top_thread_cpu_pct", ""),
                        item.get("server_top_thread_cpu_pct", ""),
                        item.get("cgroup_throttled_ratio", 0.0),
                    ]
                )

    def _is_stopped() -> bool:
        return bool(stop_flag and stop_flag[0]) or (stop_file is not None and stop_file.exists())

    if not rows:
        clk_tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0
        prev_agg, prev_cores = _read_proc_stat_all(root)
        if prev_agg is None and (root / "proc" / "stat").exists():
            time.sleep(0.02)
            prev_agg, prev_cores = _read_proc_stat_all(root)
        prev_cg = _read_cgroup_throttled(root)
        prev_cli = _read_process_thread_ticks(root, client_pid) if client_pid else {}
        prev_srv = _read_process_thread_ticks(root, server_pid) if server_pid else {}
        prev_t = _monotonic_ns()
        if stop_file is not None:
            step_s = max(0.05, float(interval_s))
            deadline_ns: Optional[int] = None
        else:
            step_s = max(0.05, min(float(interval_s), float(duration_s) if duration_s > 0 else float(interval_s)))
            deadline_ns = prev_t + int(round(max(0.05, float(duration_s)) * 1e9))

        if prev_agg is not None:
            min_final_delta_s = min(0.05, step_s)
            while True:
                stopped = _is_stopped()
                if stopped and rows:
                    break
                wait_s = min_final_delta_s if stopped else step_s
                sleep_end_ns = _monotonic_ns() + int(round(wait_s * 1e9))
                while True:
                    now_ns = _monotonic_ns()
                    rem_s = (sleep_end_ns - now_ns) / 1e9
                    if rem_s <= 0:
                        break
                    if not stopped and _is_stopped():
                        stopped = True
                        if rows:
                            break
                        min_end_ns = prev_t + int(round(min_final_delta_s * 1e9))
                        if now_ns >= min_end_ns:
                            break
                        sleep_end_ns = min(sleep_end_ns, min_end_ns)
                        rem_s = (sleep_end_ns - now_ns) / 1e9
                    time.sleep(min(0.05, max(0.005, rem_s)))

                stopped_now = stopped or _is_stopped()
                cur_t = _monotonic_ns()
                dt_s = max(1e-6, (cur_t - prev_t) / 1e9)
                if stopped_now and rows and dt_s < 0.05:
                    break

                cur_agg, cur_cores = _read_proc_stat_all(root)
                cur_cg = _read_cgroup_throttled(root)
                cur_cli = _read_process_thread_ticks(root, client_pid) if client_pid else {}
                cur_srv = _read_process_thread_ticks(root, server_pid) if server_pid else {}
                if cur_agg is None:
                    if stopped_now or (deadline_ns is not None and cur_t >= deadline_ns):
                        break
                    continue

                deltas = [max(0, cur_agg[i] - prev_agg[i]) for i in range(8)]
                total = sum(deltas)
                if total > 0:
                    idle, iowait, steal = deltas[3], deltas[4], deltas[7]
                    busy = total - idle - iowait - steal
                    busy_pct = round(100.0 * busy / total, 3)
                    iowait_pct = round(100.0 * iowait / total, 3)
                    steal_pct = round(100.0 * steal / total, 3)
                else:
                    busy_pct, iowait_pct, steal_pct = 0.0, 0.0, 0.0

                max_core_pct: Any = ""
                core_busies: List[float] = []
                for cname, c_cur in cur_cores.items():
                    if cname in prev_cores:
                        cd = [max(0, c_cur[i] - prev_cores[cname][i]) for i in range(8)]
                        ctot = sum(cd)
                        if ctot > 0:
                            core_busies.append(100.0 * (ctot - cd[3] - cd[4] - cd[7]) / ctot)
                if core_busies:
                    max_core_pct = round(max(core_busies), 3)

                cli_pct = _top_thread_cpu_pct(prev_cli, cur_cli, dt_s, clk_tck)
                srv_pct = _top_thread_cpu_pct(prev_srv, cur_srv, dt_s, clk_tck)
                th_ratio: Any = ""
                if prev_cg is not None and cur_cg is not None:
                    dp = cur_cg[1] - prev_cg[1]
                    dt_th = cur_cg[0] - prev_cg[0]
                    th_ratio = round(dt_th / float(dp), 5) if dp > 0 else 0.0

                rows.append(
                    [
                        cur_t,
                        boot_id,
                        busy_pct,
                        iowait_pct,
                        steal_pct,
                        max_core_pct,
                        "" if cli_pct is None else cli_pct,
                        "" if srv_pct is None else srv_pct,
                        th_ratio,
                    ]
                )
                prev_agg, prev_cores, prev_cg, prev_cli, prev_srv, prev_t = (
                    cur_agg,
                    cur_cores,
                    cur_cg,
                    cur_cli,
                    cur_srv,
                    cur_t,
                )
                if stopped_now or (deadline_ns is not None and cur_t >= deadline_ns):
                    break

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_name("{0}.tmp.{1}".format(out_csv.name, os.getpid()))
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow(r)
    os.replace(str(tmp_csv), str(out_csv))
    return len(rows)


def collect_snapshot(
    *,
    mode: str = "preflight",
    work_dir: Optional[Path] = None,
    ipc_socket_path: Optional[str] = None,
    image_digest: Optional[str] = None,
    clock_policy: Optional[str] = None,
    check_bins: Sequence[str] = (),
    mock_root: Optional[Path] = None,
    probe_only: bool = False,
) -> Dict[str, Any]:
    """Collect a whitelist-only redacted environment snapshot."""
    if mode not in ("preflight", "in-window"):
        raise ValueError("mode must be 'preflight' or 'in-window', got {0!r}".format(mode))

    mock_mode = mock_root is not None
    root = mock_root.resolve() if mock_root is not None else Path("/")
    env_map = dict(os.environ)
    if mock_mode:
        mock_env = _read_text(root / "mock_env.json")
        if mock_env:
            try:
                env_map = json.loads(mock_env)
            except json.JSONDecodeError:
                env_map = {}

    boot_id = _read_text(root / "proc" / "sys" / "kernel" / "random" / "boot_id") or "unavailable"
    raw_host = _read_text(root / "etc" / "hostname") if mock_mode else socket.gethostname()
    host_hash = _hash_id(raw_host or "unknown-host")
    now_iso = _utc_now_rfc3339()
    mono_ns = _monotonic_ns()
    resolved_image_digest = (
        image_digest
        or (env_map.get("CONTAINER_IMAGE_DIGEST") if env_map.get("CONTAINER_IMAGE_DIGEST") else None)
        or (_read_text(root / "mock_image_digest.txt") if mock_mode else None)
    )

    bin_checks = {b: (shutil.which(b) is not None) for b in check_bins}
    if mock_mode:
        mb = _read_text(root / "mock_binaries.json")
        if mb:
            try:
                parsed_b = json.loads(mb)
                for b in check_bins:
                    bin_checks[b] = bool(parsed_b.get(b, False))
            except json.JSONDecodeError:
                pass

    return {
        "schema_version": 1,
        "mode": mode,
        "captured_at": now_iso,
        "host_fingerprint_hash": host_hash,
        "image_digest": resolved_image_digest,
        "clock_anchor": {
            "clock_domain_id": "{0}:{1}".format(host_hash, boot_id[:12]),
            "host_id": host_hash,
            "boot_id": boot_id,
            "monotonic_anchor_ns": mono_ns,
            "utc_anchor": now_iso,
            "clock_uncertainty_ns": 5_000_000,
        },
        "python_version": platform.python_version(),
        "accelerator": _collect_accelerator(mock_mode, root, probe_only, clock_policy_override=clock_policy),
        "packages": _collect_packages(mock_mode, root),
        "memory_kfd": _collect_memory_kfd(root),
        "disks": _collect_disks(root, work_dir, mock_mode),
        "cpu_env": _collect_cpu_env(root, env_map),
        "interconnect": _collect_interconnect(root),
        "binaries": bin_checks,
        "os_knobs": {
            "ipc_socket_path": ipc_socket_path,
            "ipc_socket_path_len": len(ipc_socket_path.encode("utf-8")) if ipc_socket_path is not None else None,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Whitelist-only redacted environment & 1Hz CPU telemetry collector (stdlib-only, Python 3.6+)."
    )
    parser.add_argument("--mode", choices=("preflight", "in-window"), default="preflight")
    parser.add_argument("--work-dir", type=Path, default=None, help="Target work directory for disk headroom")
    parser.add_argument("--ipc-path", default=None, help="Planned UNIX domain / ZMQ IPC socket path")
    parser.add_argument("--image-digest", default=None, help="Container image digest (optional explicit tag)")
    parser.add_argument("--clock-policy", default=None, help="Accelerator clock/perf policy label override")
    parser.add_argument("--check-bin", action="append", default=[], help="Required binary name to probe")
    parser.add_argument("--mock-root", type=Path, default=None, help="Mock /proc & /sys root for offline testing")
    parser.add_argument("--probe-only", action="store_true", help="Skip external SMI subprocess calls")
    parser.add_argument("--cpu-telemetry-out", type=Path, default=None, help="CSV path to sample host/process CPU & cgroup telemetry")
    parser.add_argument("--sample-cpu-sec", type=float, default=1.0, help="Duration in seconds for --cpu-telemetry-out sampling")
    parser.add_argument("--sample-interval-sec", type=float, default=1.0, help="Sampling interval in seconds (default 1.0)")
    parser.add_argument("--client-pid", type=int, default=None, help="Optional benchmark client PID for single-PID top-thread CPU tracking (/proc/<pid>/task/*)")
    parser.add_argument("--server-pid", type=int, default=None, help="Optional serving engine PID for single-PID top-thread CPU tracking (/proc/<pid>/task/*)")
    parser.add_argument("--stop-file", type=Path, default=None, help="Optional sentinel file path to stop continuous CPU sampling")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (stdout if omitted)")
    args = parser.parse_args(argv)

    stop_flag: List[bool] = [False]
    prev_handlers: Dict[int, Any] = {}

    def _handle_stop_sig(signum: int, frame: Any) -> None:
        stop_flag[0] = True

    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGTERM", "SIGINT"):
            sig_obj = getattr(signal, sig_name, None)
            if sig_obj is not None:
                try:
                    prev_handlers[int(sig_obj)] = signal.getsignal(sig_obj)
                    signal.signal(sig_obj, _handle_stop_sig)
                except (OSError, ValueError):
                    pass

    try:
        snap = collect_snapshot(
            mode=args.mode,
            work_dir=args.work_dir,
            ipc_socket_path=args.ipc_path,
            image_digest=args.image_digest,
            clock_policy=args.clock_policy,
            check_bins=args.check_bin,
            mock_root=args.mock_root,
            probe_only=args.probe_only,
        )
        text = json.dumps(snap, indent=2, ensure_ascii=False) + "\n"
        # Persist --out immediately BEFORE entering continuous CPU sampling so early termination never drops env_runtime.json
        if args.out is not None:
            _atomic_write_text(args.out, text)

        if args.cpu_telemetry_out is not None:
            mock_mode = args.mock_root is not None
            root = args.mock_root.resolve() if args.mock_root is not None else Path("/")
            refresh_stop = threading.Event()
            refresh_thread: Optional[threading.Thread] = None
            if args.stop_file is not None and args.out is not None:
                if args.probe_only or mock_mode:
                    init_wait = max(0.15, min(1.0, float(args.sample_interval_sec)))
                    max_wait = 5.0
                else:
                    # Exponential backoff on live hosts avoids hammering hy-smi/rocm-smi every 1s during long runs
                    init_wait = max(2.0, float(args.sample_interval_sec))
                    max_wait = 30.0

                def _env_refresh_worker() -> None:
                    cur_wait = init_wait
                    while not refresh_stop.wait(cur_wait):
                        if stop_flag[0] or args.stop_file.exists():
                            break
                        try:
                            fresh = collect_snapshot(
                                mode=args.mode,
                                work_dir=args.work_dir,
                                ipc_socket_path=args.ipc_path,
                                image_digest=args.image_digest,
                                clock_policy=args.clock_policy,
                                check_bins=args.check_bin,
                                mock_root=args.mock_root,
                                probe_only=args.probe_only,
                            )
                        except Exception:
                            cur_wait = min(max_wait, cur_wait * 2.0)
                            continue
                        if stop_flag[0] or args.stop_file.exists():
                            break
                        try:
                            _atomic_write_text(args.out, json.dumps(fresh, indent=2, ensure_ascii=False) + "\n")
                        except OSError:
                            pass
                        cur_wait = min(max_wait, cur_wait * 2.0)

                refresh_thread = threading.Thread(target=_env_refresh_worker, daemon=True)
                refresh_thread.start()

            try:
                sample_cpu_telemetry_csv(
                    args.cpu_telemetry_out,
                    boot_id=snap["clock_anchor"]["boot_id"],
                    root=root,
                    mock_mode=mock_mode,
                    duration_s=args.sample_cpu_sec,
                    interval_s=args.sample_interval_sec,
                    client_pid=args.client_pid,
                    server_pid=args.server_pid,
                    stop_file=args.stop_file,
                    stop_flag=stop_flag,
                )
            finally:
                refresh_stop.set()
                if refresh_thread is not None:
                    refresh_thread.join(timeout=3.0)

        if args.out is None:
            sys.stdout.write(text)
    finally:
        if threading.current_thread() is threading.main_thread():
            for sig_int, handler in prev_handlers.items():
                try:
                    signal.signal(sig_int, handler)
                except (OSError, ValueError):
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
