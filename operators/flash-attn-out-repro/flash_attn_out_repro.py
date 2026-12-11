#!/usr/bin/env python3
"""Reproduce and verify non-paged FlashAttention `out=` buffer write-back behavior.

Compares three execution routes on Hygon DCU (flash_attn / ROCm) or NVIDIA CUDA
(vLLM FlashAttention 2) against a deterministic CPU FP32 reference:
  1. wrapper_out: high-level `flash_attn_varlen_func(..., out=target)`
  2. native_none: low-level `varlen_fwd(..., out=None)` (simulates dropped `out`)
  3. native_out:  low-level `varlen_fwd(..., out=target)` (proves native write-back)

Typical usage:
  python flash_attn_out_repro.py dcu
  python flash_attn_out_repro.py cuda
  python flash_attn_out_repro.py dcu --seqlens 10,43 --heads 16 --head-dim 64
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from typing import Any


def parse_seqlens(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("seqlens must be a comma-separated list of positive integers")
    seqlens: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid sequence length {part!r}") from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(f"sequence length must be > 0, got {val}")
        seqlens.append(val)
    return seqlens


def normalize_backend(backend: str) -> str:
    alias_map = {
        "dcu": "dcu",
        "hcu": "dcu",
        "cuda": "cuda",
        "nv": "cuda",
    }
    return alias_map[backend]


def digest_bytes(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def digest_tensor(tensor: Any) -> str:
    """Compute SHA-256 over raw tensor bytes for cross-machine bit-level verification."""
    import torch

    data = tensor.cpu().contiguous().view(torch.uint8).flatten().tolist()
    return digest_bytes(bytes(data))


def build_deterministic_qkv(
    seqlens: list[int],
    heads: int,
    head_dim: int,
    dtype_name: str,
) -> Any:
    """Generate identical deterministic Q/K/V tensors on CPU across platforms."""
    import torch

    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    total_tokens = sum(seqlens)
    numel = total_tokens * 3 * heads * head_dim
    index = torch.arange(numel, dtype=torch.int64)
    packed = (((index * 17 + index // 7 * 11) % 97 - 48).float() / 64.0)
    return packed.to(dtype).reshape(total_tokens, 3, heads, head_dim)


def cpu_varlen_attention(
    q: Any,
    k: Any,
    v: Any,
    seqlens: list[int],
    softmax_scale: float,
    causal: bool = False,
) -> Any:
    """Compute exact per-sequence FP32 scaled dot-product attention on CPU."""
    import torch

    results = []
    offset = 0
    for seqlen in seqlens:
        start, end = offset, offset + seqlen
        offset = end
        q_part = q[start:end].transpose(0, 1).float()  # [H, S, D]
        k_part = k[start:end].transpose(0, 1).float()
        v_part = v[start:end].transpose(0, 1).float()
        logits = (q_part @ k_part.transpose(-1, -2)) * softmax_scale
        if causal and seqlen > 1:
            mask = torch.triu(
                torch.ones((seqlen, seqlen), dtype=torch.bool, device=logits.device),
                diagonal=1,
            )
            logits = logits.masked_fill(mask, float("-inf"))
        out_part = (logits.softmax(dim=-1) @ v_part).transpose(0, 1)  # [S, H, D]
        results.append(out_part)
    return torch.cat(results, dim=0)


def run_cpu_self_check(
    seqlens: list[int],
    heads: int,
    head_dim: int,
    dtype_name: str,
    softmax_scale: float,
    causal: bool,
) -> dict[str, Any]:
    """Verify deterministic input construction and CPU reference without a GPU."""
    import torch

    packed = build_deterministic_qkv(seqlens, heads, head_dim, dtype_name)
    q, k, v = packed.unbind(1)
    reference = cpu_varlen_attention(q, k, v, seqlens, softmax_scale, causal=causal)
    assert reference.shape == q.shape
    assert bool(torch.isfinite(reference).all())
    return {
        "mode": "cpu_self_check",
        "torch": str(torch.__version__),
        "seqlens": seqlens,
        "heads": heads,
        "head_dim": head_dim,
        "dtype": dtype_name,
        "causal": causal,
        "softmax_scale": softmax_scale,
        "input_sha256": digest_tensor(packed),
        "reference_head": reference.flatten()[:6].tolist(),
    }


def run_device_repro(
    backend: str,
    seqlens: list[int],
    heads: int,
    head_dim: int,
    dtype_name: str,
    softmax_scale: float,
    causal: bool,
    atol: float,
    fa_version: int,
    enforce_assert: bool,
) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False; run inside a DCU/ROCm or CUDA container.")

    norm_backend = normalize_backend(backend)
    if norm_backend == "dcu":
        from flash_attn import flash_attn_varlen_func
        from flash_attn.flash_attn_interface import flash_attn_cuda

        native = flash_attn_cuda.varlen_fwd
    else:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        native = torch.ops._vllm_fa2_C.varlen_fwd

    with torch.inference_mode():
        packed = build_deterministic_qkv(seqlens, heads, head_dim, dtype_name)
        reference = cpu_varlen_attention(*packed.unbind(1), seqlens, softmax_scale, causal=causal)

        q, k, v = packed.to("cuda").unbind(1)
        cu_list = [0]
        for s in seqlens:
            cu_list.append(cu_list[-1] + s)
        cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32)
        max_seqlen = max(seqlens)
        batch_size = len(seqlens)

        if norm_backend == "dcu":
            # Unit descale (1.0) keeps values unchanged while exercising the DCU pybind path.
            scale = torch.ones(1, device="cuda", dtype=torch.float32).expand(batch_size, heads)
            wrapper_options: dict[str, Any] = {
                "q_descale": scale,
                "k_descale": scale,
                "v_descale": scale,
            }
            native_tail: tuple[Any, ...] = (scale, scale, scale, None, None)
        else:
            wrapper_options = {"fa_version": fa_version}
            native_tail = (0, None)  # CUDA FA2: num_splits, rng_state

        report: dict[str, Any] = {
            "backend": norm_backend,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "seqlens": seqlens,
            "heads": heads,
            "head_dim": head_dim,
            "dtype": dtype_name,
            "causal": causal,
            "softmax_scale": softmax_scale,
            "input_sha256": digest_tensor(packed),
            "cases": {},
        }

        for route in ("wrapper_out", "native_none", "native_out"):
            # Pre-fill caller buffer with NaN to unambiguously detect whether in-place write occurred.
            target = torch.full_like(q, float("nan"))
            if route == "wrapper_out":
                result = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=max_seqlen,
                    max_seqlen_k=max_seqlen,
                    out=target,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    **wrapper_options,
                )
            else:
                out_arg = target if route == "native_out" else None
                result = native(
                    q,
                    k,
                    v,
                    out_arg,
                    cu,
                    cu,
                    None,
                    None,
                    None,
                    None,  # Optional block_table / alibi / seqused metadata omitted (non-paged).
                    max_seqlen,
                    max_seqlen,
                    0.0,
                    softmax_scale,
                    False,
                    causal,
                    -1,
                    -1,
                    0.0,
                    False,
                    *native_tail,
                )[0]

            written = int(target.isfinite().sum())
            aliases = result.data_ptr() == target.data_ptr()
            result_cpu = result.float().cpu()
            caller_out_head = [
                value if math.isfinite(value) else str(value)
                for value in target.flatten()[:6].float().cpu().tolist()
            ]
            error = float((result_cpu - reference).abs().max())
            report["cases"][route] = {
                "written": written,
                "total": target.numel(),
                "aliases_out": aliases,
                "caller_out_head": caller_out_head,
                "returned_head": result_cpu.flatten()[:6].tolist(),
                "max_abs_error_vs_cpu_fp32": error,
                "result_sha256": digest_tensor(result),
            }

            if enforce_assert:
                assert error < atol, json.dumps(report, indent=2)
                if route == "native_none":
                    assert written == 0 and not aliases, json.dumps(report, indent=2)
                elif route == "native_out":
                    assert written == target.numel() and aliases, json.dumps(report, indent=2)

        report["wrapper_drops_out"] = report["cases"]["wrapper_out"]["written"] == 0
        return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce non-paged FlashAttention `out=` write-back mismatch on DCU or CUDA."
    )
    parser.add_argument(
        "backend",
        nargs="?",
        choices=("dcu", "cuda", "hcu", "nv"),
        help="Target backend: dcu (alias: hcu) or cuda (alias: nv). Omit only with --cpu-self-check.",
    )
    parser.add_argument(
        "--seqlens",
        type=parse_seqlens,
        default=[1, 2],
        help="Comma-separated variable sequence lengths (default: 1,2)",
    )
    parser.add_argument("--heads", type=int, default=1, help="Number of attention heads (default: 1)")
    parser.add_argument("--head-dim", type=int, default=64, help="Head dimension (default: 64)")
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16"),
        default="bf16",
        help="Input tensor dtype (default: bf16)",
    )
    parser.add_argument(
        "--causal",
        action="store_true",
        help="Enable causal masking (default: False, matching bidirectional encoders such as BGE reranker)",
    )
    parser.add_argument(
        "--softmax-scale",
        type=float,
        default=None,
        help="Explicit softmax scale (default: 1 / sqrt(head_dim))",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=0.01,
        help="Max absolute error tolerance against CPU FP32 reference (default: 0.01)",
    )
    parser.add_argument(
        "--fa-version",
        type=int,
        default=2,
        help="FlashAttention version passed to CUDA wrapper (default: 2)",
    )
    parser.add_argument(
        "--no-assert",
        action="store_true",
        help="Print JSON report even if numeric or contract assertions fail",
    )
    parser.add_argument(
        "--cpu-self-check",
        action="store_true",
        help="Run deterministic input and CPU FP32 reference check only (no GPU required)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.heads <= 0:
        parser.error("--heads must be >= 1")
    if args.head_dim <= 0:
        parser.error("--head-dim must be >= 1")
    if args.atol <= 0:
        parser.error("--atol must be > 0")

    softmax_scale = (
        args.softmax_scale if args.softmax_scale is not None else 1.0 / math.sqrt(args.head_dim)
    )

    if args.cpu_self_check:
        report = run_cpu_self_check(
            seqlens=args.seqlens,
            heads=args.heads,
            head_dim=args.head_dim,
            dtype_name=args.dtype,
            softmax_scale=softmax_scale,
            causal=args.causal,
        )
        print(json.dumps(report, indent=2))
        return 0

    if not args.backend:
        parser.error("backend is required unless --cpu-self-check is set (choose from dcu, cuda, hcu, nv)")

    report = run_device_repro(
        backend=args.backend,
        seqlens=args.seqlens,
        heads=args.heads,
        head_dim=args.head_dim,
        dtype_name=args.dtype,
        softmax_scale=softmax_scale,
        causal=args.causal,
        atol=args.atol,
        fa_version=args.fa_version,
        enforce_assert=not args.no_assert,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
