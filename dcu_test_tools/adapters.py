"""Versioned official benchmark adapters converting vllm bench serve / sglang.bench_serving into raw_input.v1.

Honest physics guarantee:
  - Official `--save-result --save-detailed` (vLLM) and `--output-file ... --output-details` (SGLang)
    supply per-request lengths, ttfts, itls, errors, num_prompts, and duration, allowing exact
    recomputation of success_rate, E2E throughput, TTFT/TPOT/ITL percentiles, and failure accounting.
  - Unless periodic server /metrics counter samples are also provided, official JSON lacks a merged
    global monotonic timeline; therefore this adapter intentionally does NOT synthesize fake events.jsonl,
    so bench_audit honestly marks steady_20_80 = 'not_computable'.
  - Optional pre/post Prometheus /metrics text snapshots supply authoritative server-side prefix cache
    hit deltas and preemption counts for cold/warm cache verification.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .spec import SCHEMA_VERSION
from .validator import format_rfc3339_utc, parse_rfc3339

PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s+[-+0-9.eE]+)?\s*$")
VLLM_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$")
TZ_OFFSET_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _parse_tz_offset(tz_str: Optional[str]) -> Optional[timezone]:
    if not tz_str:
        return None
    s = tz_str.strip()
    if s.upper() in ("Z", "UTC"):
        return timezone.utc
    m = TZ_OFFSET_RE.match(s)
    if not m:
        raise ValueError(f"Invalid --date-tz offset {tz_str!r}; expected 'UTC', 'Z', or ±HH:MM (e.g. '+08:00')")
    sign = 1 if m.group(1) == "+" else -1
    hh, mm = int(m.group(2)), int(m.group(3))
    if hh > 23 or mm > 59:
        raise ValueError(f"Invalid --date-tz offset bounds: {tz_str!r}")
    return timezone(timedelta(hours=sign * hh, minutes=sign * mm))


def _parse_bench_start_utc(
    data: Mapping[str, Any],
    source_path: Path,
    duration_s: float,
    utc_start_override: Optional[str],
    date_tz: Optional[str] = None,
    utc_end_override: Optional[str] = None,
    min_start_utc: Optional[str] = None,
) -> datetime:
    """Resolve benchmark run start UTC timestamp honestly.

    Priority:
      1. Explicit --run-start (RFC3339 start timestamp)
      2. Explicit utc_end_override (from `dcu_tools.py run` completion wall-clock - duration_s,
         clamped >= min_start_utc so process startup overhead never shifts time_range into idle time)
      3. Explicit RFC3339 'date' field in bench JSON
      4. Official vllm 'YYYYMMDD-HHMMSS' naive local completion timestamp:
         interprets in --date-tz (or host local timezone) and subtracts duration_s!
      5. File mtime - duration_s in UTC.
    """
    if utc_start_override:
        return parse_rfc3339(utc_start_override).astimezone(timezone.utc)
    if utc_end_override:
        end_dt = parse_rfc3339(utc_end_override).astimezone(timezone.utc)
        est_start = end_dt - timedelta(seconds=duration_s)
        if min_start_utc:
            min_dt = parse_rfc3339(min_start_utc).astimezone(timezone.utc)
            return max(min_dt, est_start)
        return est_start
    raw_date = data.get("date")
    if isinstance(raw_date, str) and raw_date.strip():
        s = raw_date.strip()
        try:
            return parse_rfc3339(s).astimezone(timezone.utc)
        except ValueError:
            m = VLLM_DATE_RE.match(s)
            if m:
                naive_end = datetime(
                    int(m.group(1)),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                    int(m.group(5)),
                    int(m.group(6)),
                )
                explicit_tz = _parse_tz_offset(date_tz)
                if explicit_tz is not None:
                    end_utc = naive_end.replace(tzinfo=explicit_tz).astimezone(timezone.utc)
                else:
                    # Naive vllm date is recorded in host local timezone at benchmark completion
                    end_utc = naive_end.astimezone().astimezone(timezone.utc)
                return end_utc - timedelta(seconds=duration_s)
    try:
        mtime_utc = datetime.fromtimestamp(source_path.stat().st_mtime, tz=timezone.utc)
        return mtime_utc - timedelta(seconds=duration_s)
    except OSError:
        return datetime.now(timezone.utc) - timedelta(seconds=duration_s)


def parse_prometheus_counters(text: str) -> Dict[str, float]:
    """Sum numeric Prometheus metric lines by base metric name (and common label breakdowns)."""
    totals: Dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = PROM_LINE_RE.match(s)
        if not m:
            continue
        name, labels, raw_val = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + val
        if labels:
            totals[f"{name}{labels}"] = totals.get(f"{name}{labels}", 0.0) + val
    return totals


def compute_metrics_delta(before_text: str, after_text: str) -> Dict[str, float]:
    """Compute after - before counter deltas for key serving metrics."""
    b = parse_prometheus_counters(before_text)
    a = parse_prometheus_counters(after_text)
    keys = sorted(set(b.keys()) | set(a.keys()))
    deltas: Dict[str, float] = {}
    for k in keys:
        deltas[k] = a.get(k, 0.0) - b.get(k, 0.0)
    return deltas


def extract_server_cache_audit(deltas: Mapping[str, float]) -> Dict[str, Any]:
    """Extract prefix-cache hit & preemption deltas from Prometheus counter deltas."""
    cache_hit_keys = (
        "vllm:prefix_cache_hits_total",
        "vllm:gpu_prefix_cache_hits_total",
        "sglang:cached_tokens_total",
        "sglang:prefix_cache_hits_total",
    )
    preempt_keys = (
        "vllm:num_preemptions_total",
        "sglang:num_preemptions_total",
    )
    hits_found: Optional[float] = None
    hit_source: Optional[str] = None
    for k in cache_hit_keys:
        if k in deltas:
            hits_found = deltas[k]
            hit_source = k
            break

    preempts: Optional[float] = None
    for k in preempt_keys:
        if k in deltas:
            preempts = deltas[k]
            break

    return {
        "server_prefix_cache_hits_delta": hits_found,
        "server_prefix_cache_hits_metric": hit_source,
        "server_preemptions_delta": preempts,
    }


def _classify_error(err: Any) -> Optional[str]:
    if not err:
        return None
    s = str(err).strip()
    if not s:
        return None
    low = s.lower()
    if "timeout" in low or "timed out" in low:
        return "TimeoutError"
    if "disconnect" in low or "connection" in low:
        return "ConnectionError"
    if "400" in low or "500" in low or "503" in low:
        return "HTTPStatusError"
    return "RequestError"


def _looks_like_openai_jsonl_record(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    if "input_lens" in obj or "output_lens" in obj:
        return False
    marker_keys = (
        "usage",
        "prompt_tokens",
        "output_tokens",
        "ttft_ms",
        "e2e_ms",
        "latency_ms",
        "request_id",
        "submitted_at_ns",
        "completed_at_ns",
    )
    if any(k in obj for k in marker_keys):
        return True
    return "status" in obj and "duration" not in obj


def import_official_bench_serving(
    source_json_path: Path,
    out_raw_dir: Path,
    *,
    run_attempt_id: str,
    source_kind: str = "auto",
    metrics_before_path: Optional[Path] = None,
    metrics_after_path: Optional[Path] = None,
    periodic_gen_samples: Optional[Sequence[Mapping[str, Any]]] = None,
    baseline_cum_gen_tokens: Optional[int] = None,
    utc_start_override: Optional[str] = None,
    utc_end_override: Optional[str] = None,
    min_start_utc: Optional[str] = None,
    date_tz: Optional[str] = None,
    env_runtime_clock_anchor: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert vllm bench serve (--save-detailed) or sglang.bench_serving (--output-details) JSON into raw_input.v1.

    Writes:
      - submitted.jsonl
      - requests.jsonl
      - events.jsonl (ONLY when periodic_gen_samples with exact monotonic timestamps are supplied)
      - original_summary.json
      - server_metrics_delta.json (when before/after /metrics snapshots are supplied)
    """
    raw_text = source_json_path.read_text(encoding="utf-8-sig").strip()
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty benchmark file: {source_json_path}")

    # Auto-detect OpenAI-compatible per-request JSONL log (Adapter #2)
    if source_kind == "openai_jsonl":
        return import_openai_jsonl(
            source_json_path,
            out_raw_dir,
            run_attempt_id=run_attempt_id,
            metrics_before_path=metrics_before_path,
            metrics_after_path=metrics_after_path,
            utc_start_override=utc_start_override,
            utc_end_override=utc_end_override,
            min_start_utc=min_start_utc,
            env_runtime_clock_anchor=env_runtime_clock_anchor,
        )

    # Support single JSON object OR JSONL (scanning up to first 10 rows so error-only row 0 still detects openai_jsonl)
    if len(lines) == 1:
        data = json.loads(lines[0])
    else:
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            sample_objs = [json.loads(ln) for ln in lines[:10]]
            if (
                source_kind == "auto"
                and all(isinstance(o, Mapping) and "input_lens" not in o and "output_lens" not in o for o in sample_objs)
                and any(_looks_like_openai_jsonl_record(o) for o in sample_objs)
            ):
                return import_openai_jsonl(
                    source_json_path,
                    out_raw_dir,
                    run_attempt_id=run_attempt_id,
                    metrics_before_path=metrics_before_path,
                    metrics_after_path=metrics_after_path,
                    utc_start_override=utc_start_override,
                    utc_end_override=utc_end_override,
                    min_start_utc=min_start_utc,
                    env_runtime_clock_anchor=env_runtime_clock_anchor,
                )
            data = json.loads(lines[-1])
    if not isinstance(data, Mapping):
        raise ValueError(f"Official bench output must be a JSON object: {source_json_path}")
    if source_kind == "auto" and _looks_like_openai_jsonl_record(data):
        return import_openai_jsonl(
            source_json_path,
            out_raw_dir,
            run_attempt_id=run_attempt_id,
            metrics_before_path=metrics_before_path,
            metrics_after_path=metrics_after_path,
            utc_start_override=utc_start_override,
            utc_end_override=utc_end_override,
            min_start_utc=min_start_utc,
            env_runtime_clock_anchor=env_runtime_clock_anchor,
        )

    detected = source_kind
    if detected == "auto":
        backend = str(data.get("backend") or "").lower()
        if "sglang" in backend or "accept_length" in data or "meta_info" in data:
            detected = "sglang_bench_serving"
        else:
            detected = "vllm_bench_serve"

    input_lens = data.get("input_lens")
    output_lens = data.get("output_lens")
    ttfts = data.get("ttfts")
    itls = data.get("itls")
    errors = data.get("errors")
    if not isinstance(input_lens, list) or not isinstance(output_lens, list):
        raise ValueError(
            "Official bench JSON lacks detailed per-request arrays ('input_lens'/'output_lens'). "
            "Re-run with --save-result --save-detailed (vLLM) or --output-file ... --output-details (SGLang)."
        )

    n_rows = len(input_lens)
    if len(output_lens) != n_rows:
        raise ValueError(
            f"Official bench JSON length mismatch: len(input_lens)={n_rows} != len(output_lens)={len(output_lens)}"
        )
    num_prompts = int(data.get("num_prompts") or n_rows)
    if n_rows > num_prompts:
        raise ValueError(
            f"Official bench JSON contradictory counts: detailed rows ({n_rows}) > num_prompts ({num_prompts})"
        )
    duration_s = float(data.get("duration") or 0.0)
    if duration_s <= 0.0:
        raise ValueError(f"Official bench JSON must report positive 'duration', got {duration_s!r}")

    out_raw_dir.mkdir(parents=True, exist_ok=True)
    sub_rows: List[Dict[str, Any]] = []
    req_rows: List[Dict[str, Any]] = []

    start_dt = _parse_bench_start_utc(
        data,
        source_json_path,
        duration_s,
        utc_start_override,
        date_tz=date_tz,
        utc_end_override=utc_end_override,
        min_start_utc=min_start_utc,
    )
    utc_anchor = format_rfc3339_utc(start_dt)
    duration_ns = int(round(duration_s * 1e9))

    # Align monotonic base_ns with the host's in-window clock_anchor when available (never fakes pre-run validity)
    base_ns = 1_000_000_000
    anchor_host = "imported"
    anchor_boot = f"imported-{run_attempt_id}"
    if isinstance(env_runtime_clock_anchor, Mapping):
        e_mono = env_runtime_clock_anchor.get("monotonic_anchor_ns")
        e_utc = env_runtime_clock_anchor.get("utc_anchor")
        if isinstance(e_mono, int) and isinstance(e_utc, str):
            try:
                e_dt = parse_rfc3339(e_utc).astimezone(timezone.utc)
                offset_ns = int(round((e_dt - start_dt).total_seconds() * 1e9))
                aligned = e_mono - offset_ns
                if aligned >= 0:
                    base_ns = aligned
                    anchor_host = str(env_runtime_clock_anchor.get("host_id") or anchor_host)
                    anchor_boot = str(env_runtime_clock_anchor.get("boot_id") or anchor_boot)
            except ValueError:
                pass

    e2e_lats = data.get("e2e_latencies") if isinstance(data.get("e2e_latencies"), list) else None
    itls_format = "nested" if (isinstance(itls, list) and any(isinstance(x, list) for x in itls)) else "missing_or_flat"
    e2e_complete = (
        e2e_lats is not None
        and len(e2e_lats) >= n_rows
        and all(
            e2e_lats[i] is not None
            for i in range(n_rows)
            if _classify_error(errors[i] if isinstance(errors, list) and i < len(errors) else "") is None
        )
    )
    per_request_e2e_computable = (itls_format == "nested") or e2e_complete
    completed_output_total = 0

    for i in range(num_prompts):
        req_id = f"req-{i:06d}"
        sub_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_attempt_id": run_attempt_id,
                "request_id": req_id,
                "request_attempt_id": 1,
                "is_warmup": False,
                "planned_at_ns": base_ns,
                "dispatched_at_ns": base_ns,
                "dispatch_status": "dispatched",
            }
        )
        if i >= n_rows:
            # Missing terminal row in detailed array -> left absent in requests.jsonl so reconciliation catches it!
            continue

        err_val = errors[i] if isinstance(errors, list) and i < len(errors) else ""
        err_cls = _classify_error(err_val)
        in_tok = int(input_lens[i]) if input_lens[i] is not None else None
        out_tok = int(output_lens[i]) if output_lens[i] is not None else None
        ttft_s = float(ttfts[i]) if isinstance(ttfts, list) and i < len(ttfts) and ttfts[i] is not None else None
        raw_itl = itls[i] if isinstance(itls, list) and i < len(itls) else None
        itl_arr = raw_itl if isinstance(raw_itl, list) else None
        e2e_s_opt = float(e2e_lats[i]) if (e2e_lats is not None and i < len(e2e_lats) and e2e_lats[i] is not None) else None

        if err_cls is not None:
            status = "timeout" if err_cls == "TimeoutError" else "failed"
            ft_ns = None
            comp_ns = base_ns + max(1, int(round((e2e_s_opt or ttft_s or 0.0) * 1e9)))
        else:
            status = "completed"
            if isinstance(out_tok, int) and out_tok > 0:
                completed_output_total += out_tok
            if itl_arr is not None:
                ft_ns = base_ns + int(round((ttft_s or 0.0) * 1e9)) if ttft_s is not None else None
                decode_s = sum(float(x) for x in itl_arr)
                e2e_ns = max(1, int(round(((ttft_s or 0.0) + decode_s) * 1e9)))
                comp_ns = base_ns + e2e_ns
            elif e2e_s_opt is not None:
                ft_ns = base_ns + int(round((ttft_s or 0.0) * 1e9)) if ttft_s is not None else None
                comp_ns = base_ns + max(1, int(round(e2e_s_opt * 1e9)))
            else:
                # Preserve legitimate TTFT without fabricating fake per-request E2E or TPOT!
                ft_ns = base_ns + int(round(ttft_s * 1e9)) if ttft_s is not None else None
                comp_ns = base_ns + max(duration_ns, int(round((ttft_s or 0.0) * 1e9)) + 1)

        req_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_attempt_id": run_attempt_id,
                "request_id": req_id,
                "request_attempt_id": 1,
                "status": status,
                "clock": "monotonic",
                "time_unit": "ns",
                "submitted_at_ns": base_ns,
                "first_token_at_ns": ft_ns,
                "completed_at_ns": comp_ns,
                "prompt_tokens": in_tok,
                "output_tokens": out_tok,
                "cached_tokens": None,  # Official bench_serving does not report per-request cached_tokens
                "error_class": err_cls,
                "source_locator": f"{source_json_path.name}:index={i}",
            }
        )

    # Preserve authoritative wall-clock batch span from official duration in batch_span_override metadata
    # (never distorts per-request TTFT/TPOT while letting E2E throughput match true wall duration)
    original_summary = {
        "source_kind": detected,
        "source_file": source_json_path.name,
        "itls_format": itls_format,
        "per_request_e2e_computable": per_request_e2e_computable,
        "num_prompts": num_prompts,
        "completed": data.get("completed"),
        "duration_s": duration_s,
        "wall_span_ns": duration_ns,
        "request_throughput": data.get("request_throughput"),
        "output_token_throughput": data.get("output_throughput", data.get("output_token_throughput")),
        "total_token_throughput": data.get("total_token_throughput"),
        "p50_ttft_ms": data.get("median_ttft_ms", data.get("p50_ttft_ms")),
        "p50_tpot_ms": data.get("median_tpot_ms", data.get("p50_tpot_ms")),
        "window_rule": "full",
    }

    (out_raw_dir / "submitted.jsonl").write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sub_rows)).encode("utf-8")
    )
    (out_raw_dir / "requests.jsonl").write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in req_rows)).encode("utf-8")
    )
    (out_raw_dir / "original_summary.json").write_bytes(
        (json.dumps(original_summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )

    events_written = False
    if periodic_gen_samples:
        evt_rows: List[Dict[str, Any]] = []
        # Resolve cumulative counter start offset (handles live Prometheus counters starting > 0)
        if baseline_cum_gen_tokens is not None:
            prev_gen: int = int(baseline_cum_gen_tokens)
        elif (
            len(periodic_gen_samples) >= 2
            and (
                bool(periodic_gen_samples[0].get("is_baseline"))
                or (
                    int(periodic_gen_samples[-1]["cum_gen_tokens"]) - int(periodic_gen_samples[0]["cum_gen_tokens"])
                    == completed_output_total
                )
            )
        ):
            prev_gen = int(periodic_gen_samples[0]["cum_gen_tokens"])
        else:
            prev_gen = 0
        for idx, sample in enumerate(periodic_gen_samples):
            ts_ns = int(sample["ts_ns"])
            cum_gen = int(sample["cum_gen_tokens"])
            delta = cum_gen - prev_gen
            if delta < 0:
                raise ValueError(f"Periodic generation counter decreased at sample {idx}: {cum_gen} < {prev_gen}")
            prev_gen = cum_gen
            evt_rows.append(
                {
                    "run_attempt_id": run_attempt_id,
                    "request_id": "__batch_counter__",
                    "request_attempt_id": 1,
                    "event_seq": idx,
                    "ts_ns": ts_ns,
                    "delta_tokens": delta,
                    "granularity": "periodic_counter",
                }
            )
        (out_raw_dir / "events.jsonl").write_bytes(
            ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in evt_rows)).encode("utf-8")
        )
        events_written = True

    cache_audit: Optional[Dict[str, Any]] = None
    if metrics_before_path is not None and metrics_after_path is not None:
        deltas = compute_metrics_delta(
            metrics_before_path.read_text(encoding="utf-8", errors="replace"),
            metrics_after_path.read_text(encoding="utf-8", errors="replace"),
        )
        cache_audit = extract_server_cache_audit(deltas)
        (out_raw_dir / "server_metrics_delta.json").write_bytes(
            (json.dumps({"deltas": deltas, "cache_audit": cache_audit}, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        )

    clock_anchor = {
        "clock_domain_id": f"{anchor_host}:{anchor_boot[:12]}",
        "host_id": anchor_host,
        "boot_id": anchor_boot,
        "monotonic_anchor_ns": base_ns,
        "utc_anchor": utc_anchor,
        "clock_uncertainty_ns": 1_000_000_000,
    }

    return {
        "source_kind": detected,
        "submitted_count": len(sub_rows),
        "request_rows": len(req_rows),
        "events_written": events_written,
        "server_cache_audit": cache_audit,
        "duration_s": duration_s,
        "clock_anchor": clock_anchor,
    }


def import_openai_jsonl(
    source_jsonl_path: Path,
    out_raw_dir: Path,
    *,
    run_attempt_id: str,
    metrics_before_path: Optional[Path] = None,
    metrics_after_path: Optional[Path] = None,
    utc_start_override: Optional[str] = None,
    utc_end_override: Optional[str] = None,
    min_start_utc: Optional[str] = None,
    env_runtime_clock_anchor: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Adapter #2: Convert generic OpenAI-compatible per-request JSONL logs into raw_input.v1.

    Supports rows containing either flat fields (prompt_tokens, output_tokens, cached_tokens, ttft_ms, e2e_ms)
    or nested OpenAI 'usage' objects (usage.prompt_tokens, usage.completion_tokens,
    usage.prompt_tokens_details.cached_tokens).
    Refuses to fabricate latency when completed rows omit both e2e_ms/latency_ms and monotonic timestamps.
    """
    raw_lines = [ln.strip() for ln in source_jsonl_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"Empty OpenAI JSONL file: {source_jsonl_path}")
    records = [json.loads(ln) for ln in raw_lines]
    if not all(isinstance(r, Mapping) for r in records):
        raise ValueError(f"Every line in {source_jsonl_path} must be a JSON object")

    # First pass: validate timing and extract normalized fields before deriving wall span & clock anchor
    parsed: List[Dict[str, Any]] = []
    explicit_modes = set()

    for idx, rec in enumerate(records):
        req_id = str(rec.get("request_id") or rec.get("id") or f"req-{idx:06d}")
        req_att = int(rec.get("request_attempt_id") or 1)
        is_warmup = bool(rec.get("is_warmup", False))

        usage = rec.get("usage") if isinstance(rec.get("usage"), Mapping) else {}
        pt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), Mapping) else {}

        in_tok = rec.get("prompt_tokens") if rec.get("prompt_tokens") is not None else usage.get("prompt_tokens")
        out_tok = rec.get("output_tokens") if rec.get("output_tokens") is not None else usage.get("completion_tokens")

        top_cached = rec.get("cached_tokens")
        nested_cached = pt_details.get("cached_tokens")
        if top_cached is not None and nested_cached is not None:
            if (
                not isinstance(top_cached, bool)
                and isinstance(top_cached, int)
                and top_cached >= 0
                and not isinstance(nested_cached, bool)
                and isinstance(nested_cached, int)
                and nested_cached >= 0
            ):
                cached_tok = max(top_cached, nested_cached)
            else:
                cached_tok = top_cached
        elif top_cached is not None:
            cached_tok = top_cached
        else:
            cached_tok = nested_cached

        err_cls = _classify_error(rec.get("error") or rec.get("error_class"))
        raw_status = str(rec.get("status") or ("failed" if err_cls else "completed")).lower()
        if raw_status not in ("completed", "failed", "timeout", "aborted"):
            raw_status = "timeout" if err_cls == "TimeoutError" else ("failed" if err_cls else "completed")

        raw_sub = rec.get("submitted_at_ns")
        raw_comp = rec.get("completed_at_ns")
        has_explicit_ns = (
            not isinstance(raw_sub, bool)
            and isinstance(raw_sub, int)
            and not isinstance(raw_comp, bool)
            and isinstance(raw_comp, int)
        )
        explicit_modes.add(has_explicit_ns)
        if len(explicit_modes) > 1:
            raise ValueError(
                f"OpenAI JSONL file {source_jsonl_path.name} mixes explicit monotonic timestamps and relative ms offsets."
            )

        if has_explicit_ns:
            s_val = int(raw_sub)
            c_val = int(raw_comp)
            raw_ft = rec.get("first_token_at_ns")
            ft_val: Optional[int] = (
                int(raw_ft) if (not isinstance(raw_ft, bool) and isinstance(raw_ft, int)) else None
            )
            if raw_status == "completed":
                if c_val <= s_val:
                    raise ValueError(
                        f"OpenAI JSONL line {idx + 1} has non-positive monotonic duration ({s_val} -> {c_val})"
                    )
                if ft_val is not None and (ft_val < s_val or ft_val > c_val):
                    raise ValueError(
                        f"OpenAI JSONL line {idx + 1} has out-of-range first_token_at_ns={ft_val} outside [{s_val}, {c_val}]"
                    )
        else:
            offset_ms = float(rec.get("start_offset_ms") or 0.0)
            s_val = int(round(offset_ms * 1e6))
            e2e_ms = rec.get("e2e_ms") if rec.get("e2e_ms") is not None else rec.get("latency_ms")
            ttft_ms = rec.get("ttft_ms")
            if raw_status == "completed":
                if e2e_ms is None:
                    raise ValueError(
                        f"OpenAI JSONL line {idx + 1} (status='completed') is missing timing fields "
                        "('e2e_ms'/'latency_ms' or 'submitted_at_ns'+'completed_at_ns'); refusing to fabricate latency."
                    )
                e2e_f = float(e2e_ms)
                if e2e_f <= 0.0:
                    raise ValueError(f"OpenAI JSONL line {idx + 1} has non-positive e2e_ms={e2e_f!r}")
                if ttft_ms is not None:
                    ttft_f = float(ttft_ms)
                    if ttft_f < 0.0 or ttft_f > e2e_f + 1e-6:
                        raise ValueError(
                            f"OpenAI JSONL line {idx + 1} has impossible timing: ttft_ms={ttft_f} > e2e_ms={e2e_f}"
                        )
                    ft_val = s_val + int(round(ttft_f * 1e6))
                else:
                    ft_val = None
                c_val = s_val + max(1, int(round(e2e_f * 1e6)))
            else:
                ft_val = s_val + int(round(float(ttft_ms) * 1e6)) if ttft_ms is not None else None
                if e2e_ms is not None:
                    c_val = s_val + max(1, int(round(float(e2e_ms) * 1e6)))
                elif ft_val is not None:
                    c_val = max(s_val + 1, ft_val)
                else:
                    c_val = s_val + 1_000_000

        parsed.append(
            {
                "idx": idx,
                "req_id": req_id,
                "req_att": req_att,
                "is_warmup": is_warmup,
                "status": raw_status,
                "s_val": s_val,
                "ft_val": ft_val,
                "c_val": c_val,
                "in_tok": int(in_tok) if in_tok is not None else None,
                "out_tok": int(out_tok) if out_tok is not None else None,
                "cached_tok": int(cached_tok) if cached_tok is not None and not isinstance(cached_tok, bool) else None,
                "err_cls": err_cls,
            }
        )

    use_explicit_ns = next(iter(explicit_modes))
    min_s_val = min(p["s_val"] for p in parsed)
    max_c_val = max(p["c_val"] for p in parsed)
    wall_span_ns = max(1, max_c_val - min_s_val)
    duration_s = round(wall_span_ns / 1e9, 6)

    # Resolve run start UTC honestly (prefer same-boot clock_anchor for explicit ns, else mtime - duration_s)
    if utc_start_override:
        start_dt = parse_rfc3339(utc_start_override).astimezone(timezone.utc)
    elif utc_end_override:
        end_dt = parse_rfc3339(utc_end_override).astimezone(timezone.utc)
        est = end_dt - timedelta(seconds=duration_s)
        start_dt = max(parse_rfc3339(min_start_utc).astimezone(timezone.utc), est) if min_start_utc else est
    else:
        start_dt = None  # type: ignore[assignment]
        if use_explicit_ns and isinstance(env_runtime_clock_anchor, Mapping):
            e_mono_opt = env_runtime_clock_anchor.get("monotonic_anchor_ns")
            e_utc_opt = env_runtime_clock_anchor.get("utc_anchor")
            if isinstance(e_mono_opt, int) and isinstance(e_utc_opt, str) and abs(e_mono_opt - min_s_val) <= 86_400_000_000_000:
                try:
                    e_dt_opt = parse_rfc3339(e_utc_opt).astimezone(timezone.utc)
                    start_dt = e_dt_opt - timedelta(seconds=(e_mono_opt - min_s_val) / 1e9)
                except ValueError:
                    start_dt = None  # type: ignore[assignment]
        if start_dt is None:
            mtime_utc = datetime.fromtimestamp(source_jsonl_path.stat().st_mtime, tz=timezone.utc)
            start_dt = mtime_utc - timedelta(seconds=duration_s)

    first_sub_ns = min_s_val if use_explicit_ns else 1_000_000_000
    anchor_host = "imported"
    anchor_boot = f"imported-{run_attempt_id}"
    if isinstance(env_runtime_clock_anchor, Mapping):
        e_mono = env_runtime_clock_anchor.get("monotonic_anchor_ns")
        e_utc = env_runtime_clock_anchor.get("utc_anchor")
        if isinstance(e_mono, int) and isinstance(e_utc, str):
            try:
                e_dt = parse_rfc3339(e_utc).astimezone(timezone.utc)
                if not use_explicit_ns:
                    aligned = e_mono - int(round((e_dt - start_dt).total_seconds() * 1e9))
                    if aligned >= 0:
                        first_sub_ns = aligned
                        anchor_host = str(env_runtime_clock_anchor.get("host_id") or anchor_host)
                        anchor_boot = str(env_runtime_clock_anchor.get("boot_id") or anchor_boot)
                else:
                    anchor_host = str(env_runtime_clock_anchor.get("host_id") or anchor_host)
                    anchor_boot = str(env_runtime_clock_anchor.get("boot_id") or anchor_boot)
            except ValueError:
                pass

    out_raw_dir.mkdir(parents=True, exist_ok=True)
    sub_rows: List[Dict[str, Any]] = []
    req_rows: List[Dict[str, Any]] = []

    for p in parsed:
        if use_explicit_ns:
            s_ns, ft_ns, c_ns = p["s_val"], p["ft_val"], p["c_val"]
        else:
            s_ns = first_sub_ns + (p["s_val"] - min_s_val)
            ft_ns = first_sub_ns + (p["ft_val"] - min_s_val) if p["ft_val"] is not None else None
            c_ns = first_sub_ns + (p["c_val"] - min_s_val)

        sub_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_attempt_id": run_attempt_id,
                "request_id": p["req_id"],
                "request_attempt_id": p["req_att"],
                "is_warmup": p["is_warmup"],
                "planned_at_ns": s_ns,
                "dispatched_at_ns": s_ns,
                "dispatch_status": "dispatched",
            }
        )
        req_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_attempt_id": run_attempt_id,
                "request_id": p["req_id"],
                "request_attempt_id": p["req_att"],
                "status": p["status"],
                "clock": "monotonic",
                "time_unit": "ns",
                "submitted_at_ns": s_ns,
                "first_token_at_ns": ft_ns,
                "completed_at_ns": c_ns,
                "prompt_tokens": p["in_tok"],
                "output_tokens": p["out_tok"],
                "cached_tokens": p["cached_tok"],
                "error_class": p["err_cls"],
                "source_locator": f"{source_jsonl_path.name}:{p['idx'] + 1}",
            }
        )

    (out_raw_dir / "submitted.jsonl").write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sub_rows)).encode("utf-8")
    )
    (out_raw_dir / "requests.jsonl").write_bytes(
        ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in req_rows)).encode("utf-8")
    )
    (out_raw_dir / "original_summary.json").write_bytes(
        (
            json.dumps(
                {
                    "source_kind": "openai_jsonl",
                    "source_file": source_jsonl_path.name,
                    "num_prompts": len(sub_rows),
                    "duration_s": duration_s,
                    "wall_span_ns": wall_span_ns,
                    "window_rule": "full",
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
    )

    cache_audit: Optional[Dict[str, Any]] = None
    if metrics_before_path is not None and metrics_after_path is not None:
        deltas = compute_metrics_delta(
            metrics_before_path.read_text(encoding="utf-8", errors="replace"),
            metrics_after_path.read_text(encoding="utf-8", errors="replace"),
        )
        cache_audit = extract_server_cache_audit(deltas)
        (out_raw_dir / "server_metrics_delta.json").write_bytes(
            (json.dumps({"deltas": deltas, "cache_audit": cache_audit}, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        )

    clock_anchor = {
        "clock_domain_id": f"{anchor_host}:{anchor_boot[:12]}",
        "host_id": anchor_host,
        "boot_id": anchor_boot,
        "monotonic_anchor_ns": first_sub_ns,
        "utc_anchor": format_rfc3339_utc(start_dt),
        "clock_uncertainty_ns": 1_000_000_000,
    }
    return {
        "source_kind": "openai_jsonl",
        "submitted_count": len(sub_rows),
        "request_rows": len(req_rows),
        "events_written": False,
        "server_cache_audit": cache_audit,
        "duration_s": duration_s,
        "clock_anchor": clock_anchor,
    }
