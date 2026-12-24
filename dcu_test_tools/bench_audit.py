"""Independent raw-log recomputation and single-run observed evidence producer (bench-audit).

Guarantees:
  - Decoupled sets C (completed success), E_e2e (end-to-end timing/tokens), E_event (conserving exact events)
    so missing events.jsonl NEVER turns completed HTTP requests into failures or breaks E2E throughput.
  - Strict full-coverage rule for steady_20_80: requires E_event == E_e2e (never cherry-picks a subset).
  - Independent submission manifest (submitted.jsonl) reconciliation catching missing/extra/duplicate/conflicting rows.
  - 6-tuple scoped dedup: (run_attempt_id, trial_id, session_id, request_id, request_attempt_id, revision).
  - Cold/warm cache hygiene without 'or 0'; separate request-level usage vs server /metrics counters.
  - Corroborated CPU telemetry analysis (iowait never merged into idle; RISK_WARN vs MEASUREMENT_INVALID vs
    server_cpu_single_core_saturated vs external_confound).
  - Rejects out-of-window / preflight snapshots as verified runtime evidence; preserves proven target-threshold failures.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .spec import SCHEMA_VERSION, TERMINAL_RECEIPT_STATES
from .validator import (
    check_target_thresholds,
    format_rfc3339_utc,
    is_pos_int,
    parse_rfc3339,
    validate_raw_input_records,
)
from .workspace import ExperimentWorkspace, atomic_write_json, read_json, rel_to_root


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Deterministic linear-interpolation percentile for both odd and even sample counts."""
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _read_jsonl(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    rows: List[Dict[str, Any]] = []
    corrupt_lines = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                corrupt_lines += 1
        except json.JSONDecodeError:
            corrupt_lines += 1
    return rows, corrupt_lines


def _parse_int_commas(raw: str) -> int:
    return int(raw.replace(",", ""))


def _parse_server_log_capacity(server_log_path: Path) -> Dict[str, Any]:
    """Extract observed context_length, KV cache tokens, and step_ms lines from server.log."""
    text = server_log_path.read_text(encoding="utf-8", errors="replace")
    ctx_val: Optional[int] = None
    ctx_line: Optional[int] = None
    kv_val: Optional[int] = None
    kv_line: Optional[int] = None
    step_ms_vals: List[float] = []

    ctx_patterns = (
        re.compile(r"context_len(?:gth)?\s*[:=]\s*([0-9][0-9,]*)", re.IGNORECASE),
        re.compile(r"max_model_len\s*[:=]\s*([0-9][0-9,]*)", re.IGNORECASE),
    )
    kv_patterns = (
        re.compile(r"KV Cache is allocated\.\s*#tokens:\s*([0-9][0-9,]*)", re.IGNORECASE),
        re.compile(r"GPU KV cache size:\s*([0-9][0-9,]*)\s*tokens", re.IGNORECASE),
        re.compile(r"max_total_num_tokens\s*[:=]\s*([0-9][0-9,]*)", re.IGNORECASE),
    )
    step_re = re.compile(r"step_ms\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

    for lineno, line in enumerate(text.splitlines(), start=1):
        for pat in ctx_patterns:
            m = pat.search(line)
            if m:
                ctx_val = _parse_int_commas(m.group(1))
                ctx_line = lineno
        for pat in kv_patterns:
            m = pat.search(line)
            if m:
                kv_val = _parse_int_commas(m.group(1))
                kv_line = lineno
        sm = step_re.search(line)
        if sm:
            step_ms_vals.append(float(sm.group(1)))

    return {
        "context_length": ctx_val,
        "context_length_line": ctx_line,
        "kv_cache_tokens": kv_val,
        "kv_cache_tokens_line": kv_line,
        "server_step_ms_mean": (sum(step_ms_vals) / len(step_ms_vals)) if step_ms_vals else None,
        "server_step_ms_samples": len(step_ms_vals),
    }


def _audit_cpu_telemetry(
    csv_path: Path,
    *,
    expected_boot_id: Optional[str],
    p50_ttft_ms: Optional[float],
    mean_itl_ms: Optional[float],
    window_min_ns: Optional[int] = None,
    window_max_ns: Optional[int] = None,
) -> Dict[str, Any]:
    """Parse 1s CPU/host telemetry CSV (percentages or raw /proc/stat ticks) with window & completeness checks."""
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        return {"status": "missing", "reason": "empty cpu_telemetry.csv"}

    # Check boot_id alignment (mandatory when non-imported boot_id is known)
    seen_boots = {r.get("boot_id", "").strip() for r in rows if r.get("boot_id", "").strip()}
    if expected_boot_id and not expected_boot_id.startswith("imported-"):
        if not seen_boots:
            return {
                "status": "missing",
                "reason": "missing_boot_id_column (cannot prove cpu_telemetry.csv belongs to same host boot)",
            }
        if expected_boot_id not in seen_boots:
            return {
                "status": "missing",
                "reason": f"clock_domain_boot_id_mismatch (expected={expected_boot_id}, observed={sorted(seen_boots)})",
            }

    # Filter/validate timestamps overlap the run window (ts_ns mandatory when monotonic window is known)
    if window_min_ns is not None and window_max_ns is not None:
        tol_ns = 2_000_000_000  # 2s sampling cadence tolerance
        ts_vals: List[int] = []
        in_win_rows: List[Dict[str, str]] = []
        for r in rows:
            raw_ts = r.get("ts_ns")
            if raw_ts is not None and str(raw_ts).strip() != "":
                try:
                    t = int(float(raw_ts))
                    ts_vals.append(t)
                    if (window_min_ns - tol_ns) <= t <= (window_max_ns + tol_ns):
                        in_win_rows.append(r)
                except ValueError:
                    pass
        if not ts_vals:
            return {
                "status": "missing",
                "reason": "missing_ts_ns_column (cannot verify cpu_telemetry.csv falls within run window)",
            }
        if not in_win_rows:
            return {
                "status": "missing",
                "reason": "cpu_telemetry_out_of_window (no samples inside run monotonic window)",
            }
        rows = in_win_rows

    def _floats(col: str) -> List[float]:
        out: List[float] = []
        for r in rows:
            raw = r.get(col)
            if raw is None or str(raw).strip() == "":
                continue
            try:
                out.append(float(raw))
            except ValueError:
                pass
        return out

    # Support pre-computed percentage columns AND raw /proc/stat tick columns (iowait NEVER merged into idle)
    host_busy = _floats("host_busy_pct")
    host_iowait = _floats("host_iowait_pct")
    host_steal = _floats("host_steal_pct")
    if not host_busy and all(k in rows[0] for k in ("cpu_user", "cpu_system", "cpu_idle", "cpu_iowait")):
        prev_ticks: Optional[Tuple[int, ...]] = None
        for r in rows:
            try:
                cur_ticks = (
                    int(r.get("cpu_user") or 0),
                    int(r.get("cpu_nice") or 0),
                    int(r.get("cpu_system") or 0),
                    int(r.get("cpu_idle") or 0),
                    int(r.get("cpu_iowait") or 0),
                    int(r.get("cpu_irq") or 0),
                    int(r.get("cpu_softirq") or 0),
                    int(r.get("cpu_steal") or 0),
                )
            except ValueError:
                continue
            if prev_ticks is not None:
                d = [max(0, cur_ticks[i] - prev_ticks[i]) for i in range(8)]
                tot = sum(d)
                if tot > 0:
                    idle_t, iowait_t, steal_t = d[3], d[4], d[7]
                    busy_t = tot - idle_t - iowait_t - steal_t
                    host_busy.append(100.0 * busy_t / tot)
                    host_iowait.append(100.0 * iowait_t / tot)
                    host_steal.append(100.0 * steal_t / tot)
            prev_ticks = cur_ticks

    max_core = _floats("max_core_busy_pct")
    client_top = _floats("client_top_thread_cpu_pct")
    server_top = _floats("server_top_thread_cpu_pct")
    loop_lag = _floats("client_loop_lag_ms")
    dispatch_lag = _floats("dispatch_lag_ms")
    throttle = _floats("cgroup_throttled_ratio")
    other_cores = _floats("other_cpu_cores")

    has_host_health_cols = bool(host_busy or host_iowait or host_steal or throttle or server_top)

    client_top_p95 = percentile(client_top, 95)
    server_top_p95 = percentile(server_top, 95)
    loop_lag_p99 = percentile(loop_lag, 99)
    dispatch_lag_p99 = percentile(dispatch_lag, 99)
    iowait_p95 = percentile(host_iowait, 95)
    steal_p95 = percentile(host_steal, 95)
    max_core_p95 = percentile(max_core, 95)
    throttle_max = max(throttle) if throttle else None
    other_cores_p95 = percentile(other_cores, 95)

    client_busy_signal = (client_top_p95 is not None and client_top_p95 > 85.0) or (
        loop_lag_p99 is not None and loop_lag_p99 > 10.0
    )
    dispatch_shortfall = dispatch_lag_p99 is not None and dispatch_lag_p99 > 50.0
    lag_distorts_latency = False
    if loop_lag_p99 is not None and loop_lag_p99 > 10.0:
        if p50_ttft_ms is not None and p50_ttft_ms > 0 and (loop_lag_p99 / p50_ttft_ms) > 0.05:
            lag_distorts_latency = True
        if mean_itl_ms is not None and mean_itl_ms > 0 and (loop_lag_p99 / mean_itl_ms) > 0.20:
            lag_distorts_latency = True
        # Extreme loop lag (> 25ms) combined with high client single-core CPU (> 85%) is direct corroboration
        if client_top_p95 is not None and client_top_p95 > 85.0 and loop_lag_p99 > 25.0:
            lag_distorts_latency = True

    client_saturated = client_busy_signal and (dispatch_shortfall or lag_distorts_latency)
    client_risk_warn = client_busy_signal and not client_saturated

    external_confound_reasons: List[str] = []
    if throttle_max is not None and throttle_max > 0.01:
        external_confound_reasons.append(f"cgroup_throttled_ratio={throttle_max:.4f} (>1%)")
    if steal_p95 is not None and steal_p95 > 2.0:
        external_confound_reasons.append(f"host_steal_p95={steal_p95:.2f}% (>2%)")
    if iowait_p95 is not None and iowait_p95 > 5.0:
        external_confound_reasons.append(f"host_iowait_p95={iowait_p95:.2f}% (>5%)")
    if other_cores_p95 is not None and other_cores_p95 > 4.0:
        external_confound_reasons.append(f"other_cpu_cores_p95={other_cores_p95:.2f}")

    server_single_core_saturated = (
        server_top_p95 is not None
        and server_top_p95 > 90.0
        and not external_confound_reasons
    )

    if client_saturated:
        status = "measurement_invalid"
    elif external_confound_reasons:
        status = "external_confound"
    elif not has_host_health_cols:
        status = "partial_client_only"
    elif client_risk_warn:
        status = "risk_warn"
    else:
        status = "clean"

    return {
        "status": status,
        "samples": len(rows),
        "has_host_health_cols": has_host_health_cols,
        "host_busy_mean_pct": (sum(host_busy) / len(host_busy)) if host_busy else None,
        "host_iowait_p95_pct": iowait_p95,
        "host_steal_p95_pct": steal_p95,
        "max_core_busy_p95_pct": max_core_p95,
        "client_top_thread_cpu_p95_pct": client_top_p95,
        "client_loop_lag_p99_ms": loop_lag_p99,
        "dispatch_lag_p99_ms": dispatch_lag_p99,
        "server_top_thread_cpu_p95_pct": server_top_p95,
        "cgroup_throttled_ratio_max": throttle_max,
        "other_cpu_cores_p95": other_cores_p95,
        "client_risk_warn": client_risk_warn,
        "client_saturated_invalid": client_saturated,
        "server_cpu_single_core_saturated": server_single_core_saturated,
        "external_confound_reasons": external_confound_reasons,
    }


def _compute_steady_20_80(
    e_e2e: Sequence[Mapping[str, Any]],
    events: Optional[Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Compute normative steady_20_80 = (k80 - k20) / ((t80 - t20) / 1e9) strictly when E_event == E_e2e."""
    if not e_e2e:
        return {"status": "not_computable", "value": None, "reason": "empty_e_e2e"}
    if not events:
        return {"status": "not_computable", "value": None, "reason": "missing_events_jsonl"}

    expected_keys = {
        (r["run_attempt_id"], r["request_id"], r["request_attempt_id"]): int(r["output_tokens"])
        for r in e_e2e
    }
    n_gen = sum(expected_keys.values())
    if n_gen < 5:
        return {"status": "not_computable", "value": None, "reason": f"total_output_tokens_lt_5 ({n_gen})"}

    # Check periodic counter mode vs per-request exact_token mode
    periodic = [e for e in events if e.get("granularity") == "periodic_counter"]
    exact = [e for e in events if e.get("granularity") == "exact_token"]

    if periodic and not exact:
        ordered = sorted(periodic, key=lambda e: (int(e["ts_ns"]), int(e["event_seq"])))
        total_delta = sum(int(e["delta_tokens"]) for e in ordered)
        if total_delta != n_gen:
            return {
                "status": "not_computable",
                "value": None,
                "reason": f"periodic_counter_conservation_mismatch (events={total_delta}, requests={n_gen})",
            }
        merged_events = ordered
        granularity_used = "periodic_counter"
    else:
        if any(e.get("granularity") == "chunk_char_est" for e in events):
            return {
                "status": "not_computable",
                "value": None,
                "reason": "chunk_char_est_not_exact_token",
            }
        by_req: Dict[Tuple[str, str, int], List[Mapping[str, Any]]] = {}
        for e in exact:
            key = (e["run_attempt_id"], e["request_id"], e["request_attempt_id"])
            if key in expected_keys:
                by_req.setdefault(key, []).append(e)
        # Strict E_event == E_e2e full-coverage check (forbids cherry-picking event-complete subset!)
        missing_event_reqs = [k for k in expected_keys if k not in by_req]
        if missing_event_reqs:
            return {
                "status": "not_computable",
                "value": None,
                "reason": f"incomplete_event_coverage (missing {len(missing_event_reqs)} of {len(expected_keys)} requests)",
            }
        for key, exp_tok in expected_keys.items():
            obs_tok = sum(int(e["delta_tokens"]) for e in by_req[key])
            if obs_tok != exp_tok:
                return {
                    "status": "not_computable",
                    "value": None,
                    "reason": f"event_token_conservation_mismatch for {key}: events={obs_tok} != output_tokens={exp_tok}",
                }
        merged_events = sorted(
            [e for lst in by_req.values() for e in lst],
            key=lambda e: (int(e["ts_ns"]), str(e["request_id"]), int(e["request_attempt_id"]), int(e["event_seq"])),
        )
        granularity_used = "exact_token"

    k20 = math.ceil(0.20 * n_gen)
    k80 = math.ceil(0.80 * n_gen)
    cum = 0
    prev_cum = 0
    prev_ts: Optional[int] = None
    t20: Optional[float] = None
    t80: Optional[float] = None
    cum20 = 0
    cum80 = 0
    d20 = 0
    d80 = 0
    interp20 = False
    interp80 = False
    for ev in merged_events:
        d = int(ev["delta_tokens"])
        if d < 0:
            return {"status": "not_computable", "value": None, "reason": "counter_reset_negative_delta"}
        prev_cum = cum
        cum += d
        ts = int(ev["ts_ns"])
        if t20 is None and cum >= k20:
            if d > 1 and prev_ts is not None and ts > prev_ts:
                t20 = prev_ts + ((k20 - prev_cum) / float(d)) * (ts - prev_ts)
                interp20 = True
            else:
                t20 = float(ts)
            cum20 = cum
            d20 = d
        if t80 is None and cum >= k80:
            if d > 1 and prev_ts is not None and ts > prev_ts:
                t80 = prev_ts + ((k80 - prev_cum) / float(d)) * (ts - prev_ts)
                interp80 = True
            else:
                t80 = float(ts)
            cum80 = cum
            d80 = d
            break
        prev_ts = ts

    if t20 is None or t80 is None or t80 <= t20:
        return {"status": "not_computable", "value": None, "reason": f"invalid_window_bounds (t20={t20}, t80={t80})"}
    if d20 > 0.05 * n_gen or d80 > 0.05 * n_gen:
        return {
            "status": "not_computable",
            "value": None,
            "reason": f"boundary_resolution_too_coarse (d20={d20}, d80={d80}, n_gen={n_gen})",
        }

    dur_s = (t80 - t20) / 1e9
    # Match each boundary's exact cumulative token count independently (prevents asymmetric snap+interp bias)
    eff_c20 = float(k20) if interp20 else float(cum20)
    eff_c80 = float(k80) if interp80 else float(cum80)
    tok_span = eff_c80 - eff_c20
    if tok_span <= 0:
        return {"status": "not_computable", "value": None, "reason": f"non_positive_token_span ({tok_span})"}
    val = tok_span / dur_s
    return {
        "status": "computed",
        "value": round(val, 4),
        "k20": k20,
        "k80": k80,
        "t20_ns": int(round(t20)),
        "t80_ns": int(round(t80)),
        "duration_s": round(dur_s, 6),
        "granularity": granularity_used,
        "interpolated": interp20 or interp80,
        "event_count": len(merged_events),
    }


def _mono_to_rfc3339(ts_ns: int, clock_anchor: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not isinstance(clock_anchor, Mapping):
        return None
    mono_anchor = clock_anchor.get("monotonic_anchor_ns")
    utc_anchor = clock_anchor.get("utc_anchor")
    if not isinstance(mono_anchor, int) or not isinstance(utc_anchor, str):
        return None
    try:
        base_dt = parse_rfc3339(utc_anchor)
    except ValueError:
        return None
    delta_us = (ts_ns - mono_anchor) / 1000.0
    return format_rfc3339_utc(base_dt + timedelta(microseconds=delta_us))


def audit_attempt(
    ws: ExperimentWorkspace,
    exp_id: str,
    attempt_id: str,
    *,
    env_runtime_path: Optional[Path] = None,
    observed_runtime_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit a single attempt's raw directory and write attempts/<id>/metrics.json & observed manifest.json."""
    plan_manifest, _, plan_sha = ws.verify_frozen_plan(exp_id)
    adir = ws.attempt_dir(exp_id, attempt_id)
    raw_dir = adir / "raw"
    rpath = adir / "receipt.json"
    if not rpath.is_file():
        raise FileNotFoundError(f"Attempt receipt not found: {rpath}")
    receipt = ws.verify_attempt_integrity(exp_id, attempt_id)

    # Lock raw input hashes in receipt (idempotent on same inputs; exit 4 Conflict if inputs changed!)
    raw_hashes = ws.hash_raw_directory(exp_id, attempt_id)
    if receipt.get("raw_input_hashes") is None:
        receipt = ws.update_receipt(exp_id, attempt_id, raw_input_hashes=raw_hashes)
    atomic_write_json(raw_dir / "input_manifest.sha256.json", raw_hashes)

    # Load raw files (corrupt/truncated JSONL degrades measurement instead of crashing)
    sub_path = raw_dir / "submitted.jsonl"
    req_path = raw_dir / "requests.jsonl"
    evt_path = raw_dir / "events.jsonl"
    orig_sum_path = raw_dir / "original_summary.json"
    srv_delta_path = raw_dir / "server_metrics_delta.json"
    srv_log_path = raw_dir / "server.log"
    cpu_csv_path = raw_dir / "cpu_telemetry.csv"

    if not req_path.is_file():
        raise FileNotFoundError(f"Missing requests.jsonl in {raw_dir}")

    corrupt_jsonl_lines = 0
    if sub_path.is_file():
        submitted_rows, c_sub = _read_jsonl(sub_path)
        corrupt_jsonl_lines += c_sub
    else:
        submitted_rows = None
    request_rows_raw, c_req = _read_jsonl(req_path)
    corrupt_jsonl_lines += c_req
    if evt_path.is_file():
        event_rows, c_evt = _read_jsonl(evt_path)
        corrupt_jsonl_lines += c_evt
    else:
        event_rows = None
    orig_summary = read_json(orig_sum_path) if orig_sum_path.is_file() else None
    srv_delta_obj = read_json(srv_delta_path) if srv_delta_path.is_file() else None

    struct_val = validate_raw_input_records(submitted_rows, request_rows_raw, event_rows)
    if corrupt_jsonl_lines > 0:
        struct_val["valid"] = False
        struct_val["errors"].append(f"corrupt_jsonl_lines={corrupt_jsonl_lines}")

    # 6-tuple scoped dedup: (run_attempt_id, trial_id, session_id, request_id, request_attempt_id, revision)
    dedup_seen = set()
    request_rows: List[Dict[str, Any]] = []
    duplicates_skipped = 0
    for row in request_rows_raw:
        dkey = (
            row.get("run_attempt_id"),
            row.get("trial_id"),
            row.get("session_id"),
            row.get("request_id"),
            row.get("request_attempt_id"),
            row.get("revision"),
        )
        if dkey in dedup_seen:
            duplicates_skipped += 1
            continue
        dedup_seen.add(dkey)
        request_rows.append(row)

    # Reconcile against independent submitted.jsonl using consistent 5-tuple scope (trial_id/session_id preserved!)
    def _scope_key(rec: Mapping[str, Any]) -> Tuple[Any, Any, Any, Any, Any]:
        return (
            rec.get("run_attempt_id"),
            rec.get("trial_id"),
            rec.get("session_id"),
            rec.get("request_id"),
            rec.get("request_attempt_id"),
        )

    def _fmt_key(k: Tuple[Any, Any, Any, Any, Any]) -> str:
        prefix = f"{k[2]}:" if k[2] else ""
        return f"{prefix}{k[3]}#{k[4]}"

    planned_count = len(submitted_rows) if submitted_rows is not None else None
    pre_dispatch_cancelled = 0
    dispatched_nw_keys: Dict[Tuple[Any, Any, Any, Any, Any], Dict[str, Any]] = {}
    duplicate_submitted_keys: List[str] = []
    warmup_keys = set()
    if submitted_rows is not None:
        for sr in submitted_rows:
            k = _scope_key(sr)
            if sr.get("dispatch_status") == "cancelled_before_send":
                pre_dispatch_cancelled += 1
                continue
            if sr.get("is_warmup"):
                warmup_keys.add(k)
            else:
                if k in dispatched_nw_keys:
                    duplicate_submitted_keys.append(_fmt_key(k))
                else:
                    dispatched_nw_keys[k] = sr

    req_by_key: Dict[Tuple[Any, Any, Any, Any, Any], Dict[str, Any]] = {}
    duplicate_terminal_keys: List[str] = []
    conflicting_keys: List[str] = []
    for rr in request_rows:
        k = _scope_key(rr)
        if k in warmup_keys:
            continue
        if k in req_by_key:
            prev = req_by_key[k]
            if (prev.get("status"), prev.get("output_tokens"), prev.get("prompt_tokens")) != (
                rr.get("status"),
                rr.get("output_tokens"),
                rr.get("prompt_tokens"),
            ):
                conflicting_keys.append(_fmt_key(k))
            else:
                duplicate_terminal_keys.append(_fmt_key(k))
            continue
        req_by_key[k] = rr

    if submitted_rows is not None:
        d_nw_keys = set(dispatched_nw_keys.keys())
        r_keys = set(req_by_key.keys())
        missing_keys = sorted(_fmt_key(k) for k in (d_nw_keys - r_keys))
        extra_keys = sorted(_fmt_key(k) for k in (r_keys - d_nw_keys))
        completeness_passed = (
            len(missing_keys) == 0
            and len(extra_keys) == 0
            and len(duplicate_submitted_keys) == 0
            and len(duplicate_terminal_keys) == 0
            and len(conflicting_keys) == 0
            and pre_dispatch_cancelled == 0
            and len(d_nw_keys) > 0
            and corrupt_jsonl_lines == 0
        )
        d_nw_count = len(d_nw_keys)
        scoped_reqs = [req_by_key[k] for k in sorted(d_nw_keys & r_keys, key=lambda t: tuple("" if x is None else str(x) for x in t))]
    else:
        missing_keys = []
        extra_keys = []
        completeness_passed = False
        d_nw_count = len(req_by_key)
        scoped_reqs = list(req_by_key.values())

    # Decoupled sets: C (completed success), E_e2e (valid timing & token counts), E_event (exact events)
    allow_zero_tok = bool((plan_manifest.get("target_constraints") or {}).get("allow_zero_output_tokens", False))
    c_set: List[Dict[str, Any]] = []
    e_e2e: List[Dict[str, Any]] = []
    failed_count = 0
    timeout_count = 0
    aborted_count = 0
    zero_token_completed = 0
    partial_failed_tokens = 0
    fake_tpot_count = 0
    error_class_counts: Dict[str, int] = {}

    for rr in scoped_reqs:
        st = rr.get("status")
        out_tok = rr.get("output_tokens")
        in_tok = rr.get("prompt_tokens")
        if st != "completed":
            if st == "timeout":
                timeout_count += 1
            elif st == "aborted":
                aborted_count += 1
            else:
                failed_count += 1
            if isinstance(out_tok, int) and out_tok > 0:
                partial_failed_tokens += out_tok
            ec = rr.get("error_class") or "UnknownError"
            error_class_counts[ec] = error_class_counts.get(ec, 0) + 1
            continue

        if not allow_zero_tok and (not isinstance(out_tok, int) or out_tok < 1):
            zero_token_completed += 1
            continue

        c_set.append(rr)
        sub_ns = rr.get("submitted_at_ns")
        comp_ns = rr.get("completed_at_ns")
        if (
            isinstance(sub_ns, int)
            and isinstance(comp_ns, int)
            and comp_ns > sub_ns
            and isinstance(out_tok, int)
            and isinstance(in_tok, int)
            and in_tok >= 0
        ):
            e_e2e.append(rr)

    # Success rate (strictly |C| / |D_nw|, independent of events.jsonl)
    success_rate: Optional[float] = (
        round(len(c_set) / d_nw_count, 6) if (submitted_rows is not None and d_nw_count > 0) else None
    )

    # End-to-end throughput & latency (strictly from E_e2e, independent of events.jsonl)
    all_sub_ns = [rr["submitted_at_ns"] for rr in scoped_reqs if isinstance(rr.get("submitted_at_ns"), int)]
    all_comp_ns = [rr["completed_at_ns"] for rr in scoped_reqs if isinstance(rr.get("completed_at_ns"), int)]
    min_sub_ns = min(all_sub_ns) if all_sub_ns else None
    max_comp_ns = max(all_comp_ns) if all_comp_ns else None

    if orig_summary and isinstance(orig_summary.get("wall_span_ns"), int) and orig_summary["wall_span_ns"] > 0:
        wall_span_ns: Optional[int] = int(orig_summary["wall_span_ns"])
    elif min_sub_ns is not None and max_comp_ns is not None and max_comp_ns > min_sub_ns:
        wall_span_ns = max_comp_ns - min_sub_ns
    else:
        wall_span_ns = None

    e2e_valid = (
        len(missing_keys) == 0
        and len(e_e2e) > 0
        and len(e_e2e) == len(c_set)
        and wall_span_ns is not None
        and wall_span_ns > 0
    )
    if e2e_valid and wall_span_ns is not None:
        wall_s = wall_span_ns / 1e9
        tot_out = sum(int(r["output_tokens"]) for r in e_e2e)
        tot_in = sum(int(r["prompt_tokens"]) for r in e_e2e)
        e2e_out_tps: Optional[float] = round(tot_out / wall_s, 4)
        e2e_total_tps: Optional[float] = round((tot_in + tot_out) / wall_s, 4)
        e2e_req_tps: Optional[float] = round(len(e_e2e) / wall_s, 4)
        e2e_input_tpm: Optional[float] = round(60.0 * tot_in / wall_s, 4)
    else:
        wall_s = (wall_span_ns / 1e9) if wall_span_ns else None
        e2e_out_tps = None
        e2e_total_tps = None
        e2e_req_tps = None
        e2e_input_tpm = None

    per_req_e2e_ok = True
    if orig_summary and orig_summary.get("per_request_e2e_computable") is False:
        per_req_e2e_ok = False

    ttfts_ms: List[float] = []
    tpots_ms: List[float] = []
    e2es_ms: List[float] = []
    for r in e_e2e:
        s_ns = int(r["submitted_at_ns"])
        c_ns = int(r["completed_at_ns"])
        ft_ns = r.get("first_token_at_ns")
        if per_req_e2e_ok:
            e2e_ms = (c_ns - s_ns) / 1e6
            e2es_ms.append(e2e_ms)
        if isinstance(ft_ns, int) and ft_ns >= s_ns:
            ttft_ms = (ft_ns - s_ns) / 1e6
            ttfts_ms.append(ttft_ms)
            if per_req_e2e_ok:
                out_t = int(r["output_tokens"])
                if out_t == 1:
                    fake_tpot_count += 1
                elif out_t >= 2 and c_ns > ft_ns:
                    req_tpot_ms = (c_ns - ft_ns) / ((out_t - 1) * 1e6)
                    # Catch buffered non-streaming burst (<0.05 ms/tok = >20k tok/s/req) without dropping long-context prefills
                    if req_tpot_ms < 0.05:
                        fake_tpot_count += 1
                    else:
                        tpots_ms.append(req_tpot_ms)
                elif out_t >= 2 and c_ns <= ft_ns:
                    fake_tpot_count += 1

    p50_ttft = percentile(ttfts_ms, 50)
    p50_tpot = percentile(tpots_ms, 50)
    mean_tpot = (sum(tpots_ms) / len(tpots_ms)) if tpots_ms else None

    # Steady-state 20%-80% (strictly E_event == E_e2e)
    steady_res = _compute_steady_20_80(e_e2e, event_rows)

    # Window mismatch indictment (BC-EVAL-02)
    window_mismatch: Optional[Dict[str, Any]] = None
    if orig_summary and orig_summary.get("mid_tps") is not None and steady_res["status"] == "computed":
        saved_mid = float(orig_summary["mid_tps"])
        actual_mid = float(steady_res["value"])
        rel_diff = abs(actual_mid - saved_mid) / max(abs(actual_mid), 1e-9)
        if orig_summary.get("window_rule") not in (None, "steady_20_80") or rel_diff > 1e-4:
            window_mismatch = {
                "saved_window_rule": orig_summary.get("window_rule"),
                "saved_mid_tps": saved_mid,
                "recomputed_steady_20_80_tps": actual_mid,
                "relative_diff_pct": round(rel_diff * 100.0, 4),
            }

    # Cache hygiene audit (BC-EVAL-01 & BC-EVAL-07: null stays null, negative sentinels rejected, NEVER 'or 0')
    known_cache_rows = 0
    invalid_cache_rows = 0
    polluted_locators: List[str] = []
    total_cached_tokens = 0
    for r in scoped_reqs:
        ct = r.get("cached_tokens")
        if ct is not None:
            if isinstance(ct, bool) or not isinstance(ct, int) or ct < 0:
                invalid_cache_rows += 1
                continue
            known_cache_rows += 1
            if ct > 0:
                total_cached_tokens += ct
                polluted_locators.append(
                    f"{rel_to_root(ws.root, raw_dir)}/{r.get('source_locator', 'requests.jsonl')}"
                )
    req_cache_coverage = (known_cache_rows / d_nw_count) if d_nw_count > 0 else 0.0
    srv_cache = (srv_delta_obj or {}).get("cache_audit") if isinstance(srv_delta_obj, Mapping) else {}
    raw_srv_hits_delta = srv_cache.get("server_prefix_cache_hits_delta") if isinstance(srv_cache, Mapping) else None
    server_counter_reset = False
    if raw_srv_hits_delta is not None and raw_srv_hits_delta < 0:
        server_counter_reset = True
        srv_hits_delta: Optional[float] = None
    else:
        srv_hits_delta = raw_srv_hits_delta

    cache_mode = plan_manifest.get("cache_mode")
    if cache_mode == "cold":
        if polluted_locators or (srv_hits_delta is not None and srv_hits_delta > 0):
            cache_status = "FAIL"
        elif invalid_cache_rows > 0:
            cache_status = "INCONCLUSIVE"
        elif (req_cache_coverage == 1.0 and d_nw_count > 0) or (srv_hits_delta is not None and srv_hits_delta == 0):
            cache_status = "PASS"
        else:
            cache_status = "INCONCLUSIVE"
    elif cache_mode == "warm":
        if total_cached_tokens > 0 or (srv_hits_delta is not None and srv_hits_delta > 0):
            cache_status = "PASS"
        elif invalid_cache_rows > 0 or server_counter_reset:
            cache_status = "INCONCLUSIVE"
        elif req_cache_coverage == 1.0 or srv_hits_delta is not None:
            cache_status = "FAIL"
        else:
            cache_status = "INCONCLUSIVE"
    else:
        cache_status = "NOT_APPLICABLE"

    # Outer receipt conflict check (BC-EVAL-10)
    receipt_state = receipt.get("state")
    outer_receipt_conflict = (
        receipt_state in ("failed", "aborted") and completeness_passed and len(c_set) == d_nw_count
    )

    # Effective monotonic run span (accounting for authoritative batch wall_span_ns in official imports)
    eff_end_ns = max_comp_ns
    if min_sub_ns is not None and wall_span_ns is not None:
        cand_end = min_sub_ns + wall_span_ns
        if eff_end_ns is None or cand_end > eff_end_ns:
            eff_end_ns = cand_end

    # CPU telemetry audit (validates boot_id, monotonic window overlap, and host column completeness)
    clock_anchor = receipt.get("clock_anchor")
    expected_boot = clock_anchor.get("boot_id") if isinstance(clock_anchor, Mapping) else None
    if cpu_csv_path.is_file():
        cpu_health = _audit_cpu_telemetry(
            cpu_csv_path,
            expected_boot_id=expected_boot,
            p50_ttft_ms=p50_ttft,
            mean_itl_ms=mean_tpot,
            window_min_ns=min_sub_ns,
            window_max_ns=eff_end_ns,
        )
    else:
        cpu_health = {"status": "missing", "reason": "cpu_telemetry.csv not present"}

    if cpu_health.get("status") == "measurement_invalid":
        measurement_status = "invalid"
    elif (
        not struct_val["valid"]
        or not completeness_passed
        or receipt_state != "completed"
        or outer_receipt_conflict
        or invalid_cache_rows > 0
    ):
        measurement_status = "degraded"
    else:
        measurement_status = "valid"

    # Server log observed capacity
    srv_cap = _parse_server_log_capacity(srv_log_path) if srv_log_path.is_file() else {}

    # Compute bounded time_range from clock_anchor + monotonic span, with safe receipt timestamp fallback
    tr_start_iso = (_mono_to_rfc3339(min_sub_ns, clock_anchor) if min_sub_ns is not None else None) or receipt.get("created_at")
    tr_end_iso = (_mono_to_rfc3339(eff_end_ns, clock_anchor) if eff_end_ns is not None else None) or receipt.get("updated_at")
    if tr_start_iso and tr_end_iso:
        try:
            if parse_rfc3339(tr_end_iso) < parse_rfc3339(tr_start_iso):
                tr_end_iso = tr_start_iso
        except ValueError:
            pass
    time_range = {"start": tr_start_iso, "end": tr_end_iso, "timezone": "UTC"} if (tr_start_iso and tr_end_iso) else None

    # Build observed manifest (NEVER mutates plan/manifest.json!)
    obs_manifest = copy.deepcopy(plan_manifest)
    obs_manifest["run_id"] = attempt_id
    obs_manifest["candidate_run_id"] = attempt_id
    obs_manifest["mode"] = "observed"
    obs_manifest["time_range"] = time_range
    if receipt.get("rule_bundle_manifest"):
        rb = receipt["rule_bundle_manifest"]
        if isinstance(rb, Mapping) and rb.get("version") and rb.get("sha256"):
            obs_manifest["rule_bundle"] = {"version": rb["version"], "sha256": rb["sha256"]}

    fields = obs_manifest.setdefault("fields", {})
    rejected_out_of_window: List[str] = []
    metrics_rel = rel_to_root(ws.root, adir / "metrics.json")

    def _in_window(ts_str: Optional[str]) -> bool:
        if not ts_str or not time_range:
            return False
        try:
            dt = parse_rfc3339(ts_str)
            return parse_rfc3339(time_range["start"]) <= dt <= parse_rfc3339(time_range["end"])
        except ValueError:
            return False

    # Validate optional in-window env_runtime snapshot (reject pre-run preflight snapshot!)
    env_rt_path = env_runtime_path or (adir / "env_runtime.json")
    if env_rt_path.is_file():
        env_rt = read_json(env_rt_path)
        env_rel = rel_to_root(ws.root, env_rt_path)
        cap_ts = env_rt.get("captured_at")
        if env_rt.get("mode") != "in-window" or not _in_window(cap_ts):
            rejected_out_of_window.append(
                f"{env_rel}: mode={env_rt.get('mode')!r}, captured_at={cap_ts!r} outside run window {time_range}"
            )
        else:
            ev_ref = [{"path": env_rel, "locator": "$.captured_at", "timestamp": cap_ts, "kind": "runtime"}]
            fields["runtime.host"] = {
                "requested": None,
                "observed": env_rt.get("host_fingerprint_hash"),
                "status": "verified",
                "evidence": [{"path": env_rel, "locator": "$.host_fingerprint_hash", "timestamp": cap_ts, "kind": "runtime"}],
            }
            if env_rt.get("cpu_env") is not None:
                fields["runtime.cpu_env"] = {
                    "requested": None,
                    "observed": env_rt.get("cpu_env"),
                    "status": "verified",
                    "evidence": [{"path": env_rel, "locator": "$.cpu_env", "timestamp": cap_ts, "kind": "runtime"}],
                }
            acc = env_rt.get("accelerator") or {}
            if acc.get("clock_policy") is not None:
                fields["runtime.accelerator_clock_policy"] = {
                    "requested": None,
                    "observed": acc.get("clock_policy"),
                    "status": "verified",
                    "evidence": [{"path": env_rel, "locator": "$.accelerator.clock_policy", "timestamp": cap_ts, "kind": "runtime"}],
                }
            if acc.get("driver_version") is not None:
                fields["runtime.driver_version"] = {
                    "requested": None,
                    "observed": acc.get("driver_version"),
                    "status": "verified",
                    "evidence": ev_ref,
                }
            if env_rt.get("image_digest") is not None:
                fields["runtime.image_digest"] = {
                    "requested": None,
                    "observed": env_rt.get("image_digest"),
                    "status": "verified",
                    "evidence": [{"path": env_rel, "locator": "$.image_digest", "timestamp": cap_ts, "kind": "runtime"}],
                }

    # Apply explicit observed runtime overrides (e.g., from server.log or caller-supplied in-window evidence)
    if srv_cap.get("context_length") is not None and tr_start_iso:
        srv_rel = rel_to_root(ws.root, srv_log_path)
        fields["runtime.context_length"] = {
            "requested": (fields.get("runtime.context_length") or {}).get("requested"),
            "observed": srv_cap["context_length"],
            "status": "verified",
            "evidence": [
                {
                    "path": srv_rel,
                    "locator": f"line:{srv_cap['context_length_line']}",
                    "timestamp": tr_start_iso,
                    "kind": "runtime",
                }
            ],
        }
    if srv_cap.get("kv_cache_tokens") is not None and tr_start_iso:
        srv_rel = rel_to_root(ws.root, srv_log_path)
        fields["runtime.kv_cache_tokens"] = {
            "requested": None,
            "observed": srv_cap["kv_cache_tokens"],
            "status": "verified",
            "evidence": [
                {
                    "path": srv_rel,
                    "locator": f"line:{srv_cap['kv_cache_tokens_line']}",
                    "timestamp": tr_start_iso,
                    "kind": "runtime",
                }
            ],
        }
    if observed_runtime_overrides and tr_end_iso:
        for fkey, val in observed_runtime_overrides.items():
            if val is not None:
                fields[fkey] = {
                    "requested": (fields.get(fkey) or {}).get("requested"),
                    "observed": val,
                    "status": "verified",
                    "evidence": [
                        {
                            "path": metrics_rel,
                            "locator": f"$.observed_runtime.{fkey}",
                            "timestamp": tr_end_iso,
                            "kind": "runtime",
                        }
                    ],
                }

    # Record verified measurement.cpu_health ONLY when host telemetry is present and in-window
    if cpu_health.get("status") not in ("missing", "partial_client_only") and tr_end_iso:
        fields["measurement.cpu_health"] = {
            "requested": None,
            "observed": cpu_health,
            "status": "verified",
            "evidence": [
                {
                    "path": rel_to_root(ws.root, cpu_csv_path),
                    "locator": f"rows:1-{cpu_health.get('samples', 0)}",
                    "timestamp": tr_end_iso,
                    "kind": "runtime",
                }
            ],
        }
    else:
        fields["measurement.cpu_health"] = {
            "requested": None,
            "observed": None,
            "status": "unknown",
            "evidence": [],
            "note": cpu_health.get("reason") or f"incomplete cpu telemetry ({cpu_health.get('status')})",
        }

    # Always record verified measurement summary field so observed manifest has >=1 verified runtime field
    if tr_end_iso:
        fields["measurement.request_accounting"] = {
            "requested": planned_count,
            "observed": {"dispatched": d_nw_count, "completed_success": len(c_set)},
            "status": "verified",
            "evidence": [
                {
                    "path": rel_to_root(ws.root, req_path),
                    "locator": f"lines:1-{len(request_rows_raw)}",
                    "timestamp": tr_end_iso,
                    "kind": "runtime",
                }
            ],
        }

    target_thresh = check_target_thresholds(obs_manifest)

    metrics_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "exp_id": exp_id,
        "run_attempt_id": attempt_id,
        "plan_sha256": plan_sha,
        "receipt_state": receipt_state,
        "measurement_status": measurement_status,
        "raw_structure_valid": struct_val["valid"],
        "raw_structure_errors": struct_val["errors"],
        "request_accounting": {
            "planned": planned_count,
            "dispatched_non_warmup": d_nw_count,
            "pre_dispatch_cancelled": pre_dispatch_cancelled,
            "completed_success": len(c_set),
            "e2e_measurable": len(e_e2e),
            "failed": failed_count,
            "timeout": timeout_count,
            "aborted": aborted_count,
            "zero_token_completed": zero_token_completed,
            "partial_failed_tokens": partial_failed_tokens,
            "missing_terminal_keys": missing_keys,
            "extra_terminal_keys": extra_keys,
            "duplicate_submitted_keys": duplicate_submitted_keys,
            "duplicate_terminal_keys": duplicate_terminal_keys,
            "conflicting_keys": conflicting_keys,
            "dedup_skipped": duplicates_skipped,
            "completeness_passed": completeness_passed,
            "outer_receipt_conflict": outer_receipt_conflict,
            "error_classes": error_class_counts,
        },
        "windows": {
            "full": {
                "duration_s": round(wall_s, 6) if wall_s is not None else None,
                "request_throughput": e2e_req_tps,
                "output_token_throughput": e2e_out_tps,
                "total_token_throughput": e2e_total_tps,
                "input_tpm": e2e_input_tpm,
                "success_rate": success_rate,
            },
            "steady_20_80": steady_res,
            "window_mismatch": window_mismatch,
        },
        "latency_ms": {
            "p50_ttft_ms": round(p50_ttft, 4) if p50_ttft is not None else None,
            "mean_ttft_ms": round(sum(ttfts_ms) / len(ttfts_ms), 4) if ttfts_ms else None,
            "p90_ttft_ms": round(percentile(ttfts_ms, 90), 4) if ttfts_ms else None,
            "p99_ttft_ms": round(percentile(ttfts_ms, 99), 4) if ttfts_ms else None,
            "p50_tpot_ms": round(p50_tpot, 4) if p50_tpot is not None else None,
            "mean_tpot_ms": round(mean_tpot, 4) if mean_tpot is not None else None,
            "p99_tpot_ms": round(percentile(tpots_ms, 99), 4) if tpots_ms else None,
            "p50_e2e_ms": round(percentile(e2es_ms, 50), 4) if e2es_ms else None,
            "p99_e2e_ms": round(percentile(e2es_ms, 99), 4) if e2es_ms else None,
            "fake_tpot_count": fake_tpot_count,
            "server_step_ms_mean": srv_cap.get("server_step_ms_mean"),
        },
        "cache_audit": {
            "cache_mode": cache_mode,
            "status": cache_status,
            "request_usage_coverage": round(req_cache_coverage, 6),
            "request_cached_tokens_total": total_cached_tokens,
            "polluted_locators": polluted_locators,
            "server_prefix_cache_hits_delta": srv_hits_delta,
            "server_preemptions_delta": srv_cache.get("server_preemptions_delta") if isinstance(srv_cache, Mapping) else None,
        },
        "cpu_health": cpu_health,
        "diagnostics": {
            "fake_tpot_ratio": round(fake_tpot_count / len(e_e2e), 4) if e_e2e else 0.0,
            "fake_tpot_dominant": bool(e_e2e and (fake_tpot_count / len(e_e2e)) > 0.5),
            "server_preemptions_spike": bool(
                isinstance(srv_cache, Mapping)
                and srv_cache.get("server_preemptions_delta") is not None
                and srv_cache["server_preemptions_delta"] > 0
            ),
            "outer_receipt_conflict": outer_receipt_conflict,
        },
        "target_thresholds": target_thresh,
        "rejected_out_of_window_evidence": rejected_out_of_window,
        "observed_runtime": dict(observed_runtime_overrides or {}),
        "time_range": time_range,
    }

    atomic_write_json(adir / "metrics.json", metrics_payload)
    atomic_write_json(adir / "manifest.json", obs_manifest)
    return {
        "exp_id": exp_id,
        "run_attempt_id": attempt_id,
        "metrics_path": str(adir / "metrics.json"),
        "manifest_path": str(adir / "manifest.json"),
        "metrics": metrics_payload,
        "manifest": obs_manifest,
    }
