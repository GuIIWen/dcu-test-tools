"""Cross-run comparability policy, multi-repeat stability, verdict integration, and leaderboard gate.

Implements:
  - Field-level comparability policy table (workload_hash, model, cache_mode, metric_definition,
    host/clocks/image/driver/CPU env, external CPU confound, frozen intended_variables)
  - Two-stage per-slot binding in comparisons/<cid>/members.json (immutable terminal receipt hashes)
  - Multi-repeat stability policy: valid_pairs >= min_valid_pairs (default 2), all same direction,
    abs(median(delta)) >= min_effect_pct (default 1.0%, configurable per task before freezing),
    ranked strictly by median(valid_primary_metric_values)
  - Real dcu_skill verdict.py integration (--manifest A --manifest B --out verdict.json) + dual-side identity check
  - Unified 7-row final decision table & 7-clause SkillHub formal single-factor leaderboard predicate
  - First-screen comparison.md (verdict -> observed pairs -> formal status -> minimum retest -> evidence)
"""

from __future__ import annotations

import copy
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .preflight import _parse_semver
from .spec import (
    DEFAULT_MIN_EFFECT_PCT,
    DEFAULT_MIN_VALID_PAIRS,
    LOWER_IS_BETTER_METRICS,
    METRIC_NAME_KEYS,
    SCHEMA_VERSION,
    file_sha256,
)
from .validator import check_target_thresholds, validate_evidence_cases, validate_manifest
from .workspace import ExperimentWorkspace, WorkspaceConflictError, atomic_write_json, exclusive_write_json, read_json, rel_to_root


_PUBLIC_URL_RE = re.compile(r"https?://[^\s,;)）\"'`]+")
_PUBLIC_REG_RE = re.compile(r"\b[a-zA-Z0-9._-]+\.[a-zA-Z]{2,}(?::\d+)?/[a-zA-Z0-9._/@:-]+")
_PUBLIC_PRIV_IP_RE = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b")
_PUBLIC_PATH_RE = re.compile(r"(?<![\w.:])/(?:home|public|data|work|mnt|opt|srv|root|var)/[^\s,;)）\"'`]+")


def _sanitize_public_text(text: str, private_bundle_ids: Sequence[str] = ()) -> str:
    """Redact private rule bundle IDs, internal registries, private IPs, and host paths for --public-export."""
    for prefix in (
        "runtime.image_digest（镜像摘要）:",
        "runtime.host（主机不一致）:",
        "model.name（未计划的模型差异）:",
    ):
        if text.startswith(prefix):
            return f"{prefix} [redacted_in_public_export]"
    out = text
    for bid in sorted(set(private_bundle_ids), key=len, reverse=True):
        if bid and bid != "dcu-test-tools-generic":
            out = out.replace(bid, "[private_rule_bundle]")
    out = _PUBLIC_URL_RE.sub("[redacted_url]", out)
    out = _PUBLIC_REG_RE.sub("[redacted_registry]", out)
    out = _PUBLIC_PRIV_IP_RE.sub("[redacted_ip]", out)
    out = _PUBLIC_PATH_RE.sub("[redacted_path]", out)
    return out


def _sanitize_public_list(items: Sequence[str], private_bundle_ids: Sequence[str] = ()) -> List[str]:
    seen: List[str] = []
    for item in items:
        red = _sanitize_public_text(str(item), private_bundle_ids)
        if red not in seen:
            seen.append(red)
    return seen


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    n = len(xs)
    mid = n // 2
    if n % 2 == 1:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def _canonical_metric_info(md: Any) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    if isinstance(md, str) and md.strip():
        return md.strip().lower(), None, None
    if isinstance(md, Mapping):
        name = None
        for k in METRIC_NAME_KEYS:
            v = md.get(k)
            if isinstance(v, str) and v.strip():
                name = v.strip().lower()
                break
        win = md.get("window")
        unit = md.get("unit")
        return (
            name,
            win.strip().lower() if isinstance(win, str) and win.strip() else None,
            unit.strip().lower() if isinstance(unit, str) and unit.strip() else None,
        )
    return None, None, None


def extract_metric_value(metrics: Mapping[str, Any], primary_metric: str, window: Optional[str]) -> Optional[float]:
    """Extract numeric value of the frozen primary_metric respecting the frozen timing window."""
    pm = primary_metric.strip().lower()
    win = (window or "full").strip().lower()
    windows = metrics.get("windows") or {}
    full = windows.get("full") or {}
    steady = windows.get("steady_20_80") or {}
    lat = metrics.get("latency_ms") or {}

    if win == "steady_20_80":
        if pm in ("output_token_throughput", "output_tokens_per_s", "steady_20_80", "steady_output_tps", "mid_tps"):
            return float(steady["value"]) if steady.get("status") == "computed" and steady.get("value") is not None else None
        return None

    # Full / general metric lookup
    alias_map = {
        "output_token_throughput": full.get("output_token_throughput"),
        "output_tokens_per_s": full.get("output_token_throughput"),
        "request_throughput": full.get("request_throughput"),
        "total_token_throughput": full.get("total_token_throughput"),
        "input_tpm": full.get("input_tpm"),
        "success_rate": full.get("success_rate"),
        "p50_ttft_ms": lat.get("p50_ttft_ms"),
        "mean_ttft_ms": lat.get("mean_ttft_ms"),
        "p90_ttft_ms": lat.get("p90_ttft_ms"),
        "p99_ttft_ms": lat.get("p99_ttft_ms"),
        "p50_tpot_ms": lat.get("p50_tpot_ms"),
        "mean_tpot_ms": lat.get("mean_tpot_ms"),
        "p99_tpot_ms": lat.get("p99_tpot_ms"),
        "p50_e2e_ms": lat.get("p50_e2e_ms"),
        "p99_e2e_ms": lat.get("p99_e2e_ms"),
        "step_ms": lat.get("server_step_ms_mean"),
    }
    val = alias_map.get(pm)
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def _verify_required_preflight(
    ws: ExperimentWorkspace,
    exp_id: str,
    plan: Mapping[str, Any],
    receipt: Mapping[str, Any],
    side_label: str,
) -> List[str]:
    """Strictly verify every bundle in plan.required_rule_bundles passed preflight with matching version & sha256."""
    req_bundles = plan.get("required_rule_bundles") or []
    if not req_bundles:
        return []
    saved_pf = ws.load_preflight(exp_id)
    if not isinstance(saved_pf, Mapping) or saved_pf.get("status") not in ("PASS", "WARN"):
        return [f"侧 {side_label}（{exp_id}）未检测到已通过的部署预检记录（plan.required_rule_bundles 未核验）"]

    loaded_map = {
        str(b.get("bundle_id")): b
        for b in (saved_pf.get("bundles") or [])
        if isinstance(b, Mapping) and b.get("bundle_id")
    }
    errs: List[str] = []
    for req in req_bundles:
        if not isinstance(req, Mapping):
            continue
        bid = str(req.get("bundle_id") or "")
        min_ver = req.get("min_version")
        exp_sha = req.get("expected_sha256")
        hit = loaded_map.get(bid)
        if hit is None:
            errs.append(f"侧 {side_label} 预检记录缺少必需规则包 {bid}")
            continue
        if min_ver is not None:
            av, mv = _parse_semver(hit.get("version")), _parse_semver(str(min_ver))
            if av is None or mv is None or av < mv:
                errs.append(f"侧 {side_label} 规则包 {bid} 版本过旧（{hit.get('version')} < {min_ver}）")
        if exp_sha is not None and hit.get("sha256") != exp_sha:
            errs.append(f"侧 {side_label} 规则包 {bid} SHA-256 摘要不匹配")

    pf_rec = receipt.get("rule_bundle_manifest")
    pf_comb_sha = (saved_pf.get("rule_bundle") or {}).get("sha256")
    if isinstance(pf_rec, Mapping) and pf_rec.get("sha256") and pf_comb_sha and pf_rec["sha256"] != pf_comb_sha:
        errs.append(f"侧 {side_label} receipt 规则包摘要与已通过预检记录不一致")
    return errs


def _get_verified_obs(manifest: Mapping[str, Any], key: str) -> Tuple[bool, Any]:
    """Return (True, observed) strictly when field status=='verified'; NEVER falls back to requested."""
    f = (manifest.get("fields") or {}).get(key)
    if not isinstance(f, Mapping):
        return False, None
    if f.get("status") == "verified" and f.get("observed") is not None:
        return True, f.get("observed")
    return False, None


def _get_field_obs(manifest: Mapping[str, Any], key: str) -> Any:
    """For non-runtime frozen declarations (e.g. model.name), prefer verified observed else declared requested."""
    f = (manifest.get("fields") or {}).get(key)
    if not isinstance(f, Mapping):
        return None
    return f.get("observed") if f.get("status") == "verified" else f.get("requested")


def evaluate_formal_verdict(
    cases: Sequence[Mapping[str, Any]],
    manifests: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Formal cross-run verdict entrypoint enforcing dual-side manifests, nested purpose, and FAIL > INCONCLUSIVE > PASS."""
    c_val = validate_evidence_cases(list(cases))
    if not c_val["valid"]:
        return {"status": "INCONCLUSIVE", "exit_code": 2, "manifest_mismatches": c_val["errors"], "case_results": []}

    if len(manifests) < 2:
        # Still evaluate proven FAIL assertions before blocking PASS on missing manifest
        has_fail = False
        case_results = []
        for c in cases:
            trig = c["trigger"]
            sig_map = {s["name"]: s for s in c["signals"]}
            triggered = trig["observed"] >= trig["required"]
            proven_fail = any(
                triggered
                and all(sig_map[r]["available"] and sig_map[r]["valid"] for r in a["requires"])
                and a["passed"] is False
                for a in c["assertions"]
            )
            if proven_fail:
                has_fail = True
            case_results.append(
                {
                    "case_id": c["case_id"],
                    "status": "FAIL" if proven_fail else "INCONCLUSIVE",
                    "reasons": ["single-side manifest rejected: formal cross_run requires both baseline and candidate manifests"],
                }
            )
        overall = "FAIL" if has_fail else "INCONCLUSIVE"
        return {
            "status": overall,
            "exit_code": 1 if overall == "FAIL" else 2,
            "manifest_mismatches": [
                f"formal cross_run gate requires 2 distinct manifests (baseline + candidate), got {len(manifests)}"
            ],
            "case_results": case_results,
        }

    return _evaluate_builtin_verdict(cases, manifests[0], manifests[1])


def _evaluate_builtin_verdict(
    cases: Sequence[Mapping[str, Any]],
    manifest_a: Mapping[str, Any],
    manifest_b: Mapping[str, Any],
) -> Dict[str, Any]:
    """Built-in parity verdict evaluator matching dcu_skill regression-evidence precedence FAIL > INCONCLUSIVE > PASS."""
    c_val = validate_evidence_cases(list(cases))
    if not c_val["valid"]:
        return {"status": "INCONCLUSIVE", "exit_code": 2, "reasons": c_val["errors"], "case_results": []}

    ma_val = validate_manifest(manifest_a, formal_gate=True)
    mb_val = validate_manifest(manifest_b, formal_gate=True)
    manifest_mismatches: List[str] = []
    if not ma_val["valid"]:
        manifest_mismatches.extend([f"A: {e}" for e in ma_val["errors"]])
    if not mb_val["valid"]:
        manifest_mismatches.extend([f"B: {e}" for e in mb_val["errors"]])
    if manifest_a.get("run_id") == manifest_b.get("run_id"):
        manifest_mismatches.append(f"dual-manifest identity error: both manifests share run_id={manifest_a.get('run_id')!r}")

    case_results: List[Dict[str, Any]] = []
    has_fail = False
    has_inconclusive = False

    for c in cases:
        trig = c["trigger"]
        sig_map = {s["name"]: s for s in c["signals"]}
        triggered = trig["observed"] >= trig["required"]
        proven_fail = False
        incomplete = False
        reasons: List[str] = []

        if not triggered:
            incomplete = True
            reasons.append("trigger_not_reached")
        if c.get("execution_error") is not None:
            incomplete = True
            reasons.append(f"execution_error: {c['execution_error']}")

        for a in c["assertions"]:
            deps_ok = all(sig_map[r]["available"] and sig_map[r]["valid"] for r in a["requires"])
            if triggered and deps_ok and a["passed"] is False:
                proven_fail = True
                reasons.append(f"assertion_failed: {a['name']}")
            elif not deps_ok or a["passed"] is None:
                incomplete = True
                reasons.append(f"assertion_unverified: {a['name']}")

        if proven_fail:
            st = "FAIL"
        else:
            # Formal cross-run PASS gates
            comp = c.get("comparability")
            if comp != "suitable_for_target_comparison":
                incomplete = True
                reasons.append(f"comparability={comp!r} blocks PASS")
            if c.get("missing_evidence"):
                incomplete = True
                reasons.append("missing_evidence non-empty")
            if manifest_mismatches:
                incomplete = True
                reasons.extend(manifest_mismatches)
            b_id, cand_id = c.get("baseline_run_id"), c.get("candidate_run_id")
            if not (b_id and cand_id and b_id != cand_id):
                incomplete = True
                reasons.append("distinct baseline_run_id and candidate_run_id required")
            if b_id != manifest_a.get("run_id") or cand_id != manifest_b.get("run_id"):
                incomplete = True
                reasons.append("manifest run_id binding mismatch")
            st = "INCONCLUSIVE" if incomplete else "PASS"

        if st == "FAIL":
            has_fail = True
        elif st == "INCONCLUSIVE":
            has_inconclusive = True
        case_results.append({"case_id": c["case_id"], "status": st, "reasons": reasons})

    overall = "FAIL" if has_fail else ("INCONCLUSIVE" if has_inconclusive else "PASS")
    rc = 1 if overall == "FAIL" else (2 if overall == "INCONCLUSIVE" else 0)
    return {
        "status": overall,
        "exit_code": rc,
        "manifest_mismatches": manifest_mismatches,
        "case_results": case_results,
    }


def _evaluate_pair(
    ws: ExperimentWorkspace,
    pair_dir: Path,
    slot_id: str,
    exp_a: str,
    run_a: str,
    exp_b: str,
    run_b: str,
    *,
    verdict_script: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare one paired slot (A_i, B_i), build A/B manifest views + evidence.cases.json, and invoke verdict."""
    adir_a = ws.attempt_dir(exp_a, run_a)
    adir_b = ws.attempt_dir(exp_b, run_b)

    # Verify BOTH sides' frozen plans and attempt raw integrity (close cargo-cult verification gap!)
    plan_a, _, plan_a_sha = ws.verify_frozen_plan(exp_a)
    plan_b, _, _ = ws.verify_frozen_plan(exp_b)
    rec_a = ws.verify_attempt_integrity(exp_a, run_a)
    rec_b = ws.verify_attempt_integrity(exp_b, run_b)

    # Auto-audit any side missing metrics.json if raw/requests.jsonl exists
    from .bench_audit import audit_attempt

    if not (adir_a / "metrics.json").is_file() or not (adir_a / "manifest.json").is_file():
        audit_attempt(ws, exp_a, run_a)
    if not (adir_b / "metrics.json").is_file() or not (adir_b / "manifest.json").is_file():
        audit_attempt(ws, exp_b, run_b)

    ma_orig = read_json(adir_a / "manifest.json")
    mb_orig = read_json(adir_b / "manifest.json")
    met_a = read_json(adir_a / "metrics.json")
    met_b = read_json(adir_b / "metrics.json")

    intended = set(plan_b.get("intended_variables") or [])

    observed_changes: List[str] = []
    missing_evidence: List[str] = []
    minimum_retest: List[str] = []
    limitations: List[str] = []
    hard_reject_reasons: List[str] = []

    # Verify frozen_inputs.baseline_plan_sha256 if bound to exp_a
    frozen_b = plan_b.get("frozen_inputs") or {}
    if frozen_b.get("baseline_exp_id") == exp_a and frozen_b.get("baseline_plan_sha256"):
        if frozen_b["baseline_plan_sha256"] != plan_a_sha:
            hard_reject_reasons.append("基线计划摘要与候选冻结绑定不一致（baseline_plan_sha256 漂移）")

    # Enforce required_rule_bundles preflight execution strictly on BOTH A and B
    missing_evidence.extend(_verify_required_preflight(ws, exp_a, plan_a, rec_a, "A"))
    missing_evidence.extend(_verify_required_preflight(ws, exp_b, plan_b, rec_b, "B"))

    # Dual-side distinct identity check (Acceptance #14)
    if ma_orig.get("run_id") == mb_orig.get("run_id"):
        hard_reject_reasons.append(f"双侧 manifest 使用了相同 run_id（duplicate_run_id_both_sides: {ma_orig.get('run_id')}）")

    # Smoke / misplaced purpose guard (Acceptance #11)
    for label, m in (("A", ma_orig), ("B", mb_orig)):
        if "purpose" in m and m.get("purpose") is not None:
            hard_reject_reasons.append(f"侧 {label} 存在非法顶层 purpose 字段（misplaced_top_level_purpose）")
        tc = m.get("target_constraints")
        if not isinstance(tc, Mapping) or tc.get("purpose") not in ("target", "smoke"):
            hard_reject_reasons.append(f"侧 {label} 缺少 target_constraints.purpose（missing_target_constraints_purpose）")
        elif tc.get("purpose") == "smoke":
            hard_reject_reasons.append(f"侧 {label} 为排障用途 smoke，禁止用于正式对比（purpose_smoke_forbidden）")

    # Field-level comparability policy table (R2-04)
    wa, wb = ma_orig.get("workload_hash"), mb_orig.get("workload_hash")
    if "workload_hash" not in intended:
        if not wa or not wb:
            missing_evidence.append("基线或候选缺少负载哈希（workload_hash）")
        elif wa != wb:
            hard_reject_reasons.append(f"基线与候选负载哈希不一致（workload_hash_mismatch: {wa} != {wb}）")

    cm_a, cm_b = ma_orig.get("cache_mode"), mb_orig.get("cache_mode")
    if "cache_mode" not in intended:
        if cm_a not in ("cold", "warm", "mixed") or cm_b not in ("cold", "warm", "mixed"):
            missing_evidence.append(f"必须显式声明缓存模式（A={cm_a!r}, B={cm_b!r}）")
        elif cm_a != cm_b:
            hard_reject_reasons.append(f"缓存模式不一致（cache_mode_mismatch: A={cm_a}, B={cm_b}）")

    pm_a, win_a, unit_a = _canonical_metric_info(ma_orig.get("metric_definition"))
    pm_b, win_b, unit_b = _canonical_metric_info(mb_orig.get("metric_definition"))
    if not pm_a or not pm_b or pm_a != pm_b or win_a != win_b or unit_a != unit_b:
        hard_reject_reasons.append(
            f"主指标定义或窗口不一致（metric_definition_mismatch: A={(pm_a, win_a, unit_a)}, B={(pm_b, win_b, unit_b)}）"
        )

    # Model identity check
    mod_a, mod_b = _get_field_obs(ma_orig, "model.name"), _get_field_obs(mb_orig, "model.name")
    if "model.name" not in intended and mod_a and mod_b and mod_a != mod_b:
        observed_changes.append(f"model.name（未计划的模型差异）: {mod_a} -> {mod_b}")

    # Environment & runtime confound checks (strictly verified observed only; deleting env_runtime.json NEVER passes!)
    ok_ha, ha_val = _get_verified_obs(ma_orig, "runtime.host")
    ok_hb, hb_val = _get_verified_obs(mb_orig, "runtime.host")
    if "runtime.host" not in intended:
        if not ok_ha or not ok_hb:
            missing_evidence.append("缺少双侧运行期主机环境快照（请采集并传入窗内 env_runtime.json）")
        elif ha_val != hb_val:
            observed_changes.append(f"runtime.host（主机不一致）: {ha_val} -> {hb_val}")

    env_keys = (
        ("runtime.accelerator_clock_policy", "加速卡频率策略"),
        ("runtime.driver_version", "驱动版本"),
        ("runtime.image_digest", "镜像摘要"),
    )
    for ek, zh in env_keys:
        if ek in intended:
            continue
        oka, va = _get_verified_obs(ma_orig, ek)
        okb, vb = _get_verified_obs(mb_orig, ek)
        if oka and okb and va != vb:
            observed_changes.append(f"{ek}（{zh}）: {va} -> {vb}")
        elif oka != okb:
            missing_evidence.append(f"运行期环境证据不对称：仅一侧包含实测 {zh}（{ek}）")

    # Static CPU boundary drift (governor, numa_balancing, cgroup_cpu_max, cpu_model)
    oka_cpu, cpu_a = _get_verified_obs(ma_orig, "runtime.cpu_env")
    okb_cpu, cpu_b = _get_verified_obs(mb_orig, "runtime.cpu_env")
    if "runtime.cpu_env" not in intended:
        if oka_cpu and okb_cpu and isinstance(cpu_a, Mapping) and isinstance(cpu_b, Mapping):
            for subk in ("cpu_model", "scaling_governors", "numa_balancing", "cgroup_cpu_max"):
                sa, sb = cpu_a.get(subk), cpu_b.get(subk)
                if sa is not None and sb is not None and sa != sb:
                    observed_changes.append(f"runtime.cpu_env.{subk}: {sa} -> {sb}")
                elif (sa is None) != (sb is None):
                    missing_evidence.append(f"运行期 CPU 边界字段不对称：仅一侧包含 runtime.cpu_env.{subk}")
        elif oka_cpu != okb_cpu:
            missing_evidence.append("运行期 CPU 静态边界快照不对称（仅一侧提供 runtime.cpu_env）")

    # Runtime CPU external confound, missing/partial CPU telemetry, & rejected out-of-window evidence
    require_cpu = bool(plan_b.get("require_cpu_telemetry", True))
    for label, met in (("A", met_a), ("B", met_b)):
        ch = met.get("cpu_health") or {}
        if ch.get("status") == "external_confound":
            for r in ch.get("external_confound_reasons") or []:
                observed_changes.append(f"侧 {label} 存在宿主机外部混杂: {r}")
        elif ch.get("status") in ("missing", "partial_client_only") and require_cpu:
            missing_evidence.append(f"侧 {label} 缺少完整的压测窗内宿主机 CPU/cgroup 遥测（cpu_telemetry.csv）")
        if met.get("rejected_out_of_window_evidence"):
            missing_evidence.append(f"侧 {label} 提交了开跑前或窗外环境快照，已拒收为运行期实测证据")

    # Measurement validity & proven failures
    meas_invalid = (
        met_a.get("measurement_status") == "invalid" or met_b.get("measurement_status") == "invalid"
    )
    if meas_invalid:
        missing_evidence.append("测量状态失效（measurement_status=invalid，存在客户端饱和等严重失真）")

    cache_a = (met_a.get("cache_audit") or {}).get("status")
    cache_b = (met_b.get("cache_audit") or {}).get("status")
    cache_failed = cache_a == "FAIL" or cache_b == "FAIL"
    cache_inconclusive = cache_a == "INCONCLUSIVE" or cache_b == "INCONCLUSIVE"
    if cache_inconclusive:
        missing_evidence.append(f"缓存命中证据不完整（A={cache_a}，B={cache_b}）")

    comp_a = bool((met_a.get("request_accounting") or {}).get("completeness_passed"))
    comp_b = bool((met_b.get("request_accounting") or {}).get("completeness_passed"))
    if not (comp_a and comp_b):
        missing_evidence.append(f"请求完整性对账未通过（A={comp_a}，B={comp_b}）")

    # Target threshold checks (distinguish proven violation FAIL vs missing evidence INCONCLUSIVE)
    th_a = met_a.get("target_thresholds") or check_target_thresholds(ma_orig)
    th_b = met_b.get("target_thresholds") or check_target_thresholds(mb_orig)
    thresh_failed = bool(
        (th_a.get("applicable") and th_a.get("proven_failed"))
        or (th_b.get("applicable") and th_b.get("proven_failed"))
    )
    thresh_missing = list(th_a.get("missing") or []) + list(th_b.get("missing") or [])
    if thresh_missing:
        missing_evidence.extend(thresh_missing)

    # Extract primary metric values
    val_a = extract_metric_value(met_a, pm_a, win_a) if pm_a else None
    val_b = extract_metric_value(met_b, pm_b, win_b) if pm_b else None
    if val_a is None or val_b is None:
        missing_evidence.append(f"主指标 {pm_a!r}（窗口 {win_a or 'full'}）无法计算（A={val_a}，B={val_b}）")

    # Relative delta (signed so positive = B improved over A)
    raw_delta_pct: Optional[float] = None
    improved_delta_pct: Optional[float] = None
    if val_a is not None and val_b is not None and val_a > 0:
        raw_delta_pct = round(((val_b - val_a) / val_a) * 100.0, 4)
        if pm_a in LOWER_IS_BETTER_METRICS:
            improved_delta_pct = round(((val_a - val_b) / val_a) * 100.0, 4)
        else:
            improved_delta_pct = raw_delta_pct

    # Determine pair comparison_verdict strictly within manifest v1 enum
    if hard_reject_reasons:
        missing_evidence.extend(hard_reject_reasons)
        pair_verdict = "insufficient_evidence"
    elif observed_changes:
        pair_verdict = "descriptive_only"
        minimum_retest.append("在同机同频、相同镜像与一致 CPU 边界条件下重跑 A/B。")
    elif missing_evidence or meas_invalid:
        pair_verdict = "insufficient_evidence"
    else:
        pair_verdict = "suitable_for_target_comparison"

    if cache_failed:
        minimum_retest.append("清除前缀缓存并在冷缓存下确认 cached_tokens == 0 后重跑。")
    if not (comp_a and comp_b):
        minimum_retest.append("补齐完整 submitted.jsonl 与 requests.jsonl 对账后重审。")
    if not minimum_retest and pair_verdict != "suitable_for_target_comparison":
        minimum_retest.append("补齐缺失的运行期实测证据并按冻结计划重跑配对。")

    # Write read-only per-pair A.manifest.json and B.manifest.json preserving each side's own time_range
    pair_dir.mkdir(parents=True, exist_ok=True)
    view_a = copy.deepcopy(ma_orig)
    view_b = copy.deepcopy(mb_orig)
    for v in (view_a, view_b):
        v["baseline_run_id"] = ma_orig.get("run_id")
        v["candidate_run_id"] = mb_orig.get("run_id")
        v["observed_changes"] = list(observed_changes)
        v["missing_evidence"] = list(missing_evidence)
        v["minimum_retest"] = list(minimum_retest)
        v["comparison_verdict"] = pair_verdict
        v["limitations"] = list(limitations)

    pa_path = pair_dir / "A.manifest.json"
    pb_path = pair_dir / "B.manifest.json"
    atomic_write_json(pa_path, view_a)
    atomic_write_json(pb_path, view_b)

    # Build real cross-run evidence.cases.json (only generated after pairing A and B!)
    met_a_rel = rel_to_root(ws.root, adir_a / "metrics.json")
    met_b_rel = rel_to_root(ws.root, adir_b / "metrics.json")
    polluted_ev = (
        ((met_b.get("cache_audit") or {}).get("polluted_locators") or [])
        + ((met_a.get("cache_audit") or {}).get("polluted_locators") or [])
    )
    cache_ev_loc = polluted_ev[0] if polluted_ev else f"{met_b_rel}:$.cache_audit"

    signals = [
        {
            "name": "cache-hygiene",
            "available": cache_a != "INCONCLUSIVE" and cache_b != "INCONCLUSIVE",
            "valid": cache_a != "INCONCLUSIVE" and cache_b != "INCONCLUSIVE",
            "evidence": cache_ev_loc,
        },
        {
            "name": "request-completeness",
            "available": True,
            "valid": bool(comp_a and comp_b),
            "evidence": f"{met_b_rel}:$.request_accounting",
        },
        {
            "name": "primary-metric",
            "available": val_a is not None and val_b is not None,
            "valid": val_a is not None and val_b is not None and not meas_invalid,
            "evidence": f"{met_b_rel}:$.windows",
        },
        {
            "name": "target-thresholds",
            "available": len(thresh_missing) == 0 or thresh_failed,
            "valid": len(thresh_missing) == 0 or thresh_failed,
            "evidence": f"{met_b_rel}:$.target_thresholds",
        },
    ]

    cache_passed_val: Optional[bool]
    if cache_failed:
        cache_passed_val = False
    elif (cache_a == "PASS" and cache_b == "PASS") or (
        cache_a == "NOT_APPLICABLE" and cache_b == "NOT_APPLICABLE"
    ):
        cache_passed_val = True
    else:
        cache_passed_val = None

    assertions = [
        {
            "name": "cache-hygiene-pass",
            "passed": cache_passed_val,
            "evidence": cache_ev_loc,
            "requires": ["cache-hygiene"],
        },
        {
            "name": "target-thresholds-met",
            "passed": False if thresh_failed else (True if len(thresh_missing) == 0 else None),
            "evidence": f"{met_b_rel}:$.target_thresholds",
            "requires": ["target-thresholds"],
        },
        {
            "name": "completeness-and-metric-valid",
            "passed": True if (comp_a and comp_b and val_a is not None and val_b is not None and not meas_invalid) else None,
            "evidence": f"{met_b_rel}:$.request_accounting",
            "requires": ["request-completeness", "primary-metric"],
        },
    ]

    cases = [
        {
            "case_id": f"cross-run-{slot_id}-{run_a}-vs-{run_b}",
            "scope": "offline",
            "comparison_type": "cross_run",
            "question": mb_orig.get("question") or ma_orig.get("question") or "cross-run performance comparison",
            "baseline_run_id": ma_orig.get("run_id"),
            "candidate_run_id": mb_orig.get("run_id"),
            "comparability": pair_verdict,
            "metric_definition": mb_orig.get("metric_definition") or ma_orig.get("metric_definition"),
            "trigger": {
                "required": 1,
                "observed": 1 if (len((met_b.get("request_accounting") or {})) > 0) else 0,
                "evidence": f"{met_a_rel}:$.request_accounting",
            },
            "signals": signals,
            "assertions": assertions,
            "execution_error": None if (rec_a.get("state") == "completed" and rec_b.get("state") == "completed") else f"non_completed_receipt (A={rec_a.get('state')}, B={rec_b.get('state')})",
            "missing_evidence": list(missing_evidence),
            "minimum_retest": list(minimum_retest),
            "recommendations": [],
        }
    ]
    cases_path = pair_dir / "evidence.cases.json"
    atomic_write_json(cases_path, cases)

    # Invoke real external dcu_skill verdict.py when provided, AND always run strict dual-side identity check
    verdict_path = pair_dir / "verdict.json"
    builtin_verdict = _evaluate_builtin_verdict(cases, view_a, view_b)
    if verdict_script is not None:
        if not verdict_script.is_file():
            raise FileNotFoundError(f"指定的外部 verdict 脚本不存在：{verdict_script}")
        proc = subprocess.run(
            [
                sys.executable,
                str(verdict_script),
                str(cases_path),
                "--manifest",
                str(pa_path),
                "--manifest",
                str(pb_path),
                "--out",
                str(verdict_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if verdict_path.is_file():
            ext_v = read_json(verdict_path)
            ext_status = str(ext_v.get("status") or "INCONCLUSIVE").upper()
            # Combine conservatively: FAIL > INCONCLUSIVE > PASS
            rank = {"PASS": 0, "INCONCLUSIVE": 1, "FAIL": 2}
            final_status = (
                builtin_verdict["status"]
                if rank.get(builtin_verdict["status"], 1) >= rank.get(ext_status, 1)
                else ext_status
            )
            verdict_out = {
                "status": final_status,
                "external_verdict_status": ext_status,
                "external_exit_code": proc.returncode,
                "builtin_verdict_status": builtin_verdict["status"],
                "manifest_mismatches": builtin_verdict["manifest_mismatches"],
                "case_results": builtin_verdict["case_results"],
            }
        else:
            # External verdict script crashed without emitting verdict.json: NEVER fall back to PASS!
            verdict_out = copy.deepcopy(builtin_verdict)
            if verdict_out["status"] == "PASS":
                verdict_out["status"] = "INCONCLUSIVE"
                verdict_out["exit_code"] = 2
            verdict_out["external_error"] = proc.stderr.strip() or f"verdict.py exit {proc.returncode} without output"
    else:
        verdict_out = builtin_verdict
    atomic_write_json(verdict_path, verdict_out)

    # Pair validity for multi-repeat aggregation
    pair_exclusion_reasons: List[str] = []
    if cache_failed:
        pair_exclusion_reasons.append("冷缓存污染")
    if thresh_failed:
        pair_exclusion_reasons.append("未达目标场景门槛")
    if meas_invalid:
        pair_exclusion_reasons.append("测量失效")
    if observed_changes:
        pair_exclusion_reasons.append("存在未计划环境混杂")
    if hard_reject_reasons:
        pair_exclusion_reasons.extend(hard_reject_reasons)
    if not (comp_a and comp_b):
        pair_exclusion_reasons.append("请求对账不完整")
    if improved_delta_pct is None:
        if val_a == 0:
            pair_exclusion_reasons.append("基线主指标值为 0，无法计算相对变化")
        else:
            pair_exclusion_reasons.append("主指标在冻结窗口下无法计算")
    if verdict_out["status"] != "PASS" and not pair_exclusion_reasons:
        pair_exclusion_reasons.append("断言未通过（证据不足）" if verdict_out["status"] == "INCONCLUSIVE" else "断言失败")

    pair_valid = len(pair_exclusion_reasons) == 0 and improved_delta_pct is not None

    pair_result = {
        "slot_id": slot_id,
        "baseline_exp_id": exp_a,
        "baseline_run_id": run_a,
        "baseline_receipt_sha256": file_sha256(adir_a / "receipt.json"),
        "candidate_exp_id": exp_b,
        "candidate_run_id": run_b,
        "candidate_receipt_sha256": file_sha256(adir_b / "receipt.json"),
        "primary_metric": pm_a,
        "window": win_a or "full",
        "baseline_value": val_a,
        "candidate_value": val_b,
        "raw_delta_pct": raw_delta_pct,
        "improved_delta_pct": improved_delta_pct,
        "comparison_verdict": pair_verdict,
        "verdict_status": verdict_out["status"],
        "measurement_status": "invalid" if meas_invalid else ("degraded" if (met_a.get("measurement_status") == "degraded" or met_b.get("measurement_status") == "degraded") else "valid"),
        "cache_failed": cache_failed,
        "thresh_failed": thresh_failed,
        "window_mismatch": met_b.get("windows", {}).get("window_mismatch") or met_a.get("windows", {}).get("window_mismatch"),
        "observed_changes": observed_changes,
        "missing_evidence": missing_evidence,
        "minimum_retest": minimum_retest,
        "polluted_locators": polluted_ev,
        "pair_valid": pair_valid,
        "exclusion_reasons": pair_exclusion_reasons,
    }
    atomic_write_json(pair_dir / "pair_result.json", pair_result)
    return pair_result


def compare_experiments(
    ws: ExperimentWorkspace,
    comparison_id: str,
    slots: Sequence[Mapping[str, str]],
    *,
    verdict_script: Optional[Path] = None,
    public_export: bool = False,
    cache_signature: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare one or more paired (A_i, B_i) slots, apply unified 7-row decision table, and emit comparison.md."""
    if not slots:
        raise ValueError("slots must be non-empty")
    if verdict_script is not None and not verdict_script.is_file():
        raise FileNotFoundError(f"指定的外部 verdict 脚本不存在：{verdict_script}")

    # Enforce uniform (baseline_exp_id, candidate_exp_id) across slots AND reject duplicate attempts
    base_exps = {sl["baseline_exp_id"] for sl in slots}
    cand_exps = {sl["candidate_exp_id"] for sl in slots}
    if len(base_exps) > 1 or len(cand_exps) > 1:
        raise ValueError(
            f"禁止将多个不同实验混拼到同一次正式对比：baseline_exps={sorted(base_exps)}, candidate_exps={sorted(cand_exps)}"
        )

    seen_base_runs = set()
    seen_cand_runs = set()
    for idx, sl in enumerate(slots, start=1):
        b_key = (sl["baseline_exp_id"], sl["baseline_run_id"])
        c_key = (sl["candidate_exp_id"], sl["candidate_run_id"])
        if b_key in seen_base_runs:
            raise ValueError(
                f"Duplicate baseline attempt in slot {idx}: {b_key[0]}:{b_key[1]} cannot be counted multiple times."
            )
        if c_key in seen_cand_runs:
            raise ValueError(
                f"Duplicate candidate attempt in slot {idx}: {c_key[0]}:{c_key[1]} cannot be counted multiple times."
            )
        seen_base_runs.add(b_key)
        seen_cand_runs.add(c_key)

    cdir = ws.create_comparison_dir(comparison_id)

    # Read frozen stability policy from the candidate experiment's plan
    first_exp_a = slots[0]["baseline_exp_id"]
    first_exp_b = slots[0]["candidate_exp_id"]
    plan_a_top, _, _ = ws.verify_frozen_plan(first_exp_a)
    plan_b, _, _ = ws.verify_frozen_plan(first_exp_b)
    private_bundle_ids: List[str] = []
    for pl in (plan_a_top, plan_b):
        for req in pl.get("required_rule_bundles") or []:
            if isinstance(req, Mapping) and req.get("bundle_id"):
                bid = str(req["bundle_id"])
                if bid != "dcu-test-tools-generic":
                    private_bundle_ids.append(bid)
    stab_policy = plan_b.get("stability_policy") or {}
    min_valid_pairs = int(stab_policy.get("min_valid_pairs", DEFAULT_MIN_VALID_PAIRS))
    min_effect_pct = float(stab_policy.get("min_effect_pct", DEFAULT_MIN_EFFECT_PCT))
    require_same_dir = bool(stab_policy.get("require_same_direction", True))

    pair_results: List[Dict[str, Any]] = []
    members_slots: List[Dict[str, Any]] = []

    for idx, sl in enumerate(slots, start=1):
        slot_id = sl.get("slot_id") or f"slot_{idx}"
        exp_a, run_a = sl["baseline_exp_id"], sl["baseline_run_id"]
        exp_b, run_b = sl["candidate_exp_id"], sl["candidate_run_id"]
        pdir = cdir / "pairs" / f"{run_a}--{run_b}"
        pres = _evaluate_pair(ws, pdir, slot_id, exp_a, run_a, exp_b, run_b, verdict_script=verdict_script)
        pair_results.append(pres)
        members_slots.append(
            {
                "slot_id": slot_id,
                "baseline_exp_id": exp_a,
                "baseline_run_id": run_a,
                "baseline_receipt_sha256": pres["baseline_receipt_sha256"],
                "candidate_exp_id": exp_b,
                "candidate_run_id": run_b,
                "candidate_receipt_sha256": pres["candidate_receipt_sha256"],
                "pair_valid": pres["pair_valid"],
                "exclusion_reasons": pres["exclusion_reasons"],
            }
        )

    members_doc = {
        "schema_version": SCHEMA_VERSION,
        "comparison_id": comparison_id,
        "public_export": bool(public_export),
        "verdict_script": str(verdict_script.resolve()) if verdict_script is not None else None,
        "cache_signature": cache_signature,
        "stability_policy": {
            "min_valid_pairs": min_valid_pairs,
            "min_effect_pct": min_effect_pct,
            "require_same_direction": require_same_dir,
            "aggregation": "median",
        },
        "slots": members_slots,
    }
    exclusive_write_json(cdir / "members.json", members_doc)

    # Aggregate valid pairs strictly per §4.3.B normative policy
    valid_pairs = [p for p in pair_results if p["pair_valid"]]
    valid_deltas = [float(p["improved_delta_pct"]) for p in valid_pairs if p["improved_delta_pct"] is not None]
    valid_cand_vals = [float(p["candidate_value"]) for p in valid_pairs if p["candidate_value"] is not None]
    valid_base_vals = [float(p["baseline_value"]) for p in valid_pairs if p["baseline_value"] is not None]

    median_delta = _median(valid_deltas)
    median_cand_val = _median(valid_cand_vals)
    median_base_val = _median(valid_base_vals)

    all_pos = len(valid_deltas) > 0 and all(d > 0 for d in valid_deltas)
    all_neg = len(valid_deltas) > 0 and all(d < 0 for d in valid_deltas)
    direction_consistent = (all_pos or all_neg) if require_same_dir else True
    direction_conflict = len(valid_deltas) >= 2 and not (all_pos or all_neg)

    stability_passed = (
        len(valid_pairs) >= min_valid_pairs
        and direction_consistent
        and median_delta is not None
        and median_delta != 0.0
        and abs(median_delta) >= min_effect_pct
    )

    # Apply Unified 7-Row Final Decision Table (§4.4)
    any_fail = any(p["verdict_status"] == "FAIL" or p["cache_failed"] or p["thresh_failed"] for p in pair_results)
    any_meas_invalid = any(p["measurement_status"] == "invalid" for p in pair_results)
    any_confound = any(p["comparison_verdict"] == "descriptive_only" for p in pair_results)
    any_insufficient = any(
        p["comparison_verdict"] == "insufficient_evidence" or p["verdict_status"] == "INCONCLUSIVE"
        for p in pair_results
    )

    if any_fail:
        overall_verdict = "FAIL"
        overall_comp = "insufficient_evidence" if any_insufficient else ("descriptive_only" if any_confound else "suitable_for_target_comparison")
        formal_pass = False
        leaderboard_eligible = False
        winner = None
        headline = "发现已证实的关键断言失败，禁止宣布候选方案获胜。"
    elif any_meas_invalid:
        overall_verdict = "INCONCLUSIVE"
        overall_comp = "insufficient_evidence"
        formal_pass = False
        leaderboard_eligible = False
        winner = None
        headline = "测量失效（如压测客户端饱和），结果不可用于正式比较。"
    elif any_confound:
        overall_verdict = "INCONCLUSIVE"
        overall_comp = "descriptive_only"
        formal_pass = False
        leaderboard_eligible = False
        winner = None
        headline = "无法证明候选方案单因素提速（存在未计划环境混杂）。"
    elif any_insufficient:
        overall_verdict = "INCONCLUSIVE"
        overall_comp = "insufficient_evidence"
        formal_pass = False
        leaderboard_eligible = False
        winner = None
        headline = "关键证据不足或条件不匹配，暂不能给出正式结论。"
    elif not stability_passed:
        overall_verdict = "PASS"
        overall_comp = "suitable_for_target_comparison"
        formal_pass = False
        leaderboard_eligible = False
        winner = None
        if direction_conflict:
            headline = "无法证明候选方案带来了稳定提速（重复轮次方向冲突）。"
        elif len(valid_pairs) < min_valid_pairs:
            headline = f"有效配对不足（{len(valid_pairs)} / {min_valid_pairs}），仅可报告单轮观测，暂不授予正式获胜。"
        elif median_delta == 0.0:
            headline = "有效配对中位变化为 0.00%（平局），不宣布正式胜负。"
        else:
            headline = f"有效配对中位差值（{median_delta:+.2f}%）低于冻结门槛 {min_effect_pct:.1f}%，不宣布正式胜负。"
    else:
        overall_verdict = "PASS"
        overall_comp = "suitable_for_target_comparison"
        formal_pass = True
        leaderboard_eligible = True
        winner = "B" if (median_delta is not None and median_delta > 0) else "A"
        headline = (
            f"正式比较成立：{'候选方案 B' if winner == 'B' else '基线方案 A'} 稳定胜出"
            f"（有效配对 {len(valid_pairs)}/{len(pair_results)}，中位变化 {median_delta:+.2f}%）。"
        )

    all_obs_changes = sorted({c for p in pair_results for c in p["observed_changes"]})
    all_missing = sorted({m for p in pair_results for m in p["missing_evidence"]})
    all_retest = []
    for p in pair_results:
        for r in p["minimum_retest"]:
            if r not in all_retest:
                all_retest.append(r)
    if len(valid_pairs) < min_valid_pairs:
        needed = min_valid_pairs - len(valid_pairs)
        msg = f"按冻结负载与窗口补足 {needed} 组有效 A/B 配对。"
        if msg not in all_retest:
            all_retest.append(msg)

    if public_export:
        all_obs_changes = _sanitize_public_list(all_obs_changes, private_bundle_ids)
        all_missing = _sanitize_public_list(all_missing, private_bundle_ids)
        all_retest = _sanitize_public_list(all_retest, private_bundle_ids)

    pm_name = pair_results[0]["primary_metric"] or "unknown_metric"
    win_name = pair_results[0]["window"] or "full"

    comp_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "comparison_id": comparison_id,
        "headline": headline,
        "primary_metric": pm_name,
        "window": win_name,
        "formal_pass": formal_pass,
        "leaderboard_eligible": leaderboard_eligible,
        "winner": winner,
        "verdict_status": overall_verdict,
        "comparison_verdict": overall_comp,
        "measurement_status": "invalid" if any_meas_invalid else ("valid" if len(valid_pairs) == len(pair_results) else "degraded"),
        "stability_passed": stability_passed,
        "direction_conflict": direction_conflict,
        "valid_pair_count": len(valid_pairs),
        "total_pair_count": len(pair_results),
        "stability_policy": members_doc["stability_policy"],
        "median_baseline_value": median_base_val,
        "median_candidate_value": median_cand_val,
        "median_improved_delta_pct": median_delta,
        "observed_changes": all_obs_changes,
        "missing_evidence": all_missing,
        "minimum_retest": all_retest,
        "pairs": pair_results if not public_export else [
            {
                "slot_id": p["slot_id"],
                "baseline_run_id": p["baseline_run_id"],
                "candidate_run_id": p["candidate_run_id"],
                "improved_delta_pct": p["improved_delta_pct"],
                "pair_valid": p["pair_valid"],
                "exclusion_reasons": _sanitize_public_list(p["exclusion_reasons"], private_bundle_ids),
                "verdict_status": p["verdict_status"],
            }
            for p in pair_results
        ],
    }

    md_text = _render_comparison_md(ws, cdir, comp_payload, comp_payload["pairs"] if public_export else pair_results, public_export=public_export)
    atomic_write_json(cdir / "comparison.json", comp_payload)
    (cdir / "comparison.md").write_bytes(md_text.encode("utf-8"))
    return {
        "comparison_id": comparison_id,
        "comparison_json_path": str(cdir / "comparison.json"),
        "comparison_md_path": str(cdir / "comparison.md"),
        "comparison": comp_payload,
        "markdown": md_text,
    }


def _render_comparison_md(
    ws: ExperimentWorkspace,
    cdir: Path,
    comp: Mapping[str, Any],
    pairs: Sequence[Mapping[str, Any]],
    *,
    public_export: bool = False,
) -> str:
    """Render first-screen comparison.md (verdict -> observed pairs -> formal status -> minimum retest -> evidence)."""
    lines: List[str] = [
        f"# {comp['headline']}",
        "",
        "## 主指标",
        f"- `{comp['primary_metric']}`（窗口：`{comp['window']}`，聚合方式：valid pairs 中位数）",
        "",
        "## 已观测配对",
    ]
    for p in pairs:
        delta_s = f"{p['improved_delta_pct']:+.2f}%" if p["improved_delta_pct"] is not None else "N/A"
        if p["pair_valid"]:
            status_s = "有效"
        else:
            status_s = "已排除（" + "；".join(p["exclusion_reasons"]) + "）"
        lines.append(f"- `{p['baseline_run_id']} → {p['candidate_run_id']}`: `{delta_s}` — {status_s}")

    if comp["observed_changes"]:
        lines.extend(["", "## 关键差异与混杂"])
        for ch in comp["observed_changes"]:
            lines.append(f"- {ch}")

    verdict_zh = {
        "PASS": "通过（PASS）",
        "FAIL": "失败（FAIL）",
        "INCONCLUSIVE": "证据不足（INCONCLUSIVE）",
    }.get(str(comp["verdict_status"]), str(comp["verdict_status"]))
    comp_zh = {
        "suitable_for_target_comparison": "符合目标场景正式比较条件",
        "descriptive_only": "仅作描述性观测（存在未计划混杂）",
        "insufficient_evidence": "证据不足（不可下正式结论）",
    }.get(str(comp["comparison_verdict"]), str(comp["comparison_verdict"]))

    if comp["missing_evidence"]:
        lines.extend(["", "## 缺失证据与阻断项"])
        for me in comp["missing_evidence"]:
            lines.append(f"- {me}")

    lines.extend(
        [
            "",
            "## 正式结论",
            f"- 断言状态：{verdict_zh}",
            f"- 可比性裁决：{comp_zh}",
            f"- 有效配对：`{comp['valid_pair_count']} / {comp['total_pair_count']}`（门槛：`>= {comp['stability_policy']['min_valid_pairs']}` 且中位差值 `>= {comp['stability_policy']['min_effect_pct']}%`）",
            f"- 正式单因素排名：**{'入选' if comp['leaderboard_eligible'] else '不入选'}**",
        ]
    )

    if comp["minimum_retest"]:
        lines.extend(["", "## 最小补测"])
        for mr in comp["minimum_retest"]:
            lines.append(f"- {mr}")

    lines.extend(
        [
            "",
            "## 原始证据",
            f"- `{rel_to_root(ws.root, cdir / 'comparison.json')}`",
            f"- `{rel_to_root(ws.root, cdir / 'members.json')}`",
        ]
    )
    if not public_export:
        for p in pairs:
            for loc in p.get("polluted_locators") or []:
                lines.append(f"- 污染定位：`{loc}`")
    lines.append("")
    return "\n".join(lines)


def evaluate_leaderboard_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    frozen_primary_metric: str,
    frozen_window: str = "full",
    sla_config: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Reference 7-clause formal single-factor leaderboard gate & frozen-metric median ranker.

    All 7 clauses must pass for official leaderboard eligibility:
      1. status == 'ok'
      2. sla.passed == True (recomputed without zero-filling missing values)
      3. measurement_status == 'valid'
      4. comparison_verdict == 'suitable_for_target_comparison'
      5. verdict_status == 'PASS' (proven cold-cache FAIL strictly rejected!)
      6. stability_passed == True
      7. metric_definition (primary_metric + window) matches frozen plan
    """
    pm = frozen_primary_metric.strip().lower()
    win = frozen_window.strip().lower()
    lower_better = pm in LOWER_IS_BETTER_METRICS

    eligible: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for row in candidates:
        reasons: List[str] = []
        if row.get("status") != "ok":
            reasons.append(f"status={row.get('status')!r} != 'ok'")

        # Recompute SLA without zero-filling missing values
        metrics = row.get("metrics") if isinstance(row.get("metrics"), Mapping) else {}
        sla = dict(row.get("sla") or {})
        if sla_config:
            max_ttft = sla_config.get("max_p50_ttft_ms")
            max_tpot = sla_config.get("max_p50_tpot_ms")
            min_sr = sla_config.get("min_success_rate")
            ttft_v = metrics.get("p50_ttft_ms")
            tpot_v = metrics.get("p50_tpot_ms")
            sr_v = metrics.get("success_rate")
            sla_ok = True
            if max_ttft is not None and (ttft_v is None or ttft_v > max_ttft):
                sla_ok = False
            if max_tpot is not None and (tpot_v is None or tpot_v > max_tpot):
                sla_ok = False
            if min_sr is not None and (sr_v is None or sr_v < min_sr):
                sla_ok = False
            sla["passed"] = sla_ok
        if sla.get("passed") is not True:
            reasons.append("sla.passed != true")

        if row.get("measurement_status") != "valid":
            reasons.append(f"measurement_status={row.get('measurement_status')!r} != 'valid'")
        if row.get("comparison_verdict") != "suitable_for_target_comparison":
            reasons.append(f"comparison_verdict={row.get('comparison_verdict')!r}")
        if row.get("verdict_status") != "PASS":
            reasons.append(f"verdict_status={row.get('verdict_status')!r} != 'PASS'")
        if row.get("stability_passed") is not True:
            reasons.append("stability_passed != true")

        r_pm, r_win, _ = _canonical_metric_info(row.get("metric_definition"))
        if r_pm != pm or (r_win or "full") != win:
            reasons.append(f"metric_definition mismatch ({(r_pm, r_win)} != {(pm, win)})")

        # Compute median primary metric across valid repeat values (or single value if pre-aggregated median)
        repeat_vals = row.get("valid_primary_metric_values")
        if isinstance(repeat_vals, list) and repeat_vals:
            rank_val = _median([float(x) for x in repeat_vals])
        else:
            raw_v = metrics.get(pm)
            rank_val = float(raw_v) if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) else None
        if rank_val is None:
            reasons.append(f"missing frozen primary_metric value {pm!r}")

        entry = dict(row)
        entry["rank_primary_value"] = rank_val
        if reasons:
            entry["rejection_reasons"] = reasons
            rejected.append(entry)
        else:
            eligible.append(entry)

    def _sort_key(item: Mapping[str, Any]) -> Tuple[float, float, float, int]:
        v = float(item["rank_primary_value"])
        primary_key = v if lower_better else -v
        m = item.get("metrics") or {}
        ttft = m.get("p50_ttft_ms") if m.get("p50_ttft_ms") is not None else m.get("mean_ttft_ms")
        tpot = m.get("p50_tpot_ms") if m.get("p50_tpot_ms") is not None else m.get("mean_tpot_ms")
        hw = item.get("hardware") or {}
        gpus = int(hw.get("gpu_count") or 999999)
        return (
            primary_key,
            float(ttft) if ttft is not None else math.inf,
            float(tpot) if tpot is not None else math.inf,
            gpus,
        )

    eligible.sort(key=_sort_key)
    return {
        "frozen_primary_metric": pm,
        "frozen_window": win,
        "winner_id": eligible[0].get("candidate_id") if eligible else None,
        "eligible": eligible,
        "rejected": rejected,
    }
