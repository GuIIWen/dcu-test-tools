"""Strict pure-stdlib validators for manifest v1, evidence v1, and raw_input v1.

Closes the verified [Zz] timezone drift, rejects invalid calendar dates and offsets
such as +00:60, and enforces nested target_constraints.purpose at formal gates.
Compatible with Python 3.8+ without datetime.fromisoformat.
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .spec import (
    EXPLICIT_CACHE_MODES,
    FORBIDDEN_PLACEHOLDERS,
    FROZEN_INPUT_ALLOWED_PREFIXES,
    METRIC_NAME_KEYS,
    SCHEMA_VERSION,
    VALID_CACHE_MODES,
    VALID_CASE_COMPARABILITIES,
    VALID_CASE_SCOPES,
    VALID_CLOCKS,
    VALID_COMPARISON_TYPES,
    VALID_COMPARISON_VERDICTS,
    VALID_CONCURRENCY_SCOPES,
    VALID_DISPATCH_STATUSES,
    VALID_EVENT_GRANULARITIES,
    VALID_EVIDENCE_KINDS,
    VALID_FIELD_STATUSES,
    VALID_MANIFEST_MODES,
    VALID_PURPOSES,
    VALID_RAW_STATUSES,
    VALID_TIME_UNITS,
)

RFC3339_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?(?:([Zz])|([+-])(\d{2}):(\d{2}))$"
)
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def parse_rfc3339(ts: Any) -> datetime:
    """Strictly parse RFC3339 / ISO-8601 timestamp with explicit timezone offset.

    Accepts [Zz] or ±HH:MM, validates real calendar dates (e.g., rejects Feb 30)
    and offset bounds (00<=hh<=23, 00<=mm<=59 — explicitly rejects +00:60).
    """
    if not isinstance(ts, str):
        raise ValueError(f"timestamp must be a string, got {type(ts).__name__}")
    m = RFC3339_RE.match(ts)
    if not m:
        raise ValueError(f"invalid ISO-8601 timestamp with timezone offset: {ts!r}")
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hour, minute, second = int(m.group(4)), int(m.group(5)), int(m.group(6))
    frac = m.group(7) or ""
    if not (1 <= month <= 12):
        raise ValueError(f"invalid month in timestamp: {ts!r}")
    max_day = calendar.monthrange(year, month)[1]
    if not (1 <= day <= max_day):
        raise ValueError(f"invalid day in timestamp: {ts!r}")
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError(f"invalid clock time in timestamp: {ts!r}")
    micros = int((frac + "000000")[:6])
    if m.group(8) is not None:
        tz = timezone.utc
    else:
        sign = 1 if m.group(9) == "+" else -1
        off_h, off_m = int(m.group(10)), int(m.group(11))
        if off_h > 23 or off_m > 59:
            raise ValueError(f"invalid timezone offset in timestamp: {ts!r}")
        tz = timezone(timedelta(hours=sign * off_h, minutes=sign * off_m))
    return datetime(year, month, day, hour, minute, second, micros, tzinfo=tz)


def format_rfc3339_utc(dt: datetime) -> str:
    """Format an aware datetime canonically in UTC with uppercase 'Z'."""
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    utc_dt = dt.astimezone(timezone.utc)
    if utc_dt.microsecond:
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def contains_unknown_sentinel(val: Any) -> bool:
    """Return True if literal string 'unknown' appears at any nesting level."""
    if isinstance(val, str):
        return val.strip().lower() == "unknown"
    if isinstance(val, list):
        return any(contains_unknown_sentinel(x) for x in val)
    if isinstance(val, Mapping):
        return any(contains_unknown_sentinel(v) for v in val.values())
    return False


def is_forbidden_placeholder(val: Any) -> bool:
    return isinstance(val, str) and val.strip().lower() in FORBIDDEN_PLACEHOLDERS


def _validate_metric_definition(
    md: Any, label: str, errors: List[str], *, formal_gate: bool = False
) -> Optional[str]:
    """Validate metric_definition (dict required at formal gates; str/dict/None otherwise)."""
    if md is None:
        return None
    if isinstance(md, str):
        if formal_gate:
            errors.append(
                f"{label} must be a non-empty object (with primary_metric/window/unit) at formal gate, got string"
            )
            return None
        s = md.strip()
        if not s or is_forbidden_placeholder(s):
            errors.append(f"{label} must be a non-empty non-placeholder string")
            return None
        return s.lower()
    if not isinstance(md, Mapping) or not md:
        errors.append(f"{label} must be a non-empty object, non-empty string, or null")
        return None
    found_names: List[Tuple[str, str]] = []
    non_empty_leaf = False
    for k, v in md.items():
        if not isinstance(k, str) or not k.strip():
            errors.append(f"{label} contains empty or non-string key")
            continue
        if k in METRIC_NAME_KEYS:
            if not isinstance(v, str) or not v.strip() or is_forbidden_placeholder(v):
                errors.append(f"{label}.{k} must be a non-empty string, got {v!r}")
            else:
                found_names.append((k, v.strip().lower()))
                non_empty_leaf = True
        elif v is not None:
            if isinstance(v, str):
                if v.strip() and not is_forbidden_placeholder(v):
                    non_empty_leaf = True
            else:
                non_empty_leaf = True
    if len({n for _, n in found_names}) > 1:
        errors.append(f"{label} has conflicting metric name aliases: {found_names}")
    if not non_empty_leaf:
        errors.append(f"{label} must contain at least one non-empty value")
    return found_names[0][1] if found_names else None


def _inspect_observed_ctx(val: Any, label: str, errors: List[str]) -> List[int]:
    """Parse observed context_length: positive int or mapping of positive ints."""
    if is_pos_int(val):
        return [val]
    if isinstance(val, Mapping) and val:
        out: List[int] = []
        for k, v in val.items():
            if is_pos_int(v):
                out.append(v)
            elif isinstance(v, Mapping) and v:
                for sk, sv in v.items():
                    if is_pos_int(sv):
                        out.append(sv)
                    else:
                        errors.append(f"{label}.{k}.{sk} must be a positive integer, got {sv!r}")
            else:
                errors.append(f"{label}.{k} must be a positive integer or mapping, got {v!r}")
        return out
    errors.append(f"{label} must be a positive integer or mapping of positive integers, got {val!r}")
    return []


def _inspect_observed_conc(
    val: Any, scope: str, label: str, errors: List[str]
) -> Optional[int]:
    """Parse observed concurrency: pos int, flat list[pos int], or role->int/list/inst->int."""
    if is_pos_int(val):
        return val
    if isinstance(val, list) and val:
        nums: List[int] = []
        for idx, item in enumerate(val):
            if not is_pos_int(item):
                errors.append(f"{label}[{idx}] must be a positive integer (nested lists forbidden), got {item!r}")
                return None
            nums.append(item)
        return sum(nums) if scope == "per_role" else min(nums)
    if isinstance(val, Mapping) and val:
        per_role_vals: List[int] = []
        per_inst_vals: List[int] = []
        for role, rv in val.items():
            if is_pos_int(rv):
                per_role_vals.append(rv)
                per_inst_vals.append(rv)
            elif isinstance(rv, list) and rv:
                role_nums: List[int] = []
                for idx, item in enumerate(rv):
                    if not is_pos_int(item):
                        errors.append(
                            f"{label}.{role}[{idx}] must be a positive integer (nested lists forbidden), got {item!r}"
                        )
                        return None
                    role_nums.append(item)
                per_role_vals.append(sum(role_nums))
                per_inst_vals.extend(role_nums)
            elif isinstance(rv, Mapping) and rv:
                inst_nums: List[int] = []
                for ik, iv in rv.items():
                    if not is_pos_int(iv):
                        errors.append(f"{label}.{role}.{ik} must be a positive integer, got {iv!r}")
                        return None
                    inst_nums.append(iv)
                per_role_vals.append(sum(inst_nums))
                per_inst_vals.extend(inst_nums)
            else:
                errors.append(f"{label}.{role} has invalid concurrency shape: {rv!r}")
                return None
        if scope == "per_role":
            return min(per_role_vals) if per_role_vals else None
        return min(per_inst_vals) if per_inst_vals else None
    errors.append(f"{label} must be positive int, flat list of pos ints, or role mapping, got {val!r}")
    return None


def check_target_thresholds(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluate target scenario thresholds separately from structural validity.

    Ensures a proven target-threshold failure (e.g. 64K vs 256K min_context_length)
    is always preserved as an explicit failure fact instead of being silently dropped.
    """
    tc = data.get("target_constraints")
    if not isinstance(tc, Mapping):
        return {"applicable": False, "passed": None, "proven_failed": False, "failures": [], "missing": []}
    purpose = tc.get("purpose")
    if purpose != "target":
        return {"applicable": False, "passed": None, "proven_failed": False, "failures": [], "missing": []}

    fields = data.get("fields") if isinstance(data.get("fields"), Mapping) else {}
    failures: List[str] = []
    missing: List[str] = []
    min_ctx = tc.get("min_context_length")
    if is_pos_int(min_ctx):
        ctx_field = fields.get("runtime.context_length")
        if isinstance(ctx_field, Mapping) and ctx_field.get("status") == "verified":
            parse_errs: List[str] = []
            vals = _inspect_observed_ctx(ctx_field.get("observed"), "runtime.context_length", parse_errs)
            if parse_errs:
                failures.extend(parse_errs)
            elif vals and min(vals) < min_ctx:
                failures.append(
                    f"verified runtime.context_length ({min(vals)}) < target min_context_length ({min_ctx})"
                )
        else:
            missing.append("缺少实测上下文长度（请附带 --server-log 以核验 runtime.context_length）")

    target_conc = tc.get("target_concurrency")
    scope = tc.get("target_concurrency_scope") or "per_role"
    if is_pos_int(target_conc):
        conc_keys = (
            "runtime.max_running_requests",
            "runtime.concurrency",
            "runtime.target_concurrency",
            "runtime.parallelism.max-running-requests",
        )
        matched = None
        for ck in conc_keys:
            cf = fields.get(ck)
            if isinstance(cf, Mapping) and cf.get("status") == "verified":
                matched = (ck, cf.get("observed"))
                break
        if matched is None:
            pf = fields.get("runtime.parallelism")
            if isinstance(pf, Mapping) and pf.get("status") == "verified" and isinstance(pf.get("observed"), Mapping):
                obs_p = pf["observed"]
                for nested_k in ("max-running-requests", "max_running_requests", "concurrency"):
                    if obs_p.get(nested_k) is not None:
                        matched = (f"runtime.parallelism.{nested_k}", obs_p[nested_k])
                        break
        if matched is None:
            missing.append("缺少实测并发上限（请核验 runtime.max_running_requests / runtime.parallelism）")
        else:
            ck, obs_val = matched
            parse_errs = []
            eff = _inspect_observed_conc(obs_val, scope, ck, parse_errs)
            if parse_errs:
                failures.extend(parse_errs)
            elif eff is not None and eff < target_conc:
                failures.append(f"verified {ck} effective ({eff}) < target_concurrency ({target_conc})")

    return {
        "applicable": True,
        "passed": len(failures) == 0 and len(missing) == 0,
        "proven_failed": len(failures) > 0,
        "failures": failures,
        "missing": missing,
    }


def validate_manifest(
    data: Any,
    *,
    formal_gate: bool = False,
    require_question: bool = False,
    allow_target_threshold_failure_record: bool = False,
) -> Dict[str, Any]:
    """Validate a manifest v1 object with strict contract parity and formal-gate checks."""
    errors: List[str] = []
    warnings: List[str] = []
    if not isinstance(data, Mapping):
        return {"valid": False, "errors": ["manifest root must be a JSON object"], "warnings": []}

    # schema_version (strict int, reject bool)
    sv = data.get("schema_version")
    if isinstance(sv, bool) or sv != SCHEMA_VERSION:
        errors.append(f"schema_version must be integer {SCHEMA_VERSION}, got {sv!r}")

    run_id = data.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        errors.append("run_id must be a non-empty string")

    mode = data.get("mode")
    if not isinstance(mode, str) or mode not in VALID_MANIFEST_MODES:
        errors.append(f"mode must be one of {VALID_MANIFEST_MODES}, got {mode!r}")

    # Close P0-04 bypass: reject top-level misplaced `purpose` at formal gates (or conflict anywhere)
    has_top_purpose = "purpose" in data and data.get("purpose") is not None
    tc = data.get("target_constraints")
    if has_top_purpose:
        if formal_gate:
            errors.append(
                "misplaced top-level 'purpose' is forbidden at formal gate; use target_constraints.purpose"
            )
        elif isinstance(tc, Mapping) and tc.get("purpose") is not None and tc.get("purpose") != data.get("purpose"):
            errors.append("conflicting top-level 'purpose' and 'target_constraints.purpose'")

    # Question check
    question = data.get("question")
    if question is not None and (not isinstance(question, str) or not question.strip()):
        errors.append("question must be a non-empty string or null")
    if require_question and (not isinstance(question, str) or not question.strip()):
        errors.append("question is required")

    # time_range
    tr = data.get("time_range")
    tr_start: Optional[datetime] = None
    tr_end: Optional[datetime] = None
    if tr is not None:
        if not isinstance(tr, Mapping):
            errors.append("time_range must be an object or null")
        else:
            if tr.get("start") is not None:
                try:
                    tr_start = parse_rfc3339(tr["start"])
                except ValueError as exc:
                    errors.append(f"time_range.start: {exc}")
            if tr.get("end") is not None:
                try:
                    tr_end = parse_rfc3339(tr["end"])
                except ValueError as exc:
                    errors.append(f"time_range.end: {exc}")
            if tr_start and tr_end and tr_end < tr_start:
                errors.append("time_range.end must be >= time_range.start")

    # metric_definition
    _validate_metric_definition(data.get("metric_definition"), "metric_definition", errors, formal_gate=formal_gate)

    # cache_mode
    cache_mode = data.get("cache_mode")
    if cache_mode is not None and cache_mode not in VALID_CACHE_MODES:
        errors.append(f"cache_mode must be one of {VALID_CACHE_MODES} or null, got {cache_mode!r}")

    # rule_bundle
    rb = data.get("rule_bundle")
    if rb is not None:
        if not isinstance(rb, Mapping):
            errors.append("rule_bundle must be an object or null")
        else:
            rv, rs = rb.get("version"), rb.get("sha256")
            if (rv is None) != (rs is None):
                errors.append("rule_bundle.version and rule_bundle.sha256 must both be null or both non-empty")
            elif rv is not None:
                if not isinstance(rv, str) or not rv.strip():
                    errors.append("rule_bundle.version must be a non-empty string")
                if not isinstance(rs, str) or not HEX64_RE.match(rs):
                    errors.append(f"rule_bundle.sha256 must be 64 hex chars, got {rs!r}")

    # target_constraints
    purpose: Optional[str] = None
    if tc is None:
        if formal_gate:
            errors.append("formal gate requires target_constraints with explicit purpose")
    elif not isinstance(tc, Mapping):
        errors.append("target_constraints must be an object or null")
    else:
        purpose = tc.get("purpose")
        if purpose is not None and purpose not in VALID_PURPOSES:
            errors.append(f"target_constraints.purpose must be one of {VALID_PURPOSES} or null, got {purpose!r}")
        if formal_gate and purpose not in VALID_PURPOSES:
            errors.append("formal gate requires explicit target_constraints.purpose ('target' or 'smoke')")
        min_ctx = tc.get("min_context_length")
        if min_ctx is not None and not is_pos_int(min_ctx):
            errors.append(f"target_constraints.min_context_length must be positive integer, got {min_ctx!r}")
        if purpose == "target" and not is_pos_int(min_ctx):
            errors.append("target_constraints.purpose='target' requires positive integer min_context_length")
        t_conc = tc.get("target_concurrency")
        if t_conc is not None and not is_pos_int(t_conc):
            errors.append(f"target_constraints.target_concurrency must be positive integer, got {t_conc!r}")
        t_scope = tc.get("target_concurrency_scope")
        if t_scope is not None and t_scope not in VALID_CONCURRENCY_SCOPES:
            errors.append(
                f"target_constraints.target_concurrency_scope must be one of {VALID_CONCURRENCY_SCOPES}, got {t_scope!r}"
            )

    # fields
    fields = data.get("fields")
    verified_count = 0
    if not isinstance(fields, Mapping):
        errors.append("fields must be an object")
    else:
        for fkey, fobj in fields.items():
            if not isinstance(fkey, str) or not fkey.strip():
                errors.append("fields contains empty key")
                continue
            if not isinstance(fobj, Mapping):
                errors.append(f"fields.{fkey} must be an object")
                continue
            status = fobj.get("status")
            if status not in VALID_FIELD_STATUSES:
                errors.append(f"fields.{fkey}.status invalid: {status!r}")
                continue
            if contains_unknown_sentinel(fobj.get("requested")):
                errors.append(f"fields.{fkey}.requested must not contain literal 'unknown'")
            if contains_unknown_sentinel(fobj.get("observed")):
                errors.append(f"fields.{fkey}.observed must not contain literal 'unknown'")
            obs = fobj.get("observed")
            ev_list = fobj.get("evidence")
            if status == "verified":
                verified_count += 1
                if obs is None:
                    errors.append(f"fields.{fkey}: status='verified' requires non-null observed")
                if not isinstance(ev_list, list) or not ev_list:
                    errors.append(f"fields.{fkey}: status='verified' requires non-empty evidence list")
                else:
                    has_in_window_runtime = False
                    for idx, ev in enumerate(ev_list):
                        if not isinstance(ev, Mapping):
                            errors.append(f"fields.{fkey}.evidence[{idx}] must be an object")
                            continue
                        ep, el = ev.get("path"), ev.get("locator")
                        if not isinstance(ep, str) or not ep.strip() or is_forbidden_placeholder(ep):
                            errors.append(f"fields.{fkey}.evidence[{idx}].path invalid")
                        if not isinstance(el, str) or not el.strip() or is_forbidden_placeholder(el):
                            errors.append(f"fields.{fkey}.evidence[{idx}].locator invalid")
                        ek = ev.get("kind", "runtime")
                        if ek not in VALID_EVIDENCE_KINDS:
                            errors.append(f"fields.{fkey}.evidence[{idx}].kind invalid: {ek!r}")
                            continue
                        if ek == "frozen_input" and not fkey.startswith(FROZEN_INPUT_ALLOWED_PREFIXES):
                            errors.append(
                                f"fields.{fkey}.evidence[{idx}]: kind='frozen_input' forbidden for dynamic field"
                            )
                        ets_raw = ev.get("timestamp")
                        if ets_raw is not None:
                            try:
                                ets = parse_rfc3339(ets_raw)
                            except ValueError as exc:
                                errors.append(f"fields.{fkey}.evidence[{idx}].timestamp: {exc}")
                                continue
                            if tr_end is not None and ets > tr_end:
                                errors.append(
                                    f"fields.{fkey}.evidence[{idx}].timestamp ({ets_raw}) > time_range.end (backfill forbidden)"
                                )
                            if ek == "runtime" and tr_start is not None and ets < tr_start:
                                errors.append(
                                    f"fields.{fkey}.evidence[{idx}].timestamp ({ets_raw}) < time_range.start (pre-run snapshot forbidden as runtime evidence)"
                                )
                            if ek == "runtime":
                                in_start = tr_start is None or ets >= tr_start
                                in_end = tr_end is None or ets <= tr_end
                                if in_start and in_end:
                                    has_in_window_runtime = True
                        elif ek == "runtime" and (tr_start is not None or tr_end is not None):
                            errors.append(
                                f"fields.{fkey}.evidence[{idx}]: runtime evidence requires timestamp when time_range is set"
                            )
                    if (tr_start is not None or tr_end is not None) and not fkey.startswith(
                        FROZEN_INPUT_ALLOWED_PREFIXES
                    ):
                        if not has_in_window_runtime:
                            errors.append(
                                f"fields.{fkey}: verified dynamic field needs at least one in-window runtime timestamp"
                            )
            elif status in ("unknown", "declared"):
                if obs is not None:
                    errors.append(f"fields.{fkey}: status={status!r} must have observed=null")
            elif status == "not_applicable":
                if obs is not None:
                    errors.append(f"fields.{fkey}: status='not_applicable' must have observed=null")
                note = fobj.get("note")
                if not isinstance(note, str) or not note.strip():
                    errors.append(f"fields.{fkey}: status='not_applicable' requires non-empty note")

    # comparison_verdict checks
    cv = data.get("comparison_verdict")
    if cv is not None and cv not in VALID_COMPARISON_VERDICTS:
        errors.append(f"comparison_verdict must be one of {VALID_COMPARISON_VERDICTS} or null, got {cv!r}")

    obs_changes = data.get("observed_changes") or []
    miss_ev = data.get("missing_evidence") or []
    limitations = data.get("limitations") or []
    if cv == "suitable_for_target_comparison":
        if mode not in ("observed", "reconstructed"):
            errors.append("suitable_for_target_comparison requires mode in ('observed', 'reconstructed')")
        if verified_count < 1:
            errors.append("suitable_for_target_comparison requires at least one verified field")
        if obs_changes:
            errors.append("suitable_for_target_comparison requires empty observed_changes")
        if miss_ev:
            errors.append("suitable_for_target_comparison requires empty missing_evidence")
        if cache_mode not in EXPLICIT_CACHE_MODES:
            errors.append(f"suitable_for_target_comparison requires explicit cache_mode in {EXPLICIT_CACHE_MODES}")
        if tr_start is None or tr_end is None:
            errors.append("suitable_for_target_comparison requires bounded time_range (start and end)")
        if data.get("metric_definition") is None:
            errors.append("suitable_for_target_comparison requires non-empty metric_definition")
        b_id, c_id = data.get("baseline_run_id"), data.get("candidate_run_id")
        if not (isinstance(b_id, str) and b_id.strip() and isinstance(c_id, str) and c_id.strip() and b_id != c_id):
            errors.append("suitable_for_target_comparison requires distinct non-empty baseline_run_id and candidate_run_id")
        if purpose == "smoke":
            errors.append("purpose='smoke' cannot be suitable_for_target_comparison")
        thresh = check_target_thresholds(data)
        if thresh["applicable"] and not thresh["passed"]:
            errors.extend(thresh["failures"])
            errors.extend(thresh["missing"])
    elif cv == "insufficient_evidence":
        if not miss_ev:
            errors.append("comparison_verdict='insufficient_evidence' requires non-empty missing_evidence")
    elif cv == "descriptive_only":
        if not (obs_changes or miss_ev or limitations):
            errors.append("comparison_verdict='descriptive_only' requires reason in observed_changes, missing_evidence, or limitations")

    # Check target thresholds when observed/reconstructed target (unless caller preserves failure separately)
    thresh_res = check_target_thresholds(data)
    if (
        not allow_target_threshold_failure_record
        and mode in ("observed", "reconstructed")
        and cv == "suitable_for_target_comparison"
        and thresh_res["applicable"]
        and not thresh_res["passed"]
    ):
        for f in list(thresh_res["failures"]) + list(thresh_res["missing"]):
            if f not in errors:
                errors.append(f)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "target_thresholds": thresh_res,
    }


def validate_evidence_cases(cases: Any) -> Dict[str, Any]:
    """Validate an evidence.v1 cases array against acceptance-contract v1."""
    errors: List[str] = []
    if not isinstance(cases, list) or not cases:
        return {"valid": False, "errors": ["cases must be a non-empty array"]}
    seen_ids = set()
    dup_ids: List[str] = []
    for idx, c in enumerate(cases):
        prefix = f"cases[{idx}]"
        if not isinstance(c, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        cid = c.get("case_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"{prefix}.case_id must be a non-empty string")
        elif cid in seen_ids:
            dup_ids.append(cid)
        else:
            seen_ids.add(cid)
        scope = c.get("scope")
        if scope not in VALID_CASE_SCOPES:
            errors.append(f"{prefix}.scope must be one of {VALID_CASE_SCOPES}")
        if "execution_error" not in c:
            errors.append(f"{prefix}.execution_error is a required key")
        elif c["execution_error"] is not None and (
            not isinstance(c["execution_error"], str) or not c["execution_error"].strip()
        ):
            errors.append(f"{prefix}.execution_error must be non-empty string or null")
        trig = c.get("trigger")
        if not isinstance(trig, Mapping):
            errors.append(f"{prefix}.trigger must be an object")
        else:
            if not is_pos_int(trig.get("required")):
                errors.append(f"{prefix}.trigger.required must be int >= 1")
            if not is_nonneg_int(trig.get("observed")):
                errors.append(f"{prefix}.trigger.observed must be int >= 0")
            tev = trig.get("evidence")
            if not isinstance(tev, str) or not tev.strip() or is_forbidden_placeholder(tev):
                errors.append(f"{prefix}.trigger.evidence invalid")
        sigs = c.get("signals")
        sig_names = set()
        if not isinstance(sigs, list) or not sigs:
            errors.append(f"{prefix}.signals must be a non-empty array")
        else:
            for sidx, s in enumerate(sigs):
                if not isinstance(s, Mapping):
                    errors.append(f"{prefix}.signals[{sidx}] must be an object")
                    continue
                sn = s.get("name")
                if not isinstance(sn, str) or not sn.strip() or sn in sig_names:
                    errors.append(f"{prefix}.signals[{sidx}].name missing or duplicate")
                else:
                    sig_names.add(sn)
                if not isinstance(s.get("available"), bool) or not isinstance(s.get("valid"), bool):
                    errors.append(f"{prefix}.signals[{sidx}] available/valid must be bool")
                sev = s.get("evidence")
                if not isinstance(sev, str) or not sev.strip() or is_forbidden_placeholder(sev):
                    errors.append(f"{prefix}.signals[{sidx}].evidence invalid")
        asserts = c.get("assertions")
        anames = set()
        if not isinstance(asserts, list) or not asserts:
            errors.append(f"{prefix}.assertions must be a non-empty array")
        else:
            for aidx, a in enumerate(asserts):
                if not isinstance(a, Mapping):
                    errors.append(f"{prefix}.assertions[{aidx}] must be an object")
                    continue
                an = a.get("name")
                if not isinstance(an, str) or not an.strip() or an in anames:
                    errors.append(f"{prefix}.assertions[{aidx}].name missing or duplicate")
                else:
                    anames.add(an)
                if a.get("passed") is not None and not isinstance(a.get("passed"), bool):
                    errors.append(f"{prefix}.assertions[{aidx}].passed must be bool or null")
                aev = a.get("evidence")
                if not isinstance(aev, str) or not aev.strip() or is_forbidden_placeholder(aev):
                    errors.append(f"{prefix}.assertions[{aidx}].evidence invalid")
                reqs = a.get("requires")
                if not isinstance(reqs, list) or not reqs:
                    errors.append(f"{prefix}.assertions[{aidx}].requires must be non-empty list")
                else:
                    for r in reqs:
                        if r not in sig_names:
                            errors.append(f"{prefix}.assertions[{aidx}].requires references unknown signal {r!r}")
        comp = c.get("comparability")
        if comp is not None and comp not in VALID_CASE_COMPARABILITIES:
            errors.append(f"{prefix}.comparability invalid: {comp!r}")
        ctype = c.get("comparison_type")
        if ctype is not None and ctype not in VALID_COMPARISON_TYPES:
            errors.append(f"{prefix}.comparison_type invalid: {ctype!r}")
    if dup_ids:
        errors.append(f"duplicate case_id(s): {sorted(set(dup_ids))}")
    return {"valid": len(errors) == 0, "errors": errors, "duplicate_case_ids": sorted(set(dup_ids))}


def validate_raw_input_records(
    submitted: Optional[Sequence[Mapping[str, Any]]],
    requests: Sequence[Mapping[str, Any]],
    events: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate raw_input.v1 structural & four-tier identity invariants."""
    errors: List[str] = []
    if submitted is not None:
        for idx, rec in enumerate(submitted):
            if not isinstance(rec, Mapping):
                errors.append(f"submitted[{idx}] must be object")
                continue
            if rec.get("schema_version") != SCHEMA_VERSION or isinstance(rec.get("schema_version"), bool):
                errors.append(f"submitted[{idx}].schema_version must be {SCHEMA_VERSION}")
            for k in ("run_attempt_id", "request_id"):
                if not isinstance(rec.get(k), str) or not rec[k].strip():
                    errors.append(f"submitted[{idx}].{k} must be non-empty string")
            if not is_pos_int(rec.get("request_attempt_id")):
                errors.append(f"submitted[{idx}].request_attempt_id must be int >= 1")
            if not isinstance(rec.get("is_warmup"), bool):
                errors.append(f"submitted[{idx}].is_warmup must be bool")
            if not is_nonneg_int(rec.get("planned_at_ns")):
                errors.append(f"submitted[{idx}].planned_at_ns must be int >= 0")
            if rec.get("dispatch_status") not in VALID_DISPATCH_STATUSES:
                errors.append(f"submitted[{idx}].dispatch_status invalid: {rec.get('dispatch_status')!r}")
            elif rec.get("dispatch_status") == "dispatched" and not is_nonneg_int(rec.get("dispatched_at_ns")):
                errors.append(f"submitted[{idx}].dispatched_at_ns required when dispatched")

    for idx, rec in enumerate(requests):
        if not isinstance(rec, Mapping):
            errors.append(f"requests[{idx}] must be object")
            continue
        if rec.get("schema_version") != SCHEMA_VERSION or isinstance(rec.get("schema_version"), bool):
            errors.append(f"requests[{idx}].schema_version must be {SCHEMA_VERSION}")
        for k in ("run_attempt_id", "request_id", "source_locator"):
            if not isinstance(rec.get(k), str) or not rec[k].strip():
                errors.append(f"requests[{idx}].{k} must be non-empty string")
        if not is_pos_int(rec.get("request_attempt_id")):
            errors.append(f"requests[{idx}].request_attempt_id must be int >= 1")
        if rec.get("status") not in VALID_RAW_STATUSES:
            errors.append(f"requests[{idx}].status invalid: {rec.get('status')!r}")
        if rec.get("clock") not in VALID_CLOCKS or rec.get("time_unit") not in VALID_TIME_UNITS:
            errors.append(f"requests[{idx}] must use clock='monotonic' and time_unit='ns'")
        if not is_nonneg_int(rec.get("submitted_at_ns")) or not is_nonneg_int(rec.get("completed_at_ns")):
            errors.append(f"requests[{idx}] submitted_at_ns and completed_at_ns must be int >= 0")
        elif rec["completed_at_ns"] < rec["submitted_at_ns"]:
            errors.append(f"requests[{idx}] completed_at_ns < submitted_at_ns")
        ft_ns = rec.get("first_token_at_ns")
        if ft_ns is not None:
            if not is_nonneg_int(ft_ns):
                errors.append(f"requests[{idx}].first_token_at_ns must be int >= 0 or null")
            elif is_nonneg_int(rec.get("submitted_at_ns")) and ft_ns < rec["submitted_at_ns"]:
                errors.append(f"requests[{idx}] first_token_at_ns < submitted_at_ns")
        for tok_k in ("prompt_tokens", "output_tokens", "cached_tokens"):
            tv = rec.get(tok_k)
            if tv is not None and not is_nonneg_int(tv):
                errors.append(f"requests[{idx}].{tok_k} must be non-negative int or null, got {tv!r}")

    if events is not None:
        last_seq: Dict[Tuple[str, str, int], int] = {}
        for idx, rec in enumerate(events):
            if not isinstance(rec, Mapping):
                errors.append(f"events[{idx}] must be object")
                continue
            ra, rq, rat = rec.get("run_attempt_id"), rec.get("request_id"), rec.get("request_attempt_id")
            if not (isinstance(ra, str) and ra.strip() and isinstance(rq, str) and rq.strip() and is_pos_int(rat)):
                errors.append(f"events[{idx}] invalid identity triple")
                continue
            seq = rec.get("event_seq")
            if not is_nonneg_int(seq):
                errors.append(f"events[{idx}].event_seq must be int >= 0")
                continue
            key = (ra, rq, rat)
            if key in last_seq and seq <= last_seq[key]:
                errors.append(f"events[{idx}].event_seq not strictly increasing for {key}")
            last_seq[key] = seq
            if not is_nonneg_int(rec.get("ts_ns")) or not is_nonneg_int(rec.get("delta_tokens")):
                errors.append(f"events[{idx}] ts_ns and delta_tokens must be int >= 0")
            if rec.get("granularity") not in VALID_EVENT_GRANULARITIES:
                errors.append(f"events[{idx}].granularity invalid: {rec.get('granularity')!r}")

    return {"valid": len(errors) == 0, "errors": errors}
