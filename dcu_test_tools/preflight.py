"""Restricted declarative deployment-preflight engine.

Security & correctness invariants:
  - NO eval(), NO exec(), NO arbitrary regex, NO shell execution
  - Bounded AST depth (MAX_AST_DEPTH = 4) over strict comparison/set/semver/length ops
  - Mandatory rule lifecycle metadata (rule_id, applies_to, verified_date, evidence, severity, expiry_condition)
  - Rejects duplicate rule_id across bundles
  - Enforces plan.required_rule_bundles completeness, min_version, and expected_sha256
  - Deterministic combined digest over [{"bundle_id", "version", "sha256"}] in frozen order
  - Missing env fields return 'indeterminate' (never false PASS)
  - Public export redacts private rule details (evidence/message/remediation) to prevent leaks
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .spec import EXIT_BLOCKED, EXIT_READY, canonical_sha256_hex
from .workspace import read_json

MAX_AST_DEPTH = 4
ALLOWED_OPS = {
    "all",
    "any",
    "not",
    "eq",
    "ne",
    "in",
    "not_in",
    "lt",
    "le",
    "gt",
    "ge",
    "semver_lt",
    "semver_ge",
    "exists",
    "len_gt",
    "len_le",
}
REQUIRED_RULE_KEYS = (
    "rule_id",
    "title",
    "severity",
    "applies_to",
    "verified_date",
    "evidence",
    "expiry_condition",
    "when",
    "message",
    "remediation",
)
SEMVER_RE = re.compile(r"^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?")
DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _parse_semver(val: Any) -> Optional[Tuple[int, int, int]]:
    if not isinstance(val, str):
        return None
    m = SEMVER_RE.match(val.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0))


def _resolve_path(ctx: Mapping[str, Any], dotted: str) -> Tuple[bool, Any]:
    cur: Any = ctx
    for part in dotted.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _validate_ast(node: Any, depth: int = 0) -> None:
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"Rule expression exceeds max AST depth {MAX_AST_DEPTH}")
    if not isinstance(node, Mapping) or "op" not in node:
        raise ValueError("Rule expression node must be an object with 'op'")
    op = node["op"]
    if op not in ALLOWED_OPS:
        raise ValueError(f"Forbidden or unknown preflight rule op: {op!r}")
    if op in ("all", "any"):
        args = node.get("args")
        if not isinstance(args, list) or not args:
            raise ValueError(f"op={op!r} requires non-empty 'args' list")
        for sub in args:
            _validate_ast(sub, depth + 1)
    elif op == "not":
        _validate_ast(node.get("arg"), depth + 1)
    else:
        fld = node.get("field")
        if not isinstance(fld, str) or not fld.strip():
            raise ValueError(f"op={op!r} requires non-empty 'field'")
        if op != "exists" and "value" not in node:
            raise ValueError(f"op={op!r} requires 'value'")
        if op in ("in", "not_in") and not isinstance(node.get("value"), list):
            raise ValueError(f"op={op!r} requires 'value' to be a list")


def _eval_ast(node: Mapping[str, Any], ctx: Mapping[str, Any]) -> Optional[bool]:
    """Return True (condition matched / violation), False (clean), or None (indeterminate due to missing input)."""
    op = node["op"]
    if op == "all":
        results = [_eval_ast(sub, ctx) for sub in node["args"]]
        if any(r is False for r in results):
            return False
        if any(r is None for r in results):
            return None
        return True
    if op == "any":
        results = [_eval_ast(sub, ctx) for sub in node["args"]]
        if any(r is True for r in results):
            return True
        if any(r is None for r in results):
            return None
        return False
    if op == "not":
        inner = _eval_ast(node["arg"], ctx)
        return None if inner is None else (not inner)

    found, actual = _resolve_path(ctx, node["field"])
    if op == "exists":
        return found and actual is not None
    if not found or actual is None:
        return None

    expected = node["value"]
    if op == "eq":
        return actual == expected
    if op == "ne":
        return actual != expected
    if op == "in":
        return actual in expected
    if op == "not_in":
        return actual not in expected
    if op in ("lt", "le", "gt", "ge"):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return None
        if isinstance(expected, bool) or not isinstance(expected, (int, float)):
            return None
        if op == "lt":
            return actual < expected
        if op == "le":
            return actual <= expected
        if op == "gt":
            return actual > expected
        return actual >= expected
    if op in ("semver_lt", "semver_ge"):
        av, ev = _parse_semver(actual), _parse_semver(expected)
        if av is None or ev is None:
            return None
        return av < ev if op == "semver_lt" else av >= ev
    if op in ("len_gt", "len_le"):
        if not isinstance(actual, (str, list, dict)):
            return None
        if not isinstance(expected, int) or isinstance(expected, bool):
            return None
        actual_len = len(actual.encode("utf-8")) if isinstance(actual, str) else len(actual)
        return actual_len > expected if op == "len_gt" else actual_len <= expected
    return None


def compute_bundle_sha256(bundle: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 of a rule bundle excluding its own top-level 'sha256' key."""
    stripped = {k: v for k, v in bundle.items() if k != "sha256"}
    return canonical_sha256_hex(stripped)


def compute_combined_bundle_digest(ordered_entries: Sequence[Mapping[str, str]]) -> str:
    """Compute canonical SHA-256 over strictly ordered [{'bundle_id','version','sha256'}]."""
    payload = [
        {
            "bundle_id": str(item["bundle_id"]),
            "version": str(item["version"]),
            "sha256": str(item["sha256"]),
        }
        for item in ordered_entries
    ]
    return canonical_sha256_hex(payload)


def _is_expired(rule: Mapping[str, Any], today: date) -> bool:
    if rule.get("expired") is True:
        return True
    exp_date = rule.get("expires_after")
    if isinstance(exp_date, str):
        m = DATE_RE.match(exp_date.strip())
        if m:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if today > d:
                return True
    return False


def _rule_applicable(rule: Mapping[str, Any], ctx: Mapping[str, Any]) -> bool:
    applies = rule.get("applies_to")
    if not isinstance(applies, Mapping) or not applies:
        return True
    for k, expected in applies.items():
        if k == "all" and expected is True:
            continue
        found, actual = _resolve_path(ctx, k)
        if not found or actual is None:
            return False  # Framework/target selector missing -> rule does not apply (never misfire across stacks)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def load_and_validate_bundle(path: Path) -> Dict[str, Any]:
    """Load and strictly validate a rule bundle JSON file."""
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise ValueError(f"Rule bundle must be JSON object: {path}")
    for key in ("bundle_id", "version", "rules"):
        if key not in data:
            raise ValueError(f"Rule bundle missing required key {key!r}: {path}")
    if not isinstance(data["bundle_id"], str) or not data["bundle_id"].strip():
        raise ValueError(f"bundle_id must be non-empty string: {path}")
    if not isinstance(data["version"], str) or not data["version"].strip():
        raise ValueError(f"version must be non-empty string: {path}")
    if not isinstance(data["rules"], list):
        raise ValueError(f"rules must be a list: {path}")

    computed_sha = compute_bundle_sha256(data)
    declared_sha = data.get("sha256")
    if declared_sha is not None and declared_sha != computed_sha:
        raise ValueError(
            f"Rule bundle {data['bundle_id']!r} sha256 mismatch: declared={declared_sha}, computed={computed_sha}"
        )

    for idx, rule in enumerate(data["rules"]):
        if not isinstance(rule, Mapping):
            raise ValueError(f"Rule[{idx}] in {path} must be object")
        for rk in REQUIRED_RULE_KEYS:
            val = rule.get(rk)
            if val is None or (isinstance(val, str) and not val.strip()):
                raise ValueError(f"Rule[{idx}] in {data['bundle_id']!r} missing required metadata {rk!r}")
        if rule["severity"] not in ("error", "warn"):
            raise ValueError(f"Rule {rule['rule_id']!r} severity must be 'error' or 'warn'")
        _validate_ast(rule["when"])

    return {
        "bundle_id": data["bundle_id"],
        "version": data["version"],
        "visibility": data.get("visibility", "public"),
        "sha256": computed_sha,
        "rules": list(data["rules"]),
        "source_path": str(path),
    }


def run_preflight(
    *,
    env_snapshot: Mapping[str, Any],
    plan_manifest: Mapping[str, Any],
    rule_paths: Sequence[Path],
    public_export: bool = False,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """Evaluate ordered rule bundles against env_snapshot + plan_manifest."""
    cur_date = today or datetime.now(timezone.utc).date()
    loaded_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_loaded: List[Dict[str, Any]] = []
    seen_rule_ids: Dict[str, str] = {}
    error_records: List[Tuple[str, str]] = []

    for rp in rule_paths:
        try:
            bundle = load_and_validate_bundle(rp)
        except Exception as exc:
            error_records.append(("BUNDLE_LOAD_ERROR", f"bundle_load_error: {exc}"))
            continue
        bid = bundle["bundle_id"]
        if bid in loaded_by_id:
            error_records.append(("DUPLICATE_BUNDLE_ID", f"duplicate bundle_id loaded: {bid!r}"))
            continue
        for rule in bundle["rules"]:
            rid = rule["rule_id"]
            if rid in seen_rule_ids:
                error_records.append(
                    ("DUPLICATE_RULE_ID", f"duplicate rule_id {rid!r} across {seen_rule_ids[rid]!r} and {bid!r}")
                )
            else:
                seen_rule_ids[rid] = bid
        loaded_by_id[bid] = bundle
        ordered_loaded.append(bundle)

    # Check plan.required_rule_bundles completeness, version & expected_sha256
    req_list = plan_manifest.get("required_rule_bundles") or []
    ordered_for_digest: List[Dict[str, str]] = []
    included_ids = set()
    for req in req_list:
        if not isinstance(req, Mapping):
            continue
        bid = str(req.get("bundle_id") or "")
        min_ver = req.get("min_version")
        exp_sha = req.get("expected_sha256")
        if bid not in loaded_by_id:
            error_records.append(
                ("MISSING_REQUIRED_RULE_BUNDLE", f"missing_required_rule_bundle: {bid!r} (min_version={min_ver!r})")
            )
            continue
        b = loaded_by_id[bid]
        if min_ver is not None:
            av, mv = _parse_semver(b["version"]), _parse_semver(str(min_ver))
            if av is None or mv is None or av < mv:
                error_records.append(
                    ("RULE_BUNDLE_VERSION_TOO_OLD", f"rule_bundle_version_too_old: {bid!r} got {b['version']} < {min_ver}")
                )
        if exp_sha is not None and b["sha256"] != exp_sha:
            error_records.append(
                ("RULE_BUNDLE_SHA256_MISMATCH", f"rule_bundle_sha256_mismatch: {bid!r} expected {exp_sha}, got {b['sha256']}")
            )
        ordered_for_digest.append({"bundle_id": b["bundle_id"], "version": b["version"], "sha256": b["sha256"]})
        included_ids.add(bid)

    for b in ordered_loaded:
        if b["bundle_id"] not in included_ids:
            ordered_for_digest.append({"bundle_id": b["bundle_id"], "version": b["version"], "sha256": b["sha256"]})

    combined_sha = compute_combined_bundle_digest(ordered_for_digest)
    public_ver_parts = [
        f"{('private_bundle' if (public_export and loaded_by_id[e['bundle_id']]['visibility'] != 'public') else e['bundle_id'])}@{e['version']}"
        for e in ordered_for_digest
    ]
    combined_ver = "+".join(public_ver_parts) or "none@0.0.0"

    ctx: Dict[str, Any] = {"env": env_snapshot, "plan": plan_manifest}
    findings: List[Dict[str, Any]] = []
    blocked = len(error_records) > 0

    for b in ordered_loaded:
        is_private = b.get("visibility") != "public"
        for rule in b["rules"]:
            rid = rule["rule_id"]
            sev = rule["severity"]
            if _is_expired(rule, cur_date):
                outcome = "expired"
                if sev == "error":
                    blocked = True
            elif not _rule_applicable(rule, ctx):
                outcome = "not_applicable"
            else:
                ev = _eval_ast(rule["when"], ctx)
                if ev is None:
                    outcome = "indeterminate"
                    if sev == "error":
                        blocked = True
                elif ev is True:
                    outcome = "failed"
                    if sev == "error":
                        blocked = True
                else:
                    outcome = "passed"

            if outcome in ("failed", "indeterminate", "expired"):
                if public_export and is_private:
                    findings.append(
                        {
                            "reason_code": f"PRIVATE_PREFLIGHT_{outcome.upper()}",
                            "severity": sev,
                            "outcome": outcome,
                            "bundle_visibility": "private",
                        }
                    )
                else:
                    findings.append(
                        {
                            "rule_id": rid,
                            "bundle_id": b["bundle_id"],
                            "severity": sev,
                            "outcome": outcome,
                            "message": rule["message"],
                            "remediation": rule["remediation"],
                        }
                    )

    public_errors = (
        [code for code, _ in error_records] if public_export else [detail for _, detail in error_records]
    )
    status = "BLOCKED" if blocked else ("WARN" if findings else "PASS")
    return {
        "schema_version": 1,
        "status": status,
        "exit_code": EXIT_BLOCKED if blocked else EXIT_READY,
        "rule_bundle": {"version": combined_ver, "sha256": combined_sha},
        "bundles": [
            {
                "bundle_id": "private_bundle" if (public_export and loaded_by_id[e["bundle_id"]]["visibility"] != "public") else e["bundle_id"],
                "version": e["version"],
                "sha256": e["sha256"],
            }
            for e in ordered_for_digest
        ],
        "errors": public_errors,
        "findings": findings,
    }
