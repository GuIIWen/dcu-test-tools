"""Single-source contract definitions, deterministic canonical JSON, and schema exporter.

All exported JSON Schema files under schemas/ are generated from the field tables here.
Pure Python 3.8+ standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

SCHEMA_VERSION = 1

# Standardized CLI exit codes
EXIT_READY = 0
EXIT_FAIL = 1
EXIT_INCONCLUSIVE = 2
EXIT_NEEDS_CLARIFICATION = 2
EXIT_BLOCKED = 3
EXIT_CONFLICT = 4

# Default canonical metric units for CLI ergonomics
DEFAULT_METRIC_UNITS: Dict[str, str] = {
    "output_token_throughput": "tok/s",
    "output_tokens_per_s": "tok/s",
    "total_token_throughput": "tok/s",
    "steady_20_80": "tok/s",
    "steady_output_tps": "tok/s",
    "mid_tps": "tok/s",
    "request_throughput": "req/s",
    "input_tpm": "tok/min",
    "success_rate": "ratio",
    "p50_ttft_ms": "ms",
    "mean_ttft_ms": "ms",
    "p90_ttft_ms": "ms",
    "p99_ttft_ms": "ms",
    "p50_tpot_ms": "ms",
    "mean_tpot_ms": "ms",
    "p99_tpot_ms": "ms",
    "p50_e2e_ms": "ms",
    "p99_e2e_ms": "ms",
    "step_ms": "ms",
}

# Default formal winner stability policy (configurable per experiment before freezing)
DEFAULT_MIN_VALID_PAIRS = 2
DEFAULT_MIN_EFFECT_PCT = 1.0

# Manifest v1 enums (strictly aligned with dcu_skill manifest-contract.md)
VALID_MANIFEST_MODES: Tuple[str, ...] = ("planned", "observed", "reconstructed")
VALID_PURPOSES: Tuple[str, ...] = ("target", "smoke")
VALID_CACHE_MODES: Tuple[str, ...] = ("cold", "warm", "mixed", "unknown")
EXPLICIT_CACHE_MODES: Tuple[str, ...] = ("cold", "warm", "mixed")
VALID_FIELD_STATUSES: Tuple[str, ...] = ("verified", "declared", "unknown", "not_applicable")
VALID_EVIDENCE_KINDS: Tuple[str, ...] = ("runtime", "frozen_input")
FROZEN_INPUT_ALLOWED_PREFIXES: Tuple[str, ...] = ("model.", "workload.", "request.")
VALID_COMPARISON_VERDICTS: Tuple[str, ...] = (
    "suitable_for_target_comparison",
    "descriptive_only",
    "insufficient_evidence",
)
VALID_CONCURRENCY_SCOPES: Tuple[str, ...] = ("per_instance", "per_role")
METRIC_NAME_KEYS: Tuple[str, ...] = ("primary_metric", "metric", "name")

# Evidence v1 enums (strictly aligned with dcu_skill acceptance-contract.md)
VALID_CASE_SCOPES: Tuple[str, ...] = ("offline", "live", "historical")
VALID_COMPARISON_TYPES: Tuple[str, ...] = ("single_run", "cross_run")
VALID_CASE_COMPARABILITIES: Tuple[str, ...] = (
    "suitable_for_target_comparison",
    "descriptive_only",
    "insufficient_evidence",
    "not_applicable",
)
FORBIDDEN_PLACEHOLDERS: Tuple[str, ...] = (
    "unknown",
    "tbd",
    "n/a",
    "na",
    "none",
    "null",
    "todo",
    "pending",
)

# Raw input v1 enums
VALID_DISPATCH_STATUSES: Tuple[str, ...] = ("dispatched", "cancelled_before_send")
VALID_RAW_STATUSES: Tuple[str, ...] = ("completed", "failed", "timeout", "aborted")
VALID_CLOCKS: Tuple[str, ...] = ("monotonic",)
VALID_TIME_UNITS: Tuple[str, ...] = ("ns",)
VALID_EVENT_GRANULARITIES: Tuple[str, ...] = (
    "exact_token",
    "periodic_counter",
    "chunk_char_est",
)

# Receipt state machine
VALID_RECEIPT_STATES: Tuple[str, ...] = (
    "launching",
    "running",
    "launch_unknown",
    "completed",
    "failed",
    "aborted",
    "cleanup_pending",
)
TERMINAL_RECEIPT_STATES: Tuple[str, ...] = (
    "completed",
    "failed",
    "aborted",
    "cleanup_pending",
)

# Higher-is-better metric catalog for default ranking direction
LOWER_IS_BETTER_METRICS: Tuple[str, ...] = (
    "p50_ttft_ms",
    "mean_ttft_ms",
    "p90_ttft_ms",
    "p99_ttft_ms",
    "p50_tpot_ms",
    "mean_tpot_ms",
    "p90_tpot_ms",
    "p99_tpot_ms",
    "p50_e2e_ms",
    "mean_e2e_ms",
    "p99_e2e_ms",
    "max_itl_ms",
    "step_ms",
)


def _check_canonical_numbers(obj: Any, path: str = "$") -> None:
    """Validate that numbers have no NaN/Infinity before canonical serialization."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_canonical_numbers(item, f"{path}[{idx}]")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object key must be str at {path}: {k!r}")
            _check_canonical_numbers(v, f"{path}.{k}")
        return
    raise TypeError(f"Unsupported type for canonical JSON at {path}: {type(obj).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Byte-deterministic canonical UTF-8 JSON (no BOM, no trailing newline).

    Rules:
      - UTF-8 code-point sorted object keys (sort_keys=True)
      - Compact separators (",", ":")
      - Non-ASCII preserved literally (ensure_ascii=False)
      - NaN / Infinity forbidden (allow_nan=False)
      - Integers stay integer literals; floats are finite decimal literals
    """
    _check_canonical_numbers(obj)
    text = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_sha256_hex(obj: Any) -> str:
    """Return 64-char lowercase hex SHA-256 of canonical_json_bytes(obj)."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def canonical_sha256(obj: Any) -> str:
    """Return 'sha256:<64-hex>' digest of canonical_json_bytes(obj)."""
    return "sha256:" + canonical_sha256_hex(obj)


def file_sha256_hex(path: Path) -> str:
    """Return raw-byte 64-char lowercase hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    """Return raw-byte 'sha256:<64-hex>' digest of a file."""
    return "sha256:" + file_sha256_hex(path)


def build_manifest_v1_schema() -> Dict[str, Any]:
    """Generate manifest.v1 JSON Schema from the single-source contract tables."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://dcu-test-tools.local/schemas/manifest.v1.schema.json",
        "title": "Experiment Manifest v1",
        "description": "Single-source experiment manifest contract aligned with dcu_skill manifest v1.",
        "type": "object",
        "required": ["schema_version", "run_id", "mode", "fields"],
        "properties": {
            "schema_version": {"type": "integer", "const": SCHEMA_VERSION},
            "run_id": {"type": "string", "minLength": 1},
            "exp_id": {"type": ["string", "null"], "minLength": 1},
            "parent_exp_id": {"type": ["string", "null"], "minLength": 1},
            "mode": {"type": "string", "enum": list(VALID_MANIFEST_MODES)},
            "question": {"type": ["string", "null"], "minLength": 1},
            "baseline_run_id": {"type": ["string", "null"], "minLength": 1},
            "candidate_run_id": {"type": ["string", "null"], "minLength": 1},
            "expected_baseline_profile": {"type": ["string", "null"]},
            "candidate_profile": {"type": ["string", "null"]},
            "intended_variables": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "intended_changes": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "observed_changes": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "workload_hash": {"type": ["string", "null"], "minLength": 1},
            "cache_mode": {"type": ["string", "null"], "enum": list(VALID_CACHE_MODES) + [None]},
            "metric_definition": {
                "type": ["object", "string", "null"],
                "properties": {
                    "primary_metric": {"type": "string", "minLength": 1},
                    "metric": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "window": {"type": "string", "minLength": 1},
                    "unit": {"type": "string", "minLength": 1},
                    "denominator_policy": {"type": "string", "minLength": 1},
                },
            },
            "stop_condition": {"type": ["string", "null"]},
            "stability_policy": {
                "type": ["object", "null"],
                "properties": {
                    "min_valid_pairs": {"type": "integer", "minimum": 1},
                    "min_effect_pct": {"type": "number", "minimum": 0.0},
                    "require_same_direction": {"type": "boolean"},
                    "aggregation": {"type": "string", "enum": ["median"]},
                },
            },
            "target_constraints": {
                "type": ["object", "null"],
                "properties": {
                    "purpose": {"type": ["string", "null"], "enum": list(VALID_PURPOSES) + [None]},
                    "min_context_length": {"type": ["integer", "null"], "minimum": 1},
                    "target_concurrency": {"type": ["integer", "null"], "minimum": 1},
                    "target_concurrency_scope": {
                        "type": ["string", "null"],
                        "enum": list(VALID_CONCURRENCY_SCOPES) + [None],
                    },
                    "required_features": {"type": "array", "items": {"type": "string", "minLength": 1}},
                    "allow_pd_mismatch": {"type": "array", "items": {"type": "string", "minLength": 1}},
                },
            },
            "required_rule_bundles": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["bundle_id", "min_version"],
                    "properties": {
                        "bundle_id": {"type": "string", "minLength": 1},
                        "min_version": {"type": "string", "minLength": 1},
                        "expected_sha256": {"type": ["string", "null"], "pattern": "^[0-9a-fA-F]{64}$"},
                    },
                },
            },
            "frozen_inputs": {
                "type": ["object", "null"],
                "properties": {
                    "baseline_exp_id": {"type": ["string", "null"]},
                    "baseline_plan_sha256": {"type": ["string", "null"]},
                    "baseline_run_id": {"type": ["string", "null"]},
                    "baseline_receipt_sha256": {"type": ["string", "null"]},
                    "deployment_plan_sha256": {"type": ["string", "null"]},
                    "params_sha256": {"type": ["string", "null"]},
                    "workload_hash": {"type": ["string", "null"]},
                },
            },
            "health_check_timeout_s": {"type": ["number", "null"], "minimum": 0},
            "time_range": {
                "type": ["object", "null"],
                "properties": {
                    "start": {"type": ["string", "null"]},
                    "end": {"type": ["string", "null"]},
                    "timezone": {"type": ["string", "null"]},
                },
            },
            "fields": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "required": ["status"],
                    "properties": {
                        "requested": {},
                        "observed": {},
                        "status": {"type": "string", "enum": list(VALID_FIELD_STATUSES)},
                        "evidence": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["path", "locator"],
                                "properties": {
                                    "path": {"type": "string", "minLength": 1},
                                    "locator": {"type": "string", "minLength": 1},
                                    "timestamp": {"type": ["string", "null"]},
                                    "kind": {"type": "string", "enum": list(VALID_EVIDENCE_KINDS)},
                                },
                            },
                        },
                        "note": {"type": ["string", "null"]},
                    },
                },
            },
            "comparison_verdict": {
                "type": ["string", "null"],
                "enum": list(VALID_COMPARISON_VERDICTS) + [None],
            },
            "missing_evidence": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "minimum_retest": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "rule_bundle": {
                "type": ["object", "null"],
                "properties": {
                    "version": {"type": ["string", "null"]},
                    "sha256": {"type": ["string", "null"], "pattern": "^[0-9a-fA-F]{64}$"},
                },
            },
            "artifacts": {"type": "array"},
            "limitations": {"type": "array", "items": {"type": "string", "minLength": 1}},
        },
    }


def build_evidence_v1_schema() -> Dict[str, Any]:
    """Generate evidence.v1 JSON Schema aligned with regression-evidence acceptance-contract."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://dcu-test-tools.local/schemas/evidence.v1.schema.json",
        "title": "Regression Evidence Cases v1",
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "required": [
                "case_id",
                "scope",
                "trigger",
                "signals",
                "assertions",
                "execution_error",
            ],
            "properties": {
                "case_id": {"type": "string", "minLength": 1},
                "scope": {"type": "string", "enum": list(VALID_CASE_SCOPES)},
                "comparison_type": {
                    "type": ["string", "null"],
                    "enum": list(VALID_COMPARISON_TYPES) + [None],
                },
                "question": {"type": ["string", "null"], "minLength": 1},
                "baseline_run_id": {"type": ["string", "null"], "minLength": 1},
                "candidate_run_id": {"type": ["string", "null"], "minLength": 1},
                "comparability": {
                    "type": ["string", "null"],
                    "enum": list(VALID_CASE_COMPARABILITIES) + [None],
                },
                "metric_definition": {"type": ["object", "string", "null"]},
                "trigger": {
                    "type": "object",
                    "required": ["required", "observed", "evidence"],
                    "properties": {
                        "required": {"type": "integer", "minimum": 1},
                        "observed": {"type": "integer", "minimum": 0},
                        "evidence": {"type": "string", "minLength": 1},
                    },
                },
                "signals": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["name", "available", "valid", "evidence"],
                        "properties": {
                            "name": {"type": "string", "minLength": 1},
                            "available": {"type": "boolean"},
                            "valid": {"type": "boolean"},
                            "evidence": {"type": "string", "minLength": 1},
                        },
                    },
                },
                "assertions": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["name", "passed", "evidence", "requires"],
                        "properties": {
                            "name": {"type": "string", "minLength": 1},
                            "passed": {"type": ["boolean", "null"]},
                            "evidence": {"type": "string", "minLength": 1},
                            "requires": {
                                "type": "array",
                                "minItems": 1,
                                "items": {"type": "string", "minLength": 1},
                            },
                        },
                    },
                },
                "execution_error": {"type": ["string", "null"]},
                "missing_evidence": {"type": "array", "items": {"type": "string", "minLength": 1}},
                "minimum_retest": {"type": "array", "items": {"type": "string", "minLength": 1}},
                "recommendations": {"type": "array", "items": {"type": "string", "minLength": 1}},
            },
        },
    }


def build_raw_input_v1_schema() -> Dict[str, Any]:
    """Generate raw_input.v1 JSON Schema covering submitted, requests, and events records."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://dcu-test-tools.local/schemas/raw_input.v1.schema.json",
        "title": "Raw Benchmark Input Contract v1",
        "description": "Four-tier identity contract for submitted.jsonl, requests.jsonl, and events.jsonl.",
        "type": "object",
        "properties": {
            "submitted_record": {
                "type": "object",
                "required": [
                    "schema_version",
                    "run_attempt_id",
                    "request_id",
                    "request_attempt_id",
                    "is_warmup",
                    "planned_at_ns",
                    "dispatched_at_ns",
                    "dispatch_status",
                ],
                "properties": {
                    "schema_version": {"type": "integer", "const": SCHEMA_VERSION},
                    "run_attempt_id": {"type": "string", "minLength": 1},
                    "request_id": {"type": "string", "minLength": 1},
                    "request_attempt_id": {"type": "integer", "minimum": 1},
                    "is_warmup": {"type": "boolean"},
                    "planned_at_ns": {"type": "integer", "minimum": 0},
                    "dispatched_at_ns": {"type": ["integer", "null"], "minimum": 0},
                    "dispatch_status": {"type": "string", "enum": list(VALID_DISPATCH_STATUSES)},
                },
            },
            "request_record": {
                "type": "object",
                "required": [
                    "schema_version",
                    "run_attempt_id",
                    "request_id",
                    "request_attempt_id",
                    "status",
                    "clock",
                    "time_unit",
                    "submitted_at_ns",
                    "completed_at_ns",
                    "source_locator",
                ],
                "properties": {
                    "schema_version": {"type": "integer", "const": SCHEMA_VERSION},
                    "run_attempt_id": {"type": "string", "minLength": 1},
                    "request_id": {"type": "string", "minLength": 1},
                    "request_attempt_id": {"type": "integer", "minimum": 1},
                    "status": {"type": "string", "enum": list(VALID_RAW_STATUSES)},
                    "clock": {"type": "string", "enum": list(VALID_CLOCKS)},
                    "time_unit": {"type": "string", "enum": list(VALID_TIME_UNITS)},
                    "submitted_at_ns": {"type": "integer", "minimum": 0},
                    "first_token_at_ns": {"type": ["integer", "null"], "minimum": 0},
                    "completed_at_ns": {"type": "integer", "minimum": 0},
                    "prompt_tokens": {"type": ["integer", "null"], "minimum": 0},
                    "output_tokens": {"type": ["integer", "null"], "minimum": 0},
                    "cached_tokens": {"type": ["integer", "null"], "minimum": 0},
                    "error_class": {"type": ["string", "null"]},
                    "source_locator": {"type": "string", "minLength": 1},
                    "trial_id": {"type": ["string", "null"]},
                    "session_id": {"type": ["string", "null"]},
                    "revision": {"type": ["integer", "string", "null"]},
                },
            },
            "event_record": {
                "type": "object",
                "required": [
                    "run_attempt_id",
                    "request_id",
                    "request_attempt_id",
                    "event_seq",
                    "ts_ns",
                    "delta_tokens",
                    "granularity",
                ],
                "properties": {
                    "run_attempt_id": {"type": "string", "minLength": 1},
                    "request_id": {"type": "string", "minLength": 1},
                    "request_attempt_id": {"type": "integer", "minimum": 1},
                    "event_seq": {"type": "integer", "minimum": 0},
                    "ts_ns": {"type": "integer", "minimum": 0},
                    "delta_tokens": {"type": "integer", "minimum": 0},
                    "granularity": {"type": "string", "enum": list(VALID_EVENT_GRANULARITIES)},
                },
            },
        },
    }


def all_exported_schemas() -> Dict[str, Dict[str, Any]]:
    """Return mapping of filename -> schema dict for exported schemas."""
    return {
        "manifest.v1.schema.json": build_manifest_v1_schema(),
        "evidence.v1.schema.json": build_evidence_v1_schema(),
        "raw_input.v1.schema.json": build_raw_input_v1_schema(),
    }


def export_schemas(out_dir: Path) -> List[Path]:
    """Deterministically write exported schemas with LF line endings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for name, schema in sorted(all_exported_schemas().items()):
        target = out_dir / name
        content = json.dumps(schema, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
        target.write_bytes(content.encode("utf-8"))
        written.append(target)
    return written
