"""Deterministic measurement, preflight gate, audit, and comparison toolkit for DCU/GPU inference."""

from __future__ import annotations

__version__ = "0.2.0"

from .spec import (
    DEFAULT_MIN_EFFECT_PCT,
    DEFAULT_MIN_VALID_PAIRS,
    EXIT_BLOCKED,
    EXIT_CONFLICT,
    EXIT_FAIL,
    EXIT_NEEDS_CLARIFICATION,
    EXIT_READY,
    SCHEMA_VERSION,
    canonical_json_bytes,
    canonical_sha256,
    canonical_sha256_hex,
    export_schemas,
)

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "DEFAULT_MIN_VALID_PAIRS",
    "DEFAULT_MIN_EFFECT_PCT",
    "EXIT_READY",
    "EXIT_FAIL",
    "EXIT_NEEDS_CLARIFICATION",
    "EXIT_BLOCKED",
    "EXIT_CONFLICT",
    "canonical_json_bytes",
    "canonical_sha256",
    "canonical_sha256_hex",
    "export_schemas",
]
