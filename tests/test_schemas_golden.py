"""Golden schema consistency, RFC3339 strictness, canonical hashing, and cross-repo verdict tests.

Pure Python 3.8+ stdlib only (optional sibling dcu_skill verdict.py live parity check when available).
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dcu_test_tools.compare_runs import evaluate_formal_verdict
from dcu_test_tools.preflight import compute_bundle_sha256, compute_combined_bundle_digest
from dcu_test_tools.spec import (
    canonical_json_bytes,
    canonical_sha256_hex,
    export_schemas,
)
from dcu_test_tools.validator import (
    check_target_thresholds,
    format_rfc3339_utc,
    parse_rfc3339,
    validate_evidence_cases,
    validate_manifest,
)

SIBLING_DCU_SKILL_VERDICT = (
    REPO_ROOT.parent.parent / "dcu_skill" / "dcu-skill" / "eval" / "regression-evidence" / "scripts" / "verdict.py"
)


def _valid_observed_manifest(run_id: str = "B01", baseline_id: str = "A01", candidate_id: str = "B01") -> dict:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "mode": "observed",
        "question": "Does FP8 KV cache improve output token throughput?",
        "baseline_run_id": baseline_id,
        "candidate_run_id": candidate_id,
        "workload_hash": "sha256:" + "a" * 64,
        "cache_mode": "cold",
        "metric_definition": {
            "primary_metric": "output_token_throughput",
            "window": "full",
            "unit": "tok/s",
        },
        "target_constraints": {
            "purpose": "target",
            "min_context_length": 32768,
            "target_concurrency": 16,
            "target_concurrency_scope": "per_instance",
        },
        "time_range": {
            "start": "2026-12-24T10:00:00Z",
            "end": "2026-12-24T10:10:00Z",
            "timezone": "UTC",
        },
        "fields": {
            "runtime.context_length": {
                "requested": 32768,
                "observed": 32768,
                "status": "verified",
                "evidence": [
                    {
                        "path": "experiments/B/attempts/B01/raw/server.log",
                        "locator": "line:12",
                        "timestamp": "2026-12-24T10:00:05Z",
                        "kind": "runtime",
                    }
                ],
            },
            "runtime.max_running_requests": {
                "requested": 16,
                "observed": 16,
                "status": "verified",
                "evidence": [
                    {
                        "path": "experiments/B/attempts/B01/raw/server.log",
                        "locator": "line:14",
                        "timestamp": "2026-12-24T10:00:05Z",
                        "kind": "runtime",
                    }
                ],
            },
        },
        "observed_changes": [],
        "missing_evidence": [],
        "minimum_retest": [],
        "comparison_verdict": "suitable_for_target_comparison",
        "limitations": [],
    }


def _valid_cross_run_cases(baseline_id: str = "A01", candidate_id: str = "B01", cache_passed: bool = True) -> list:
    return [
        {
            "case_id": f"cross-run-{baseline_id}-vs-{candidate_id}",
            "scope": "offline",
            "comparison_type": "cross_run",
            "question": "Does FP8 KV cache improve output token throughput?",
            "baseline_run_id": baseline_id,
            "candidate_run_id": candidate_id,
            "comparability": "suitable_for_target_comparison",
            "metric_definition": {
                "primary_metric": "output_token_throughput",
                "window": "full",
                "unit": "tok/s",
            },
            "trigger": {
                "required": 1,
                "observed": 1,
                "evidence": "experiments/A/attempts/A01/metrics.json:$.request_accounting",
            },
            "signals": [
                {
                    "name": "cache-hygiene",
                    "available": True,
                    "valid": True,
                    "evidence": "experiments/B/attempts/B01/metrics.json:$.cache_audit",
                }
            ],
            "assertions": [
                {
                    "name": "cache-hygiene-pass",
                    "passed": cache_passed,
                    "evidence": "experiments/B/attempts/B01/raw/requests.jsonl:7",
                    "requires": ["cache-hygiene"],
                }
            ],
            "execution_error": None,
            "missing_evidence": [],
            "minimum_retest": [],
            "recommendations": [],
        }
    ]


class TestSchemaZeroDiffAndCanonicalDigest(unittest.TestCase):
    def test_exported_schemas_zero_diff(self) -> None:
        committed_dir = REPO_ROOT / "schemas"
        with tempfile.TemporaryDirectory() as tmpdir:
            regen_dir = Path(tmpdir)
            written = export_schemas(regen_dir)
            self.assertEqual(len(written), 3)
            for regen_path in written:
                committed_path = committed_dir / regen_path.name
                self.assertTrue(committed_path.is_file(), f"Missing committed schema {committed_path}")
                self.assertEqual(
                    committed_path.read_bytes(),
                    regen_path.read_bytes(),
                    f"Committed schema {regen_path.name} drifted from spec.py; run `python scripts/export_schemas.py`",
                )

    def test_canonical_json_and_multi_bundle_digest_determinism(self) -> None:
        a = {"b": 2, "a": 1, "zh": "中文", "nested": {"y": [1, 2], "x": True}}
        b = {"nested": {"x": True, "y": [1, 2]}, "zh": "中文", "a": 1, "b": 2}
        self.assertEqual(canonical_json_bytes(a), canonical_json_bytes(b))
        self.assertFalse(canonical_json_bytes(a).endswith(b"\n"))
        self.assertEqual(canonical_sha256_hex(a), canonical_sha256_hex(b))
        with self.assertRaises(ValueError):
            canonical_json_bytes({"bad": float("nan")})
        with self.assertRaises(ValueError):
            canonical_json_bytes({"bad": float("inf")})

        # Bundle digest ignores top-level self 'sha256' and formatting
        bundle1 = {"bundle_id": "generic", "version": "1.0.0", "rules": [], "sha256": "0" * 64}
        bundle2 = {"rules": [], "version": "1.0.0", "bundle_id": "generic"}
        s1 = compute_bundle_sha256(bundle1)
        s2 = compute_bundle_sha256(bundle2)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 64)

        # Combined digest is order-sensitive and byte-deterministic
        d_ab = compute_combined_bundle_digest(
            [
                {"bundle_id": "a", "version": "1.0.0", "sha256": s1},
                {"bundle_id": "b", "version": "2.0.0", "sha256": s2},
            ]
        )
        d_ba = compute_combined_bundle_digest(
            [
                {"bundle_id": "b", "version": "2.0.0", "sha256": s2},
                {"bundle_id": "a", "version": "1.0.0", "sha256": s1},
            ]
        )
        self.assertNotEqual(d_ab, d_ba)
        self.assertEqual(len(d_ab), 64)


class TestStrictRfc3339Parser(unittest.TestCase):
    def test_valid_timestamps_and_canonical_utc_formatting(self) -> None:
        dt_upper = parse_rfc3339("2026-12-24T10:00:00Z")
        dt_lower = parse_rfc3339("2026-12-24T10:00:00z")
        dt_plus = parse_rfc3339("2026-12-24T18:00:00+08:00")
        self.assertEqual(dt_upper, dt_lower)
        self.assertEqual(dt_upper, dt_plus)
        self.assertEqual(format_rfc3339_utc(dt_lower), "2026-12-24T10:00:00Z")
        self.assertEqual(format_rfc3339_utc(dt_plus), "2026-12-24T10:00:00Z")
        # Leap day & fractional seconds
        dt_leap = parse_rfc3339("2024-02-29T23:59:59.123456-05:30")
        self.assertTrue(format_rfc3339_utc(dt_leap).endswith("Z"))

    def test_rejects_invalid_offsets_calendar_dates_and_naive(self) -> None:
        bad_vectors = [
            "2026-12-24T00:00:00+00:60",  # invalid offset minutes (explicitly tracked drift!)
            "2026-12-24T00:00:00+24:00",  # invalid offset hours
            "2026-12-24T00:00:00-25:00",
            "2026-02-29T10:00:00Z",       # 2026 is not a leap year
            "2026-02-30T10:00:00Z",
            "2026-13-01T10:00:00Z",
            "2026-12-24T24:00:00Z",
            "2026-12-24T10:00:00",        # naive (no tz)
            "not-a-timestamp",
        ]
        for bad in bad_vectors:
            with self.subTest(ts=bad):
                with self.assertRaises(ValueError):
                    parse_rfc3339(bad)


class TestManifestAndFormalGateGoldenMutations(unittest.TestCase):
    def test_clean_manifest_and_cases_pass(self) -> None:
        ma = _valid_observed_manifest("A01", "A01", "B01")
        mb = _valid_observed_manifest("B01", "A01", "B01")
        self.assertTrue(validate_manifest(ma, formal_gate=True)["valid"])
        self.assertTrue(validate_manifest(mb, formal_gate=True)["valid"])
        cases = _valid_cross_run_cases("A01", "B01", cache_passed=True)
        self.assertTrue(validate_evidence_cases(cases)["valid"])
        verdict = evaluate_formal_verdict(cases, [ma, mb])
        self.assertEqual(verdict["status"], "PASS")
        self.assertEqual(verdict["exit_code"], 0)

    def test_timestamp_and_evidence_invariants(self) -> None:
        # 1. Pre-run runtime timestamp rejected
        m_pre = _valid_observed_manifest()
        m_pre["fields"]["runtime.context_length"]["evidence"][0]["timestamp"] = "2026-12-24T09:59:59Z"
        v_pre = validate_manifest(m_pre, formal_gate=True)
        self.assertFalse(v_pre["valid"])
        self.assertTrue(any("pre-run" in e for e in v_pre["errors"]))

        # 2. Post-run backfill timestamp rejected
        m_post = _valid_observed_manifest()
        m_post["fields"]["runtime.context_length"]["evidence"][0]["timestamp"] = "2026-12-24T10:10:01Z"
        v_post = validate_manifest(m_post, formal_gate=True)
        self.assertFalse(v_post["valid"])
        self.assertTrue(any("backfill" in e for e in v_post["errors"]))

        # 3. frozen_input forbidden on dynamic runtime.* field
        m_frz = _valid_observed_manifest()
        m_frz["fields"]["runtime.context_length"]["evidence"][0]["kind"] = "frozen_input"
        v_frz = validate_manifest(m_frz, formal_gate=True)
        self.assertFalse(v_frz["valid"])
        self.assertTrue(any("frozen_input" in e for e in v_frz["errors"]))

        # 4. Literal 'unknown' sentinel rejected
        m_unk = _valid_observed_manifest()
        m_unk["fields"]["runtime.context_length"]["requested"] = "unknown"
        v_unk = validate_manifest(m_unk, formal_gate=True)
        self.assertFalse(v_unk["valid"])

        # 5. Nested concurrency list rejected by target threshold check
        m_nested = _valid_observed_manifest()
        m_nested["fields"]["runtime.max_running_requests"]["observed"] = [[8, 8]]
        th = check_target_thresholds(m_nested)
        self.assertTrue(th["proven_failed"])
        self.assertFalse(th["passed"])

        # 6. Invalid +00:60 offset rejected in manifest time_range
        m_bad_tz = _valid_observed_manifest()
        m_bad_tz["time_range"]["start"] = "2026-12-24T10:00:00+00:60"
        self.assertFalse(validate_manifest(m_bad_tz, formal_gate=True)["valid"])

        # 7. Parity with dcu_skill/verdict.py: string metric_definition rejected at formal gate
        m_str_md = _valid_observed_manifest()
        m_str_md["metric_definition"] = "output_token_throughput"
        self.assertFalse(validate_manifest(m_str_md, formal_gate=True)["valid"])

        # 8. Parity with dcu_skill/verdict.py: default target_concurrency_scope is per_role + nested runtime.parallelism
        m_role = _valid_observed_manifest()
        del m_role["target_constraints"]["target_concurrency_scope"]
        del m_role["fields"]["runtime.max_running_requests"]
        m_role["fields"]["runtime.parallelism"] = {
            "requested": {"max-running-requests": {"prefill": [8, 8]}},
            "observed": {"max-running-requests": {"prefill": [8, 8]}},
            "status": "verified",
            "evidence": [
                {
                    "path": "experiments/B/attempts/B01/raw/server.log",
                    "locator": "line:15",
                    "timestamp": "2026-12-24T10:00:05Z",
                    "kind": "runtime",
                }
            ],
        }
        th_role = check_target_thresholds(m_role)
        self.assertTrue(th_role["passed"], th_role)

    def test_live_cross_repo_dcu_skill_verdict_parity(self) -> None:
        if not SIBLING_DCU_SKILL_VERDICT.is_file():
            self.skipTest("Sibling dcu_skill/verdict.py not present in this checkout")

        ma = _valid_observed_manifest("A01", "A01", "B01")
        mb = _valid_observed_manifest("B01", "A01", "B01")
        cases_pass = _valid_cross_run_cases("A01", "B01", cache_passed=True)
        cases_fail = _valid_cross_run_cases("A01", "B01", cache_passed=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = tmp / "A.manifest.json"
            pb = tmp / "B.manifest.json"
            c_pass_p = tmp / "cases_pass.json"
            c_fail_p = tmp / "cases_fail.json"
            out_pass = tmp / "verdict_pass.json"
            out_fail = tmp / "verdict_fail.json"

            pa.write_text(json.dumps(ma, indent=2), encoding="utf-8")
            pb.write_text(json.dumps(mb, indent=2), encoding="utf-8")
            c_pass_p.write_text(json.dumps(cases_pass, indent=2), encoding="utf-8")
            c_fail_p.write_text(json.dumps(cases_fail, indent=2), encoding="utf-8")

            p1 = subprocess.run(
                [sys.executable, str(SIBLING_DCU_SKILL_VERDICT), str(c_pass_p), "--manifest", str(pa), "--manifest", str(pb), "--out", str(out_pass)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            v1 = json.loads(out_pass.read_text(encoding="utf-8"))
            self.assertEqual(v1["status"], "PASS", v1)

            p2 = subprocess.run(
                [sys.executable, str(SIBLING_DCU_SKILL_VERDICT), str(c_fail_p), "--manifest", str(pa), "--manifest", str(pb), "--out", str(out_fail)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 1, p2.stderr + p2.stdout)
            v2 = json.loads(out_fail.read_text(encoding="utf-8"))
            self.assertEqual(v2["status"], "FAIL", v2)


if __name__ == "__main__":
    unittest.main()
