"""Comprehensive P0 parameterized end-to-end acceptance tests (#1-#20) + adapters, recorder, probe & CLI tests.

Pure Python 3.8+ stdlib only; runs completely offline without DCU/GPU hardware.
All fixtures use RFC 5737 documentation IPs (198.51.100.x) and public open-weight model names.
"""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dcu_test_tools.adapters import import_official_bench_serving
from dcu_test_tools.bench_audit import audit_attempt
from dcu_test_tools.compare_runs import (
    compare_experiments,
    evaluate_formal_verdict,
    evaluate_leaderboard_candidates,
)
from dcu_test_tools.plan_gate import evaluate_plan, resume_plan
from dcu_test_tools.preflight import compute_bundle_sha256, run_preflight
from dcu_test_tools.raw_recorder import AsyncLoopLagProbe, RawInputRecorder
from dcu_test_tools.spec import (
    EXIT_BLOCKED,
    EXIT_CONFLICT,
    EXIT_FAIL,
    EXIT_NEEDS_CLARIFICATION,
    EXIT_READY,
    SCHEMA_VERSION,
)
from dcu_test_tools.workspace import ExperimentWorkspace, WorkspaceConflictError

GENERIC_RULES_PATH = REPO_ROOT / "diagnostics" / "deployment-preflight" / "rules" / "generic_rules.v1.json"
COLLECT_ENV_SCRIPT = REPO_ROOT / "diagnostics" / "collect-env" / "collect_env.py"
CLI_SCRIPT = REPO_ROOT / "dcu_tools.py"
SIBLING_VERDICT = (
    REPO_ROOT.parent.parent / "dcu_skill" / "dcu-skill" / "eval" / "regression-evidence" / "scripts" / "verdict.py"
)


def _base_plan_draft(
    *,
    question: str = "Does FP8 KV cache improve steady output throughput?",
    workload_hash: str = "sha256:" + "a" * 64,
    cache_mode: str = "cold",
    primary_metric: str = "output_token_throughput",
    window: str = "full",
    min_context_length: int = 32768,
    min_valid_pairs: int = 2,
    min_effect_pct: float = 1.0,
    single_run_baseline: bool = True,
    candidate_profile: str = "TP4",
) -> Dict[str, Any]:
    return {
        "question": question,
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "single_run_baseline": single_run_baseline,
        "candidate_profile": candidate_profile,
        "workload_hash": workload_hash,
        "cache_mode": cache_mode,
        "metric_definition": {
            "primary_metric": primary_metric,
            "window": window,
            "unit": "tok/s",
        },
        "target_constraints": {
            "purpose": "target",
            "min_context_length": min_context_length,
        },
        "stability_policy": {
            "min_valid_pairs": min_valid_pairs,
            "min_effect_pct": min_effect_pct,
        },
    }


def _seed_attempt(
    ws: ExperimentWorkspace,
    exp_id: str,
    attempt_id: str,
    *,
    num_requests: int = 20,
    tokens_per_req: int = 20,
    wall_seconds: float = 10.0,
    include_events: bool = True,
    event_subset_drop: int = 0,
    drop_terminal_rows: int = 0,
    fail_rows: int = 0,
    pollute_cached_idx: Optional[int] = None,
    cached_tokens_none: bool = False,
    context_length: int = 32768,
    host_hash: str = "sha256:1111222233334444",
    clock_policy: str = "fixed-max",
    driver_version: str = "6.2.0",
    image_digest: str = "sha256:aaaa1111bbbb2222",
    cpu_governor: str = "performance",
    env_mode: str = "in-window",
    env_offset_sec: int = 5,
    include_env_runtime: bool = True,
    include_cpu_csv: bool = True,
    cpu_row_overrides: Optional[Dict[str, Any]] = None,
    boot_id: str = "boot-0001-aaaa",
    original_summary_override: Optional[Dict[str, Any]] = None,
    receipt_state: str = "completed",
) -> Path:
    """Create a complete deterministic synthetic attempt under ws for parameterized mutations."""
    adir = ws.create_attempt(exp_id, attempt_id, host="node-doc-01", gpu_ids=[0, 1, 2, 3])
    raw_dir = adir / "raw"

    base_utc = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc)
    base_mono_ns = 1_000_000_000_000
    wall_ns = int(round(wall_seconds * 1e9))

    ws.update_receipt(
        exp_id,
        attempt_id,
        state=receipt_state,
        clock_anchor={
            "clock_domain_id": f"{host_hash}:{boot_id[:12]}",
            "host_id": host_hash,
            "boot_id": boot_id,
            "monotonic_anchor_ns": base_mono_ns,
            "utc_anchor": "2026-12-24T10:00:00Z",
            "clock_uncertainty_ns": 5_000_000,
        },
    )

    sub_lines: List[str] = []
    req_lines: List[str] = []
    evt_lines: List[str] = []

    per_tok_ns = max(1_000_000, int(wall_ns / max(1, tokens_per_req)))
    for i in range(num_requests):
        req_id = f"req-{i:04d}"
        # Stagger slightly inside [base_mono_ns, base_mono_ns + wall_ns]
        sub_ns = base_mono_ns + i * 1_000_000
        comp_ns = base_mono_ns + wall_ns - (num_requests - 1 - i) * 1_000_000
        if comp_ns <= sub_ns:
            comp_ns = sub_ns + per_tok_ns * tokens_per_req
        ft_ns = sub_ns + min(50_000_000, (comp_ns - sub_ns) // 4)

        sub_lines.append(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_attempt_id": attempt_id,
                    "request_id": req_id,
                    "request_attempt_id": 1,
                    "is_warmup": False,
                    "planned_at_ns": sub_ns,
                    "dispatched_at_ns": sub_ns,
                    "dispatch_status": "dispatched",
                }
            )
        )

        # Optionally drop trailing terminal rows to simulate deleted failures (Acceptance #6)
        if i >= num_requests - drop_terminal_rows:
            continue

        is_failed = i < fail_rows
        if is_failed:
            req_obj = {
                "schema_version": SCHEMA_VERSION,
                "run_attempt_id": attempt_id,
                "request_id": req_id,
                "request_attempt_id": 1,
                "status": "failed",
                "clock": "monotonic",
                "time_unit": "ns",
                "submitted_at_ns": sub_ns,
                "first_token_at_ns": None,
                "completed_at_ns": comp_ns,
                "prompt_tokens": 512,
                "output_tokens": 0,
                "cached_tokens": None if cached_tokens_none else 0,
                "error_class": "HTTPStatusError",
                "source_locator": f"requests.jsonl:{len(req_lines) + 1}",
            }
            req_lines.append(json.dumps(req_obj))
            continue

        ct_val: Optional[int]
        if cached_tokens_none:
            ct_val = None
        elif pollute_cached_idx is not None and i == pollute_cached_idx:
            ct_val = 256
        else:
            ct_val = 0

        req_obj = {
            "schema_version": SCHEMA_VERSION,
            "run_attempt_id": attempt_id,
            "request_id": req_id,
            "request_attempt_id": 1,
            "status": "completed",
            "clock": "monotonic",
            "time_unit": "ns",
            "submitted_at_ns": sub_ns,
            "first_token_at_ns": ft_ns,
            "completed_at_ns": comp_ns,
            "prompt_tokens": 512,
            "output_tokens": tokens_per_req,
            "cached_tokens": ct_val,
            "error_class": None,
            "source_locator": f"requests.jsonl:{len(req_lines) + 1}",
        }
        req_lines.append(json.dumps(req_obj))

        if include_events and i < num_requests - event_subset_drop:
            span = max(tokens_per_req, comp_ns - ft_ns)
            for t in range(tokens_per_req):
                ev_ts = ft_ns + int((span * t) / max(1, tokens_per_req - 1))
                evt_lines.append(
                    json.dumps(
                        {
                            "run_attempt_id": attempt_id,
                            "request_id": req_id,
                            "request_attempt_id": 1,
                            "event_seq": t,
                            "ts_ns": ev_ts,
                            "delta_tokens": 1,
                            "granularity": "exact_token",
                        }
                    )
                )

    (raw_dir / "submitted.jsonl").write_bytes(("\n".join(sub_lines) + "\n").encode("utf-8"))
    (raw_dir / "requests.jsonl").write_bytes(("\n".join(req_lines) + "\n").encode("utf-8"))
    if include_events and evt_lines:
        (raw_dir / "events.jsonl").write_bytes(("\n".join(evt_lines) + "\n").encode("utf-8"))

    (raw_dir / "server.log").write_bytes(
        (
            f"[INFO] Serving model Qwen/Qwen2.5-7B-Instruct\n"
            f"[INFO] context_length: {context_length}\n"
            f"[INFO] KV Cache is allocated. #tokens: 262144\n"
            f"[INFO] step_ms: 18.5\n"
        ).encode("utf-8")
    )

    if original_summary_override is not None:
        (raw_dir / "original_summary.json").write_bytes(
            (json.dumps(original_summary_override, indent=2) + "\n").encode("utf-8")
        )

    if include_cpu_csv:
        row_base = {
            "ts_ns": base_mono_ns + 2_000_000_000,
            "boot_id": boot_id,
            "host_busy_pct": 25.0,
            "host_iowait_pct": 0.4,
            "host_steal_pct": 0.0,
            "max_core_busy_pct": 42.0,
            "client_top_thread_cpu_pct": 30.0,
            "server_top_thread_cpu_pct": 48.0,
            "client_loop_lag_ms": 1.2,
            "dispatch_lag_ms": 2.0,
            "cgroup_throttled_ratio": 0.0,
            "other_cpu_cores": 0.3,
        }
        if cpu_row_overrides:
            row_base.update(cpu_row_overrides)
        cols = list(row_base.keys())
        csv_lines = [",".join(cols)]
        for s in range(5):
            r = dict(row_base)
            r["ts_ns"] = base_mono_ns + (s + 1) * 1_000_000_000
            csv_lines.append(",".join(str(r[c]) for c in cols))
        (raw_dir / "cpu_telemetry.csv").write_bytes(("\n".join(csv_lines) + "\n").encode("utf-8"))

    if include_env_runtime:
        cap_dt = base_utc + timedelta(seconds=env_offset_sec)
        cap_iso = cap_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        env_rt = {
            "schema_version": 1,
            "mode": env_mode,
            "captured_at": cap_iso,
            "host_fingerprint_hash": host_hash,
            "accelerator": {
                "driver_version": driver_version,
                "clock_policy": clock_policy,
            },
            "image_digest": image_digest,
            "cpu_env": {
                "cpu_model": "Generic-x86-64-Server",
                "logical_cpus": 64,
                "numa_nodes": 2,
                "scaling_governors": [cpu_governor],
                "numa_balancing": 0,
                "cgroup_cpu_max": "max 100000",
            },
        }
        (adir / "env_runtime.json").write_bytes((json.dumps(env_rt, indent=2) + "\n").encode("utf-8"))

    return adir


class TestP0TwentyAcceptanceScenarios(unittest.TestCase):
    """Covers every single scenario #1 through #20 from the approved v5 architecture."""

    def test_01_clean_two_repeat_ab_passes_and_wins_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            r_a = evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            self.assertEqual(r_a["exit_code"], EXIT_READY)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0)
            _seed_attempt(ws, "expA", "A02", wall_seconds=10.0)
            audit_attempt(ws, "expA", "A01")
            audit_attempt(ws, "expA", "A02")

            r_b = evaluate_plan(
                ws, "expB", _base_plan_draft(single_run_baseline=False), from_exp_id="expA", baseline_run_id="A01", confirm=True
            )
            self.assertEqual(r_b["exit_code"], EXIT_READY)
            # B is ~11% faster (9.0s vs 10.0s for identical tokens) across both repeats
            _seed_attempt(ws, "expB", "B01", wall_seconds=9.0)
            _seed_attempt(ws, "expB", "B02", wall_seconds=8.9)
            audit_attempt(ws, "expB", "B01")
            audit_attempt(ws, "expB", "B02")

            verdict_script = SIBLING_VERDICT if SIBLING_VERDICT.is_file() else None
            res = compare_experiments(
                ws,
                "C01",
                [
                    {"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"},
                    {"slot_id": "s2", "baseline_exp_id": "expA", "baseline_run_id": "A02", "candidate_exp_id": "expB", "candidate_run_id": "B02"},
                ],
                verdict_script=verdict_script,
            )
            comp = res["comparison"]
            self.assertTrue(comp["formal_pass"], comp)
            self.assertTrue(comp["leaderboard_eligible"], comp)
            self.assertEqual(comp["comparison_verdict"], "suitable_for_target_comparison")
            self.assertEqual(comp["verdict_status"], "PASS")
            self.assertEqual(comp["winner"], "B")
            self.assertGreater(comp["median_improved_delta_pct"], 10.0)

            # Verify leaderboard eligibility
            lb = evaluate_leaderboard_candidates(
                [
                    {
                        "candidate_id": "expB",
                        "status": "ok",
                        "sla": {"passed": True},
                        "measurement_status": comp["measurement_status"],
                        "comparison_verdict": comp["comparison_verdict"],
                        "verdict_status": comp["verdict_status"],
                        "stability_passed": comp["stability_passed"],
                        "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                        "valid_primary_metric_values": [p["candidate_value"] for p in comp["pairs"]],
                        "metrics": {"p50_ttft_ms": 20.0, "p50_tpot_ms": 5.0},
                        "hardware": {"gpu_count": 4},
                    }
                ],
                frozen_primary_metric="output_token_throughput",
                frozen_window="full",
            )
            self.assertEqual(lb["winner_id"], "expB")

    def test_02_missing_tp8_baseline_blocks_plan_exit_3(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(candidate_profile="PCP8/TP1"), confirm=True)
            _seed_attempt(ws, "expA", "A01")
            draft_b = _base_plan_draft(
                single_run_baseline=False,
                candidate_profile="PCP2/TP4",
                question="Does PCP2/TP4 outperform TP8?",
            )
            draft_b["expected_baseline_profile"] = "TP8"
            res = evaluate_plan(ws, "expB", draft_b, from_exp_id="expA", baseline_run_id="A01")
            self.assertEqual(res["state"], "BLOCKED")
            self.assertEqual(res["exit_code"], EXIT_BLOCKED)
            self.assertEqual(res["blockers"][0]["code"], "BASELINE_MISMATCH")
            self.assertGreaterEqual(len(res["blockers"][0]["options"]), 2)

    def test_03_window_reversal_exposed_and_single_pair_refuses_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            draft = _base_plan_draft(window="steady_20_80", min_valid_pairs=2, min_effect_pct=2.0)
            evaluate_plan(ws, "expA", draft, confirm=True)
            _seed_attempt(
                ws,
                "expA",
                "A01",
                wall_seconds=10.0,
                original_summary_override={"window_rule": "min_n_256", "mid_tps": 50.0},
            )
            aud_a = audit_attempt(ws, "expA", "A01")
            self.assertIsNotNone(aud_a["metrics"]["windows"]["window_mismatch"])

            evaluate_plan(
                ws,
                "expB",
                _base_plan_draft(window="steady_20_80", min_valid_pairs=2, min_effect_pct=2.0, single_run_baseline=False),
                from_exp_id="expA",
                baseline_run_id="A01",
                confirm=True,
            )
            # Reversed: old summary claims B is slower (45.0 < 50.0), while recomputed steady_20_80 is +0.8% (<2% and single pair)
            _seed_attempt(
                ws,
                "expB",
                "B01",
                wall_seconds=9.92,
                original_summary_override={"window_rule": "min_n_256", "mid_tps": 45.0},
            )
            aud_b = audit_attempt(ws, "expB", "B01")
            self.assertIsNotNone(aud_b["metrics"]["windows"]["window_mismatch"])

            res = compare_experiments(
                ws,
                "C03",
                [{"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"}],
            )
            comp = res["comparison"]
            self.assertIsNotNone(comp["pairs"][0]["window_mismatch"])
            self.assertFalse(comp["formal_pass"])
            self.assertFalse(comp["leaderboard_eligible"])
            self.assertIsNone(comp["winner"])

    def test_04_cold_cache_pollution_fails_with_exact_locator_even_when_cpu_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(cache_mode="cold"), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0, include_cpu_csv=False)
            audit_attempt(ws, "expA", "A01")

            evaluate_plan(
                ws, "expB", _base_plan_draft(cache_mode="cold", single_run_baseline=False), from_exp_id="expA", baseline_run_id="A01", confirm=True
            )
            # Pollute row index 7 (line 8) while ALSO missing cpu_telemetry.csv
            _seed_attempt(ws, "expB", "B01", wall_seconds=8.0, pollute_cached_idx=7, include_cpu_csv=False)
            aud_b = audit_attempt(ws, "expB", "B01")
            self.assertEqual(aud_b["metrics"]["cache_audit"]["status"], "FAIL")
            self.assertTrue(any("requests.jsonl:8" in loc for loc in aud_b["metrics"]["cache_audit"]["polluted_locators"]))

            res = compare_experiments(
                ws,
                "C04",
                [{"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"}],
            )
            comp = res["comparison"]
            # FAIL must NOT be masked by missing CPU signal!
            self.assertEqual(comp["verdict_status"], "FAIL")
            self.assertFalse(comp["formal_pass"])
            self.assertFalse(comp["leaderboard_eligible"])
            self.assertIn("requests.jsonl:8", res["markdown"])

    def test_05_swapped_host_and_clock_downgrades_to_descriptive_only_and_rejects_leaderboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0, host_hash="sha256:aaaa000011112222", clock_policy="default")
            audit_attempt(ws, "expA", "A01")

            evaluate_plan(
                ws, "expB", _base_plan_draft(single_run_baseline=False), from_exp_id="expA", baseline_run_id="A01", confirm=True
            )
            _seed_attempt(ws, "expB", "B01", wall_seconds=6.0, host_hash="sha256:ffff999988887777", clock_policy="boost-max")
            audit_attempt(ws, "expB", "B01")

            res = compare_experiments(
                ws,
                "C05",
                [{"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"}],
            )
            comp = res["comparison"]
            self.assertEqual(comp["comparison_verdict"], "descriptive_only")
            self.assertFalse(comp["formal_pass"])
            self.assertFalse(comp["leaderboard_eligible"])
            self.assertTrue(any("runtime.host" in c for c in comp["observed_changes"]))
            self.assertTrue(any("runtime.accelerator_clock_policy" in c for c in comp["observed_changes"]))

            lb = evaluate_leaderboard_candidates(
                [
                    {
                        "candidate_id": "fast-swapped-host",
                        "status": "ok",
                        "sla": {"passed": True},
                        "measurement_status": "valid",
                        "comparison_verdict": comp["comparison_verdict"],
                        "verdict_status": "PASS",
                        "stability_passed": True,
                        "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                        "valid_primary_metric_values": [999.0, 999.0],
                    }
                ],
                frozen_primary_metric="output_token_throughput",
            )
            self.assertIsNone(lb["winner_id"])
            self.assertEqual(len(lb["rejected"]), 1)

    def test_06_deleted_failed_rows_caught_by_submitted_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            _seed_attempt(ws, "expA", "A01", num_requests=30, drop_terminal_rows=10)
            aud = audit_attempt(ws, "expA", "A01")
            acct = aud["metrics"]["request_accounting"]
            self.assertFalse(acct["completeness_passed"])
            self.assertEqual(len(acct["missing_terminal_keys"]), 10)
            self.assertEqual(aud["metrics"]["measurement_status"], "degraded")
            # E2E throughput must be refused when terminal rows are missing
            self.assertIsNone(aud["metrics"]["windows"]["full"]["output_token_throughput"])

    def test_07_missing_events_computes_e2e_and_success_rate_but_marks_steady_not_computable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            # 20 submitted: 18 completed + 2 failed, NO events.jsonl
            _seed_attempt(ws, "expA", "A01", num_requests=20, tokens_per_req=10, wall_seconds=10.0, include_events=False, fail_rows=2)
            aud = audit_attempt(ws, "expA", "A01")
            full = aud["metrics"]["windows"]["full"]
            steady = aud["metrics"]["windows"]["steady_20_80"]
            self.assertTrue(aud["metrics"]["request_accounting"]["completeness_passed"])
            self.assertAlmostEqual(full["success_rate"], 0.9, places=4)
            self.assertIsNotNone(full["output_token_throughput"])
            self.assertGreater(full["output_token_throughput"], 0.0)
            self.assertEqual(steady["status"], "not_computable")
            self.assertEqual(steady["reason"], "missing_events_jsonl")

            # Also verify partial event coverage (E_event != E_e2e) refuses cherry-picked subset
            _seed_attempt(ws, "expA", "A02", num_requests=20, include_events=True, event_subset_drop=3)
            aud2 = audit_attempt(ws, "expA", "A02")
            self.assertEqual(aud2["metrics"]["windows"]["steady_20_80"]["status"], "not_computable")
            self.assertIn("incomplete_event_coverage", aud2["metrics"]["windows"]["steady_20_80"]["reason"])

    def test_08_missing_cache_mode_and_min_context_triggers_clarification_then_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            partial = {
                "question": "Compare attention backend",
                "single_run_baseline": True,
                "workload_hash": "sha256:" + "b" * 64,
                "metric_definition": {"primary_metric": "output_token_throughput", "window": "full", "unit": "tok/s"},
                "target_constraints": {"purpose": "target"},
            }
            res = evaluate_plan(ws, "expQ", partial)
            self.assertEqual(res["state"], "NEEDS_CLARIFICATION")
            self.assertEqual(res["exit_code"], EXIT_NEEDS_CLARIFICATION)
            fields = {q["field"] for q in res["questions_to_ask"]}
            self.assertIn("cache_mode", fields)
            self.assertIn("target_constraints.min_context_length", fields)
            self.assertFalse(ws.plan_manifest_path("expQ").exists())

            res2 = resume_plan(
                ws,
                "expQ",
                res["draft_id"],
                {"cache_mode": "cold", "target_constraints.min_context_length": 32768},
                confirm=True,
            )
            self.assertEqual(res2["state"], "READY")
            self.assertTrue(res2["frozen"])
            self.assertTrue(ws.plan_manifest_path("expQ").is_file())

    def test_09_retry_isolation_preserves_plan_and_both_attempts_and_blocks_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            res = evaluate_plan(ws, "expB", _base_plan_draft(), confirm=True)
            orig_plan_bytes = ws.plan_manifest_path("expB").read_bytes()

            _seed_attempt(ws, "expB", "B01", receipt_state="failed")
            _seed_attempt(ws, "expB", "B02", receipt_state="completed")
            audit_attempt(ws, "expB", "B01")
            audit_attempt(ws, "expB", "B02")

            self.assertEqual(ws.plan_manifest_path("expB").read_bytes(), orig_plan_bytes)
            self.assertEqual(ws.list_attempts("expB"), ["B01", "B02"])
            # Mutating raw inputs of already-audited B02 must raise WorkspaceConflictError
            req_p = ws.attempt_dir("expB", "B02") / "raw" / "requests.jsonl"
            req_p.write_text(req_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(WorkspaceConflictError):
                audit_attempt(ws, "expB", "B02")

    def test_10_prerun_snapshot_and_missing_cpu_telemetry_refuse_verified_and_green(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0)
            audit_attempt(ws, "expA", "A01")

            evaluate_plan(
                ws, "expB", _base_plan_draft(single_run_baseline=False), from_exp_id="expA", baseline_run_id="A01", confirm=True
            )
            # Env snapshot 1 second BEFORE time_range.start (mode="preflight"), AND missing cpu_telemetry.csv
            _seed_attempt(
                ws,
                "expB",
                "B01",
                wall_seconds=9.0,
                env_mode="preflight",
                env_offset_sec=-1,
                include_cpu_csv=False,
            )
            aud_b = audit_attempt(ws, "expB", "B01")
            self.assertTrue(aud_b["metrics"]["rejected_out_of_window_evidence"])
            self.assertNotIn("runtime.cpu_env", aud_b["manifest"]["fields"])
            self.assertEqual(aud_b["manifest"]["fields"]["measurement.cpu_health"]["status"], "unknown")
            self.assertEqual(aud_b["metrics"]["cpu_health"]["status"], "missing")

            res = compare_experiments(
                ws,
                "C10",
                [{"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"}],
            )
            self.assertFalse(res["comparison"]["formal_pass"])
            self.assertEqual(res["comparison"]["comparison_verdict"], "insufficient_evidence")

    def test_11_six_independent_smoke_and_single_manifest_bypass_assertions(self) -> None:
        from tests.test_schemas_golden import _valid_cross_run_cases, _valid_observed_manifest

        base_a = _valid_observed_manifest("A01", "A01", "B01")
        base_b = _valid_observed_manifest("B01", "A01", "B01")
        cases = _valid_cross_run_cases("A01", "B01", cache_passed=True)

        # 1. Properly nested smoke
        m1 = copy.deepcopy(base_b)
        m1["target_constraints"]["purpose"] = "smoke"
        self.assertNotEqual(evaluate_formal_verdict(cases, [base_a, m1])["status"], "PASS")

        # 2. Misplaced top-level purpose='smoke'
        m2 = copy.deepcopy(base_b)
        m2["purpose"] = "smoke"
        self.assertNotEqual(evaluate_formal_verdict(cases, [base_a, m2])["status"], "PASS")

        # 3. Missing target_constraints
        m3 = copy.deepcopy(base_b)
        del m3["target_constraints"]
        self.assertNotEqual(evaluate_formal_verdict(cases, [base_a, m3])["status"], "PASS")

        # 4. Missing nested purpose
        m4 = copy.deepcopy(base_b)
        del m4["target_constraints"]["purpose"]
        self.assertNotEqual(evaluate_formal_verdict(cases, [base_a, m4])["status"], "PASS")

        # 5. Conflicting top-level purpose vs target_constraints.purpose
        m5 = copy.deepcopy(base_b)
        m5["purpose"] = "smoke"
        m5["target_constraints"]["purpose"] = "target"
        self.assertNotEqual(evaluate_formal_verdict(cases, [base_a, m5])["status"], "PASS")

        # 6. Missing one side's manifest (single-side manifest)
        v6 = evaluate_formal_verdict(cases, [base_b])
        self.assertNotEqual(v6["status"], "PASS")
        self.assertTrue(any("2 distinct manifests" in m for m in v6["manifest_mismatches"]))

    def test_12_canary_secret_zero_leak_in_public_export_preflight_and_cli(self) -> None:
        canary = "CANARY_SECRET_TOKEN_987654321_PRIVATE"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            priv_bundle = {
                "bundle_id": f"private-{canary}",
                "version": "1.0.0",
                "visibility": "private",
                "rules": [
                    {
                        "rule_id": f"PRIV-{canary}-001",
                        "title": "Private internal check",
                        "severity": "error",
                        "applies_to": {"all": True},
                        "verified_date": "2026-12-24",
                        "evidence": f"internal_ticket:{canary}",
                        "expiry_condition": "until_next_release",
                        "when": {"op": "eq", "field": "env.accelerator.driver_version", "value": "broken-drv"},
                        "message": f"Secret host {canary} incompatible",
                        "remediation": f"Contact internal team {canary}",
                    }
                ],
            }
            priv_path = tmp / "private_rules.json"
            priv_path.write_text(json.dumps(priv_bundle, indent=2), encoding="utf-8")
            env_path = tmp / "env.json"
            env_path.write_text(
                json.dumps(
                    {
                        "disks": {"root_free_gib": 100, "docker_root_free_gib": 100, "work_free_gib": 200},
                        "os_knobs": {"ipc_socket_path": "/tmp/zmq.sock", "ipc_socket_path_len": 13},
                        "memory_kfd": {"kfd_available_gib": 128},
                        "cpu_env": {"numa_balancing": 0},
                        "accelerator": {"driver_version": "broken-drv"},
                    }
                ),
                encoding="utf-8",
            )
            plan_path = tmp / "plan.json"
            plan_path.write_text(json.dumps({"health_check_timeout_s": 60, "required_rule_bundles": []}), encoding="utf-8")
            out_path = tmp / "public_preflight.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI_SCRIPT),
                    "preflight",
                    "--plan",
                    str(plan_path),
                    "--env",
                    str(env_path),
                    "--rules",
                    str(GENERIC_RULES_PATH),
                    "--rules",
                    str(priv_path),
                    "--public-export",
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, EXIT_BLOCKED)
            exported_text = out_path.read_text(encoding="utf-8")
            exported = json.loads(exported_text)
            self.assertEqual(exported["findings"][0]["reason_code"], "PRIVATE_PREFLIGHT_FAILED")
            # Canary MUST have zero occurrences across stdout, stderr, and exported JSON!
            self.assertNotIn(canary, proc.stdout)
            self.assertNotIn(canary, proc.stderr)
            self.assertNotIn(canary, exported_text)

    def test_13_different_workload_hash_blocks_formal_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(workload_hash="sha256:" + "1" * 64), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0)
            audit_attempt(ws, "expA", "A01")

            evaluate_plan(
                ws, "expB", _base_plan_draft(workload_hash="sha256:" + "2" * 64), confirm=True
            )
            _seed_attempt(ws, "expB", "B01", wall_seconds=8.0)
            audit_attempt(ws, "expB", "B01")

            res = compare_experiments(
                ws,
                "C13",
                [{"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"}],
            )
            self.assertFalse(res["comparison"]["formal_pass"])
            self.assertFalse(res["comparison"]["leaderboard_eligible"])
            self.assertTrue(any("workload_hash_mismatch" in m for m in res["comparison"]["missing_evidence"]))

    def test_14_duplicate_run_id_both_sides_rejected(self) -> None:
        from tests.test_schemas_golden import _valid_cross_run_cases, _valid_observed_manifest

        m_dup1 = _valid_observed_manifest("B01", "A01", "B01")
        m_dup2 = _valid_observed_manifest("B01", "A01", "B01")
        cases = _valid_cross_run_cases("A01", "B01", cache_passed=True)
        verdict = evaluate_formal_verdict(cases, [m_dup1, m_dup2])
        self.assertNotEqual(verdict["status"], "PASS")
        self.assertTrue(any("dual-manifest identity error" in m for m in verdict["manifest_mismatches"]))

    def test_15_cold_cache_fail_fastest_sla_passed_rejected_by_leaderboard(self) -> None:
        lb = evaluate_leaderboard_candidates(
            [
                {
                    "candidate_id": "polluted-fastest",
                    "status": "ok",
                    "sla": {"passed": True},
                    "measurement_status": "valid",
                    "comparison_verdict": "suitable_for_target_comparison",
                    "verdict_status": "FAIL",
                    "stability_passed": True,
                    "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                    "valid_primary_metric_values": [500.0, 505.0],
                },
                {
                    "candidate_id": "clean-runner-up",
                    "status": "ok",
                    "sla": {"passed": True},
                    "measurement_status": "valid",
                    "comparison_verdict": "suitable_for_target_comparison",
                    "verdict_status": "PASS",
                    "stability_passed": True,
                    "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                    "valid_primary_metric_values": [200.0, 204.0],
                },
            ],
            frozen_primary_metric="output_token_throughput",
        )
        self.assertEqual(lb["winner_id"], "clean-runner-up")
        self.assertEqual([r["candidate_id"] for r in lb["rejected"]], ["polluted-fastest"])

    def test_16_leaderboard_ranks_by_frozen_primary_metric_and_median_not_mean(self) -> None:
        # Variant A: req/s vs output_token_throughput opposite order
        lb_a = evaluate_leaderboard_candidates(
            [
                {
                    "candidate_id": "high-req-low-tok",
                    "status": "ok",
                    "sla": {"passed": True},
                    "measurement_status": "valid",
                    "comparison_verdict": "suitable_for_target_comparison",
                    "verdict_status": "PASS",
                    "stability_passed": True,
                    "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                    "metrics": {"request_throughput": 50.0, "output_token_throughput": 120.0},
                    "valid_primary_metric_values": [120.0, 122.0],
                },
                {
                    "candidate_id": "low-req-high-tok",
                    "status": "ok",
                    "sla": {"passed": True},
                    "measurement_status": "valid",
                    "comparison_verdict": "suitable_for_target_comparison",
                    "verdict_status": "PASS",
                    "stability_passed": True,
                    "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                    "metrics": {"request_throughput": 10.0, "output_token_throughput": 300.0},
                    "valid_primary_metric_values": [298.0, 302.0],
                },
            ],
            frozen_primary_metric="output_token_throughput",
        )
        self.assertEqual(lb_a["winner_id"], "low-req-high-tok")

        # Variant B: 3-repeat median vs mean ([103, 103, 160] mean=122 median=103 vs [106, 106, 106] median=106)
        lb_b = evaluate_leaderboard_candidates(
            [
                {
                    "candidate_id": "spiky-mean-winner",
                    "status": "ok",
                    "sla": {"passed": True},
                    "measurement_status": "valid",
                    "comparison_verdict": "suitable_for_target_comparison",
                    "verdict_status": "PASS",
                    "stability_passed": True,
                    "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                    "valid_primary_metric_values": [103.0, 103.0, 160.0],
                },
                {
                    "candidate_id": "steady-median-winner",
                    "status": "ok",
                    "sla": {"passed": True},
                    "measurement_status": "valid",
                    "comparison_verdict": "suitable_for_target_comparison",
                    "verdict_status": "PASS",
                    "stability_passed": True,
                    "metric_definition": {"primary_metric": "output_token_throughput", "window": "full"},
                    "valid_primary_metric_values": [106.0, 106.0, 106.0],
                },
            ],
            frozen_primary_metric="output_token_throughput",
        )
        self.assertEqual(lb_b["winner_id"], "steady-median-winner")

    def test_17_stability_direction_conflict_and_below_threshold_refuse_winner(self) -> None:
        # Variant A: opposing directions (+6.0% vs -2.0%)
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0)
            _seed_attempt(ws, "expA", "A02", wall_seconds=10.0)
            audit_attempt(ws, "expA", "A01")
            audit_attempt(ws, "expA", "A02")

            evaluate_plan(ws, "expB", _base_plan_draft(single_run_baseline=False), from_exp_id="expA", baseline_run_id="A01", confirm=True)
            _seed_attempt(ws, "expB", "B01", wall_seconds=9.43)   # ~ +6.0%
            _seed_attempt(ws, "expB", "B02", wall_seconds=10.21)  # ~ -2.0%
            audit_attempt(ws, "expB", "B01")
            audit_attempt(ws, "expB", "B02")

            res_a = compare_experiments(
                ws,
                "C17A",
                [
                    {"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"},
                    {"slot_id": "s2", "baseline_exp_id": "expA", "baseline_run_id": "A02", "candidate_exp_id": "expB", "candidate_run_id": "B02"},
                ],
            )
            self.assertFalse(res_a["comparison"]["stability_passed"])
            self.assertTrue(res_a["comparison"]["direction_conflict"])
            self.assertIsNone(res_a["comparison"]["winner"])
            self.assertFalse(res_a["comparison"]["leaderboard_eligible"])

        # Variant B: same direction but below frozen min_effect_pct (both default 1.0% and custom 2.0%)
        for threshold_pct, wall_b in ((1.0, 9.95), (2.0, 9.90)):
            with self.subTest(threshold_pct=threshold_pct):
                with tempfile.TemporaryDirectory() as tmpdir:
                    ws = ExperimentWorkspace(Path(tmpdir))
                    evaluate_plan(ws, "expA", _base_plan_draft(min_effect_pct=threshold_pct), confirm=True)
                    _seed_attempt(ws, "expA", "A01", wall_seconds=10.0)
                    _seed_attempt(ws, "expA", "A02", wall_seconds=10.0)
                    audit_attempt(ws, "expA", "A01")
                    audit_attempt(ws, "expA", "A02")

                    evaluate_plan(
                        ws,
                        "expB",
                        _base_plan_draft(single_run_baseline=False, min_effect_pct=threshold_pct),
                        from_exp_id="expA",
                        baseline_run_id="A01",
                        confirm=True,
                    )
                    _seed_attempt(ws, "expB", "B01", wall_seconds=wall_b)
                    _seed_attempt(ws, "expB", "B02", wall_seconds=wall_b)
                    audit_attempt(ws, "expB", "B01")
                    audit_attempt(ws, "expB", "B02")

                    res_b = compare_experiments(
                        ws,
                        "C17B",
                        [
                            {"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"},
                            {"slot_id": "s2", "baseline_exp_id": "expA", "baseline_run_id": "A02", "candidate_exp_id": "expB", "candidate_run_id": "B02"},
                        ],
                    )
                    self.assertFalse(res_b["comparison"]["stability_passed"])
                    self.assertFalse(res_b["comparison"]["direction_conflict"])
                    self.assertIsNone(res_b["comparison"]["winner"])
                    self.assertFalse(res_b["comparison"]["leaderboard_eligible"])

    def test_18_exclusive_attempt_creation_blocks_concurrent_writer_exit_4(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(), confirm=True)
            ws.create_attempt("expA", "A01")
            with self.assertRaises(WorkspaceConflictError):
                ws.create_attempt("expA", "A01")
            # Also verify frozen plan cannot be overwritten via CLI (exit 4)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI_SCRIPT),
                    "plan",
                    "expA",
                    "--workspace",
                    tmpdir,
                    "--question",
                    "Overwrite attempt",
                    "--purpose",
                    "smoke",
                    "--model",
                    "Qwen/Qwen2.5-7B-Instruct",
                    "--confirm",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, EXIT_CONFLICT)

    def test_19_launch_unknown_reconciliation_prevents_duplicate_card_occupancy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expB", _base_plan_draft(), confirm=True)
            ws.create_attempt(
                "expB",
                "B01",
                host="198.51.100.10",
                gpu_ids=[0, 1],
                host_persist_dir="/work/runs/expB/B01",
                initial_state="launch_unknown",
            )
            token = json.loads((ws.attempt_dir("expB", "B01") / "receipt.json").read_text(encoding="utf-8"))["attempt_token"]

            # Case 1: Incomplete job_list -> MUST stay launch_unknown and refuse retry
            r_inc = ws.reconcile_launch_unknown(
                "expB",
                "B01",
                job_list_fn=lambda host, include_finished: {"complete": False, "jobs": []},
                job_status_fn=lambda host, jid: {},
            )
            self.assertEqual(r_inc["status"], "launch_unknown")
            self.assertFalse(r_inc["safe_to_retry"])

            # Case 2: Matched running job via attempt_token -> attaches job_id, refuses duplicate launch
            r_run = ws.reconcile_launch_unknown(
                "expB",
                "B01",
                job_list_fn=lambda host, include_finished: {
                    "complete": True,
                    "jobs": [{"job_id": f"{token}-remote-1", "result_path": "/work/runs/expB/B01"}],
                },
                job_status_fn=lambda host, jid: {"job_id": jid, "state": "running"},
            )
            self.assertEqual(r_run["status"], "reconciled_running")
            self.assertFalse(r_run["safe_to_retry"])
            self.assertEqual(r_run["job_id"], f"{token}-remote-1")

            # Case 3a: Fresh attempt B02 failed remotely WITHOUT lease_state='released' -> stays launch_unknown!
            ws.create_attempt(
                "expB",
                "B02",
                host="198.51.100.10",
                gpu_ids=[0, 1],
                host_persist_dir="/work/runs/expB/B02",
                initial_state="launch_unknown",
            )
            token2 = json.loads((ws.attempt_dir("expB", "B02") / "receipt.json").read_text(encoding="utf-8"))["attempt_token"]
            r_unrel = ws.reconcile_launch_unknown(
                "expB",
                "B02",
                job_list_fn=lambda host, include_finished: {
                    "complete": True,
                    "jobs": [{"job_id": f"{token2}-remote-2", "result_path": "/work/runs/expB/B02"}],
                },
                job_status_fn=lambda host, jid: {"job_id": jid, "state": "failed", "lease_state": "active"},
            )
            self.assertEqual(r_unrel["status"], "launch_unknown")
            self.assertFalse(r_unrel["safe_to_retry"])

            # Case 3b: Failed remotely WITH lease_state='released' -> marks failed and authorizes retry
            r_fail = ws.reconcile_launch_unknown(
                "expB",
                "B02",
                job_list_fn=lambda host, include_finished: {
                    "complete": True,
                    "jobs": [{"job_id": f"{token2}-remote-2", "result_path": "/work/runs/expB/B02"}],
                },
                job_status_fn=lambda host, jid: {"job_id": jid, "state": "failed", "lease_state": "released"},
            )
            self.assertEqual(r_fail["status"], "reconciled_failed_released")
            self.assertTrue(r_fail["safe_to_retry"])

    def test_20_preflight_blocks_missing_required_bundle_expired_dup_tamper_and_forbidden_op(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            clean_env = {
                "disks": {"root_free_gib": 100, "docker_root_free_gib": 100, "work_free_gib": 200},
                "os_knobs": {"ipc_socket_path": "/tmp/zmq.sock", "ipc_socket_path_len": 13},
                "memory_kfd": {"kfd_available_gib": 128},
                "cpu_env": {"numa_balancing": 0},
            }
            clean_plan = {"health_check_timeout_s": 60, "required_rule_bundles": []}
            # 20a. Missing required private rule bundle MUST block even though generic rules pass
            plan_req = {
                "health_check_timeout_s": 60,
                "required_rule_bundles": [
                    {"bundle_id": "site-private-rules", "min_version": "1.0.0", "expected_sha256": "f" * 64}
                ],
            }
            r_miss = run_preflight(env_snapshot=clean_env, plan_manifest=plan_req, rule_paths=[GENERIC_RULES_PATH])
            self.assertEqual(r_miss["status"], "BLOCKED")
            self.assertEqual(r_miss["exit_code"], EXIT_BLOCKED)
            self.assertTrue(any("missing_required_rule_bundle" in e for e in r_miss["errors"]))

            # 20b. Expired severity=error rule blocks
            exp_bundle = {
                "bundle_id": "exp-test",
                "version": "1.0.0",
                "rules": [
                    {
                        "rule_id": "EXP-001",
                        "title": "Expired rule",
                        "severity": "error",
                        "applies_to": {"all": True},
                        "verified_date": "2025-01-01",
                        "expires_after": "2026-01-01",
                        "evidence": "test",
                        "expiry_condition": "date",
                        "when": {"op": "eq", "field": "env.cpu_env.numa_balancing", "value": 1},
                        "message": "expired",
                        "remediation": "reverify",
                    }
                ],
            }
            exp_p = tmp / "exp_bundle.json"
            exp_p.write_text(json.dumps(exp_bundle), encoding="utf-8")
            r_exp = run_preflight(
                env_snapshot=clean_env,
                plan_manifest=clean_plan,
                rule_paths=[GENERIC_RULES_PATH, exp_p],
                today=date(2026, 12, 24),
            )
            self.assertEqual(r_exp["status"], "BLOCKED")
            self.assertEqual(r_exp["findings"][0]["outcome"], "expired")

            # 20c. Missing env input field returns indeterminate (blocks error rule, never false PASS)
            r_indet = run_preflight(
                env_snapshot={"disks": {}},
                plan_manifest=clean_plan,
                rule_paths=[GENERIC_RULES_PATH],
            )
            self.assertEqual(r_indet["status"], "BLOCKED")
            self.assertTrue(any(f["outcome"] == "indeterminate" for f in r_indet["findings"]))

            # 20d. Duplicate rule_id across bundles rejected
            dup_bundle = {
                "bundle_id": "dup-test",
                "version": "1.0.0",
                "rules": [
                    {
                        "rule_id": "GEN-DISK-001",
                        "title": "Duplicate",
                        "severity": "warn",
                        "applies_to": {"all": True},
                        "verified_date": "2026-12-24",
                        "evidence": "test",
                        "expiry_condition": "none",
                        "when": {"op": "lt", "field": "env.disks.root_free_gib", "value": 5},
                        "message": "dup",
                        "remediation": "fix",
                    }
                ],
            }
            dup_p = tmp / "dup.json"
            dup_p.write_text(json.dumps(dup_bundle), encoding="utf-8")
            r_dup = run_preflight(
                env_snapshot=clean_env, plan_manifest=clean_plan, rule_paths=[GENERIC_RULES_PATH, dup_p]
            )
            self.assertEqual(r_dup["status"], "BLOCKED")
            self.assertTrue(any("duplicate rule_id" in e for e in r_dup["errors"]))

            # 20e. Tampered sha256 or forbidden 'eval' op rejected
            bad_op_bundle = copy.deepcopy(exp_bundle)
            bad_op_bundle["bundle_id"] = "bad-op"
            bad_op_bundle["rules"][0]["when"] = {"op": "eval", "field": "env.x", "value": "1+1"}
            bad_op_p = tmp / "bad_op.json"
            bad_op_p.write_text(json.dumps(bad_op_bundle), encoding="utf-8")
            r_bad_op = run_preflight(env_snapshot=clean_env, plan_manifest=clean_plan, rule_paths=[bad_op_p])
            self.assertEqual(r_bad_op["status"], "BLOCKED")
            self.assertTrue(any("Forbidden or unknown preflight rule op" in e for e in r_bad_op["errors"]))

            # 20f. Exact pinned sha256 + clean env passes
            gen_sha = compute_bundle_sha256(json.loads(GENERIC_RULES_PATH.read_text(encoding="utf-8")))
            r_ok = run_preflight(
                env_snapshot=clean_env,
                plan_manifest={
                    "health_check_timeout_s": 60,
                    "required_rule_bundles": [
                        {"bundle_id": "dcu-test-tools-generic", "min_version": "1.0.0", "expected_sha256": gen_sha}
                    ],
                },
                rule_paths=[GENERIC_RULES_PATH],
            )
            self.assertEqual(r_ok["status"], "PASS", r_ok)
            self.assertEqual(r_ok["exit_code"], EXIT_READY)


class TestAdaptersRecorderProbeCpuAndCli(unittest.TestCase):
    def test_official_vllm_and_sglang_adapters_with_prometheus_and_periodic_counters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws = ExperimentWorkspace(tmp / "ws")
            evaluate_plan(ws, "expV", _base_plan_draft(cache_mode="cold"), confirm=True)
            ws.create_attempt("expV", "V01", initial_state="completed")
            raw_dir = ws.attempt_dir("expV", "V01") / "raw"

            # Official vllm bench serve --save-result --save-detailed payload (includes 'output_throughput' like real vLLM!)
            vllm_json = tmp / "vllm_detailed.json"
            vllm_json.write_text(
                json.dumps(
                    {
                        "backend": "vllm",
                        "num_prompts": 4,
                        "completed": 3,
                        "duration": 2.0,
                        "output_throughput": 30.0,
                        "input_lens": [512, 512, 512, 512],
                        "output_lens": [20, 20, 20, 0],
                        "ttfts": [0.05, 0.06, 0.04, 0.0],
                        "itls": [[0.01] * 19, [0.01] * 19, [0.01] * 19, []],
                        "errors": ["", "", "", "HTTP 503 service unavailable"],
                    }
                ),
                encoding="utf-8",
            )
            m_before = tmp / "before.prom"
            m_after = tmp / "after.prom"
            # Include Prometheus text format trailing timestamps
            m_before.write_text(
                "vllm:prefix_cache_hits_total 100 1700000000000\nvllm:num_preemptions_total 0 1700000000000\n",
                encoding="utf-8",
            )
            m_after.write_text(
                "vllm:prefix_cache_hits_total 100 1700000002000\nvllm:num_preemptions_total 0 1700000002000\n",
                encoding="utf-8",
            )

            imp = import_official_bench_serving(
                vllm_json,
                raw_dir,
                run_attempt_id="V01",
                metrics_before_path=m_before,
                metrics_after_path=m_after,
            )
            self.assertEqual(imp["source_kind"], "vllm_bench_serve")
            self.assertFalse(imp["events_written"])
            self.assertEqual(imp["server_cache_audit"]["server_prefix_cache_hits_delta"], 0.0)

            aud = audit_attempt(ws, "expV", "V01")
            self.assertTrue(aud["metrics"]["request_accounting"]["completeness_passed"])
            self.assertAlmostEqual(aud["metrics"]["windows"]["full"]["success_rate"], 0.75, places=4)
            # 60 completed output tokens / 2.0s = 30.0 tok/s
            self.assertAlmostEqual(aud["metrics"]["windows"]["full"]["output_token_throughput"], 30.0, places=3)
            self.assertEqual(aud["metrics"]["windows"]["steady_20_80"]["status"], "not_computable")
            # Server /metrics delta == 0 confirms cold cache PASS even when per-request cached_tokens is null
            self.assertEqual(aud["metrics"]["cache_audit"]["status"], "PASS")

            # SGLang JSONL + periodic server generation counter -> exact steady_20_80 computed!
            ws.create_attempt("expV", "V02", initial_state="completed")
            raw_dir2 = ws.attempt_dir("expV", "V02") / "raw"
            sgl_jsonl = tmp / "sglang_details.jsonl"
            sgl_jsonl.write_text(
                json.dumps(
                    {
                        "backend": "sglang",
                        "num_prompts": 2,
                        "completed": 2,
                        "duration": 2.0,
                        "output_throughput": 100.0,
                        "input_lens": [256, 256],
                        "output_lens": [100, 100],
                        "ttfts": [0.05, 0.05],
                        "itls": [[0.005] * 99, [0.005] * 99],
                        "errors": ["", ""],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            samples = [{"ts_ns": 1_000_000_000 + i * 50_000_000, "cum_gen_tokens": (i + 1) * 5} for i in range(40)]
            imp2 = import_official_bench_serving(
                sgl_jsonl, raw_dir2, run_attempt_id="V02", periodic_gen_samples=samples
            )
            self.assertEqual(imp2["source_kind"], "sglang_bench_serving")
            self.assertTrue(imp2["events_written"])
            aud2 = audit_attempt(ws, "expV", "V02")
            self.assertEqual(aud2["metrics"]["windows"]["steady_20_80"]["status"], "computed")
            self.assertAlmostEqual(aud2["metrics"]["windows"]["steady_20_80"]["value"], 100.0, places=2)

    def test_raw_recorder_and_async_loop_lag_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws = ExperimentWorkspace(tmp / "ws")
            evaluate_plan(ws, "expR", _base_plan_draft(), confirm=True)
            ws.create_attempt("expR", "R01", initial_state="running")
            raw_dir = ws.attempt_dir("expR", "R01") / "raw"

            with RawInputRecorder(raw_dir, "R01", boot_id="boot-rec-1") as rec:
                ws.update_receipt("expR", "R01", clock_anchor=rec.clock_anchor())
                base = 10_000_000_000
                for i in range(10):
                    rid = f"stream-{i}"
                    t0 = base + i * 1_000_000
                    rec.record_submitted(rid, 1, planned_at_ns=t0, dispatched_at_ns=t0)
                    for step in range(10):
                        rec.record_event(rid, 1, delta_tokens=1, ts_ns=t0 + 20_000_000 + step * 10_000_000)
                    rec.record_request(
                        rid,
                        1,
                        status="completed",
                        submitted_at_ns=t0,
                        first_token_at_ns=t0 + 20_000_000,
                        completed_at_ns=t0 + 120_000_000,
                        prompt_tokens=128,
                        output_tokens=10,
                        cached_tokens=0,
                    )
            ws.update_receipt("expR", "R01", state="completed")

            async def _run_probe() -> None:
                async with AsyncLoopLagProbe(raw_dir / "loop_lag.csv", interval_s=0.01):
                    await asyncio.sleep(0.05)

            asyncio.run(_run_probe())
            self.assertTrue((raw_dir / "loop_lag.csv").is_file())

            aud = audit_attempt(ws, "expR", "R01")
            self.assertTrue(aud["metrics"]["request_accounting"]["completeness_passed"])
            self.assertEqual(aud["metrics"]["windows"]["steady_20_80"]["status"], "computed")
            self.assertEqual(aud["metrics"]["cache_audit"]["status"], "PASS")

    def test_corroborated_cpu_four_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expC", _base_plan_draft(), confirm=True)

            # Tier 1: Client CPU >85% ALONE (no lag/dispatch shortfall) -> RISK_WARN, stays valid
            _seed_attempt(ws, "expC", "C1", cpu_row_overrides={"client_top_thread_cpu_pct": 92.0, "client_loop_lag_ms": 2.0, "dispatch_lag_ms": 3.0})
            a1 = audit_attempt(ws, "expC", "C1")
            self.assertEqual(a1["metrics"]["cpu_health"]["status"], "risk_warn")
            self.assertEqual(a1["metrics"]["measurement_status"], "valid")

            # Tier 2: Client CPU >85% CORROBORATED with dispatch_lag >50ms -> MEASUREMENT_INVALID
            _seed_attempt(ws, "expC", "C2", cpu_row_overrides={"client_top_thread_cpu_pct": 92.0, "dispatch_lag_ms": 80.0})
            a2 = audit_attempt(ws, "expC", "C2")
            self.assertEqual(a2["metrics"]["cpu_health"]["status"], "measurement_invalid")
            self.assertEqual(a2["metrics"]["measurement_status"], "invalid")

            # Tier 3: Server single-core >90% (no external confound) -> valid + server_cpu_single_core_saturated=True
            _seed_attempt(ws, "expC", "C3", cpu_row_overrides={"server_top_thread_cpu_pct": 96.0})
            a3 = audit_attempt(ws, "expC", "C3")
            self.assertEqual(a3["metrics"]["cpu_health"]["status"], "clean")
            self.assertTrue(a3["metrics"]["cpu_health"]["server_cpu_single_core_saturated"])
            self.assertEqual(a3["metrics"]["measurement_status"], "valid")

            # Tier 4: External cgroup throttling >1% -> external_confound (downgrades comparison to descriptive_only)
            _seed_attempt(ws, "expC", "C4", cpu_row_overrides={"cgroup_throttled_ratio": 0.08})
            a4 = audit_attempt(ws, "expC", "C4")
            self.assertEqual(a4["metrics"]["cpu_health"]["status"], "external_confound")

    def test_collect_env_mock_root_whitelist_and_cli_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "mockroot"
            (root / "proc" / "sys" / "kernel" / "random").mkdir(parents=True)
            (root / "proc" / "sys" / "kernel" / "random" / "boot_id").write_text("boot-mock-uuid-1\n", encoding="utf-8")
            (root / "proc" / "sys" / "kernel" / "numa_balancing").write_text("0\n", encoding="utf-8")
            (root / "proc" / "cpuinfo").write_text(
                "processor\t: 0\nmodel name\t: Mock-CPU-Model\nprocessor\t: 1\nmodel name\t: Mock-CPU-Model\n",
                encoding="utf-8",
            )
            (root / "sys" / "devices" / "system" / "node").mkdir(parents=True)
            (root / "sys" / "devices" / "system" / "node" / "online").write_text("0-1\n", encoding="utf-8")
            (root / "sys" / "devices" / "system" / "cpu" / "cpu0" / "cpufreq").mkdir(parents=True)
            (root / "sys" / "devices" / "system" / "cpu" / "cpu0" / "cpufreq" / "scaling_governor").write_text(
                "performance\n", encoding="utf-8"
            )
            (root / "sys" / "kernel" / "debug" / "kfd").mkdir(parents=True)
            (root / "sys" / "kernel" / "debug" / "kfd" / "mem_limit").write_text(
                "system_mem_max_mib: 131072\nsystem_mem_used_mib: 16384\n", encoding="utf-8"
            )
            (root / "etc").mkdir(parents=True)
            (root / "etc" / "hostname").write_text("secret-host-name-not-leaked\n", encoding="utf-8")
            (root / "mock_env.json").write_text(
                json.dumps({"OMP_NUM_THREADS": "4", "SECRET_API_KEY": "TOP_SECRET_MUST_NOT_APPEAR"}),
                encoding="utf-8",
            )
            (root / "mock_disks.json").write_text(
                json.dumps({"root_free_gib": 80.5, "docker_root_free_gib": 120.0, "work_free_gib": 500.0}),
                encoding="utf-8",
            )

            p_direct = subprocess.run(
                [sys.executable, str(COLLECT_ENV_SCRIPT), "--mock-root", str(root), "--probe-only", "--ipc-path", "/tmp/zmq.sock"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_direct.returncode, 0, p_direct.stderr)
            self.assertNotIn("TOP_SECRET_MUST_NOT_APPEAR", p_direct.stdout)
            self.assertNotIn("secret-host-name-not-leaked", p_direct.stdout)
            snap = json.loads(p_direct.stdout)
            self.assertEqual(snap["cpu_env"]["logical_cpus"], 2)
            self.assertEqual(snap["cpu_env"]["numa_nodes"], 2)
            self.assertEqual(snap["cpu_env"]["scaling_governors"], ["performance"])
            self.assertEqual(snap["cpu_env"]["thread_env_whitelist"]["OMP_NUM_THREADS"], "4")
            self.assertAlmostEqual(snap["memory_kfd"]["kfd_available_gib"], 112.0, places=2)
            self.assertEqual(snap["os_knobs"]["ipc_socket_path_len"], len("/tmp/zmq.sock"))

            # Parity check through unified CLI `dcu_tools.py collect-env`
            p_cli = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "collect-env", "--mock-root", str(root), "--probe-only", "--ipc-path", "/tmp/zmq.sock"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_cli.returncode, 0, p_cli.stderr)
            snap_cli = json.loads(p_cli.stdout)
            self.assertEqual(snap_cli["host_fingerprint_hash"], snap["host_fingerprint_hash"])
            self.assertEqual(snap_cli["memory_kfd"], snap["memory_kfd"])

    def test_pure_cli_readme_two_repeat_end_to_end_without_seed_attempt(self) -> None:
        """100% pure CLI walkthrough reproducing README.md (ZERO internal _seed_attempt calls!)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws_dir = tmp / "runs"

            # Prepare mock Linux root for collect-env (used identically for preflight & in-window!)
            mock_root = tmp / "mockroot"
            (mock_root / "proc" / "sys" / "kernel" / "random").mkdir(parents=True)
            (mock_root / "proc" / "sys" / "kernel" / "random" / "boot_id").write_text("boot-cli-01\n", encoding="utf-8")
            (mock_root / "proc" / "sys" / "kernel" / "numa_balancing").write_text("0\n", encoding="utf-8")
            (mock_root / "proc" / "cpuinfo").write_text("processor : 0\nmodel name : Generic-CPU\n", encoding="utf-8")
            (mock_root / "sys" / "devices" / "system" / "node").mkdir(parents=True)
            (mock_root / "sys" / "devices" / "system" / "node" / "online").write_text("0-1\n", encoding="utf-8")
            (mock_root / "sys" / "devices" / "system" / "cpu" / "cpu0" / "cpufreq").mkdir(parents=True)
            (mock_root / "sys" / "devices" / "system" / "cpu" / "cpu0" / "cpufreq" / "scaling_governor").write_text("performance\n", encoding="utf-8")
            (mock_root / "sys" / "kernel" / "debug" / "kfd").mkdir(parents=True)
            (mock_root / "sys" / "kernel" / "debug" / "kfd" / "mem_limit").write_text(
                "System mem used 16384 out of 131072\n", encoding="utf-8"
            )
            (mock_root / "etc").mkdir(parents=True)
            (mock_root / "etc" / "hostname").write_text("doc-node-01\n", encoding="utf-8")
            (mock_root / "mock_disks.json").write_text(
                json.dumps({"root_free_gib": 80.0, "docker_root_free_gib": 120.0, "work_free_gib": 300.0}),
                encoding="utf-8",
            )
            (mock_root / "mock_accelerator.json").write_text(
                json.dumps({"driver_version": "6.2.0", "clock_policy": "fixed-max"}),
                encoding="utf-8",
            )

            # Step 1a: Freeze baseline exp-a via CLI (also test unconfirmed READY + --resume with CLI flags!)
            p_clar = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "plan", "exp-a", "--workspace", str(ws_dir),
                    "--single-run-baseline", "--question", "Does FP8 KV cache improve throughput?",
                    "--purpose", "target", "--workload-hash", "sha256:dataset-v1",
                    "--primary-metric", "output_token_throughput", "--window", "full", "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_clar.returncode, EXIT_NEEDS_CLARIFICATION, p_clar.stdout + p_clar.stderr)
            draft_id = json.loads(p_clar.stdout)["draft_id"]

            # Resume using direct CLI flags (NO manual JSON file required!)
            p_res = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "plan", "exp-a", "--workspace", str(ws_dir),
                    "--resume", draft_id, "--cache-mode", "cold", "--min-context-length", "32768", "--confirm",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_res.returncode, EXIT_READY, p_res.stdout + p_res.stderr)

            # Step 1b: Freeze candidate exp-b --from exp-a (TRUE inheritance: no need to re-type cache/context/metric!)
            p_b = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "plan", "exp-b", "--workspace", str(ws_dir),
                    "--from", "exp-a", "--question", "Candidate B FP8 KV cache speedup?", "--confirm",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_b.returncode, EXIT_READY, p_b.stdout + p_b.stderr)
            self.assertIn("已从基线继承", p_b.stdout)

            # Preflight with REAL frozen plan/manifest.json + default built-in generic_rules.v1.json (MUST PASS!)
            env_pre_p = tmp / "env_preflight.json"
            p_env_pre = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "collect-env", "--mode", "preflight",
                    "--mock-root", str(mock_root), "--probe-only", "--out", str(env_pre_p),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_env_pre.returncode, 0, p_env_pre.stderr)

            p_pf = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "preflight", "exp-b",
                    "--workspace", str(ws_dir), "--env", str(env_pre_p),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_pf.returncode, EXIT_READY, p_pf.stdout + p_pf.stderr)
            self.assertIn("PASS", p_pf.stdout)

            # Step 2: Import 2 baseline repeats (A01, A02) and 2 candidate repeats (B01, B02) purely via CLI
            srv_log = tmp / "server.log"
            srv_log.write_text(
                "context_length: 32768\nGPU KV cache size: 1,048,576 tokens\nstep_ms: 14.2\n",
                encoding="utf-8",
            )
            prom_b = tmp / "before.prom"
            prom_a = tmp / "after.prom"
            prom_b.write_text("vllm:prefix_cache_hits_total 10 1700000000000\n", encoding="utf-8")
            prom_a.write_text("vllm:prefix_cache_hits_total 10 1700000010000\n", encoding="utf-8")

            for exp_id, aid, dur in (("exp-a", "A01", 10.0), ("exp-a", "A02", 10.0), ("exp-b", "B01", 9.0), ("exp-b", "B02", 8.9)):
                env_rt_p = tmp / f"env_{aid}.json"
                cpu_rt_p = tmp / f"cpu_{aid}.csv"
                # Collect in-window env & CPU telemetry via CLI
                # First collect env snapshot so we know its real monotonic_anchor_ns & utc_anchor
                (mock_root / "mock_cpu_telemetry.json").write_text(
                    json.dumps([{"host_busy_pct": 30.0, "host_iowait_pct": 0.3, "host_steal_pct": 0.0, "cgroup_throttled_ratio": 0.0}]),
                    encoding="utf-8",
                )
                p_ce = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "collect-env", "--mode", "in-window",
                        "--mock-root", str(mock_root), "--probe-only",
                        "--image-digest", "sha256:img-v1",
                        "--out", str(env_rt_p), "--cpu-telemetry-out", str(cpu_rt_p),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_ce.returncode, 0, p_ce.stderr)
                from dcu_test_tools.validator import parse_rfc3339

                env_snap = json.loads(env_rt_p.read_text(encoding="utf-8"))
                cap_dt = parse_rfc3339(env_snap["captured_at"]).astimezone(timezone.utc)
                # Use REAL vllm naive local completion time 'YYYYMMDD-HHMMSS' in UTC+8 (NOT fake UTC RFC3339!)
                end_utc = cap_dt + timedelta(seconds=dur - 2.0)
                end_cst = end_utc.astimezone(timezone(timedelta(hours=8)))
                vllm_local_end_date = end_cst.strftime("%Y%m%d-%H%M%S")

                bench_p = tmp / f"{aid}.json"
                bench_p.write_text(
                    json.dumps(
                        {
                            "backend": "vllm",
                            "date": vllm_local_end_date,
                            "num_prompts": 4,
                            "completed": 4,
                            "duration": dur,
                            "output_throughput": round(80.0 / dur, 2),
                            "input_lens": [512, 512, 512, 512],
                            "output_lens": [20, 20, 20, 20],
                            "ttfts": [0.05, 0.05, 0.05, 0.05],
                            "itls": [[0.01] * 19] * 4,
                            "errors": ["", "", "", ""],
                        }
                    ),
                    encoding="utf-8",
                )
                p_imp = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "import-bench", exp_id, aid,
                        "--workspace", str(ws_dir),
                        "--source", str(bench_p),
                        "--date-tz", "+08:00",
                        "--metrics-before", str(prom_b), "--metrics-after", str(prom_a),
                        "--server-log", str(srv_log),
                        "--env-runtime", str(env_rt_p),
                        "--cpu-telemetry", str(cpu_rt_p),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_imp.returncode, EXIT_READY, p_imp.stdout + p_imp.stderr)

            # Step 3: Run `report exp-b` via CLI -> MUST pass 2/2 valid pairs & elect B!
            p_rep1 = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "report", "exp-b", "--workspace", str(ws_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_rep1.returncode, EXIT_READY, p_rep1.stdout + p_rep1.stderr)
            self.assertIn("候选方案 B", p_rep1.stdout)
            self.assertIn("2 / 2", p_rep1.stdout)
            self.assertIn("入选", p_rep1.stdout)

            # Step 3b: Running `report exp-b` a SECOND time MUST be idempotent (exit 0, NO CONFLICT!)
            p_rep2 = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "report", "exp-b", "--workspace", str(ws_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_rep2.returncode, EXIT_READY, p_rep2.stdout + p_rep2.stderr)
            self.assertEqual(p_rep1.stdout, p_rep2.stdout)

            # Step 3c: Running `report exp-b --public-export --json` MUST NOT serve unredacted private cache!
            p_pub = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "report", "exp-b", "--workspace", str(ws_dir), "--public-export", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_pub.returncode, EXIT_READY, p_pub.stdout + p_pub.stderr)
            pub_obj = json.loads(p_pub.stdout)
            self.assertIn("-pub-", pub_obj["comparison_id"])
            self.assertNotIn("polluted_locators", pub_obj["pairs"][0])

            # Step 3d: Missing --verdict-script fails cleanly (no silent fallback to built-in PASS!)
            p_missing_vs = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "report", "exp-b", "--workspace", str(ws_dir),
                    "--verdict-script", str(tmp / "nonexistent_verdict.py"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_missing_vs.returncode, 0)
            self.assertNotIn("Traceback", p_missing_vs.stderr)

            # Step 3e: Malformed --pair gives clean human error (zero Python traceback!)
            p_bad = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "compare", "Cbad", "--workspace", str(ws_dir), "--pair", "exp-a=exp-b"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertNotIn("Traceback", p_bad.stderr)

            # Step 3f: Tampering with exp-a frozen plan AFTER cached report MUST be caught (exit 4 CONFLICT!)
            plan_a_p = ws_dir / "experiments" / "exp-a" / "plan" / "manifest.json"
            plan_a_p.write_text(plan_a_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
            p_tamp = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "report", "exp-b", "--workspace", str(ws_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_tamp.returncode, EXIT_CONFLICT, p_tamp.stdout + p_tamp.stderr)


class TestFeynmanAndJobsRegressions(unittest.TestCase):
    """Explicit regression tests for every physics, statistical, security, and UX defect caught in review."""

    def test_missing_env_runtime_cannot_bypass_host_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(min_valid_pairs=1), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0, include_env_runtime=False)
            evaluate_plan(
                ws, "expB", _base_plan_draft(single_run_baseline=False, min_valid_pairs=1), from_exp_id="expA", confirm=True
            )
            _seed_attempt(ws, "expB", "B01", wall_seconds=7.0, include_env_runtime=False)
            res = compare_experiments(
                ws, "C_no_env",
                [{"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"}],
            )
            self.assertFalse(res["comparison"]["formal_pass"])
            self.assertEqual(res["comparison"]["comparison_verdict"], "insufficient_evidence")

    def test_duplicate_pair_rejected_cannot_forge_two_valid_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expA", _base_plan_draft(min_valid_pairs=2), confirm=True)
            _seed_attempt(ws, "expA", "A01", wall_seconds=10.0)
            evaluate_plan(ws, "expB", _base_plan_draft(single_run_baseline=False, min_valid_pairs=2), from_exp_id="expA", confirm=True)
            _seed_attempt(ws, "expB", "B01", wall_seconds=8.0)
            with self.assertRaises(ValueError):
                compare_experiments(
                    ws, "C_dup",
                    [
                        {"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"},
                        {"slot_id": "s2", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"},
                    ],
                )

    def test_steady_20_80_grid_alignment_zero_phantom_speedup_and_live_counter_offset(self) -> None:
        """Feynman's exact counterexample: n_gen=200, delta=9 every 100ms, true rate=90.0 tok/s (NOT 92.31!)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws = ExperimentWorkspace(tmp / "ws")
            evaluate_plan(ws, "expS", _base_plan_draft(window="steady_20_80"), confirm=True)
            ws.create_attempt("expS", "S01", initial_state="running")
            raw_dir = ws.attempt_dir("expS", "S01") / "raw"

            # Live server Prometheus counter starts at 1,000,000; 22 steps of +9 (=198) + 1 step of +2 (=200)
            sgl = tmp / "sgl.json"
            sgl.write_text(
                json.dumps(
                    {
                        "backend": "sglang",
                        "num_prompts": 2,
                        "completed": 2,
                        "duration": 2.3,
                        "input_lens": [128, 128],
                        "output_lens": [100, 100],
                        "ttfts": [0.05, 0.05],
                        "itls": [[0.01] * 99, [0.01] * 99],
                        "errors": ["", ""],
                    }
                ),
                encoding="utf-8",
            )
            base_offset = 1_000_000
            samples = [{"ts_ns": 1_000_000_000, "cum_gen_tokens": base_offset, "is_baseline": True}]
            cum = base_offset
            for step in range(1, 23):
                cum += 9
                samples.append({"ts_ns": 1_000_000_000 + step * 100_000_000, "cum_gen_tokens": cum})
            samples.append({"ts_ns": 1_000_000_000 + 23 * 100_000_000, "cum_gen_tokens": cum + 2})

            imp = import_official_bench_serving(sgl, raw_dir, run_attempt_id="S01", periodic_gen_samples=samples)
            ws.update_receipt("expS", "S01", state="completed", clock_anchor=imp["clock_anchor"])
            aud = audit_attempt(ws, "expS", "S01")
            steady = aud["metrics"]["windows"]["steady_20_80"]
            self.assertEqual(steady["status"], "computed", steady)
            self.assertAlmostEqual(steady["value"], 90.0, places=3)

    def test_long_context_short_decode_preserves_tpot_and_negative_cached_tokens_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expL", _base_plan_draft(cache_mode="cold"), confirm=True)
            ws.create_attempt("expL", "L01", initial_state="running")
            raw_dir = ws.attempt_dir("expL", "L01") / "raw"

            # 128K prefill: TTFT = 25,000ms, 16-token decode = 300ms (20 ms/tok); ttft/e2e = 0.988!
            t0 = 1_000_000_000
            ft = t0 + 25_000_000_000
            comp = ft + 300_000_000
            (raw_dir / "submitted.jsonl").write_text(
                json.dumps(
                    {
                        "schema_version": 1, "run_attempt_id": "L01", "request_id": "r0", "request_attempt_id": 1,
                        "is_warmup": False, "planned_at_ns": t0, "dispatched_at_ns": t0, "dispatch_status": "dispatched",
                    }
                ) + "\n",
                encoding="utf-8",
            )
            (raw_dir / "requests.jsonl").write_text(
                json.dumps(
                    {
                        "schema_version": 1, "run_attempt_id": "L01", "request_id": "r0", "request_attempt_id": 1,
                        "status": "completed", "clock": "monotonic", "time_unit": "ns",
                        "submitted_at_ns": t0, "first_token_at_ns": ft, "completed_at_ns": comp,
                        "prompt_tokens": 131072, "output_tokens": 16, "cached_tokens": -1,
                        "error_class": None, "source_locator": "requests.jsonl:1",
                    }
                ) + "\n",
                encoding="utf-8",
            )
            ws.update_receipt("expL", "L01", state="completed")
            aud = audit_attempt(ws, "expL", "L01")
            # Long-context 20 ms/tok TPOT MUST be preserved (NOT dropped as fake_tpot)!
            self.assertEqual(aud["metrics"]["latency_ms"]["fake_tpot_count"], 0)
            self.assertAlmostEqual(aud["metrics"]["latency_ms"]["p50_tpot_ms"], 20.0, places=2)
            # Negative cached_tokens = -1 MUST NOT get cold-cache PASS!
            self.assertNotEqual(aud["metrics"]["cache_audit"]["status"], "PASS")
            self.assertFalse(aud["metrics"]["raw_structure_valid"])

    def test_cpu_partial_client_only_stale_window_and_raw_proc_stat_ticks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expCpu", _base_plan_draft(), confirm=True)

            # 1. Client loop_lag only (with valid ts_ns & boot_id, no host health cols) -> partial_client_only (NOT clean!)
            adir1 = _seed_attempt(ws, "expCpu", "U1", include_cpu_csv=False)
            (adir1 / "raw" / "cpu_telemetry.csv").write_text(
                "ts_ns,boot_id,role,client_loop_lag_ms\n"
                "1000001000000,boot-0001-aaaa,client,1.2\n"
                "1000002000000,boot-0001-aaaa,client,1.5\n",
                encoding="utf-8",
            )
            a1 = audit_attempt(ws, "expCpu", "U1")
            self.assertEqual(a1["metrics"]["cpu_health"]["status"], "partial_client_only")
            self.assertEqual(a1["manifest"]["fields"]["measurement.cpu_health"]["status"], "unknown")

            # 2. Yesterday's stale ts_ns outside run monotonic window -> missing (out_of_window)!
            adir2 = _seed_attempt(ws, "expCpu", "U2", include_cpu_csv=False)
            (adir2 / "raw" / "cpu_telemetry.csv").write_text(
                "ts_ns,boot_id,host_busy_pct,host_iowait_pct\n50000000000,boot-0001-aaaa,10.0,0.1\n",
                encoding="utf-8",
            )
            a2 = audit_attempt(ws, "expCpu", "U2")
            self.assertEqual(a2["metrics"]["cpu_health"]["status"], "missing")
            self.assertIn("out_of_window", a2["metrics"]["cpu_health"]["reason"])

            # 3. Raw /proc/stat tick columns (iowait separate from idle) -> clean & verified!
            adir3 = _seed_attempt(ws, "expCpu", "U3", include_cpu_csv=False)
            (adir3 / "raw" / "cpu_telemetry.csv").write_text(
                "ts_ns,boot_id,cpu_user,cpu_nice,cpu_system,cpu_idle,cpu_iowait,cpu_irq,cpu_softirq,cpu_steal\n"
                "1000001000000,boot-0001-aaaa,100,0,50,800,5,0,0,0\n"
                "1000002000000,boot-0001-aaaa,120,0,60,868,7,0,0,0\n",
                encoding="utf-8",
            )
            a3 = audit_attempt(ws, "expCpu", "U3")
            self.assertEqual(a3["metrics"]["cpu_health"]["status"], "clean")
            self.assertGreater(a3["metrics"]["cpu_health"]["host_iowait_p95_pct"], 0.0)
            self.assertEqual(a3["manifest"]["fields"]["measurement.cpu_health"]["status"], "verified")

    def test_mixed_cache_mode_require_same_direction_false_and_verdict_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws = ExperimentWorkspace(tmp / "ws")
            draft = _base_plan_draft(cache_mode="mixed", min_valid_pairs=2)
            draft["stability_policy"]["require_same_direction"] = False
            evaluate_plan(ws, "expA", draft, confirm=True)
            for rid in ("A01", "A02", "A03"):
                _seed_attempt(ws, "expA", rid, wall_seconds=10.0, cached_tokens_none=True)

            draft_b = _base_plan_draft(cache_mode="mixed", min_valid_pairs=2, single_run_baseline=False)
            draft_b["stability_policy"]["require_same_direction"] = False
            evaluate_plan(ws, "expB", draft_b, from_exp_id="expA", confirm=True)
            # +10%, +12%, -0.5% -> median is +10% => B MUST win (NOT A!), and mixed cache_mode MUST pass!
            _seed_attempt(ws, "expB", "B01", wall_seconds=9.09, cached_tokens_none=True)
            _seed_attempt(ws, "expB", "B02", wall_seconds=8.93, cached_tokens_none=True)
            _seed_attempt(ws, "expB", "B03", wall_seconds=10.05, cached_tokens_none=True)

            slots = [
                {"slot_id": "s1", "baseline_exp_id": "expA", "baseline_run_id": "A01", "candidate_exp_id": "expB", "candidate_run_id": "B01"},
                {"slot_id": "s2", "baseline_exp_id": "expA", "baseline_run_id": "A02", "candidate_exp_id": "expB", "candidate_run_id": "B02"},
                {"slot_id": "s3", "baseline_exp_id": "expA", "baseline_run_id": "A03", "candidate_exp_id": "expB", "candidate_run_id": "B03"},
            ]
            res = compare_experiments(ws, "C_mix", slots)
            self.assertTrue(res["comparison"]["formal_pass"], res["comparison"])
            self.assertEqual(res["comparison"]["winner"], "B")

            # Crashing external verdict script MUST NOT fall back to PASS!
            crash_py = tmp / "crash_verdict.py"
            crash_py.write_text("import sys; sys.stderr.write('boom\\n'); sys.exit(2)\n", encoding="utf-8")
            res_crash = compare_experiments(ws, "C_crash", slots, verdict_script=crash_py)
            self.assertFalse(res_crash["comparison"]["formal_pass"])
            self.assertEqual(res_crash["comparison"]["verdict_status"], "INCONCLUSIVE")

    def test_preflight_duplicate_rule_canary_zero_leak_applies_to_and_terminal_receipt_lock(self) -> None:
        canary = "SUPER_SECRET_CANARY_DUP_777"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            priv_dup = {
                "bundle_id": f"priv-{canary}",
                "version": "1.0.0",
                "visibility": "private",
                "rules": [
                    {
                        "rule_id": "GEN-DISK-001",
                        "title": "Dup rule",
                        "severity": "warn",
                        "applies_to": {"all": True},
                        "verified_date": "2026-12-24",
                        "evidence": canary,
                        "expiry_condition": "none",
                        "when": {"op": "lt", "field": "env.disks.root_free_gib", "value": 5},
                        "message": canary,
                        "remediation": canary,
                    }
                ],
            }
            p_dup = tmp / "priv_dup.json"
            p_dup.write_text(json.dumps(priv_dup), encoding="utf-8")
            clean_env = {
                "disks": {"root_free_gib": 100, "work_free_gib": 200},
                "os_knobs": {"ipc_socket_path": None},
                "memory_kfd": {"kfd_available_gib": 128},
                "cpu_env": {"numa_balancing": 0},
                "packages": {"vllm": "0.8.0", "sglang": None},
            }
            r_pub = run_preflight(
                env_snapshot=clean_env,
                plan_manifest={},
                rule_paths=[GENERIC_RULES_PATH, p_dup],
                public_export=True,
            )
            self.assertEqual(r_pub["status"], "BLOCKED")
            self.assertNotIn(canary, json.dumps(r_pub))
            self.assertIn("DUPLICATE_RULE_ID", r_pub["errors"])

            # SGLang-only rule must be not_applicable on a vLLM-only host (never false BLOCK!)
            sgl_rule = {
                "bundle_id": "sgl-only",
                "version": "1.0.0",
                "rules": [
                    {
                        "rule_id": "SGL-001",
                        "title": "SGLang check",
                        "severity": "error",
                        "applies_to": {"env.packages.sglang": "0.4.0"},
                        "verified_date": "2026-12-24",
                        "evidence": "test",
                        "expiry_condition": "none",
                        "when": {"op": "eq", "field": "env.cpu_env.numa_balancing", "value": 0},
                        "message": "bad",
                        "remediation": "fix",
                    }
                ],
            }
            p_sgl = tmp / "sgl_rule.json"
            p_sgl.write_text(json.dumps(sgl_rule), encoding="utf-8")
            r_vllm = run_preflight(env_snapshot=clean_env, plan_manifest={}, rule_paths=[GENERIC_RULES_PATH, p_sgl])
            self.assertEqual(r_vllm["status"], "PASS", r_vllm)

            # Terminal receipt immutability + inspect_only=True callback verification + safe_id validation
            ws = ExperimentWorkspace(tmp / "ws")
            with self.assertRaises(ValueError):
                ws.exp_dir("../escape")
            evaluate_plan(ws, "expT", _base_plan_draft(), confirm=True)
            ws.create_attempt("expT", "T01", initial_state="completed")
            with self.assertRaises(WorkspaceConflictError):
                ws.update_receipt("expT", "T01", clock_anchor={"tampered": True})

            ws.create_attempt("expT", "T02", host="198.51.100.10", initial_state="launch_unknown")
            tok = json.loads((ws.attempt_dir("expT", "T02") / "receipt.json").read_text(encoding="utf-8"))["attempt_token"]
            seen_inspect = []

            def _job_status(host: str, job_id: str, inspect_only: bool = False) -> Dict[str, Any]:
                seen_inspect.append(inspect_only)
                return {"job_id": job_id, "state": "running"}

            ws.reconcile_launch_unknown(
                "expT", "T02",
                job_list_fn=lambda h, inc: {"complete": True, "jobs": [{"job_id": f"{tok}-1"}]},
                job_status_fn=_job_status,
            )
            self.assertEqual(seen_inspect, [True])

    def test_round2_asymmetric_steady_flat_itls_cpu_cols_and_compare_gates(self) -> None:
        """Regressions for all 6 Round-2 Feynman & Jobs defects."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws = ExperimentWorkspace(tmp / "ws")

            # 1. Feynman's exact asymmetric snap+interp counterexample: MUST yield 100.0 tok/s (NOT 103.45!)
            evaluate_plan(ws, "expAsym", _base_plan_draft(window="steady_20_80"), confirm=True)
            ws.create_attempt("expAsym", "A1", initial_state="running")
            raw_a = ws.attempt_dir("expAsym", "A1") / "raw"
            sgl = tmp / "asym.json"
            sgl.write_text(
                json.dumps(
                    {
                        "backend": "sglang",
                        "num_prompts": 2,
                        "completed": 2,
                        "duration": 2.3,
                        "input_lens": [128, 128],
                        "output_lens": [100, 100],
                        "ttfts": [0.05, 0.05],
                        "itls": [[0.01] * 99, [0.01] * 99],
                        "errors": ["", ""],
                    }
                ),
                encoding="utf-8",
            )
            # Sample 0 (0.70s, cum=35), Sample 1 (same ts 0.70s, +9 -> cum=44 >= 40, NOT interpolated),
            # then 10 tokens per 0.10s up to cum=164 at 1.90s (t80=1.86s interpolated -> k80=160), remainder to 200
            samples = [
                {"ts_ns": 1_700_000_000, "cum_gen_tokens": 35},
                {"ts_ns": 1_700_000_000, "cum_gen_tokens": 44},
            ]
            cum = 44
            for step in range(1, 13):  # +120 -> 164 at 1.90s
                cum += 10
                samples.append({"ts_ns": 1_700_000_000 + step * 100_000_000, "cum_gen_tokens": cum})
            for step in range(13, 17):  # +36 -> 200
                inc = 9
                cum += inc
                samples.append({"ts_ns": 1_700_000_000 + step * 100_000_000, "cum_gen_tokens": cum})
            imp = import_official_bench_serving(sgl, raw_a, run_attempt_id="A1", periodic_gen_samples=samples)
            ws.update_receipt("expAsym", "A1", state="completed", clock_anchor=imp["clock_anchor"])
            aud_asym = audit_attempt(ws, "expAsym", "A1")
            self.assertEqual(aud_asym["metrics"]["windows"]["steady_20_80"]["status"], "computed")
            self.assertAlmostEqual(aud_asym["metrics"]["windows"]["steady_20_80"]["value"], 100.0, places=3)

            # 2. Flat ITLs without e2e_latencies: preserves real TTFT, keeps E2E/TPOT honestly None
            ws.create_attempt("expAsym", "A2", initial_state="running")
            flat_p = tmp / "flat.json"
            flat_p.write_text(
                json.dumps(
                    {
                        "backend": "vllm",
                        "num_prompts": 2,
                        "completed": 2,
                        "duration": 4.0,
                        "input_lens": [256, 256],
                        "output_lens": [100, 100],
                        "ttfts": [0.5, 0.6],
                        "itls": [0.01, 0.01],  # flat, not per-request list[list[float]]
                        "errors": ["", ""],
                    }
                ),
                encoding="utf-8",
            )
            imp_f = import_official_bench_serving(flat_p, ws.attempt_dir("expAsym", "A2") / "raw", run_attempt_id="A2")
            ws.update_receipt("expAsym", "A2", state="completed", clock_anchor=imp_f["clock_anchor"])
            aud_f = audit_attempt(ws, "expAsym", "A2")
            self.assertAlmostEqual(aud_f["metrics"]["latency_ms"]["p50_ttft_ms"], 550.0, places=2)
            self.assertIsNone(aud_f["metrics"]["latency_ms"]["p50_e2e_ms"])
            self.assertIsNone(aud_f["metrics"]["latency_ms"]["p50_tpot_ms"])
            self.assertIn("duplicate_submitted_keys", aud_f["metrics"]["request_accounting"])

            # 3. CPU CSV omitting ts_ns / boot_id MUST return missing (cannot bypass window/boot checks!)
            adir_nb = _seed_attempt(ws, "expAsym", "A3", include_cpu_csv=False)
            (adir_nb / "raw" / "cpu_telemetry.csv").write_text("host_busy_pct,host_iowait_pct\n10.0,0.1\n", encoding="utf-8")
            aud_nb = audit_attempt(ws, "expAsym", "A3")
            self.assertEqual(aud_nb["metrics"]["cpu_health"]["status"], "missing")
            self.assertEqual(aud_nb["manifest"]["fields"]["measurement.cpu_health"]["status"], "unknown")

            # 4. Strict required_rule_bundles check + cross-experiment mix + 0.0% tie + asymmetric cpu_env
            d_req = _base_plan_draft(min_valid_pairs=1, min_effect_pct=0.0)
            d_req["required_rule_bundles"] = [{"bundle_id": "site-private", "min_version": "1.0.0", "expected_sha256": "a" * 64}]
            evaluate_plan(ws, "expReqA", d_req, confirm=True)
            # Save a generic-only PASS preflight.json (does NOT contain 'site-private'!)
            ws.save_preflight("expReqA", {"status": "PASS", "rule_bundle": {"version": "gen@1.0.0", "sha256": "b" * 64}, "bundles": [{"bundle_id": "dcu-test-tools-generic", "version": "1.0.0", "sha256": "b" * 64}]})
            _seed_attempt(ws, "expReqA", "R1", wall_seconds=10.0)

            d_req_b = _base_plan_draft(single_run_baseline=False, min_valid_pairs=1, min_effect_pct=0.0)
            evaluate_plan(ws, "expReqB", d_req_b, from_exp_id="expReqA", confirm=True)
            ws.save_preflight("expReqB", {"status": "PASS", "rule_bundle": {"version": "gen@1.0.0", "sha256": "b" * 64}, "bundles": [{"bundle_id": "dcu-test-tools-generic", "version": "1.0.0", "sha256": "b" * 64}]})
            _seed_attempt(ws, "expReqB", "R2", wall_seconds=10.0)

            res_req = compare_experiments(
                ws, "C_req",
                [{"slot_id": "s1", "baseline_exp_id": "expReqA", "baseline_run_id": "R1", "candidate_exp_id": "expReqB", "candidate_run_id": "R2"}],
            )
            self.assertFalse(res_req["comparison"]["formal_pass"])
            self.assertTrue(any("site-private" in m for m in res_req["comparison"]["missing_evidence"]))

            # 0.0% tie under min_effect_pct=0.0 MUST NOT declare A winner!
            evaluate_plan(ws, "expTieA", _base_plan_draft(min_valid_pairs=1, min_effect_pct=0.0), confirm=True)
            _seed_attempt(ws, "expTieA", "T1", wall_seconds=10.0)
            evaluate_plan(ws, "expTieB", _base_plan_draft(single_run_baseline=False, min_valid_pairs=1, min_effect_pct=0.0), from_exp_id="expTieA", confirm=True)
            _seed_attempt(ws, "expTieB", "T2", wall_seconds=10.0)
            res_tie = compare_experiments(
                ws, "C_tie",
                [{"slot_id": "s1", "baseline_exp_id": "expTieA", "baseline_run_id": "T1", "candidate_exp_id": "expTieB", "candidate_run_id": "T2"}],
            )
            self.assertFalse(res_tie["comparison"]["formal_pass"])
            self.assertIsNone(res_tie["comparison"]["winner"])

            # Mixing two candidate experiments in one compare MUST raise ValueError
            with self.assertRaises(ValueError):
                compare_experiments(
                    ws, "C_mix_exp",
                    [
                        {"slot_id": "s1", "baseline_exp_id": "expTieA", "baseline_run_id": "T1", "candidate_exp_id": "expTieB", "candidate_run_id": "T2"},
                        {"slot_id": "s2", "baseline_exp_id": "expTieA", "baseline_run_id": "T1_other", "candidate_exp_id": "expReqB", "candidate_run_id": "R2"},
                    ],
                )

            # 5. Preflight indeterminate CLI output prints honest Chinese notice (not negative failure message)
            env_ind = tmp / "env_ind.json"
            env_ind.write_text(json.dumps({"disks": {}}), encoding="utf-8")
            p_ind = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "preflight", "expTieA", "--workspace", str(tmp / "ws"), "--env", str(env_ind)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_ind.returncode, EXIT_BLOCKED)
            self.assertIn("无法采集该项指标", p_ind.stdout)


class TestP1FeaturesAndRealMachineCalibrations(unittest.TestCase):
    """Tests for P1 features (run wrapper, --evidence-dir, openai_jsonl, BC-EVAL-08/09, real hy-smi & remote-mcp formats)."""

    def test_real_hy_smi_parser_and_remote_mcp_wrapped_job_status(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("collect_env_mod", COLLECT_ENV_SCRIPT)
        assert spec is not None and spec.loader is not None
        ce = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ce)

        parsed = ce.parse_hy_rocm_smi_outputs(
            driver_out="================================\nDriver Version: 6.4.2-V2.1.0\n",
            product_out="HCU[0] : Card Series: Generic-DCU-64G\nHCU[1] : Card Series: Generic-DCU-64G\n",
            vbios_out="HCU[0] : VBIOS version: 6.314.0001\nHCU[1] : VBIOS version: 6.314.0001\n",
            perf_out="HCU[0] : Performance Level: manual\nHCU[1] : Performance Level: manual\n",
        )
        self.assertEqual(parsed["driver_version"], "6.4.2-V2.1.0")
        self.assertEqual(parsed["device_model"], "Generic-DCU-64G")
        self.assertEqual(parsed["device_count"], 2)
        self.assertEqual(parsed["vbios"], "6.314.0001")
        self.assertEqual(parsed["clock_policy"], "manual")

        # Real remote-mcp jobToolResponse wraps JobRecord under "job", and jobListResponse signals warnings
        from dcu_test_tools.workspace import detect_remote_mcp_capabilities

        caps = detect_remote_mcp_capabilities(["job_start", "job_list", "job_status", "fleet_status"])
        self.assertTrue(caps["job_status"])
        self.assertFalse(caps["job_annotate"])

        with tempfile.TemporaryDirectory() as tmpdir:
            ws = ExperimentWorkspace(Path(tmpdir))
            evaluate_plan(ws, "expRm", _base_plan_draft(), confirm=True)
            ws.create_attempt("expRm", "R1", host="198.51.100.10", initial_state="launch_unknown")
            tok = json.loads((ws.attempt_dir("expRm", "R1") / "receipt.json").read_text(encoding="utf-8"))["attempt_token"]

            # Warnings in job_list MUST keep launch_unknown (never assume absent!)
            r_warn = ws.reconcile_launch_unknown(
                "expRm", "R1",
                job_list_fn=lambda h, inc: {"jobs": [], "warnings": ["host sync timeout"]},
                job_status_fn=lambda h, j, inspect_only=True: {},
            )
            self.assertEqual(r_warn["status"], "launch_unknown")
            self.assertFalse(r_warn["safe_to_retry"])

            # Wrapped {"job": {...}} response from real remote-mcp job_status
            r_ok = ws.reconcile_launch_unknown(
                "expRm", "R1",
                job_list_fn=lambda h, inc: {"jobs": [{"job_id": f"{tok}-j1", "state": "failed"}]},
                job_status_fn=lambda h, j, inspect_only=True: {
                    "job": {"job_id": j, "state": "failed", "lease_state": "released"}
                },
            )
            self.assertEqual(r_ok["status"], "reconciled_failed_released")
            self.assertTrue(r_ok["safe_to_retry"])

    def test_p1_openai_jsonl_adapter_evidence_dir_and_bc_eval_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws_dir = tmp / "runs"
            ws = ExperimentWorkspace(ws_dir)
            evaluate_plan(ws, "expO", _base_plan_draft(cache_mode="cold", min_valid_pairs=1), confirm=True)

            ev_dir = tmp / "ev_o1"
            ev_dir.mkdir()
            # Generic OpenAI-compatible JSONL (Adapter #2) with 1-token fake TPOT + usage.prompt_tokens_details.cached_tokens=0
            (ev_dir / "bench.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        {
                            "id": f"chatcmpl-{i}",
                            "status": "completed",
                            "start_offset_ms": i * 100.0,
                            "ttft_ms": 50.0,
                            "e2e_ms": 51.0,
                            "usage": {
                                "prompt_tokens": 256,
                                "completion_tokens": 1,
                                "prompt_tokens_details": {"cached_tokens": 0},
                            },
                        }
                    )
                    for i in range(4)
                ) + "\n",
                encoding="utf-8",
            )
            (ev_dir / "metrics_before.prom").write_text("vllm:num_preemptions_total 0\n", encoding="utf-8")
            (ev_dir / "metrics_after.prom").write_text("vllm:num_preemptions_total 3\n", encoding="utf-8")
            (ev_dir / "server.log").write_text("context_length: 32768\n", encoding="utf-8")

            p_imp = subprocess.run(
                [
                    sys.executable, str(CLI_SCRIPT), "import-bench", "expO", "O01",
                    "--workspace", str(ws_dir), "--evidence-dir", str(ev_dir), "--json",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_imp.returncode, EXIT_READY, p_imp.stdout + p_imp.stderr)
            out_obj = json.loads(p_imp.stdout)
            self.assertEqual(out_obj["source_kind"], "openai_jsonl")
            self.assertEqual(out_obj["cache_status"], "PASS")

            metrics = json.loads((ws.attempt_dir("expO", "O01") / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(metrics["diagnostics"]["fake_tpot_dominant"])
            self.assertTrue(metrics["diagnostics"]["server_preemptions_spike"])

    def test_p1_run_wrapper_end_to_end_with_local_metrics_and_failure_recording(self) -> None:
        import http.server
        import threading

        hits_val = [10]

        class _MetricsHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = f"vllm:prefix_cache_hits_total {hits_val[0]}\nvllm:num_preemptions_total 0\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _MetricsHandler)
        port = server.server_address[1]
        t_srv = threading.Thread(target=server.serve_forever, daemon=True)
        t_srv.start()

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                ws_dir = tmp / "runs"
                ws = ExperimentWorkspace(ws_dir)
                evaluate_plan(ws, "expRunA", _base_plan_draft(cache_mode="cold", min_valid_pairs=2), confirm=True)
                evaluate_plan(
                    ws,
                    "expRunB",
                    _base_plan_draft(single_run_baseline=False, cache_mode="cold", min_valid_pairs=2),
                    from_exp_id="expRunA",
                    confirm=True,
                )

                # Real /proc/stat + cgroup v1 (NO mock_cpu_telemetry.json shortcut!)
                mock_root = tmp / "mockroot"
                (mock_root / "proc" / "sys" / "kernel" / "random").mkdir(parents=True)
                (mock_root / "proc" / "sys" / "kernel" / "random" / "boot_id").write_text("boot-run-1\n", encoding="utf-8")
                (mock_root / "proc" / "stat").write_text(
                    "cpu  1000 0 200 8800 10 0 0 0\ncpu0 500 0 100 4400 5 0 0 0\ncpu1 500 0 100 4400 5 0 0 0\n",
                    encoding="utf-8",
                )
                (mock_root / "sys" / "fs" / "cgroup" / "cpu").mkdir(parents=True)
                (mock_root / "sys" / "fs" / "cgroup" / "cpu" / "cpu.stat").write_text(
                    "nr_periods 100\nnr_throttled 0\n", encoding="utf-8"
                )
                (mock_root / "etc").mkdir(parents=True)
                (mock_root / "etc" / "hostname").write_text("doc-node-run\n", encoding="utf-8")

                # Mock benchmark simulating startup overhead (0.25s) + active request window (dur_s) + /proc/stat tick progression
                mock_bench = tmp / "mock_bench.py"
                mock_bench.write_text(
                    "import json, os, pathlib, sys, time\n"
                    "out = sys.argv[sys.argv.index('--result-filename') + 1]\n"
                    "dur = float(sys.argv[sys.argv.index('--dur') + 1])\n"
                    "stat_p = pathlib.Path(sys.argv[sys.argv.index('--stat-file') + 1])\n"
                    "time.sleep(0.25)  # simulate startup import overhead\n"
                    "t0 = time.monotonic()\n"
                    "step = 0\n"
                    "while time.monotonic() - t0 < dur:\n"
                    "    step += 1\n"
                    "    tmp_s = stat_p.with_name(f'stat.tmp.{os.getpid()}')\n"
                    "    tmp_s.write_text(\n"
                    "        f'cpu  {1000 + step*25} 0 {200 + step*5} {8800 + step*70} 10 0 0 0\\n'\n"
                    "        f'cpu0 {500 + step*15} 0 {100 + step*3} {4400 + step*32} 5 0 0 0\\n'\n"
                    "        f'cpu1 {500 + step*10} 0 {100 + step*2} {4400 + step*38} 5 0 0 0\\n',\n"
                    "        encoding='utf-8',\n"
                    "    )\n"
                    "    try:\n"
                    "        os.replace(str(tmp_s), str(stat_p))\n"
                    "    except OSError:\n"
                    "        pass\n"
                    "    time.sleep(0.08)\n"
                    "payload = {'backend':'vllm','num_prompts':2,'completed':2,'duration':dur,"
                    "'input_lens':[128,128],'output_lens':[20,20],'ttfts':[0.05,0.05],'itls':[[0.01]*19]*2,'errors':['','']}\n"
                    "open(out, 'w', encoding='utf-8').write(json.dumps(payload))\n",
                    encoding="utf-8",
                )
                srv_log = tmp / "server.log"
                srv_log.write_text("context_length: 32768\n", encoding="utf-8")

                # Verify `run --help` documents `-- <压测命令 ...>`
                p_help = subprocess.run(
                    [sys.executable, str(CLI_SCRIPT), "run", "--help"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_help.returncode, 0)
                self.assertIn("-- <压测命令", p_help.stdout)

                # Run 2 repeats A01/A02 (dur=0.50s) and B01/B02 (dur=0.40s -> +25% throughput) end-to-end via `run`
                for exp_name, aid, dur_s in (
                    ("expRunA", "A01", "0.50"),
                    ("expRunA", "A02", "0.50"),
                    ("expRunB", "B01", "0.40"),
                    ("expRunB", "B02", "0.40"),
                ):
                    res_file = tmp / f"{aid}.json"
                    p_ok = subprocess.run(
                        [
                            sys.executable, str(CLI_SCRIPT), "run", exp_name, aid,
                            "--workspace", str(ws_dir),
                            "--metrics-url", f"http://127.0.0.1:{port}/metrics",
                            "--server-log", str(srv_log),
                            "--image-digest", "sha256:run-img-v1",
                            "--clock-policy", "manual",
                            "--mock-root", str(mock_root),
                            "--probe-only",
                            "--sample-interval-sec", "0.1",
                            "--json",
                            "--",
                            sys.executable, str(mock_bench),
                            "--result-filename", str(res_file),
                            "--dur", dur_s,
                            "--stat-file", str(mock_root / "proc" / "stat"),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(p_ok.returncode, EXIT_READY, p_ok.stdout + p_ok.stderr)
                    s_ok = json.loads(p_ok.stdout)
                    self.assertEqual(s_ok["state"], "completed")
                    self.assertEqual(s_ok["cache_status"], "PASS")
                    self.assertEqual(s_ok["cpu_status"], "clean")
                    self.assertEqual(s_ok["rejected_out_of_window_evidence"], [], s_ok)

                    obs_man = json.loads((ws.attempt_dir(exp_name, aid) / "manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(obs_man["fields"]["runtime.host"]["status"], "verified")
                    self.assertEqual(obs_man["fields"]["runtime.image_digest"]["status"], "verified")
                    obs_met = json.loads((ws.attempt_dir(exp_name, aid) / "metrics.json").read_text(encoding="utf-8"))
                    self.assertGreaterEqual(obs_met["cpu_health"]["samples"], 1)

                # Chain directly into `report expRunB` -> formal_pass=True, 2/2 valid pairs, winner B!
                p_rep = subprocess.run(
                    [sys.executable, str(CLI_SCRIPT), "report", "expRunB", "--workspace", str(ws_dir), "--json"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_rep.returncode, EXIT_READY, p_rep.stdout + p_rep.stderr)
                comp = json.loads(p_rep.stdout)
                self.assertTrue(comp["formal_pass"], comp)
                self.assertEqual(comp["winner"], "B")
                self.assertEqual(comp["valid_pair_count"], 2)
                self.assertEqual(comp["total_pair_count"], 2)

                # Ultra-short run with default 1.0s interval MUST still emit >=1 CPU row (never 0-row CSV!)
                short_bench = tmp / "short_bench.py"
                short_bench.write_text(
                    "import json, sys\n"
                    "out = sys.argv[sys.argv.index('--result-filename') + 1]\n"
                    "payload = {'backend':'vllm','num_prompts':1,'completed':1,'duration':0.5,"
                    "'input_lens':[64],'output_lens':[10],'ttfts':[0.02],'itls':[[0.01]*9],'errors':['']}\n"
                    "open(out, 'w', encoding='utf-8').write(json.dumps(payload))\n",
                    encoding="utf-8",
                )
                p_short = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "run", "expRunA", "A03",
                        "--workspace", str(ws_dir),
                        "--mock-root", str(mock_root),
                        "--probe-only",
                        "--sample-interval-sec", "1.0",
                        "--json",
                        "--",
                        sys.executable, str(short_bench), "--result-filename", str(tmp / "a03.json"),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_short.returncode, EXIT_READY, p_short.stdout + p_short.stderr)
                cpu_lines = (ws.attempt_dir("expRunA", "A03") / "raw" / "cpu_telemetry.csv").read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(cpu_lines), 2)
                self.assertTrue((ws.attempt_dir("expRunA", "A03") / "env_runtime.json").is_file())

                # Bad --metrics-url & missing --server-log: zero raw Traceback AND clean rollback (retryable attempt_id!)
                p_bad_url = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "run", "expRunA", "A_RETRY",
                        "--workspace", str(ws_dir),
                        "--metrics-url", "http://127.0.0.1:1/metrics",
                        "--result-file", str(tmp / "retry.json"),
                        "--mock-root", str(mock_root),
                        "--probe-only",
                        "--",
                        sys.executable, "-c", "pass",
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_bad_url.returncode, EXIT_FAIL)
                self.assertNotIn("Traceback", p_bad_url.stderr)
                self.assertFalse(ws.attempt_dir("expRunA", "A_RETRY").exists())

                p_bad_log = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "run", "expRunA", "A_RETRY",
                        "--workspace", str(ws_dir),
                        "--server-log", str(tmp / "no_such_server.log"),
                        "--result-file", str(tmp / "retry.json"),
                        "--",
                        sys.executable, "-c", "pass",
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_bad_log.returncode, EXIT_FAIL)
                self.assertNotIn("Traceback", p_bad_log.stderr)
                self.assertFalse(ws.attempt_dir("expRunA", "A_RETRY").exists())

                # Retrying the same attempt_id after fixing args succeeds cleanly!
                p_retry_ok = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "run", "expRunA", "A_RETRY",
                        "--workspace", str(ws_dir),
                        "--mock-root", str(mock_root),
                        "--probe-only",
                        "--sample-interval-sec", "0.1",
                        "--json",
                        "--",
                        sys.executable, str(short_bench), "--result-filename", str(tmp / "retry_ok.json"),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_retry_ok.returncode, EXIT_READY, p_retry_ok.stdout + p_retry_ok.stderr)

                # Failing benchmark command MUST record receipt state='failed' and exit 1
                p_fail = subprocess.run(
                    [
                        sys.executable, str(CLI_SCRIPT), "run", "expRunA", "A_FAIL",
                        "--workspace", str(ws_dir),
                        "--result-file", str(tmp / "never.json"),
                        "--mock-root", str(mock_root),
                        "--probe-only",
                        "--sample-interval-sec", "0.1",
                        "--",
                        sys.executable, "-c", "import sys; sys.exit(2)",
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(p_fail.returncode, 1)
                rec_f = json.loads((ws.attempt_dir("expRunA", "A_FAIL") / "receipt.json").read_text(encoding="utf-8"))
                self.assertEqual(rec_f["state"], "failed")
        finally:
            server.shutdown()
            server.server_close()

    def test_p1_round4_regressions_openai_jsonl_public_export_and_collect_env(self) -> None:
        import importlib.util
        import time as _time
        from datetime import datetime, timedelta, timezone
        from dcu_test_tools.adapters import import_openai_jsonl
        from dcu_test_tools.validator import format_rfc3339_utc

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ws_dir = tmp / "runs"
            ws = ExperimentWorkspace(ws_dir)
            evaluate_plan(ws, "expO2", _base_plan_draft(cache_mode="cold", min_valid_pairs=1), confirm=True)

            # 1. openai_jsonl + --evidence-dir WITH in-window env_runtime.json (mtime - duration_s + non-zero start_offset_ms)
            ev_dir = tmp / "ev_o2"
            ev_dir.mkdir()
            cap_dt = datetime.now(timezone.utc) - timedelta(seconds=0.6)
            (ev_dir / "env_runtime.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "mode": "in-window",
                        "captured_at": format_rfc3339_utc(cap_dt),
                        "host_fingerprint_hash": "sha256:host-o2",
                        "image_digest": "sha256:img-o2",
                        "clock_anchor": {
                            "clock_domain_id": "sha256:host-o2:boot-o2",
                            "host_id": "sha256:host-o2",
                            "boot_id": "boot-o2",
                            "monotonic_anchor_ns": 5_000_000_000,
                            "utc_anchor": format_rfc3339_utc(cap_dt),
                            "clock_uncertainty_ns": 5_000_000,
                        },
                        "accelerator": {"driver_version": "6.4.2", "clock_policy": "manual"},
                        "cpu_env": {"cpu_model": "Generic-CPU", "scaling_governors": ["performance"], "numa_balancing": 0, "cgroup_cpu_max": "max 100000"},
                    }
                ),
                encoding="utf-8",
            )
            # Line 0 is an error-only timeout row (tests multi-line auto-detect!), lines 1-2 have start_offset_ms >= 500.0
            (ev_dir / "bench.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"id": "r0", "status": "timeout", "error": "ReadTimeout", "start_offset_ms": 500.0}),
                        json.dumps(
                            {
                                "id": "r1",
                                "status": "completed",
                                "start_offset_ms": 500.0,
                                "ttft_ms": 50.0,
                                "e2e_ms": 2000.0,
                                "usage": {"prompt_tokens": 256, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 0}},
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            p_imp = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "import-bench", "expO2", "O02", "--workspace", str(ws_dir), "--evidence-dir", str(ev_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_imp.returncode, EXIT_READY, p_imp.stdout + p_imp.stderr)
            self.assertIn("自动加载", p_imp.stdout)
            self.assertIn("env_runtime.json", p_imp.stdout)
            met_o2 = json.loads((ws.attempt_dir("expO2", "O02") / "metrics.json").read_text(encoding="utf-8"))
            man_o2 = json.loads((ws.attempt_dir("expO2", "O02") / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(met_o2["rejected_out_of_window_evidence"], [])
            self.assertEqual(man_o2["fields"]["runtime.host"]["status"], "verified")

            # 2. openai_jsonl missing e2e_ms on completed row MUST raise ValueError (refuse fabrication!)
            bad_missing = tmp / "missing_e2e.jsonl"
            bad_missing.write_text(
                json.dumps({"id": "r1", "status": "completed", "ttft_ms": 50.0, "prompt_tokens": 100, "output_tokens": 100}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                import_openai_jsonl(bad_missing, tmp / "raw_bad1", run_attempt_id="B1")

            # 3. openai_jsonl impossible ttft_ms > e2e_ms MUST raise ValueError
            bad_ttft = tmp / "bad_ttft.jsonl"
            bad_ttft.write_text(
                json.dumps({"id": "r1", "status": "completed", "ttft_ms": 200.0, "e2e_ms": 100.0, "prompt_tokens": 100, "output_tokens": 20}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                import_openai_jsonl(bad_ttft, tmp / "raw_bad2", run_attempt_id="B2")

            # 4. openai_jsonl "cached_tokens": null MUST NOT shadow nested usage.prompt_tokens_details.cached_tokens=512
            ws.create_attempt("expO2", "O03", initial_state="running")
            null_shadow = tmp / "null_shadow.jsonl"
            null_shadow.write_text(
                json.dumps(
                    {
                        "id": "r1",
                        "status": "completed",
                        "ttft_ms": 50.0,
                        "e2e_ms": 500.0,
                        "cached_tokens": None,
                        "usage": {"prompt_tokens": 1024, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 512}},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            imp_ns = import_openai_jsonl(null_shadow, ws.attempt_dir("expO2", "O03") / "raw", run_attempt_id="O03")
            ws.update_receipt("expO2", "O03", state="completed", clock_anchor=imp_ns["clock_anchor"])
            aud_ns = audit_attempt(ws, "expO2", "O03")
            self.assertEqual(aud_ns["metrics"]["cache_audit"]["status"], "FAIL")

            # 5. --public-export MUST redact private bundle_id & internal registry URLs in BOTH comparison.json and comparison.md
            d_pa = _base_plan_draft(min_valid_pairs=1)
            d_pa["required_rule_bundles"] = [{"bundle_id": "canary-private-site-bundle-999", "min_version": "1.0.0"}]
            evaluate_plan(ws, "expPubA", d_pa, confirm=True)
            _seed_attempt(ws, "expPubA", "PA1", wall_seconds=10.0, image_digest="harbor.secret.internal:8443/team-alpha/vllm-dcu:v1")

            d_pb = _base_plan_draft(single_run_baseline=False, min_valid_pairs=1)
            evaluate_plan(ws, "expPubB", d_pb, from_exp_id="expPubA", confirm=True)
            _seed_attempt(ws, "expPubB", "PB1", wall_seconds=9.0, image_digest="harbor.secret.internal:8443/team-alpha/vllm-dcu:v2")

            p_pub = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "report", "expPubB", "--workspace", str(ws_dir), "--public-export"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotIn("canary-private-site-bundle-999", p_pub.stdout)
            self.assertNotIn("harbor.secret.internal", p_pub.stdout)
            self.assertNotIn("team-alpha", p_pub.stdout)
            self.assertIn("[redacted_in_public_export]", p_pub.stdout)

            p_pub_json = subprocess.run(
                [sys.executable, str(CLI_SCRIPT), "report", "expPubB", "--workspace", str(ws_dir), "--public-export", "--json"],
                capture_output=True, text=True, check=False,
            )
            for canary in ("canary-private-site-bundle-999", "harbor.secret.internal", "team-alpha"):
                self.assertNotIn(canary, p_pub_json.stdout)
            comp_dirs = list((ws_dir / "comparisons").glob("expPubA--expPubB-*pub-*"))
            self.assertTrue(comp_dirs)
            for fname in ("comparison.json", "comparison.md"):
                body = (comp_dirs[0] / fname).read_text(encoding="utf-8")
                for canary in ("canary-private-site-bundle-999", "harbor.secret.internal", "team-alpha"):
                    self.assertNotIn(canary, body, f"{canary} leaked into {fname}")

            # 6. collect_env.py: combined cgroup v1 'cpu,cpuacct' fallback & --sample-interval-sec > 1.0 under --stop-file
            spec = importlib.util.spec_from_file_location("collect_env_r4", COLLECT_ENV_SCRIPT)
            assert spec is not None and spec.loader is not None
            ce = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ce)

            cg_root = tmp / "cg_comb"
            (cg_root / "proc" / "self").mkdir(parents=True)
            (cg_root / "proc" / "self" / "cgroup").write_text("5:cpu,cpuacct:/kubepods/pod1\n", encoding="utf-8")
            (cg_root / "sys" / "fs" / "cgroup" / "cpu,cpuacct" / "kubepods" / "pod1").mkdir(parents=True)
            (cg_root / "sys" / "fs" / "cgroup" / "cpu,cpuacct" / "kubepods" / "pod1" / "cpu.cfs_quota_us").write_text("400000\n", encoding="utf-8")
            (cg_root / "sys" / "fs" / "cgroup" / "cpu,cpuacct" / "kubepods" / "pod1" / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
            cpu_env = ce._collect_cpu_env(cg_root, {})
            self.assertEqual(cpu_env["cgroup_cpu_max"], "400000 100000")

            # Verify --sample-interval-sec 1.4 under --stop-file is NOT clamped to 1.0s
            (cg_root / "proc" / "stat").write_text("cpu 100 0 20 880 0 0 0 0\n", encoding="utf-8")
            sf = tmp / "stop_iv"
            csv_iv = tmp / "iv.csv"
            import threading

            def _stop_later() -> None:
                _time.sleep(1.15)
                sf.write_text("stop\n", encoding="utf-8")

            th = threading.Thread(target=_stop_later, daemon=True)
            th.start()
            n_rows = ce.sample_cpu_telemetry_csv(
                csv_iv,
                boot_id="b1",
                root=cg_root,
                mock_mode=True,
                duration_s=1.0,
                interval_s=1.4,
                stop_file=sf,
            )
            th.join()
            # If interval_s=1.4 were clamped to 1.0s, 1.15s would have emitted 2 rows (at 1.0s + stop); unclamped emits 1!
            self.assertEqual(n_rows, 1)

            # Verify nvidia-smi multi-GPU pstate aggregation (not just GPU 0)
            from unittest import mock

            with mock.patch.object(ce.shutil, "which", side_effect=lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None), \
                 mock.patch.object(ce, "_run_cmd_text", return_value="550.54, Generic-GPU, 96.00.01, P0\n550.54, Generic-GPU, 96.00.01, P8\n"):
                acc = ce._collect_accelerator(False, cg_root, False)
            self.assertEqual(acc["device_count"], 2)
            self.assertEqual(acc["clock_policy"], "P0,P8")


if __name__ == "__main__":
    unittest.main()
