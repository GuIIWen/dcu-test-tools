"""Step-1 goal-alignment and structured follow-up gate (plan-gate).

Compiles partial human/Agent intent + optional baseline & deploy plan into:
  - READY (exit 0): all goal nails locked, optionally frozen once into plan/manifest.json
  - NEEDS_CLARIFICATION (exit 2): emits <=5 targeted questions with recommendations (never auto-accepted)
  - BLOCKED (exit 3): hard contradiction (e.g., baseline topology mismatch, silent downgrade below min_context_length)
  - CONFLICT (exit 4): already-frozen exp_id or digest/concurrency conflict
"""

from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .spec import (
    DEFAULT_METRIC_UNITS,
    DEFAULT_MIN_EFFECT_PCT,
    DEFAULT_MIN_VALID_PAIRS,
    EXPLICIT_CACHE_MODES,
    EXIT_BLOCKED,
    EXIT_CONFLICT,
    EXIT_NEEDS_CLARIFICATION,
    EXIT_READY,
    METRIC_NAME_KEYS,
    SCHEMA_VERSION,
    VALID_PURPOSES,
)
from .validator import is_pos_int, validate_manifest
from .workspace import ExperimentWorkspace, WorkspaceConflictError, atomic_write_json, read_json


def _extract_deploy_info(deploy_obj: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract declared deployment parameters from deploy_record.json or sglang plan.json."""
    info: Dict[str, Any] = {
        "context_length": None,
        "endpoint_url": None,
        "served_model_name": None,
        "purpose": None,
        "min_context_length": None,
        "target_concurrency": None,
        "target_concurrency_scope": None,
        "profile": None,
        "source_type": None,
    }
    if deploy_obj.get("record_type") == "dcu_serve_deploy" or "endpoint_url" in deploy_obj:
        info["source_type"] = "deploy_record"
        info["context_length"] = deploy_obj.get("context_length")
        info["endpoint_url"] = deploy_obj.get("endpoint_url")
        info["served_model_name"] = deploy_obj.get("served_model_name") or deploy_obj.get("model_path")
        info["purpose"] = deploy_obj.get("purpose")
        info["min_context_length"] = deploy_obj.get("min_context_length")
        info["target_concurrency"] = deploy_obj.get("target_concurrency")
        info["target_concurrency_scope"] = deploy_obj.get("target_concurrency_scope")
        info["profile"] = deploy_obj.get("topology_profile") or deploy_obj.get("profile")
        return info

    # sglang-pd-deploy plan.json shape
    info["source_type"] = "pd_plan"
    scen = deploy_obj.get("scenario") if isinstance(deploy_obj.get("scenario"), Mapping) else {}
    info["purpose"] = scen.get("purpose")
    info["min_context_length"] = scen.get("min_context_length")
    info["target_concurrency"] = scen.get("target_concurrency")
    info["target_concurrency_scope"] = scen.get("target_concurrency_scope")
    model_cfg = deploy_obj.get("model") if isinstance(deploy_obj.get("model"), Mapping) else {}
    info["served_model_name"] = model_cfg.get("served_name") or model_cfg.get("path")
    ctxs: List[int] = []
    for inst in deploy_obj.get("instances") or []:
        if not isinstance(inst, Mapping):
            continue
        args = inst.get("args") if isinstance(inst.get("args"), Mapping) else {}
        cl = args.get("context-length") or args.get("context_length") or args.get("max-model-len")
        if is_pos_int(cl):
            ctxs.append(cl)
    if ctxs:
        info["context_length"] = min(ctxs)
    return info


def _resolve_baseline_binding(
    ws: ExperimentWorkspace,
    baseline_exp_id: str,
    baseline_run_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[Dict[str, Any]], Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    """Load baseline frozen plan and bind a single baseline attempt (never guesses latest)."""
    b_plan, _, b_plan_sha = ws.verify_frozen_plan(baseline_exp_id)
    attempts = ws.list_attempts(baseline_exp_id)
    if baseline_run_id is not None:
        if baseline_run_id not in attempts:
            return b_plan, b_plan_sha, None, None, None, {
                "field": "baseline_run_id",
                "reason": f"Baseline attempt {baseline_run_id!r} not found under {baseline_exp_id!r} (available: {attempts})",
            }
        chosen = baseline_run_id
    elif len(attempts) == 1:
        chosen = attempts[0]
    elif len(attempts) == 0:
        return b_plan, b_plan_sha, None, None, None, None
    else:
        # Multiple attempts: allow multi-repeat pairing in report/compare without forcing a single baseline_run_id
        return b_plan, b_plan_sha, None, None, None, None
    rpath = ws.attempt_dir(baseline_exp_id, chosen) / "receipt.json"
    receipt = read_json(rpath) if rpath.is_file() else None
    from .spec import file_sha256

    rsha = file_sha256(rpath) if rpath.is_file() else None
    return b_plan, b_plan_sha, receipt, chosen, rsha, None


def _norm_profile(val: Optional[str]) -> Optional[str]:
    if not isinstance(val, str) or not val.strip():
        return None
    return val.strip().upper().replace(" ", "")


def evaluate_plan(
    ws: ExperimentWorkspace,
    exp_id: str,
    draft: Mapping[str, Any],
    *,
    from_exp_id: Optional[str] = None,
    baseline_run_id: Optional[str] = None,
    deploy_plan_path: Optional[Path] = None,
    params_path: Optional[Path] = None,
    confirm: bool = False,
    approver: str = "cli",
    confirmation_id: Optional[str] = None,
    external_checklist_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a partial plan draft and return READY (0), NEEDS_CLARIFICATION (2), BLOCKED (3), or CONFLICT (4)."""
    # Refuse mutating an already-frozen experiment
    if ws.plan_manifest_path(exp_id).exists():
        raise WorkspaceConflictError(
            f"Experiment {exp_id!r} already has a frozen plan. "
            "Use a new exp_id with parent_exp_id to modify question, window, or constraints."
        )

    merged: Dict[str, Any] = copy.deepcopy(dict(draft))
    blockers: List[Dict[str, Any]] = []
    questions: List[Dict[str, Any]] = []

    # Reject misplaced top-level purpose unless explicitly normalized from smoke CLI flag
    if "purpose" in merged and merged.get("purpose") is not None:
        tc_raw = merged.get("target_constraints")
        if isinstance(tc_raw, Mapping) and tc_raw.get("purpose") not in (None, merged["purpose"]):
            blockers.append(
                {
                    "code": "CONFLICTING_PURPOSE",
                    "message": "Top-level 'purpose' conflicts with 'target_constraints.purpose'.",
                    "options": ["Keep only target_constraints.purpose ('target' or 'smoke')."],
                }
            )
        else:
            blockers.append(
                {
                    "code": "MISPLACED_PURPOSE",
                    "message": "Top-level 'purpose' is forbidden; nest it inside target_constraints.purpose.",
                    "options": ["Move 'purpose' into target_constraints.purpose."],
                }
            )

    # Inherit frozen baseline constraints cleanly when --from is provided (and surface inherited fields clearly)
    baseline_plan: Optional[Dict[str, Any]] = None
    baseline_plan_sha: Optional[str] = None
    baseline_receipt_sha: Optional[str] = None
    resolved_baseline_run: Optional[str] = baseline_run_id or merged.get("baseline_run_id")
    actual_baseline_profile: Optional[str] = None
    inherited_fields: List[str] = []
    if from_exp_id:
        b_plan, b_plan_sha, _, chosen_run, chosen_rsha, b_err = _resolve_baseline_binding(
            ws, from_exp_id, resolved_baseline_run
        )
        baseline_plan = b_plan
        baseline_plan_sha = b_plan_sha
        if b_err is not None:
            blockers.append(
                {
                    "code": "BASELINE_NOT_FOUND",
                    "message": b_err["reason"],
                    "options": ["Pass an existing baseline_run_id or create the baseline run first."],
                }
            )
        else:
            # Never silently bind baseline_run_id to experiment name when 0 attempts exist!
            resolved_baseline_run = chosen_run
            baseline_receipt_sha = chosen_rsha
        if baseline_plan is not None:
            actual_baseline_profile = baseline_plan.get("candidate_profile") or (
                (baseline_plan.get("fields") or {}).get("runtime.topology", {}).get("requested")
            )
            intended_set = set(merged.get("intended_variables") or [])
            # Inherit missing baseline fields unless user explicitly chose smoke lane
            user_tc = merged.get("target_constraints") if isinstance(merged.get("target_constraints"), Mapping) else {}
            if user_tc.get("purpose") != "smoke":
                b_tc = baseline_plan.get("target_constraints") if isinstance(baseline_plan.get("target_constraints"), Mapping) else {}
                new_tc = dict(user_tc)
                for tck in ("purpose", "min_context_length", "target_concurrency", "target_concurrency_scope"):
                    if new_tc.get(tck) is None and b_tc.get(tck) is not None:
                        new_tc[tck] = b_tc[tck]
                        inherited_fields.append(f"target_constraints.{tck}={b_tc[tck]}")
                if new_tc:
                    merged["target_constraints"] = new_tc

                if merged.get("cache_mode") is None and baseline_plan.get("cache_mode") in EXPLICIT_CACHE_MODES:
                    merged["cache_mode"] = baseline_plan["cache_mode"]
                    inherited_fields.append(f"cache_mode={baseline_plan['cache_mode']}")
                if merged.get("workload_hash") is None and baseline_plan.get("workload_hash"):
                    merged["workload_hash"] = baseline_plan["workload_hash"]
                    inherited_fields.append(f"workload_hash={baseline_plan['workload_hash']}")
                if merged.get("metric_definition") is None and baseline_plan.get("metric_definition") is not None:
                    merged["metric_definition"] = copy.deepcopy(baseline_plan["metric_definition"])
                    inherited_fields.append("metric_definition")
                if merged.get("stability_policy") is None and baseline_plan.get("stability_policy") is not None:
                    merged["stability_policy"] = copy.deepcopy(baseline_plan["stability_policy"])
                    inherited_fields.append("stability_policy")
                if merged.get("model") is None:
                    b_model = (baseline_plan.get("fields") or {}).get("model.name", {}).get("requested")
                    if b_model:
                        merged["model"] = b_model
                        inherited_fields.append(f"model={b_model}")
                if not merged.get("required_rule_bundles") and baseline_plan.get("required_rule_bundles"):
                    merged["required_rule_bundles"] = copy.deepcopy(baseline_plan["required_rule_bundles"])
                    inherited_fields.append("required_rule_bundles")

                # Pre-run contradiction check against bound baseline (prevent wasting cards on mismatched A/B!)
                if (
                    "workload_hash" not in intended_set
                    and merged.get("workload_hash")
                    and baseline_plan.get("workload_hash")
                    and merged["workload_hash"] != baseline_plan["workload_hash"]
                ):
                    blockers.append(
                        {
                            "code": "WORKLOAD_HASH_MISMATCH",
                            "message": (
                                f"Candidate workload_hash ({merged['workload_hash']}) conflicts with baseline "
                                f"{from_exp_id} ({baseline_plan['workload_hash']})."
                            ),
                            "options": [
                                f"[1] Remove --workload-hash to inherit baseline {from_exp_id}'s workload_hash",
                                "[2] Start a separate baseline experiment for the new workload",
                            ],
                        }
                    )
                if (
                    "cache_mode" not in intended_set
                    and merged.get("cache_mode") in EXPLICIT_CACHE_MODES
                    and baseline_plan.get("cache_mode") in EXPLICIT_CACHE_MODES
                    and merged["cache_mode"] != baseline_plan["cache_mode"]
                ):
                    blockers.append(
                        {
                            "code": "CACHE_MODE_MISMATCH",
                            "message": (
                                f"Candidate cache_mode ({merged['cache_mode']}) conflicts with baseline "
                                f"{from_exp_id} ({baseline_plan['cache_mode']})."
                            ),
                            "options": [
                                f"[1] Match baseline cache_mode={baseline_plan['cache_mode']}",
                                "[2] Explicitly declare 'cache_mode' in intended_variables if comparing cache modes",
                            ],
                        }
                    )

    # Load deployment plan/record & freeze implicit params.json hashes
    deploy_info: Dict[str, Any] = {}
    implicit_hashes = ws.resolve_implicit_deployment_inputs(deploy_plan_path, params_path)
    if deploy_plan_path is not None:
        deploy_obj = read_json(deploy_plan_path)
        deploy_info = _extract_deploy_info(deploy_obj)

    tc: Dict[str, Any] = copy.deepcopy(merged.get("target_constraints")) if isinstance(merged.get("target_constraints"), Mapping) else {}
    if tc.get("purpose") is None and deploy_info.get("purpose") in VALID_PURPOSES:
        tc["purpose"] = deploy_info["purpose"]
    purpose = tc.get("purpose")

    # Smoke fast lane: requires endpoint or model, skips formal target follow-ups
    if purpose == "smoke":
        endpoint = merged.get("endpoint_url") or deploy_info.get("endpoint_url")
        model_name = merged.get("model") or deploy_info.get("served_model_name")
        if not endpoint and not model_name:
            questions.append(
                {
                    "field": "model",
                    "question_text": "Smoke run requires an explicit target endpoint_url or model name.",
                    "default_recommendation": None,
                    "why_it_matters": "Even smoke runs must identify what target service is being tested.",
                }
            )
        if blockers:
            return {"state": "BLOCKED", "exit_code": EXIT_BLOCKED, "blockers": blockers, "questions_to_ask": questions}
        if questions:
            draft_id = merged.get("draft_id") or f"{exp_id}-draft-{uuid.uuid4().hex[:6]}"
            draft_payload = {
                "draft_id": draft_id,
                "exp_id": exp_id,
                "from_exp_id": from_exp_id,
                "baseline_run_id": resolved_baseline_run,
                "deploy_plan_path": str(deploy_plan_path) if deploy_plan_path else None,
                "params_path": str(params_path) if params_path else None,
                "draft": merged,
            }
            atomic_write_json(ws.drafts_dir(exp_id) / f"{draft_id}.json", draft_payload)
            return {
                "state": "NEEDS_CLARIFICATION",
                "exit_code": EXIT_NEEDS_CLARIFICATION,
                "draft_id": draft_id,
                "questions_to_ask": questions[:5],
            }
        manifest = _build_planned_manifest(
            exp_id=exp_id,
            merged=merged,
            tc={"purpose": "smoke", "min_context_length": tc.get("min_context_length")},
            from_exp_id=from_exp_id,
            baseline_plan_sha=baseline_plan_sha,
            baseline_run_id=None,
            baseline_receipt_sha=None,
            implicit_hashes=implicit_hashes,
            deploy_info=deploy_info,
        )
        res: Dict[str, Any] = {
            "state": "READY",
            "exit_code": EXIT_READY,
            "lane": "smoke",
            "watermark": "SMOKE ONLY — forbidden for formal comparison conclusions; retain deploy/card safety confirmation.",
            "manifest": manifest,
        }
        if confirm:
            p_path, c_path, p_sha = ws.freeze_plan(
                exp_id,
                manifest,
                approver=approver,
                confirmation_id=confirmation_id,
                external_checklist_ref=external_checklist_ref,
            )
            res["frozen"] = True
            res["plan_manifest_path"] = str(p_path)
            res["confirmation_path"] = str(c_path)
            res["plan_sha256"] = p_sha
        return res

    # Formal target lane (or unspecified purpose -> must clarify!)
    if purpose is None:
        rec_purpose = "target"
        questions.append(
            {
                "field": "target_constraints.purpose",
                "question_text": "Is this a formal benchmark ('target') or a bring-up/debug smoke run ('smoke')?",
                "default_recommendation": rec_purpose,
                "why_it_matters": "Smoke runs skip formal goal gates but are permanently barred from formal conclusions.",
            }
        )

    # Nail 1: Question
    question_text = merged.get("question")
    if not isinstance(question_text, str) or not question_text.strip():
        questions.append(
            {
                "field": "question",
                "question_text": "What exact performance question must this experiment answer?",
                "default_recommendation": None,
                "why_it_matters": "Prevents running an experiment that cannot answer the target decision.",
            }
        )

    # Nail 2: Baseline & expected baseline profile match (BC-EVAL-03)
    expected_b_prof = _norm_profile(merged.get("expected_baseline_profile"))
    actual_b_prof = _norm_profile(actual_baseline_profile or merged.get("actual_baseline_profile"))
    if expected_b_prof and actual_b_prof and expected_b_prof != actual_b_prof:
        blockers.append(
            {
                "code": "BASELINE_MISMATCH",
                "message": (
                    f"Missing {merged.get('expected_baseline_profile')} baseline: "
                    f"bound baseline A is {actual_baseline_profile or merged.get('actual_baseline_profile')}, "
                    f"candidate B is {merged.get('candidate_profile') or 'unspecified'}."
                ),
                "options": [
                    f"[1] Add a same-workload {merged.get('expected_baseline_profile')} baseline run",
                    f"[2] Confirm narrowing the question to compare against {actual_baseline_profile or merged.get('actual_baseline_profile')}",
                ],
            }
        )
    elif from_exp_id is None and not merged.get("baseline_run_id") and not merged.get("single_run_baseline"):
        questions.append(
            {
                "field": "baseline_run_id",
                "question_text": "Which baseline run is being compared (or set single_run_baseline=true for standalone baseline)?",
                "default_recommendation": None,
                "why_it_matters": "Comparison requires an explicitly bound baseline run before occupying cards.",
            }
        )

    # Nail 3: Target constraints (min_context_length & no silent downgrade)
    min_ctx = tc.get("min_context_length")
    if min_ctx is None and deploy_info.get("min_context_length") is not None:
        min_ctx = deploy_info["min_context_length"]
        tc["min_context_length"] = min_ctx
    baseline_min_ctx = (
        (baseline_plan.get("target_constraints") or {}).get("min_context_length")
        if baseline_plan
        else None
    )
    if not is_pos_int(min_ctx):
        questions.append(
            {
                "field": "target_constraints.min_context_length",
                "question_text": "What is the minimum valid context length (min_context_length) for this target scenario?",
                "default_recommendation": baseline_min_ctx,
                "why_it_matters": "Prevents silent downgrade (e.g., 256K -> 64K) under OOM from passing as target result.",
            }
        )
    else:
        configured_ctx = merged.get("configured_context_length") or deploy_info.get("context_length")
        if is_pos_int(configured_ctx) and configured_ctx < min_ctx:
            blockers.append(
                {
                    "code": "SILENT_DOWNGRADE_BLOCKED",
                    "message": (
                        f"Deployment context_length ({configured_ctx}) is below target "
                        f"min_context_length ({min_ctx})."
                    ),
                    "options": [
                        f"[1] Fix deployment config so context_length >= {min_ctx}",
                        "[2] Explicitly re-label this run as purpose='smoke' (non-formal)",
                    ],
                }
            )

    # Nail 4: Cache mode & workload hash
    cache_mode = merged.get("cache_mode")
    baseline_cache = baseline_plan.get("cache_mode") if baseline_plan else None
    if cache_mode not in EXPLICIT_CACHE_MODES:
        questions.append(
            {
                "field": "cache_mode",
                "question_text": "Which cache mode applies ('cold', 'warm', or 'mixed')?",
                "default_recommendation": baseline_cache if baseline_cache in EXPLICIT_CACHE_MODES else "cold",
                "why_it_matters": "Cold mode enforces cached_tokens == 0; warm mode enforces cache hits > 0.",
            }
        )

    workload_hash = merged.get("workload_hash")
    if not workload_hash and baseline_plan and baseline_plan.get("workload_hash"):
        workload_hash = baseline_plan["workload_hash"]
        merged["workload_hash"] = workload_hash
    if not isinstance(workload_hash, str) or not workload_hash.strip():
        questions.append(
            {
                "field": "workload_hash",
                "question_text": "Provide workload_hash (or dataset path/hash) to lock the benchmark workload.",
                "default_recommendation": None,
                "why_it_matters": "Different workloads cannot be compared as a same-workload A/B test.",
            }
        )

    # Nail 5: Metric definition & stop condition (auto-populate default unit & check baseline parity)
    md = merged.get("metric_definition")
    baseline_md = baseline_plan.get("metric_definition") if baseline_plan else None
    if md is None:
        questions.append(
            {
                "field": "metric_definition",
                "question_text": "What is the primary metric, window, and unit (e.g., output_token_throughput / full / tok/s)?",
                "default_recommendation": baseline_md,
                "why_it_matters": "Locks primary ranking metric and timing window before seeing results.",
            }
        )
    elif isinstance(md, Mapping):
        md_norm = dict(md)
        pm_val = None
        for k in METRIC_NAME_KEYS:
            if isinstance(md_norm.get(k), str) and md_norm[k].strip():
                pm_val = md_norm[k].strip().lower()
                break
        if pm_val is None:
            questions.append(
                {
                    "field": "metric_definition.primary_metric",
                    "question_text": "Specify metric_definition.primary_metric.",
                    "default_recommendation": (baseline_md or {}).get("primary_metric")
                    if isinstance(baseline_md, Mapping)
                    else "output_token_throughput",
                    "why_it_matters": "Formal leaderboard ranks strictly by the frozen primary_metric.",
                }
            )
        else:
            if not md_norm.get("window"):
                md_norm["window"] = (
                    baseline_md.get("window") if isinstance(baseline_md, Mapping) and baseline_md.get("window") else "full"
                )
            if not md_norm.get("unit"):
                md_norm["unit"] = (
                    (baseline_md.get("unit") if isinstance(baseline_md, Mapping) and baseline_md.get("unit") else None)
                    or DEFAULT_METRIC_UNITS.get(pm_val)
                )
            merged["metric_definition"] = md_norm
            if isinstance(baseline_md, Mapping):
                b_pm = next(
                    (baseline_md[k].strip().lower() for k in METRIC_NAME_KEYS if isinstance(baseline_md.get(k), str) and baseline_md[k].strip()),
                    None,
                )
                b_win = (baseline_md.get("window") or "full").strip().lower()
                b_unit = (baseline_md.get("unit") or DEFAULT_METRIC_UNITS.get(b_pm or "") or "").strip().lower()
                c_win = (md_norm.get("window") or "full").strip().lower()
                c_unit = (md_norm.get("unit") or "").strip().lower()
                if b_pm and (pm_val != b_pm or c_win != b_win or (b_unit and c_unit and b_unit != c_unit)):
                    blockers.append(
                        {
                            "code": "METRIC_DEFINITION_MISMATCH",
                            "message": (
                                f"Candidate metric_definition {(pm_val, c_win, c_unit)} conflicts with baseline "
                                f"{from_exp_id} {(b_pm, b_win, b_unit)}."
                            ),
                            "options": [f"[1] Omit --primary-metric/--window to inherit baseline {from_exp_id}'s metric definition"],
                        }
                    )

    if blockers:
        return {
            "state": "BLOCKED",
            "exit_code": EXIT_BLOCKED,
            "blockers": blockers,
            "questions_to_ask": questions[:5],
        }

    if questions:
        draft_id = merged.get("draft_id") or f"{exp_id}-draft-{uuid.uuid4().hex[:6]}"
        draft_payload = {
            "draft_id": draft_id,
            "exp_id": exp_id,
            "from_exp_id": from_exp_id,
            "baseline_run_id": resolved_baseline_run,
            "deploy_plan_path": str(deploy_plan_path) if deploy_plan_path else None,
            "params_path": str(params_path) if params_path else None,
            "draft": merged,
        }
        atomic_write_json(ws.drafts_dir(exp_id) / f"{draft_id}.json", draft_payload)
        return {
            "state": "NEEDS_CLARIFICATION",
            "exit_code": EXIT_NEEDS_CLARIFICATION,
            "draft_id": draft_id,
            "questions_to_ask": questions[:5],
        }

    # Build planned manifest
    tc["purpose"] = "target"
    manifest = _build_planned_manifest(
        exp_id=exp_id,
        merged=merged,
        tc=tc,
        from_exp_id=from_exp_id,
        baseline_plan_sha=baseline_plan_sha,
        baseline_run_id=resolved_baseline_run,
        baseline_receipt_sha=baseline_receipt_sha,
        implicit_hashes=implicit_hashes,
        deploy_info=deploy_info,
    )
    v = validate_manifest(manifest, formal_gate=True, require_question=True)
    if not v["valid"]:
        return {
            "state": "BLOCKED",
            "exit_code": EXIT_BLOCKED,
            "blockers": [{"code": "INVALID_PLANNED_MANIFEST", "message": "; ".join(v["errors"]), "options": []}],
            "questions_to_ask": [],
        }

    res = {
        "state": "READY",
        "exit_code": EXIT_READY,
        "lane": "target",
        "frozen": False,
        "inherited_fields": inherited_fields,
        "manifest": manifest,
    }
    if confirm:
        p_path, c_path, p_sha = ws.freeze_plan(
            exp_id,
            manifest,
            approver=approver,
            confirmation_id=confirmation_id,
            external_checklist_ref=external_checklist_ref,
        )
        res["frozen"] = True
        res["plan_manifest_path"] = str(p_path)
        res["confirmation_path"] = str(c_path)
        res["plan_sha256"] = p_sha
    return res


def resume_plan(
    ws: ExperimentWorkspace,
    exp_id: str,
    draft_id: str,
    answers: Mapping[str, Any],
    *,
    confirm: bool = False,
    approver: str = "cli",
    confirmation_id: Optional[str] = None,
    external_checklist_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Resume a suspended draft by applying dotted-path answers and re-evaluating."""
    dpath = ws.drafts_dir(exp_id) / f"{draft_id}.json"
    if not dpath.is_file():
        raise FileNotFoundError(f"Draft not found: {dpath}")
    saved = read_json(dpath)
    draft = copy.deepcopy(saved.get("draft") or {})
    for key, val in answers.items():
        if "." in key:
            parts = key.split(".")
            cur = draft
            for p in parts[:-1]:
                if not isinstance(cur.get(p), dict):
                    cur[p] = {}
                cur = cur[p]
            cur[parts[-1]] = val
        else:
            draft[key] = val
    draft["draft_id"] = draft_id
    dp = Path(saved["deploy_plan_path"]) if saved.get("deploy_plan_path") else None
    pp = Path(saved["params_path"]) if saved.get("params_path") else None
    return evaluate_plan(
        ws,
        exp_id,
        draft,
        from_exp_id=saved.get("from_exp_id"),
        baseline_run_id=answers.get("baseline_run_id") or saved.get("baseline_run_id"),
        deploy_plan_path=dp,
        params_path=pp,
        confirm=confirm,
        approver=approver,
        confirmation_id=confirmation_id,
        external_checklist_ref=external_checklist_ref,
    )


def _build_planned_manifest(
    *,
    exp_id: str,
    merged: Mapping[str, Any],
    tc: Mapping[str, Any],
    from_exp_id: Optional[str],
    baseline_plan_sha: Optional[str],
    baseline_run_id: Optional[str],
    baseline_receipt_sha: Optional[str],
    implicit_hashes: Mapping[str, Optional[str]],
    deploy_info: Mapping[str, Any],
) -> Dict[str, Any]:
    stab_in = merged.get("stability_policy") if isinstance(merged.get("stability_policy"), Mapping) else {}
    stability_policy = {
        "min_valid_pairs": stab_in.get("min_valid_pairs", DEFAULT_MIN_VALID_PAIRS),
        "min_effect_pct": float(stab_in.get("min_effect_pct", DEFAULT_MIN_EFFECT_PCT)),
        "require_same_direction": bool(stab_in.get("require_same_direction", True)),
        "aggregation": "median",
    }

    fields: Dict[str, Any] = copy.deepcopy(dict(merged.get("fields") or {}))
    model_name = merged.get("model") or deploy_info.get("served_model_name")
    if model_name and "model.name" not in fields:
        fields["model.name"] = {"requested": model_name, "observed": None, "status": "declared", "evidence": []}
    if deploy_info.get("context_length") is not None and "runtime.context_length" not in fields:
        fields["runtime.context_length"] = {
            "requested": deploy_info["context_length"],
            "observed": None,
            "status": "declared",
            "evidence": [],
        }

    doc: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": merged.get("run_id") or exp_id,
        "exp_id": exp_id,
        "parent_exp_id": merged.get("parent_exp_id"),
        "mode": "planned",
        "question": merged.get("question"),
        "baseline_run_id": baseline_run_id,
        "candidate_run_id": merged.get("candidate_run_id") or exp_id,
        "expected_baseline_profile": merged.get("expected_baseline_profile"),
        "candidate_profile": merged.get("candidate_profile") or deploy_info.get("profile"),
        "intended_variables": list(merged.get("intended_variables") or []),
        "intended_changes": list(merged.get("intended_changes") or []),
        "observed_changes": [],
        "workload_hash": merged.get("workload_hash"),
        "cache_mode": merged.get("cache_mode") or "unknown",
        "metric_definition": merged.get("metric_definition"),
        "stop_condition": merged.get("stop_condition"),
        "stability_policy": stability_policy,
        "target_constraints": dict(tc),
        "required_rule_bundles": list(merged.get("required_rule_bundles") or []),
        "frozen_inputs": {
            "baseline_exp_id": from_exp_id,
            "baseline_plan_sha256": baseline_plan_sha,
            "baseline_run_id": baseline_run_id,
            "baseline_receipt_sha256": baseline_receipt_sha,
            "deployment_plan_sha256": implicit_hashes.get("deployment_plan_sha256"),
            "params_sha256": implicit_hashes.get("params_sha256"),
            "workload_hash": merged.get("workload_hash"),
        },
        "time_range": None,
        "fields": fields,
        "comparison_verdict": None,
        "missing_evidence": [],
        "minimum_retest": [],
        "rule_bundle": {"version": None, "sha256": None},
        "artifacts": [],
        "limitations": [],
    }
    if merged.get("health_check_timeout_s") is not None:
        doc["health_check_timeout_s"] = merged["health_check_timeout_s"]
    return doc
