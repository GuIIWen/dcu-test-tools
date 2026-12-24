#!/usr/bin/env python3
"""dcu-test-tools unified CLI.

Core 3-step A/B workflow:
  1. python dcu_tools.py plan exp-b --from exp-a --question "..." --confirm
  2. python dcu_tools.py import-bench exp-b B01 --source b01.json --server-log server.log --env-runtime env.json --cpu-telemetry cpu.csv
  3. python dcu_tools.py report exp-b

Pre-run deployment checks:
  python dcu_tools.py collect-env --mode preflight --work-dir /work --out env_preflight.json
  python dcu_tools.py preflight exp-b --env env_preflight.json

Exit codes:
  0 = READY / PASS (formal pass)
  1 = FAIL (proven assertion failure or fatal usage error)
  2 = NEEDS_CLARIFICATION / INCONCLUSIVE (missing evidence or stability threshold not met)
  3 = BLOCKED (hard contradiction or preflight failure)
  4 = CONFLICT (immutability or duplicate attempt/comparison conflict)

Pure Python 3.8+ standard library only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dcu_test_tools.adapters import import_official_bench_serving
from dcu_test_tools.bench_audit import audit_attempt
from dcu_test_tools.compare_runs import compare_experiments
from dcu_test_tools.plan_gate import evaluate_plan, resume_plan
from dcu_test_tools.preflight import run_preflight
from dcu_test_tools.spec import (
    DEFAULT_METRIC_UNITS,
    EXIT_BLOCKED,
    EXIT_CONFLICT,
    EXIT_FAIL,
    EXIT_INCONCLUSIVE,
    EXIT_READY,
    canonical_sha256_hex,
    file_sha256,
)
from dcu_test_tools.validator import format_rfc3339_utc
from dcu_test_tools.workspace import ExperimentWorkspace, WorkspaceConflictError, read_json

REPO_ROOT = Path(__file__).resolve().parent
COLLECT_ENV_SCRIPT = REPO_ROOT / "diagnostics" / "collect-env" / "collect_env.py"
DEFAULT_GENERIC_RULES = (
    REPO_ROOT / "diagnostics" / "deployment-preflight" / "rules" / "generic_rules.v1.json"
)


def _load_json_arg(arg: str) -> Any:
    if arg == "-":
        return json.loads(sys.stdin.read())
    return read_json(Path(arg))


def _print_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _compare_exit_code(comp: Mapping[str, Any]) -> int:
    if comp.get("formal_pass"):
        return EXIT_READY
    if comp.get("verdict_status") == "FAIL":
        return EXIT_FAIL
    return EXIT_INCONCLUSIVE


def _extract_cli_plan_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if args.question:
        overrides["question"] = args.question
    if args.purpose:
        tc = dict(overrides.get("target_constraints") or {})
        tc["purpose"] = args.purpose
        overrides["target_constraints"] = tc
    if args.min_context_length is not None:
        tc = dict(overrides.get("target_constraints") or {})
        tc["min_context_length"] = args.min_context_length
        overrides["target_constraints"] = tc
    if args.cache_mode:
        overrides["cache_mode"] = args.cache_mode
    if args.workload_hash:
        overrides["workload_hash"] = args.workload_hash
    if args.primary_metric or args.window or args.unit:
        md: Dict[str, Any] = {}
        if args.primary_metric:
            md["primary_metric"] = args.primary_metric
            md["unit"] = args.unit or DEFAULT_METRIC_UNITS.get(args.primary_metric.strip().lower())
        elif args.unit:
            md["unit"] = args.unit
        if args.window:
            md["window"] = args.window
        overrides["metric_definition"] = md
    if args.expected_baseline_profile:
        overrides["expected_baseline_profile"] = args.expected_baseline_profile
    if args.candidate_profile:
        overrides["candidate_profile"] = args.candidate_profile
    if args.model:
        overrides["model"] = args.model
    if args.endpoint:
        overrides["endpoint_url"] = args.endpoint
    if args.health_check_timeout is not None:
        overrides["health_check_timeout_s"] = args.health_check_timeout
    if args.min_effect_pct is not None or args.min_valid_pairs is not None:
        sp: Dict[str, Any] = {}
        if args.min_effect_pct is not None:
            sp["min_effect_pct"] = args.min_effect_pct
        if args.min_valid_pairs is not None:
            sp["min_valid_pairs"] = args.min_valid_pairs
        overrides["stability_policy"] = sp
    if args.single_run_baseline:
        overrides["single_run_baseline"] = True
    return overrides


def _flatten_overrides_for_resume(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for k, v in overrides.items():
        if isinstance(v, Mapping):
            for sk, sv in v.items():
                if sv is not None:
                    flat[f"{k}.{sk}"] = sv
        elif v is not None:
            flat[k] = v
    return flat


def _field_to_cli_flag(field: str) -> str:
    mapping = {
        "question": '--question "<你的核心问题>"',
        "target_constraints.purpose": "--purpose target",
        "target_constraints.min_context_length": "--min-context-length 32768",
        "cache_mode": "--cache-mode cold",
        "workload_hash": '--workload-hash "sha256:<dataset_hash>"',
        "metric_definition": "--primary-metric output_token_throughput --window full",
        "metric_definition.primary_metric": "--primary-metric output_token_throughput",
        "baseline_run_id": "--single-run-baseline",
        "model": '--model "Qwen/Qwen2.5-7B-Instruct"',
    }
    return mapping.get(field, f"--answers answers.json  # {field}")


def _cmd_plan(args: argparse.Namespace) -> int:
    ws = ExperimentWorkspace(Path(args.workspace))
    cli_overrides = _extract_cli_plan_overrides(args)

    if args.resume:
        answers: Dict[str, Any] = _load_json_arg(args.answers) if args.answers else {}
        answers.update(_flatten_overrides_for_resume(cli_overrides))
        if args.baseline_run_id:
            answers["baseline_run_id"] = args.baseline_run_id
        res = resume_plan(
            ws,
            args.exp_id,
            args.resume,
            answers,
            confirm=args.confirm,
            approver=args.approver,
            confirmation_id=args.confirmation_id,
            external_checklist_ref=args.checklist_ref,
        )
    else:
        draft: Dict[str, Any] = _load_json_arg(args.draft) if args.draft else {}
        for k, v in cli_overrides.items():
            if isinstance(v, Mapping) and isinstance(draft.get(k), Mapping):
                merged_sub = dict(draft[k])
                merged_sub.update({sk: sv for sk, sv in v.items() if sv is not None})
                draft[k] = merged_sub
            else:
                draft[k] = v
        res = evaluate_plan(
            ws,
            args.exp_id,
            draft,
            from_exp_id=args.from_exp,
            baseline_run_id=args.baseline_run_id,
            deploy_plan_path=Path(args.deploy_plan) if args.deploy_plan else None,
            params_path=Path(args.params) if args.params else None,
            confirm=args.confirm,
            approver=args.approver,
            confirmation_id=args.confirmation_id,
            external_checklist_ref=args.checklist_ref,
        )

    if args.json:
        _print_json(res)
        return int(res["exit_code"])

    state = res["state"]
    if state == "BLOCKED":
        sys.stdout.write("已阻断（BLOCKED）：开跑前检测到条件冲突，未创建实验计划。\n")
        for b in res.get("blockers") or []:
            sys.stdout.write(f"- {b['message']}\n")
            for opt in b.get("options") or []:
                sys.stdout.write(f"  {opt}\n")
    elif state == "NEEDS_CLARIFICATION":
        did = res.get("draft_id")
        sys.stdout.write(f"需要补齐以下关键信息（draft_id: {did}）：\n")
        flags: List[str] = []
        for idx, q in enumerate(res.get("questions_to_ask") or [], start=1):
            rec_val = q.get("default_recommendation")
            if isinstance(rec_val, Mapping):
                parts = [str(rec_val[k]) for k in ("primary_metric", "window", "unit") if rec_val.get(k)]
                rec_disp = " / ".join(parts) if parts else json.dumps(rec_val, ensure_ascii=False)
            else:
                rec_disp = str(rec_val) if rec_val is not None else None
            rec = f"（建议：{rec_disp}）" if rec_disp is not None else ""
            sys.stdout.write(f"  [{idx}] {q['field']}: {q['question_text']}{rec}\n")
            flags.append(_field_to_cli_flag(q["field"]))
        ws_flag = f" --workspace {args.workspace}" if args.workspace != ".dcu-runs" else ""
        sys.stdout.write(
            "\n补齐后可直接继续：\n"
            f"  python dcu_tools.py plan {args.exp_id}{ws_flag} --resume {did} {' '.join(flags)} --confirm\n"
        )
    else:
        man = res.get("manifest") or {}
        tc = man.get("target_constraints") or {}
        md = man.get("metric_definition") or {}
        sp = man.get("stability_policy") or {}
        if res.get("frozen"):
            sys.stdout.write(f"计划已冻结（READY）：{args.exp_id}\n")
            sys.stdout.write(f"- 计划文件：{res.get('plan_manifest_path')}\n")
        else:
            sys.stdout.write(f"计划检查通过（READY，尚未冻结）：{args.exp_id}\n")
        sys.stdout.write(f"- 核心问题：{man.get('question')}\n")
        sys.stdout.write(
            f"- 场景约束：purpose={tc.get('purpose')}，min_context_length={tc.get('min_context_length')}，cache_mode={man.get('cache_mode')}\n"
        )
        if isinstance(md, Mapping):
            sys.stdout.write(
                f"- 主指标：{md.get('primary_metric')}（窗口={md.get('window')}，单位={md.get('unit')}）\n"
            )
        sys.stdout.write(
            f"- 稳定性门槛：valid_pairs >= {sp.get('min_valid_pairs')}，|median(delta)| >= {sp.get('min_effect_pct')}%\n"
        )
        if res.get("inherited_fields"):
            sys.stdout.write(f"- 已从基线继承：{', '.join(res['inherited_fields'])}\n")
        if res.get("watermark"):
            sys.stdout.write(f"- 提示：{res['watermark']}\n")
        if not res.get("frozen"):
            sys.stdout.write("\n尚未落盘冻结；确认上述条件无误后，请追加 `--confirm` 重新执行。\n")
    return int(res["exit_code"])


def _cmd_collect_env(args: argparse.Namespace) -> int:
    """Delegate directly to the single-file collect_env.py (one implementation)."""
    spec = importlib.util.spec_from_file_location("collect_env", COLLECT_ENV_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fwd: List[str] = ["--mode", args.mode]
    if args.work_dir:
        fwd.extend(["--work-dir", args.work_dir])
    if args.ipc_path:
        fwd.extend(["--ipc-path", args.ipc_path])
    if args.image_digest:
        fwd.extend(["--image-digest", args.image_digest])
    if args.clock_policy:
        fwd.extend(["--clock-policy", args.clock_policy])
    for b in args.check_bin:
        fwd.extend(["--check-bin", b])
    if args.mock_root:
        fwd.extend(["--mock-root", args.mock_root])
    if args.probe_only:
        fwd.append("--probe-only")
    if args.cpu_telemetry_out:
        fwd.extend(["--cpu-telemetry-out", args.cpu_telemetry_out])
        fwd.extend(["--sample-cpu-sec", str(args.sample_cpu_sec)])
        fwd.extend(["--sample-interval-sec", str(args.sample_interval_sec)])
    if args.client_pid is not None:
        fwd.extend(["--client-pid", str(args.client_pid)])
    if args.server_pid is not None:
        fwd.extend(["--server-pid", str(args.server_pid)])
    if args.stop_file:
        fwd.extend(["--stop-file", args.stop_file])
    if args.out:
        fwd.extend(["--out", args.out])
    return int(mod.main(fwd))


def _cmd_preflight(args: argparse.Namespace) -> int:
    ws = ExperimentWorkspace(Path(args.workspace))
    if args.plan:
        plan_path = Path(args.plan)
        plan_man = read_json(plan_path)
    elif args.exp_id:
        plan_man, _, _ = ws.verify_frozen_plan(args.exp_id)
    else:
        raise ValueError("请指定实验名（如 `preflight exp-b --env ...`）或显式传入 `--plan <manifest.json>`。")

    env_snap = read_json(Path(args.env))
    rule_paths: List[Path] = [Path(r) for r in args.rules] if args.rules else [DEFAULT_GENERIC_RULES]
    for er in args.extra_rules:
        rule_paths.append(Path(er))

    res = run_preflight(
        env_snapshot=env_snap,
        plan_manifest=plan_man,
        rule_paths=rule_paths,
        public_export=args.public_export,
    )
    if args.exp_id and not args.public_export:
        ws.save_preflight(args.exp_id, res)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes((json.dumps(res, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    if args.json:
        _print_json(res)
    else:
        st = res["status"]
        sys.stdout.write(f"部署预检结果：{st}（规则集：{res['rule_bundle']['version']}）\n")
        for err in res.get("errors") or []:
            sys.stdout.write(f"- 错误：{err}\n")
        for f in res.get("findings") or []:
            if "reason_code" in f:
                sys.stdout.write(f"- [{f['severity'].upper()}] {f['reason_code']}\n")
            elif f.get("outcome") == "indeterminate":
                sys.stdout.write(
                    f"- [{f['severity'].upper()}] {f['rule_id']} (未定/indeterminate): "
                    "无法采集该项指标（数据缺失或无权限），不能证明该项通过。\n"
                )
                sys.stdout.write(f"  排查建议：{f['remediation']}\n")
            elif f.get("outcome") == "expired":
                sys.stdout.write(
                    f"- [{f['severity'].upper()}] {f['rule_id']} (已过期/expired): "
                    f"该规则已过期，需重新核验后方可使用（原说明：{f['message']}）。\n"
                )
            else:
                sys.stdout.write(f"- [{f['severity'].upper()}] {f['rule_id']} ({f['outcome']}): {f['message']}\n")
                sys.stdout.write(f"  修复建议：{f['remediation']}\n")
        if st == "PASS":
            sys.stdout.write("- 所有预检硬规则均已通过，可启动压测。\n")
    return int(res["exit_code"])


def _discover_in_evidence_dir(ev_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for name in candidates:
        p = ev_dir / name
        if p.is_file():
            return p
    return None


def _resolve_import_paths(args: argparse.Namespace) -> Dict[str, Optional[Path]]:
    ev_dir = Path(args.evidence_dir) if getattr(args, "evidence_dir", None) else None
    if ev_dir is not None and not ev_dir.is_dir():
        raise FileNotFoundError(f"指定的 --evidence-dir 目录不存在：{ev_dir}")

    src = Path(args.source) if args.source else (
        _discover_in_evidence_dir(
            ev_dir, ("bench.json", "bench.jsonl", "result.json", "vllm.json", "sglang.jsonl", "requests_log.jsonl")
        )
        if ev_dir is not None
        else None
    )
    if src is None:
        raise ValueError("必须指定 --source，或在 --evidence-dir 中放置 bench.json / bench.jsonl / result.json。")

    def _pick(explicit: Optional[str], names: Sequence[str]) -> Optional[Path]:
        if explicit:
            return Path(explicit)
        return _discover_in_evidence_dir(ev_dir, names) if ev_dir is not None else None

    return {
        "source": src,
        "metrics_before": _pick(args.metrics_before, ("metrics_before.prom", "metrics_before.txt")),
        "metrics_after": _pick(args.metrics_after, ("metrics_after.prom", "metrics_after.txt")),
        "server_log": _pick(args.server_log, ("server.log",)),
        "env_runtime": _pick(args.env_runtime, ("env_runtime.json",)),
        "cpu_telemetry": _pick(args.cpu_telemetry, ("cpu_telemetry.csv",)),
    }


def _cmd_import_bench(args: argparse.Namespace) -> int:
    ws = ExperimentWorkspace(Path(args.workspace))
    # Verify frozen plan exists before allocating attempt directory
    ws.verify_frozen_plan(args.exp_id)
    paths = _resolve_import_paths(args)

    env_clock_anchor: Optional[Mapping[str, Any]] = None
    if paths["env_runtime"]:
        env_obj = read_json(paths["env_runtime"])
        if isinstance(env_obj, Mapping) and isinstance(env_obj.get("clock_anchor"), Mapping):
            env_clock_anchor = env_obj["clock_anchor"]

    # Exclusively create attempt directory & receipt (raises WorkspaceConflictError -> exit 4 on overwrite!)
    adir = ws.create_attempt(args.exp_id, args.attempt_id, initial_state="running")
    raw_dir = adir / "raw"
    try:
        res = import_official_bench_serving(
            paths["source"],  # type: ignore[arg-type]
            raw_dir,
            run_attempt_id=args.attempt_id,
            source_kind=args.kind,
            metrics_before_path=paths["metrics_before"],
            metrics_after_path=paths["metrics_after"],
            utc_start_override=args.run_start,
            date_tz=args.date_tz,
            env_runtime_clock_anchor=env_clock_anchor,
        )
        if paths["server_log"]:
            shutil.copyfile(paths["server_log"], raw_dir / "server.log")
        if paths["cpu_telemetry"]:
            shutil.copyfile(paths["cpu_telemetry"], raw_dir / "cpu_telemetry.csv")
        if paths["env_runtime"]:
            shutil.copyfile(paths["env_runtime"], adir / "env_runtime.json")

        ws.update_receipt(
            args.exp_id,
            args.attempt_id,
            state="completed",
            clock_anchor=res["clock_anchor"],
        )
    except Exception:
        # Cleanly remove incomplete attempt directory if import itself failed before completion
        shutil.rmtree(adir, ignore_errors=True)
        raise

    aud = audit_attempt(ws, args.exp_id, args.attempt_id)
    rejected_oow = list(aud["metrics"].get("rejected_out_of_window_evidence") or [])
    loaded_files = [p.name for k, p in paths.items() if p is not None]
    summary = {
        "exp_id": args.exp_id,
        "attempt_id": args.attempt_id,
        "source_kind": res["source_kind"],
        "submitted_count": res["submitted_count"],
        "request_rows": res["request_rows"],
        "measurement_status": aud["metrics"]["measurement_status"],
        "cache_status": aud["metrics"]["cache_audit"]["status"],
        "output_token_throughput": aud["metrics"]["windows"]["full"]["output_token_throughput"],
        "success_rate": aud["metrics"]["windows"]["full"]["success_rate"],
        "rejected_out_of_window_evidence": rejected_oow,
        "loaded_files": loaded_files,
        "attempt_dir": str(adir),
    }
    if args.json:
        _print_json(summary)
    else:
        sys.stdout.write(f"已导入并完成单轮审计：{args.exp_id}/{args.attempt_id}（来源：{res['source_kind']}）\n")
        if args.evidence_dir:
            sys.stdout.write(f"- 已从 {args.evidence_dir} 自动加载：{', '.join(loaded_files)}\n")
        sys.stdout.write(
            f"- 请求数：{res['request_rows']} / {res['submitted_count']}，成功率：{summary['success_rate']}，整批输出吞吐：{summary['output_token_throughput']} tok/s\n"
        )
        sys.stdout.write(
            f"- 测量状态：{summary['measurement_status']}，缓存审计：{summary['cache_status']}\n"
        )
        if rejected_oow:
            for item in rejected_oow:
                sys.stderr.write(f"警告：以下环境快照因不在压测时间窗内已被拒收：{item}\n")
        missing_opt: List[str] = []
        if not paths["env_runtime"]:
            missing_opt.append("--env-runtime <env_runtime.json>")
        if not paths["server_log"]:
            missing_opt.append("--server-log <server.log>")
        if not paths["cpu_telemetry"]:
            missing_opt.append("--cpu-telemetry <cpu_telemetry.csv>")
        if missing_opt:
            sys.stdout.write(
                f"- 提示：本次未附带 {', '.join(missing_opt)}；若需进入正式跨轮对比，请一并传入或使用 --evidence-dir。\n"
            )
    return EXIT_READY


def _detect_result_file_from_cmd(cmd: Sequence[str]) -> Optional[Path]:
    """Infer benchmark result path from standard --result-filename / --output-file CLI flags."""
    result_dir: Optional[str] = None
    result_file: Optional[str] = None
    for idx, tok in enumerate(cmd):
        for flag in ("--result-dir",):
            if tok == flag and idx + 1 < len(cmd):
                result_dir = cmd[idx + 1]
            elif tok.startswith(flag + "="):
                result_dir = tok.split("=", 1)[1]
        for flag in ("--result-filename", "--output-file"):
            if tok == flag and idx + 1 < len(cmd):
                result_file = cmd[idx + 1]
            elif tok.startswith(flag + "="):
                result_file = tok.split("=", 1)[1]
    if result_file:
        p = Path(result_file)
        if result_dir and not p.is_absolute():
            return Path(result_dir) / p
        return p
    return None


def _fetch_metrics_snapshot(url: str, dest: Path, timeout: float = 10.0) -> None:
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _stop_process_cleanly(proc: Optional[subprocess.Popen], stop_file: Optional[Path] = None) -> None:
    if proc is None:
        return
    if stop_file is not None:
        try:
            stop_file.write_text("stop\n", encoding="utf-8")
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
    if stop_file is not None:
        try:
            stop_file.unlink()
        except OSError:
            pass


def _cmd_run(args: argparse.Namespace) -> int:
    """P1 one-command wrapper: captures pre/post /metrics, in-window env & 1Hz CPU telemetry, runs bench, imports & audits."""
    bench_cmd = list(args.bench_cmd)
    if bench_cmd and bench_cmd[0] == "--":
        bench_cmd = bench_cmd[1:]
    if not bench_cmd:
        raise ValueError("请在 `--` 之后提供实际要执行的压测命令（如 `-- vllm bench serve ...`）。")
    if args.sample_interval_sec <= 0:
        raise ValueError(f"--sample-interval-sec 必须大于 0，收到 {args.sample_interval_sec!r}")

    result_path = Path(args.result_file) if args.result_file else _detect_result_file_from_cmd(bench_cmd)
    if result_path is None:
        raise ValueError(
            "无法从命令参数推断压测明细输出文件；请通过 `--result-file <path>` 显式指定，"
            "或在压测命令中使用 `--result-filename` / `--output-file`。"
        )

    server_log_path: Optional[Path] = Path(args.server_log) if args.server_log else None
    if server_log_path is not None and not server_log_path.is_file():
        raise FileNotFoundError(f"指定的 --server-log 文件不存在：{server_log_path}")

    ws = ExperimentWorkspace(Path(args.workspace))
    ws.verify_frozen_plan(args.exp_id)
    adir = ws.create_attempt(args.exp_id, args.attempt_id, initial_state="running")
    raw_dir = adir / "raw"

    metrics_before: Optional[Path] = None
    metrics_after: Optional[Path] = None
    env_rt_path = adir / "env_runtime.json"
    cpu_csv_path = raw_dir / "cpu_telemetry.csv"
    stop_file = adir / ".cpu_sampler.stop"
    ce_stderr_path = adir / "collect_env.stderr.log"

    bench_proc: Optional[subprocess.Popen] = None
    ce_proc: Optional[subprocess.Popen] = None
    ce_err_handle = None
    bench_started = False
    attempt_terminal = False
    warnings_list: List[str] = []

    try:
        if args.metrics_url:
            metrics_before = raw_dir / "metrics_before.prom"
            _fetch_metrics_snapshot(args.metrics_url, metrics_before)

        run_start_iso = format_rfc3339_utc(datetime.now(timezone.utc))
        bench_proc = subprocess.Popen(bench_cmd)
        bench_started = True

        # Launch background in-window collect_env + continuous 1Hz CPU/thread telemetry sampler
        ce_cmd: List[str] = [
            sys.executable,
            str(COLLECT_ENV_SCRIPT),
            "--mode",
            "in-window",
            "--client-pid",
            str(bench_proc.pid),
            "--sample-interval-sec",
            str(args.sample_interval_sec),
            "--cpu-telemetry-out",
            str(cpu_csv_path),
            "--stop-file",
            str(stop_file),
            "--out",
            str(env_rt_path),
        ]
        if args.server_pid is not None:
            ce_cmd.extend(["--server-pid", str(args.server_pid)])
        if args.image_digest:
            ce_cmd.extend(["--image-digest", args.image_digest])
        if args.clock_policy:
            ce_cmd.extend(["--clock-policy", args.clock_policy])
        if args.mock_root:
            ce_cmd.extend(["--mock-root", args.mock_root])
        if args.probe_only:
            ce_cmd.append("--probe-only")

        ce_err_handle = ce_stderr_path.open("wb")
        ce_proc = subprocess.Popen(ce_cmd, stdout=subprocess.DEVNULL, stderr=ce_err_handle)
        bench_rc = bench_proc.wait()
        run_end_iso = format_rfc3339_utc(datetime.now(timezone.utc))

        _stop_process_cleanly(ce_proc, stop_file)
        if ce_err_handle is not None:
            try:
                ce_err_handle.close()
            except OSError:
                pass
            ce_err_handle = None
        if ce_proc.returncode not in (0, None):
            warnings_list.append(f"后台环境/CPU 采集进程退出码异常：{ce_proc.returncode}（详见 {ce_stderr_path.name}）")
        ce_proc = None

        if args.metrics_url:
            metrics_after = raw_dir / "metrics_after.prom"
            try:
                _fetch_metrics_snapshot(args.metrics_url, metrics_after)
            except Exception as exc:
                metrics_after = None
                warnings_list.append(f"压测结束后抓取 --metrics-url 失败，未生成 /metrics 差值：{exc}")

        if bench_rc != 0:
            ws.update_receipt(
                args.exp_id,
                args.attempt_id,
                state="failed",
                terminal_error=f"benchmark command exited with code {bench_rc}",
            )
            attempt_terminal = True
            if args.json:
                _print_json(
                    {
                        "exp_id": args.exp_id,
                        "attempt_id": args.attempt_id,
                        "state": "failed",
                        "benchmark_exit_code": bench_rc,
                        "warnings": warnings_list,
                    }
                )
            else:
                sys.stderr.write(
                    f"压测命令执行失败（退出码 {bench_rc}），已记录失败残片：{args.exp_id}/{args.attempt_id}\n"
                )
                for w in warnings_list:
                    sys.stderr.write(f"警告：{w}\n")
            return EXIT_FAIL

        if not result_path.is_file():
            ws.update_receipt(
                args.exp_id,
                args.attempt_id,
                state="failed",
                terminal_error=f"expected benchmark output file not found: {result_path}",
            )
            attempt_terminal = True
            raise FileNotFoundError(f"压测命令退出码为 0，但未生成预期的结果文件：{result_path}")

        env_clock_anchor: Optional[Mapping[str, Any]] = None
        if env_rt_path.is_file():
            env_obj = read_json(env_rt_path)
            if isinstance(env_obj, Mapping) and isinstance(env_obj.get("clock_anchor"), Mapping):
                env_clock_anchor = env_obj["clock_anchor"]

        res = import_official_bench_serving(
            result_path,
            raw_dir,
            run_attempt_id=args.attempt_id,
            source_kind=args.kind,
            metrics_before_path=metrics_before,
            metrics_after_path=metrics_after,
            utc_end_override=run_end_iso,
            min_start_utc=run_start_iso,
            env_runtime_clock_anchor=env_clock_anchor,
        )
        if server_log_path is not None:
            shutil.copyfile(server_log_path, raw_dir / "server.log")

        ws.update_receipt(
            args.exp_id,
            args.attempt_id,
            state="completed",
            clock_anchor=res["clock_anchor"],
        )
        attempt_terminal = True
        aud = audit_attempt(ws, args.exp_id, args.attempt_id)
        rejected_oow = list(aud["metrics"].get("rejected_out_of_window_evidence") or [])
        if rejected_oow:
            for item in rejected_oow:
                warnings_list.append(f"窗外环境快照已拒收：{item}")
        summary = {
            "exp_id": args.exp_id,
            "attempt_id": args.attempt_id,
            "state": "completed",
            "source_kind": res["source_kind"],
            "submitted_count": res["submitted_count"],
            "request_rows": res["request_rows"],
            "measurement_status": aud["metrics"]["measurement_status"],
            "cache_status": aud["metrics"]["cache_audit"]["status"],
            "cpu_status": aud["metrics"]["cpu_health"]["status"],
            "output_token_throughput": aud["metrics"]["windows"]["full"]["output_token_throughput"],
            "success_rate": aud["metrics"]["windows"]["full"]["success_rate"],
            "rejected_out_of_window_evidence": rejected_oow,
            "warnings": warnings_list,
            "attempt_dir": str(adir),
        }
        if args.json:
            _print_json(summary)
        else:
            sys.stdout.write(f"一键压测、采集与单轮审计完成：{args.exp_id}/{args.attempt_id}\n")
            sys.stdout.write(
                f"- 请求数：{res['request_rows']} / {res['submitted_count']}，成功率：{summary['success_rate']}，整批输出吞吐：{summary['output_token_throughput']} tok/s\n"
            )
            sys.stdout.write(
                f"- 测量状态：{summary['measurement_status']}，缓存审计：{summary['cache_status']}，CPU 遥测：{summary['cpu_status']}\n"
            )
            for w in warnings_list:
                sys.stderr.write(f"警告：{w}\n")
        return EXIT_READY
    except KeyboardInterrupt:
        _stop_process_cleanly(bench_proc)
        _stop_process_cleanly(ce_proc, stop_file)
        if not attempt_terminal and adir.is_dir():
            if bench_started:
                ws.update_receipt(
                    args.exp_id,
                    args.attempt_id,
                    state="aborted",
                    terminal_error="interrupted by user (KeyboardInterrupt)",
                )
            else:
                shutil.rmtree(adir, ignore_errors=True)
            attempt_terminal = True
        sys.stderr.write("压测已被用户中断，已清理后台采样进程并记录状态。\n")
        return 130
    except Exception as exc:
        _stop_process_cleanly(bench_proc)
        _stop_process_cleanly(ce_proc, stop_file)
        if not attempt_terminal and adir.is_dir():
            if not bench_started:
                shutil.rmtree(adir, ignore_errors=True)
            else:
                ws.update_receipt(
                    args.exp_id,
                    args.attempt_id,
                    state="failed",
                    terminal_error=f"{type(exc).__name__}: {exc}",
                )
            attempt_terminal = True
        raise
    finally:
        _stop_process_cleanly(ce_proc, stop_file)
        if ce_err_handle is not None:
            try:
                ce_err_handle.close()
            except OSError:
                pass
        if ce_stderr_path.is_file():
            try:
                if ce_stderr_path.stat().st_size == 0:
                    ce_stderr_path.unlink()
            except OSError:
                pass


def _cmd_audit(args: argparse.Namespace) -> int:
    ws = ExperimentWorkspace(Path(args.workspace))
    res = audit_attempt(
        ws,
        args.exp_id,
        args.attempt_id,
        env_runtime_path=Path(args.env_runtime) if args.env_runtime else None,
    )
    payload = {
        "exp_id": res["exp_id"],
        "run_attempt_id": res["run_attempt_id"],
        "measurement_status": res["metrics"]["measurement_status"],
        "cache_status": res["metrics"]["cache_audit"]["status"],
        "metrics_path": res["metrics_path"],
        "manifest_path": res["manifest_path"],
    }
    if args.json:
        _print_json(payload)
    else:
        sys.stdout.write(
            f"单轮审计完成：{payload['exp_id']}/{payload['run_attempt_id']} "
            f"（measurement={payload['measurement_status']}，cache={payload['cache_status']}）\n"
        )
    return EXIT_READY


def _parse_pair_args(pair_strs: Sequence[str]) -> List[Dict[str, str]]:
    slots: List[Dict[str, str]] = []
    for idx, spec_str in enumerate(pair_strs, start=1):
        if "=" not in spec_str:
            raise ValueError(f"--pair 参数格式错误：{spec_str!r}，应为 expA:A01=expB:B01")
        left, right = spec_str.split("=", 1)
        if ":" not in left or ":" not in right:
            raise ValueError(f"--pair 参数格式错误：{spec_str!r}，两侧均需包含冒号，如 expA:A01=expB:B01")
        ea, ra = left.split(":", 1)
        eb, rb = right.split(":", 1)
        if not (ea and ra and eb and rb):
            raise ValueError(f"--pair 参数存在空字段：{spec_str!r}，应为 expA:A01=expB:B01")
        slots.append(
            {
                "slot_id": f"slot_{idx}",
                "baseline_exp_id": ea,
                "baseline_run_id": ra,
                "candidate_exp_id": eb,
                "candidate_run_id": rb,
            }
        )
    return slots


def _cmd_compare(args: argparse.Namespace) -> int:
    ws = ExperimentWorkspace(Path(args.workspace))
    slots = _parse_pair_args(args.pair)
    res = compare_experiments(
        ws,
        args.comparison_id,
        slots,
        verdict_script=Path(args.verdict_script) if args.verdict_script else None,
        public_export=args.public_export,
    )
    if args.json:
        _print_json(res["comparison"])
    else:
        sys.stdout.write(res["markdown"])
    return _compare_exit_code(res["comparison"])


def _natural_sort_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _completed_attempts(ws: ExperimentWorkspace, exp_id: str) -> List[str]:
    out: List[str] = []
    for aid in sorted(ws.list_attempts(exp_id), key=_natural_sort_key):
        rpath = ws.attempt_dir(exp_id, aid) / "receipt.json"
        if rpath.is_file():
            rec = read_json(rpath)
            if rec.get("state") == "completed":
                out.append(aid)
    return out


def _resolve_report_slots(
    ws: ExperimentWorkspace,
    args: argparse.Namespace,
    plan_b: Mapping[str, Any],
) -> Tuple[Optional[List[Dict[str, str]]], Optional[Dict[str, Any]]]:
    if args.pair:
        return _parse_pair_args(args.pair), None

    frozen = plan_b.get("frozen_inputs") or {}
    exp_a = args.baseline_exp_id or frozen.get("baseline_exp_id")
    if not exp_a:
        return None, {
            "state": "BLOCKED",
            "message": "候选实验未绑定基线实验，请通过 --baseline-exp-id 或 --pair 指定配对。",
        }

    # Explicit single attempt selection
    if args.attempt_id or args.baseline_run_id:
        att_b = [args.attempt_id] if args.attempt_id else _completed_attempts(ws, args.exp_id)
        att_a = [args.baseline_run_id] if args.baseline_run_id else _completed_attempts(ws, exp_a)
        if len(att_a) != 1 or len(att_b) != 1:
            return None, {
                "state": "BLOCKED",
                "message": f"单轮指定不完整（基线可用={att_a}，候选可用={att_b}），请同时指定或改用 --pair。",
            }
        return [
            {
                "slot_id": "slot_1",
                "baseline_exp_id": exp_a,
                "baseline_run_id": att_a[0],
                "candidate_exp_id": args.exp_id,
                "candidate_run_id": att_b[0],
            }
        ], None

    att_a = _completed_attempts(ws, exp_a)
    att_b = _completed_attempts(ws, args.exp_id)
    if not att_a or not att_b:
        return None, {
            "state": "BLOCKED",
            "message": f"缺少已完成的压测轮次（基线 {exp_a}={att_a}，候选 {args.exp_id}={att_b}）。",
        }
    if len(att_a) != len(att_b):
        return None, {
            "state": "BLOCKED",
            "message": (
                f"基线 {exp_a}（{att_a}）与候选 {args.exp_id}（{att_b}）已完成轮数不等，工具拒绝猜测配对；"
                "请补齐缺失轮次，或使用 `--pair expA:A01=expB:B01` 显式配对。"
            ),
        }
    slots = [
        {
            "slot_id": f"slot_{idx}",
            "baseline_exp_id": exp_a,
            "baseline_run_id": ra,
            "candidate_exp_id": args.exp_id,
            "candidate_run_id": rb,
        }
        for idx, (ra, rb) in enumerate(zip(att_a, att_b), start=1)
    ]
    return slots, None


def _cmd_report(args: argparse.Namespace) -> int:
    """High-frequency report entrypoint: auto-pairs repeats, auto-audits missing metrics, idempotent re-runs."""
    ws = ExperimentWorkspace(Path(args.workspace))
    plan_b, _, _ = ws.verify_frozen_plan(args.exp_id)

    slots, err_info = _resolve_report_slots(ws, args, plan_b)
    if err_info is not None or not slots:
        if args.json:
            _print_json(err_info)
        else:
            sys.stdout.write(f"无法生成报告（BLOCKED）：{err_info['message']}\n")
        return EXIT_BLOCKED

    # Always verify frozen plans & attempt raw integrity BEFORE any cache lookup (prevents tamper bypass!)
    verdict_path_obj = Path(args.verdict_script).resolve() if args.verdict_script else None
    if verdict_path_obj is not None and not verdict_path_obj.is_file():
        raise FileNotFoundError(f"指定的外部 verdict 脚本不存在：{verdict_path_obj}")

    base_exp_ids = sorted({sl["baseline_exp_id"] for sl in slots})
    cand_exp_ids = sorted({sl["candidate_exp_id"] for sl in slots})
    plan_digests: Dict[str, str] = {}
    pf_digests: Dict[str, Optional[str]] = {}
    for eid in sorted(set(base_exp_ids) | set(cand_exp_ids)):
        _, _, p_sha = ws.verify_frozen_plan(eid)
        plan_digests[eid] = p_sha
        pfp = ws.preflight_path(eid)
        pf_digests[eid] = file_sha256(pfp) if pfp.is_file() else None

    for sl in slots:
        for eid, rid in (
            (sl["baseline_exp_id"], sl["baseline_run_id"]),
            (sl["candidate_exp_id"], sl["candidate_run_id"]),
        ):
            ws.verify_attempt_integrity(eid, rid)
            adir = ws.attempt_dir(eid, rid)
            if not (adir / "metrics.json").is_file() or not (adir / "manifest.json").is_file():
                audit_attempt(ws, eid, rid)

    # Full cache signature covering plans, preflight, receipts, metrics, manifests, public_export, and verdict_script
    cache_payload = {
        "plan_digests": plan_digests,
        "preflight_digests": pf_digests,
        "public_export": bool(args.public_export),
        "verdict_script": {
            "path": str(verdict_path_obj),
            "sha256": file_sha256(verdict_path_obj),
        }
        if verdict_path_obj is not None
        else None,
        "slots": [
            {
                "baseline_exp_id": sl["baseline_exp_id"],
                "baseline_run_id": sl["baseline_run_id"],
                "baseline_receipt_sha256": file_sha256(ws.attempt_dir(sl["baseline_exp_id"], sl["baseline_run_id"]) / "receipt.json"),
                "baseline_metrics_sha256": file_sha256(ws.attempt_dir(sl["baseline_exp_id"], sl["baseline_run_id"]) / "metrics.json"),
                "baseline_manifest_sha256": file_sha256(ws.attempt_dir(sl["baseline_exp_id"], sl["baseline_run_id"]) / "manifest.json"),
                "candidate_exp_id": sl["candidate_exp_id"],
                "candidate_run_id": sl["candidate_run_id"],
                "candidate_receipt_sha256": file_sha256(ws.attempt_dir(sl["candidate_exp_id"], sl["candidate_run_id"]) / "receipt.json"),
                "candidate_metrics_sha256": file_sha256(ws.attempt_dir(sl["candidate_exp_id"], sl["candidate_run_id"]) / "metrics.json"),
                "candidate_manifest_sha256": file_sha256(ws.attempt_dir(sl["candidate_exp_id"], sl["candidate_run_id"]) / "manifest.json"),
            }
            for sl in slots
        ],
    }
    cache_sig = canonical_sha256_hex(cache_payload)

    if args.comparison_id:
        cid = args.comparison_id
    else:
        pub_tag = "pub-" if args.public_export else ""
        cid = f"{slots[0]['baseline_exp_id']}--{args.exp_id}-{len(slots)}p-{pub_tag}{cache_sig[:8]}"

    cdir = ws.comparison_dir(cid)
    if (cdir / "comparison.json").is_file() and (cdir / "comparison.md").is_file() and (cdir / "members.json").is_file():
        existing_members = read_json(cdir / "members.json")
        if (
            existing_members.get("cache_signature") == cache_sig
            and bool(existing_members.get("public_export", False)) == bool(args.public_export)
        ):
            comp = read_json(cdir / "comparison.json")
            md = (cdir / "comparison.md").read_text(encoding="utf-8")
            if args.json:
                _print_json(comp)
            else:
                sys.stdout.write(md)
            return _compare_exit_code(comp)

    res = compare_experiments(
        ws,
        cid,
        slots,
        verdict_script=verdict_path_obj,
        public_export=args.public_export,
        cache_signature=cache_sig,
    )
    if args.json:
        _print_json(res["comparison"])
    else:
        sys.stdout.write(res["markdown"])
    return _compare_exit_code(res["comparison"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dcu_tools.py",
        description="开跑前拦住测错的问题，跑完告诉我这次提速能不能信、还缺哪一轮。",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # plan
    sp_plan = sub.add_parser("plan", help="第一步：对齐目标、继承基线条件、追问缺项或冻结实验计划")
    sp_plan.add_argument("exp_id", help="实验 ID（一实验一冻结计划）")
    sp_plan.add_argument("--workspace", default=".dcu-runs", help="工作区根目录（默认 .dcu-runs）")
    sp_plan.add_argument("--from", dest="from_exp", default=None, help="继承并绑定基线实验 ID")
    sp_plan.add_argument("--question", default=None, help="本次实验要回答的核心性能问题")
    sp_plan.add_argument("--purpose", choices=("target", "smoke"), default=None, help="实验用途：target（正式）或 smoke（排障）")
    sp_plan.add_argument("--min-context-length", type=int, default=None, help="目标场景最低有效上下文长度")
    sp_plan.add_argument("--cache-mode", choices=("cold", "warm", "mixed"), default=None, help="缓存模式")
    sp_plan.add_argument("--workload-hash", default=None, help="锁定压测负载哈希")
    sp_plan.add_argument("--primary-metric", default=None, help="冻结主指标名（如 output_token_throughput）")
    sp_plan.add_argument("--window", default=None, help="主指标计算窗口（full 或 steady_20_80）")
    sp_plan.add_argument("--unit", default=None, help="主指标单位（省略时按主指标自动补全）")
    sp_plan.add_argument("--single-run-baseline", action="store_true", help="创建独立基线实验")
    sp_plan.add_argument("--confirm", action="store_true", help="确认并原子冻结 plan/manifest.json")
    sp_plan.add_argument("--resume", default=None, help="接续待补齐草稿 draft_id（可直接配常规 CLI 参数）")
    sp_plan.add_argument("--json", action="store_true", help="输出结构化 JSON")

    adv = sp_plan.add_argument_group("进阶与治理参数")
    adv.add_argument("--baseline-run-id", default=None, help="显式指定单个基线 attempt ID")
    adv.add_argument("--expected-baseline-profile", default=None, help="期望基线拓扑（如 TP8）")
    adv.add_argument("--candidate-profile", default=None, help="候选拓扑（如 PCP2/TP4）")
    adv.add_argument("--model", default=None, help="模型名称")
    adv.add_argument("--endpoint", default=None, help="服务地址（smoke 快捷通道可用）")
    adv.add_argument("--health-check-timeout", type=float, default=None, help="健康检查超时秒数")
    adv.add_argument("--min-valid-pairs", type=int, default=None, help="正式获胜最少有效配对轮数（默认 2）")
    adv.add_argument("--min-effect-pct", type=float, default=None, help="正式获胜最小中位变化百分比（默认 1.0）")
    adv.add_argument("--deploy-plan", default=None, help="部署计划或 deploy_record.json 路径")
    adv.add_argument("--params", default=None, help="显式指定部署 params.json 路径")
    adv.add_argument("--draft", default=None, help="结构化草稿 JSON 文件路径或 '-'")
    adv.add_argument("--answers", default=None, help="补齐答案 JSON 文件路径或 '-'")
    adv.add_argument("--approver", default="cli", help="冻结确认人标识")
    adv.add_argument("--confirmation-id", default=None, help="外部确认流水号")
    adv.add_argument("--checklist-ref", default=None, help="外部部署检查单引用")
    sp_plan.set_defaults(func=_cmd_plan)

    # run (P1 one-command wrapper)
    sp_run = sub.add_parser(
        "run",
        usage="dcu_tools.py run exp_id attempt_id [options] -- <压测命令 ...>",
        help="一键压测包装：同步抓取 /metrics、窗内环境与 1Hz CPU 遥测并自动导入审计",
        epilog=(
            "示例：\n"
            "  python dcu_tools.py run exp-a A01 --metrics-url http://127.0.0.1:8000/metrics "
            "--server-log server.log --image-digest sha256:img-v1 -- "
            "vllm bench serve --model Qwen/Qwen2.5-7B-Instruct --save-result --save-detailed --result-filename a01.json\n\n"
            "说明：--server-pid 与自动追踪的客户端 PID 仅采样该单进程内的线程 CPU（/proc/<pid>/task/*），"
            "不包含独立多进程 worker 子进程。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sp_run.add_argument("exp_id", help="实验 ID（须已冻结计划）")
    sp_run.add_argument("attempt_id", help="本次压测轮次 ID（如 A01 / B01）")
    sp_run.add_argument("--workspace", default=".dcu-runs", help="工作区根目录")
    sp_run.add_argument("--result-file", default=None, help="压测明细输出路径（默认从 --result-filename/--output-file 自动推断）")
    sp_run.add_argument("--kind", choices=("auto", "vllm_bench_serve", "sglang_bench_serving", "openai_jsonl"), default="auto")
    sp_run.add_argument("--metrics-url", default=None, help="推理服务 /metrics 地址（自动在压测前后抓取）")
    sp_run.add_argument("--server-log", default=None, help="推理服务 server.log 路径")
    sp_run.add_argument("--server-pid", type=int, default=None, help="可选推理服务主进程 PID（采样该单进程内线程 CPU，不含独立子进程）")
    sp_run.add_argument("--image-digest", default=None, help="可选容器镜像摘要")
    sp_run.add_argument("--clock-policy", default=None, help="可选加速卡频率策略覆盖")
    sp_run.add_argument("--sample-interval-sec", type=float, default=1.0, help="后台 CPU 遥测采样周期（秒，默认 1.0）")
    sp_run.add_argument("--mock-root", default=None, help="离线单测用模拟 /proc & /sys 根目录")
    sp_run.add_argument("--probe-only", action="store_true", help="跳过外部 SMI 子进程探测")
    sp_run.add_argument("--json", action="store_true", help="输出结构化 JSON")
    sp_run.set_defaults(func=_cmd_run)

    # import-bench
    sp_imp = sub.add_parser("import-bench", help="第二步：导入官方 vllm/sglang 或 OpenAI JSONL 压测明细并完成单轮审计")
    sp_imp.add_argument("exp_id", help="实验 ID")
    sp_imp.add_argument("attempt_id", help="本次压测轮次 ID（如 A01 / B01）")
    sp_imp.add_argument("--workspace", default=".dcu-runs", help="工作区根目录")
    sp_imp.add_argument("--evidence-dir", default=None, help="约定证据目录（自动发现 bench.json/server.log/env_runtime.json/cpu_telemetry.csv/metrics_*.prom）")
    sp_imp.add_argument("--source", default=None, help="压测明细 JSON/JSONL（未传时从 --evidence-dir 自动发现）")
    sp_imp.add_argument("--kind", choices=("auto", "vllm_bench_serve", "sglang_bench_serving", "openai_jsonl"), default="auto")
    sp_imp.add_argument("--metrics-before", default=None, help="压测前 /metrics 文本快照")
    sp_imp.add_argument("--metrics-after", default=None, help="压测后 /metrics 文本快照")
    sp_imp.add_argument("--server-log", default=None, help="推理服务 server.log（提取实测 context_length / KV cache）")
    sp_imp.add_argument("--env-runtime", default=None, help="压测窗内采集的 env_runtime.json")
    sp_imp.add_argument("--cpu-telemetry", default=None, help="压测窗内采集的 cpu_telemetry.csv")
    sp_imp.add_argument("--run-start", default=None, help="可选压测开始 RFC3339 时间戳（默认按明细本地结束时间减 duration 推算）")
    sp_imp.add_argument("--date-tz", default=None, help="可选无时区 date 字段所在时区偏移（如 +08:00；省略时使用本机时区）")
    sp_imp.add_argument("--json", action="store_true", help="输出结构化 JSON")
    sp_imp.set_defaults(func=_cmd_import_bench)

    # report
    sp_rep = sub.add_parser("report", help="第三步：自动配对、审计并输出首屏可信度结论（支持多轮与幂等重查）")
    sp_rep.add_argument("exp_id", help="候选实验 ID")
    sp_rep.add_argument("--workspace", default=".dcu-runs", help="工作区根目录")
    sp_rep.add_argument("--pair", action="append", default=[], help="可选显式配对 expA:A01=expB:B01（可重复传多轮）")
    sp_rep.add_argument("--attempt-id", default=None, help="仅评估单个指定候选轮次")
    sp_rep.add_argument("--baseline-exp-id", default=None, help="覆盖绑定的基线实验 ID")
    sp_rep.add_argument("--baseline-run-id", default=None, help="仅评估单个指定基线轮次")
    sp_rep.add_argument("--comparison-id", default=None, help="显式指定比较目录 ID")
    sp_rep.add_argument("--verdict-script", default=None, help="可选外部 dcu_skill verdict.py 路径")
    sp_rep.add_argument("--public-export", action="store_true", help="公开导出脱敏视图")
    sp_rep.add_argument("--json", action="store_true", help="输出结构化 JSON")
    sp_rep.set_defaults(func=_cmd_report)

    # collect-env
    sp_env = sub.add_parser("collect-env", help="环境采集：白名单脱敏采集主机/CPU/KFD/磁盘/RDMA 与可选 CPU 遥测")
    sp_env.add_argument("--mode", choices=("preflight", "in-window"), default="preflight")
    sp_env.add_argument("--work-dir", default=None)
    sp_env.add_argument("--ipc-path", default=None)
    sp_env.add_argument("--image-digest", default=None)
    sp_env.add_argument("--clock-policy", default=None)
    sp_env.add_argument("--check-bin", action="append", default=[])
    sp_env.add_argument("--mock-root", default=None)
    sp_env.add_argument("--probe-only", action="store_true")
    sp_env.add_argument("--cpu-telemetry-out", default=None)
    sp_env.add_argument("--sample-cpu-sec", type=float, default=1.0)
    sp_env.add_argument("--sample-interval-sec", type=float, default=1.0)
    sp_env.add_argument("--client-pid", type=int, default=None)
    sp_env.add_argument("--server-pid", type=int, default=None)
    sp_env.add_argument("--stop-file", default=None)
    sp_env.add_argument("--out", default=None)
    sp_env.set_defaults(func=_cmd_collect_env)

    # preflight
    sp_pre = sub.add_parser("preflight", help="部署预检：默认加载内置通用规则并校验环境快照")
    sp_pre.add_argument("exp_id", nargs="?", default=None, help="实验 ID（自动读取已冻结计划并回写预检记录）")
    sp_pre.add_argument("--workspace", default=".dcu-runs", help="工作区根目录")
    sp_pre.add_argument("--plan", default=None, help="可选显式指定 plan/manifest.json 路径")
    sp_pre.add_argument("--env", required=True, help="collect-env 生成的环境快照 JSON")
    sp_pre.add_argument("--rules", action="append", default=[], help="覆盖规则包列表（默认加载内置 generic_rules.v1.json）")
    sp_pre.add_argument("--extra-rules", action="append", default=[], help="在默认通用规则基础上追加外部私有规则包")
    sp_pre.add_argument("--public-export", action="store_true", help="公网脱敏导出（隐藏私有规则细节）")
    sp_pre.add_argument("--out", default=None, help="输出预检报告 JSON 路径")
    sp_pre.add_argument("--json", action="store_true", help="在标准输出打印 JSON")
    sp_pre.set_defaults(func=_cmd_preflight)

    # compare (advanced explicit pairing)
    sp_cmp = sub.add_parser("compare", help="进阶对比：按显式 --pair 列表生成独立比较目录")
    sp_cmp.add_argument("comparison_id", help="比较目录 ID")
    sp_cmp.add_argument("--workspace", default=".dcu-runs", help="工作区根目录")
    sp_cmp.add_argument("--pair", action="append", required=True, help="expA:A01=expB:B01（可重复传多轮）")
    sp_cmp.add_argument("--verdict-script", default=None)
    sp_cmp.add_argument("--public-export", action="store_true")
    sp_cmp.add_argument("--json", action="store_true")
    sp_cmp.set_defaults(func=_cmd_compare)

    # audit (advanced manual re-audit)
    sp_aud = sub.add_parser("audit", help="进阶调试：手动独立复算单轮原始日志（日常由 import-bench/report 自动执行）")
    sp_aud.add_argument("exp_id")
    sp_aud.add_argument("attempt_id")
    sp_aud.add_argument("--workspace", default=".dcu-runs")
    sp_aud.add_argument("--env-runtime", default=None)
    sp_aud.add_argument("--json", action="store_true")
    sp_aud.set_defaults(func=_cmd_audit)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    trailing_cmd: List[str] = []
    if raw_argv and raw_argv[0] == "run" and "--" in raw_argv:
        sep = raw_argv.index("--")
        trailing_cmd = raw_argv[sep + 1 :]
        raw_argv = raw_argv[:sep]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if getattr(args, "cmd", None) == "run":
        args.bench_cmd = trailing_cmd
    want_json = bool(getattr(args, "json", False))
    try:
        return int(args.func(args))
    except WorkspaceConflictError as exc:
        if want_json:
            _print_json({"state": "CONFLICT", "exit_code": EXIT_CONFLICT, "error": str(exc)})
        else:
            sys.stderr.write(f"冲突（CONFLICT，退出码 4）：{exc}\n")
        return EXIT_CONFLICT
    except (FileNotFoundError, ValueError, json.JSONDecodeError, urllib.error.URLError, OSError) as exc:
        if want_json:
            _print_json({"state": "ERROR", "exit_code": EXIT_FAIL, "error": str(exc)})
        else:
            sys.stderr.write(f"参数、文件或网络错误：{exc}\n")
        return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
