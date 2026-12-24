"""Immutable workspace manager with OS-exclusive creation, input hashing, and launch reconciliation.

Enforces:
  - 1-exp-1-plan immutability (plan/manifest.json written once; changes create new exp_id with parent_exp_id)
  - OS-level atomic exclusive creation (O_CREAT|O_EXCL) for attempts/ and comparisons/ (exit 4 on conflict)
  - Two-phase receipt state machine: launching -> running|launch_unknown -> terminal
  - Client-side remote-mcp launch_unknown reconciliation via job_list(host, include_finished=True) + job_status
  - All relative evidence paths resolved strictly against workspace_root
"""

from __future__ import annotations

import inspect
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .spec import (
    TERMINAL_RECEIPT_STATES,
    VALID_RECEIPT_STATES,
    canonical_sha256,
    file_sha256,
    file_sha256_hex,
)
from .validator import format_rfc3339_utc


class WorkspaceConflictError(RuntimeError):
    """Raised on concurrent creation conflict, immutability breach, or digest drift (exit code 4)."""


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write UTF-8 LF JSON via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def exclusive_write_json(path: Path, payload: Any) -> None:
    """Create a brand-new JSON file with O_CREAT|O_EXCL; raises WorkspaceConflictError if exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        raise WorkspaceConflictError(f"Immutable file already exists: {path}") from exc
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def exclusive_mkdir(path: Path) -> None:
    """Create a directory atomically; raises WorkspaceConflictError if it already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(str(path))
    except FileExistsError as exc:
        raise WorkspaceConflictError(f"Directory already exists (exclusive creation conflict): {path}") from exc


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rel_to_root(workspace_root: Path, target: Path) -> str:
    """Express target path POSIX-relative to workspace_root."""
    return target.resolve().relative_to(workspace_root.resolve()).as_posix()


def resolve_from_root(workspace_root: Path, rel_path: str) -> Path:
    """Resolve a workspace-relative evidence path strictly under workspace_root."""
    root = workspace_root.resolve()
    resolved = (root / rel_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise WorkspaceConflictError(f"Evidence path escapes workspace_root: {rel_path!r}") from exc
    return resolved


SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
TERMINAL_FROZEN_RECEIPT_KEYS = (
    "plan_sha256",
    "confirmation_id",
    "attempt_token",
    "host",
    "gpu_ids",
    "host_persist_dir",
    "job_id",
    "rule_bundle_manifest",
    "clock_anchor",
)


def validate_safe_id(value: str, label: str = "id") -> str:
    """Reject path-traversal, separator, or OS-unsafe identifiers."""
    if not isinstance(value, str) or not SAFE_ID_RE.match(value) or ".." in value:
        raise ValueError(
            f"Invalid {label} {value!r}: must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}} without '..'"
        )
    return value


class ExperimentWorkspace:
    """Manages immutable experiment/attempt/comparison directories under workspace_root."""

    def __init__(self, workspace_root: Path) -> None:
        self.root = workspace_root.resolve()
        self.experiments_dir = self.root / "experiments"
        self.comparisons_dir = self.root / "comparisons"

    def exp_dir(self, exp_id: str) -> Path:
        validate_safe_id(exp_id, "exp_id")
        return self.experiments_dir / exp_id

    def plan_manifest_path(self, exp_id: str) -> Path:
        return self.exp_dir(exp_id) / "plan" / "manifest.json"

    def confirmation_path(self, exp_id: str) -> Path:
        return self.exp_dir(exp_id) / "plan" / "confirmation.json"

    def preflight_path(self, exp_id: str) -> Path:
        return self.exp_dir(exp_id) / "plan" / "preflight.json"

    def drafts_dir(self, exp_id: str) -> Path:
        return self.exp_dir(exp_id) / "drafts"

    def attempt_dir(self, exp_id: str, attempt_id: str) -> Path:
        validate_safe_id(attempt_id, "attempt_id")
        return self.exp_dir(exp_id) / "attempts" / attempt_id

    def comparison_dir(self, comparison_id: str) -> Path:
        validate_safe_id(comparison_id, "comparison_id")
        return self.comparisons_dir / comparison_id

    def save_preflight(self, exp_id: str, payload: Mapping[str, Any]) -> Path:
        p = self.preflight_path(exp_id)
        atomic_write_json(p, dict(payload))
        return p

    def load_preflight(self, exp_id: str) -> Optional[Dict[str, Any]]:
        p = self.preflight_path(exp_id)
        return read_json(p) if p.is_file() else None

    def resolve_implicit_deployment_inputs(
        self,
        deploy_plan_path: Optional[Path] = None,
        params_path: Optional[Path] = None,
    ) -> Dict[str, Optional[str]]:
        """Explicitly resolve deployment plan and any sibling params.json and hash both."""
        out: Dict[str, Optional[str]] = {
            "deployment_plan_path": None,
            "deployment_plan_sha256": None,
            "params_path": None,
            "params_sha256": None,
        }
        if deploy_plan_path is not None:
            dp = deploy_plan_path.resolve()
            if not dp.is_file():
                raise FileNotFoundError(f"Deployment plan not found: {dp}")
            out["deployment_plan_path"] = str(dp)
            out["deployment_plan_sha256"] = file_sha256(dp)
            if params_path is None:
                sibling = dp.parent / "params.json"
                if sibling.is_file():
                    params_path = sibling
        if params_path is not None:
            pp = params_path.resolve()
            if not pp.is_file():
                raise FileNotFoundError(f"Deployment params.json not found: {pp}")
            out["params_path"] = str(pp)
            out["params_sha256"] = file_sha256(pp)
        return out

    def freeze_plan(
        self,
        exp_id: str,
        manifest: Dict[str, Any],
        *,
        approver: str = "cli",
        confirmation_id: Optional[str] = None,
        external_checklist_ref: Optional[str] = None,
    ) -> Tuple[Path, Path, str]:
        """Atomically freeze plan/manifest.json ONCE and write independent confirmation.json."""
        plan_path = self.plan_manifest_path(exp_id)
        conf_path = self.confirmation_path(exp_id)
        if plan_path.exists() or conf_path.exists():
            raise WorkspaceConflictError(
                f"Experiment {exp_id!r} already has a frozen plan. "
                "Create a new exp_id with parent_exp_id to change conditions."
            )
        exclusive_write_json(plan_path, manifest)
        raw_digest = file_sha256(plan_path)
        now_iso = format_rfc3339_utc(datetime.now(timezone.utc))
        conf = {
            "schema_version": 1,
            "exp_id": exp_id,
            "plan_manifest_relpath": rel_to_root(self.root, plan_path),
            "plan_manifest_sha256": raw_digest,
            "confirmed_at": now_iso,
            "approver": approver,
            "confirmation_id": confirmation_id or f"conf-{exp_id}-{raw_digest[7:15]}",
            "external_checklist_ref": external_checklist_ref,
            "threat_model_note": (
                "Prevents accidental drift, concurrent overwrite, and mid-run goalpost shifts; "
                "does not defend against a same-privilege adversary rewriting all local files and external checklists."
            ),
        }
        exclusive_write_json(conf_path, conf)
        return plan_path, conf_path, raw_digest

    def verify_frozen_plan(self, exp_id: str) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        """Verify plan/manifest.json raw bytes still match confirmation.json."""
        plan_path = self.plan_manifest_path(exp_id)
        conf_path = self.confirmation_path(exp_id)
        if not plan_path.is_file() or not conf_path.is_file():
            raise FileNotFoundError(f"Frozen plan or confirmation missing for {exp_id!r}")
        actual = file_sha256(plan_path)
        conf = read_json(conf_path)
        expected = conf.get("plan_manifest_sha256")
        if actual != expected:
            raise WorkspaceConflictError(
                f"Frozen plan digest mismatch for {exp_id!r}: expected {expected}, got {actual}"
            )
        return read_json(plan_path), conf, actual

    def create_attempt(
        self,
        exp_id: str,
        attempt_id: str,
        *,
        host: Optional[str] = None,
        gpu_ids: Optional[Sequence[int]] = None,
        host_persist_dir: Optional[str] = None,
        rule_bundle_manifest: Optional[Dict[str, Any]] = None,
        clock_anchor: Optional[Dict[str, Any]] = None,
        initial_state: str = "launching",
    ) -> Path:
        """Exclusively create attempts/<attempt_id>/ and write initial receipt.json."""
        if initial_state not in VALID_RECEIPT_STATES:
            raise ValueError(f"Invalid initial receipt state: {initial_state!r}")
        _, conf, plan_sha = self.verify_frozen_plan(exp_id)
        if rule_bundle_manifest is None:
            saved_pf = self.load_preflight(exp_id)
            if isinstance(saved_pf, Mapping) and saved_pf.get("status") in ("PASS", "WARN"):
                rule_bundle_manifest = saved_pf.get("rule_bundle")
        adir = self.attempt_dir(exp_id, attempt_id)
        exclusive_mkdir(adir)
        (adir / "raw").mkdir(exist_ok=True)
        now_iso = format_rfc3339_utc(datetime.now(timezone.utc))
        token = f"{exp_id}-{attempt_id}-{plan_sha[7:15]}"
        receipt = {
            "schema_version": 1,
            "exp_id": exp_id,
            "run_attempt_id": attempt_id,
            "plan_sha256": plan_sha,
            "confirmation_id": conf.get("confirmation_id"),
            "attempt_token": token,
            "state": initial_state,
            "created_at": now_iso,
            "updated_at": now_iso,
            "host": host,
            "gpu_ids": list(gpu_ids) if gpu_ids is not None else [],
            "host_persist_dir": host_persist_dir,
            "job_id": None,
            "rule_bundle_manifest": rule_bundle_manifest,
            "clock_anchor": clock_anchor,
            "raw_input_hashes": None,
            "terminal_error": None,
        }
        exclusive_write_json(adir / "receipt.json", receipt)
        return adir

    def update_receipt(self, exp_id: str, attempt_id: str, **updates: Any) -> Dict[str, Any]:
        """Atomically update attempt receipt.json; enforces immutability once terminal."""
        rpath = self.attempt_dir(exp_id, attempt_id) / "receipt.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"Receipt not found: {rpath}")
        receipt = read_json(rpath)
        cur_state = receipt.get("state")
        new_state = updates.get("state", cur_state)
        if new_state not in VALID_RECEIPT_STATES:
            raise ValueError(f"Invalid receipt state: {new_state!r}")
        if cur_state in TERMINAL_RECEIPT_STATES:
            if new_state != cur_state:
                raise WorkspaceConflictError(
                    f"Terminal state conflict for {exp_id}/{attempt_id}: already {cur_state!r}, cannot set {new_state!r}"
                )
            for k in TERMINAL_FROZEN_RECEIPT_KEYS:
                if k in updates and updates[k] != receipt.get(k):
                    raise WorkspaceConflictError(
                        f"Terminal receipt immutability violation for {exp_id}/{attempt_id}: cannot mutate {k!r}"
                    )
        # Prevent input-hash replacement under same attempt_id
        if "raw_input_hashes" in updates and receipt.get("raw_input_hashes") is not None:
            if updates["raw_input_hashes"] != receipt["raw_input_hashes"]:
                raise WorkspaceConflictError(
                    f"Raw input hash mismatch for {exp_id}/{attempt_id}: cannot overwrite existing attempt inputs"
                )
        receipt.update(updates)
        receipt["updated_at"] = format_rfc3339_utc(datetime.now(timezone.utc))
        atomic_write_json(rpath, receipt)
        return receipt

    def verify_attempt_integrity(self, exp_id: str, attempt_id: str) -> Dict[str, Any]:
        """Verify receipt plan_sha256 and locked raw_input_hashes match disk bytes."""
        _, _, plan_sha = self.verify_frozen_plan(exp_id)
        rpath = self.attempt_dir(exp_id, attempt_id) / "receipt.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"Receipt not found: {rpath}")
        receipt = read_json(rpath)
        if receipt.get("plan_sha256") != plan_sha:
            raise WorkspaceConflictError(
                f"Attempt {exp_id}/{attempt_id} plan_sha256 mismatch: {receipt.get('plan_sha256')} != {plan_sha}"
            )
        locked = receipt.get("raw_input_hashes")
        if locked is not None:
            actual = self.hash_raw_directory(exp_id, attempt_id)
            if actual != locked:
                raise WorkspaceConflictError(
                    f"Attempt {exp_id}/{attempt_id} raw inputs drifted from locked receipt hashes"
                )
        return receipt

    def hash_raw_directory(self, exp_id: str, attempt_id: str) -> Dict[str, str]:
        """Compute deterministic raw-byte SHA-256 map for all files inside attempts/<id>/raw/."""
        raw_dir = self.attempt_dir(exp_id, attempt_id) / "raw"
        if not raw_dir.is_dir():
            return {}
        hashes: Dict[str, str] = {}
        for p in sorted(raw_dir.iterdir()):
            if p.is_file() and p.name != "input_manifest.sha256.json":
                hashes[p.name] = file_sha256(p)
        return hashes

    def list_attempts(self, exp_id: str) -> List[str]:
        adir = self.exp_dir(exp_id) / "attempts"
        if not adir.is_dir():
            return []
        return sorted(p.name for p in adir.iterdir() if p.is_dir())

    def reconcile_launch_unknown(
        self,
        exp_id: str,
        attempt_id: str,
        *,
        job_list_fn: Callable[[str, bool], Mapping[str, Any]],
        job_status_fn: Callable[[str, str], Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Reconcile a lost-response job_start using existing remote-mcp v1 APIs.

        Calls job_list(host, include_finished=True), matches client-side by attempt_token
        in job_id prefix and/or result_path, then verifies with job_status(host, job_id).
        Never authorizes retry unless prior attempt is proven absent or cleanly terminated.
        """
        rpath = self.attempt_dir(exp_id, attempt_id) / "receipt.json"
        receipt = read_json(rpath)
        host = receipt.get("host")
        token = receipt.get("attempt_token") or ""
        persist_dir = receipt.get("host_persist_dir")
        if not host:
            return {"status": "launch_unknown", "safe_to_retry": False, "reason": "missing host in receipt"}

        try:
            listing = job_list_fn(host, True)
        except Exception as exc:
            return {"status": "launch_unknown", "safe_to_retry": False, "reason": f"job_list failed: {exc}"}

        if not isinstance(listing, Mapping) or listing.get("complete") is False or bool(listing.get("warnings")):
            return {
                "status": "launch_unknown",
                "safe_to_retry": False,
                "reason": "job_list incomplete or returned host sync warnings; cannot prove remote job absent",
            }
        jobs = listing.get("jobs")
        if not isinstance(jobs, list):
            return {"status": "launch_unknown", "safe_to_retry": False, "reason": "invalid job_list payload"}

        matches = []
        for j in jobs:
            if not isinstance(j, Mapping):
                continue
            jid = str(j.get("job_id") or "")
            jres = j.get("result_path")
            token_hit = bool(token and token in jid)
            path_hit = bool(persist_dir and jres == persist_dir)
            if token_hit or path_hit:
                matches.append(j)

        if len(matches) == 0:
            # Proven absent in complete scan -> safe to mark aborted & retry
            self.update_receipt(
                exp_id,
                attempt_id,
                state="aborted",
                terminal_error="launch_reconciled_not_started",
            )
            return {
                "status": "reconciled_absent",
                "safe_to_retry": True,
                "reason": "complete job_list confirmed attempt never started",
            }
        if len(matches) > 1:
            return {
                "status": "launch_unknown",
                "safe_to_retry": False,
                "reason": f"ambiguous job_list matches ({len(matches)}); manual inspection required",
                "matches": [m.get("job_id") for m in matches],
            }

        matched_job_id = str(matches[0].get("job_id") or "")
        try:
            sig = inspect.signature(job_status_fn)
            if "inspect_only" in sig.parameters:
                st = job_status_fn(host, matched_job_id, inspect_only=True)  # type: ignore[call-arg]
            else:
                st = job_status_fn(host, matched_job_id)
        except Exception as exc:
            return {
                "status": "launch_unknown",
                "safe_to_retry": False,
                "job_id": matched_job_id,
                "reason": f"job_status failed: {exc}",
            }

        # Support both real remote-mcp jobToolResponse ({"job": {...}}) and flat dict responses
        rec_obj = st.get("job") if isinstance(st, Mapping) and isinstance(st.get("job"), Mapping) else st
        if not isinstance(rec_obj, Mapping):
            return {
                "status": "launch_unknown",
                "safe_to_retry": False,
                "job_id": matched_job_id,
                "reason": "invalid job_status payload",
            }
        remote_state = str(rec_obj.get("state") or "unknown")
        lease_state = str(rec_obj.get("lease_state") or "unknown")
        if remote_state in ("running", "starting"):
            self.update_receipt(exp_id, attempt_id, job_id=matched_job_id, state="running")
            return {
                "status": "reconciled_running",
                "safe_to_retry": False,
                "job_id": matched_job_id,
                "reason": "remote job is still active; do NOT launch duplicate attempt",
            }
        if remote_state in ("succeeded", "completed") and lease_state == "released":
            self.update_receipt(exp_id, attempt_id, job_id=matched_job_id, state="completed")
            return {
                "status": "reconciled_completed",
                "safe_to_retry": False,
                "job_id": matched_job_id,
                "reason": "remote job completed and released cards; fetch artifacts from host_persist_dir",
            }
        if remote_state in ("failed", "stopped", "exited") and lease_state == "released":
            self.update_receipt(
                exp_id,
                attempt_id,
                job_id=matched_job_id,
                state="failed",
                terminal_error=f"remote_state={remote_state}",
            )
            return {
                "status": "reconciled_failed_released",
                "safe_to_retry": True,
                "job_id": matched_job_id,
                "reason": "remote job failed and released cards; safe to allocate next attempt_id",
            }
        return {
            "status": "launch_unknown",
            "safe_to_retry": False,
            "job_id": matched_job_id,
            "reason": f"remote_state={remote_state}, lease_state={lease_state} not cleanly released",
        }

    def create_comparison_dir(self, comparison_id: str) -> Path:
        cdir = self.comparison_dir(comparison_id)
        exclusive_mkdir(cdir)
        (cdir / "pairs").mkdir(exist_ok=True)
        return cdir


def detect_remote_mcp_capabilities(tool_names: Sequence[str]) -> Dict[str, bool]:
    """Capability probe for optional P1 remote-mcp features without hard dependency."""
    s = set(tool_names)
    return {
        "job_start": "job_start" in s,
        "job_list": "job_list" in s,
        "job_status": "job_status" in s,
        "job_annotate": "job_annotate" in s,
        "fleet_status": "fleet_status" in s,
    }
