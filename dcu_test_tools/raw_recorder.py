"""Lightweight pure-stdlib sidecar recorder for custom streaming benchmark clients.

Drop-in ~100-line helper that emits raw_input.v1 artifacts:
  - submitted.jsonl (dispatched/cancelled request manifest at send boundary)
  - requests.jsonl  (per-request terminal timing, token counts, nullable cached_tokens)
  - events.jsonl    (per-token/chunk monotonic timestamp stream for exact 20%-80% steady state)
  - cpu_telemetry.csv (optional 50ms asyncio client_loop_lag_ms samples)
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .spec import SCHEMA_VERSION


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_boot_id() -> str:
    p = Path("/proc/sys/kernel/random/boot_id")
    try:
        return p.read_text(encoding="utf-8").strip()
    except OSError:
        return "local-non-linux"


class RawInputRecorder:
    """Append-only recorder writing raw_input.v1 JSONL files on a single monotonic clock."""

    def __init__(
        self,
        raw_dir: Path,
        run_attempt_id: str,
        *,
        host_id: Optional[str] = None,
        boot_id: Optional[str] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.run_attempt_id = run_attempt_id
        self.host_id = host_id or (
            "sha256:" + hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:16]
        )
        self.boot_id = boot_id or _default_boot_id()
        self._mono_anchor_ns = time.monotonic_ns()
        self._utc_anchor = _utc_now()
        self._event_seq: Dict[Tuple[str, int], int] = {}
        req_path = self.raw_dir / "requests.jsonl"
        self._req_line_no = (
            sum(1 for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip())
            if req_path.is_file()
            else 0
        )
        self._sub_fh = (self.raw_dir / "submitted.jsonl").open("a", encoding="utf-8", newline="\n")
        self._req_fh = req_path.open("a", encoding="utf-8", newline="\n")
        self._evt_fh = (self.raw_dir / "events.jsonl").open("a", encoding="utf-8", newline="\n")

    def clock_anchor(self) -> Dict[str, Any]:
        return {
            "clock_domain_id": f"{self.host_id}:{self.boot_id[:12]}",
            "host_id": self.host_id,
            "boot_id": self.boot_id,
            "monotonic_anchor_ns": self._mono_anchor_ns,
            "utc_anchor": self._utc_anchor,
            "clock_uncertainty_ns": 5_000_000,
        }

    def record_submitted(
        self,
        request_id: str,
        request_attempt_id: int = 1,
        *,
        is_warmup: bool = False,
        planned_at_ns: Optional[int] = None,
        dispatched_at_ns: Optional[int] = None,
        dispatch_status: str = "dispatched",
    ) -> Optional[int]:
        now_ns = time.monotonic_ns()
        p_ns = planned_at_ns if planned_at_ns is not None else now_ns
        d_ns = (
            (dispatched_at_ns if dispatched_at_ns is not None else now_ns)
            if dispatch_status == "dispatched"
            else None
        )
        row = {
            "schema_version": SCHEMA_VERSION,
            "run_attempt_id": self.run_attempt_id,
            "request_id": request_id,
            "request_attempt_id": request_attempt_id,
            "is_warmup": bool(is_warmup),
            "planned_at_ns": p_ns,
            "dispatched_at_ns": d_ns,
            "dispatch_status": dispatch_status,
        }
        self._sub_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._sub_fh.flush()
        return d_ns

    def record_event(
        self,
        request_id: str,
        request_attempt_id: int = 1,
        *,
        delta_tokens: int = 1,
        granularity: str = "exact_token",
        ts_ns: Optional[int] = None,
    ) -> int:
        key = (request_id, request_attempt_id)
        seq = self._event_seq.get(key, 0)
        self._event_seq[key] = seq + 1
        t = ts_ns if ts_ns is not None else time.monotonic_ns()
        row = {
            "run_attempt_id": self.run_attempt_id,
            "request_id": request_id,
            "request_attempt_id": request_attempt_id,
            "event_seq": seq,
            "ts_ns": t,
            "delta_tokens": int(delta_tokens),
            "granularity": granularity,
        }
        self._evt_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._evt_fh.flush()
        return seq

    def record_request(
        self,
        request_id: str,
        request_attempt_id: int = 1,
        *,
        status: str,
        submitted_at_ns: int,
        first_token_at_ns: Optional[int],
        completed_at_ns: int,
        prompt_tokens: Optional[int],
        output_tokens: Optional[int],
        cached_tokens: Optional[int] = None,
        error_class: Optional[str] = None,
        trial_id: Optional[str] = None,
        session_id: Optional[str] = None,
        revision: Optional[int] = None,
    ) -> None:
        self._req_line_no += 1
        row = {
            "schema_version": SCHEMA_VERSION,
            "run_attempt_id": self.run_attempt_id,
            "request_id": request_id,
            "request_attempt_id": request_attempt_id,
            "status": status,
            "clock": "monotonic",
            "time_unit": "ns",
            "submitted_at_ns": submitted_at_ns,
            "first_token_at_ns": first_token_at_ns,
            "completed_at_ns": completed_at_ns,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "error_class": error_class,
            "source_locator": f"requests.jsonl:{self._req_line_no}",
            "trial_id": trial_id,
            "session_id": session_id,
            "revision": revision,
        }
        self._req_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._req_fh.flush()

    def close(self) -> None:
        for fh in (self._sub_fh, self._req_fh, self._evt_fh):
            try:
                fh.flush()
                fh.close()
            except OSError:
                pass

    def __enter__(self) -> "RawInputRecorder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class AsyncLoopLagProbe:
    """15-line asyncio event-loop lag probe writing client_loop_lag_ms samples with boot_id."""

    def __init__(self, out_csv: Path, interval_s: float = 0.05, *, boot_id: Optional[str] = None) -> None:
        self.out_csv = Path(out_csv)
        self.interval_s = interval_s
        self.boot_id = boot_id or _default_boot_id()
        self.samples: List[Tuple[int, float]] = []
        self._task: Optional[asyncio.Task] = None
        self._stop = False

    async def _run(self) -> None:
        while not self._stop:
            expected = time.monotonic_ns() + int(self.interval_s * 1e9)
            await asyncio.sleep(self.interval_s)
            actual = time.monotonic_ns()
            lag_ms = max(0.0, (actual - expected) / 1e6)
            self.samples.append((actual, round(lag_ms, 3)))

    async def __aenter__(self) -> "AsyncLoopLagProbe":
        self._stop = False
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop = True
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.out_csv.exists()
        with self.out_csv.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if write_header:
                w.writerow(["ts_ns", "boot_id", "role", "client_loop_lag_ms"])
            for ts_ns, lag_ms in self.samples:
                w.writerow([ts_ns, self.boot_id, "client", lag_ms])
