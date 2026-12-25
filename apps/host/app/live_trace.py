#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Non-blocking binary servo telemetry, feedback freshness tracking, and camera-servo log joining.

Adapted from Yakamoz-27/rebot-b601-pingpong (`real/dm_telemetry.py`,
`tools/motorbridge_pair.patch`, `tools/dm_ir_join.py`, `tools/dm_vibration_report.py`).

Design invariants:
  * Single producer owns the control loop; disk writes run on a background daemon
    thread fed by a bounded queue so the control thread never blocks on I/O.
  * Metadata sidecars are written atomically via `.json.tmp` -> `.json`.
  * Read-only watchers (`read_live_trace`) inspect complete rows without opening
    the motor bus.
  * `FeedbackFreshnessTracker` separates fresh wire frames (monotonic receive
    ordinals) from stale cached states while preserving return-home recovery.
"""

from __future__ import annotations

import json
import math
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PHASES = (
    "initial",
    "entry",
    "setup",
    "confirm",
    "settle",
    "wait",
    "run",
    "home",
    "exit_home",
    "fold",
    "before_enable",
    "after_enable",
    "fault",
    "disable",
)
_PHASE_INDEX = {name: float(idx) for idx, name in enumerate(PHASES)}


def trace_columns(n_joints: int = 7) -> list[str]:
    """Column schema for fixed-width double-precision binary servo traces."""
    n = int(n_joints)
    if n < 1:
        raise ValueError(f"n_joints must be >= 1, got {n_joints}")
    groups = ("cmd_rad", "meas_rad", "vel_rad_s", "tau_Nm", "age_s")
    cols = ["monotonic_s"]
    for g in groups:
        cols.extend(f"J{i}_{g}" for i in range(1, n + 1))
    cols.extend(["phase", "sample"])
    return cols


class LiveTrace:
    """Bounded-queue append-only binary trace writer; never blocks the control thread."""

    def __init__(self, path: Path | str, metadata: dict | None = None, *, n_joints: int = 7, maxsize: int = 2048):
        self.n_joints = int(n_joints)
        if self.n_joints < 1:
            raise ValueError(f"n_joints must be >= 1, got {n_joints}")
        cap = int(maxsize)
        if cap < 1:
            raise ValueError(f"maxsize must be >= 1 (bounded queue required), got {maxsize}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = self.path.with_suffix(".json")
        self.columns = trace_columns(self.n_joints)
        self.row_struct = struct.Struct(f"<{len(self.columns)}d")
        self.meta = dict(
            metadata or {},
            n_joints=self.n_joints,
            columns=self.columns,
            phases=list(PHASES),
            format=self.row_struct.format,
            pid=os.getpid(),
            started=time.time(),
            monotonic=time.perf_counter(),
            complete=False,
        )
        self.queue: queue.Queue[tuple[float, ...]] = queue.Queue(maxsize=cap)
        self.error: str | None = None
        self.index = 0
        self.dropped = 0
        self.done = threading.Event()
        self._file = self.path.open("xb")
        try:
            self._write_metadata()
            self._thread = threading.Thread(target=self._writer_loop, name="openarm-trace-writer", daemon=True)
            self._thread.start()
        except BaseException:
            self._file.close()
            raise

    def _write_metadata(self) -> None:
        tmp = self.header.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.header)

    def push(
        self,
        monotonic_s: float,
        cmd: list[float] | np.ndarray,
        meas: list[float] | np.ndarray,
        vel: list[float] | np.ndarray,
        tau: list[float] | np.ndarray,
        ages_s: list[float] | np.ndarray,
        *,
        phase: str = "run",
    ) -> bool:
        """Enqueue one sample without blocking. Returns False if dropped."""
        if self.done.is_set() or self.error is not None:
            self.dropped += 1
            return False
        phase_idx = _PHASE_INDEX.get(phase, -1.0)
        next_index = self.index + 1
        row = (
            float(monotonic_s),
            *[float(v) for v in cmd],
            *[float(v) for v in meas],
            *[float(v) for v in vel],
            *[float(v) for v in tau],
            *[float(v) for v in ages_s],
            phase_idx,
            float(next_index),
        )
        if len(row) != len(self.columns):
            raise ValueError(f"row width {len(row)} != schema width {len(self.columns)}")
        self.index = next_index
        try:
            self.queue.put_nowait(row)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _writer_loop(self) -> None:
        try:
            with self._file as fh:
                flushed = time.monotonic()
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        row = self.queue.get(timeout=0.05)
                        fh.write(self.row_struct.pack(*row))
                    except queue.Empty:
                        pass
                    now = time.monotonic()
                    if now - flushed >= 0.05:
                        fh.flush()
                        flushed = now
                fh.flush()
        except Exception as exc:
            self.error = str(exc)

    def close(self, *, fault: str | None = None) -> dict:
        self.done.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            self.error = "trace writer did not finish"
        self.meta.update(
            complete=not self._thread.is_alive(),
            ended=time.time(),
            samples=self.index,
            dropped=self.dropped,
            recorder_error=self.error,
            feedback_fault=fault,
        )
        try:
            self._write_metadata()
        except OSError as exc:
            self.error = str(exc)
        return dict(self.meta)


def read_live_trace(path: Path | str, *, limit: int | None = None) -> tuple[np.ndarray, dict, int]:
    """Read complete rows from a `*_live.bin` snapshot without locking or bus access.

    Returns `(rows_2d, metadata_dict, trailing_incomplete_bytes)`.
    """
    if limit is not None and int(limit) < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    p = Path(path)
    meta_path = p.with_suffix(".json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("invalid metadata JSON")
    except (OSError, ValueError):
        meta = {"header_error": "missing or invalid trace metadata"}

    cols = meta.get("columns")
    width = len(cols) if isinstance(cols, list) and cols else len(trace_columns(7))
    row_bytes = width * 8
    with p.open("rb") as fh:
        total_bytes = fh.seek(0, 2)
        n_rows, trailing = divmod(total_bytes, row_bytes)
        count = min(n_rows, int(limit)) if limit is not None else n_rows
        fh.seek((n_rows - count) * row_bytes)
        flat = np.fromfile(fh, dtype="<f8", count=count * width)
    if flat.size != count * width:
        raise ValueError("trace file truncated while reading")
    return flat.reshape(count, width), meta, int(trailing)


@dataclass
class AxisFreshness:
    motor_id: int
    age_s: float
    ordinal: int
    fresh_frame: bool
    stale: bool


class FeedbackFreshnessTracker:
    """Per-axis feedback age & receive-ordinal tracker (inspired by MotorBridge frame_pair_v2).

    Distinguishes a genuinely new wire frame (`ordinal > last_ordinal`) from a
    re-read of a cached motor state, and flags axes exceeding `max_age_s`.
    """

    def __init__(self, motor_ids: list[int], *, max_age_s: float = 0.020):
        self.motor_ids = [int(m) for m in motor_ids]
        self.max_age_s = float(max_age_s)
        if not math.isfinite(self.max_age_s) or self.max_age_s <= 0.0:
            raise ValueError(f"max_age_s must be finite and > 0, got {max_age_s}")
        self._last_rx: dict[int, float] = {}
        self._last_ord: dict[int, int] = {}
        self._seen_ord: dict[int, int] = {}

    def record_rx(self, motor_id: int, now_s: float, ordinal: int | None = None) -> int:
        mid = int(motor_id)
        now = float(now_s)
        if not math.isfinite(now):
            raise ValueError(f"non-finite receive timestamp for motor {mid}: {now_s}")
        if ordinal is None:
            next_ord = self._last_ord.get(mid, 0) + 1
        else:
            next_ord = int(ordinal)
            # Re-reading a cached motor state yields the same (or older) wire ordinal:
            # do NOT refresh `_last_rx`, so age continues growing and triggers staleness.
            if mid in self._last_ord and next_ord <= self._last_ord[mid]:
                return self._last_ord[mid]
        self._last_rx[mid] = now
        self._last_ord[mid] = next_ord
        return next_ord

    def snapshot(self, now_s: float) -> tuple[list[AxisFreshness], list[str]]:
        """Evaluate all axes at `now_s`. Returns `(statuses, fault_reasons)`."""
        statuses: list[AxisFreshness] = []
        faults: list[str] = []
        now = float(now_s)
        now_valid = math.isfinite(now)
        for mid in self.motor_ids:
            if mid not in self._last_rx:
                statuses.append(AxisFreshness(mid, float("inf"), 0, False, True))
                faults.append(f"motor {mid}: missing feedback")
                continue
            cur_ord = self._last_ord[mid]
            prev_seen = self._seen_ord.get(mid)
            fresh = prev_seen is None or cur_ord > prev_seen
            self._seen_ord[mid] = cur_ord
            if not now_valid:
                statuses.append(AxisFreshness(mid, float("inf"), cur_ord, False, True))
                faults.append(f"motor {mid}: non-finite clock timestamp")
                continue
            age = max(0.0, now - self._last_rx[mid])
            stale = (not math.isfinite(age)) or (age > self.max_age_s)
            if stale:
                faults.append(f"motor {mid}: stale feedback ({age * 1000.0:.1f} ms > {self.max_age_s * 1000.0:.1f} ms)")
            statuses.append(AxisFreshness(mid, round(age, 6), cur_ord, fresh, stale))
        return statuses, faults


def join_camera_servo(
    camera_frames: list[dict],
    servo_rows: list[dict],
    *,
    max_skew_s: float = 0.025,
) -> list[dict]:
    """Join camera frame metadata (frame_id + exposure_s/host_s) to nearest servo sample.

    Adapted from Yakamoz-27/rebot-b601-pingpong (`tools/dm_ir_join.py`).
    """
    if not camera_frames or not servo_rows:
        return []
    valid_servo = [r for r in servo_rows if r.get("t") is not None and math.isfinite(float(r["t"]))]
    if not valid_servo:
        return []
    servo_t = np.array([float(r["t"]) for r in valid_servo], dtype=float)
    order = np.argsort(servo_t)
    servo_t = servo_t[order]
    ordered_rows = [valid_servo[int(i)] for i in order]

    joined: list[dict] = []
    for frame in camera_frames:
        raw_t = frame.get("exposure_s")
        if raw_t is None:
            raw_t = frame.get("host_s")
        if raw_t is None:
            continue
        tf = float(raw_t)
        if not math.isfinite(tf):
            continue
        idx = int(np.searchsorted(servo_t, tf))
        candidates = []
        if idx > 0:
            candidates.append(idx - 1)
        if idx < len(servo_t):
            candidates.append(idx)
        best = min(candidates, key=lambda k: abs(float(servo_t[k]) - tf))
        skew = float(servo_t[best]) - tf
        if abs(skew) <= float(max_skew_s):
            joined.append({
                "frame_id": frame.get("frame_id", frame.get("frame")),
                "camera_t": tf,
                "servo_t": float(servo_t[best]),
                "skew_ms": round(skew * 1000.0, 3),
                "servo": ordered_rows[best],
            })
    return joined
