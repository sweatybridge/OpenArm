#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Internet teleoperation retargeting, filtering, and session management for SO-101 leader arms.

Supports two target follower kinds from one SO-101 5+1 DOF leader stream:
- `so101` (homogeneous, 5+1 DOF -> 5+1 DOF): direct joint-space retargeting with a
  pose-match safety gate (or relative joint clutch), One-Euro smoothing, joint-limit
  clamping, and per-tick slew-rate limiting.
- `b601` (heterogeneous, 5+1 DOF -> 6+1 DOF): clutch-gated relative Cartesian
  retargeting (`so101_ik.forward` -> workspace-scaled delta -> `rebot_ik.ik` seeded
  from the previous command), linear gripper mapping (`[0.0, 1.5]` rad -> `[0.0, 4.90]`
  rad), gravity feedforward, table `min_z` guard, and `multi_arm` inter-arm clearance
  check.
"""
from __future__ import annotations

import json
import logging
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
_HOST_APP = _HERE.parents[1] / "host" / "app"
if _HOST_APP.is_dir() and str(_HOST_APP) not in sys.path:
    sys.path.append(str(_HOST_APP))

import multi_arm
import rebot_ik
import so101_ik

SO101_LEADER_DOF = 6  # 5 arm joints + motor 6 gripper
B601_FOLLOWER_DOF = 7  # 6 arm joints + motor 7 gripper
STS_RESOLUTION = 4096
STS_MIDPOINT = 2047
RAD_PER_TICK = (2.0 * math.pi) / STS_RESOLUTION

DEFAULT_HZ = 50
DEFAULT_WATCHDOG_MS = 250
DEFAULT_MAX_STEP_RAD = 0.08  # 4.0 rad/s at 50 Hz
DEFAULT_POSE_MATCH_TOL_RAD = 0.15
DEFAULT_POS_SCALE = 1.2  # B601 reach (~600 mm) / SO-101 reach (~500 mm)
DEFAULT_ROT_WEIGHT = 0.25  # soft orientation weight for 5-DOF leader -> 6-DOF follower
DEFAULT_MIN_Z_M = 0.015
DEFAULT_INTER_ARM_CLEARANCE_M = 0.02


class OneEuroFilter:
    """Per-channel One-Euro adaptive low-pass filter (Casiez et al., 2012)."""

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, x: np.ndarray, t_s: float) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr)
            self._t_prev = float(t_s)
            return arr.copy()

        dt = float(t_s) - self._t_prev
        if dt <= 1e-5:
            dt = 1.0 / DEFAULT_HZ
        self._t_prev = float(t_s)

        dx = (arr - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * arr + (1.0 - a_x) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


def map_so101_gripper_to_b601(q_leader_grip: float) -> float:
    """Map SO-101 motor 6 angle (`[0.0, 1.5]` rad) to B601 motor 7 (`[0.0, 4.90]` rad)."""
    lo_s = float(so101_ik.GRIPPER["motor6_closed"])
    hi_s = float(so101_ik.GRIPPER["motor6_open"])
    frac = (float(q_leader_grip) - lo_s) / max(hi_s - lo_s, 1e-6)
    frac = max(0.0, min(1.0, frac))
    lo_b = max(0.0, float(rebot_ik.GRIPPER["motor7_closed"]))
    hi_b = float(rebot_ik.GRIPPER["motor7_open"])
    return lo_b + frac * (hi_b - lo_b)


def clamp_slew(q_prev: np.ndarray, q_target: np.ndarray, max_step: float) -> np.ndarray:
    """Clamp per-tick joint step to `[-max_step, +max_step]`."""
    delta = np.asarray(q_target, dtype=float) - np.asarray(q_prev, dtype=float)
    step = np.clip(delta, -abs(max_step), abs(max_step))
    return np.asarray(q_prev, dtype=float) + step


def _validate_leader_q(raw_q: Any) -> np.ndarray:
    if not isinstance(raw_q, (list, tuple)) or len(raw_q) != SO101_LEADER_DOF:
        raise ValueError(f"leader 'q' must be a {SO101_LEADER_DOF}-element list of finite radians")
    arr = np.asarray([float(v) for v in raw_q], dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("leader 'q' contains non-finite values")
    return arr


@dataclass(frozen=True)
class MotorCalibration:
    """Single Feetech STS3215 joint entry from a LeRobot / `so101-edge` calibration JSON."""

    motor_id: int
    drive_mode: int = 0
    homing_offset: int = 0
    range_min: int | None = None
    range_max: int | None = None


@dataclass(frozen=True)
class LeaderCalibration:
    """Server-side SO-101 leader calibration (LeRobot / `so101-edge calibrate` JSON schema)."""

    by_id: dict[int, MotorCalibration]
    source: str = ""
    apply_homing_offset: bool = False

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        *,
        source: str = "",
        apply_homing_offset: bool | None = None,
    ) -> "LeaderCalibration":
        if not isinstance(raw, dict):
            raise ValueError("leader calibration JSON must be an object")
        apply_ho = (
            bool(raw.get("apply_homing_offset", False))
            if apply_homing_offset is None
            else bool(apply_homing_offset)
        )
        by_id: dict[int, MotorCalibration] = {}
        for key, entry in raw.items():
            if not isinstance(entry, dict) or "id" not in entry:
                continue
            mid = int(entry["id"])
            if mid < 1 or mid > SO101_LEADER_DOF:
                raise ValueError(f"calibration entry {key!r} has invalid motor id {mid} (expected 1..{SO101_LEADER_DOF})")
            drive_mode = int(entry.get("drive_mode", 0))
            if drive_mode not in (0, 1):
                raise ValueError(f"calibration entry {key!r} has invalid drive_mode {drive_mode} (expected 0 or 1)")
            homing_offset = int(entry.get("homing_offset", 0))
            rmin = int(entry["range_min"]) if entry.get("range_min") is not None else None
            rmax = int(entry["range_max"]) if entry.get("range_max") is not None else None
            if rmin is not None and (rmin < 0 or rmin >= STS_RESOLUTION):
                raise ValueError(f"calibration entry {key!r} range_min {rmin} out of [0, {STS_RESOLUTION - 1}]")
            if rmax is not None and (rmax < 0 or rmax >= STS_RESOLUTION):
                raise ValueError(f"calibration entry {key!r} range_max {rmax} out of [0, {STS_RESOLUTION - 1}]")
            if rmin is not None and rmax is not None and rmax <= rmin:
                raise ValueError(f"calibration entry {key!r} requires range_max > range_min ({rmax} <= {rmin})")
            by_id[mid] = MotorCalibration(
                motor_id=mid,
                drive_mode=drive_mode,
                homing_offset=homing_offset,
                range_min=rmin,
                range_max=rmax,
            )
        if not by_id:
            raise ValueError("leader calibration JSON contains no valid motor entries with 'id'")
        return cls(by_id=by_id, source=source, apply_homing_offset=apply_ho)

    @classmethod
    def from_file(cls, path: str | Path, *, apply_homing_offset: bool | None = None) -> "LeaderCalibration":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, source=p.name, apply_homing_offset=apply_homing_offset)

    def public_summary(self) -> dict[str, Any]:
        return {
            "loaded": True,
            "source": self.source or "custom",
            "ids": sorted(self.by_id.keys()),
            "apply_homing_offset": self.apply_homing_offset,
        }


def load_leader_calibration_from_env(
    *,
    default_path: Path | None = None,
) -> LeaderCalibration | None:
    """Load server-side leader calibration from `REBOT_LEADER_CALIBRATION` or default config path."""
    apply_env = os.environ.get("REBOT_LEADER_APPLY_HOMING_OFFSET", "").strip().lower()
    apply_ho: bool | None = None
    if apply_env in ("1", "true", "yes", "on"):
        apply_ho = True
    elif apply_env in ("0", "false", "no", "off"):
        apply_ho = False

    explicit = os.environ.get("REBOT_LEADER_CALIBRATION", "").strip()
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"REBOT_LEADER_CALIBRATION file not found: {p}")
        return LeaderCalibration.from_file(p, apply_homing_offset=apply_ho)

    fallback = default_path or (_HERE.parent / "config" / "leader-calibration.json")
    if fallback.is_file():
        return LeaderCalibration.from_file(fallback, apply_homing_offset=apply_ho)
    return None


def ticks_to_radians(
    raw_ticks: Any,
    calibration: LeaderCalibration | None = None,
) -> np.ndarray:
    """Convert 6 raw 12-bit STS3215 encoder ticks (`[0..4095]`) to SO-101 joint radians.

    - Arm joints (IDs 1..5): centered around `STS_MIDPOINT` (2047) with optional `drive_mode`
      inversion and optional software `homing_offset` (disabled by default since EEPROM already
      applies `homing_offset` on calibrated STS3215 servos).
    - Gripper (ID 6): linearly maps calibrated `[range_min, range_max]` to `[0.0, 1.5]` rad
      (respecting `drive_mode`), falling back to midpoint-relative radians clamped to `[0.0, 1.5]`.
    """
    if isinstance(raw_ticks, dict):
        ordered = []
        for mid in range(1, SO101_LEADER_DOF + 1):
            val = raw_ticks.get(mid, raw_ticks.get(str(mid)))
            if val is None:
                raise ValueError(f"leader 'ticks' dict missing motor id {mid}")
            ordered.append(val)
        tick_seq = ordered
    elif isinstance(raw_ticks, (list, tuple)) and len(raw_ticks) == SO101_LEADER_DOF:
        tick_seq = list(raw_ticks)
    else:
        raise ValueError(f"leader 'ticks' must be a {SO101_LEADER_DOF}-element list of 12-bit integers")

    vals = np.asarray([float(v) for v in tick_seq], dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError("leader 'ticks' contains non-finite values")
    if np.any(vals < 0.0) or np.any(vals >= float(STS_RESOLUTION)):
        raise ValueError(f"leader 'ticks' must be in [0, {STS_RESOLUTION - 1}]")

    by_id = calibration.by_id if calibration is not None else {}
    apply_ho = calibration.apply_homing_offset if calibration is not None else False
    q = np.zeros(SO101_LEADER_DOF, dtype=float)

    for idx in range(5):
        mid = idx + 1
        mc = by_id.get(mid)
        t = float(vals[idx])
        if apply_ho and mc is not None and mc.homing_offset:
            t = (t - float(mc.homing_offset)) % float(STS_RESOLUTION)
        rad = (t - float(STS_MIDPOINT)) * RAD_PER_TICK
        if mc is not None and mc.drive_mode == 1:
            rad = -rad
        q[idx] = round(rad, 5)

    g_cal = by_id.get(6)
    g_tick = float(vals[5])
    if apply_ho and g_cal is not None and g_cal.homing_offset:
        g_tick = (g_tick - float(g_cal.homing_offset)) % float(STS_RESOLUTION)
    grip_open = float(so101_ik.GRIPPER["motor6_open"])
    if (
        g_cal is not None
        and g_cal.range_min is not None
        and g_cal.range_max is not None
        and g_cal.range_max > g_cal.range_min
    ):
        frac = (g_tick - float(g_cal.range_min)) / float(g_cal.range_max - g_cal.range_min)
        frac = max(0.0, min(1.0, frac))
        if g_cal.drive_mode == 1:
            frac = 1.0 - frac
        q[5] = round(frac * grip_open, 5)
    else:
        rad = (g_tick - float(STS_MIDPOINT)) * RAD_PER_TICK
        if g_cal is not None and g_cal.drive_mode == 1:
            rad = -rad
        q[5] = round(max(0.0, min(grip_open, rad)), 5)

    return q


@dataclass
class TeleopConfig:
    arm_id: str
    arm_kind: str  # "so101" | "b601"
    mode: str = ""  # defaults to "joint" for so101, "cartesian" for b601
    hz: int = DEFAULT_HZ
    watchdog_ms: int = DEFAULT_WATCHDOG_MS
    max_step_rad: float = DEFAULT_MAX_STEP_RAD
    pose_match_tol_rad: float = DEFAULT_POSE_MATCH_TOL_RAD
    relative_clutch: bool = False  # if True in joint mode, clutch uses delta joints instead of pose match
    pos_scale: float = DEFAULT_POS_SCALE
    rot_weight: float = DEFAULT_ROT_WEIGHT
    min_z: float = DEFAULT_MIN_Z_M
    inter_arm_min_clearance_m: float = DEFAULT_INTER_ARM_CLEARANCE_M
    filter_min_cutoff: float = 1.5
    filter_beta: float = 0.04
    joint_signs: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    joint_offsets: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    kp: float | None = None
    kd: float | None = None

    def __post_init__(self) -> None:
        self.arm_kind = self.arm_kind.lower().strip()
        if self.arm_kind not in ("so101", "b601"):
            raise ValueError(f"unsupported arm_kind {self.arm_kind!r}")
        if not self.mode:
            self.mode = "joint" if self.arm_kind == "so101" else "cartesian"
        self.mode = self.mode.lower().strip()
        if self.arm_kind == "b601" and self.mode != "cartesian":
            raise ValueError("B601-RS follower requires 'cartesian' retargeting mode from an SO-101 leader")
        if self.arm_kind == "so101" and self.mode not in ("joint", "cartesian"):
            raise ValueError(f"unsupported teleop mode {self.mode!r}")
        self.hz = max(10, min(100, int(self.hz)))
        self.watchdog_ms = max(100, min(2000, int(self.watchdog_ms)))
        self.max_step_rad = max(0.005, min(0.25, float(self.max_step_rad)))
        self.pos_scale = max(0.1, min(3.0, float(self.pos_scale)))
        self.rot_weight = max(0.0, min(1.0, float(self.rot_weight)))


@dataclass
class TeleopSession:
    """Stateful retargeter and safety gate for one active SO-101 leader teleop session."""

    session_id: str
    config: TeleopConfig
    initial_follower_q: np.ndarray
    b601_base_pose: tuple[float, ...] = tuple(multi_arm.DEFAULT_B601_BASE_POSE)
    so101_base_pose: tuple[float, ...] = tuple(multi_arm.DEFAULT_SO101_BASE_POSE)
    leader_calibration: LeaderCalibration | None = None
    created_at: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        expected_dof = SO101_LEADER_DOF if self.config.arm_kind == "so101" else B601_FOLLOWER_DOF
        q0 = np.asarray(self.initial_follower_q, dtype=float)
        if q0.shape[0] < expected_dof:
            pad = np.zeros(expected_dof - q0.shape[0], dtype=float)
            q0 = np.concatenate([q0, pad])
        self.q_cmd: np.ndarray = q0[:expected_dof].copy()
        self.q_meas: np.ndarray = self.q_cmd.copy()
        self.filter = OneEuroFilter(
            min_cutoff=self.config.filter_min_cutoff,
            beta=self.config.filter_beta,
        )
        self.last_seq: int = -1
        self.frames_ok: int = 0
        self.frames_dropped: int = 0
        self.last_rx_monotonic: float = self.created_at
        self.matched: bool = False
        self.clutch_active: bool = False
        self._leader_ref_q: np.ndarray | None = None
        self._follower_ref_q: np.ndarray | None = None
        self._leader_ref_T: np.ndarray | None = None
        self._follower_ref_T: np.ndarray | None = None
        self.state: str = "waiting_match" if (self.config.mode == "joint" and not self.config.relative_clutch) else "disengaged"

    def _apply_leader_calibration(self, q_raw: np.ndarray) -> np.ndarray:
        signs = np.asarray(self.config.joint_signs, dtype=float)
        offsets = np.asarray(self.config.joint_offsets, dtype=float)
        return signs * q_raw + offsets

    def _clamp_so101(self, q6: np.ndarray) -> np.ndarray:
        out = np.asarray(q6, dtype=float).copy()
        out[:5] = np.clip(out[:5], so101_ik.LIMITS[:, 0], so101_ik.LIMITS[:, 1])
        out[5] = float(np.clip(out[5], so101_ik.GRIPPER["lower"], so101_ik.GRIPPER["upper"]))
        return out

    def _clamp_b601(self, q7: np.ndarray) -> np.ndarray:
        out = np.asarray(q7, dtype=float).copy()
        out[:6] = np.clip(out[:6], rebot_ik.LIMITS[:, 0], rebot_ik.LIMITS[:, 1])
        out[6] = float(np.clip(out[6], 0.0, rebot_ik.GRIPPER["motor7_open"]))
        return out

    def _check_inter_arm(self, q_candidate: np.ndarray, partner_q: list[float] | None) -> tuple[bool, float | None]:
        if partner_q is None:
            return True, None
        if self.config.arm_kind == "b601":
            res = so101_ik.inter_arm_capsule_clearance(
                q_candidate[:6], self.b601_base_pose, partner_q[:5], self.so101_base_pose
            )
        else:
            res = so101_ik.inter_arm_capsule_clearance(
                partner_q[:6], self.b601_base_pose, q_candidate[:5], self.so101_base_pose
            )
        clearance = float(res["min_clearance_m"])
        return clearance >= self.config.inter_arm_min_clearance_m, clearance

    def process_frame(
        self,
        frame: dict[str, Any],
        *,
        now_s: float | None = None,
        partner_q: list[float] | None = None,
    ) -> dict[str, Any]:
        """Process one incoming SO-101 leader frame (`ticks` or `q`) and produce the next follower setpoint."""
        t_now = time.monotonic() if now_s is None else float(now_s)
        raw_seq = frame.get("seq", self.last_seq + 1)
        try:
            seq = int(raw_seq)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid teleop seq {raw_seq!r}") from exc
        if seq <= self.last_seq:
            self.frames_dropped += 1
            return {
                "ok": True,
                "dropped": True,
                "reason": "stale_seq",
                "seq": seq,
                "last_seq": self.last_seq,
                "state": self.state,
                "send_to_edge": False,
                "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            }

        if frame.get("ticks") is not None:
            q_raw = ticks_to_radians(frame["ticks"], self.leader_calibration)
        else:
            q_raw = _validate_leader_q(frame.get("q"))
        clutch = bool(frame.get("clutch", True))
        self.last_seq = seq
        self.last_rx_monotonic = t_now
        self.frames_ok += 1

        q_leader = self._apply_leader_calibration(q_raw)
        q_filt = self.filter.filter(q_leader, t_now)

        if self.config.arm_kind == "so101" and self.config.mode == "joint":
            return self._step_so101_joint(seq, q_filt, clutch, partner_q)
        return self._step_cartesian(seq, q_filt, clutch, partner_q)

    def _step_so101_joint(
        self,
        seq: int,
        q_filt: np.ndarray,
        clutch: bool,
        partner_q: list[float] | None,
    ) -> dict[str, Any]:
        if not clutch:
            self.clutch_active = False
            self._leader_ref_q = None
            self._follower_ref_q = None
            self.state = "disengaged"
            return {
                "ok": True,
                "dropped": False,
                "seq": seq,
                "state": self.state,
                "send_to_edge": False,
                "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            }

        if self.config.relative_clutch:
            if not self.clutch_active:
                self.clutch_active = True
                self._leader_ref_q = q_filt.copy()
                self._follower_ref_q = self.q_cmd.copy()
            target = self._follower_ref_q + (q_filt - self._leader_ref_q)
            target[5] = q_filt[5]  # gripper stays absolute
        else:
            if not self.matched:
                err = float(np.max(np.abs(q_filt[:5] - self.q_cmd[:5])))
                if err > self.config.pose_match_tol_rad:
                    self.state = "waiting_match"
                    return {
                        "ok": True,
                        "dropped": False,
                        "seq": seq,
                        "state": self.state,
                        "match_err_rad": round(err, 4),
                        "match_tol_rad": self.config.pose_match_tol_rad,
                        "send_to_edge": False,
                        "q_cmd": [round(float(v), 5) for v in self.q_cmd],
                    }
                self.matched = True
            self.clutch_active = True
            target = q_filt

        candidate = self._clamp_so101(clamp_slew(self.q_cmd, target, self.config.max_step_rad))
        safe, clearance = self._check_inter_arm(candidate, partner_q)
        if not safe:
            self.state = "collision_hold"
            return {
                "ok": True,
                "dropped": False,
                "seq": seq,
                "state": self.state,
                "clearance_m": round(clearance, 4) if clearance is not None else None,
                "send_to_edge": False,
                "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            }

        self.q_cmd = candidate
        self.state = "tracking"
        return {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "send_to_edge": True,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "clearance_m": round(clearance, 4) if clearance is not None else None,
        }

    def _step_cartesian(
        self,
        seq: int,
        q_filt: np.ndarray,
        clutch: bool,
        partner_q: list[float] | None,
    ) -> dict[str, Any]:
        if not clutch:
            self.clutch_active = False
            self._leader_ref_T = None
            self._follower_ref_T = None
            self.state = "disengaged"
            return {
                "ok": True,
                "dropped": False,
                "seq": seq,
                "state": self.state,
                "send_to_edge": False,
                "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            }

        T_leader = so101_ik.forward(q_filt[:5])
        if not self.clutch_active or self._leader_ref_T is None or self._follower_ref_T is None:
            self.clutch_active = True
            self._leader_ref_T = T_leader.copy()
            if self.config.arm_kind == "b601":
                self._follower_ref_T = rebot_ik.forward(self.q_cmd[:6]).copy()
            else:
                self._follower_ref_T = so101_ik.forward(self.q_cmd[:5]).copy()

        dp = self.config.pos_scale * (T_leader[:3, 3] - self._leader_ref_T[:3, 3])
        dR = T_leader[:3, :3] @ self._leader_ref_T[:3, :3].T
        p_target = self._follower_ref_T[:3, 3] + dp
        if p_target[2] < self.config.min_z:
            p_target[2] = self.config.min_z
        R_target = dR @ self._follower_ref_T[:3, :3]

        ik_err_m = 0.0
        tau_ff: list[float] | None = None

        if self.config.arm_kind == "b601":
            T_target = rebot_ik.pose(p_target, R_target)
            q_sol, info = rebot_ik.ik(
                T_target,
                seed=self.q_cmd[:6],
                tol_pos=1e-3,
                tol_rot=5e-3,
                max_iters=60,
                damping=0.03,
                rot_weight=self.config.rot_weight,
            )
            ik_err_m = float(info.get("pos_err", 0.0))
            if info.get("reason") == "singular" or not np.all(np.isfinite(q_sol)):
                self.state = "ik_hold"
                return {
                    "ok": True,
                    "dropped": False,
                    "seq": seq,
                    "state": self.state,
                    "ik_err_m": round(ik_err_m, 5),
                    "send_to_edge": False,
                    "q_cmd": [round(float(v), 5) for v in self.q_cmd],
                }
            grip_b601 = map_so101_gripper_to_b601(float(q_filt[5]))
            target_q = np.concatenate([q_sol, [grip_b601]])
            candidate = self._clamp_b601(clamp_slew(self.q_cmd, target_q, self.config.max_step_rad))
            tau = rebot_ik.motor_gravity_torques(candidate[:6])
            tau_ff = [round(float(v), 4) for v in tau] + [0.0]
        else:
            q_sol, err_m, _conv = so101_ik.solve_ik(
                p_target,
                q_seed=self.q_cmd[:5],
                pos_tol=0.003,
                max_iters=60,
                damping=0.03,
            )
            ik_err_m = float(err_m)
            if not np.all(np.isfinite(q_sol)):
                self.state = "ik_hold"
                return {
                    "ok": True,
                    "dropped": False,
                    "seq": seq,
                    "state": self.state,
                    "ik_err_m": round(ik_err_m, 5),
                    "send_to_edge": False,
                    "q_cmd": [round(float(v), 5) for v in self.q_cmd],
                }
            target_q = np.concatenate([q_sol, [float(q_filt[5])]])
            candidate = self._clamp_so101(clamp_slew(self.q_cmd, target_q, self.config.max_step_rad))

        safe, clearance = self._check_inter_arm(candidate, partner_q)
        if not safe:
            self.state = "collision_hold"
            return {
                "ok": True,
                "dropped": False,
                "seq": seq,
                "state": self.state,
                "ik_err_m": round(ik_err_m, 5),
                "clearance_m": round(clearance, 4) if clearance is not None else None,
                "send_to_edge": False,
                "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            }

        self.q_cmd = candidate
        self.state = "tracking"
        out: dict[str, Any] = {
            "ok": True,
            "dropped": False,
            "seq": seq,
            "state": self.state,
            "ik_err_m": round(ik_err_m, 5),
            "send_to_edge": True,
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
            "clearance_m": round(clearance, 4) if clearance is not None else None,
        }
        if tau_ff is not None:
            out["tau_ff"] = tau_ff
        return out

    def status_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "arm": self.config.arm_id,
            "arm_kind": self.config.arm_kind,
            "mode": self.config.mode,
            "state": self.state,
            "matched": self.matched,
            "clutch_active": self.clutch_active,
            "last_seq": self.last_seq,
            "frames_ok": self.frames_ok,
            "frames_dropped": self.frames_dropped,
            "age_s": round(time.monotonic() - self.created_at, 2),
            "idle_ms": int((time.monotonic() - self.last_rx_monotonic) * 1000),
            "q_cmd": [round(float(v), 5) for v in self.q_cmd],
        }


class TeleopManager:
    """Single-operator lease coordinator between teleop_server and edge servers."""

    def __init__(
        self,
        get_arms: Callable[[], dict[str, multi_arm.ArmSpec]],
        is_execute_enabled: Callable[[], bool],
        edge_request_fn: Callable[..., tuple[int, dict]] = multi_arm.arm_edge_request,
        dump_pose_fn: Callable[[multi_arm.ArmSpec], dict] = multi_arm.dump_arm_pose,
        leader_calibration: LeaderCalibration | None = None,
    ) -> None:
        self._get_arms = get_arms
        self._is_execute_enabled = is_execute_enabled
        self._edge_request = edge_request_fn
        self._dump_pose = dump_pose_fn
        self._leader_calibration = leader_calibration
        self._lock = threading.Lock()
        self._session: TeleopSession | None = None
        self._spec: multi_arm.ArmSpec | None = None
        self._partner_q: list[float] | None = None

    def active_arm_id(self) -> str | None:
        with self._lock:
            return self._session.config.arm_id if self._session is not None else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            cal_info = (
                self._leader_calibration.public_summary()
                if self._leader_calibration is not None
                else {"loaded": False, "source": "default"}
            )
            if self._session is None:
                return {"ok": True, "active": False, "leader_calibration": cal_info}
            return {
                "ok": True,
                "active": True,
                "leader_calibration": cal_info,
                "session": self._session.status_dict(),
            }

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self._is_execute_enabled():
            raise PermissionError("execution is disabled (set REBOT_EXECUTE=1 to enable teleop)")

        arms = self._get_arms()
        arm_id = str(body.get("arm") or "b601").strip()
        if arm_id not in arms:
            raise KeyError(f"unknown arm {arm_id!r}; configured: {sorted(arms.keys())}")
        spec = arms[arm_id]

        try:
            cfg = TeleopConfig(
                arm_id=spec.arm_id,
                arm_kind=spec.kind,
                mode=str(body.get("mode") or ""),
                hz=int(body["hz"]) if body.get("hz") is not None else DEFAULT_HZ,
                watchdog_ms=int(body["watchdog_ms"]) if body.get("watchdog_ms") is not None else DEFAULT_WATCHDOG_MS,
                max_step_rad=float(body["max_step_rad"]) if body.get("max_step_rad") is not None else DEFAULT_MAX_STEP_RAD,
                pose_match_tol_rad=float(body["pose_match_tol_rad"]) if body.get("pose_match_tol_rad") is not None else DEFAULT_POSE_MATCH_TOL_RAD,
                relative_clutch=bool(body.get("relative_clutch", False)),
                pos_scale=float(body["pos_scale"]) if body.get("pos_scale") is not None else DEFAULT_POS_SCALE,
                rot_weight=float(body["rot_weight"]) if body.get("rot_weight") is not None else DEFAULT_ROT_WEIGHT,
                min_z=float(body["min_z"]) if body.get("min_z") is not None else DEFAULT_MIN_Z_M,
                kp=float(body["kp"]) if body.get("kp") is not None else None,
                kd=float(body["kd"]) if body.get("kd") is not None else None,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid teleop configuration: {exc}") from exc

        with self._lock:
            if self._session is not None:
                raise RuntimeError(
                    f"teleop session {self._session.session_id} is already active on {self._session.config.arm_id}; stop it first"
                )

            pose = self._dump_pose(spec)
            q0 = np.asarray(pose["q"], dtype=float)

            # Snapshot partner pose once at start for inter-arm collision checking if a second arm exists.
            partner_q: list[float] | None = None
            partner_spec: multi_arm.ArmSpec | None = None
            for other_id, other_spec in arms.items():
                if other_id != arm_id and other_spec.kind != spec.kind:
                    partner_spec = other_spec
                    try:
                        partner_pose = self._dump_pose(other_spec)
                        partner_q = [float(v) for v in partner_pose["q"]]
                    except Exception as exc:  # noqa: BLE001
                        logging.warning("could not read partner %s pose for teleop clearance: %s", other_id, exc)
                    break

            start_payload: dict[str, Any] = {
                "hz": cfg.hz,
                "watchdog_ms": cfg.watchdog_ms,
                "max_step_rad": cfg.max_step_rad,
            }
            if cfg.kp is not None:
                start_payload["kp"] = cfg.kp
            if cfg.kd is not None:
                start_payload["kd"] = cfg.kd

            st, resp = self._edge_request(spec, "POST", "/teleop/start", body=start_payload, timeout=10.0)
            if st != 200 or not resp.get("ok", False):
                raise RuntimeError(resp.get("error") or f"{spec.arm_id} edge refused /teleop/start ({st})")

            if spec.kind == "b601":
                b601_base = spec.base_pose
                so101_base = (
                    partner_spec.base_pose
                    if partner_spec is not None
                    else tuple(multi_arm.DEFAULT_SO101_BASE_POSE)
                )
            else:
                so101_base = spec.base_pose
                b601_base = (
                    partner_spec.base_pose
                    if partner_spec is not None
                    else tuple(multi_arm.DEFAULT_B601_BASE_POSE)
                )
            sid = secrets.token_hex(8)
            session = TeleopSession(
                session_id=sid,
                config=cfg,
                initial_follower_q=q0,
                b601_base_pose=b601_base,
                so101_base_pose=so101_base,
                leader_calibration=self._leader_calibration,
            )
            self._session = session
            self._spec = spec
            self._partner_q = partner_q
            return {
                "ok": True,
                "session_id": sid,
                "arm": spec.arm_id,
                "arm_kind": spec.kind,
                "mode": cfg.mode,
                "watchdog_ms": cfg.watchdog_ms,
                "initial_q": [round(float(v), 5) for v in session.q_cmd],
                "edge": resp,
            }

    def frame(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._session is None or self._spec is None:
                raise RuntimeError("no active teleop session; call POST /teleop/start first")
            req_sid = str(body.get("session_id") or "")
            if req_sid and req_sid != self._session.session_id:
                raise PermissionError("wrong teleop session_id")

            session = self._session
            spec = self._spec
            partner_q = self._partner_q
            res = session.process_frame(body, partner_q=partner_q)

        if res.get("send_to_edge"):
            sp_body: dict[str, Any] = {
                "seq": res["seq"],
                "q": res["q_cmd"],
            }
            if "tau_ff" in res:
                sp_body["tau_ff"] = res["tau_ff"]
            st, edge_resp = self._edge_request(spec, "POST", "/teleop/setpoint", body=sp_body, timeout=2.0)
            if st != 200 or not edge_resp.get("ok", False):
                res["edge_ok"] = False
                res["edge_error"] = edge_resp.get("error") or f"edge returned {st}"
                if edge_resp.get("fault"):
                    res["fault"] = edge_resp["fault"]
                if st == 409 or edge_resp.get("fault"):
                    with self._lock:
                        if self._session is session:
                            self._session = None
                            self._spec = None
                            self._partner_q = None
            else:
                res["edge_ok"] = True
                with self._lock:
                    if self._session is session:
                        if isinstance(edge_resp.get("q_meas"), list):
                            res["q_meas"] = edge_resp["q_meas"]
                            session.q_meas = np.asarray(edge_resp["q_meas"], dtype=float)
                        if edge_resp.get("watchdog_tripped"):
                            res["watchdog_tripped"] = True
                        if edge_resp.get("fault"):
                            res["fault"] = edge_resp["fault"]
                            self._session = None
                            self._spec = None
                            self._partner_q = None
        return res

    def stop(self, session_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._session is None or self._spec is None:
                return {"ok": True, "stopped": False}
            if session_id and session_id != self._session.session_id:
                raise PermissionError("wrong teleop session_id")
            spec = self._spec
            summary = self._session.status_dict()
            self._session = None
            self._spec = None
            self._partner_q = None

        edge_ok = False
        edge_err = None
        try:
            st, resp = self._edge_request(spec, "POST", "/teleop/stop", body={}, timeout=5.0)
            edge_ok = st == 200 and bool(resp.get("ok", True))
            if not edge_ok:
                edge_err = resp.get("error") or f"edge returned {st}"
        except Exception as exc:  # noqa: BLE001
            edge_err = str(exc)
            logging.warning("edge /teleop/stop for %s failed: %s", spec.arm_id, exc)
        return {
            "ok": True,
            "stopped": True,
            "session": summary,
            "edge_ok": edge_ok,
            "edge_error": edge_err,
        }
