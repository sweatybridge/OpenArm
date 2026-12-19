#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Safety gates for B601 X-Harness benchmarks (mirroring real_yam and rebot-edge).

Gates enforced here:
  1. Dry-run by default: live hardware motion is disabled unless `execute_motion=True`
     AND the operator types the exact confirmation word (`START` or `EXECUTE`).
  2. Localhost-only hardware bridge: refuses any non-loopback endpoint.
  3. Whole-chunk joint validation: every waypoint must be finite, within URDF
     joint limits, and within the 0.5 rad step cap — arm joints are never clipped.
  4. Layout B hob heat lockout: refuses entry into the 300 mm hob exclusion ring
     unless temperature < 40 C and gas/burner is locked out.
  5. Rate pacing (30-50 Hz) and guaranteed hold-on-exit (including Ctrl-C).
"""

from __future__ import annotations

import ipaddress
import math
import time
from typing import Callable, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np

from .contract import (
    GRIPPER_MAX_RAD,
    GRIPPER_MIN_RAD,
    HOB_EXCLUSION_RADIUS_M,
    HOB_SAFE_TEMP_C,
    InfrastructureError,
    MAX_STEP_RAD,
    ProgramError,
)

CONFIRM_WORDS = ("START", "EXECUTE")


def assert_localhost_url(url: str) -> str:
    """Allow only loopback endpoints (127.0.0.1, localhost, ::1) for hardware bridges."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https", "tcp", "ws", "wss"):
        raise InfrastructureError(f"Unsupported hardware bridge scheme in {url!r}")
    host = (parsed.hostname or "").strip().lower()
    if host == "localhost":
        return url
    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise InfrastructureError(
            f"Hardware bridge {url!r} must target localhost/127.0.0.1, got host {host!r}"
        ) from exc
    if not ip.is_loopback:
        raise InfrastructureError(
            f"Hardware bridge {url!r} refuses non-loopback address {host!r}"
        )
    return url


def require_motion_confirmation(
    *,
    execute_motion: bool,
    confirm_word: str = "START",
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Gate live motion behind explicit flag + interactive confirmation word."""
    if not execute_motion:
        return False
    if confirm_word not in CONFIRM_WORDS:
        raise InfrastructureError(f"Invalid confirmation word {confirm_word!r}; expected one of {CONFIRM_WORDS}")
    typed = input_fn(f"LIVE MOTION REQUESTED. Type {confirm_word!r} to arm reBot B601: ").strip()
    if typed != confirm_word:
        raise InfrastructureError(f"Motion gate refused: expected {confirm_word!r}, got {typed!r}")
    return True


def validate_joint_chunk(
    chunk: Sequence[Sequence[float]],
    limits: np.ndarray,
    *,
    prev_q: Optional[Sequence[float]] = None,
    max_step_rad: float = MAX_STEP_RAD,
) -> np.ndarray:
    """Validate an entire joint chunk before sending the first target.

    Supports 6-DOF arm vectors or 7-DOF (arm + gripper motor 7) vectors.
    Arm joints are NEVER clipped; any violation raises InfrastructureError.
    """
    arr = np.asarray(chunk, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] not in (6, 7):
        raise InfrastructureError(f"Expected joint chunk shape (N, 6) or (N, 7), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise InfrastructureError("Joint chunk contains NaN or Inf")

    dof = limits.shape[0]
    for i in range(arr.shape[0]):
        q_arm = arr[i, :dof]
        below = q_arm < (limits[:, 0] - 1e-6)
        above = q_arm > (limits[:, 1] + 1e-6)
        if np.any(below) or np.any(above):
            bad = [j + 1 for j in range(dof) if below[j] or above[j]]
            raise InfrastructureError(f"Waypoint {i} violates B601 joint limits on motors {bad}")
        if arr.shape[1] == 7:
            g = float(arr[i, 6])
            if g < GRIPPER_MIN_RAD - 1e-6 or g > GRIPPER_MAX_RAD + 1e-6:
                raise InfrastructureError(
                    f"Waypoint {i} gripper {g:.3f} rad outside [{GRIPPER_MIN_RAD}, {GRIPPER_MAX_RAD}]"
                )

    ref = np.asarray(prev_q, dtype=float) if prev_q is not None else None
    for i in range(arr.shape[0]):
        cur = arr[i]
        if ref is not None:
            n = min(len(ref), len(cur))
            jump = float(np.max(np.abs(cur[:n] - ref[:n])))
            if jump > max_step_rad + 1e-9:
                raise InfrastructureError(
                    f"Waypoint {i} joint jump {jump:.3f} rad exceeds {max_step_rad:.3f} rad cap"
                )
        ref = cur
    return arr


def check_hob_lockout(
    xyz: Sequence[float],
    *,
    hob_center_xy: Optional[Tuple[float, float]],
    hob_temp_c: float,
    gas_locked_out: bool,
    exclusion_radius_m: float = HOB_EXCLUSION_RADIUS_M,
) -> None:
    """Enforce Layout B heat lockout: 300 mm exclusion ring unless <40 C and gas off."""
    if hob_center_xy is None:
        return
    dist = math.hypot(float(xyz[0]) - hob_center_xy[0], float(xyz[1]) - hob_center_xy[1])
    if dist <= exclusion_radius_m:
        if (not gas_locked_out) or (hob_temp_c >= HOB_SAFE_TEMP_C):
            raise ProgramError(
                f"Hob heat lockout active (temp={hob_temp_c:.1f} C, gas_locked_out={gas_locked_out}); "
                f"target enters {exclusion_radius_m*1000:.0f} mm exclusion ring (dist={dist*1000:.0f} mm)"
            )


class RatePacer:
    """Monotonic loop pacer (30-50 Hz) matching real_yam and rebot-edge playback."""

    def __init__(self, hz: float = 30.0) -> None:
        if hz <= 0:
            raise ValueError(f"hz must be positive, got {hz}")
        self.period = 1.0 / float(hz)
        self._next_t: Optional[float] = None

    def sleep(self) -> None:
        now = time.monotonic()
        if self._next_t is None:
            self._next_t = now + self.period
            return
        delay = self._next_t - now
        if delay > 0:
            time.sleep(delay)
        self._next_t = max(now, self._next_t) + self.period


class HoldOnExit:
    """Guarantees the robot receives a hold command on normal exit, error, or Ctrl-C."""

    def __init__(self, hold_fn: Callable[[], None]) -> None:
        self._hold_fn = hold_fn
        self.held = False

    def __enter__(self) -> "HoldOnExit":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self._hold_fn()
            self.held = True
        except Exception:
            pass
        return False
