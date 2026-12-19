#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Action contracts, workspace bounds, and static program audit for X-Harness adoption.

Mirrors the contract discipline of `google-research/x-as-policies`
(`maniskill/contract.py` for 3D motion primitives and `real_yam/contract.py`
for real-robot safety/audit limits), parameterized for the fixed-base 6+1 DOF
reBot B601-RS arm.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


class ProgramError(Exception):
    """Raised when policy code violates the action contract or audit limits.

    Scored as an episode failure (or triggers Semi-online rescue); never halts
    the benchmark runner.
    """


class InfrastructureError(Exception):
    """Raised when the simulator, IK planner, or hardware bridge fails.

    Halts the run loudly so infrastructure outages are never scored as policy
    failures.
    """


# B601-RS shared operating envelope (from manuals/README.md and rebot_ik.py)
WORKING_RADIUS_M = 0.600
MAX_REACH_M = 0.750          # host planner default gate (--max-reach 0.75)
HARD_REACH_M = 0.7547        # Seeed spec max kinematic reach
DEAD_WEDGE_HALF_DEG = 20.0   # 40 deg rear dead wedge around -X / +/-160 deg base
BASE_JOINT_LIMIT_DEG = 160.0
GRIPPER_MIN_RAD = 0.0
GRIPPER_MAX_RAD = 5.0
MAX_STEP_RAD = 0.5           # matches rebot-edge 0.5 rad step gate
MAX_POLICY_STEPS = 30
MAX_HOLD_STEPS = 30
NOTE_MAX_CHARS = 500
SUBGOAL_MAX_CHARS = 300
HOB_EXCLUSION_RADIUS_M = 0.300
HOB_SAFE_TEMP_C = 40.0

# Cartesian workspace bounds in base_link frame (metres)
B601_XYZ_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (-MAX_REACH_M, MAX_REACH_M),
    (-MAX_REACH_M, MAX_REACH_M),
    (-0.05, 0.65),
)

# Angle bounds in degrees relative to nominal tool-down TCP
ANGLE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "yaw_deg": (-180.0, 180.0),
    "pitch_deg": (-90.0, 90.0),
    "roll_deg": (-180.0, 180.0),
}

CONTROLS: Dict[str, Tuple[str, ...]] = {
    # Step 1: pure-CPU mock tabletop
    "b601_mock": ("move", "gripper", "policy", "hold", "done"),
    # Step 1: ManiSkill3-style 3D motion primitives (no VLA required)
    "b601_primitives": ("move", "pick", "place", "push", "gripper", "hold", "done", "abort"),
    # Step 3: B601 kitchen deployment (tool-dock primitives + optional VLA subgoal)
    "b601_kitchen": (
        "move",
        "pick",
        "place",
        "push",
        "wipe",
        "pick_tool",
        "return_tool",
        "gripper",
        "policy",
        "hold",
        "done",
        "abort",
    ),
    # Step 3: Replay / prompt-only mode (mirrors real_yam)
    "b601_replay": ("policy", "hold", "done", "abort"),
}

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass(frozen=True)
class AuditLimits:
    """Static AST limits matching real_yam AUDIT_LIMITS (no memorized tables)."""

    source_max: int = 80_000
    num_const_max: int = 400
    table_max: int = 24
    str_max: int = 400
    str_total_max: int = 8_000


AUDIT_LIMITS = AuditLimits()

ALLOWED_IMPORTS: Tuple[str, ...] = (
    "math",
    "numpy",
    "collections",
    "itertools",
    "functools",
    "statistics",
    "dataclasses",
    "typing",
    "enum",
    "bisect",
    "heapq",
    "re",
)


def _check_finite_xyz(xyz: Any, bounds: Sequence[Tuple[float, float]], label: str = "xyz") -> Tuple[float, float, float]:
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
        raise ProgramError(f"{label} must be a 3-element sequence, got {xyz!r}")
    out = []
    for i, val in enumerate(xyz):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ProgramError(f"{label}[{i}] must be numeric, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ProgramError(f"{label}[{i}] is not finite: {val!r}")
        lo, hi = bounds[i]
        if fval < lo or fval > hi:
            raise ProgramError(f"{label}[{i}]={fval:.4f} outside bounds [{lo}, {hi}]")
        out.append(fval)
    return (out[0], out[1], out[2])


def check_b601_envelope(xyz: Tuple[float, float, float], *, max_reach_m: float = MAX_REACH_M) -> None:
    """Verify a Cartesian target lies inside B601's radial reach and outside the 40 deg dead wedge."""
    x, y, _z = xyz
    r_xy = math.hypot(x, y)
    if r_xy > max_reach_m + 1e-9:
        raise ProgramError(
            f"Target xy radius {r_xy:.3f} m exceeds B601 reach gate {max_reach_m:.3f} m"
        )
    # 40-degree rear dead wedge centered on -X (base joint range +/-160 deg from +X)
    if r_xy > 1e-6:
        angle_deg = abs(math.degrees(math.atan2(y, x)))
        if angle_deg > BASE_JOINT_LIMIT_DEG:
            raise ProgramError(
                f"Target azimuth {angle_deg:.1f} deg falls inside B601 40-deg rear dead wedge (> +/-{BASE_JOINT_LIMIT_DEG:.0f} deg)"
            )


def check_text(value: Any, *, field: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise ProgramError(f"{field} must be a string, got {type(value).__name__}")
    s = value.strip()
    if not s or len(s) > max_chars or _CONTROL_CHARS.search(s):
        raise ProgramError(
            f"{field} must be a non-empty string <= {max_chars} chars with no control chars"
        )
    return s


class ActionContract:
    """Validates and normalizes policy action dicts, raising ProgramError on violations."""

    def __init__(
        self,
        controls: Mapping[str, Sequence[str]] = CONTROLS,
        xyz_bounds: Sequence[Tuple[float, float]] = B601_XYZ_BOUNDS,
        *,
        max_policy_steps: int = MAX_POLICY_STEPS,
        max_hold_steps: int = MAX_HOLD_STEPS,
        enforce_b601_envelope: bool = True,
        max_reach_m: float = MAX_REACH_M,
    ) -> None:
        self.controls = {k: tuple(v) for k, v in controls.items()}
        self.xyz_bounds = tuple(xyz_bounds)
        self.max_policy_steps = int(max_policy_steps)
        self.max_hold_steps = int(max_hold_steps)
        self.enforce_b601_envelope = bool(enforce_b601_envelope)
        self.max_reach_m = float(max_reach_m)

    def validate(
        self,
        action: Any,
        robot: str = "b601_kitchen",
        *,
        valid_prompts: Optional[Sequence[str]] = None,
        valid_tools: Optional[Sequence[str]] = None,
        policy_allowed: bool = True,
    ) -> Dict[str, Any]:
        if not isinstance(action, dict):
            raise ProgramError(f"Action must be a dict, got {type(action).__name__}")
        if robot not in self.controls:
            raise ProgramError(f"Unknown robot profile {robot!r}")

        control = action.get("control")
        allowed = self.controls[robot]
        if control not in allowed:
            raise ProgramError(f"Control {control!r} not in allowed controls {allowed} for {robot!r}")

        clean: Dict[str, Any] = {"control": control}
        if "note" in action and action["note"] is not None:
            clean["note"] = check_text(action["note"], field="note", max_chars=NOTE_MAX_CHARS)

        if control in ("done", "abort"):
            extra = set(action) - {"control", "note"}
            if extra:
                raise ProgramError(f"{control} action has unexpected keys: {sorted(extra)}")
            return clean

        if control == "hold":
            extra = set(action) - {"control", "steps", "note"}
            if extra:
                raise ProgramError(f"hold action has unexpected keys: {sorted(extra)}")
            steps = action.get("steps")
            if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= self.max_hold_steps):
                raise ProgramError(f"hold steps must be int in [1, {self.max_hold_steps}], got {steps!r}")
            clean["steps"] = steps
            return clean

        if control == "gripper":
            extra = set(action) - {"control", "value", "note"}
            if extra:
                raise ProgramError(f"gripper action has unexpected keys: {sorted(extra)}")
            val = action.get("value")
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ProgramError(f"gripper value must be finite number in [-1, 1], got {val!r}")
            fval = float(val)
            if fval < -1.0 or fval > 1.0:
                raise ProgramError(f"gripper value {fval} outside [-1.0, 1.0]")
            clean["value"] = fval
            return clean

        if control == "policy":
            if not policy_allowed:
                raise ProgramError("policy control is disabled in the current phase")
            extra = set(action) - {"control", "steps", "instruction", "subgoal", "note"}
            if extra:
                raise ProgramError(f"policy action has unexpected keys: {sorted(extra)}")
            steps = action.get("steps", 1)
            if isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= self.max_policy_steps):
                raise ProgramError(f"policy steps must be int in [1, {self.max_policy_steps}], got {steps!r}")
            prompt_raw = action.get("subgoal", action.get("instruction"))
            prompt = check_text(prompt_raw, field="subgoal/instruction", max_chars=SUBGOAL_MAX_CHARS)
            if valid_prompts is not None and prompt not in valid_prompts:
                raise ProgramError(f"policy prompt {prompt!r} not in valid_prompts {list(valid_prompts)}")
            clean["steps"] = steps
            clean["subgoal"] = prompt
            clean["instruction"] = prompt
            return clean

        if control in ("pick_tool", "return_tool"):
            extra = set(action) - {"control", "tool_id", "note"}
            if extra:
                raise ProgramError(f"{control} action has unexpected keys: {sorted(extra)}")
            tool_id = check_text(action.get("tool_id"), field="tool_id", max_chars=32)
            if valid_tools is not None and tool_id not in valid_tools:
                raise ProgramError(f"tool_id {tool_id!r} not in valid_tools {list(valid_tools)}")
            clean["tool_id"] = tool_id
            return clean

        # Motion primitives: move, pick, place, push, wipe
        allowed_keys = {"control", "xyz", "yaw_deg", "pitch_deg", "roll_deg", "gripper", "note"}
        if control in ("push", "wipe"):
            allowed_keys.add("xyz_end")
        if control == "wipe":
            allowed_keys.add("force_n")
        extra = set(action) - allowed_keys
        if extra:
            raise ProgramError(f"{control} action has unexpected keys: {sorted(extra)}")

        xyz = _check_finite_xyz(action.get("xyz"), self.xyz_bounds, "xyz")
        if self.enforce_b601_envelope:
            check_b601_envelope(xyz, max_reach_m=self.max_reach_m)
        clean["xyz"] = list(xyz)

        if control in ("push", "wipe"):
            xyz_end = _check_finite_xyz(action.get("xyz_end"), self.xyz_bounds, "xyz_end")
            if self.enforce_b601_envelope:
                check_b601_envelope(xyz_end, max_reach_m=self.max_reach_m)
            clean["xyz_end"] = list(xyz_end)

        if "force_n" in action and action["force_n"] is not None:
            fn = action["force_n"]
            if isinstance(fn, bool) or not isinstance(fn, (int, float)) or not math.isfinite(float(fn)):
                raise ProgramError(f"force_n must be a finite number, got {fn!r}")
            fn_f = float(fn)
            if fn_f <= 0.0 or fn_f > 5.0:
                raise ProgramError(f"force_n={fn_f:.2f} N exceeds B601 wiping safety cap (0, 5.0] N")
            clean["force_n"] = fn_f

        for ang_key, (lo, hi) in ANGLE_BOUNDS.items():
            if ang_key in action and action[ang_key] is not None:
                v = action[ang_key]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise ProgramError(f"{ang_key} must be finite, got {v!r}")
                fv = float(v)
                if fv < lo or fv > hi:
                    raise ProgramError(f"{ang_key}={fv} outside [{lo}, {hi}]")
                clean[ang_key] = fv

        if "gripper" in action and action["gripper"] is not None:
            g = action["gripper"]
            if isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(float(g)):
                raise ProgramError(f"gripper must be finite in [-1, 1], got {g!r}")
            fg = float(g)
            if fg < -1.0 or fg > 1.0:
                raise ProgramError(f"gripper={fg} outside [-1.0, 1.0]")
            clean["gripper"] = fg

        return clean


DEFAULT_CONTRACT = ActionContract()


def audit_program_source(
    source: str,
    *,
    limits: AuditLimits = AUDIT_LIMITS,
    allowed_imports: Iterable[str] = ALLOWED_IMPORTS,
) -> Dict[str, int]:
    """Static AST audit for policy programs (blocks unsafe imports & memorized tables)."""
    if len(source) > limits.source_max:
        raise ProgramError(f"Program source length {len(source)} exceeds limit {limits.source_max}")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ProgramError(f"Syntax error in policy program: {exc}") from exc

    allowed_set = set(allowed_imports)
    num_consts = 0
    str_total = 0
    max_table = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_set:
                    raise ProgramError(f"Disallowed import {alias.name!r} in policy program")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in allowed_set:
                raise ProgramError(f"Disallowed import from {node.module!r} in policy program")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec", "open", "__import__", "compile"):
                raise ProgramError(f"Disallowed builtin call {node.func.id!r} in policy program")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                num_consts += 1
            elif isinstance(node.value, str):
                slen = len(node.value)
                if slen > limits.str_max:
                    raise ProgramError(f"String literal length {slen} exceeds str_max={limits.str_max}")
                str_total += slen
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if all(isinstance(elt, ast.Constant) for elt in node.elts):
                max_table = max(max_table, len(node.elts))
        elif isinstance(node, ast.Dict):
            if all(isinstance(k, ast.Constant) for k in node.keys if k is not None) and all(
                isinstance(v, ast.Constant) for v in node.values
            ):
                max_table = max(max_table, len(node.values))

    if num_consts > limits.num_const_max:
        raise ProgramError(f"Numeric literal count {num_consts} exceeds num_const_max={limits.num_const_max}")
    if max_table > limits.table_max:
        raise ProgramError(f"Literal table size {max_table} exceeds table_max={limits.table_max}")
    if str_total > limits.str_total_max:
        raise ProgramError(f"Total string literal chars {str_total} exceeds str_total_max={limits.str_total_max}")

    return {"source_len": len(source), "num_consts": num_consts, "max_table": max_table, "str_total": str_total}
