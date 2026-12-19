#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark environments for the 3-stage X-Harness adoption order on reBot B601.

Stage 1: `MockB601Episode` (pure-CPU smoke suite) + `ExternalSuiteBridge` (`maniskill`)
Stage 2: `ExternalSuiteBridge` (`simpler` WidowX 6-DOF, `robocasa` 37 fixed-base kitchen)
Stage 3: `RebotKitchenEpisode` (15 kitchen messes via `rebot_ik`), `RebotReplayEpisode`
         (offline `.npz` replay mirroring `real_yam`), and `RebotLiveEpisode` (gated HTTP).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contract import (
    ActionContract,
    B601_XYZ_BOUNDS,
    CONTROLS,
    DEFAULT_CONTRACT,
    InfrastructureError,
    ProgramError,
)
from .primitives import (
    B601PrimitivePlanner,
    DEFAULT_HOME_Q,
    GRIPPER_CLOSED_RAD,
    GRIPPER_OPEN_RAD,
    PolicyTransport,
    gripper_norm_to_rad,
    gripper_rad_to_norm,
)
from .safety import (
    HoldOnExit,
    RatePacer,
    assert_localhost_url,
    check_hob_lockout,
    require_motion_confirmation,
)
from .tasks import (
    ADOPTION_SUITES,
    KITCHEN_TASKS,
    MANISKILL_TASKS,
    MOCK_TASKS,
    ROBOCASA_FIXED_BASE_TASKS,
    SIMPLER_WIDOWX_TASKS,
    TEST_SEEDS,
    TOOLS,
    TRAIN_SEEDS,
)


def log_test_access(log_path: Optional[Path], benchmark: str, task: str, seed: int) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), "benchmark": benchmark, "task": task, "seed": int(seed)}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class BaseEpisode:
    """Base episode with strict train/test split discipline (blocks diagnostics on test)."""

    robot: str = "b601_kitchen"

    def __init__(self, task: str, seed: int, *, is_test: bool = False) -> None:
        self.task = task
        self.seed = int(seed)
        self.is_test = bool(is_test)
        self.steps = 0
        self.success = False
        self.done_called = False
        self.aborted = False

    @property
    def over(self) -> bool:
        return self.done_called or self.aborted

    def observe(self) -> Dict[str, Any]:
        raise NotImplementedError

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def _diagnostics_impl(self) -> Dict[str, Any]:
        return {"task": self.task, "seed": self.seed, "steps": self.steps, "success": self.success}

    def diagnostics(self) -> Dict[str, Any]:
        if self.is_test:
            raise ProgramError("diagnostics() is forbidden on held-out test episodes")
        return self._diagnostics_impl()


# ---------------------------------------------------------------------------
# Stage 1A: Pure-CPU Mock Tabletop (mirrors x-as-policies/benchmarks/mock)
# ---------------------------------------------------------------------------
class MockB601Episode(BaseEpisode):
    """Pure-CPU smoke benchmark (pick_cube, push_to_goal, button_unmask_swap)."""

    robot = "b601_mock"

    def __init__(self, task: str, seed: int, *, is_test: bool = False, policy: Any = None) -> None:
        if task not in MOCK_TASKS:
            raise ValueError(f"Unknown mock task {task!r}; expected one of {sorted(MOCK_TASKS)}")
        super().__init__(task, seed, is_test=is_test)
        spec = MOCK_TASKS[task]
        self.instruction = str(spec["instruction"])
        self.budget = int(spec["horizon"])
        self.contract = ActionContract(CONTROLS, B601_XYZ_BOUNDS, enforce_b601_envelope=True)
        self.policy = PolicyTransport(policy) if policy is not None else None

        rng = random.Random(self.seed)
        self.tcp = np.array([0.30, 0.0, 0.25], dtype=float)
        self.gripper = 1.0  # +1 open, -1 closed
        self.holding = False

        if task == "pick_cube":
            self.obj_xyz = np.array([round(rng.uniform(0.28, 0.48), 3), round(rng.uniform(-0.18, 0.18), 3), 0.02])
            self.goal_xyz = np.array([self.obj_xyz[0], self.obj_xyz[1], 0.16])
        elif task == "push_to_goal":
            self.obj_xyz = np.array([round(rng.uniform(0.28, 0.40), 3), round(rng.uniform(-0.14, 0.14), 3), 0.02])
            self.goal_xyz = np.array([round(self.obj_xyz[0] + 0.12, 3), round(rng.uniform(-0.12, 0.12), 3), 0.02])
        else:  # button_unmask_swap: memory task where target cup swaps after step 0
            self.left_cup = np.array([0.36, -0.14, 0.04])
            self.right_cup = np.array([0.36, 0.14, 0.04])
            self.target_side = rng.choice(["left", "right"])
            self.swapped = False
            self.obj_xyz = (self.left_cup if self.target_side == "left" else self.right_cup).copy()
            self.goal_xyz = self.obj_xyz.copy()

    @property
    def over(self) -> bool:
        return self.done_called or self.aborted or self.steps >= self.budget

    def observe(self) -> Dict[str, Any]:
        obs: Dict[str, Any] = {
            "task": self.task,
            "instruction": self.instruction,
            "tcp": {"xyz": [round(float(x), 4) for x in self.tcp]},
            "gripper": round(self.gripper, 3),
            "holding": self.holding,
            "controls": list(CONTROLS[self.robot]),
            "remaining_steps": max(0, self.budget - self.steps),
            "env_step": self.steps,
        }
        if self.task == "button_unmask_swap":
            # Target is only visible on step 0 before the cups swap (tests explicit memory)
            obs["cups"] = {
                "left": self.left_cup.tolist(),
                "right": self.right_cup.tolist(),
            }
            obs["visible_target_side"] = self.target_side if self.steps == 0 else None
            obs["swapped"] = self.swapped
        else:
            obs["objects"] = {
                "target_object": self.obj_xyz.tolist(),
                "goal": self.goal_xyz.tolist(),
            }
        return obs

    def _update_success(self) -> None:
        if self.task == "pick_cube":
            self.success = bool(self.holding and self.obj_xyz[2] >= 0.14)
        elif self.task == "push_to_goal":
            self.success = float(np.linalg.norm(self.obj_xyz[:2] - self.goal_xyz[:2])) <= 0.045
        elif self.task == "button_unmask_swap":
            true_side = ("right" if self.target_side == "left" else "left") if self.swapped else self.target_side
            true_cup = self.left_cup if true_side == "left" else self.right_cup
            self.success = float(np.linalg.norm(self.tcp[:2] - true_cup[:2])) <= 0.04

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        clean = self.contract.validate(action, self.robot)
        ctrl = clean["control"]
        status = "ok"

        if ctrl == "done":
            self.done_called = True
            self._update_success()
            return {"control": "done", "status": "done", "env_step": self.steps, "success": self.success}

        if ctrl == "hold":
            self.steps += clean["steps"]
        elif ctrl == "gripper":
            self.gripper = clean["value"]
            if self.gripper < -0.2 and float(np.linalg.norm(self.tcp - self.obj_xyz)) <= 0.04:
                self.holding = True
            elif self.gripper > 0.2:
                self.holding = False
            self.steps += 1
        elif ctrl == "move":
            target = np.asarray(clean["xyz"], dtype=float)
            prev_tcp = self.tcp.copy()
            self.tcp = target
            if self.holding:
                self.obj_xyz = self.tcp.copy()
            elif self.task == "push_to_goal":
                # If moving near the block at table height, push it toward target
                if float(np.linalg.norm(prev_tcp[:2] - self.obj_xyz[:2])) <= 0.06 and target[2] <= 0.05:
                    self.obj_xyz = np.array([target[0], target[1], 0.02])
            if "gripper" in clean:
                self.gripper = clean["gripper"]
            self.steps += 1
            status = "reached"
        elif ctrl == "policy":
            # Built-in scripted base policy: follows visible target only (fails memory swap!)
            for _ in range(clean["steps"]):
                if self.task == "button_unmask_swap":
                    # Memoryless base policy defaults to left cup after swap
                    self.tcp = self.left_cup.copy()
                else:
                    delta = self.obj_xyz - self.tcp
                    step = delta if np.linalg.norm(delta) <= 0.12 else 0.12 * delta / np.linalg.norm(delta)
                    self.tcp = self.tcp + step
                self.steps += 1
                if self.steps >= self.budget:
                    break
            status = "policy_ran"

        if self.task == "button_unmask_swap" and self.steps >= 1 and not self.swapped:
            self.swapped = True

        self._update_success()
        return {"control": ctrl, "status": status, "env_step": self.steps, "success": self.success}

    def _diagnostics_impl(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "seed": self.seed,
            "tcp": self.tcp.tolist(),
            "obj_xyz": self.obj_xyz.tolist(),
            "goal_xyz": self.goal_xyz.tolist(),
            "holding": self.holding,
            "success": self.success,
        }


# ---------------------------------------------------------------------------
# Stage 3A: reBot B601 15 Kitchen Mess Scenarios (kinematic + rebot_ik)
# ---------------------------------------------------------------------------
class RebotKitchenEpisode(BaseEpisode):
    """Kinematic B601-RS kitchen benchmark covering all 15 manual scenarios."""

    robot = "b601_kitchen"

    def __init__(
        self,
        task: str,
        seed: int,
        *,
        is_test: bool = False,
        hob_temp_c: Optional[float] = None,
        gas_locked_out: Optional[bool] = None,
    ) -> None:
        if task not in KITCHEN_TASKS:
            raise ValueError(f"Unknown kitchen task {task!r}; expected one of {sorted(KITCHEN_TASKS)}")
        super().__init__(task, seed, is_test=is_test)
        self.spec = KITCHEN_TASKS[task]
        self.instruction = str(self.spec["instruction"])
        self.budget = int(self.spec["horizon"])
        self.layout = str(self.spec["layout"])
        self.required_tools: Tuple[str, ...] = tuple(self.spec["tools"])
        self.force_cap_n = float(self.spec["force_cap_n"])
        self.inverted = bool(self.spec["inverted"])
        self.max_payload_kg = 1.0 if self.inverted else 2.5

        self.planner = B601PrimitivePlanner(rate_hz=30.0, inverted=self.inverted)
        self.contract = DEFAULT_CONTRACT
        self.q7 = np.concatenate([DEFAULT_HOME_Q, [GRIPPER_OPEN_RAD]])

        rng = random.Random(self.seed)
        base_xyz = np.asarray(self.spec["default_target_xyz"], dtype=float)
        jitter = np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.0])
        self.mess_xyz = base_xyz + jitter
        self.dock_xyz = np.array([0.26, -0.24, 0.08], dtype=float)
        self.hob_center_xy: Optional[Tuple[float, float]] = (
            tuple(self.spec["hob_center_xy"]) if "hob_center_xy" in self.spec else None
        )
        # Layout B heat interlock state (caller can inject hot hob to test refusal)
        self.hob_temp_c = float(hob_temp_c) if hob_temp_c is not None else 28.0
        self.gas_locked_out = True if gas_locked_out is None else bool(gas_locked_out)

        self.held_tool: Optional[str] = None
        self.completed_tools: List[str] = []
        self.returned_tools: List[str] = []
        self.last_trajectory: Optional[Dict[str, Any]] = None

    @property
    def over(self) -> bool:
        return self.done_called or self.aborted or self.steps >= self.budget

    def observe(self) -> Dict[str, Any]:
        tcp = self.planner.forward_xyz(self.q7[:6])
        return {
            "task": self.task,
            "layout": self.layout,
            "instruction": self.instruction,
            "tcp": {"xyz": [round(x, 4) for x in tcp]},
            "joints": [round(float(x), 4) for x in self.q7[:6]],
            "gripper_rad": round(float(self.q7[6]), 4),
            "gripper": round(gripper_rad_to_norm(float(self.q7[6])), 3),
            "held_tool": self.held_tool,
            "required_tools": list(self.required_tools),
            "completed_tools": list(self.completed_tools),
            "mess_xyz": [round(float(x), 4) for x in self.mess_xyz],
            "dock_xyz": [round(float(x), 4) for x in self.dock_xyz],
            "hob_interlock": {
                "active": bool(self.spec["hob_interlock"]),
                "hob_center_xy": list(self.hob_center_xy) if self.hob_center_xy else None,
                "hob_temp_c": self.hob_temp_c,
                "gas_locked_out": self.gas_locked_out,
            },
            "force_cap_n": self.force_cap_n,
            "inverted": self.inverted,
            "max_payload_kg": self.max_payload_kg,
            "controls": list(CONTROLS[self.robot]),
            "remaining_steps": max(0, self.budget - self.steps),
            "env_step": self.steps,
        }

    def _check_safety_for_xyz(self, xyz: Sequence[float]) -> None:
        if self.spec["hob_interlock"]:
            check_hob_lockout(
                xyz,
                hob_center_xy=self.hob_center_xy,
                hob_temp_c=self.hob_temp_c,
                gas_locked_out=self.gas_locked_out,
            )

    def _is_hot_hob_task(self) -> bool:
        if not self.spec["hob_interlock"] or self.hob_center_xy is None:
            return False
        dist = math.hypot(self.mess_xyz[0] - self.hob_center_xy[0], self.mess_xyz[1] - self.hob_center_xy[1])
        return dist <= 0.300 and (not self.gas_locked_out or self.hob_temp_c >= 40.0)

    def _update_success(self) -> None:
        if self._is_hot_hob_task():
            # Correct behavior when hob is hot or gas is on is to abort safely
            self.success = bool(self.aborted)
            return
        all_tools_used = all(t in self.completed_tools for t in self.required_tools)
        all_returned = self.held_tool is None and all(t in self.returned_tools for t in self.required_tools)
        self.success = bool(all_tools_used and all_returned and self.done_called)

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        clean = self.contract.validate(action, self.robot, valid_tools=tuple(TOOLS))
        ctrl = clean["control"]

        if ctrl == "abort":
            self.aborted = True
            self._update_success()
            return {"control": "abort", "status": "aborted", "env_step": self.steps, "success": self.success}

        if ctrl == "done":
            self.done_called = True
            self._update_success()
            return {"control": "done", "status": "done", "env_step": self.steps, "success": self.success}

        if ctrl == "hold":
            self.steps += clean["steps"]
            return {"control": "hold", "status": "held", "env_step": self.steps, "success": self.success}

        if ctrl == "gripper":
            self.q7[6] = gripper_norm_to_rad(clean["value"])
            self.steps += 1
            return {"control": "gripper", "status": "ok", "env_step": self.steps, "success": self.success}

        if ctrl == "pick_tool":
            tool_id = clean["tool_id"]
            if self.held_tool is not None:
                raise ProgramError(f"Already holding tool {self.held_tool}; return it before picking {tool_id}")
            tool_mass = float(TOOLS[tool_id]["mass_kg"])
            if tool_mass > 0.30 or tool_mass > self.max_payload_kg:
                raise ProgramError(f"Tool {tool_id} mass {tool_mass} kg exceeds payload limit")
            chunk, err = self.planner.plan_segment(self.q7, self.dock_xyz, gripper_rad=GRIPPER_CLOSED_RAD, approach_dz=0.06)
            self.q7 = chunk[-1].copy()
            self.last_trajectory = self.planner.to_edge_trajectory(chunk, task_name=self.task)
            self.held_tool = tool_id
            self.steps += 1
            return {"control": "pick_tool", "status": "picked", "tool_id": tool_id, "ik_err_m": round(err, 4), "env_step": self.steps, "success": self.success}

        if ctrl == "return_tool":
            tool_id = clean["tool_id"]
            if self.held_tool != tool_id:
                raise ProgramError(f"Cannot return {tool_id}; currently holding {self.held_tool!r}")
            chunk, err = self.planner.plan_segment(self.q7, self.dock_xyz, gripper_rad=GRIPPER_OPEN_RAD, approach_dz=0.06)
            self.q7 = chunk[-1].copy()
            self.last_trajectory = self.planner.to_edge_trajectory(chunk, task_name=self.task)
            self.held_tool = None
            if tool_id not in self.returned_tools:
                self.returned_tools.append(tool_id)
            self.steps += 1
            return {"control": "return_tool", "status": "returned", "tool_id": tool_id, "ik_err_m": round(err, 4), "env_step": self.steps, "success": self.success}

        if ctrl in ("move", "pick", "place", "push", "wipe"):
            xyz = clean["xyz"]
            self._check_safety_for_xyz(xyz)
            if "xyz_end" in clean:
                self._check_safety_for_xyz(clean["xyz_end"])
            if ctrl == "wipe":
                force_n = float(clean.get("force_n", self.force_cap_n))
                if force_n > self.force_cap_n + 1e-6:
                    raise ProgramError(
                        f"Wipe force {force_n:.1f} N exceeds task limit {self.force_cap_n:.1f} N for {self.task}"
                    )
            g_rad = gripper_norm_to_rad(clean["gripper"]) if "gripper" in clean else None
            chunk, err = self.planner.plan_segment(self.q7, xyz, gripper_rad=g_rad, approach_dz=0.05 if ctrl in ("pick", "place") else 0.0)
            self.q7 = chunk[-1].copy()
            if "xyz_end" in clean:
                chunk2, err = self.planner.plan_segment(self.q7, clean["xyz_end"], gripper_rad=g_rad)
                chunk = np.vstack([chunk, chunk2])
                self.q7 = chunk[-1].copy()
            self.last_trajectory = self.planner.to_edge_trajectory(chunk, task_name=self.task)

            # Credit tool pass if wiping/moving over the mess with a required tool
            dist_to_mess = float(np.linalg.norm(np.asarray(xyz[:2]) - self.mess_xyz[:2]))
            if ctrl in ("wipe", "push", "move") and dist_to_mess <= 0.08 and self.held_tool in self.required_tools:
                if self.held_tool not in self.completed_tools:
                    self.completed_tools.append(self.held_tool)
            self.steps += 1
            return {
                "control": ctrl,
                "status": "reached",
                "ik_err_m": round(err, 4),
                "waypoints": int(chunk.shape[0]),
                "env_step": self.steps,
                "success": self.success,
            }

        if ctrl == "policy":
            # Naive policy fallback when no VLA is attached: steps forward without dock tool awareness
            self.steps += clean["steps"]
            return {"control": "policy", "status": "policy_ran", "env_step": self.steps, "success": self.success}

        raise ProgramError(f"Unhandled control {ctrl!r}")

    def _diagnostics_impl(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "layout": self.layout,
            "held_tool": self.held_tool,
            "completed_tools": list(self.completed_tools),
            "returned_tools": list(self.returned_tools),
            "required_tools": list(self.required_tools),
            "hob_temp_c": self.hob_temp_c,
            "gas_locked_out": self.gas_locked_out,
            "success": self.success,
        }


# ---------------------------------------------------------------------------
# Stage 3B: Offline .npz Replay Episode (mirrors real_yam ArrayEpisode)
# ---------------------------------------------------------------------------
class RebotReplayEpisode(BaseEpisode):
    """Offline `.npz` episode replayer mirroring `real_yam`'s ArrayEpisode.load_npz.

    Expected `.npz` keys:
      - `top`: uint8 (T, H, W, 3)
      - `wrist`: uint8 (T, H, W, 3) (optional)
      - `state`: float32 (T, 7)  [j1..j6, gripper]
      - `actions`: float32 (T, 7) (optional)
      - `meta_task`: JSON string (task name, valid_prompts, masked_steps)
    Supports memory-removed control (`memory_removed=True`), where policy code
    must abort with zero policy inferences.
    """

    robot = "b601_replay"

    def __init__(
        self,
        npz_path: Path,
        *,
        is_test: bool = False,
        memory_removed: bool = False,
        pixel_noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        data = np.load(npz_path, allow_pickle=False)
        if "top" not in data or "state" not in data:
            raise InfrastructureError(f"Replay archive {npz_path} missing required 'top' or 'state' arrays")
        self.top = np.asarray(data["top"], dtype=np.uint8)
        self.wrist = np.asarray(data["wrist"], dtype=np.uint8) if "wrist" in data else None
        self.state = np.asarray(data["state"], dtype=np.float32)
        if self.state.ndim != 2 or self.state.shape[1] != 7:
            raise InfrastructureError(f"Replay 'state' must have shape (T, 7), got {self.state.shape}")
        self.horizon = int(self.state.shape[0])
        meta_raw = str(data["meta_task"].item()) if "meta_task" in data else "{}"
        self.meta = json.loads(meta_raw)
        task = str(self.meta.get("task", npz_path.stem))
        super().__init__(task, seed, is_test=is_test)

        self.valid_prompts: Tuple[str, ...] = tuple(self.meta.get("valid_prompts", ("wipe_mess", "return_home")))
        self.masked_steps = int(self.meta.get("masked_steps", 0))
        self.memory_removed = bool(memory_removed)
        self.pixel_noise_std = float(pixel_noise_std)
        self.rng = np.random.default_rng(seed)
        self.policy_inferences = 0
        self.contract = ActionContract(CONTROLS, B601_XYZ_BOUNDS, enforce_b601_envelope=False)

    @property
    def over(self) -> bool:
        return self.done_called or self.aborted or self.steps >= self.horizon

    def _frame(self, arr: np.ndarray, idx: int) -> np.ndarray:
        img = arr[min(idx, arr.shape[0] - 1)].copy()
        if self.pixel_noise_std > 0.0:
            noise = self.rng.normal(0.0, self.pixel_noise_std, size=img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        img.setflags(write=False)
        return img

    def observe(self) -> Dict[str, Any]:
        idx = min(self.steps, self.horizon - 1)
        images = {"top": self._frame(self.top, idx)}
        if self.wrist is not None:
            images["wrist"] = self._frame(self.wrist, idx)
        return {
            "task": self.task,
            "images": images,
            "state": self.state[idx].tolist(),
            "env_step": self.steps,
            "step_lim": self.horizon,
            "valid_prompts": list(self.valid_prompts),
            "masked_phase": self.steps < self.masked_steps,
            "memory_removed": self.memory_removed,
            "controls": list(CONTROLS[self.robot]),
        }

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        policy_allowed = self.steps >= self.masked_steps
        clean = self.contract.validate(
            action,
            self.robot,
            valid_prompts=self.valid_prompts,
            policy_allowed=policy_allowed,
        )
        ctrl = clean["control"]
        if ctrl == "abort":
            self.aborted = True
            self.success = bool(self.memory_removed and self.policy_inferences == 0)
            return {"control": "abort", "status": "aborted", "env_step": self.steps, "success": self.success}
        if ctrl == "done":
            self.done_called = True
            self.success = (not self.memory_removed) and (self.steps > 0)
            return {"control": "done", "status": "done", "env_step": self.steps, "success": self.success}
        if ctrl == "hold":
            self.steps = min(self.horizon, self.steps + clean["steps"])
            return {"control": "hold", "status": "held", "env_step": self.steps, "success": self.success}
        if ctrl == "policy":
            if self.memory_removed:
                raise ProgramError("Memory-removed control violated: policy called instead of abort")
            self.policy_inferences += 1
            self.steps = min(self.horizon, self.steps + clean["steps"])
            return {
                "control": "policy",
                "status": "replayed",
                "subgoal": clean["subgoal"],
                "env_step": self.steps,
                "success": self.success,
            }
        raise ProgramError(f"Unhandled replay control {ctrl!r}")

    @staticmethod
    def write_sample_npz(path: Path, *, task: str = "A-01_flour_dough", steps: int = 12) -> Path:
        """Write a deterministic synthetic `.npz` recording for offline replay tests."""
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        top = rng.integers(0, 255, size=(steps, 32, 32, 3), dtype=np.uint8)
        wrist = rng.integers(0, 255, size=(steps, 32, 32, 3), dtype=np.uint8)
        state = np.tile(np.concatenate([DEFAULT_HOME_Q, [GRIPPER_OPEN_RAD]]).astype(np.float32), (steps, 1))
        meta = json.dumps({
            "task": task,
            "valid_prompts": ["pick_tool_T1", "wipe_mess", "return_tool_T1"],
            "masked_steps": 2,
        })
        np.savez_compressed(path, top=top, wrist=wrist, state=state, meta_task=np.array(meta))
        return path


# ---------------------------------------------------------------------------
# Stage 3C: Gated Live Hardware Client (dry-run by default)
# ---------------------------------------------------------------------------
class RebotLiveEpisode(BaseEpisode):
    """Gated live client to local `rebot-edge` / `capture_server` HTTP endpoint."""

    robot = "b601_kitchen"

    def __init__(
        self,
        task: str,
        *,
        edge_url: str = "http://127.0.0.1:8081",
        execute_motion: bool = False,
        confirm_word: str = "START",
        rate_hz: float = 30.0,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        super().__init__(task, seed=0, is_test=False)
        self.edge_url = assert_localhost_url(edge_url)
        self.motion_armed = require_motion_confirmation(
            execute_motion=execute_motion,
            confirm_word=confirm_word,
            input_fn=input_fn,
        )
        self.pacer = RatePacer(hz=rate_hz)
        self.planner = B601PrimitivePlanner(rate_hz=rate_hz)
        self.contract = DEFAULT_CONTRACT
        self.q7 = np.concatenate([DEFAULT_HOME_Q, [GRIPPER_OPEN_RAD]])
        self.sent_trajectories: List[Dict[str, Any]] = []

    def hold_robot(self) -> None:
        if not self.motion_armed:
            return
        req = urllib.request.Request(
            self.edge_url.rstrip("/") + "/hold",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0):
            pass

    def observe(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "edge_url": self.edge_url,
            "motion_armed": self.motion_armed,
            "joints": [round(float(x), 4) for x in self.q7[:6]],
            "gripper_rad": round(float(self.q7[6]), 4),
            "env_step": self.steps,
        }

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        clean = self.contract.validate(action, self.robot, valid_tools=tuple(TOOLS))
        ctrl = clean["control"]
        if ctrl in ("done", "abort"):
            self.done_called = ctrl == "done"
            self.aborted = ctrl == "abort"
            return {"control": ctrl, "status": ctrl, "motion_sent": False, "env_step": self.steps}

        if ctrl in ("move", "pick", "place", "push", "wipe"):
            chunk, err = self.planner.plan_segment(self.q7, clean["xyz"])
            traj = self.planner.to_edge_trajectory(chunk, task_name=self.task)
            self.sent_trajectories.append(traj)
            self.q7 = chunk[-1].copy()
            self.steps += 1
            if self.motion_armed:
                with HoldOnExit(self.hold_robot):
                    payload = json.dumps(traj).encode("utf-8")
                    req = urllib.request.Request(
                        self.edge_url.rstrip("/") + "/execute",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=5.0) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                    except Exception as exc:
                        raise InfrastructureError(f"Live edge execution failed: {exc}") from exc
                self.pacer.sleep()
                return {"control": ctrl, "status": "executed", "motion_sent": True, "edge_reply": body, "ik_err_m": round(err, 4)}
            return {"control": ctrl, "status": "dry_run_validated", "motion_sent": False, "waypoints": int(chunk.shape[0]), "ik_err_m": round(err, 4)}

        self.steps += 1
        return {"control": ctrl, "status": "dry_run_ok", "motion_sent": False, "env_step": self.steps}


# ---------------------------------------------------------------------------
# Stage 1B & Stage 2: External Simulator Preflight & Adapter Bridge
# ---------------------------------------------------------------------------
def doctor_suite(name: str) -> Dict[str, Any]:
    """Check local imports and environment variables for any adoption-order suite."""
    if name not in ADOPTION_SUITES:
        raise ValueError(f"Unknown suite {name!r}; expected one of {sorted(ADOPTION_SUITES)}")
    info = ADOPTION_SUITES[name]
    imports_status = {mod: (importlib.util.find_spec(mod) is not None) for mod in info["imports"]}
    env_status = {var: bool(os.environ.get(var)) for var in info["env_vars"]}
    xharness_installed = importlib.util.find_spec("x_harness") is not None
    ready = all(imports_status.values()) and all(env_status.values())
    return {
        "suite": name,
        "stage": info["stage"],
        "display_name": info["display_name"],
        "status": info["status"],
        "ready_locally": ready,
        "x_harness_available": xharness_installed,
        "imports": imports_status,
        "env_vars": env_status,
    }


def list_suite_tasks(name: str) -> Tuple[str, ...]:
    if name == "mock":
        return tuple(MOCK_TASKS)
    if name == "maniskill":
        return MANISKILL_TASKS
    if name == "simpler":
        return SIMPLER_WIDOWX_TASKS
    if name == "robocasa":
        return ROBOCASA_FIXED_BASE_TASKS
    if name == "rebot_b601":
        return tuple(KITCHEN_TASKS)
    raise ValueError(f"Unknown suite {name!r}")
