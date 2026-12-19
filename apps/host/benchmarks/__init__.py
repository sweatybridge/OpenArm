#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X-Harness benchmark adoption package for reBot B601-RS.

Provides:
  - Stage 1: CPU `mock` suite + `maniskill` 3D motion-primitive contract & `rebot_ik` planner
  - Stage 2: `simpler` (WidowX 6-DOF) & `robocasa` (37 fixed-base kitchen) preflight/adapters
  - Stage 3: `rebot_b601` 15 kitchen mess scenarios, `.npz` offline replay, and gated live client

When `google-research/x-as-policies` (`x_harness`) is installed, call
`register_with_xharness()` to expose `rebot_b601` directly through `xh.make_benchmark`.
"""

from __future__ import annotations

from typing import Any, Optional

from .contract import ActionContract, AuditLimits, InfrastructureError, ProgramError, audit_program_source
from .env import (
    MockB601Episode,
    RebotKitchenEpisode,
    RebotLiveEpisode,
    RebotReplayEpisode,
    doctor_suite,
    list_suite_tasks,
)
from .primitives import B601PrimitivePlanner, PolicyTransport
from .runner import load_policy_program, make_episode, run_episode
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


def register_with_xharness() -> bool:
    """Register `rebot_b601` with `x_harness` if `x_harness` is importable.

    Returns True if registered, False if `x_harness` is not installed.
    """
    try:
        from x_harness.benchmarks import register_benchmark
        from x_harness.benchmarks.base import STATUS_VERIFIED, Benchmark, BenchmarkSpec
    except ImportError:
        return False

    b601_spec = BenchmarkSpec(
        name="rebot_b601",
        display_name="reBot B601-RS Kitchen (15 messes)",
        robot="reBot B601-RS (6+1 DOF fixed base)",
        engine="rebot_ik (numpy)",
        cameras=("hood", "under_cabinet", "wrist"),
        depth="none",
        controls=("move", "pick", "place", "push", "wipe", "pick_tool", "return_tool", "gripper", "hold", "done", "abort"),
        train_seeds=TRAIN_SEEDS,
        test_seeds=TEST_SEEDS,
        shipped_tasks=len(KITCHEN_TASKS),
        paper_tasks=0,
        status=STATUS_VERIFIED,
        example_tasks=("A-01_flour_dough", "B-01_cooled_grease_ring", "C-01_flour_dust"),
        notes="15 kitchen mess-cleaning scenarios from reBot-B601-Agent-Guide/manuals/.",
    )

    class RebotB601XHarnessBenchmark(Benchmark):
        spec = b601_spec

        def __init__(self, policy: Optional[Any] = None, *, allow_test: bool = False, test_log: Optional[str] = None):
            super().__init__(allow_test=allow_test, test_log=test_log)
            self.policy = policy

        def tasks(self):
            return list(KITCHEN_TASKS)

        def _episode(self, task, seed):
            return RebotKitchenEpisode(task, seed, is_test=False)

        def describe(self, task=None):
            if task and task in KITCHEN_TASKS:
                return str(KITCHEN_TASKS[task]["instruction"])
            return "Fixed-base 6+1 DOF reBot B601-RS kitchen mess-cleaning benchmark (15 scenarios, tools T1-T8)."

        def task_instruction(self, task):
            return str(KITCHEN_TASKS[task]["instruction"]) if task in KITCHEN_TASKS else None

    # Register via module-level helpers
    globals()["_XHARNESS_SPEC"] = b601_spec
    globals()["_make_xharness_benchmark"] = lambda **kw: RebotB601XHarnessBenchmark(**kw)
    register_benchmark(
        "rebot_b601",
        f"{__name__}:_make_xharness_benchmark",
        f"{__name__}:_XHARNESS_SPEC",
    )
    return True


__all__ = [
    "ADOPTION_SUITES",
    "ActionContract",
    "AuditLimits",
    "B601PrimitivePlanner",
    "InfrastructureError",
    "KITCHEN_TASKS",
    "MANISKILL_TASKS",
    "MOCK_TASKS",
    "MockB601Episode",
    "PolicyTransport",
    "ProgramError",
    "ROBOCASA_FIXED_BASE_TASKS",
    "RebotKitchenEpisode",
    "RebotLiveEpisode",
    "RebotReplayEpisode",
    "SIMPLER_WIDOWX_TASKS",
    "TEST_SEEDS",
    "TOOLS",
    "TRAIN_SEEDS",
    "audit_program_source",
    "doctor_suite",
    "list_suite_tasks",
    "load_policy_program",
    "make_episode",
    "register_with_xharness",
    "run_episode",
]
