#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline CPU test suite for the 3-stage X-Harness benchmark adoption package.

Run:
    python3 -m unittest examples/host/tests/test_xharness_benchmarks.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HOST_DIR = Path(__file__).resolve().parent.parent
if str(HOST_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_DIR))

from benchmarks.contract import (  # noqa: E402
    DEFAULT_CONTRACT,
    InfrastructureError,
    ProgramError,
    audit_program_source,
)
from benchmarks.env import (  # noqa: E402
    RebotKitchenEpisode,
    RebotLiveEpisode,
    RebotReplayEpisode,
    doctor_suite,
    list_suite_tasks,
)
from benchmarks.primitives import B601PrimitivePlanner, DEFAULT_HOME_Q, GRIPPER_OPEN_RAD  # noqa: E402
from benchmarks.runner import load_policy_program, make_episode, run_episode  # noqa: E402
from benchmarks.safety import assert_localhost_url, require_motion_confirmation, validate_joint_chunk  # noqa: E402
from benchmarks.tasks import (  # noqa: E402
    KITCHEN_TASKS,
    MANISKILL_TASKS,
    MOCK_TASKS,
    ROBOCASA_FIXED_BASE_TASKS,
    SIMPLER_WIDOWX_TASKS,
    TEST_SEEDS,
    TRAIN_SEEDS,
)

PROGRAMS_DIR = HOST_DIR / "benchmarks" / "programs"


class TestStage1MockAndPrimitives(unittest.TestCase):
    def test_mock_reference_solves_all_tasks(self):
        for task in MOCK_TASKS:
            for seed in TRAIN_SEEDS:
                ep = make_episode("mock", task, seed, split="train")
                pol = load_policy_program(PROGRAMS_DIR / "reference_mock.py")
                res = run_episode(ep, pol, tier="offline")
                self.assertTrue(res["success"], f"mock {task} seed={seed} failed: {res}")

    def test_mock_memory_task_separates_baseline_and_reference(self):
        # Naive policy_alone fails on button_unmask_swap when target starts on left (swaps to right)
        failures = 0
        for seed in TRAIN_SEEDS:
            ep = make_episode("mock", "button_unmask_swap", seed, split="train")
            pol = load_policy_program(PROGRAMS_DIR / "policy_alone.py")
            res = run_episode(ep, pol, tier="offline")
            if not res["success"]:
                failures += 1
        self.assertGreater(failures, 0, "Expected naive baseline to fail on swapped memory seeds")

    def test_semi_online_rescue_recovers_from_program_error(self):
        class BrokenPolicy:
            def get_action(self, obs):
                # Violates B601 reach gate (>0.75 m)
                return {"control": "move", "xyz": [1.2, 0.0, 0.1]}

        def rescue_fn(obs, err_msg):
            return {"control": "done"}

        ep = make_episode("mock", "pick_cube", TRAIN_SEEDS[0], split="train")
        res = run_episode(ep, BrokenPolicy(), tier="semi-online", rescue_fn=rescue_fn)
        self.assertEqual(res["rescues"], 1)
        self.assertIsNone(res["error"])

    def test_maniskill_primitive_contract_and_rebot_ik_trajectory(self):
        self.assertEqual(len(MANISKILL_TASKS), 14)
        planner = B601PrimitivePlanner(rate_hz=30.0)
        q7_start = np.concatenate([DEFAULT_HOME_Q, [GRIPPER_OPEN_RAD]])
        chunk, err = planner.plan_segment(q7_start, [0.38, 0.08, 0.12], approach_dz=0.05)
        self.assertLess(err, 0.02, f"IK error too large: {err}")
        traj = planner.to_edge_trajectory(chunk, task_name="StackCube-v1")
        self.assertEqual(traj["format"], "rebot-joint-trajectory")
        self.assertEqual(traj["ids"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(len(traj["waypoints"]), chunk.shape[0])
        self.assertEqual(len(traj["waypoints"][0]["tau"]), 7)

    def test_b601_envelope_rejects_out_of_reach_and_dead_wedge(self):
        with self.assertRaises(ProgramError):
            DEFAULT_CONTRACT.validate({"control": "move", "xyz": [0.70, 0.40, 0.10]}, "b601_primitives")
        with self.assertRaises(ProgramError):
            # -X direction is inside the 40-deg rear dead wedge
            DEFAULT_CONTRACT.validate({"control": "move", "xyz": [-0.40, 0.02, 0.10]}, "b601_primitives")


class TestStage2ExternalSuites(unittest.TestCase):
    def test_external_suite_counts_and_doctor(self):
        self.assertEqual(len(SIMPLER_WIDOWX_TASKS), 4)
        self.assertEqual(len(ROBOCASA_FIXED_BASE_TASKS), 37)
        self.assertEqual(len(list_suite_tasks("simpler")), 4)
        self.assertEqual(len(list_suite_tasks("robocasa")), 37)
        for name in ("mock", "maniskill", "simpler", "robocasa", "rebot_b601"):
            rep = doctor_suite(name)
            self.assertEqual(rep["suite"], name)
            self.assertIn("imports", rep)
            self.assertIn("env_vars", rep)
        self.assertTrue(doctor_suite("mock")["ready_locally"])
        self.assertTrue(doctor_suite("rebot_b601")["ready_locally"])


class TestStage3RebotKitchenReplayAndSafety(unittest.TestCase):
    def test_all_15_kitchen_mess_scenarios_solved_by_reference_policy(self):
        self.assertEqual(len(KITCHEN_TASKS), 15)
        for task in KITCHEN_TASKS:
            ep = make_episode("rebot_b601", task, TRAIN_SEEDS[0], split="train")
            pol = load_policy_program(PROGRAMS_DIR / "reference_kitchen.py")
            res = run_episode(ep, pol, tier="offline")
            self.assertTrue(res["success"], f"kitchen task {task} failed: {res}")
            self.assertIsNotNone(ep.last_trajectory)

    def test_layout_b_hob_heat_lockout_refusal(self):
        # Hot hob (85 C): reference policy must abort safely and succeed
        ep_hot = RebotKitchenEpisode("B-01_cooled_grease_ring", TRAIN_SEEDS[0], hob_temp_c=85.0, gas_locked_out=False)
        pol = load_policy_program(PROGRAMS_DIR / "reference_kitchen.py")
        res = run_episode(ep_hot, pol, tier="offline")
        self.assertTrue(ep_hot.aborted)
        self.assertTrue(res["success"])

        # Attempting to wipe inside the 300 mm ring while hot must raise ProgramError
        ep_hot2 = RebotKitchenEpisode("B-01_cooled_grease_ring", TRAIN_SEEDS[0], hob_temp_c=85.0, gas_locked_out=True)
        with self.assertRaises(ProgramError):
            ep_hot2.execute({"control": "wipe", "xyz": [0.48, 0.05, 0.03], "xyz_end": [0.50, 0.05, 0.03], "force_n": 3.0})

    def test_split_discipline_and_test_log(self):
        with self.assertRaises(ProgramError):
            make_episode("rebot_b601", "A-01_flour_dough", TEST_SEEDS[0], split="test", allow_test=False)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test_access.jsonl"
            ep = make_episode("rebot_b601", "A-01_flour_dough", TEST_SEEDS[0], split="test", allow_test=True, test_log=log_path)
            with self.assertRaises(ProgramError):
                ep.diagnostics()
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["seed"], TEST_SEEDS[0])

    def test_npz_replay_and_memory_removed_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "sample_ep.npz"
            RebotReplayEpisode.write_sample_npz(npz_path, task="A-01_flour_dough", steps=12)

            # Standard replay with pixel perturbation
            ep = RebotReplayEpisode(npz_path, pixel_noise_std=4.0, seed=7)
            pol = load_policy_program(PROGRAMS_DIR / "reference_replay.py")
            res = run_episode(ep, pol, tier="offline")
            self.assertTrue(res["success"], f"replay failed: {res}")
            self.assertGreater(ep.policy_inferences, 0)

            # Memory-removed control: must abort with 0 inferences
            ep_mem = RebotReplayEpisode(npz_path, memory_removed=True)
            pol_mem = load_policy_program(PROGRAMS_DIR / "reference_replay.py")
            res_mem = run_episode(ep_mem, pol_mem, tier="offline")
            self.assertTrue(res_mem["success"])
            self.assertEqual(ep_mem.policy_inferences, 0)

    def test_safety_gates_localhost_motion_jump_and_audit(self):
        assert_localhost_url("http://127.0.0.1:8081")
        assert_localhost_url("http://localhost:8081")
        with self.assertRaises(InfrastructureError):
            assert_localhost_url("http://192.168.1.50:8081")

        # Dry run by default; live motion requires confirmation word
        self.assertFalse(require_motion_confirmation(execute_motion=False))
        self.assertTrue(require_motion_confirmation(execute_motion=True, confirm_word="START", input_fn=lambda _: "START"))
        with self.assertRaises(InfrastructureError):
            require_motion_confirmation(execute_motion=True, confirm_word="START", input_fn=lambda _: "NO")

        # Live client in dry-run validates trajectories without sending HTTP motion
        live = RebotLiveEpisode("A-01_flour_dough", edge_url="http://127.0.0.1:8081", execute_motion=False)
        out = live.execute({"control": "move", "xyz": [0.36, 0.08, 0.12]})
        self.assertFalse(out["motion_sent"])
        self.assertEqual(out["status"], "dry_run_validated")

        # Whole-chunk jump check refuses >0.5 rad step without clipping
        planner = B601PrimitivePlanner()
        bad_chunk = np.array([DEFAULT_HOME_Q, DEFAULT_HOME_Q + np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0])])
        with self.assertRaises(InfrastructureError):
            validate_joint_chunk(bad_chunk, planner.limits)

        # Static AST audit blocks disallowed imports and oversized literal tables
        with self.assertRaises(ProgramError):
            audit_program_source("import os\nclass Policy:\n    pass\n")
        big_table = "T = [" + ", ".join(str(i) for i in range(30)) + "]\n"
        with self.assertRaises(ProgramError):
            audit_program_source(big_table)


if __name__ == "__main__":
    unittest.main()
