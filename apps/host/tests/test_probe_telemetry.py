#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for generalized probe telemetry, object priors, and routing manifest."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HOST_DIR = Path(__file__).resolve().parents[1]
APP_DIR = HOST_DIR / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
WEB_DIR = HOST_DIR / "web"
sys.path.insert(0, str(APP_DIR))

import b601_ik  # noqa: E402
import object_priors  # noqa: E402
import probe_telemetry  # noqa: E402
import runtime_tools  # noqa: E402


def _ik_q(xyz: tuple[float, float, float], j6: float = 0.0) -> list[float]:
    R = np.diag([1.0, -1.0, -1.0])
    target = b601_ik.pose(np.array(xyz, dtype=float), R)
    seed = np.array([0.0, 0.4, 0.8, 0.3, 0.2, 0.0], dtype=float)
    res = b601_ik.ik(target, seed)
    q = res[0] if isinstance(res, tuple) else res
    assert q is not None, f"IK failed for {xyz}"
    out = [float(v) for v in q[:6]]
    out[5] = float(j6)
    return out


def _make_sample(
    t: float,
    q: list[float],
    tau: list[float] | None = None,
    meas_offset: list[float] | None = None,
) -> dict:
    meas = list(q)
    if meas_offset:
        for i, dv in enumerate(meas_offset):
            meas[i] += float(dv)
    s = {"t": round(float(t), 3), "cmd": list(q), "meas": meas}
    if tau is not None:
        s["tau"] = [float(v) for v in tau]
    return s


def _interp_segment(q0: list[float], q1: list[float], t0: float, t1: float, steps: int) -> list[dict]:
    out = []
    for k in range(steps):
        alpha = float(k) / float(max(1, steps - 1))
        t = t0 + alpha * (t1 - t0)
        q = [q0[i] + alpha * (q1[i] - q0[i]) for i in range(7)]
        out.append({"t": round(t, 3), "q": q, "tau": [0.0] * 7})
    return out


class TestGeneralizedProbeTelemetry(unittest.TestCase):
    def _build_twist_traj(self, *, probe_lift_mm: float = 12.0, twist_deg: float = 90.0) -> dict:
        q_open = _ik_q((0.26, 0.0, 0.14), j6=0.0) + [2.5]
        q_close = _ik_q((0.26, 0.0, 0.14), j6=0.0) + [0.6]
        q_tw = _ik_q((0.26, 0.0, 0.14), j6=math.radians(twist_deg)) + [0.6]
        wps = []
        wps.extend(_interp_segment(q_open, q_close, 0.0, 0.5, 5))
        wps.extend(_interp_segment(q_close, q_close, 0.6, 1.0, 4))
        wps.extend(_interp_segment(q_close, q_tw, 1.1, 2.0, 8))
        if probe_lift_mm > 0.0:
            q_lift = _ik_q((0.26, 0.0, 0.14 + probe_lift_mm * 0.001), j6=math.radians(twist_deg)) + [0.6]
            wps.extend(_interp_segment(q_tw, q_lift, 2.1, 3.0, 8))
            wps.extend(_interp_segment(q_lift, q_lift, 3.1, 3.5, 4))
            q_rel = list(q_lift[:6]) + [2.5]
            wps.extend(_interp_segment(q_lift, q_rel, 3.6, 4.1, 4))
        else:
            q_rel = list(q_tw[:6]) + [2.5]
            wps.extend(_interp_segment(q_tw, q_rel, 2.1, 2.6, 4))
        return {
            "waypoints": wps,
            "capture": {
                "targets": [{"action": "twist", "hold_t_start": 0.6, "hold_t_end": wps[-1]["t"]}],
                "marker_actions": ["twist"],
            },
        }

    def _build_press_traj(self) -> dict:
        q_above = _ik_q((0.28, 0.0, 0.18)) + [0.05]
        q_bot = _ik_q((0.28, 0.0, 0.14)) + [0.05]
        wps = []
        wps.extend(_interp_segment(q_above, q_above, 0.0, 0.4, 4))
        wps.extend(_interp_segment(q_above, q_bot, 0.5, 1.5, 8))
        wps.extend(_interp_segment(q_bot, q_bot, 1.6, 2.2, 5))
        wps.extend(_interp_segment(q_bot, q_above, 2.3, 3.1, 6))
        return {
            "waypoints": wps,
            "capture": {
                "targets": [{"action": "press", "hold_t_start": 1.6, "hold_t_end": 2.2}],
                "marker_actions": ["press"],
            },
        }

    def _build_slide_traj(self) -> dict:
        q_a = _ik_q((0.25, -0.04, 0.14)) + [0.5]
        q_b = _ik_q((0.25, 0.05, 0.14)) + [0.5]
        wps = []
        wps.extend(_interp_segment(q_a, q_a, 0.0, 0.4, 4))
        wps.extend(_interp_segment(q_a, q_b, 0.5, 2.0, 10))
        wps.extend(_interp_segment(q_b, q_b, 2.1, 2.5, 4))
        return {
            "waypoints": wps,
            "capture": {
                "targets": [
                    {"action": "grasp", "hold_t_start": 0.0, "hold_t_end": 0.4},
                    {"action": "slide_to", "hold_t_start": 2.0, "hold_t_end": 2.5},
                ],
                "marker_actions": ["grasp", "slide_to"],
            },
        }

    def _build_grasp_lift_traj(self) -> dict:
        q_open = _ik_q((0.26, 0.0, 0.12)) + [2.5]
        q_closed = _ik_q((0.26, 0.0, 0.12)) + [0.6]
        q_high = _ik_q((0.26, 0.0, 0.20)) + [0.6]
        wps = []
        wps.extend(_interp_segment(q_open, q_closed, 0.0, 0.5, 4))
        wps.extend(_interp_segment(q_closed, q_closed, 0.6, 1.1, 5))
        wps.extend(_interp_segment(q_closed, q_high, 1.2, 2.2, 8))
        wps.extend(_interp_segment(q_high, q_high, 2.3, 2.9, 5))
        return {
            "waypoints": wps,
            "capture": {
                "targets": [{"action": "grasp", "hold_t_start": 0.6, "hold_t_end": 1.1}],
                "marker_actions": ["grasp"],
            },
        }

    def test_twist_detachment_closure_hints(self):
        traj = self._build_twist_traj(probe_lift_mm=12.0, twist_deg=20.0)
        plan = probe_telemetry.detect_probe_plan(traj)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["probe_kind"], "twist_detachment")
        self.assertTrue(plan["monitor_partner"])

        # Snap/loose lid: low twist torque + clean lift + cap held
        samples_snap = [
            _make_sample(wp["t"], wp["q"], tau=[0.0, 0.1, 0.1, 0.05, 0.05, 0.05, -0.9])
            for wp in traj["waypoints"]
        ]
        res_snap = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_snap})
        self.assertEqual(res_snap["probe_kind"], "twist_detachment")
        self.assertTrue(res_snap["detached"])
        self.assertEqual(res_snap["closure_hint"], "snap_or_loose")

        # Threaded screw cap: normal twist torque + resisted lift
        samples_screw = []
        for wp in traj["waypoints"]:
            lift_tau = 2.0 if wp["t"] >= 2.1 else 0.1
            tq6 = 0.55 if 1.1 <= wp["t"] <= 2.0 else 0.05
            samples_screw.append(_make_sample(wp["t"], wp["q"], tau=[0.0, lift_tau, 0.1, 0.05, 0.05, tq6, -0.9]))
        res_screw = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_screw})
        self.assertFalse(res_screw["detached"])
        self.assertEqual(res_screw["verdict"], "still_threaded_resistance")
        self.assertEqual(res_screw["closure_hint"], "screw")

    def test_twist_resistance_knob_and_endstop(self):
        traj = self._build_twist_traj(probe_lift_mm=0.0, twist_deg=90.0)
        plan = probe_telemetry.detect_probe_plan(traj)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["probe_kind"], "twist_resistance")
        self.assertFalse(plan["monitor_partner"])

        # Turning normal
        samples_ok = [
            _make_sample(wp["t"], wp["q"], tau=[0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -1.0])
            for wp in traj["waypoints"]
        ]
        res_ok = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_ok})
        self.assertEqual(res_ok["verdict"], "turning_normal")
        self.assertTrue(res_ok["jaw_held"])

        # Jammed / endstop
        samples_jam = [
            _make_sample(
                wp["t"], wp["q"],
                tau=[0.0, 0.0, 0.0, 0.0, 0.0, 2.3 if 1.1 <= wp["t"] <= 2.0 else 0.1, -1.0],
                meas_offset=[0.0, 0.0, 0.0, 0.0, 0.0, 0.12 if 1.1 <= wp["t"] <= 2.0 else 0.0, 0.0],
            )
            for wp in traj["waypoints"]
        ]
        res_jam = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_jam})
        self.assertEqual(res_jam["verdict"], "high_torque_or_endstop")

    def test_press_contact_click_firm_and_no_contact(self):
        traj = self._build_press_traj()
        plan = probe_telemetry.detect_probe_plan(traj)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["probe_kind"], "press_contact")

        # Air press (no contact)
        samples_air = [_make_sample(wp["t"], wp["q"], tau=[0.0, 0.05, 0.05, 0.02, 0.02, 0.0, 0.0]) for wp in traj["waypoints"]]
        res_air = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_air})
        self.assertFalse(res_air["contact_detected"])
        self.assertEqual(res_air["verdict"], "no_contact")

        # Tactile button click: peak during descent, drops at bottom detent hold
        samples_click = []
        for wp in traj["waypoints"]:
            if 0.5 <= wp["t"] < 1.6:
                tau = [0.0, 1.10, 0.2, 0.05, 0.05, 0.0, 0.0]
            elif 1.6 <= wp["t"] <= 2.2:
                tau = [0.0, 0.45, 0.1, 0.05, 0.05, 0.0, 0.0]
            else:
                tau = [0.0, 0.05, 0.05, 0.02, 0.02, 0.0, 0.0]
            samples_click.append(_make_sample(wp["t"], wp["q"], tau=tau))
        res_click = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_click})
        self.assertTrue(res_click["contact_detected"])
        self.assertEqual(res_click["verdict"], "actuated_click")
        self.assertGreaterEqual(res_click["click_drop_nm"], 0.5)

        # Fail-closed when telemetry missing
        res_missing = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": []})
        self.assertFalse(res_missing["contact_detected"])
        self.assertEqual(res_missing["verdict"], "inconclusive_no_telemetry")

    def test_slide_friction_smooth_and_snagged(self):
        traj = self._build_slide_traj()
        plan = probe_telemetry.detect_probe_plan(traj)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["probe_kind"], "slide_friction")

        samples_smooth = [_make_sample(wp["t"], wp["q"], tau=[0.2, 0.15, 0.1, 0.05, 0.05, 0.0, -0.8]) for wp in traj["waypoints"]]
        res_smooth = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_smooth})
        self.assertEqual(res_smooth["verdict"], "smooth_slide")

        samples_snag = [
            _make_sample(
                wp["t"], wp["q"],
                tau=[2.1 if 0.5 <= wp["t"] <= 2.0 else 0.1, 0.1, 0.1, 0.05, 0.05, 0.0, -0.8],
                meas_offset=[0.09 if 0.5 <= wp["t"] <= 2.0 else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
            for wp in traj["waypoints"]
        ]
        res_snag = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_snag})
        self.assertEqual(res_snag["verdict"], "snagged_or_blocked")

    def test_grasp_lift_clean_heavy_stuck_and_fail_closed(self):
        traj = self._build_grasp_lift_traj()
        plan = probe_telemetry.detect_probe_plan(traj)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["probe_kind"], "grasp_lift")
        self.assertTrue(plan["monitor_partner"])

        # Light clean lift
        samples_clean = [_make_sample(wp["t"], wp["q"], tau=[0.0, 0.25 if wp["t"] >= 1.2 else 0.05, 0.1, 0.05, 0.05, 0.0, -1.0]) for wp in traj["waypoints"]]
        res_clean = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_clean})
        self.assertEqual(res_clean["verdict"], "lifted_clean")
        self.assertEqual(res_clean["estimated_payload_class"], "light")
        self.assertTrue(res_clean["object_held_in_lift"])

        # Stuck / resisted with SO-101 partner load spike
        res_partner = probe_telemetry.evaluate_trajectory_probe(
            traj,
            {"samples": samples_clean},
            so101_baseline_loads=[5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            so101_probe_samples=[{"t": 1.6, "load_pct": [5.0, 22.0, 5.0, 5.0, 5.0, 5.0]}],
        )
        self.assertEqual(res_partner["verdict"], "resisted_or_stuck")
        self.assertGreater(res_partner["so101_load_delta_pct"], 10.0)

        # Fail-closed when tau omitted
        samples_no_tau = [_make_sample(wp["t"], wp["q"], tau=None) for wp in traj["waypoints"]]
        res_no_tau = probe_telemetry.evaluate_trajectory_probe(traj, {"samples": samples_no_tau})
        self.assertFalse(res_no_tau["object_held_in_lift"])
        self.assertEqual(res_no_tau["verdict"], "inconclusive_missing_samples")

    def test_object_priors_closure_and_payload_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = object_priors.ObjectPriorStore(Path(tmp) / "priors.json")
            saved = store.upsert({
                "object_key": "white-jar-40mm",
                "cap_diameter_mm": 40.0,
                "closure_type": "snap",
                "payload_class": "light",
                "recommended_force_profile": "gentle",
            })
            self.assertEqual(saved["closure_type"], "snap")
            self.assertEqual(saved["payload_class"], "light")
            found = store.lookup(object_key="white-jar-40mm")
            self.assertIsNotNone(found)
            self.assertEqual(found["closure_type"], "snap")
            self.assertEqual(found["payload_class"], "light")
            with self.assertRaises(ValueError):
                store.upsert({"object_key": "bad", "closure_type": "welded"})

    def test_runtime_manifest_and_live_html_parity(self):
        manifest = runtime_tools.runtime_tools_manifest()
        self.assertGreaterEqual(len(manifest["probe_routing_table"]), 7)
        kinds = {row["probe_kind"] for row in manifest["probe_routing_table"]}
        self.assertTrue({"grasp_lift", "twist_detachment", "twist_resistance", "press_contact", "slide_friction"}.issubset(kinds))

        save_schema = next(t for t in manifest["live_tools"] if t["function"]["name"] == "save_object_prior")
        props = save_schema["function"]["parameters"]["properties"]
        self.assertIn("closure_type", props)
        self.assertIn("payload_class", props)

        live_text = (WEB_DIR / "live.html").read_text(encoding="utf-8")
        self.assertIn("twist_open_width_mm?, twist_rewind_lift_mm?, twist_probe_lift_mm?", live_text)
        self.assertIn("closure_type:", live_text)
        self.assertIn("payload_class:", live_text)

    def test_nan_telemetry_fails_closed_across_all_probes(self):
        import json as _json

        # 1. twist_detachment with NaN tau during probe lift MUST NOT report detached=True
        tw_traj = self._build_twist_traj(probe_lift_mm=12.0, twist_deg=20.0)
        tw_samples = [
            _make_sample(wp["t"], wp["q"], tau=[0.0, float("nan") if wp["t"] >= 1.5 else 0.1, 0.1, 0.1, 0.1, 0.05, -1.5])
            for wp in tw_traj["waypoints"]
        ]
        res_tw = probe_telemetry.evaluate_trajectory_probe(tw_traj, {"samples": tw_samples})
        self.assertFalse(res_tw["detached"])
        self.assertEqual(res_tw["verdict"], "inconclusive_nonfinite_telemetry")
        _json.dumps(res_tw, allow_nan=False)

        # 2. press_contact with NaN tau fails closed
        pr_traj = self._build_press_traj()
        pr_samples = [
            _make_sample(wp["t"], wp["q"], tau=[0.0, float("nan") if wp["t"] >= 1.0 else 0.1, 0.1, 0.1, 0.1, 0.0, -1.0])
            for wp in pr_traj["waypoints"]
        ]
        res_pr = probe_telemetry.evaluate_trajectory_probe(pr_traj, {"samples": pr_samples})
        self.assertFalse(res_pr["contact_detected"])
        self.assertEqual(res_pr["verdict"], "inconclusive_nonfinite_telemetry")
        _json.dumps(res_pr, allow_nan=False)

        # 3. grasp_lift with NaN tau fails closed
        gr_traj = self._build_grasp_lift_traj()
        gr_samples = [
            _make_sample(wp["t"], wp["q"], tau=[0.0, float("nan") if wp["t"] >= 1.2 else 0.1, 0.1, 0.1, 0.1, 0.0, -1.2])
            for wp in gr_traj["waypoints"]
        ]
        res_gr = probe_telemetry.evaluate_trajectory_probe(gr_traj, {"samples": gr_samples})
        self.assertFalse(res_gr["object_held_in_lift"])
        self.assertEqual(res_gr["verdict"], "inconclusive_nonfinite_telemetry")
        _json.dumps(res_gr, allow_nan=False)

    def test_so101_load_window_immune_to_wall_clock_skew(self):
        traj = self._build_grasp_lift_traj()
        samples_clean = [
            _make_sample(wp["t"], wp["q"], tau=[0.0, 0.25 if wp["t"] >= 1.2 else 0.05, 0.1, 0.05, 0.05, 0.0, -1.0])
            for wp in traj["waypoints"]
        ]
        # Pi started_at_ms skewed +5.0 s ahead of host wall_ms: local monotonic snap['t']
        # must still match the lift window and detect partner resistance.
        res = probe_telemetry.evaluate_trajectory_probe(
            traj,
            {"samples": samples_clean, "started_at_ms": 1_700_000_005_000},
            so101_baseline_loads=[5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            so101_probe_samples=[{
                "t": 1.6,
                "wall_ms": 1_700_000_001_600,
                "load_pct": [5.0, 22.0, 5.0, 5.0, 5.0, 5.0],
            }],
        )
        self.assertEqual(res["verdict"], "resisted_or_stuck")
        self.assertGreater(res["so101_load_delta_pct"], 10.0)


if __name__ == "__main__":
    unittest.main()
