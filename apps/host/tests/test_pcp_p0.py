#!/usr/bin/env python3
"""Unit tests for Pixel Code Policy P0 generalizations:
  1. Per-marker action, yaw_deg (with 180 deg parallel-jaw symmetry), and close_width_mm
  2. Classical measure_object CV geometry (background diff, local contrast, arm mask, metric projection)
  3. Closed-loop summarize_effect & action-aware grasp/release pair selection
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

HOST_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = HOST_ROOT / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
SUBSTRATE_DIR = HOST_ROOT / "substrate"
for d in (str(APP_DIR), str(SUBSTRATE_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import oracle_vision  # noqa: E402
import planner_server  # noqa: E402
import capture_server  # noqa: E402
import workflow_service  # noqa: E402
import b601_ik  # noqa: E402

try:
    import plan_to_target  # noqa: E402
    HAS_PINOCCHIO = True
except ImportError:
    plan_to_target = None
    HAS_PINOCCHIO = False


def _synthetic_camera(width=640, height=480):
    """Top-down camera at base (0.35, 0.0, 0.80) looking straight down (-Z)."""
    fx = fy = 600.0
    K = np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    dist = np.zeros(5, dtype=float)
    # Camera +X -> base +Y (right), Camera +Y -> base +X (down in image),
    # Camera +Z -> base -Z (down toward worktop). det(R) = +1.
    R = np.array([
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=float)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = [0.35, 0.0, 0.80]
    return K, dist, T


class TestPerMarkerSchema(unittest.TestCase):
    def test_planner_compact_targets_accepts_p0_fields(self):
        targets, gripper = planner_server.compact_targets({
            "gripper": "alternate",
            "targets": [
                {"tip": [0.35, 0.0, 0.08], "action": "press", "yaw_deg": 45.0, "close_width_mm": 0.0},
                {"tip": [0.35, 0.1, 0.08], "action": "slide_to", "yaw_deg": 90.0, "yaw_symmetric": False},
            ],
        })
        self.assertEqual(gripper, "alternate")
        self.assertEqual(targets[0]["action"], "press")
        self.assertAlmostEqual(targets[0]["yaw_deg"], 45.0)
        self.assertAlmostEqual(targets[0]["close_width_mm"], 0.0)
        self.assertEqual(targets[1]["action"], "slide_to")
        self.assertFalse(targets[1]["yaw_symmetric"])

    def test_planner_compact_targets_rejects_bad_action(self):
        with self.assertRaises(planner_server.GatewayError):
            planner_server.compact_targets({
                "gripper": "alternate",
                "targets": [{"tip": [0.35, 0.0, 0.08], "action": "yeet"}],
            })

    def test_capture_compact_target_and_action_resolution(self):
        t = capture_server.compact_target(
            [0.35, 0.02, 0.06],
            {"action": "PRESS", "yaw_deg": -30, "close_width_mm": 12.5},
        )
        self.assertEqual(t["action"], "press")
        self.assertAlmostEqual(t["yaw_deg"], -30.0)
        self.assertAlmostEqual(t["close_width_mm"], 12.5)
        self.assertEqual(capture_server._resolved_marker_action({}, 1), "grasp")
        self.assertEqual(capture_server._resolved_marker_action({}, 2), "release")
        self.assertEqual(capture_server._resolved_marker_action({"action": "slide_to"}, 2), "slide_to")

    @unittest.skipUnless(HAS_PINOCCHIO, "pinocchio not installed in test env")
    def test_plan_to_target_helpers_and_press_slide_plans(self):
        # Symmetry wrapping: 190 deg near 20 deg -> 10 deg (mod 180)
        self.assertAlmostEqual(plan_to_target.wrap_yaw_near(190.0, 20.0, 180.0), 10.0, places=6)
        self.assertAlmostEqual(plan_to_target.wrap_yaw_near(-170.0, 20.0, 180.0), 10.0, places=6)
        self.assertAlmostEqual(plan_to_target.wrap_yaw_near(210.0, 20.0, 360.0), -150.0, places=6)

        self.assertEqual(plan_to_target.resolve_marker_action(None, 1), "grasp")
        self.assertEqual(plan_to_target.resolve_marker_action(None, 2), "release")
        self.assertEqual(plan_to_target.resolve_marker_action("press", 1), "press")
        with self.assertRaises(plan_to_target.PlanError):
            plan_to_target.resolve_marker_action("bad_action", 1)

        # Full press + slide_to plan via Pinocchio
        urdf = APP_DIR / "cad" / "ReBot_Arm_RS.urdf"
        if not urdf.is_file():
            self.skipTest("URDF missing")
        dump = {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, plan_to_target.MOTOR7_OPEN]}
        opts = plan_to_target.Options(
            tool_axis="x+", entry="vertical", hover=True, hover_m=0.0, tip_m=0.0,
            min_z=0.02, quiet=True, urdf=str(urdf), ik_pos_tol=0.01,
        )
        targets = [
            {"format": "rebot-target", "version": 1, "point_frame": "tip",
             "point": [0.32, 0.0, 0.06], "action": "press", "yaw_deg": 195.0, "close_width_mm": 0.0},
            {"format": "rebot-target", "version": 1, "point_frame": "tip",
             "point": [0.32, 0.06, 0.06], "action": "slide_to"},
        ]
        payload, summary = plan_to_target.plan_sequence(dump, targets, opts)
        prov = payload["capture"]
        self.assertEqual(prov["marker_actions"], ["press", "slide_to"])
        # 195 deg wrapped mod 180 near radial yaw (0 deg) -> 15 deg
        self.assertAlmostEqual(prov["marker_yaw_deg"][0], 15.0, places=2)
        # During the press bottom hold, gripper must ALREADY be closed (closed ABOVE target)
        t0 = prov["targets"][0]["hold_t_start"]
        t1 = prov["targets"][0]["hold_t_end"]
        hold_wps = [w for w in payload["waypoints"] if t0 - 1e-6 <= w["t"] <= t1 + 1e-6]
        self.assertTrue(len(hold_wps) >= 2)
        for wp in hold_wps:
            self.assertAlmostEqual(wp["q"][6], plan_to_target.MOTOR7_CLOSED, places=2)


class TestMeasureObject(unittest.TestCase):
    def test_elongated_bar_background_diff_and_local_contrast(self):
        K, dist, T = _synthetic_camera(640, 480)
        bg = np.full((480, 640, 3), (210, 210, 210), dtype=np.uint8)
        frame = bg.copy()
        # Draw a horizontal bar centered at (320, 240): 120 px wide (along +Y in base), 36 px tall (along -X in base)
        # At z=0.0, depth=0.80m, fx=600 -> 1 px = 0.80/600 = 1.333 mm
        # So 120 px ~= 160 mm long along base +Y (axis_yaw ~= 90 deg), 36 px ~= 48 mm wide along base X.
        cv2.rectangle(frame, (260, 222), (380, 258), (40, 60, 190), -1)

        # 1. Background-diff mode (grayscale witness reference)
        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        res_bg = oracle_vision.measure_object(
            frame, (315, 238), background=bg_gray, K=K, dist=dist, T_base_cam=T, plane_z=0.0,
        )
        self.assertTrue(res_bg["found"])
        self.assertEqual(res_bg["method"], "background_diff")
        self.assertAlmostEqual(res_bg["centroid_uv"][0], 320.0, delta=2.0)
        self.assertAlmostEqual(res_bg["centroid_uv"][1], 240.0, delta=2.0)
        # Lower third should be below centroid (larger v)
        self.assertGreater(res_bg["lower_third_uv"][1], res_bg["centroid_uv"][1] + 5.0)
        self.assertTrue(res_bg["elongated"])
        self.assertAlmostEqual(res_bg["major_length_mm"], 160.0, delta=8.0)
        self.assertAlmostEqual(res_bg["minor_width_mm"], 48.0, delta=6.0)
        # Long axis runs along base +/-Y -> +/-90 deg
        self.assertAlmostEqual(abs(res_bg["axis_yaw_deg"]), 90.0, delta=3.0)
        self.assertAlmostEqual(abs(res_bg["grasp_yaw_deg"]), 90.0, delta=3.0)
        self.assertFalse(res_bg["border_clipped"])
        self.assertFalse(res_bg["ambiguous"])
        self.assertAlmostEqual(res_bg["suggested_close_width_mm"], res_bg["minor_width_mm"] - 8.0, delta=1.5)

        # 2. Local Lab border-ring fallback (background=None)
        res_loc = oracle_vision.measure_object(
            frame, (315, 238), background=None, K=K, dist=dist, T_base_cam=T, plane_z=0.0,
        )
        self.assertTrue(res_loc["found"])
        self.assertEqual(res_loc["method"], "local_contrast")
        self.assertAlmostEqual(res_loc["major_length_mm"], 160.0, delta=8.0)
        self.assertAlmostEqual(res_loc["minor_width_mm"], 48.0, delta=6.0)

    def test_round_object_keeps_radial_yaw(self):
        K, dist, T = _synthetic_camera(640, 480)
        frame = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
        cv2.circle(frame, (360, 240), 22, (50, 150, 50), -1)
        res = oracle_vision.measure_object(
            frame, (358, 242), K=K, dist=dist, T_base_cam=T, plane_z=0.0,
        )
        self.assertTrue(res["found"])
        self.assertFalse(res["elongated"])
        self.assertAlmostEqual(res["grasp_yaw_deg"], res["radial_yaw_deg"], places=1)

    def test_arm_mask_excludes_robot_blob_and_flags_clipping_and_ambiguity(self):
        frame = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
        # Target object at (320, 240), plus fake arm blob right next to it at (280, 240)
        cv2.rectangle(frame, (305, 225), (335, 255), (30, 30, 200), -1)
        cv2.rectangle(frame, (250, 210), (295, 270), (20, 180, 20), -1)
        mask = np.full((480, 640), 255, dtype=np.uint8)
        mask[200:280, 240:300] = 0  # mask out arm blob
        res = oracle_vision.measure_object(frame, (320, 240), arm_mask=mask)
        self.assertTrue(res["found"])
        self.assertAlmostEqual(res["centroid_uv"][0], 320.0, delta=2.0)

        # Border-clipped object
        frame2 = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
        cv2.rectangle(frame2, (0, 210), (45, 260), (40, 40, 180), -1)
        res_clip = oracle_vision.measure_object(frame2, (20, 235))
        self.assertTrue(res_clip["found"])
        self.assertTrue(res_clip["border_clipped"])

        # Ambiguous twin blobs equidistant from seed
        frame3 = np.full((480, 640, 3), (220, 220, 220), dtype=np.uint8)
        cv2.rectangle(frame3, (280, 225), (305, 255), (40, 40, 180), -1)
        cv2.rectangle(frame3, (335, 225), (360, 255), (40, 40, 180), -1)
        res_amb = oracle_vision.measure_object(frame3, (320, 240))
        self.assertTrue(res_amb["found"])
        self.assertTrue(res_amb["ambiguous"])
        self.assertGreaterEqual(res_amb["ambiguity_ratio"], 0.65)

    def test_measure_object_http_endpoint_with_rotation(self):
        from unittest import mock

        frame = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
        cv2.rectangle(frame, (300, 220), (340, 260), (20, 20, 190), -1)
        ok, buf = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        app = {"rig": None, "witness": None, "camera": "", "plane_z": 0.0, "hover_m": 0.04}

        class _FakeReq:
            def __init__(self, payload):
                self.app = app
                self._payload = payload

            async def json(self):
                return self._payload

        async def _inline_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        def _drive(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            raise AssertionError("unexpected pending await in inline test")

        with mock.patch.object(capture_server.asyncio, "to_thread", side_effect=_inline_to_thread):
            resp0 = _drive(capture_server.handle_measure_object(_FakeReq({"u": 320, "v": 240, "frame_b64": b64, "turn": 0})))
            resp1 = _drive(capture_server.handle_measure_object(_FakeReq({"u": 320, "v": 240, "frame_b64": b64, "turn": 1})))
            resp3 = _drive(capture_server.handle_measure_object(_FakeReq({"u": 320, "v": 240, "frame_b64": b64, "turn": 3})))

        self.assertEqual(resp0.status, 200)
        self.assertEqual(resp1.status, 200)
        self.assertEqual(resp3.status, 200)
        r0 = json.loads(resp0.text)
        r1 = json.loads(resp1.text)
        r3 = json.loads(resp3.text)
        self.assertTrue(r0["found"])
        self.assertTrue(r1["found"])
        self.assertTrue(r3["found"])
        for res in (r0, r1, r3):
            self.assertAlmostEqual(res["centroid_uv"][0], 320.0, delta=2.0)
            self.assertAlmostEqual(res["centroid_uv"][1], 240.0, delta=2.0)

    def test_rotating_calipers_and_auto_orient_grasp_targets(self):
        import tempfile
        import types
        K, dist, T = _synthetic_camera(640, 480)
        bg = np.full((480, 640, 3), (210, 210, 210), dtype=np.uint8)
        frame = bg.copy()
        # Draw a rotated elongated bar (120x36 px = ~160x48 mm) oriented 30 deg from image X.
        box = cv2.boxPoints(((320.0, 240.0), (120.0, 36.0), 30.0))
        cv2.fillConvexPoly(frame, np.int32(np.round(box)), (35, 50, 195))

        bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        res = oracle_vision.measure_object(
            frame, (320, 240), background=bg_gray, K=K, dist=dist, T_base_cam=T, plane_z=0.0,
        )
        self.assertTrue(res["found"] and res["elongated"])
        self.assertAlmostEqual(res["major_length_mm"], 160.0, delta=8.0)
        self.assertAlmostEqual(res["minor_width_mm"], 48.0, delta=6.0)
        self.assertIn("minor_axis_yaw_deg", res)
        # In _synthetic_camera, image +X -> base +Y (+90 deg), image +Y -> base +X (0 deg).
        # A +30 deg rotation in image (+X toward +Y) maps to +60 deg in base XY.
        self.assertAlmostEqual(res["grasp_yaw_deg"], 60.0, delta=4.0)

        # Verify handle_measure_object loads Calib dataclass cleanly & auto-detects swapped turn!
        with tempfile.TemporaryDirectory() as td:
            cal_path = Path(td) / "cal.json"
            cal_path.write_text(json.dumps({
                "K": K.tolist(), "dist": dist.tolist(), "image_size": [640, 480],
            }), encoding="utf-8")
            rig = types.SimpleNamespace(T_base_cam=T.tolist())
            wit = types.SimpleNamespace(gray=bg_gray)
            app = {
                "rig": rig, "witness": wit, "plane_z": 0.0, "hover_m": 0.0,
                "camera": "synthetic://cam", "calib_file": str(cal_path),
                "calib": Path(td), "calib_dir": Path(td),
                "measured_turn": {"turns": 1},
            }
            # Rotate frame 90 CCW so 1 CW quarter-turn restores upright 640x480
            rot_frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            ok_enc, buf = cv2.imencode(".jpg", rot_frame)
            self.assertTrue(ok_enc)
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            # Seed (320, 240) in upright 640x480 maps to (240, 320) in 480x640 CCW frame
            class FakeReq:
                def __init__(self, body):
                    self.app = app
                    self._body = body
                async def json(self):
                    return self._body
            resp = asyncio.run(capture_server.handle_measure_object(
                FakeReq({"u": 240.0, "v": 320.0, "frame_b64": b64})
            ))
            self.assertEqual(resp.status, 200)
            meas_http = json.loads(resp.text)
            self.assertTrue(meas_http["found"] and meas_http["elongated"])
            self.assertAlmostEqual(meas_http["grasp_yaw_deg"], 60.0, delta=4.0)

            # Verify _auto_orient_grasp_targets populates yaw_deg for un-oriented grasp
            # while leaving an explicit caller yaw_deg untouched.
            saved_grab = capture_server._oracle_grab_frame
            try:
                capture_server._oracle_grab_frame = lambda _app: rot_frame
                pts = [
                    {"tip": [0.35, 0.0, 0.0]},
                    {"tip": [0.35, 0.0, 0.0], "action": "grasp", "yaw_deg": -25.0},
                    {"tip": [0.35, 0.15, 0.0], "action": "release"},
                ]
                applied = asyncio.run(capture_server._auto_orient_grasp_targets(app, pts, pts))
                self.assertEqual(len(applied), 1)
                self.assertEqual(applied[0]["marker"], 1)
                self.assertAlmostEqual(pts[0]["yaw_deg"], 60.0, delta=4.0)
                self.assertAlmostEqual(pts[1]["yaw_deg"], -25.0, places=3)
                self.assertNotIn("yaw_deg", pts[2])
            finally:
                capture_server._oracle_grab_frame = saved_grab

    def test_x_plus_marker_orientation_uses_pure_j6_wrist_roll(self):
        # Verify marker_orientation for x+ tilts in the radial plane first and rolls j6
        # around tool +X, matching b601_ik.forward with j5 = 0 at 80 deg pitch (e23598 M1).
        q_base = np.array([0.198, 2.229, 1.873, -1.04, 0.0, 0.0])
        R0 = b601_ik.forward(np.array([0.0, math.radians(25.0), math.radians(25.0), 0.0, 0.0, 0.0]))[:3, :3]
        radial = -11.365
        if HAS_PINOCCHIO:
            for yaw_delta in (-45.0, 0.0, 30.0, 90.0):
                R_tgt = plan_to_target.marker_orientation(R0, "x+", radial, radial + yaw_delta, -10.0)
                q_roll = q_base.copy()
                q_roll[5] = math.radians(yaw_delta)
                R_fk = b601_ik.forward(q_roll)[:3, :3]
                self.assertLess(float(np.max(np.abs(R_tgt - R_fk))), 0.01)

    def test_local_contrast_multimodal_surface_and_oblique_parallax(self):
        # 1) Two-tone desk mat (beige + dark-grey stripe) without a witness PNG:
        # K<=3 Lab border-ring model must isolate the red object cleanly without
        # absorbing the dark-grey stripe into a huge elongated component.
        K, dist, T = _synthetic_camera()
        frame = np.full((480, 640, 3), (185, 200, 215), dtype=np.uint8)  # warm beige
        frame[:, 240:380] = (55, 58, 62)  # dark-grey stripe under object
        cv2.rectangle(frame, (295, 215), (345, 265), (40, 45, 210), -1)  # compact red object
        res_stripe = oracle_vision.measure_object(
            frame, (320.0, 240.0), background=None, K=K, dist=dist, T_base_cam=T, plane_z=0.0,
        )
        self.assertTrue(res_stripe["found"])
        self.assertEqual(res_stripe["method"], "local_contrast")
        self.assertLess(res_stripe["bbox_uv"][2], 70)
        self.assertLess(res_stripe["bbox_uv"][3], 70)
        self.assertFalse(res_stripe["parallax_corrected"])

        # 2) Low oblique (~26 deg) camera viewing a tall 3D block (140mm wide x 40mm
        # deep x 150mm tall) whose front table-contact edge runs along +25 deg yaw.
        # Full-silhouette projection stretches along the view ray (-70 deg), so the
        # oblique parallax guard must fit the zero-parallax table-contact edge.
        cam_pos = np.array([0.08, 0.95, 0.54], dtype=float)
        target = np.array([0.44, -0.09, 0.0], dtype=float)
        z_cam = target - cam_pos
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        T_ob = np.eye(4, dtype=float)
        T_ob[:3, 0] = x_cam
        T_ob[:3, 1] = y_cam
        T_ob[:3, 2] = z_cam
        T_ob[:3, 3] = cam_pos
        K_ob = np.array([[900.0, 0.0, 540.0], [0.0, 900.0, 960.0], [0.0, 0.0, 1.0]], dtype=float)
        dist_ob = np.zeros(5, dtype=float)

        yaw_true = math.radians(25.0)
        u_dir = np.array([math.cos(yaw_true), math.sin(yaw_true), 0.0])
        v_dir = np.array([-math.sin(yaw_true), math.cos(yaw_true), 0.0])
        corners_3d = []
        for s_u in (-0.070, 0.070):
            for s_v in (-0.020, 0.020):
                for z_h in (0.0, 0.150):
                    corners_3d.append(target + s_u * u_dir + s_v * v_dir + np.array([0.0, 0.0, z_h]))
        pts_uv = np.array([
            oracle_vision._project_point(p, K_ob, dist_ob, T_ob) for p in corners_3d
        ], dtype=np.float32)
        hull_uv = cv2.convexHull(pts_uv.reshape(-1, 1, 2)).astype(np.int32)
        ob_frame = np.full((1920, 1080, 3), (185, 200, 215), dtype=np.uint8)
        cv2.fillConvexPoly(ob_frame, hull_uv, (40, 45, 210))
        seed_uv = oracle_vision._project_point(target, K_ob, dist_ob, T_ob)

        res_ob = oracle_vision.measure_object(
            ob_frame, seed_uv, background=None, K=K_ob, dist=dist_ob,
            T_base_cam=T_ob, plane_z=0.0, search_radius_px=200,
        )
        self.assertTrue(res_ob["found"])
        self.assertTrue(res_ob["parallax_corrected"])
        self.assertLess(res_ob["camera_elevation_deg"], 35.0)
        self.assertAlmostEqual(res_ob["grasp_yaw_deg"], 25.0, delta=6.0)
        self.assertIsNone(res_ob["minor_width_mm"])
        self.assertIsNone(res_ob["suggested_close_width_mm"])
        self.assertFalse(res_ob["exceeds_jaw_max"])


class TestClosedLoopEffect(unittest.TestCase):
    def test_summarize_effect_states(self):
        self.assertEqual(oracle_vision.summarize_effect(None)["status"], "unknown")
        s1 = oracle_vision.summarize_effect({"grasped": True, "place_arrived": True, "confidence": "high"})
        self.assertEqual(s1["status"], "supported")
        self.assertTrue(s1["pick_departed"])
        self.assertTrue(s1["place_arrived"])
        self.assertEqual(s1["reason"], "verified_pick_and_place")

        s2 = oracle_vision.summarize_effect({"grasped": False, "confidence": "high"})
        self.assertEqual(s2["status"], "contradicted")
        self.assertFalse(s2["pick_departed"])
        self.assertEqual(s2["reason"], "object_still_at_pick")

        s3 = oracle_vision.summarize_effect({
            "grasped": False, "pick_departed": True, "place_arrived": False,
            "confidence": "high", "reason": "object_missing_at_place",
        })
        self.assertEqual(s3["status"], "contradicted")
        self.assertTrue(s3["pick_departed"])
        self.assertFalse(s3["place_arrived"])
        self.assertEqual(s3["reason"], "object_missing_at_place")

        s4 = oracle_vision.summarize_effect({"grasped": None, "confidence": "low", "reason": "pick_zone_occluded"})
        self.assertEqual(s4["status"], "unknown")
        self.assertIsNone(s4["pick_departed"])

    def test_action_aware_grasp_release_pair_selection(self):
        # Press-only sequence has no grasp/release pair
        p, r = workflow_service._first_grasp_release_pair([
            {"point": [0.3, 0.0, 0.05], "action": "press"},
            {"point": [0.3, 0.1, 0.05], "action": "hover"},
        ])
        self.assertIsNone(p)
        self.assertIsNone(r)

        # Default legacy sequence (no action field) -> odd=grasp, even=release
        p, r = workflow_service._first_grasp_release_pair([
            {"point": [0.3, 0.0, 0.05]},
            {"point": [0.3, 0.1, 0.05]},
        ])
        self.assertEqual(p["point"], [0.3, 0.0, 0.05])
        self.assertEqual(r["point"], [0.3, 0.1, 0.05])

        # Hover then grasp then release -> skips hover, pairs grasp with release
        p, r = workflow_service._first_grasp_release_pair([
            {"point": [0.25, 0.0, 0.10], "action": "hover"},
            {"point": [0.30, 0.0, 0.05], "action": "grasp"},
            {"point": [0.35, 0.1, 0.05], "action": "release"},
        ])
        self.assertEqual(p["point"], [0.30, 0.0, 0.05])
        self.assertEqual(r["point"], [0.35, 0.1, 0.05])


if __name__ == "__main__":
    unittest.main()
