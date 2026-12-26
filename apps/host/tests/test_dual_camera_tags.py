"""Unit tests for multi-tag base markers (single flat + dual vertical) and dual cameras."""

from __future__ import annotations

import base64
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

HOST_DIR = Path(__file__).resolve().parents[1]
APP_DIR = HOST_DIR / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import auto_calibrate  # noqa: E402
import base_marker  # noqa: E402
import calib as calib_mod  # noqa: E402
import capture_server  # noqa: E402


def _make_camera_pose(cam_pos, look_at, up=(0.0, 0.0, 1.0)):
    """Build T_base_cam (4x4) with OpenCV camera axes (+x right, +y down, +z forward)."""
    pos = np.asarray(cam_pos, dtype=float)
    target = np.asarray(look_at, dtype=float)
    up_v = np.asarray(up, dtype=float)
    z_cam = target - pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, up_v)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= np.linalg.norm(y_cam)
    T = np.eye(4, dtype=float)
    T[:3, 0] = x_cam
    T[:3, 1] = y_cam
    T[:3, 2] = z_cam
    T[:3, 3] = pos
    return T


def _render_markers(T_base_cam, K, img_size, markers):
    """Synthetically render one or more configured ArUco tags onto a clean gray bench."""
    w, h = img_size
    canvas = np.full((h, w, 3), 185, dtype=np.uint8)
    T_cam_base = np.linalg.inv(T_base_cam)
    R = T_cam_base[:3, :3]
    t = T_cam_base[:3, 3]
    rvec, _ = cv2.Rodrigues(R)
    dist = np.zeros(5, dtype=float)

    for m in markers:
        size_m = float(m.get("size_m", base_marker.SIZE_M))
        quiet_m = 0.25 * size_m
        total_m = size_m + 2.0 * quiet_m
        marker_id = int(m.get("id", 0))
        mode = str(m.get("mode", "vertical"))
        T_bm = base_marker.base_from_marker(m["at"], float(m.get("yaw", 0.0)), mode=mode)

        # Only render front-facing tags (normal points toward camera)
        normal_cam = R @ T_bm[:3, 2]
        center_cam = R @ T_bm[:3, 3] + t
        if float(np.dot(normal_cam, -center_cam)) <= 0.0:
            continue

        # Build white-bordered tag texture matching marker_bitmap orientation:
        # top-left=(-h,+h), top-right=(+h,+h), bottom-right=(+h,-h), bottom-left=(-h,-h)
        bmp = base_marker.marker_bitmap(size_m=size_m, pixels_per_m=5000.0, marker_id=marker_id)
        tag_px = int(bmp.shape[0])
        q_px = int(round(tag_px * 0.25))
        patch = np.full((tag_px + 2 * q_px, tag_px + 2 * q_px), 255, dtype=np.uint8)
        patch[q_px:q_px + tag_px, q_px:q_px + tag_px] = bmp
        patch_bgr = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)

        half = total_m / 2.0
        local_quad = np.array([
            [-half, +half, 0.0],
            [+half, +half, 0.0],
            [+half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=float)
        world_quad = (T_bm[:3, :3] @ local_quad.T).T + T_bm[:3, 3]
        proj, _ = cv2.projectPoints(world_quad, rvec, t, K, dist)
        dst_pts = proj.reshape(4, 2).astype(np.float32)
        src_pts = np.array([
            [-0.5, -0.5],
            [patch.shape[1] - 0.5, -0.5],
            [patch.shape[1] - 0.5, patch.shape[0] - 0.5],
            [-0.5, patch.shape[0] - 0.5],
        ], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(patch_bgr, H, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(
            np.full((patch.shape[0], patch.shape[1]), 255, dtype=np.uint8),
            H, (w, h), flags=cv2.INTER_NEAREST)
        canvas[mask > 0] = warped[mask > 0]
    return canvas


def _pose_errors(T_est, T_true):
    pos_err_mm = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])) * 1000.0
    dR = T_est[:3, :3].T @ T_true[:3, :3]
    cos_a = max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) * 0.5))
    rot_err_deg = math.degrees(math.acos(cos_a))
    return pos_err_mm, rot_err_deg


def _run_coro(coro):
    """Drive a coroutine inline without asyncio.run (sandbox blocks ProactorEventLoop socketpair)."""
    try:
        while True:
            coro.send(None)
    except StopIteration as done:
        return done.value


class BaseMarkerMultiTagTests(unittest.TestCase):
    def setUp(self):
        self.img_size = (1280, 720)
        self.K = np.array([
            [980.0, 0.0, 640.0],
            [0.0, 980.0, 360.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)
        self.dist = np.zeros(5, dtype=float)

    def test_parse_specs_presets_and_variants(self):
        flat = base_marker.parse_specs("flat")
        self.assertEqual(len(flat), 1)
        self.assertEqual(flat[0]["id"], 0)
        self.assertEqual(flat[0]["mode"], "flat")

        dual = base_marker.parse_specs("dual-vertical")
        self.assertEqual(len(dual), 2)
        self.assertEqual([m["id"] for m in dual], [0, 1])
        self.assertEqual([m["mode"] for m in dual], ["vertical", "vertical"])
        self.assertAlmostEqual(dual[0]["at"][1], +0.047)
        self.assertAlmostEqual(dual[1]["at"][1], -0.047)

        legacy = base_marker.parse_specs("0,0.047,0.043,90")
        self.assertEqual(len(legacy), 1)
        self.assertIsNone(legacy[0]["id"])
        self.assertEqual(legacy[0]["mode"], "vertical")

        legacy_semi = base_marker.parse_specs("0;0.047;0.043;90")
        self.assertEqual(len(legacy_semi), 1)
        self.assertAlmostEqual(math.degrees(legacy_semi[0]["yaw"]), 90.0)

        custom_semi = base_marker.parse_specs("0,0,0,0,0,flat; 0,-0.05,0.04,-90,1,vertical")
        self.assertEqual(len(custom_semi), 2)
        self.assertEqual(custom_semi[0]["mode"], "flat")
        self.assertEqual(custom_semi[1]["mode"], "vertical")
        self.assertEqual(custom_semi[1]["id"], 1)

        as_json = base_marker.parse_specs(json.dumps([
            {"id": 0, "at": [0, 0.047, 0.043], "yaw_deg": 90, "mode": "vertical"},
            {"id": 2, "at": [0, 0, 0], "yaw_deg": 0, "mode": "flat"},
        ]))
        self.assertEqual(len(as_json), 2)
        self.assertEqual(as_json[1]["id"], 2)
        self.assertEqual(as_json[1]["mode"], "flat")

    def test_solve_single_flat_face_up_tag(self):
        markers = base_marker.parse_specs("flat")
        T_true = _make_camera_pose([0.24, 0.28, 0.42], [0.0, 0.0, 0.0])
        img = _render_markers(T_true, self.K, self.img_size, markers)
        T_est, ev = base_marker.camera_solve_markers(img, self.K, self.dist, markers)
        pos_mm, rot_deg = _pose_errors(T_est, T_true)
        self.assertEqual(ev["ids"], [0])
        self.assertEqual(ev["mode"], "flat")
        self.assertLess(pos_mm, 3.0)
        self.assertLess(rot_deg, 0.6)

    def test_solve_dual_vertical_cam1_and_opposite_cam2(self):
        markers = base_marker.parse_specs("dual-vertical")
        # Cam 1 on +y side sees tag id=0
        T1_true = _make_camera_pose([0.12, 0.45, 0.26], [0.0, 0.047, 0.043])
        img1 = _render_markers(T1_true, self.K, self.img_size, markers)
        T1_est, ev1 = base_marker.camera_solve_markers(img1, self.K, self.dist, markers)
        pos1_mm, rot1_deg = _pose_errors(T1_est, T1_true)
        self.assertEqual(ev1["ids"], [0])
        self.assertLess(pos1_mm, 4.5)
        self.assertLess(rot1_deg, 0.8)

        # Cam 2 on opposite -y side sees tag id=1
        T2_true = _make_camera_pose([0.14, -0.46, 0.28], [0.0, -0.047, 0.043])
        img2 = _render_markers(T2_true, self.K, self.img_size, markers)
        T2_est, ev2 = base_marker.camera_solve_markers(img2, self.K, self.dist, markers)
        pos2_mm, rot2_deg = _pose_errors(T2_est, T2_true)
        self.assertEqual(ev2["ids"], [1])
        self.assertLess(pos2_mm, 4.5)
        self.assertLess(rot2_deg, 0.8)

    def test_solve_joint_multi_tag_pnp_when_two_tags_visible(self):
        # Two angled vertical tags (e.g. +45 deg and -45 deg faces) both visible from +x camera
        markers = base_marker.parse_specs(
            "0.04,0.035,0.045,45,0,vertical; 0.04,-0.035,0.045,-45,1,vertical"
        )
        T_true = _make_camera_pose([0.46, 0.02, 0.25], [0.04, 0.0, 0.045])
        img = _render_markers(T_true, self.K, self.img_size, markers)
        T_est, ev = base_marker.camera_solve_markers(img, self.K, self.dist, markers)
        pos_mm, rot_deg = _pose_errors(T_est, T_true)
        self.assertTrue(ev["multi_tag"])
        self.assertEqual(sorted(ev["ids"]), [0, 1])
        self.assertLess(pos_mm, 3.0)
        self.assertLess(rot_deg, 0.6)


class DualCameraServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.calib_dir = root / "calib"
        self.captures_dir = root / "captures"
        self.calib_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)

        self.img_size = (1280, 720)
        self.K = np.array([
            [980.0, 0.0, 640.0],
            [0.0, 980.0, 360.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)
        self.calib_path = self.calib_dir / "phone.json"
        self.calib_path.write_text(json.dumps({
            "image_size": list(self.img_size),
            "K": self.K.tolist(),
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
            "rms": 0.25,
            "fingerprint": "test-calib-fp",
        }), encoding="utf-8")

        args = SimpleNamespace(
            captures=str(self.captures_dir),
            max_mb=25,
            token="",
            cert="",
            key="",
            mediamtx="http://127.0.0.1:8889",
            whip_path="phone",
            whip_path_2="phone2",
            no_whip=False,
            planner="http://127.0.0.1:8000",
            planner_token="",
            execute=False,
            calib_dir=str(self.calib_dir),
            calib=str(self.calib_path),
            calib_2="",
            extrinsics="",
            witness_max_px=2.0,
            camera="rtsp://mediamtx:8554/phone",
            camera_2="rtsp://mediamtx:8554/phone2",
            camera_mode="",
            camera2_mode="",
            marker_at="dual-vertical",
            marker_size=0.04,
            hover_m=0.04,
            vertical_hover_m=0.0,
            tip_mm=35.0,
            plane_z=0.0,
            tool_axis="current",
            yaw=0.0,
            llm_url="",
            llm_model="",
            llm_token="",
            llm_temperature=0.2,
            llm_max_tokens=1024,
            llm_context_tokens=0,
            llm_timeout=60,
            no_trace=True,
            pg_dsn="",
        )
        self.app = capture_server.build_app(args)

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_request(self, body=None, query=None, path="/"):
        req = SimpleNamespace(
            app=self.app,
            query=query or {},
            path=path,
            headers={},
            match_info={},
        )
        async def _json():
            return body if body is not None else {}
        req.json = _json
        return req

    def test_health_reach_orientation_and_cam2_rig_fit(self):
        async def _sync_to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with mock.patch.object(capture_server.asyncio, "to_thread", side_effect=_sync_to_thread), \
                mock.patch.object(capture_server, "measure_stream_turn", return_value=None):
            # 1. /health reports dual cameras and 2 base markers
            resp_h = _run_coro(capture_server.handle_health(self._fake_request(path="/health")))
            health = json.loads(resp_h.text)
            self.assertTrue(health["ok"])
            self.assertEqual(health["markers_count"], 2)
            self.assertIn("phone2/whep", health["whep2"])
            self.assertEqual(health["cameras"]["cam1"]["mode"], "handheld")
            self.assertEqual(health["cameras"]["cam2"]["mode"], "handheld")

            # 2. /orientation updates cam2 independently of cam1
            resp_o = _run_coro(capture_server.handle_orientation(
                self._fake_request(body={"camera": "cam2", "angle": 90, "size": [1280, 720]},
                                   path="/orientation")))
            orient = json.loads(resp_o.text)
            self.assertEqual(orient["camera"], "cam2")
            self.assertIsNone(self.app["stream_orientation"])
            self.assertEqual(self.app["stream_orientation2"]["angle"], 90)

            # 3. Fit Cam 2 fixed rig from a synthetic browser frame showing vertical tag id=1
            markers = self.app["markers"]
            T2_true = _make_camera_pose([0.14, -0.46, 0.28], [0.0, -0.047, 0.043])
            img2 = _render_markers(T2_true, self.K, self.img_size, markers)
            ok, buf = cv2.imencode(".jpg", img2, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.assertTrue(ok)
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

            resp_fit = _run_coro(capture_server.handle_capture_pose(
                self._fake_request(body={"camera": "cam2", "frame_b64": b64, "turn": 0},
                                   path="/capture/pose")))
            fit = json.loads(resp_fit.text)
            self.assertEqual(resp_fit.status, 200, fit)
            self.assertTrue(fit["ok"])
            self.assertEqual(fit["camera"], "cam2")
            self.assertTrue(Path(fit["written"]).name == "extrinsics-cam2.json")
            # Cam 2 rig loaded, Cam 1 untouched!
            self.assertIsNone(self.app["rig"])
            self.assertIsNotNone(self.app["rig2"])
            pos_mm, rot_deg = _pose_errors(self.app["rig2"].T_base_cam, T2_true)
            self.assertLess(pos_mm, 3.5)
            self.assertLess(rot_deg, 0.8)

            # 4. /reach.json returns both cameras, with cam2 fixed + cam1 handheld (1 fixed + 1 handheld!)
            resp_r = _run_coro(capture_server.handle_reach(self._fake_request(path="/reach.json")))
            reach = json.loads(resp_r.text)
            self.assertEqual(len(reach["markers"]), 2)
            self.assertEqual(reach["cameras"]["cam1"]["mode"], "handheld")
            self.assertIsNone(reach["cameras"]["cam1"]["T_base_cam"])
            self.assertEqual(reach["cameras"]["cam2"]["mode"], "fixed")
            self.assertIsNotNone(reach["cameras"]["cam2"]["T_base_cam"])

            # 5. /reach.json?cam=cam2 puts cam2 at top-level as well
            resp_r2 = _run_coro(capture_server.handle_reach(
                self._fake_request(query={"cam": "cam2"}, path="/reach.json")))
            reach2 = json.loads(resp_r2.text)
            self.assertEqual(reach2["camera"], "cam2")
            self.assertEqual(reach2["mode"], "fixed")
            self.assertIsNotNone(reach2["T_base_cam"])

            # 6. /measure_object accepts camera="cam2"
            resp_m = _run_coro(capture_server.handle_measure_object(
                self._fake_request(
                    body={"camera": "cam2", "u": 640, "v": 360, "frame_b64": b64, "turn": 0},
                    path="/measure_object")))
            meas = json.loads(resp_m.text)
            self.assertEqual(resp_m.status, 200)
            self.assertEqual(meas["camera"], "cam2")


if __name__ == "__main__":
    unittest.main()
