"""Unit tests for dual-camera 3D visual-hull height estimation and /heightmap."""

from __future__ import annotations

import base64
import json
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

import calib as calib_mod  # noqa: E402
import capture_server  # noqa: E402
import oracle_vision  # noqa: E402


def _make_camera_pose(cam_pos, look_at, up=(0.0, 0.0, 1.0)):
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


def _project(pt, K, T_base_cam):
    T_cb = np.linalg.inv(T_base_cam)
    pc = T_cb[:3, :3] @ np.asarray(pt, dtype=float) + T_cb[:3, 3]
    u = K[0, 0] * (pc[0] / pc[2]) + K[0, 2]
    v = K[1, 1] * (pc[1] / pc[2]) + K[1, 2]
    return float(u), float(v), float(pc[2])


def _render_scene(T_base_cam, K, img_size, boxes, bg_bgr=(205, 205, 200)):
    """Render 3D axis-aligned boxes onto a clean bench plane.

    Each box is dict(cx, cy, sx, sy, z0, z1, bgr=(B, G, R)).
    """
    w, h = img_size
    rng = np.random.default_rng(42)
    img = np.full((h, w, 3), bg_bgr, dtype=np.int16)
    img += rng.integers(-2, 3, size=img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    T_cb = np.linalg.inv(T_base_cam)
    faces_to_draw = []
    for box in boxes:
        cx, cy = float(box["cx"]), float(box["cy"])
        hx, hy = 0.5 * float(box["sx"]), 0.5 * float(box["sy"])
        z0, z1 = float(box.get("z0", 0.0)), float(box["z1"])
        bgr = np.array(box["bgr"], dtype=float)
        corners = [
            (cx - hx, cy - hy, z0), (cx + hx, cy - hy, z0),
            (cx + hx, cy + hy, z0), (cx - hx, cy + hy, z0),
            (cx - hx, cy - hy, z1), (cx + hx, cy - hy, z1),
            (cx + hx, cy + hy, z1), (cx - hx, cy + hy, z1),
        ]
        # 6 faces with mild shading factors
        face_defs = [
            ([0, 1, 5, 4], 0.85),
            ([1, 2, 6, 5], 0.92),
            ([2, 3, 7, 6], 0.78),
            ([3, 0, 4, 7], 0.88),
            ([4, 5, 6, 7], 1.00),
        ]
        for idxs, shade in face_defs:
            pts3d = np.array([corners[i] for i in idxs], dtype=float)
            center = pts3d.mean(axis=0)
            depth = float((T_cb[:3, :3] @ center + T_cb[:3, 3])[2])
            uvs = []
            for p in pts3d:
                u, v, zc = _project(p, K, T_base_cam)
                if zc <= 0.05:
                    uvs = []
                    break
                uvs.append([int(round(u)), int(round(v))])
            if len(uvs) == 4:
                col = tuple(int(np.clip(c * shade, 0, 255)) for c in bgr)
                faces_to_draw.append((depth, np.array(uvs, dtype=np.int32), col))

    # Painter's algorithm (far to near).
    faces_to_draw.sort(key=lambda f: f[0], reverse=True)
    for _depth, poly, col in faces_to_draw:
        cv2.fillConvexPoly(img, poly, col)
    return img


def _encode_jpeg_b64(img):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _run_coro(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as done:
        return done.value


async def _inline_to_thread(fn, *args, **kwargs):
    return fn(*args, **kwargs)


class DualHeightTests(unittest.TestCase):
    def setUp(self):
        self.img_size = (640, 480)
        self.K = np.array([
            [560.0, 0.0, 320.0],
            [0.0, 560.0, 240.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)
        self.dist = np.zeros(5, dtype=float)
        # Opposite oblique cameras matching user's real bench (~120 deg convergence).
        self.T1 = _make_camera_pose([0.06, +0.92, 0.55], [0.26, 0.0, 0.05])
        self.T2 = _make_camera_pose([0.07, -1.05, 0.60], [0.26, 0.0, 0.05])

    def test_foreground_mask_arm_mask_polarity(self):
        box = {"cx": 0.28, "cy": 0.02, "sx": 0.05, "sy": 0.05, "z0": 0.0, "z1": 0.11, "bgr": (180, 70, 40)}
        img = _render_scene(self.T1, self.K, self.img_size, [box])
        u, v, _ = _project([0.28, 0.02, 0.055], self.K, self.T1)

        # witness.arm_mask convention: 255 = usable scene, 0 = arm blanked out.
        arm_mask = np.full((self.img_size[1], self.img_size[0]), 255, dtype=np.uint8)
        arm_mask[:80, :80] = 0
        fg, method = oracle_vision.foreground_mask_bench(
            img, arm_mask=arm_mask, K=self.K, dist=self.dist, T_base_cam=self.T1,
        )
        self.assertEqual(method, "lab_table")
        self.assertGreater(int(fg[int(round(v)), int(round(u))]), 0,
                           "object center must be segmented as foreground")
        self.assertEqual(int(np.count_nonzero(fg[:70, :70])), 0,
                         "arm_mask==0 pixels must be excluded from foreground")

    def test_measure_object_height_dual_tall_box(self):
        # 120 mm tall, 50x50 mm block at (0.28, 0.04)
        box = {"cx": 0.28, "cy": 0.04, "sx": 0.050, "sy": 0.050, "z0": 0.0, "z1": 0.120, "bgr": (45, 95, 210)}
        f1 = _render_scene(self.T1, self.K, self.img_size, [box])
        f2 = _render_scene(self.T2, self.K, self.img_size, [box])
        seed_u, seed_v, _ = _project([0.28, 0.04, 0.06], self.K, self.T1)

        res = oracle_vision.measure_object_height_dual(
            f1, (seed_u, seed_v),
            K1=self.K, dist1=self.dist, T1=self.T1,
            frame2=f2, K2=self.K, dist2=self.dist, T2=self.T2,
            plane_z=0.0,
        )
        self.assertTrue(res["ok"], f"dual height failed: {res}")
        self.assertAlmostEqual(res["object_height_mm"], 120.0, delta=12.0)
        self.assertAlmostEqual(res["minor_width_mm"], 50.0, delta=12.0)
        self.assertAlmostEqual(res["base_center_m"][0], 0.28, delta=0.012)
        self.assertAlmostEqual(res["base_center_m"][1], 0.04, delta=0.012)
        self.assertAlmostEqual(res["suggested_grasp_height_m"], 0.042, delta=0.010)
        self.assertIsNotNone(res["cam2_grasp_uv"])
        # Verify cam2_grasp_uv projects near the true lower-third point in Cam 2.
        u2_true, v2_true, _ = _project([0.28, 0.04, res["suggested_grasp_height_m"]], self.K, self.T2)
        self.assertLess(abs(res["cam2_grasp_uv"][0] - u2_true), 12.0)
        self.assertLess(abs(res["cam2_grasp_uv"][1] - v2_true), 12.0)

    def test_reconstruct_heightfield_dual_two_objects(self):
        tall = {"cx": 0.26, "cy": -0.10, "sx": 0.055, "sy": 0.055, "z0": 0.0, "z1": 0.130, "bgr": (210, 80, 40)}
        short = {"cx": 0.34, "cy": +0.12, "sx": 0.060, "sy": 0.060, "z0": 0.0, "z1": 0.048, "bgr": (40, 145, 225)}
        f1 = _render_scene(self.T1, self.K, self.img_size, [tall, short])
        f2 = _render_scene(self.T2, self.K, self.img_size, [tall, short])

        hf = oracle_vision.reconstruct_heightfield_dual(
            f1, K1=self.K, dist1=self.dist, T1=self.T1,
            frame2=f2, K2=self.K, dist2=self.dist, T2=self.T2,
            plane_z=0.0, nx=64, ny=80, nz=30, z_max_m=0.22,
        )
        self.assertTrue(hf["ok"])
        objs = hf["objects"]
        self.assertEqual(len(objs), 2, f"expected 2 objects, got {objs}")
        # Match by Y coordinate (-0.10 = tall, +0.12 = short)
        by_y = sorted(objs, key=lambda o: o["base_xy_m"][1])
        est_tall, est_short = by_y[0], by_y[1]
        self.assertAlmostEqual(est_tall["height_mm"], 130.0, delta=14.0)
        self.assertAlmostEqual(est_short["height_mm"], 48.0, delta=14.0)
        self.assertAlmostEqual(est_tall["base_xy_m"][0], 0.26, delta=0.015)
        self.assertAlmostEqual(est_short["base_xy_m"][0], 0.34, delta=0.015)

        raw_h = base64.b64decode(hf["height_mm_b64"])
        raw_rgb = base64.b64decode(hf["rgb_b64"])
        self.assertEqual(len(raw_h), 64 * 80)
        self.assertEqual(len(raw_rgb), 64 * 80 * 3)

        # Tier-2 coarse-to-fine 2.5 mm surface voxel meshes
        meshes = hf.get("meshes")
        self.assertIsInstance(meshes, list)
        self.assertEqual(len(meshes), 2)
        for m in meshes:
            self.assertLessEqual(m["step"], 0.0032)
            self.assertGreater(m["count"], 50)
            vbytes = base64.b64decode(m["voxels_b64"])
            self.assertEqual(len(vbytes), m["count"] * 7)
            vox = np.frombuffer(vbytes, dtype=np.uint8).reshape(-1, 7)
            # Every surface voxel has at least one exposed face bit in 1..63.
            self.assertTrue(np.all((vox[:, 3] >= 1) & (vox[:, 3] <= 63)))

    def test_capture_server_handlers_dual_measure_and_heightmap(self):
        box = {"cx": 0.28, "cy": 0.03, "sx": 0.052, "sy": 0.052, "z0": 0.0, "z1": 0.115, "bgr": (50, 175, 65)}
        f1 = _render_scene(self.T1, self.K, self.img_size, [box])
        f2 = _render_scene(self.T2, self.K, self.img_size, [box])
        seed_u, seed_v, _ = _project([0.28, 0.03, 0.055], self.K, self.T1)

        with tempfile.TemporaryDirectory() as tmp:
            calib_path = Path(tmp) / "calib.json"
            calib_doc = {
                "image_size": [self.img_size[0], self.img_size[1]],
                "K": self.K.tolist(),
                "dist": self.dist.tolist(),
            }
            calib_path.write_text(json.dumps(calib_doc), encoding="utf-8")

            rig1 = SimpleNamespace(T_base_cam=self.T1, fingerprint="rig1")
            rig2 = SimpleNamespace(T_base_cam=self.T2, fingerprint="rig2")
            app = {
                "plane_z": 0.0,
                "hover_m": 0.04,
                "calib": Path(tmp),
                "calib_file": str(calib_path),
                "calib_file2": str(calib_path),
                "rig": rig1,
                "rig2": rig2,
                "witness": None,
                "witness2": None,
                "camera": "",
                "camera2": "",
                "measured_turn": None,
                "measured_turn2": None,
                "stream_orientation": None,
                "stream_orientation2": None,
            }

            class _FakeReq:
                def __init__(self, payload):
                    self.app = app
                    self._payload = payload

                async def json(self):
                    return self._payload

                async def text(self):
                    return json.dumps(self._payload)

            async def _no_pose(*_a, **_kw):
                return 503, {}

            with mock.patch.object(capture_server.asyncio, "to_thread", _inline_to_thread), \
                 mock.patch.object(capture_server, "planner_call", _no_pose):
                # 1. Dual /measure_object
                req_m = _FakeReq({
                    "camera": "cam1",
                    "u": seed_u,
                    "v": seed_v,
                    "turn": 0,
                    "turn2": 0,
                    "frame_b64": _encode_jpeg_b64(f1),
                    "frame2_b64": _encode_jpeg_b64(f2),
                })
                resp_m = _run_coro(capture_server.handle_measure_object(req_m))
                self.assertEqual(resp_m.status, 200)
                doc_m = json.loads(resp_m.text)
                self.assertTrue(doc_m["found"])
                self.assertTrue(doc_m["dual_height"]["ok"])
                self.assertAlmostEqual(doc_m["object_height_mm"], 115.0, delta=12.0)

                # 2. Dual /heightmap
                req_h = _FakeReq({
                    "frame1_b64": _encode_jpeg_b64(f1),
                    "frame2_b64": _encode_jpeg_b64(f2),
                    "turn1": 0,
                    "turn2": 0,
                    "nx": 48,
                    "ny": 60,
                    "nz": 24,
                })
                resp_h = _run_coro(capture_server.handle_heightmap(req_h))
                self.assertEqual(resp_h.status, 200)
                doc_h = json.loads(resp_h.text)
                self.assertTrue(doc_h["ok"])
                self.assertEqual(len(doc_h["objects"]), 1)
                self.assertAlmostEqual(doc_h["objects"][0]["height_mm"], 115.0, delta=14.0)

                # 3. /heightmap with missing cam2 returns 422
                req_miss = _FakeReq({"frame1_b64": _encode_jpeg_b64(f1)})
                resp_miss = _run_coro(capture_server.handle_heightmap(req_miss))
                self.assertEqual(resp_miss.status, 422)


if __name__ == "__main__":
    unittest.main()
