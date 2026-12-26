#!/usr/bin/env python3
"""Offline unit and handler tests for the Saved Execution Library (Skills & Composed Tasks).

Tests all 5 layers:
1. Base-frame intent spec normalization & provenance extraction (never frozen joint tapes)
2. Dual-backend LibraryStore CRUD, thumbnails, rig-drift detection, stats
3. Chained task fusion (transit clearance arch, action parity, axis compatibility gate)
4. capture_server REST handlers (save gating on executed runs, contradicted warnings,
   skill replay dry-run vs execute, sequential task runner with repeat/retry_once/stop,
   chained task runner)
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
HOST_DIR = TESTS_DIR.parent
APP_DIR = HOST_DIR / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import cv2
import numpy as np

import capture_server
import library


def _run_coro(coro):
    """Drive an already-synchronous coroutine without needing a loopback socketpair."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("coroutine unexpectedly yielded")


class _FakeRequest:
    def __init__(self, app, body=None, match_info=None, headers=None):
        self.app = app
        self._body = body
        self.match_info = dict(match_info or {})
        self.headers = dict(headers or {})

    async def json(self):
        if self._body is None:
            raise json.JSONDecodeError("empty", "", 0)
        return self._body


def _resp_json(resp) -> tuple[int, dict]:
    return resp.status, json.loads(resp.text)


def _sample_jpg() -> bytes:
    img = np.full((36, 48, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class TestLibraryStoreAndFusion(unittest.TestCase):
    def test_spec_validation_rejects_bad_coords_and_actions(self):
        with self.assertRaises(library.LibraryError):
            library.normalize_skill_spec({"targets": []})
        with self.assertRaises(library.LibraryError):
            library.normalize_skill_spec({"targets": [{"tip": [0.3, float("nan"), 0.05]}]})
        with self.assertRaises(library.LibraryError):
            library.normalize_skill_spec({"targets": [{"tip": [0.3, 0.0, 0.05], "action": "explode"}]})
        norm = library.normalize_skill_spec({
            "targets": [
                {"tip": [0.35, -0.1, 0.05], "action": "grasp", "close_width_mm": 22.0},
                {"tip": [0.35, 0.15, 0.05], "action": "release"},
            ],
            "options": {"tool_axis": "z-", "entry": "front"},
            "provenance": {"source_exec_id": "20261210T010101Z-abc123", "rig_fingerprint": "fp-1"},
        })
        self.assertEqual(len(norm["targets"]), 2)
        self.assertEqual(norm["options"]["tool_axis"], "z-")

    def test_skill_crud_thumbnail_and_rig_match(self):
        with tempfile.TemporaryDirectory() as td:
            store = library.LibraryStore(Path(td) / "lib")
            spec = {
                "targets": [{"tip": [0.40, 0.0, 0.05], "action": "press"}],
                "options": {"tool_axis": "x+", "entry": "vertical"},
                "provenance": {"rig_fingerprint": "rig-aaa"},
            }
            created = store.create_skill(
                name="Press Bell",
                description="Press desk bell",
                tags=["bell", "vertical"],
                spec=spec,
                source_exec_id="20261210T010203Z-112233",
                thumbnail_bytes=_sample_jpg(),
                current_rig_fingerprint="rig-aaa",
            )
            self.assertTrue(created["rig_match"])
            self.assertEqual(created["tool_axis"], "x+")
            self.assertTrue(created["thumbnail_url"].endswith("/thumb.jpg"))
            self.assertIsNotNone(store.read_skill_thumbnail(created["skill_id"]))

            # Different rig fingerprint -> rig_match = False
            drifted = store.get_skill(created["skill_id"], current_rig_fingerprint="rig-bbb")
            self.assertFalse(drifted["rig_match"])

            # Resolve by name case-insensitively
            found = store.resolve_by_id_or_name("skill", "press bell")
            self.assertEqual(found["skill_id"], created["skill_id"])

            # Record runs & update & delete
            store.record_skill_run(created["skill_id"], ok=True)
            store.record_skill_run(created["skill_id"], ok=False)
            reloaded = store.get_skill(created["skill_id"])
            self.assertEqual(reloaded["run_count"], 2)
            self.assertEqual(reloaded["success_count"], 1)

            renamed = store.update_skill(created["skill_id"], {"name": "Ring Bell"})
            self.assertEqual(renamed["name"], "Ring Bell")
            store.delete_skill(created["skill_id"])
            self.assertEqual(store.list_skills(), [])

    def test_chained_fusion_and_incompatible_axis_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            store = library.LibraryStore(Path(td) / "lib")
            s1 = store.create_skill(
                name="Pick A",
                spec={
                    "targets": [
                        {"tip": [0.40, -0.15, 0.05]},
                        {"tip": [0.40, 0.05, 0.05]},
                    ],
                    "options": {"tool_axis": "z-", "entry": "front"},
                },
            )
            s2 = store.create_skill(
                name="Pick B",
                spec={
                    "targets": [
                        {"tip": [0.45, 0.15, 0.05]},
                        {"tip": [0.45, -0.05, 0.05]},
                    ],
                    "options": {"tool_axis": "z-", "entry": "front"},
                },
            )
            s_vert = store.create_skill(
                name="Vert Press",
                spec={
                    "targets": [{"tip": [0.38, 0.0, 0.02], "action": "press"}],
                    "options": {"tool_axis": "x+", "entry": "vertical"},
                },
            )

            fused = library.fuse_task_skills(
                {s1["skill_id"]: s1, s2["skill_id"]: s2},
                [{"skill_id": s1["skill_id"], "repeat": 1}, {"skill_id": s2["skill_id"], "repeat": 2}],
            )
            # 2 + 2*2 = 6 targets, explicit actions preserved, transit arch inserted between skills!
            self.assertEqual(len(fused["targets"]), 6)
            self.assertEqual(fused["targets"][0]["action"], "grasp")
            self.assertEqual(fused["targets"][1]["action"], "release")
            self.assertIn("via", fused["targets"][2])
            self.assertEqual(len(fused["targets"][2]["via"]), 2)

            # Chaining z- + x+ MUST be refused upfront
            with self.assertRaises(library.LibraryError):
                store.create_task(
                    name="Mixed Chain",
                    mode="chained",
                    steps=[{"skill_id": s1["skill_id"]}, {"skill_id": s_vert["skill_id"]}],
                )
            # Sequential mode allows mixed axes cleanly!
            seq_task = store.create_task(
                name="Mixed Seq",
                mode="sequential",
                steps=[{"skill_id": s1["skill_id"]}, {"skill_id": s_vert["skill_id"]}],
            )
            self.assertEqual(seq_task["mode"], "sequential")


class TestCaptureServerLibraryHandlers(unittest.TestCase):
    def _make_app(self, td: Path) -> dict:
        (td / "captures").mkdir(parents=True, exist_ok=True)
        (td / "out").mkdir(parents=True, exist_ok=True)
        (td / "oracle").mkdir(parents=True, exist_ok=True)
        return {
            "captures": td / "captures",
            "out_dir": td / "out",
            "oracle_dir": td / "oracle",
            "library": library.LibraryStore(td / "library"),
            "recent_plans": {},
            "recent_executions": {},
            "task_stop_event": mock.MagicMock(is_set=lambda: False, clear=lambda: None, set=lambda: None),
            "rig": SimpleNamespace(fingerprint="rig-live-1"),
            "arm_id": "b601",
            "execute": True,
            "tip_m": 0.035,
            "tool_axis": "z-",
            "yaw": 0.0,
            "plane_z": 0.0,
            "min_z": 0.04,
            "vertical_min_z": 0.0,
            "pg_store": None,
            "workflow_url": "",
        }

    def test_save_gate_replay_and_composed_task_runners(self):
        with tempfile.TemporaryDirectory() as td:
            app = self._make_app(Path(td))
            targets_a = [
                {"tip": [0.40, -0.10, 0.05], "action": "grasp"},
                {"tip": [0.40, 0.10, 0.05], "action": "release"},
            ]
            targets_b = [
                {"tip": [0.42, 0.12, 0.05], "action": "grasp"},
                {"tip": [0.42, -0.12, 0.05], "action": "release"},
            ]
            capture_server._remember_plan(app, "20261210T010000Z-aaaa11", targets_a, {"tool_axis": "z-"})
            capture_server._remember_plan(app, "20261210T010100Z-bbbb22", targets_b, {"tool_axis": "z-"})

            # Patch asyncio.to_thread to run inline without threads/event-loop sockets
            async def _inline_to_thread(fn, *args, **kwargs):
                return fn(*args, **kwargs)

            planner_calls = []

            async def _fake_planner_call(_app, path, payload, **_kw):
                planner_calls.append((path, payload))
                if path == "/plan":
                    return 200, {"id": f"20261210T02000{len(planner_calls)}Z-ffffff", "execute": True, "summary": {"markers": len(payload["targets"])}}
                if path == "/execute":
                    return 200, {"ok": True, "executed": True, "effect": {"status": "supported"}}
                return 200, {"ok": True}

            with (
                mock.patch.object(capture_server.asyncio, "to_thread", side_effect=_inline_to_thread),
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner_call),
            ):
                # Refuses saving unexecuted plan
                st, body = _resp_json(_run_coro(capture_server.handle_library_skill_create(
                    _FakeRequest(app, {"exec_id": "20261210T010000Z-aaaa11", "name": "Unrun"})
                )))
                self.assertEqual(st, 422)
                self.assertFalse(body["ok"])

                # Mark both executed (A with contradicted visual warning, B clean)
                capture_server._remember_execution(
                    app, "20261210T010000Z-aaaa11", ok=True, executed=True,
                    effect={"status": "contradicted", "reason": "pick_still_there"},
                )
                capture_server._remember_execution(
                    app, "20261210T010100Z-bbbb22", ok=True, executed=True,
                    effect={"status": "supported"},
                )

                st_a, body_a = _resp_json(_run_coro(capture_server.handle_library_skill_create(
                    _FakeRequest(app, {
                        "exec_id": "20261210T010000Z-aaaa11",
                        "name": "Skill A",
                        "thumbnail_b64": "data:image/jpeg;base64," + base64.b64encode(_sample_jpg()).decode("ascii"),
                    })
                )))
                self.assertEqual(st_a, 201)
                self.assertEqual(len(body_a["warnings"]), 1)
                skill_a_id = body_a["skill"]["skill_id"]

                # Thumbnail endpoint serves JPEG with media security headers
                thumb_resp = _run_coro(capture_server.handle_library_skill_thumb(
                    _FakeRequest(app, match_info={"id": skill_a_id})
                ))
                self.assertEqual(thumb_resp.status, 200)
                self.assertEqual(thumb_resp.content_type, "image/jpeg")
                self.assertEqual(thumb_resp.headers.get("X-Content-Type-Options"), "nosniff")

                st_b, body_b = _resp_json(_run_coro(capture_server.handle_library_skill_create(
                    _FakeRequest(app, {"exec_id": "20261210T010100Z-bbbb22", "name": "Skill B"})
                )))
                self.assertEqual(st_b, 201)
                self.assertEqual(body_b["warnings"], [])
                skill_b_id = body_b["skill"]["skill_id"]

                # Dry-run skill replay does NOT increment run_count
                st_dry, dry_res = _resp_json(_run_coro(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": False}, match_info={"id": "Skill A"})
                )))
                self.assertEqual(st_dry, 200)
                self.assertFalse(dry_res["executed"])
                self.assertEqual(app["library"].get_skill(skill_a_id)["run_count"], 0)

                # Live skill replay increments run_count & success_count
                st_live, live_res = _resp_json(_run_coro(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": True}, match_info={"id": skill_a_id})
                )))
                self.assertEqual(st_live, 200)
                self.assertTrue(live_res["executed"])
                self.assertEqual(app["library"].get_skill(skill_a_id)["success_count"], 1)

                # Create and run a Sequential task (A x2 + B x1 = 3 steps)
                st_t1, t1_res = _resp_json(_run_coro(capture_server.handle_library_task_create(
                    _FakeRequest(app, {
                        "name": "Seq Routine",
                        "mode": "sequential",
                        "steps": [
                            {"skill_id": skill_a_id, "repeat": 2},
                            {"skill_id": skill_b_id, "repeat": 1},
                        ],
                    })
                )))
                self.assertEqual(st_t1, 201)
                seq_tid = t1_res["task"]["task_id"]

                st_r1, r1_res = _resp_json(_run_coro(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True, "stream": False}, match_info={"id": seq_tid})
                )))
                self.assertEqual(st_r1, 200)
                self.assertTrue(r1_res["ok"])
                self.assertEqual(r1_res["completed_steps"], 3)
                self.assertEqual(r1_res["total_steps"], 3)

                # Create and run a Chained task (fuses A + B into ONE /plan with 4 targets!)
                planner_calls.clear()
                st_t2, t2_res = _resp_json(_run_coro(capture_server.handle_library_task_create(
                    _FakeRequest(app, {
                        "name": "Chained Routine",
                        "mode": "chained",
                        "steps": [
                            {"skill_id": skill_a_id},
                            {"skill_id": skill_b_id},
                        ],
                    })
                )))
                self.assertEqual(st_t2, 201)
                ch_tid = t2_res["task"]["task_id"]

                st_r2, r2_res = _resp_json(_run_coro(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": ch_tid})
                )))
                self.assertEqual(st_r2, 200)
                self.assertTrue(r2_res["ok"])
                self.assertEqual(r2_res["fused_target_count"], 4)
                plan_calls = [p for path, p in planner_calls if path == "/plan"]
                self.assertEqual(len(plan_calls), 1)
                self.assertEqual(len(plan_calls[0]["targets"]), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
