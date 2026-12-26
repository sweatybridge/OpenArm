#!/usr/bin/env python3
"""Offline tests for multi-arm orchestration in capture_server.py and library.py."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HOST_DIR = Path(__file__).resolve().parents[1]
APP_DIR = HOST_DIR / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, str(APP_DIR))

import capture_server  # noqa: E402
import library  # noqa: E402


class _FakeRequest:
    def __init__(self, app: dict, body=None, *, match_info=None, query=None, headers=None):
        self.app = app
        self._body = body
        self.match_info = dict(match_info or {})
        self.query = dict(query or {})
        self.headers = dict(headers or {})

    async def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body

    async def text(self):
        if self._body is None:
            return ""
        if isinstance(self._body, str):
            return self._body
        return json.dumps(self._body)


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _resp_json(resp):
    return resp.status, json.loads(resp.text)


def _make_app(td: Path) -> dict:
    captures = td / "captures"
    captures.mkdir(parents=True, exist_ok=True)
    calib = td / "calib"
    calib.mkdir(parents=True, exist_ok=True)
    return {
        "captures": captures,
        "calib": calib,
        "out_dir": td / "out",
        "oracle_dir": td / "oracle",
        "accuracy_map_path": calib / "accuracy-map.json",
        "library": library.LibraryStore(td / "library"),
        "recent_plans": {},
        "recent_plan_groups": {},
        "recent_executions": {},
        "task_stop_event": mock.MagicMock(is_set=lambda: False, clear=lambda: None, set=lambda: None),
        "rig": SimpleNamespace(fingerprint="rig-live-1", provenance=lambda: {"fingerprint": "rig-live-1"}),
        "rig2": None,
        "witness": None,
        "witness2": None,
        "extrinsics_path": calib / "extrinsics-fixed.json",
        "extrinsics_path2": calib / "extrinsics-cam2.json",
        "whip_url": "",
        "whep_url": "",
        "whip2_url": "",
        "whep2_url": "",
        "tls": False,
        "token": "",
        "planner": "http://127.0.0.1:8000",
        "planner_token": "",
        "arm_id": "b601",
        "execute": True,
        "tip_m": 0.035,
        "tool_axis": "z-",
        "yaw": 0.0,
        "plane_z": 0.0,
        "hover_m": 0.04,
        "vertical_hover_m": 0.0,
        "min_z": 0.04,
        "vertical_min_z": 0.0,
        "stream_orientation": None,
        "stream_orientation2": None,
        "llm_url": "",
        "llm_model": "",
        "llm_token": "",
        "llm_max_tokens": 1024,
        "llm_context": {"tokens": 0, "source": "none", "error": None},
        "traces": None,
        "pg_store": None,
        "workflow_url": "",
        "markers": [],
        "marker": None,
        "mode": "fixed",
    }


MULTI_ARMS = {
    "b601": {"kind": "b601", "url": "http://edge-b601:8081", "base_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "ok": True},
    "so101": {"kind": "so101", "url": "http://edge-so101:8082", "base_pose": [0.55, 0.0, 0.0, 0.0, 0.0, 3.14159265], "ok": True},
}


class TestMultiArmOrchestration(unittest.TestCase):
    def test_health_pose_stop_and_asset_serving(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_app(Path(td))
            calls = []

            async def _fake_planner(_app, path, payload, **kw):
                calls.append((kw.get("method", "POST"), path, payload))
                if path == "/health":
                    return 200, {"ok": True, "arms": MULTI_ARMS}
                if path == "/pose?arm=b601":
                    return 200, {"ok": True, "arm": "b601", "pose": {"ids": [1, 2, 3, 4, 5, 6, 7], "q": [0.0] * 7}}
                if path == "/pose?arm=so101":
                    return 200, {"ok": True, "arm": "so101", "pose": {"ids": [1, 2, 3, 4, 5, 6], "q": [0.1, -0.2, 0.3, 0.4, 0.0, 0.5]}}
                if path == "/stop":
                    return 200, {"ok": True, "arms": {"b601": {"ok": True}, "so101": {"ok": True}}}
                return 200, {"ok": True}

            async def _inline(fn, *args, **kwargs):
                return fn(*args, **kwargs)

            with (
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner),
                mock.patch.object(capture_server.asyncio, "to_thread", side_effect=_inline),
            ):
                st, health = _resp_json(_run(capture_server.handle_health(_FakeRequest(app))))
                self.assertEqual(st, 200)
                self.assertTrue(health["multi_arm"])
                self.assertEqual(set(health["arms"].keys()), {"b601", "so101"})

                st, pose_all = _resp_json(_run(capture_server.handle_pose(_FakeRequest(app, query={"arm": "all"}))))
                self.assertEqual(st, 200)
                self.assertTrue(pose_all["ok"])
                self.assertEqual(len(pose_all["arms"]["b601"]["pose"]["q"]), 7)
                self.assertEqual(len(pose_all["arms"]["so101"]["pose"]["q"]), 6)

                # Stop without body defaults to arm='all' when multi-arm is active
                st, stop_res = _resp_json(_run(capture_server.handle_stop(_FakeRequest(app))))
                self.assertEqual(st, 200)
                self.assertEqual(stop_res["arm"], "all")
                stop_calls = [c for c in calls if c[1] == "/stop"]
                self.assertEqual(stop_calls[-1][2], {"arm": "all"})

        # Verify so101-model.js is whitelisted as a web asset
        self.assertIn("so101-model.js", capture_server.WEB_JS_ASSETS)

    def test_sequence_so101_and_group_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_app(Path(td))
            calls = []
            collision_mode = {"fail": False}

            async def _fake_planner(_app, path, payload, **kw):
                calls.append((path, payload))
                if path == "/plan":
                    return 200, {
                        "id": "20261216T100000Z-abc123",
                        "arm": payload.get("arm", "b601"),
                        "execute": True,
                        "summary": {"markers": len(payload["targets"]), "duration_s": 2.1},
                    }
                if path == "/plan_group":
                    if collision_mode["fail"]:
                        return 422, {
                            "ok": False,
                            "error": "inter-arm collision/clearance violation at t=1.20s (link4 <-> elbow_flex, clearance=6.0 mm < 15.0 mm)",
                            "inter_arm": {
                                "safe": False,
                                "min_clearance_m": 0.006,
                                "worst_t_s": 1.2,
                                "b601_link": "link4",
                                "so101_link": "elbow_flex",
                                "backend": "parry3d",
                            },
                        }
                    return 200, {
                        "ok": True,
                        "group_id": "20261216T100100Z-grp001",
                        "sync": payload["sync"],
                        "plans": {"b601": "20261216T100100Z-b00001", "so101": "20261216T100100Z-s00001"},
                        "summaries": {
                            "b601": {"duration_s": 3.0, "waypoints": 150},
                            "so101": {"duration_s": 3.0, "waypoints": 150},
                        },
                        "inter_arm": {
                            "safe": True,
                            "min_clearance_m": 0.042,
                            "worst_t_s": 1.5,
                            "b601_link": "link4",
                            "so101_link": "wrist_flex",
                            "backend": "parry3d",
                        },
                        "execute": True,
                    }
                if path == "/execute_group":
                    return 200, {
                        "ok": True,
                        "executed": True,
                        "group_id": payload["group_id"],
                        "sync": "rendezvous",
                        "rendezvous_states": ["a_at", "b_at", "released"],
                        "arms": {"b601": {"ok": True}, "so101": {"ok": True}},
                    }
                if path == "/check_inter_arm":
                    return 200, {"ok": True, "safe": True, "min_clearance_m": 0.055}
                return 200, {"ok": True}

            async def _inline(fn, *args, **kwargs):
                return fn(*args, **kwargs)

            with (
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner),
                mock.patch.object(capture_server.asyncio, "to_thread", side_effect=_inline),
            ):
                # Single-arm SO-101 sequence passes arm="so101" and frame="world"
                st, res = _resp_json(_run(capture_server.handle_sequence(_FakeRequest(app, {
                    "arm": "so101",
                    "targets": [{"tip": [0.35, 0.0, 0.02], "action": "grasp"}],
                }))))
                self.assertEqual(st, 200)
                self.assertEqual(res["arm"], "so101")
                plan_req = [p for path, p in calls if path == "/plan"][-1]
                self.assertEqual(plan_req["arm"], "so101")
                self.assertEqual(plan_req["frame"], "world")

                # Multi-arm group plan (simultaneous)
                st, grp = _resp_json(_run(capture_server.handle_sequence_group(_FakeRequest(app, {
                    "sync": "simultaneous",
                    "arms": {
                        "b601": {"targets": [{"tip": [0.25, -0.10, 0.05]}]},
                        "so101": {"targets": [{"tip": [0.38, 0.10, 0.03]}]},
                    },
                }))))
                self.assertEqual(st, 200)
                self.assertTrue(grp["ok"])
                self.assertEqual(grp["group_id"], "20261216T100100Z-grp001")
                self.assertAlmostEqual(grp["inter_arm"]["min_clearance_m"], 0.042)
                self.assertIn("20261216T100100Z-grp001", app["recent_plan_groups"])

                # Execute group
                st, ex = _resp_json(_run(capture_server.handle_execute_group(_FakeRequest(app, {
                    "group_id": "20261216T100100Z-grp001",
                    "start_lead_ms": 350,
                }))))
                self.assertEqual(st, 200)
                self.assertTrue(ex["executed"])
                self.assertEqual(ex["rendezvous_states"], ["a_at", "b_at", "released"])

                # Collision 422 preserves inter_arm diagnostics for VLM & UI
                collision_mode["fail"] = True
                st, col = _resp_json(_run(capture_server.handle_sequence_group(_FakeRequest(app, {
                    "sync": "simultaneous",
                    "arms": {
                        "b601": {"targets": [{"tip": [0.30, 0.0, 0.06]}]},
                        "so101": {"targets": [{"tip": [0.30, 0.0, 0.06]}]},
                    },
                }))))
                self.assertEqual(st, 422)
                self.assertFalse(col["ok"])
                self.assertFalse(col["inter_arm"]["safe"])
                self.assertEqual(col["inter_arm"]["so101_link"], "elbow_flex")

                # Check inter-arm proxy
                st, chk = _resp_json(_run(capture_server.handle_check_inter_arm(_FakeRequest(app, {
                    "b601_q": [0.0] * 7, "so101_q": [0.0] * 6,
                }))))
                self.assertEqual(st, 200)
                self.assertTrue(chk["safe"])

    def test_multi_arm_library_skills_and_simultaneous_rendezvous_tasks(self):
        with tempfile.TemporaryDirectory() as td:
            app = _make_app(Path(td))
            store: library.LibraryStore = app["library"]

            sk_b = store.create_skill(
                name="B601 Pick Left",
                spec={
                    "targets": [{"tip": [0.28, -0.12, 0.05], "action": "grasp"}],
                    "options": {"tool_axis": "z-"},
                    "provenance": {"arm_id": "b601"},
                },
                arm_id="b601",
            )
            sk_s = store.create_skill(
                name="SO101 Pick Right",
                spec={
                    "targets": [{"tip": [0.38, 0.12, 0.03], "action": "grasp"}],
                    "options": {},
                    "provenance": {"arm_id": "so101"},
                },
                arm_id="so101",
            )

            # Rejects simultaneous task with only one arm
            single_arm_task = store.create_task(
                name="Bad Single Arm Sim",
                steps=[{"skill_id": sk_b["skill_id"]}],
                mode="simultaneous",
            )
            dual_task = store.create_task(
                name="Dual Handover",
                steps=[
                    {"skill_id": sk_b["skill_id"]},
                    {"skill_id": sk_s["skill_id"]},
                ],
                mode="rendezvous",
            )

            calls = []

            async def _fake_planner(_app, path, payload, **kw):
                calls.append((path, payload))
                if path == "/plan":
                    return 200, {"id": "20261216T110000Z-so101a", "execute": True, "summary": {"markers": 1}}
                if path == "/plan_group":
                    return 200, {
                        "ok": True,
                        "group_id": "20261216T110100Z-grp002",
                        "sync": payload["sync"],
                        "plans": {"b601": "p1", "so101": "p2"},
                        "summaries": {"b601": {"duration_s": 2.0}, "so101": {"duration_s": 2.0}},
                        "inter_arm": {"safe": True, "min_clearance_m": 0.05},
                        "execute": True,
                    }
                if path == "/execute_group":
                    return 200, {
                        "ok": True,
                        "executed": True,
                        "group_id": payload["group_id"],
                        "sync": "rendezvous",
                        "rendezvous_states": ["a_at", "b_at", "released"],
                    }
                return 200, {"ok": True}

            async def _inline(fn, *args, **kwargs):
                return fn(*args, **kwargs)

            with (
                mock.patch.object(capture_server, "planner_call", side_effect=_fake_planner),
                mock.patch.object(capture_server.asyncio, "to_thread", side_effect=_inline),
            ):
                # Replaying SO-101 skill passes arm='so101' and frame='world'
                st, rep = _resp_json(_run(capture_server.handle_library_skill_replay(
                    _FakeRequest(app, {"execute": False}, match_info={"id": sk_s["skill_id"]})
                )))
                self.assertEqual(st, 200)
                self.assertEqual(rep["arm_id"], "so101")
                plan_calls = [p for path, p in calls if path == "/plan"]
                self.assertEqual(plan_calls[-1]["arm"], "so101")
                self.assertEqual(plan_calls[-1]["frame"], "world")

                # Running single-arm simultaneous task refuses with 422
                st, bad = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": False}, match_info={"id": single_arm_task["task_id"]})
                )))
                self.assertEqual(st, 422)
                self.assertIn("two distinct arms", bad["error"])

                # Running dual-arm rendezvous task calls /plan_group and /execute_group
                st, run = _resp_json(_run(capture_server.handle_library_task_run(
                    _FakeRequest(app, {"execute": True}, match_info={"id": dual_task["task_id"]})
                )))
                self.assertEqual(st, 200)
                self.assertTrue(run["ok"])
                self.assertTrue(run["executed"])
                self.assertEqual(run["mode"], "rendezvous")
                self.assertEqual(set(run["arms"]), {"b601", "so101"})
                self.assertEqual(run["rendezvous_states"], ["a_at", "b_at", "released"])


if __name__ == "__main__":
    unittest.main()
