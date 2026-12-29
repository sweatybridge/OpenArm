"""At-most-once play, MediaMTX recording ingest, and optional live RTSP grasp guard."""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path

import cv2
import mediamtx
import numpy as np
import oracle_vision

from .common import ActivityConfig, NotFoundError, first_grasp_release_pair, http_json


def _video_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0.0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps > 0 and frames > 0:
            return float(frames) / float(fps)
    finally:
        cap.release()
    return 0.0


def _ingest_recording(store, exec_id: str, segments, play_wall: float) -> dict:
    """Ingest all MediaMTX segments atomically in ONE SQL call, then clean spool."""
    blobs: list[bytes] = []
    durations: list[float] = []
    first_start = None
    paths: list[Path] = []
    for segment in segments:
        p = Path(segment.path)
        blobs.append(p.read_bytes())
        dur = _video_duration(p)
        durations.append(dur if dur > 0 else 10.0)
        if first_start is None:
            first_start = float(segment.start)
        paths.append(p)
    t_offset = float(play_wall - (first_start if first_start is not None else play_wall))
    result = store.ingest_execution_segments(exec_id, blobs, durations, t_offset, codec="mp4")
    for p in paths:
        try:
            p.unlink()
        except OSError:
            pass
    return result


def _stop_and_ingest(store, exec_id: str, recorder, record_wall: float | None,
                     play_wall: float, recording_error: str | None) -> dict | None:
    if recorder is None:
        return {"error": recording_error or "recording unavailable"}
    try:
        recorder.disable()
        time.sleep(0.5)
        segments = recorder.segments(since=record_wall) if record_wall else []
        if segments:
            return _ingest_recording(store, exec_id, segments, play_wall)
        return None
    except Exception as exc:  # noqa: BLE001 - evidence loss is reported, not fatal
        return {"error": str(exc)}


def _grab_camera_frame(camera_url: str) -> np.ndarray | None:
    """Grab one live BGR frame from CAMERA without disrupting recording."""
    if not camera_url:
        return None
    cap = cv2.VideoCapture(camera_url)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        return frame if ok and frame is not None else None
    except Exception:  # noqa: BLE001
        return None
    finally:
        cap.release()


def _plan_grasp_check_spec(store, cfg: ActivityConfig, plan_id: str) -> dict | None:
    """Inspect a pick-and-place plan + active rig to schedule an optional live RTSP grasp guard."""
    if store is None or not cfg.grasp_verify or not cfg.visual_grasp_guard or not cfg.camera:
        return None
    try:
        raw = store.read_plan_blob(plan_id)
        if not raw:
            return None
        plan = json.loads(raw)
    except Exception:  # noqa: BLE001
        return None
    cap = plan.get("capture") if isinstance(plan.get("capture"), dict) else {}
    is_seq = bool(cap.get("sequence") or plan.get("sequence"))
    targets = cap.get("targets") or plan.get("targets") or []
    if not is_seq or len(targets) < 2:
        return None
    pick, place = first_grasp_release_pair(targets)
    if pick is None or place is None:
        return None
    t_pick_end = pick.get("hold_t_end")
    t_place_start = place.get("hold_t_start")
    point = pick.get("point")
    if t_pick_end is None or t_place_start is None or not point or len(point) < 3:
        return None
    span = float(t_place_start) - float(t_pick_end)
    if span < 1.5:
        return None
    row = store.read_active_rig_camera(cfg.workspace)
    if not row:
        return None
    K = np.asarray(row["k"], dtype=float)
    dist = np.asarray(row["dist"], dtype=float).reshape(-1)
    T_base_cam = np.asarray(row["t_base_cam"], dtype=float)
    image_size = list(row["image_size"])
    q0 = [0.0] * 6
    q_check = None
    t_check = float(t_pick_end) + min(4.0, max(1.5, 0.55 * span))
    wps = plan.get("waypoints") or []
    if wps and isinstance(wps[0].get("q"), list) and len(wps[0]["q"]) >= 6:
        q0 = [float(v) for v in wps[0]["q"][:6]]
        pick_uv_cal = oracle_vision._project_point(point[:3], K, dist, T_base_cam)
        t_lo = float(t_pick_end) + 1.0
        t_hi = float(t_place_start) - 1.2
        chosen_wp = None
        best_clear = None
        if pick_uv_cal is not None and t_hi > t_lo:
            import b601_ik
            transit_wps = [w for w in wps if t_lo <= float(w.get("t", -1.0)) <= t_hi]
            step = max(1, len(transit_wps) // 60)
            for wp in transit_wps[::step]:
                q_wp = wp.get("q")
                if not isinstance(q_wp, list) or len(q_wp) < 6:
                    continue
                try:
                    ee3d = b601_ik.forward(np.asarray(q_wp[:6], dtype=float))[:3, 3]
                    ee_uv = oracle_vision._project_point(ee3d, K, dist, T_base_cam)
                except Exception:  # noqa: BLE001
                    continue
                if ee_uv is None:
                    continue
                d_xy = math.hypot(float(ee3d[0]) - float(point[0]), float(ee3d[1]) - float(point[1]))
                d_px = float(np.hypot(float(ee_uv[0]) - float(pick_uv_cal[0]),
                                      float(ee_uv[1]) - float(pick_uv_cal[1])))
                if best_clear is None or d_px > best_clear[0]:
                    best_clear = (d_px, d_xy, wp)
                if d_xy >= 0.06 and d_px >= 165.0:
                    chosen_wp = wp
                    break
        if chosen_wp is None and best_clear is not None:
            if best_clear[0] < 120.0:
                return None
            chosen_wp = best_clear[2]
        if chosen_wp is None:
            chosen_wp = min(wps, key=lambda w: abs(float(w.get("t", 0.0)) - t_check))
        t_check = float(chosen_wp.get("t", t_check))
        if isinstance(chosen_wp.get("q"), list) and len(chosen_wp["q"]) >= 6:
            q_check = [float(v) for v in chosen_wp["q"][:6]]
    return {
        "t_check": t_check,
        "point": [float(v) for v in point[:3]],
        "q0": q0,
        "q_check": q_check,
        "K": K,
        "dist": dist,
        "T_base_cam": T_base_cam,
        "image_size": image_size,
    }


_ACTIVE_PLAY_LOCK = threading.Lock()
_ACTIVE_PLAY_CFG: ActivityConfig | None = None
_ACTIVE_PLAY_EXEC_ID: str | None = None


def active_execution_id() -> str | None:
    """Return the exec_id currently dispatched to planner/execute, if any."""
    with _ACTIVE_PLAY_LOCK:
        return _ACTIVE_PLAY_EXEC_ID


def stop_active_execution() -> bool:
    """Best-effort POST /stop to planner if a live execution is currently active."""
    with _ACTIVE_PLAY_LOCK:
        cfg = _ACTIVE_PLAY_CFG
    if cfg is None or cfg.dry or not cfg.planner:
        return False
    try:
        status, payload = http_json(
            cfg.planner.rstrip("/") + "/stop", {"arm": "all"}, timeout=5, token=cfg.planner_token
        )
        return status == 200 and isinstance(payload, dict) and payload.get("ok") is not False
    except Exception:  # noqa: BLE001
        return False


def _start_grasp_guard(cfg: ActivityConfig, spec: dict | None, pre_frame: np.ndarray | None,
                       play_wall: float, done_event: threading.Event,
                       guard_lock: threading.Lock,
                       result_out: dict) -> threading.Thread | None:
    """Background post-retract visual grasp check: calls POST /stop on clear miss."""
    if spec is None or pre_frame is None:
        return None

    def _watch():
        wait_s = max(0.0, (play_wall + spec["t_check"]) - time.time())
        if done_event.wait(wait_s):
            return
        post_frame = _grab_camera_frame(cfg.camera)
        if post_frame is None or done_event.is_set():
            return
        try:
            pre_up, turn, scale = oracle_vision.orient_frame(
                pre_frame, spec["q0"], spec["K"], spec["dist"], spec["T_base_cam"], spec["image_size"])
            post_up, _t2, _s2 = oracle_vision.orient_frame(
                post_frame, spec["q0"], spec["K"], spec["dist"], spec["T_base_cam"],
                spec["image_size"], hint_turn=turn if turn else None)
            import calib as calib_mod
            K_up = calib_mod.scale_K(
                spec["K"], (int(spec["image_size"][0]), int(spec["image_size"][1])),
                (int(pre_up.shape[1]), int(pre_up.shape[0])))
            pick_uv = oracle_vision._project_point(spec["point"], K_up, spec["dist"], spec["T_base_cam"])
            verdict = oracle_vision.verify_grasp(
                pre_up, post_up, pick_uv, scale=scale,
                post_q6=spec.get("q_check"), K=K_up, dist=spec["dist"], T_base_cam=spec["T_base_cam"])
            result_out.update(verdict)
            if verdict.get("grasped") is False and verdict.get("confidence") == "high":
                # Synchronize with main thread's done_event.set() so a late /stop can
                # never fire after the play has already returned.
                with guard_lock:
                    if done_event.is_set():
                        return
                    try:
                        st_s, pay_s = http_json(
                            cfg.planner.rstrip("/") + "/stop",
                            {"arm": "all"},
                            timeout=10,
                            token=cfg.planner_token,
                        )
                        if st_s == 200 and isinstance(pay_s, dict) and pay_s.get("ok") is not False:
                            result_out["aborted_transit"] = True
                        else:
                            result_out["stop_error"] = (
                                "planner /stop failed (%s): %s"
                                % (st_s, (pay_s.get("error") if isinstance(pay_s, dict) else pay_s))
                            )
                    except Exception as exc:  # noqa: BLE001
                        result_out["stop_error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            result_out["error"] = str(exc)

    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    return th


def _start_recorder(cfg: ActivityConfig):
    path_name = mediamtx.path_from_camera(cfg.camera) or "phone"
    try:
        recorder = mediamtx.Recorder(cfg.mediamtx_api, path=path_name, recordings=cfg.recordings)
        existing_paths = {s.path for s in recorder.segments()}
        recorder.enable()
        record_wall = time.time()
        deadline = record_wall + 2.5
        while time.time() < deadline:
            if any(s.path not in existing_paths for s in recorder.segments(since=record_wall)):
                break
            time.sleep(0.1)
        return recorder, record_wall, None
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)


def execute(store, cfg: ActivityConfig, exec_id: str, recorder_lock: threading.Lock) -> dict:
    global _ACTIVE_PLAY_CFG, _ACTIVE_PLAY_EXEC_ID
    if not cfg.dry and not cfg.execute:
        return {
            "ok": False,
            "claimed": False,
            "executed": False,
            "error": "live motion is disabled (set REBOT_EXECUTE=1 or REBOT_WORKFLOW_DRY=1)",
        }

    with recorder_lock:
        if not store.execution_claim_play(exec_id):
            ex = store.execution_get(exec_id)
            if ex is None:
                raise NotFoundError("unknown execution %s" % exec_id)
            return {"ok": True, "claimed": False, "executed": False,
                    "status": ex.get("status"), "exec_id": exec_id}

        ex = store.execution_get(exec_id)
        plan_id = ex["plan_id"]
        if cfg.dry:
            if cfg.execute:
                store.execution_fail(exec_id, "dry mode is refused when REBOT_EXECUTE=1")
                return {"ok": False, "claimed": True, "executed": False,
                        "error": "dry mode is refused when REBOT_EXECUTE=1"}
            tel = store.execution_dry_telemetry(plan_id, cfg.kp)
            return {"ok": True, "claimed": True, "executed": True, "dry": True,
                    "exec_id": exec_id, "telemetry": tel}

        recorder = None
        guard_done = threading.Event()
        guard_lock = threading.Lock()
        guard_result: dict = {}
        guard_thread: threading.Thread | None = None
        play_dispatched = False
        play_returned = False
        estop_attempted = False
        try:
            plan_row = store.plan_fetch(plan_id, cfg.plan_max_age_s)
            if plan_row is None:
                return {"ok": False, "claimed": True, "executed": False,
                        "error": "no plan %s in the substrate" % plan_id,
                        "no_recording": True}
            if plan_row.get("expired"):
                return {"ok": False, "claimed": True, "executed": False,
                        "error": "plan %s is %.0f s old (limit %.0f s): plan again"
                                 % (plan_id, float(plan_row.get("age_s") or 0.0), cfg.plan_max_age_s),
                        "no_recording": True}

            grasp_spec = _plan_grasp_check_spec(store, cfg, plan_id)
            pre_frame = _grab_camera_frame(cfg.camera) if grasp_spec is not None else None
            recorder, record_wall, recording_error = _start_recorder(cfg)

            play_wall = time.time()
            guard_thread = _start_grasp_guard(
                cfg, grasp_spec, pre_frame, play_wall, guard_done, guard_lock, guard_result
            )
            gateway_timeout = max(30, cfg.play_timeout - 30)
            with _ACTIVE_PLAY_LOCK:
                _ACTIVE_PLAY_CFG = cfg
                _ACTIVE_PLAY_EXEC_ID = exec_id
            play_dispatched = True
            exec_body = {"id": plan_id, "kp": cfg.kp, "kd": cfg.kd}
            if ex.get("arm_id"):
                exec_body["arm"] = str(ex["arm_id"])
            status, payload = http_json(
                cfg.planner.rstrip("/") + "/execute",
                exec_body,
                timeout=gateway_timeout, token=cfg.planner_token,
            )
            if not isinstance(payload, dict):
                payload = {"ok": False, "error": "non-object planner response (HTTP %s)" % status}
            tel_payload = payload.get("telemetry")
            needs_estop = (status >= 500 or status < 200) and not isinstance(tel_payload, dict)
            lock_held = False
            estop_verified = False
            if needs_estop:
                estop_attempted = True
                try:
                    st_stop, pay_stop = http_json(
                        cfg.planner.rstrip("/") + "/stop",
                        {"arm": "all"},
                        timeout=5,
                        token=cfg.planner_token,
                    )
                    estop_verified = (
                        st_stop == 200
                        and isinstance(pay_stop, dict)
                        and pay_stop.get("ok") is not False
                    )
                except Exception as stop_exc:  # noqa: BLE001
                    logging.error(
                        "execute %s: E-Stop /stop after planner HTTP %s error (%s); keeping 'playing' lock held fail-closed",
                        exec_id, status, stop_exc,
                    )
                if not estop_verified:
                    lock_held = True
                    logging.error(
                        "execute %s: planner returned HTTP %s with no telemetry and E-Stop was unverified; keeping 'playing' lock held fail-closed",
                        exec_id, status,
                    )
            play_returned = (not needs_estop) or estop_verified

            with guard_lock:
                guard_done.set()
            if guard_thread is not None:
                guard_thread.join(timeout=2.0)

            recording = _stop_and_ingest(store, exec_id, recorder, record_wall, play_wall, recording_error)
            recorder = None
            has_recording = isinstance(recording, dict) and int(recording.get("segments") or 0) > 0

            aborted_by_guard = bool(guard_result.get("aborted_transit"))
            grasp_missed = bool(payload.get("grasp_missed"))
            stopped_early = bool(payload.get("stopped")) or aborted_by_guard or grasp_missed
            edge_checks = tel_payload.get("grasp_checks") if isinstance(tel_payload, dict) else None
            if (status != 200 or not payload.get("ok") or payload.get("executed") is not True
                    or stopped_early):
                err_msg = (
                    "aborted mid-transit by grasp guard (pick missed)"
                    if aborted_by_guard
                    else payload.get("error") or payload.get("note") or "the gateway refused the play"
                )
                out = {"ok": False, "claimed": True, "executed": False,
                       "stopped": stopped_early,
                       "grasp_missed": grasp_missed,
                       "error": err_msg,
                       "telemetry": tel_payload,
                       "grasp_check": guard_result or (edge_checks[-1] if edge_checks else None),
                       "recording": recording, "recording_error": recording_error,
                       "no_recording": not has_recording}
                if lock_held:
                    out["lock_held"] = True
                return out
            return {"ok": True, "claimed": True, "executed": True,
                    "exec_id": exec_id, "telemetry": tel_payload,
                    "grasp_check": guard_result or (edge_checks[-1] if edge_checks else None),
                    "recording": recording, "recording_error": recording_error,
                    "no_recording": not has_recording}
        except BaseException as exc:
            stop_ok = False
            if play_dispatched and not play_returned and not estop_attempted:
                try:
                    st_stop, pay_stop = http_json(
                        cfg.planner.rstrip("/") + "/stop",
                        {"arm": "all"},
                        timeout=5,
                        token=cfg.planner_token,
                    )
                    stop_ok = (
                        st_stop == 200
                        and isinstance(pay_stop, dict)
                        and pay_stop.get("ok") is not False
                    )
                    if not stop_ok:
                        logging.error(
                            "execute %s: E-Stop /stop failed (%s): %s; keeping 'playing' lock held fail-closed",
                            exec_id, st_stop, pay_stop,
                        )
                except Exception as stop_exc:  # noqa: BLE001
                    logging.error(
                        "execute %s: E-Stop /stop error (%s); keeping 'playing' lock held fail-closed",
                        exec_id, stop_exc,
                    )
            if (not play_dispatched) or play_returned or stop_ok:
                try:
                    store.execution_fail(exec_id, "%s: %s" % (type(exc).__name__, exc))
                except Exception:  # noqa: BLE001
                    pass
            raise
        finally:
            with _ACTIVE_PLAY_LOCK:
                if _ACTIVE_PLAY_CFG is cfg:
                    _ACTIVE_PLAY_CFG = None
                if _ACTIVE_PLAY_EXEC_ID == exec_id:
                    _ACTIVE_PLAY_EXEC_ID = None
            with guard_lock:
                guard_done.set()
            if guard_thread is not None and guard_thread.is_alive():
                guard_thread.join(timeout=2.0)
            if recorder is not None:
                try:
                    recorder.disable()
                except Exception:  # noqa: BLE001
                    pass
