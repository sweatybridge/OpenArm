"""Unified isolated activity service for durable pg_durable workflows.

Runs native CV/FFmpeg decode, green-tip detection, optional embedding, and the
at-most-once play/record wrapper in ONE isolated process reachable via `df.http()`:

    GET  /health   Liveness + Postgres connectivity check
    POST /execute  {exec_id}   At-most-once motion claim, MediaMTX record + atomic segment ingest
    POST /extract  {exec_id}   Single-call SQL extraction_plan + bounded seek/decode of target_t
                   {fragments, samples, windows}  Stateless decode + stillness extraction
    POST /detect   {exec_id}   Green-tip detection (oracle_vision.detect_tip / dry green_centroid)
    POST /embed    {data_b64|still_sha}  Isolated frame embedding
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APP = ROOT / "app"
for _path in (str(HERE), str(APP)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import embed as embed_mod  # noqa: E402
import extract as extract_mod  # noqa: E402
import media_safety  # noqa: E402
import mediamtx  # noqa: E402
import oracle_vision  # noqa: E402
import vlm_boundary  # noqa: E402
from store import SubstrateStore  # noqa: E402

DSN = os.environ.get("REBOT_PG_DSN", "")
WORKSPACE = os.environ.get("REBOT_PG_WORKSPACE", "default")
PLANNER = os.environ.get("REBOT_PLANNER", "http://planner:8000").rstrip("/")
PLANNER_TOKEN = os.environ.get("REBOT_PLANNER_TOKEN", "")
ACTIVITY_TOKEN = os.environ.get("REBOT_ACTIVITY_TOKEN", "")
MEDIAMTX_API = os.environ.get("REBOT_MEDIAMTX_API", "http://mediamtx:9997").rstrip("/")
RECORDINGS = Path(os.environ.get("REBOT_RECORDINGS", str(ROOT / "work" / "recordings")))
CAMERA = os.environ.get("REBOT_CAMERA", "rtsp://mediamtx:8554/phone")
DRY = os.environ.get("REBOT_WORKFLOW_DRY", "0") == "1"
EXECUTE = os.environ.get("REBOT_EXECUTE", "0") == "1"
# Post-park visual grasp verification in detect() remains enabled by default;
# the live mid-transit RTSP visual abort is replaced by motor-7 proprioception
# on rebot-edge (opt-in only via REBOT_VISUAL_GRASP_GUARD=1).
GRASP_VERIFY = os.environ.get("REBOT_GRASP_VERIFY", "1") == "1"
VISUAL_GRASP_GUARD = os.environ.get("REBOT_VISUAL_GRASP_GUARD", "0") == "1"
KP = os.environ.get("REBOT_KP", "50,2:150,3:150")
KD = os.environ.get("REBOT_KD", "3,2:10,3:10,4:5,5:4,6:4,7:4")
PLAY_TIMEOUT = int(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900")))
PLAN_MAX_AGE_S = float(os.environ.get("REBOT_PLAN_MAX_AGE", "600"))
MAX_BODY_BYTES = 32 * 1024 * 1024
_EDGE_TOL = 1e-6

STORE = SubstrateStore(DSN) if DSN else None
_RECORDER_LOCK = threading.Lock()
_EMBED_LOCK = threading.Lock()
_EMBEDDER = embed_mod.HistogramEmbedder()


class NotFoundError(Exception):
    """Domain 404 (distinct from internal KeyError which must be 500)."""


class BadRequestError(Exception):
    """Domain 400 (malformed payload; never triggers durable retries)."""


class ServiceUnavailableError(Exception):
    """503 when a DB-backed route is called in stateless mode (no REBOT_PG_DSN)."""


def _json(sql, args=()):
    return STORE.scalar(sql, args)


def _http_json(url, body, timeout=360, method="POST", token=""):
    data = json.dumps(body, allow_nan=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Rebot-Token"] = token
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.status, json.loads(answer.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read() or b"{}")
        except (ValueError, OSError):
            payload = {"ok": False, "error": "gateway returned %s" % error.code}
        return error.code, payload
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError("cannot reach %s: %s" % (url, error)) from error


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


def _ingest_recording(exec_id: str, segments, play_wall: float) -> dict:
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
    result = STORE.ingest_execution_segments(exec_id, blobs, durations, t_offset, codec="mp4")
    for p in paths:
        try:
            p.unlink()
        except OSError:
            pass
    return result


def _stop_and_ingest(exec_id: str, recorder, record_wall: float | None, play_wall: float,
                     recording_error: str | None) -> dict | None:
    if recorder is None:
        return {"error": recording_error or "recording unavailable"}
    try:
        recorder.disable()
        time.sleep(0.5)
        # mediamtx.Recorder.segments() already subtracts 2.0 s tolerance internally.
        segments = recorder.segments(since=record_wall) if record_wall else []
        if segments:
            return _ingest_recording(exec_id, segments, play_wall)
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


def _target_action(target: dict, index_1based: int) -> str:
    raw = target.get("action") if isinstance(target, dict) else None
    if raw is None or raw == "":
        return "grasp" if index_1based % 2 == 1 else "release"
    return str(raw).strip().lower()


def _first_grasp_release_pair(targets: list) -> tuple[dict | None, dict | None]:
    """Return the first (grasp, release) pair from sequence targets, or (grasp, None)."""
    pick = None
    place = None
    for idx, tgt in enumerate(targets or [], start=1):
        act = _target_action(tgt, idx)
        if pick is None:
            if act == "grasp":
                pick = tgt
        elif act == "release":
            place = tgt
            break
    return pick, place


def _plan_grasp_check_spec(plan_id: str, workspace: str) -> dict | None:
    """Inspect a pick-and-place plan + active rig to schedule an optional live RTSP grasp guard."""
    if STORE is None or not GRASP_VERIFY or not VISUAL_GRASP_GUARD or not CAMERA:
        return None
    try:
        raw = STORE.read_plan_blob(plan_id)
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
    pick, place = _first_grasp_release_pair(targets)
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
    with STORE.conn() as c:
        row = c.execute(
            "SELECT r.T_base_cam, c.K, c.dist, c.image_size "
            "FROM world.shared_rig r JOIN world.calibration c ON c.calib_fingerprint = r.calib_fingerprint "
            "WHERE r.workspace_id = %s AND r.status = 'active' "
            "ORDER BY r.fitted DESC NULLS LAST LIMIT 1",
            (workspace,),
        ).fetchone()
    if not row:
        return None
    K = np.asarray(row["k"], dtype=float)
    dist = np.asarray(row["dist"], dtype=float).reshape(-1)
    T_base_cam = np.asarray(row["t_base_cam"], dtype=float)
    image_size = list(row["image_size"])
    q0 = [0.0] * 6
    q_check = None
    # Default fallback midpoint in transit, overridden below by scanning the
    # planned transit waypoints for the first pose that has moved LATERALLY
    # clear of `pick_uv` (prevents checking during pure vertical lift while a
    # held object hangs directly over `pick_uv` inside the search window).
    t_check = float(t_pick_end) + min(4.0, max(1.5, 0.55 * span))
    wps = plan.get("waypoints") or []
    if wps and isinstance(wps[0].get("q"), list) and len(wps[0]["q"]) >= 6:
        q0 = [float(v) for v in wps[0]["q"][:6]]
        pick_uv_cal = oracle_vision._project_point(point[:3], K, dist, T_base_cam)
        t_lo = float(t_pick_end) + 1.0
        t_hi = float(t_place_start) - 1.2
        chosen_wp = None
        best_clear = None  # (d_px, d_xy, wp)
        if pick_uv_cal is not None and t_hi > t_lo:
            import b601_ik
            # Stride at ~10 Hz (every 5th 50 Hz waypoint) to keep planning lookup fast.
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
            # Short transit that never clears >= 120 px from pick_uv: skip the
            # live mid-transit guard and rely on the unobstructed post_park check.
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


def _start_grasp_guard(spec: dict | None, pre_frame: np.ndarray | None,
                       play_wall: float, done_event: threading.Event,
                       result_out: dict) -> threading.Thread | None:
    """Background post-retract visual grasp check: calls POST /stop on clear miss."""
    if spec is None or pre_frame is None:
        return None

    def _watch():
        wait_s = max(0.0, (play_wall + spec["t_check"]) - time.time())
        if done_event.wait(wait_s):
            return
        post_frame = _grab_camera_frame(CAMERA)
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
            if verdict.get("grasped") is False and verdict.get("confidence") == "high" and not done_event.is_set():
                try:
                    _http_json(PLANNER + "/stop", {}, timeout=10, token=PLANNER_TOKEN)
                    result_out["aborted_transit"] = True
                except Exception as exc:  # noqa: BLE001
                    result_out["stop_error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            result_out["error"] = str(exc)

    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    return th


def execute(exec_id: str) -> dict:
    if not _json("SELECT execution_claim_play(%s)", (exec_id,)):
        ex = _json("SELECT execution_get(%s)", (exec_id,))
        if ex is None:
            raise NotFoundError("unknown execution %s" % exec_id)
        return {"ok": True, "claimed": False, "executed": False,
                "status": ex.get("status"), "exec_id": exec_id}

    ex = _json("SELECT execution_get(%s)", (exec_id,))
    plan_id = ex["plan_id"]
    if DRY:
        if EXECUTE:
            _json("SELECT execution_fail(%s, %s)",
                  (exec_id, "dry mode is refused when REBOT_EXECUTE=1"))
            return {"ok": False, "claimed": True, "executed": False,
                    "error": "dry mode is refused when REBOT_EXECUTE=1"}
        tel = _json("SELECT execution_dry_telemetry(%s,%s)", (plan_id, KP))
        return {"ok": True, "claimed": True, "executed": True, "dry": True,
                "exec_id": exec_id, "telemetry": tel}

    # Serialize global MediaMTX recorder ownership across concurrent HTTP threads.
    with _RECORDER_LOCK:
        recorder = None
        record_wall = None
        recording_error = None
        guard_done = threading.Event()
        guard_result: dict = {}
        guard_thread = None
        try:
            # Validate plan existence & freshness BEFORE toggling MediaMTX recording
            # so expired plans never waste 2.5 s waiting for an IDR keyframe (#12 #6c).
            if STORE is not None:
                plan_row = STORE.plan_fetch(plan_id, PLAN_MAX_AGE_S)
                if plan_row is None:
                    return {"ok": False, "claimed": True, "executed": False,
                            "error": "no plan %s in the substrate" % plan_id,
                            "no_recording": True}
                if plan_row.get("expired"):
                    return {"ok": False, "claimed": True, "executed": False,
                            "error": "plan %s is %.0f s old (limit %.0f s): plan again"
                                     % (plan_id, float(plan_row.get("age_s") or 0.0), PLAN_MAX_AGE_S),
                            "no_recording": True}
            grasp_spec = _plan_grasp_check_spec(plan_id, WORKSPACE)
            pre_frame = _grab_camera_frame(CAMERA) if grasp_spec is not None else None
            path_name = mediamtx.path_from_camera(CAMERA) or "phone"
            try:
                recorder = mediamtx.Recorder(MEDIAMTX_API, path=path_name, recordings=RECORDINGS)
                existing_paths = {s.path for s in recorder.segments()}
                recorder.enable()
                record_wall = time.time()
                # Wait up to 2.5 s for MediaMTX to lock onto the first H.264 IDR
                # keyframe and open segment 0 before arm motion starts, so t_offset >= 0.
                deadline = record_wall + 2.5
                while time.time() < deadline:
                    if any(s.path not in existing_paths for s in recorder.segments(since=record_wall)):
                        break
                    time.sleep(0.1)
            except Exception as exc:  # noqa: BLE001
                recorder = None
                record_wall = None
                recording_error = str(exc)

            play_wall = time.time()
            guard_thread = _start_grasp_guard(grasp_spec, pre_frame, play_wall, guard_done, guard_result)
            # Leave 30 s headroom inside df.http's PLAY_TIMEOUT for recorder teardown + ingest.
            gateway_timeout = max(30, PLAY_TIMEOUT - 30)
            status, payload = _http_json(
                PLANNER + "/execute",
                {"id": plan_id, "kp": KP, "kd": KD},
                timeout=gateway_timeout, token=PLANNER_TOKEN,
            )
            guard_done.set()
            if guard_thread is not None:
                guard_thread.join(timeout=2.0)
            # Ingest recording even on abort so the oracle has camera evidence for fault attribution!
            recording = _stop_and_ingest(exec_id, recorder, record_wall, play_wall, recording_error)
            recorder = None
            has_recording = isinstance(recording, dict) and int(recording.get("segments") or 0) > 0

            aborted_by_guard = bool(guard_result.get("aborted_transit"))
            grasp_missed = bool(payload.get("grasp_missed"))
            stopped_early = bool(payload.get("stopped")) or aborted_by_guard or grasp_missed
            tel_payload = payload.get("telemetry")
            edge_checks = (
                tel_payload.get("grasp_checks")
                if isinstance(tel_payload, dict) else None
            )
            if (status != 200 or not payload.get("ok") or payload.get("executed") is not True
                    or stopped_early):
                err_msg = (
                    "aborted mid-transit by grasp guard (pick missed)"
                    if aborted_by_guard
                    else payload.get("error") or payload.get("note") or "the gateway refused the play"
                )
                return {"ok": False, "claimed": True, "executed": False,
                        "stopped": stopped_early,
                        "grasp_missed": grasp_missed,
                        "error": err_msg,
                        "telemetry": tel_payload,
                        "grasp_check": guard_result or (edge_checks[-1] if edge_checks else None),
                        "recording": recording, "recording_error": recording_error,
                        "no_recording": not has_recording}
            return {"ok": True, "claimed": True, "executed": True,
                    "exec_id": exec_id, "telemetry": tel_payload,
                    "grasp_check": guard_result or (edge_checks[-1] if edge_checks else None),
                    "recording": recording, "recording_error": recording_error,
                    "no_recording": not has_recording}
        except Exception as exc:
            _json("SELECT execution_fail(%s, %s)", (exec_id, "%s: %s" % (type(exc).__name__, exc)))
            raise
        finally:
            guard_done.set()
            if recorder is not None:
                try:
                    recorder.disable()
                except Exception:  # noqa: BLE001
                    pass


def _frame_time(pos_ms: float, idx: int, fps: float) -> float:
    if pos_ms and pos_ms > 0:
        return pos_ms / 1000.0
    if fps and fps > 0:
        return idx / fps
    return 0.0


def decode_best_frame_for_window(fragments: list[dict], w0: float, w1: float,
                                 target_t: float) -> tuple[float, np.ndarray] | None:
    """Decode only the single frame closest to SQL-computed `target_t` within [w0, w1].

    Keeps at most ONE BGR frame in RAM (vs ~370 MB buffering an entire 2 s window)
    and isolates corrupt fragments without killing unrelated holds.
    """
    best: tuple[float, float, np.ndarray] | None = None  # (dist, t, frame)
    for frag in fragments:
        path = None
        cap = None
        try:
            fd, path = tempfile.mkstemp(suffix=".mp4")
            with os.fdopen(fd, "wb") as fh:
                fh.write(frag["data"])
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                continue
            cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if cap_w > 0 and cap_h > 0:
                try:
                    media_safety.validate_frame_dimensions(cap_w, cap_h)
                except (media_safety.UnsupportedVideo, ValueError):
                    continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            t0 = float(frag["t_start"])
            idx = 0
            # Seek near w0 when the window starts well into the fragment.
            rel_start = max(0.0, w0 - t0 - 0.5)
            if rel_start > 1.0 and fps > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, rel_start * 1000.0)
                pos_after = cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0
                idx = int(round((pos_after / 1000.0) * fps))
            while True:
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                ok, frame = cap.read()
                if not ok:
                    break
                t = t0 + _frame_time(pos_ms, idx, fps)
                if w0 - _EDGE_TOL <= t <= w1 + _EDGE_TOL:
                    dist = abs(t - target_t)
                    if best is None or dist < best[0]:
                        best = (dist, t, frame)
                idx += 1
                if t > w1 + 0.25:
                    break
        finally:
            if cap is not None:
                cap.release()
            if path and os.path.exists(path):
                os.unlink(path)
    return (best[1], best[2]) if best is not None else None


def _decode_window_frames(fragments: list[dict], w0: float, w1: float) -> list[tuple[float, np.ndarray]]:
    """Decode fragments covering [w0, w1], keeping only in-window frames (stateless mode)."""
    frames: list[tuple[float, np.ndarray]] = []
    for frag in fragments:
        path = None
        cap = None
        try:
            fd, path = tempfile.mkstemp(suffix=".mp4")
            with os.fdopen(fd, "wb") as fh:
                fh.write(frag["data"])
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise ValueError("cannot open fragment seq=%s" % frag.get("seq"))
            cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if cap_w > 0 and cap_h > 0:
                media_safety.validate_frame_dimensions(cap_w, cap_h)
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            t0 = float(frag["t_start"])
            idx = 0
            while True:
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                ok, frame = cap.read()
                if not ok:
                    break
                if idx == 0 and frame is not None:
                    media_safety.validate_frame_dimensions(int(frame.shape[1]), int(frame.shape[0]))
                t = t0 + _frame_time(pos_ms, idx, fps)
                if w0 - extract_mod._EDGE_TOL <= t <= w1 + extract_mod._EDGE_TOL:
                    frames.append((t, frame))
                idx += 1
                if t > w1 + extract_mod._EDGE_TOL:
                    break
        finally:
            if cap is not None:
                cap.release()
            if path and os.path.exists(path):
                os.unlink(path)
    frames.sort(key=lambda tf: tf[0])
    return frames


def extract_stateless(req: dict) -> dict:
    """Stateless hold-frame extraction (no Postgres needed): decode per window, pick stillest frame."""
    try:
        fragments = req["fragments"]
        samples = req["samples"]
        windows = req["windows"]
        t_offset = float(req.get("t_offset", 0.0))
        quality = max(1, min(100, int(req.get("jpeg_quality", 92))))
        by_seq = {}
        for frag in fragments:
            by_seq[frag["seq"]] = {
                "seq": frag["seq"],
                "t_start": float(frag["t_start"]),
                "t_end": float(frag["t_end"]),
                "data": base64.b64decode(frag["data_b64"], validate=True),
            }
    except (KeyError, TypeError, ValueError, binascii.Error) as exc:
        raise BadRequestError("expected JSON {fragments, samples, windows}: %s" % exc) from exc

    plan = extract_mod.plan_extraction(windows, list(by_seq.values()), t_offset)
    holds, missed = [], []
    for window, entry in zip(windows, plan):
        frags = [by_seq[s] for s in entry["fragments"] if s in by_seq]
        if not frags:
            missed.append(window.get("index"))
            continue
        frames = _decode_window_frames(frags, entry["w0"], entry["w1"])
        choice = extract_mod.select_hold_frame([t for t, _ in frames], samples, window, t_offset)
        if choice is None or not frames:
            missed.append(window.get("index"))
            continue
        best_t = choice["t"]
        _, frame = min(frames, key=lambda tf: abs(tf[0] - best_t))
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            missed.append(window.get("index"))
            continue
        h, w = frame.shape[:2]
        media_safety.validate_frame_dimensions(int(w), int(h))
        holds.append({
            "index": window.get("index"),
            "t": best_t,
            "score": choice["score"],
            "frame_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "width": w,
            "height": h,
            "black_frame": bool(media_safety.is_black_frame(frame)),
        })
    return {"holds": holds, "missed": missed}


def extract(exec_id: str) -> dict:
    """Item 2: 1 DB fetch (`extraction_plan` + needed fragments) + bounded single-frame decode."""
    try:
        plan, by_seq = STORE.extraction_plan_with_fragments(exec_id)
    except Exception as exc:
        if "unknown execution" in str(exc):
            raise NotFoundError(str(exc)) from exc
        raise
    if not plan.get("episode_id"):
        return {"holds": [], "missed": [], "error": "no episode"}
    windows = plan.get("windows") or []
    if not by_seq:
        return {"holds": [], "missed": [w.get("index") for w in windows],
                "error": "no recording fragments"}

    hold_metas, jpeg_blobs, missed = [], [], []
    for window in windows:
        idx = window.get("index")
        frags = [by_seq[int(s)] for s in (window.get("fragments") or []) if int(s) in by_seq]
        if not frags:
            missed.append(idx)
            continue
        target_t = float(window.get("target_t") if window.get("target_t") is not None else window["midpoint"])
        picked = decode_best_frame_for_window(frags, float(window["w0"]), float(window["w1"]), target_t)
        if picked is None:
            missed.append(idx)
            continue
        best_t, frame = picked
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            missed.append(idx)
            continue
        h, w = frame.shape[:2]
        score = window.get("score")
        if score is not None and not math.isfinite(float(score)):
            score = None
        hold_metas.append({
            "index": idx, "t": round(float(best_t), 6), "score": score,
            "width": int(w), "height": int(h),
        })
        jpeg_blobs.append(buf.tobytes())
    post_park_sha = None
    pp = plan.get("post_park")
    if isinstance(pp, dict):
        pp_frags = [by_seq[int(s)] for s in (pp.get("fragments") or []) if int(s) in by_seq]
        if pp_frags:
            pp_target = float(pp.get("target_t") if pp.get("target_t") is not None else pp["w1"])
            picked_pp = decode_best_frame_for_window(pp_frags, float(pp["w0"]), float(pp["w1"]), pp_target)
            if picked_pp is not None:
                pp_t, pp_frame = picked_pp
                ok_pp, buf_pp = cv2.imencode(".jpg", pp_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok_pp:
                    ep_id = plan["episode_id"]
                    pp_h, pp_w = pp_frame.shape[:2]
                    post_park_sha = STORE.put_blob(buf_pp.tobytes(), kind="still")
                    with STORE.conn() as c:
                        exists = c.execute(
                            "SELECT 1 FROM evidence.still WHERE episode_id=%s AND purpose='post_exec' AND sha256=%s",
                            (ep_id, post_park_sha),
                        ).fetchone()
                        if not exists:
                            c.execute(
                                "INSERT INTO evidence.still(episode_id, sha256, arm_id, purpose, t, width, height) "
                                "VALUES (%s, %s, %s, 'post_exec', %s, %s, %s)",
                                (ep_id, post_park_sha, plan.get("arm_id"), round(float(pp_t), 6), int(pp_w), int(pp_h)),
                            )

    if hold_metas:
        persisted = STORE.store_execution_stills(exec_id, hold_metas, jpeg_blobs)
        out = {
            "stored": int(persisted.get("stored") or 0),
            "holds": persisted.get("holds") or [],
            "missed": missed,
        }
        if post_park_sha:
            out["post_park_frame"] = post_park_sha
        return out
    out = {"stored": 0, "holds": [], "missed": missed}
    if post_park_sha:
        out["post_park_frame"] = post_park_sha
    return out


def detect(exec_id: str) -> dict:
    try:
        req, by_sha = STORE.detect_request_with_stills(exec_id)
    except Exception as exc:
        if "unknown execution" in str(exc):
            raise NotFoundError(str(exc)) from exc
        raise
    if not req or req.get("error"):
        return {"detections": {}, "error": (req or {}).get("error", "no detect request")}
    K = dist = T = tip = calib_size = None
    if not DRY:
        K = np.asarray(req["K"], dtype=float)
        dist = np.asarray(req["dist"], dtype=float).reshape(-1)
        T = np.asarray(req["T_base_cam"], dtype=float)
        tip = np.asarray(req["tip_offset"], dtype=float).reshape(-1)
        calib_size = req.get("image_size")
    detections = {}
    upright_by_index: dict[int, tuple[np.ndarray, float]] = {}
    q6_by_index: dict[int, np.ndarray] = {}
    cached_turn: int | None = None
    for hold in req.get("holds") or []:
        sha = hold.get("frame")
        raw = by_sha.get(sha) if sha else None
        if raw is None and hold.get("frame_b64"):
            raw = base64.b64decode(hold["frame_b64"].replace("\n", ""), validate=True)
        if not raw:
            continue
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        scale = float(hold.get("grid_scale") or 1.0)
        if DRY:
            found = oracle_vision.green_centroid(frame)
        else:
            q_raw = hold.get("q_meas") or [0, 0, 0, 0, 0, 0]
            q6 = np.asarray([0.0 if v is None else float(v) for v in q_raw[:6]], dtype=float)
            if not np.all(np.isfinite(q6)):
                continue
            frame, turn, scale = oracle_vision.orient_frame(
                frame, q6, K, dist, T, calib_size, hint_turn=cached_turn)
            if turn in (1, 3):
                cached_turn = turn
            upright_by_index[int(hold["index"])] = (frame, scale)
            q6_by_index[int(hold["index"])] = q6
            K_use = K
            if calib_size and len(calib_size) >= 2 and (
                int(frame.shape[1]) != int(calib_size[0]) or int(frame.shape[0]) != int(calib_size[1])
            ):
                import calib as calib_mod
                K_use = calib_mod.scale_K(K, (int(calib_size[0]), int(calib_size[1])),
                                          (int(frame.shape[1]), int(frame.shape[0])))
            found = oracle_vision.detect_tip(
                frame, q6, K_use, dist, T, tip, scale=scale)
        # Always record extracted frame metadata so doc['holds'] preserves the
        # still SHA even when visual tip detection returns None (Issue #12 #5a).
        entry = {
            "uv": ([float(found["uv"][0]), float(found["uv"][1])] if found else None),
            "score": (float(found["score"]) if found else None),
            "detector": (found["detector"] if found else None),
            "image_size": [int(frame.shape[1]), int(frame.shape[0])],
            "grid_scale": round(float(scale), 4),
            "frame": sha,
        }
        detections[str(hold["index"])] = entry

    # Offline post-grasp / transfer verification on pick-and-place sequences:
    # prefer the unobstructed post-park still (checking BOTH pick-zone departure
    # and place-zone arrival so knocked-off-table failures are caught and arm
    # occlusion is eliminated); fall back to Hold 3 if no post-park still exists.
    grasp_verification = None
    targets = req.get("targets") or []
    edge_checks = req.get("grasp_checks") if isinstance(req.get("grasp_checks"), list) else []
    edge_slips = req.get("grasp_slips") if isinstance(req.get("grasp_slips"), list) else []
    failed_edge_check = next(
        (gc for gc in edge_checks if isinstance(gc, dict) and gc.get("grasped") is False),
        None,
    )
    tel_end_t = (
        float(req["telemetry_end_t"])
        if req.get("telemetry_end_t") is not None
        else None
    )
    if failed_edge_check is not None:
        grasp_verification = {
            "grasped": False,
            "confidence": "high",
            "reason": "proprioception_" + str(failed_edge_check.get("reason") or "no_contact"),
            "source": "motor7_proprioception",
            "place_arrived": False,
            "grasp_check": failed_edge_check,
            "telemetry_end_t": tel_end_t,
            "motor7_grasp_checks": edge_checks,
        }
        if edge_slips:
            grasp_verification["motor7_grasp_slips"] = edge_slips
    elif not DRY and req.get("sequence") and targets and 1 in upright_by_index:
        pick_tgt, place_tgt = _first_grasp_release_pair(targets)
        pick_pt = pick_tgt.get("point") if isinstance(pick_tgt, dict) else None
        place_pt = place_tgt.get("point") if isinstance(place_tgt, dict) else None
        if pick_pt and len(pick_pt) >= 3:
            pre_img, pre_scale = upright_by_index[1]
            K_use = K
            if calib_size and len(calib_size) >= 2 and (
                int(pre_img.shape[1]) != int(calib_size[0]) or int(pre_img.shape[0]) != int(calib_size[1])
            ):
                import calib as calib_mod
                K_use = calib_mod.scale_K(K, (int(calib_size[0]), int(calib_size[1])),
                                          (int(pre_img.shape[1]), int(pre_img.shape[0])))
            pick_uv = oracle_vision._project_point(pick_pt, K_use, dist, T)
            place_uv = (oracle_vision._project_point(place_pt, K_use, dist, T)
                        if place_pt and len(place_pt) >= 3 else None)
            pp_sha = req.get("post_park_frame")
            pp_raw = by_sha.get(pp_sha) if pp_sha else None
            pp_img = None
            if pp_raw:
                dec = cv2.imdecode(np.frombuffer(pp_raw, np.uint8), cv2.IMREAD_COLOR)
                if dec is not None:
                    q_park = q6_by_index.get(1) if 1 in q6_by_index else np.zeros(6, dtype=float)
                    pp_img, _tpp, _spp = oracle_vision.orient_frame(
                        dec, q_park, K, dist, T, calib_size, hint_turn=cached_turn)
            place_hold_start = (
                float(place_tgt["hold_t_start"])
                if isinstance(place_tgt, dict) and place_tgt.get("hold_t_start") is not None
                else None
            )
            aborted_before_place = bool(req.get("aborted")) or (
                place_hold_start is not None
                and tel_end_t is not None
                and tel_end_t + 0.25 < place_hold_start
            )
            if aborted_before_place:
                grasp_verification = {
                    "grasped": False,
                    "confidence": "high",
                    "reason": "aborted_before_place",
                    "source": "aborted",
                    "place_arrived": False,
                    "telemetry_end_t": tel_end_t,
                }
            elif pick_uv is not None and pp_img is not None:
                grasp_verification = oracle_vision.verify_grasp(
                    pre_img, pp_img, pick_uv, scale=pre_scale,
                    post_q6=q6_by_index.get(1), K=K_use, dist=dist, T_base_cam=T,
                    place_uv=place_uv)
                grasp_verification["source"] = "post_park"
                grasp_verification["post_park_frame"] = pp_sha
            elif pick_uv is not None and 3 in upright_by_index:
                post_img, _post_scale = upright_by_index[3]
                grasp_verification = oracle_vision.verify_grasp(
                    pre_img, post_img, pick_uv, scale=pre_scale,
                    post_q6=q6_by_index.get(3), K=K_use, dist=dist, T_base_cam=T,
                    place_uv=place_uv)
                grasp_verification["source"] = "hold_3"
            if grasp_verification is not None and edge_checks:
                grasp_verification["motor7_grasp_checks"] = edge_checks
            if grasp_verification is not None and edge_slips:
                grasp_verification["motor7_grasp_slips"] = edge_slips

    out = {"detections": detections}
    if grasp_verification is not None:
        out["grasp_verification"] = grasp_verification
    return out


def embed_frame(body: dict) -> dict:
    still_sha = body.get("still_sha")
    if isinstance(still_sha, str) and still_sha:
        if STORE is None:
            raise ServiceUnavailableError("still_sha requires REBOT_PG_DSN")
        try:
            raw = STORE.get_blob(still_sha)
        except KeyError as exc:
            raise NotFoundError("unknown blob %s" % still_sha) from exc
    else:
        data_b64 = body.get("data_b64")
        if not isinstance(data_b64, str) or not data_b64:
            raise BadRequestError("still_sha or data_b64 is required")
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise BadRequestError("invalid base64 data_b64") from exc
    with _EMBED_LOCK:
        vec = _EMBEDDER.embed(raw)
        return {
            "ok": True,
            "model_id": _EMBEDDER.model_id,
            "name": _EMBEDDER.name,
            "version": _EMBEDDER.version,
            "dim": _EMBEDDER.dim,
            "vector": vec,
        }


def _db_ok() -> bool:
    if STORE is None:
        return False
    try:
        return STORE.scalar("SELECT 1") == 1
    except Exception:  # noqa: BLE001
        return False


def make_handler():
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not ACTIVITY_TOKEN:
                return True
            return hmac.compare_digest(self.headers.get("X-Rebot-Token", ""), ACTIVITY_TOKEN)

        def _read_json(self) -> dict:
            if (self.headers.get("Transfer-Encoding") or "").strip():
                raise BadRequestError("chunked transfer encoding is not supported")
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise BadRequestError("invalid Content-Length") from exc
            if length < 0 or length > MAX_BODY_BYTES:
                raise BadRequestError("payload size %d out of bounds" % length)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = vlm_boundary.strict_json_loads(raw, max_bytes=MAX_BODY_BYTES)
            except (json.JSONDecodeError, ValueError) as exc:
                raise BadRequestError("body is not valid JSON: %s" % exc) from exc
            if not isinstance(parsed, dict):
                raise BadRequestError("JSON body must be an object")
            return parsed

        def do_GET(self):
            if self.path == "/health":
                ok = _db_ok() if DSN else True
                self._send(200 if ok else 503, {
                    "ok": ok, "dry": DRY, "execute": EXECUTE,
                    "dsn": bool(DSN), "db": ok, "planner": PLANNER,
                })
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            try:
                body = self._read_json()
                if self.path == "/embed":
                    self._send(200, embed_frame(body))
                    return
                if self.path == "/extract" and "fragments" in body:
                    self._send(200, extract_stateless(body))
                    return
                if STORE is None:
                    raise ServiceUnavailableError("REBOT_PG_DSN is required for %s" % self.path)
                exec_id = body.get("exec_id")
                if not isinstance(exec_id, str) or not exec_id:
                    raise BadRequestError("exec_id is required")
                if self.path == "/execute":
                    self._send(200, execute(exec_id))
                elif self.path == "/extract":
                    self._send(200, extract(exec_id))
                elif self.path == "/detect":
                    self._send(200, detect(exec_id))
                else:
                    self._send(404, {"error": "not found"})
            except BadRequestError as exc:
                self._send(400, {"error": str(exc)})
            except NotFoundError as exc:
                self._send(404, {"error": str(exc)})
            except ServiceUnavailableError as exc:
                self._send(503, {"error": str(exc)})
            except Exception as exc:  # 5xx -> durable retry/dead-letter
                self._send(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

        def log_message(self, fmt, *args):
            pass

    return Handler


class _ActivityServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    srv = _ActivityServer((args.host, args.port), make_handler())

    def _shutdown(_sig, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print("workflow activity on %s:%d (dsn=%s dry=%s execute=%s)" %
          (args.host, args.port, bool(STORE), DRY, EXECUTE), flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        if STORE is not None:
            STORE.close()


if __name__ == "__main__":
    main()
