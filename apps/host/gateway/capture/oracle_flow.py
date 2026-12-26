"""Post-execution oracle preparation, PG/Python verdict computation, and coverage recording."""
from __future__ import annotations

from pathlib import Path
import asyncio
import json
import logging
import time

import numpy as np

import b601_ik
import calib as calib_mod
import camera as camera_mod
import identify as identify_mod
import locate_target as locator
import mediamtx
import oracle as oracle_mod
import oracle_vision
import pg_bridge
import sweep
import witness

from .common import (
    _cam_slot,
    _hook,
    _normalize_cam,
    _resolve_cam_calibration,
    capture_frame_bytes,
    grab_one,
    materialize_capture_frame,
    planner_call,
    resolve_calibration,
    stream_turn,
    trace_blob,
    trace_event,
    utc_now,
)


def _oracle_grab_frame(app, camera_key="cam1"):
    """One raw still from the configured camera (`cam1` or `cam2`), or None.

    Deliberately not grab_one: mid-playback the oracle must not read the arm's
    pose (the edge is busy commanding it) and must not re-solve the rig from
    the tag -- a still during a hold is evidence, not a calibration.
    """
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)
    if not slot["camera"]:
        return None
    try:
        eye = camera_mod.open_source(slot["camera"])
        try:
            return eye.read()
        finally:
            eye.close()
    except Exception as exc:  # noqa: BLE001 - a missed frame is a missed sample
        logging.info("oracle grab (%s) failed: %s", cam_key, exc)
        return None


async def oracle_prepare(app, plan_id):
    """Pre-execution evidence: one still and the plan's hold windows.

    Returns None on any failure -- the execution proceeds unverified (§8.4).
    Tries Cam 1 first and falls back to Cam 2 when Cam 1 is offline, so
    single-camera Cam 2 operation still gets visual grasp verification.
    """
    try:
        candidates = []
        if app.get("camera"):
            candidates.append(("cam1", app["camera"]))
        if app.get("camera2") and app.get("rig2") is not None:
            candidates.append(("cam2", app["camera2"]))
        if not candidates:
            return None
        store = app.get("pg_store")
        if store is not None:
            raw = await asyncio.to_thread(store.read_plan_blob, plan_id)
            if raw is None:
                return None
            trajectory = json.loads(raw)
        else:
            path = app["out_dir"] / ("%s.json" % plan_id)
            if not path.is_file():
                return None
            trajectory = json.loads(path.read_text(encoding="utf-8"))
        windows = oracle_mod.hold_windows(trajectory.get("waypoints") or [])
        if not windows:
            return None
        # A marker sequence records each target's point and raw IK solution in
        # its provenance; the oracle matches holds to them to measure the IK
        # residual (§7.4). /move plans have no such list -- empty, not an error.
        targets = ((trajectory.get("capture") or {}).get("targets")) or []
        pre = None
        oracle_cam = "cam1"
        for cam_key, cam_url in candidates:
            try:
                pre = await asyncio.to_thread(grab_one, app, cam_url, False, cam_key)
                oracle_cam = cam_key
                break
            except Exception as exc:  # noqa: BLE001
                logging.info("oracle pre-still (%s) unavailable: %s", cam_key, exc)
                pre = None
        if pre is None:
            return None
        pre_bytes = await asyncio.to_thread(capture_frame_bytes, app, pre["id"])
        if pre_bytes is None:
            return None
        # cv2 reads a path: the scratch materialization of the PG blob (PG mode)
        # or the capture file (file mode). The authoritative copy is the blob.
        frame_path = await asyncio.to_thread(materialize_capture_frame, app, pre["id"])
        if store is None:
            directory = app["oracle_dir"] / plan_id
            await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread((directory / "pre.jpg").write_bytes, pre_bytes)
        prep = {
            "plan_id": plan_id,
            "camera": oracle_cam,
            "windows": windows,
            "waypoints": trajectory.get("waypoints") or [],
            "targets": targets,
            "pre_capture": pre["id"],
            "pre_frame_path": str(frame_path),
            "pre_blob": await trace_blob(app, pre_bytes),
            # Wherever a capture path ran, its witness report is persisted.
            "witness": pre.get("verification"),
            "holds": {},
            "started": time.monotonic(),
        }
        # No live hold grabs: hold stills are extracted offline from the
        # executed-trajectory recording by the durable workflow. The pre-still
        # and the hold windows are still captured here for the coverage/legacy
        # paths that finish synchronously.
        return prep
    except Exception as exc:  # noqa: BLE001 - the oracle never fails /execute
        logging.warning("oracle prep for %s failed: %s", plan_id, exc)
        return None


# The detector lives in one module so the isolated workflow activity can run it
# without importing this aiohttp server (camera, routes, LLM client). Keep the
# old name for the selftest and the synchronous Python oracle path.
_oracle_detect = oracle_vision.detect_tip


def _oracle_tool_tip(app, rig):
    """The fitted flange-to-tip vector, or the configured offset along -z.

    plan_to_target aims `tip = gripper_end - [0, 0, tip_offset_m]`; the rig's
    fitted tip_offset is the measured version of the same vector.
    """
    if rig is not None and float(np.linalg.norm(rig.tip_offset)) > 1e-6:
        return np.asarray(rig.tip_offset, dtype=float)
    return np.array([0.0, 0.0, -float(app["tip_m"])])


async def _oracle_pg_compute(app, prep, samples, doc, K, dist, rig, t_tip, turn):
    """PG mode: detect each hold's tip (OpenCV, isolated here in the capture
    process), then let the substrate compute the residuals + verdict
    (oracle_compute). Returns True if it populated doc; False -> Python path."""
    mirror = app.get("pg_mirror")
    if mirror is None or rig is None:
        return False
    import cv2
    store = mirror.store
    urdf = await asyncio.to_thread(store.read_robot_urdf, app.get("arm_id", "b601"))
    if not urdf:
        return False
    detections = {}
    for window in prep["windows"]:
        shot = prep["holds"].get(window["index"])
        inside = [s for s in samples
                  if window["t_start"] - 1e-6 <= float(s.get("t", -1)) <= window["t_end"] + 1e-6]
        if not shot or not inside:
            continue
        q_meas = np.mean([s["meas"] for s in inside], axis=0)[:6]
        frame = await asyncio.to_thread(cv2.imread, shot["path"])
        if frame is None:
            continue
        oracle_cam = _normalize_cam(prep.get("camera"))
        calib_path = _resolve_cam_calibration(app, oracle_cam)
        frame, calib_g, _turn = locator.upright_frame(calib_path, frame, turn)
        found = await asyncio.to_thread(
            _oracle_detect, frame, q_meas, K, dist,
            np.asarray(rig.T_base_cam, dtype=float), t_tip, calib_g.scale)
        if found:
            detections[str(window["index"])] = dict(
                found, image_size=[int(frame.shape[1]), int(frame.shape[0])],
                grid_scale=round(float(calib_g.scale), 4), frame=shot["blob"])
    kp_spec = sweep.KP_DEFAULT
    tel = doc.get("telemetry") or {}
    if isinstance(tel.get("kp"), dict):
        kp_spec = ",".join("%d:%s" % (m, tel["kp"][str(m)])
                           for m in range(1, 7) if str(m) in tel["kp"])
    doc_extra = {k: doc[k] for k in (
        "telemetry", "stream_turn", "tag_reprojection_px", "witness", "landscape",
        "pre_image_size", "pre_grid_scale", "plan_id", "created", "session",
        "pre_capture", "pre_frame") if k in doc}
    K_flat = [float(v) for row in np.asarray(K, dtype=float).reshape(3, 3) for v in row]
    T_flat = [float(v) for v in np.asarray(rig.T_base_cam, dtype=float).reshape(-1)]
    dist_flat = [float(v) for v in np.asarray(dist, dtype=float).reshape(-1)]
    tip_flat = [float(v) for v in np.asarray(t_tip, dtype=float).reshape(-1)]

    def _call():
        return store.oracle_compute(
            urdf, prep["waypoints"], samples, prep.get("targets") or [], detections,
            K_flat, dist_flat, T_flat, tip_flat, kp_spec, doc_extra,
            arm_id=app.get("arm_id", "b601"),
        )
    res = await asyncio.to_thread(_call)
    doc["holds"] = res["holds"]
    doc["verdict"] = res["verdict"]
    if res.get("max_radius_m"):
        doc["max_radius_m"] = res["max_radius_m"]
    return True


async def oracle_finish(app, prep, sid):
    """Post-execution verification: telemetry + FK + pixels -> the oracle doc.

    Runs after /execute returned, as a background task. Every step is wrapped:
    the worst outcome is a doc with an `error` field, never a failed execution
    (§8.4). Nothing here moves the arm.
    """
    plan_id = prep["plan_id"]
    doc = {"plan_id": plan_id, "created": utc_now(), "session": sid or None,
           "pre_capture": prep["pre_capture"], "pre_frame": prep["pre_blob"],
           "witness": prep.get("witness"), "holds": [], "telemetry": None,
           "verdict": None}
    try:
        import cv2

        # Item 5: in PG mode read telemetry straight from the substrate (skip planner HTTP hop).
        telemetry = None
        if app.get("pg_store") is not None:
            telemetry = await asyncio.to_thread(app["pg_store"].read_telemetry_doc, plan_id)
        if telemetry is None:
            status, payload = await _hook("planner_call", planner_call)(app, "/telemetry/" + plan_id, {},
                                                 timeout=30, method="GET", sid=sid)
            telemetry = payload.get("telemetry") if status == 200 else None
        if telemetry:
            doc["telemetry"] = {key: telemetry.get(key) for key in
                                ("version", "abort", "gripper_stall", "gripper_contacts",
                                 "grasp_checks", "grasp_slips",
                                 "tick", "follow_error_max", "kp", "kd")}
        samples = (telemetry or {}).get("samples") or []

        oracle_cam = _normalize_cam(prep.get("camera"))
        oracle_slot = _cam_slot(app, oracle_cam)
        calib_path = _resolve_cam_calibration(app, oracle_cam)
        calibration = calib_mod.load(calib_path)
        rig = oracle_slot["rig"]
        K = np.asarray(calibration.K, dtype=float)
        dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
        pre_image = cv2.imread(prep["pre_frame_path"])
        turn = _hook("stream_turn", stream_turn)(app, calibration,
                           (pre_image.shape[1], pre_image.shape[0])
                           if pre_image is not None else None,
                           camera_key=oracle_cam)
        measured = oracle_slot["measured_turn"]
        doc["camera"] = oracle_cam
        doc["stream_turn"] = ({"turns": int(measured["turns"]), "source": "measured",
                               "error_px": round(float(measured["error_px"]), 2)}
                              if measured else
                              {"turns": turn, "source": "phone" if turn is not None else "shape"})
        # The tag reprojection error measure_stream_turn already computed, and
        # a fresh witness check on the pre-still wherever the capture path ran.
        if measured:
            doc["tag_reprojection_px"] = round(float(measured["error_px"]), 2)
        if pre_image is not None:
            doc["landscape"] = bool(pre_image.shape[1] > pre_image.shape[0])
            # Templates and the witness live in the calibration grid: turn the
            # pre-still back the same way the hold frames are turned.
            pre_image, _pre_calib, _pre_turn = locator.upright_frame(
                calib_path, pre_image, turn)
            doc["pre_image_size"] = [int(pre_image.shape[1]), int(pre_image.shape[0])]
            doc["pre_grid_scale"] = round(float(_pre_calib.scale), 4)
            if oracle_slot["witness"] is not None and doc["witness"] is None:
                try:
                    doc["witness"] = witness.check(oracle_slot["witness"], pre_image,
                                                   max_drift_px=app["witness_max_px"])
                except witness.WitnessError as exc:
                    doc["witness"] = {"error": str(exc)}
        t_tip = _oracle_tool_tip(app, rig)
        kp = sweep.kp_vector()
        if telemetry and isinstance(telemetry.get("kp"), dict):
            try:
                kp = np.asarray([float(telemetry["kp"][str(m)]) for m in range(1, 7)])
            except (KeyError, TypeError, ValueError):
                pass

        pg_handled = await _oracle_pg_compute(app, prep, samples, doc, K, dist, rig, t_tip, turn)
        matched = (oracle_mod.match_hold_targets(prep["windows"], prep.get("targets"))
                   if not pg_handled else [])
        for position, window in enumerate(prep["windows"] if not pg_handled else []):
            hold = {"index": window["index"], "t_start": window["t_start"],
                    "t_end": window["t_end"]}
            target = matched[position] if position < len(matched) else None
            inside = [s for s in samples
                      if window["t_start"] - 1e-6 <= float(s.get("t", -1))
                      <= window["t_end"] + 1e-6]
            tip_meas = None
            if inside:
                q_cmd = np.mean([s["cmd"] for s in inside], axis=0)
                q_meas = np.mean([s["meas"] for s in inside], axis=0)
                hold["q_cmd"] = [float(v) for v in q_cmd]
                hold["q_meas"] = [float(v) for v in q_meas]
                hold["hold_error_rad"] = [float(v) for v in (q_meas - q_cmd)]
                hold["hold_error_max_rad"] = float(np.max(np.abs(q_meas - q_cmd)))
                try:
                    hold["sag_rad"] = [float(v) for v in sweep.gravity_sag(q_cmd[:6], kp)]
                except ValueError:
                    pass
                fk_cmd = await _hook("planner_call", planner_call)(app, "/fk", {"q": hold["q_cmd"]},
                                            timeout=30, sid=sid)
                fk_meas = await _hook("planner_call", planner_call)(app, "/fk", {"q": hold["q_meas"]},
                                             timeout=30, sid=sid)
                tip_cmd = (fk_cmd[1].get("tip_m") if fk_cmd[0] == 200 else None)
                tip_meas = (fk_meas[1].get("tip_m") if fk_meas[0] == 200 else None)
                hold["tip_fk_cmd"] = tip_cmd
                hold["tip_fk_meas"] = tip_meas
                if tip_cmd and tip_meas:
                    hold["tip_error_mm"] = round(1000.0 * float(np.linalg.norm(
                        np.asarray(tip_meas) - np.asarray(tip_cmd))), 3)
                # The FK bridge (§7.4): with the marker's raw IK solution on
                # tape, the solver's residual and the net placement are measured
                # against the REQUESTED point, separately from the hold error.
                if target is not None:
                    hold["target_point"] = target.get("point")
                    flange_point = target.get("flange_point")
                    hold["flange_point"] = flange_point
                    q_ik = target.get("q_ik")
                    if isinstance(q_ik, (list, tuple)) and len(q_ik) >= 6:
                        hold["q_ik"] = [float(v) for v in q_ik[:6]]
                        fk_ik = await _hook("planner_call", planner_call)(app, "/fk",
                                                   {"q": hold["q_ik"] + [0.0]},
                                                   timeout=30, sid=sid)
                        tip_ik = (fk_ik[1].get("tip_m") if fk_ik[0] == 200 else None)
                        hold["tip_fk_ik"] = tip_ik
                        if tip_ik and flange_point:
                            hold["ik_residual_mm"] = round(1000.0 * float(np.linalg.norm(
                                np.asarray(tip_ik) - np.asarray(flange_point))), 3)
                        if tip_meas and flange_point:
                            hold["placement_mm"] = round(1000.0 * float(np.linalg.norm(
                                np.asarray(tip_meas) - np.asarray(flange_point))), 3)
                        if tip_meas and tip_ik:
                            hold["z_error_mm"] = round(1000.0 * (float(tip_meas[2]) - float(tip_ik[2])), 3)
            shot = prep["holds"].get(window["index"])
            if shot and rig is not None and tip_meas:
                frame = cv2.imread(shot["path"])
                if frame is not None:
                    frame, calibration, _turn = locator.upright_frame(
                        resolve_calibration(app), frame, turn)
                    K = np.asarray(calibration.K, dtype=float)
                    dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
                    # The grid this hold was measured on: a bandwidth drop can
                    # rescale the stream between the pre-still and any hold.
                    hold["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
                    hold["grid_scale"] = round(float(calibration.scale), 4)
                    # The point the detector looks for: FK tip plus the tool
                    # offset, in the base frame (locate_target.project).
                    rotation = b601_ik.forward(np.asarray(hold["q_meas"][:6]))[:3, :3]
                    point = np.asarray(tip_meas, dtype=float) + rotation @ t_tip
                    predicted = locator.project(K, rig.T_base_cam, point, dist)
                    hold["predicted_tip_px"] = (list(predicted) if predicted else None)
                    found = await asyncio.to_thread(
                        _oracle_detect, frame, np.asarray(hold["q_meas"][:6]),
                        K, dist, np.asarray(rig.T_base_cam, dtype=float), t_tip,
                        calibration.scale)
                    hold["detected_tip_px"] = found["uv"] if found else None
                    hold["detector"] = found["detector"] if found else None
                    hold["detector_score"] = found["score"] if found else None
                    hold["frame"] = shot["blob"]
                    if found and predicted:
                        error_px = float(np.hypot(found["uv"][0] - predicted[0],
                                                  found["uv"][1] - predicted[1]))
                        hold["pixel_error_px"] = round(error_px, 2)
                        mm_per_px = witness.millimetres_per_pixel(rig, K, point=point)
                        hold["pixel_error_mm"] = (round(error_px * mm_per_px, 2)
                                                  if mm_per_px else None)
            doc["holds"].append(hold)

        # Post-execution still: the arm is back at park (the board's one-shot
        # semantics), out of the way. The pre/post difference around each
        # destination is a secondary placement signal, not ground truth.
        post = await asyncio.to_thread(_hook("_oracle_grab_frame", _oracle_grab_frame), app)
        if post is not None:
            ok, buffer = cv2.imencode(".jpg", post, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                data = buffer.tobytes()
                mirror = app.get("pg_mirror")
                if mirror is not None:
                    try:
                        await asyncio.to_thread(
                            mirror.mirror_still, plan_id, data, "post_exec",
                            app.get("arm_id", "b601"))
                    except Exception as exc:  # noqa: BLE001
                        logging.warning("post still catalog for %s failed: %s", plan_id, exc)
                else:
                    await asyncio.to_thread(
                        (app["oracle_dir"] / plan_id / "post.jpg").write_bytes, data)
                doc["post_frame"] = await trace_blob(app, data)
            if pre_image is not None:
                post_upright, _calib, _turn = locator.upright_frame(
                    resolve_calibration(app), post, turn)
                pre_gray = cv2.cvtColor(pre_image, cv2.COLOR_BGR2GRAY)
                post_gray = cv2.cvtColor(post_upright, cv2.COLOR_BGR2GRAY)
                # A bandwidth drop between the two stills is a uniform rescale:
                # put the post on the pre's grid instead of dropping the diff.
                if pre_gray.shape != post_gray.shape and calib_mod.same_shape(
                        (pre_gray.shape[1], pre_gray.shape[0]),
                        (post_gray.shape[1], post_gray.shape[0])):
                    post_gray = cv2.resize(post_gray,
                                           (pre_gray.shape[1], pre_gray.shape[0]),
                                           interpolation=cv2.INTER_AREA)
                if pre_gray.shape == post_gray.shape:
                    for hold in doc["holds"]:
                        pixel = hold.get("predicted_tip_px")
                        if not pixel:
                            continue
                        # The prediction is on the hold's grid; the diff is on
                        # the pre-still's. They differ only by a uniform scale.
                        hold_size = hold.get("image_size")
                        factor = (pre_gray.shape[1] / float(hold_size[0])
                                  if hold_size else 1.0)
                        u, v = int(pixel[0] * factor), int(pixel[1] * factor)
                        half = 40
                        box_pre = pre_gray[max(0, v - half):v + half,
                                           max(0, u - half):u + half]
                        box_post = post_gray[max(0, v - half):v + half,
                                             max(0, u - half):u + half]
                        if box_pre.size and box_pre.shape == box_post.shape:
                            hold["pre_post_diff"] = round(float(np.mean(
                                cv2.absdiff(box_pre, box_post))), 2)
        if not pg_handled:
            radii = [float(np.hypot(h["tip_fk_cmd"][0], h["tip_fk_cmd"][1]))
                     for h in doc["holds"] if h.get("tip_fk_cmd")]
            if radii:
                doc["max_radius_m"] = round(max(radii), 4)
            doc["verdict"] = oracle_mod.attribute(doc)
        mirror = app.get("pg_mirror")
        if mirror is not None:
            # PG mode: the verdict doc is persisted to the substrate only. The
            # plan and telemetry are already there (the planner persists them).
            def _mirror_oracle():
                arm_id = app.get("arm_id", "b601")
                mirror.store.ensure_arm(arm_id)
                rig_fp = rig.fingerprint if rig is not None else None
                if sid:
                    mirror.store.create_episode(sid, mirror.workspace_id, [arm_id], kind="execution")
                mirror.mirror_oracle(plan_id, arm_id, doc, rig_fingerprint=rig_fp)
            try:
                await asyncio.to_thread(_mirror_oracle)
            except Exception as exc:  # noqa: BLE001 - the oracle never breaks /execute (§8.4)
                logging.warning("oracle persist for %s failed: %s", plan_id, exc)
        else:
            await asyncio.to_thread(
                (app["oracle_dir"] / ("%s.json" % plan_id)).write_text,
                json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=doc["verdict"],
                          holds=len(doc["holds"]),
                          telemetry=bool(telemetry), error=None)
        try:
            if app.get("pg_mirror") is None:
                identify_mod.update_accuracy_map(app["accuracy_map_path"], doc, rig=rig)
        except Exception as exc:  # noqa: BLE001
            logging.warning("accuracy map update for %s failed: %s", plan_id, exc)
        try:
            # In PG mode mirror_oracle already updated learning.monitor_state via SQL monitor_observe;
            # keep the in-process TriggerMonitor mirrored for immediate local reads.
            app["identify_monitor"].observe(doc, rig=app.get("rig"))
        except Exception as exc:  # noqa: BLE001
            logging.warning("identify monitor for %s failed: %s", plan_id, exc)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the oracle never fails /execute
        logging.warning("oracle for %s failed: %s", plan_id, exc)
        doc["error"] = "%s: %s" % (type(exc).__name__, exc)
        try:
            mirror = app.get("pg_mirror")
            if mirror is not None:
                def _mirror_error():
                    arm_id = app.get("arm_id", "b601")
                    mirror.store.ensure_arm(arm_id)
                    if sid:
                        mirror.store.create_episode(sid, mirror.workspace_id, [arm_id], kind="execution")
                    mirror.mirror_oracle(plan_id, arm_id, doc)
                await asyncio.to_thread(_mirror_error)
            else:
                await asyncio.to_thread(
                    (app["oracle_dir"] / ("%s.json" % plan_id)).write_text,
                    json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=None,
                              holds=len(doc["holds"]), error=doc["error"])
        except Exception as inner:  # noqa: BLE001 - not even the report is fatal
            logging.warning("oracle report for %s failed: %s", plan_id, inner)


def _start_coverage_recording(app):
    """Record the coverage excursion so its holds are extractable offline.

    Coverage moves are not the durable /execute path (they are driven by the
    identify session), so this function owns the recording window. A missing
    MediaMTX is reported and the run proceeds: motion is gated by the planner,
    evidence is additive (§8.4).
    """
    path = mediamtx.path_from_camera(app["camera"])
    if not path:
        return None, None
    try:
        recorder = mediamtx.Recorder(app["mediamtx_api"], path=path,
                                     recordings=app["recordings"])
        recorder.enable()
        started = time.time()
        time.sleep(0.2)
        return recorder, started
    except Exception as exc:  # noqa: BLE001 - a missing recorder costs evidence only
        logging.warning("coverage recording unavailable: %s", exc)
        return None, None


def _finish_coverage_recording(app, recorder, record_wall, episode, play_wall):
    if recorder is None or record_wall is None:
        return None
    try:
        recorder.disable()
        time.sleep(0.5)
        # mediamtx.Recorder.segments() already subtracts 2.0 s internally.
        segments = recorder.segments(since=record_wall)
        if not segments:
            return None
        store = app["pg_store"]
        import cv2

        blobs, durations, paths = [], [], []
        first_start = None
        for segment in segments:
            p = Path(segment.path)
            blobs.append(p.read_bytes())
            cap = cv2.VideoCapture(str(p))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
                duration = float(frames) / float(fps) if fps > 0 and frames > 0 else 10.0
            finally:
                cap.release()
            durations.append(duration)
            paths.append(p)
            if first_start is None:
                first_start = float(segment.start)
        store.ingest_episode_segments(
            episode, app.get("pg_workspace", "default"), app.get("arm_id", "b601"),
            blobs, durations, codec="mp4")
        for p in paths:
            try:
                p.unlink()
            except OSError:
                pass
        return float(play_wall - (first_start if first_start is not None else play_wall))
    except Exception as exc:  # noqa: BLE001 - evidence loss is reported, not fatal
        logging.warning("coverage recording ingest failed: %s", exc)
        return None


async def _recorded_coverage_oracle(app, plan_id, episode, t_offset, sid):
    """Adopt a coverage execution and run the SQL coverage graph offline.

    The graph is `coverage_workflow_start` (0022): adopt -> extract -> store
    stills -> detect -> finalize. Capture only starts/awaits it and records the
    trace event; the extract/detect decisions and the learning fold are SQL.
    """
    pg_bridge.ensure_substrate_path()
    import execute_workflow

    store = app["pg_store"]
    arm = app.get("arm_id", "b601")
    outcome = await asyncio.to_thread(
        execute_workflow.start_coverage_workflow,
        store, plan_id, plan_id, arm, episode, float(t_offset),
        app["workflow_url"], app.get("pg_workspace", "default"), 300,
        "coverage:" + plan_id)
    receipt = outcome.get("receipt") or {}
    doc = receipt.get("doc") or {}
    try:
        app["identify_monitor"].observe(doc, rig=app.get("rig"))
        mirror = app.get("pg_mirror")
        if mirror is not None:
            mirror.mirror_monitor(
                arm, ewma_pixel_error_mm=app["identify_monitor"].ewma,
                ewma_tag_rms_px=app["identify_monitor"].tag_baseline,
                last_doc={"proposals": app["identify_monitor"].proposals})
    except Exception as exc:  # noqa: BLE001
        logging.warning("coverage monitor for %s failed: %s", plan_id, exc)
    await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=receipt.get("verdict"),
                      holds=int(receipt.get("holds") or 0),
                      source="durable_offline_extract", error=receipt.get("error"))
    return doc
