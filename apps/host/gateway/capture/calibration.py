"""Extrinsics sweep calibration, accuracy/sag identification hillclimb, and pose-tag capture routes."""
from __future__ import annotations

from pathlib import Path
import asyncio
import base64
import json
import logging
import os
import time

from aiohttp import web
import numpy as np

import auto_calibrate
import base_marker
import calib as calib_mod
import camera as camera_mod
import extrinsics
import identify as identify_mod
import locate_target as locator
import mediamtx
import sweep
import witness

from .common import (
    CAPTURE_ID,
    UprightEye,
    _accuracy_map,
    _cam_slot,
    _hook,
    _is_camera_url,
    _normalize_cam,
    _pg_mirror_rig,
    check_camera_override,
    get_stop_epoch,
    grab_one,
    new_plan_id,
    planner_call,
    resolve_calibration,
    stream_turn,
    trace_event,
    utc_now,
)
from .oracle_flow import (
    _finish_coverage_recording,
    _oracle_tool_tip,
    _recorded_coverage_oracle,
    _start_coverage_recording,
    oracle_finish,
    oracle_prepare,
)


class _StopAbortedError(RuntimeError):
    """Raised when an E-Stop advances stop_epoch before or during calibration/coverage motion."""


class _StopGuardedArm:
    """Proxy around `ArmGateway` that aborts before dispatching `/move` if E-Stop fired."""

    def __init__(self, inner, app, start_epoch: int) -> None:
        self._inner = inner
        self._app = app
        self._start_epoch = int(start_epoch)

    def _check_stop(self) -> None:
        if get_stop_epoch(self._app) != self._start_epoch:
            raise _StopAbortedError("aborted by E-Stop")

    def move(self, *args, **kwargs):
        self._check_stop()
        return self._inner.move(*args, **kwargs)

    def move_sequence(self, *args, **kwargs):
        self._check_stop()
        return self._inner.move_sequence(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def click_for(app, capture_id, u, v):
    """The tap the sweep starts from: a capture id and a pixel on the tool tip."""
    capture_id = str(capture_id or "")
    if not CAPTURE_ID.match(capture_id):
        raise web.HTTPBadRequest(text="'capture' must be a capture id")
    directory = Path(app["captures"]) / capture_id
    store = app.get("pg_store")
    if store is not None:
        meta = store.read_capture_meta(capture_id)
        if meta is None:
            raise web.HTTPNotFound(text="no capture %s" % capture_id)
        # The detector reads a file path: materialize the PG blob into the cache.
        frame_path = directory / "frame.jpg"
        if not frame_path.is_file():
            data = store.read_capture_frame(capture_id)
            if data is None:
                raise web.HTTPNotFound(text="capture %s has no frame" % capture_id)
            directory.mkdir(parents=True, exist_ok=True)
            frame_path.write_bytes(data)
    else:
        meta_path = directory / "meta.json"
        if not meta_path.is_file():
            raise web.HTTPNotFound(text="no capture %s" % capture_id)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pose = (meta.get("server") or {}).get("pose") or {}
    q = pose.get("q")
    if not isinstance(q, list) or len(q) < 6:
        raise web.HTTPUnprocessableEntity(
            text="capture %s has no pose: take it with /capture/pose" % capture_id)
    width, height = (meta.get("image_size") or [0, 0])[:2]
    u, v = float(u), float(v)
    if not (0.0 <= u <= float(width) and 0.0 <= v <= float(height)):
        raise web.HTTPUnprocessableEntity(
            text="the tap (%.0f, %.0f) is outside the %dx%d frame" % (u, v, width, height))
    return {"q": [float(value) for value in q[:6]], "uv": (u, v),
            # The tap's own pixels are the gripper's appearance, so the detector
            # has a model of the thing it is looking for, not just a ray.
            "image": str(directory / "frame.jpg")}


def run_sweep(app, camera_url, calibration_path, body):
    """Drive the arm, take the stills, fit, verify, maybe write -- off the loop.

    Runs in a worker thread: it is minutes of blocking HTTP to the gateway plus
    OpenCV work, and holding the event loop would freeze the phone page's
    WebRTC relay for the whole sweep.
    """
    start_epoch = get_stop_epoch(app)

    def note(pose, phase):
        app["progress"] = {"pose": int(pose), "of": len(sweep.POSES), "phase": phase,
                           "started": app["calibration_started"]}

    click = None
    if body.get("capture") and body.get("u") is not None and body.get("v") is not None:
        click = click_for(app, body["capture"], body.get("u"), body.get("v"))
    marker = body.get("marker") or app.get("marker")
    if click is None and not marker:
        raise auto_calibrate.AutoError(
            "a sweep needs either a tap ('capture', 'u', 'v') or a base marker: set "
            "REBOT_MARKER_AT once the tag is pasted on the plate")

    # latency=0: the sweep records continuously and picks its frames afterwards,
    # so draining the stream would only throw away frames it could have used.
    eye = camera_mod.open_source(camera_url, latency=0.0)
    try:
        probe = eye.read()
        base = calib_mod.load(calibration_path)
        turn = _hook("stream_turn", stream_turn)(app, base, (probe.shape[1], probe.shape[0]))
        probe, calibration, turn = locator.upright_frame(
            calibration_path, probe, turn)
        if turn:
            # Every frame the sweep reads has to be in the same orientation as
            # the probe, or the tip pixels and the tag would be measured against
            # one grid and fitted with another.
            eye = UprightEye(eye, turn)
            logging.info("sweep: frames turned back by %d quarter turn(s)", turn)
        options = auto_calibrate.Options(
            plane_z=float(body.get("plane_z", app["plane_z"])),
            settle_s=float(body.get("settle", 0.5)),
            background=str(body["background"]) if body.get("background") else "median",
            click=click,
            marker=marker,
        )
        arm = _StopGuardedArm(
            auto_calibrate.ArmGateway(app["planner"], app["planner_token"]),
            app,
            start_epoch,
        )
        # The sweep is recorded by MediaMTX, so the camera must be its stream:
        # a USB device or a snapshot URL has no path to record.
        path = mediamtx.path_from_camera(camera_url)
        if not path:
            raise auto_calibrate.AutoError(
                "the sweep is recorded by MediaMTX, so REBOT_CAMERA must be its RTSP path "
                "(rtsp://mediamtx:8554/phone); %r cannot be recorded" % camera_url)
        recorder = mediamtx.Recorder(app["mediamtx_api"], path=path,
                                     recordings=app["recordings"])
        if get_stop_epoch(app) != start_epoch:
            raise _StopAbortedError("aborted by E-Stop")
        result = auto_calibrate.run(arm, eye, calibration, options, app["captures"],
                                    recorder=recorder, mount="fixed", progress=note,
                                    turn=turn)
    finally:
        eye.close()

    rig_path = app["calib"] / ("extrinsics-%s.json" % result.fit.rig.mount)
    _rig, verdict, written = auto_calibrate.commit(
        result, calibration, options, rig_path,
        calib_path=str(calibration_path), mount="fixed")
    payload = auto_calibrate.report(result, verdict)
    payload["written"] = str(written) if written else None
    return payload


async def handle_calibrate(request: web.Request) -> web.Response:
    """`POST /calibrate/extrinsics` -- one call, eight poses, a rig or a refusal.

    This moves the arm without a human at the panel, so it needs the same two
    gates as an execution (the host's `--execute` and the edge's
    `--allow-execute`) plus an explicit `confirm`: a stray POST must not start a
    sweep.
    """
    app = request.app
    if os.environ.get("REBOT_SHADOW", "0") == "1":
        raise web.HTTPForbidden(text="the calibration sweep moves the arm and is disabled in REBOT_SHADOW=1 mode")
    if not app["execute"]:
        raise web.HTTPForbidden(text="the calibration sweep moves the arm: start the capture "
                                    "server with REBOT_EXECUTE=1 and the edge with "
                                    "--allow-execute")
    if not app["camera"]:
        raise web.HTTPUnprocessableEntity(text="no camera: set REBOT_CAMERA or pass camera=")
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if body.get("confirm") is not True:
        raise web.HTTPBadRequest(text='send {"confirm": true}: this moves the arm through %d poses'
                                      % len(sweep.POSES))
    marker = body.get("marker") or app.get("marker")
    if not marker:
        for field in ("capture", "u", "v"):
            if body.get(field) is None:
                raise web.HTTPBadRequest(
                    text="starting a sweep needs 'capture', 'u' and 'v' (one still with the tool "
                         "tip tapped in it), or a base marker: paste the tag and set "
                         "REBOT_MARKER_AT")
    if app["calibrating"]:
        return web.json_response({"ok": False, "error": "a calibration sweep is already running"},
                                 status=409)

    calibration_path = resolve_calibration(app, body.get("calib"))
    camera_url = body.get("camera") or app["camera"]
    check_camera_override(app, camera_url)

    app["calibrating"] = True
    app["progress"] = {"pose": 0, "of": len(sweep.POSES), "phase": "starting",
                       "started": time.time()}
    app["calibration_started"] = app["progress"]["started"]
    app["last_calibration"] = {"state": "running", "started": utc_now(), "camera": camera_url}
    try:
        payload = await asyncio.to_thread(run_sweep, app, camera_url, calibration_path, body)
    except _StopAbortedError as error:
        logging.warning("calibration aborted by E-Stop: %s", error)
        app["last_calibration"] = {"state": "stopped", "error": str(error), "at": utc_now()}
        return web.json_response({"ok": False, "stopped": True, "error": str(error)}, status=409)
    except (auto_calibrate.AutoError, camera_mod.CameraError,
            extrinsics.ExtrinsicsError) as error:
        logging.warning("calibration refused: %s", error)
        app["last_calibration"] = {"state": "failed", "error": str(error), "at": utc_now()}
        return web.json_response({"ok": False, "error": str(error)}, status=422)
    except Exception as error:      # noqa: BLE001 - a sweep must not kill the server
        logging.exception("calibration crashed")
        app["last_calibration"] = {"state": "failed", "at": utc_now(),
                                   "error": "%s: %s" % (type(error).__name__, error)}
        return web.json_response({"ok": False, "error": "%s: %s"
                                  % (type(error).__name__, error)}, status=500)
    finally:
        app["calibrating"] = False
        app["progress"] = None

    app["last_calibration"] = {"state": "ok" if payload["ok"] else "refused",
                               "at": utc_now(), "verification": payload.get("verification")}
    if payload["ok"] and payload.get("written"):
        # Use it now, not after a restart: the next tap should be on the new rig.
        try:
            rig = extrinsics.load_rig(payload["written"])
        except extrinsics.ExtrinsicsError as error:
            logging.warning("calibration wrote %s but it could not be loaded: %s",
                            payload["written"], error)
        else:
            app["rig"] = rig
            app["measured_turn"] = None
            app["extrinsics_path"] = payload["written"]
            await asyncio.to_thread(_pg_mirror_rig, app, rig)
            try:
                app["witness"] = witness.load_for(rig, Path(payload["written"]).parent)
            except witness.WitnessError as error:
                logging.warning("the new rig has no usable witness: %s", error)
                app["witness"] = None
        logging.info("calibration wrote %s", payload.get("written"))
    return web.json_response(payload, status=200 if payload["ok"] else 422)


async def handle_calibrate_status(request: web.Request) -> web.Response:
    """`GET /calibrate` -- is a sweep running, and how did the last one end?"""
    app = request.app
    return web.json_response({
        "ok": True,
        "running": bool(app["calibrating"]),
        "progress": app["progress"],
        "camera": app["camera"],
        "execute": app["execute"],
        "sweep": {"poses": len(sweep.POSES), "home": list(sweep.HOME),
                  "seconds": round(sweep.sweep_seconds())},
        "last": app["last_calibration"],
        # The base marker, when one is configured: a capture can then solve the
        # rig from the tag, and a sweep can start without asking for a tap.
        "marker": app["marker"],
        "rig": (None if app["rig"] is None else app["rig"].provenance()),
    })


def run_refit(app, camera_url, calibration_path, body):
    """One tag-rig refit, off the loop (§7.3a). NO ARM MOTION, no recorder.

    Repeated stills of the base tag, each gated by `verify_marker`; the survivors
    are averaged into a candidate that a held-out capture must still reproject.
    The camera is the only thing this session touches, so it needs no execute
    gate and no MediaMTX recording -- the arm pose is read once, for the witness.
    """
    def note(index, phase):
        app["progress"] = {"pose": int(index), "of": app.get("identify_of", 0),
                           "phase": phase, "started": app["calibration_started"]}

    eye = camera_mod.open_source(camera_url, latency=0.0)
    try:
        probe = eye.read()
        base = calib_mod.load(calibration_path)
        turn = _hook("stream_turn", stream_turn)(app, base, (probe.shape[1], probe.shape[0]))
        probe, calibration, turn = locator.upright_frame(calibration_path, probe, turn)
        if turn:
            eye = UprightEye(eye, turn)
        captures = int(body.get("captures", 5))
        holdout = int(body.get("holdout", 1))
        app["identify_of"] = captures + holdout
        q = None
        try:
            arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
            q = arm.pose().get("q")       # for the mount witness, not for motion
        except auto_calibrate.AutoError as error:
            logging.warning("the refit has no arm pose for its witness: %s", error)
        return identify_mod.refit_session(
            eye, calibration, app["marker"], app["calib"],
            plane_z=float(body.get("plane_z", app["plane_z"])), mount="fixed",
            captures=captures, holdout=holdout,
            settle_s=float(body.get("settle", 0.4)), progress=note, q=q)
    finally:
        eye.close()


async def run_coverage(app, body, sid):
    """One gated coverage excursion (§7.4): motion to MEASURE, never to fit.

    The oracle hooks are async and the motion is blocking, so the orchestration
    lives here rather than in identify.py (which stays pure policy). The order
    matters: a dry run makes the gateway build and persist the trajectory, so
    `oracle_prepare` reads the REAL hold windows and schedules each grab at a
    window's midpoint -- the same latency argument `sweep_video.select` makes.
    Only then does the arm move, through the gateway's existing /move check chain.

    A run whose oracle cannot prepare is refused: motion without measurement
    teaches nothing, and the point of coverage is the measurements.
    """
    start_epoch = get_stop_epoch(app)
    rig = app["rig"]
    if rig is None:
        raise identify_mod.IdentifyError("coverage measures against a rig: capture the base "
                                         "marker first")
    arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
    map_doc = await asyncio.to_thread(_accuracy_map, app)
    tip = _oracle_tool_tip(app, rig)
    start = await asyncio.to_thread(arm.pose)
    q = np.asarray(start["q"], dtype=float).reshape(-1)
    current_q, gripper = q[:6], (float(q[6]) if q.size > 6 else 0.0)
    poses = identify_mod.coverage_poses(
        current_q, map_doc, tip, seed=int(body.get("seed", 11)),
        top_k=int(body.get("poses", identify_mod.COVERAGE_MAX_POSES)))
    if not poses:
        raise identify_mod.IdentifyError(
            "no safe pose from here reaches an unvalidated cell: the accuracy map is covered, "
            "or park the arm somewhere else first")
    plan = identify_mod.coverage_plan(
        current_q, poses, gripper=gripper,
        hold_s=float(body.get("hold", identify_mod.COVERAGE_HOLD_S)))
    app["identify_of"] = len(plan["targets"])

    plan_id = new_plan_id()
    await asyncio.to_thread(arm.build_sequence, plan["targets"], plan["seconds"],
                            plan["hold"], plan["gripper"], plan_id)
    prep = await _hook("oracle_prepare", oracle_prepare)(app, plan_id)
    if prep is None:
        raise identify_mod.IdentifyError(
            "the oracle could not prepare for this coverage run (no hold windows, or no "
            "camera): the arm would move and nothing would be measured")
    if get_stop_epoch(app) != start_epoch:
        raise _StopAbortedError("aborted by E-Stop")
    recorded = app.get("pg_store") is not None and bool(app.get("workflow_url"))
    recorder, record_wall = (await asyncio.to_thread(_start_coverage_recording, app)
                             if recorded else (None, None))
    episode = "coverage-" + plan_id
    started = time.time()
    play_wall = time.time()
    try:
        if get_stop_epoch(app) != start_epoch:
            raise _StopAbortedError("aborted by E-Stop")
        answer = await asyncio.to_thread(arm.move_sequence, plan["targets"], plan["seconds"],
                                         plan["hold"], plan["gripper"], plan_id)
    finally:
        t_offset = (await asyncio.to_thread(
            _finish_coverage_recording, app, recorder, record_wall, episode, play_wall)
            if recorded else None)
        try:
            if t_offset is not None:
                await _recorded_coverage_oracle(app, plan_id, episode, t_offset, sid)
            else:
                # File mode / no recording: keep the synchronous evidence path.
                await _hook("oracle_finish", oracle_finish)(app, prep, sid)
        except Exception as exc:  # noqa: BLE001 - evidence never fails the move report
            logging.warning("coverage oracle for %s failed: %s", plan_id, exc)
    return dict(plan, ok=True, mode="coverage", motion=True,
                poses=len(plan["targets"]), plan_id=plan_id,
                move_id=(answer or {}).get("id"),
                leg_seconds=plan["seconds"],
                seconds=round(time.time() - started, 1),
                telemetry=bool((answer or {}).get("telemetry")))


async def run_cartesian_coverage(app, body, sid):
    """Cartesian coverage (§7.4): the task planner, run exactly as a tap sequence.

    The joint-space form (`run_coverage`) visits safe poses and FKs them into
    cells; this one aims AT the unvalidated cells' centres and lets the task
    planner's IK decide whether the arm can hold there. Same /plan -> /execute
    path as /sequence, so the peel, the capsule checks, the sag emission pass
    and the edge's aborts are the task path's own -- nothing reimplemented.

    The planner is also the screen: the sequence grows one candidate at a time
    and a candidate stays only while the whole trajectory plans, so one
    unreachable cell cannot kill the session and no proxy feasibility test can
    disagree with the real plan. The oracle prepares from the persisted plan's
    real hold windows, and the plan's per-marker q_ik lets it measure the IK
    residual separately from sag (the FK bridge).

    Writes no rig, ever. A run whose oracle cannot prepare is refused before
    any motion: coverage exists for the measurements.
    """
    start_epoch = get_stop_epoch(app)
    rig = app["rig"]
    if rig is None:
        raise identify_mod.IdentifyError("coverage measures against a rig: capture the base "
                                         "marker first")
    map_doc = await asyncio.to_thread(_accuracy_map, app)
    wanted = int(body.get("poses", identify_mod.COVERAGE_MAX_POSES))
    # Screen the whole grid, keep the first `wanted` survivors. The need-then-
    # cell order puts the inner band first, and whole rings can be unreachable
    # with the tool down; the screen must walk past them to the cells that solve.
    candidates, skipped = identify_mod.cartesian_targets(
        map_doc, top_k=len(identify_mod.coverage_cells(map_doc)),
        min_z=float(app["min_z"]))
    if not candidates:
        raise identify_mod.IdentifyError(
            "no unvalidated cell is reachable as a Cartesian target: the map is covered, "
            "or the remaining gaps are below the safety floor / beyond reach "
            "(skipped: %s)" % skipped)

    # The planner IS the screen: grow the sequence one candidate at a time and
    # keep it only while the whole trajectory plans. No proxy -- a single-target
    # plan would test every cell as marker 1 (Cartesian approach from park),
    # but markers 2+ arrive by joint-space legs with a seed fallback, so a cell
    # that fails alone can still be reachable in sequence. Each trial is exactly
    # the trajectory shape that will run, peel and joint return included; the
    # last successful trial is the plan that gets executed.
    accepted, refused = [], []
    plan_payload = None
    for entry in candidates:
        if get_stop_epoch(app) != start_epoch:
            raise _StopAbortedError("aborted by E-Stop")
        if len(accepted) >= wanted:
            break
        trial = accepted + [entry]
        status, payload = await _hook("planner_call", planner_call)(app, "/plan", {
            "targets": [{"tip": item["point"]} for item in trial],
            "tip_offset_m": float(app["tip_m"]),
            "gripper": "alternate",
            "options": {"tool_axis": app["tool_axis"], "min_z": float(app["min_z"])},
        }, timeout=300, sid=sid)
        if status == 200 and payload.get("ok"):
            accepted, plan_payload = trial, payload
        else:
            refused.append({"cell": entry["cell"],
                            "error": payload.get("error", "the planner refused the target")})
    if not accepted:
        raise identify_mod.IdentifyError(
            "every candidate cell was refused by the planner: no Cartesian coverage "
            "is possible from this pose (%d refused)" % len(refused))

    plan_id = str(plan_payload["id"])
    summary = plan_payload.get("summary") or {}
    app["identify_of"] = len(accepted)
    await trace_event(app, sid, "plan", plan_id=plan_id, mode="cartesian-coverage",
                      status=200, ok=True, summary=summary,
                      screened=len(accepted) + len(refused), refused=len(refused))

    prep = await _hook("oracle_prepare", oracle_prepare)(app, plan_id)
    if prep is None:
        raise identify_mod.IdentifyError(
            "the oracle could not prepare for this coverage run (no hold windows, or no "
            "camera): the arm would move and nothing would be measured")
    if get_stop_epoch(app) != start_epoch:
        raise _StopAbortedError("aborted by E-Stop")
    recorded = app.get("pg_store") is not None and bool(app.get("workflow_url"))
    recorder, record_wall = (await asyncio.to_thread(_start_coverage_recording, app)
                             if recorded else (None, None))
    episode = "coverage-" + plan_id
    started = time.time()
    play_wall = time.time()
    answer = {}
    try:
        if get_stop_epoch(app) != start_epoch:
            raise _StopAbortedError("aborted by E-Stop")
        status, answer = await _hook("planner_call", planner_call)(app, "/execute", {"id": plan_id},
                                            timeout=360, sid=sid)
        await trace_event(app, sid, "execute", plan_id=plan_id, mode="cartesian-coverage",
                          status=status, ok=answer.get("ok"),
                          executed=answer.get("executed"), error=answer.get("error"))
        if status != 200 or not answer.get("ok") or not answer.get("executed"):
            raise identify_mod.IdentifyError(
                answer.get("error", "the gateway refused the coverage execution"))
    finally:
        # Even a refused/aborted execution is measured: the edge persists the
        # abort log, and the oracle doc is exactly the evidence a fault needs.
        t_offset = (await asyncio.to_thread(
            _finish_coverage_recording, app, recorder, record_wall, episode, play_wall)
            if recorded else None)
        try:
            if t_offset is not None:
                await _recorded_coverage_oracle(app, plan_id, episode, t_offset, sid)
            else:
                await _hook("oracle_finish", oracle_finish)(app, prep, sid)
        except Exception as exc:  # noqa: BLE001 - evidence never fails the move report
            logging.warning("coverage oracle for %s failed: %s", plan_id, exc)
    return {
        "ok": True, "mode": "cartesian", "motion": True,
        "plan_id": plan_id,
        "poses": len(accepted),
        "cells": [entry["cell"] for entry in accepted],
        "needs": [entry["need"] for entry in accepted],
        "targets": [entry["point"] for entry in accepted],
        "skipped": skipped,
        "refused": refused,
        "worst_ik_m": summary.get("worst_ik_m"),
        "duration_s": summary.get("duration_s"),
        "waypoints": summary.get("waypoints"),
        "seconds": round(time.time() - started, 1),
        "telemetry": bool(answer.get("telemetry")),
        "writes_rig": False,
        "purpose": "measure the unvalidated accuracy cells through the task planner; "
                   "the oracle validates them and attributes the IK residual",
    }


async def handle_identify_run(request: web.Request) -> web.Response:
    """`POST /identify/run` -- the gated identification sessions (§7.1).

    `mode: "refit"` (the default) is §7.3a: repeated stills of the base tag,
    averaged into a candidate rig, verified against a held-out capture before it
    hot-loads. It moves NOTHING, so it needs the confirm but not the execute gate
    -- it is strictly less authority than /capture/pose, which already writes a
    rig from one still.

    `mode: "coverage"` is §7.4: one trajectory through the accuracy cells nobody
    has validated, so the oracle can measure them. That moves the arm, so it
    needs the execute gate on top. It writes no rig, ever -- it is coverage of
    the grid, not a fit. `mode: "cartesian"` is the same job through the TASK
    planner: cell-centre targets, IK + peel, per-marker IK residual on tape.
    Same gates, same oracle, no rig.

    Both share the gates: an explicit confirm, the `calibrating` single-flight,
    and a camera. A trigger only PROPOSES; this route is the only way a session
    starts. Candidates are verified before the hot-load below.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    mode = str(body.get("mode") or "refit").strip().lower()
    if mode not in ("refit", "coverage", "cartesian"):
        raise web.HTTPBadRequest(text='mode must be "refit" (tag stills, no motion), '
                                      '"coverage" (joint-space cell measurement) or '
                                      '"cartesian" (cell centres through the task planner)')
    if not app["camera"]:
        raise web.HTTPUnprocessableEntity(text="no camera: set REBOT_CAMERA or pass camera=")
    if body.get("confirm") is not True:
        raise web.HTTPBadRequest(
            text='send {"confirm": true}: this %s'
                 % ("moves the arm through the unvalidated accuracy cells"
                    if mode in ("coverage", "cartesian")
                    else "refits the camera rig from the base tag"))
    if mode in ("coverage", "cartesian"):
        if os.environ.get("REBOT_SHADOW", "0") == "1":
            raise web.HTTPForbidden(text="coverage moves the arm and is disabled in REBOT_SHADOW=1 mode")
        if not app["execute"]:
            raise web.HTTPForbidden(text="coverage moves the arm: start the capture server with "
                                         "REBOT_EXECUTE=1 and the edge with --allow-execute")
        if app["rig"] is None:
            raise web.HTTPUnprocessableEntity(
                text="coverage measures against a rig: capture the base marker first")
    if app["calibrating"]:
        return web.json_response({"ok": False,
                                  "error": "a calibration or identification session is already "
                                           "running"}, status=409)

    calibration_path = resolve_calibration(app, body.get("calib"))
    camera_url = body.get("camera") or app["camera"]
    check_camera_override(app, camera_url)
    sid = request.headers.get("X-Rebot-Session", "")
    app["calibrating"] = True
    app["progress"] = {"pose": 0, "of": 0, "phase": "starting", "started": time.time()}
    app["calibration_started"] = app["progress"]["started"]
    app["identify_last"] = {"state": "running", "started": utc_now(), "camera": camera_url,
                            "mode": mode}
    try:
        if mode == "coverage":
            payload = await run_coverage(app, body, sid)
        elif mode == "cartesian":
            payload = await run_cartesian_coverage(app, body, sid)
        else:
            payload = await asyncio.to_thread(run_refit, app, camera_url, calibration_path, body)
    except _StopAbortedError as error:
        logging.warning("identification (%s) aborted by E-Stop: %s", mode, error)
        app["identify_last"] = {"state": "stopped", "mode": mode,
                                "error": str(error), "at": utc_now()}
        return web.json_response({"ok": False, "mode": mode, "stopped": True, "error": str(error)}, status=409)
    except (identify_mod.IdentifyError, auto_calibrate.AutoError, camera_mod.CameraError,
            base_marker.MarkerError, extrinsics.ExtrinsicsError) as error:
        logging.warning("identification (%s) refused: %s", mode, error)
        app["identify_last"] = {"state": "failed", "mode": mode,
                                "error": str(error), "at": utc_now()}
        return web.json_response({"ok": False, "mode": mode, "error": str(error)}, status=422)
    except Exception as error:      # noqa: BLE001 - a session must not kill the server
        logging.exception("identification (%s) crashed", mode)
        app["identify_last"] = {"state": "failed", "mode": mode, "at": utc_now(),
                                "error": "%s: %s" % (type(error).__name__, error)}
        return web.json_response({"ok": False, "mode": mode, "error": "%s: %s"
                                  % (type(error).__name__, error)}, status=500)
    finally:
        app["calibrating"] = False
        app["progress"] = None

    await trace_event(app, sid, "identify", mode=mode, ok=payload.get("ok"),
                      poses=payload.get("poses"), usable=payload.get("usable"),
                      cells=payload.get("cells"), written=payload.get("written"),
                      error=payload.get("error"))
    state = "ok" if payload["ok"] else "refused"
    app["identify_last"] = {"state": state, "mode": mode, "at": utc_now(),
                            "verification": payload.get("verification"),
                            "identifiability": payload.get("identifiability"),
                            "cells": payload.get("cells")}
    if payload["ok"] and payload.get("written"):
        # The candidate passed verify_marker and the held-out capture: hot-load it
        # exactly as /capture/pose's rig is hot-loaded, so the next tap uses it now.
        try:
            rig = extrinsics.load_rig(payload["written"])
        except extrinsics.ExtrinsicsError as error:
            logging.warning("identification wrote %s but it could not be loaded: %s",
                            payload["written"], error)
        else:
            app["rig"] = rig
            app["measured_turn"] = None
            app["extrinsics_path"] = payload["written"]
            await asyncio.to_thread(_pg_mirror_rig, app, rig)
            try:
                app["witness"] = witness.load_for(rig, Path(payload["written"]).parent)
            except witness.WitnessError as error:
                logging.warning("the identified rig has no usable witness: %s", error)
                app["witness"] = None
        logging.info("identification (%s) wrote %s", mode, payload.get("written"))
    return web.json_response(payload, status=200 if payload["ok"] else 422)


async def handle_identify_status(request: web.Request) -> web.Response:
    """`GET /identify` -- proposals, progress, the last session, the gaps (§7.1).

    Same shape as GET /calibrate. The proposals are the monitor's evidence;
    nothing here starts a session -- that takes POST /identify/run {confirm}.
    `unlearned` is §7.2's other half: what the sag and accuracy maps do not know
    yet, reported rather than extrapolated, so the panel can show the envelope's
    real boundary instead of implying coverage it does not have.
    """
    app = request.app
    monitor = app["identify_monitor"]
    proposals = list(monitor.proposals)
    for proposal in monitor.rig_proposals(app.get("rig")):
        if proposal["kind"] not in {p["kind"] for p in proposals}:
            proposals.append(proposal)
    try:
        def _status_gaps_and_health():
            store = app.get("pg_store")
            rig = app.get("rig")
            sag_map = (store.read_sag_map_doc(app.get("arm_id", "b601"),
                                              rig.fingerprint if rig is not None else None)
                       if store is not None
                       else identify_mod.active_sag_map(app["calib"], sweep.KP_DEFAULT))
            acc_map = _accuracy_map(app)
            gaps_list = identify_mod.unlearned(sag_map, acc_map)
            cells = acc_map.get("cells") or {}
            validated = sum(1 for cell in cells.values() if cell.get("validated_at"))
            health = {"cells": len(cells), "validated": validated,
                      "validated_fraction": round(identify_mod.validated_fraction(acc_map), 4)}
            return gaps_list, health
        gaps, acc_health = await asyncio.to_thread(_status_gaps_and_health)
    except Exception as exc:  # noqa: BLE001 - a report never fails the route
        logging.warning("the unlearned report failed: %s", exc)
        gaps = []
        acc_health = {"cells": 0, "validated": 0, "validated_fraction": 0.0}
    return web.json_response({
        "ok": True,
        "running": bool(app["calibrating"]),
        "progress": app["progress"],
        "camera": app["camera"],
        "execute": app["execute"],
        "last": app["identify_last"],
        "proposals": proposals,
        "modes": {"refit": "averaged tag stills; no arm motion, no execute gate (§7.3a)",
                  "coverage": "measure the unvalidated accuracy cells in joint space; "
                              "moves the arm (§7.4)",
                  "cartesian": "cell centres through the task planner (IK + peel), with the "
                               "IK residual attributed; moves the arm (§7.4)"},
        "unlearned": gaps,
        "rig": (None if app["rig"] is None else app["rig"].provenance()),
        "accuracy": acc_health,
    })


async def handle_identify_sag(request: web.Request) -> web.Response:
    """`POST /identify/sag` -- fit the residual map from recorded telemetry (§7.3b).

    No arm motion: the holds come from executions that already happened, so
    this needs the write token but not the execute gate. The map is stored
    keyed by the active rig's fingerprint, kp and zeros; /move applies it only
    while those keys match and the pose stays inside the explored envelope,
    and fit_sag_map's hold-out validation is what lets it be stored at all.
    """
    app = request.app
    if app["rig"] is None:
        raise web.HTTPUnprocessableEntity(
            text="the sag map is keyed by a fitted rig: run /calibrate/extrinsics first")
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    kp_spec = str(body.get("kp") or sweep.KP_DEFAULT)
    store = app.get("pg_store")
    if store is not None:
        # Item 3 + C4 fix: aggregate holds from PG telemetry corpus + fit + persist in 1 SQL call.
        try:
            result = await asyncio.to_thread(
                store.fit_sag_map_from_corpus,
                app.get("arm_id", "b601"), app["rig"].fingerprint, kp_spec,
                identify_mod.zeros_key(app["rig"]))
        except Exception as error:  # noqa: BLE001
            logging.warning("sag fit (PG) failed: %s", error)
            return web.json_response({"ok": False, "error": str(error)}, status=500)
        if result.get("ok") and result.get("map"):
            await asyncio.to_thread(identify_mod.save_sag_map, app["calib"], result["map"])
        return web.json_response(result, status=200 if result.get("ok") else 422)
    docs = []
    for directory in (app["telemetry_dir"], app["oracle_dir"]):
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                try:
                    docs.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue  # a torn log costs evidence, never the fit
    try:
        holds = identify_mod.sag_holds(docs, kp=sweep.kp_vector(kp_spec))
        result = identify_mod.fit_sag_map(
            holds, kp_key=kp_spec, rig_fingerprint=app["rig"].fingerprint,
            zeros_key=identify_mod.zeros_key(app["rig"]))
    except Exception as error:  # noqa: BLE001 - a fit must not kill the server
        logging.warning("sag fit failed: %s", error)
        return web.json_response({"ok": False, "error": str(error)}, status=500)
    if result["ok"]:
        identify_mod.save_sag_map(app["calib"], result["map"])
    return web.json_response(dict(result, holds=len(holds)),
                             status=200 if result["ok"] else 422)


async def handle_capture_pose(request: web.Request) -> web.Response:
    """`POST /capture/pose` -- one still; the tag solve first, the pose if needed.

    Accepts optional `camera: "cam1" | "cam2"` (or legacy camera URL) and optional
    `frame_b64` so the workstation can fit Cam 1 or Cam 2 directly from a live still.
    """
    import cv2

    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}

    raw_cam = body.get("camera")
    if raw_cam and _is_camera_url(raw_cam):
        cam_key = "cam1"
        camera_url = str(raw_cam)
    else:
        cam_key = _normalize_cam(raw_cam)
        slot = _cam_slot(app, cam_key)
        camera_url = body.get("camera_url") or slot["camera"]

    frame = None
    frame_b64 = body.get("frame_b64")
    if isinstance(frame_b64, str) and frame_b64.strip():
        payload_b64 = frame_b64.split(",", 1)[1] if "," in frame_b64 else frame_b64
        try:
            raw_bytes = base64.b64decode(payload_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:  # noqa: BLE001
            raise web.HTTPBadRequest(text="invalid frame_b64: %s" % exc) from exc
        if frame is None:
            raise web.HTTPBadRequest(text="could not decode frame_b64")
        camera_url = None
    else:
        if camera_url:
            check_camera_override(app, camera_url)
        if not camera_url:
            raise web.HTTPUnprocessableEntity(
                text="no camera (%s): set REBOT_CAMERA%s or pass frame_b64"
                     % (cam_key, "_2" if cam_key == "cam2" else ""))

    turn_override = body.get("turn")
    if turn_override is not None:
        try:
            turn_override = int(turn_override) % 4
        except (TypeError, ValueError):
            turn_override = None

    try:
        payload = await asyncio.to_thread(
            grab_one, app, camera_url, True, cam_key, frame, turn_override)
    except (auto_calibrate.AutoError, camera_mod.CameraError) as error:
        return web.json_response({"ok": False, "camera": cam_key, "error": str(error)}, status=422)

    written = payload.get("written")
    if written:
        try:
            rig = extrinsics.load_rig(written)
        except extrinsics.ExtrinsicsError as error:
            logging.warning("the tag wrote %s but it could not be loaded: %s", written, error)
        else:
            wit = None
            try:
                wit = witness.load_for(rig, Path(written).parent)
            except witness.WitnessError as error:
                logging.warning("the tag rig (%s) has no usable witness: %s", cam_key, error)
            if cam_key == "cam2":
                app["rig2"] = rig
                app["measured_turn2"] = None
                app["extrinsics_path2"] = written
                app["witness2"] = wit
            else:
                app["rig"] = rig
                app["measured_turn"] = None
                app["extrinsics_path"] = written
                app["witness"] = wit
                await asyncio.to_thread(_pg_mirror_rig, app, rig)
        app["last_calibration"] = {"state": "ok", "at": utc_now(),
                                   "camera": cam_key,
                                   "method": "base-marker",
                                   "verification": payload.get("verification")}
        logging.info("the base tag solved the rig (%s): %s", cam_key, written)
    elif (payload.get("marker") or {}).get("detected"):
        app["last_calibration"] = {"state": "refused", "at": utc_now(),
                                   "camera": cam_key,
                                   "method": "base-marker",
                                   "verification": payload.get("verification")}
    status_code = 200 if payload.get("ok", True) else 422
    return web.json_response(payload, status=status_code)
