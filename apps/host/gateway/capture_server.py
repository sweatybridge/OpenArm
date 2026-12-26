#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HTTPS endpoint for the phone page: capture upload, WHIP/WHEP relay, index.

The phone needs a secure origin for `getUserMedia`, so this server is the one
TLS endpoint the phone talks to; it also relays the WebRTC signaling to MediaMTX
so the page is same-origin and MediaMTX can stay on plain loopback. Nothing here
touches the arm -- the output is a directory on disk that the planner reads.

    python apps/host/gateway/capture_server.py --cert tls/cert.pem --key tls/key.pem

Writes one directory per capture:

    captures/20261109T023512Z-a1b2c3/
        frame.jpg     the still, exactly as the phone encoded it
        meta.json     tap, device settings, timestamps, and this server's record

The server adds a `server` block and refuses to let the client set `id`,
`frame` or `server`, so a capture cannot be made to look like another one.
"""


from __future__ import annotations

from pathlib import Path
import argparse
import asyncio
import base64
import json
import logging
import math
import os
import ssl
import sys
import time

from aiohttp import web

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import auto_calibrate  # noqa: E402, F401
import b601_ik  # noqa: E402
import base_marker  # noqa: E402
import calib as calib_mod  # noqa: E402, F401
import camera as camera_mod  # noqa: E402, F401
import extrinsics  # noqa: E402
import identify as identify_mod  # noqa: E402
import library as library_mod  # noqa: E402
import locate_target as locator  # noqa: E402, F401
import mediamtx  # noqa: E402, F401
import oracle as oracle_mod  # noqa: E402, F401
import oracle_vision  # noqa: E402, F401
import pg_bridge  # noqa: E402
import runtime_tools  # noqa: E402, F401
import sweep  # noqa: E402
import trace as trace_mod  # noqa: E402
import vlm_boundary  # noqa: E402, F401
import witness  # noqa: E402
from capture import (  # noqa: E402, F401
    AGENT_MAX_MESSAGES,
    CAD_DIR,
    CAD_FALLBACK_MESH_DIR,
    CAD_MESH_DIR,
    CAD_SPECS,
    CAPTURE_ID,
    DEFAULT_ARMS_FALLBACK,
    HERE,
    MEDIA_SECURITY_HEADERS,
    PURPOSES,
    RESERVED_META,
    ROOT,
    SAFE_NAME,
    TRACE_MAX_BODY,
    UprightEye,
    VERSION,
    WEB_DIR,
    WEB_JS_ASSETS,
    WORK,
    _BoundedStreamProxy,
    _CAD_MANIFEST_CACHE,
    _FENCED_JSON_RE,
    _INLINE_SERVABLE_MEDIA_TYPES,
    _LEAKED_TOOL_TAG_RE,
    _MARKER_ACTIONS,
    _MCP_ALLOWED_OPTIONS,
    _accuracy_health,
    _accuracy_map,
    _agent_message,
    _agent_reasoning,
    _agent_text,
    _agent_tool_calls,
    _agent_tool_error,
    _app_markers,
    _auto_orient_grasp_targets,
    _build_cad_manifest,
    _build_cam_reach,
    _cad_mesh_dirs,
    _cam_effective_mode,
    _cam_slot,
    _current_rig_fingerprint,
    _detect_repetition_loop,
    _dispatch_mcp_tool,
    _extract_leaked_tool_calls,
    _fetch_arm_q_best_effort,
    _find_cad_mesh,
    _finish_coverage_recording,
    _first_grasp_release_targets,
    _is_camera_url,
    _is_context_overflow_error,
    _is_vertical_request,
    _load_execution_source,
    _merge_tool_delta,
    _normalize_cam,
    _oracle_detect,
    _oracle_grab_frame,
    _oracle_pg_compute,
    _oracle_tool_tip,
    _page,
    _parse_floats,
    _parse_json_lenient,
    _pg_mirror_rig,
    _planner_arms,
    _prep_vision_cam,
    _prepare_arm_sequence_body,
    _recorded_coverage_oracle,
    _relay_sse,
    _remember_execution,
    _remember_plan,
    _remember_plan_group,
    _replay_group_spec,
    _replay_sequence_spec,
    _resolve_cam_calibration,
    _resolve_mcp_tip_offset,
    _resolved_marker_action,
    _rotate_uv_cw,
    _serialize_calibration,
    _serialize_marker,
    _sse,
    _sse_payload,
    _start_coverage_recording,
    _start_group_recorders,
    _stop_and_ingest_group_recorders,
    _tools_sha256,
    _topo_sort_joints,
    _trace_session_count,
    _verify_execute_effect,
    _video_duration_s,
    body_size_middleware,
    capture_dirs,
    capture_frame_bytes,
    capture_pose,
    check_camera_override,
    click_for,
    compact_target,
    effective_mode,
    ensure_llm_context,
    grab_one,
    handle_agent,
    handle_cad_manifest,
    handle_cad_mesh,
    handle_calibrate,
    handle_calibrate_status,
    handle_capture,
    handle_capture_pose,
    handle_captures,
    handle_check_inter_arm,
    handle_execute,
    handle_execute_group,
    handle_favicon,
    handle_file,
    handle_health,
    handle_heightmap,
    handle_home,
    handle_identify_run,
    handle_identify_sag,
    handle_identify_status,
    handle_index,
    handle_library_skill_create,
    handle_library_skill_delete,
    handle_library_skill_get,
    handle_library_skill_replay,
    handle_library_skill_thumb,
    handle_library_skill_update,
    handle_library_skills_list,
    handle_library_task_create,
    handle_library_task_delete,
    handle_library_task_get,
    handle_library_task_run,
    handle_library_task_update,
    handle_library_tasks_list,
    handle_live,
    handle_mcp,
    handle_measure_object,
    handle_orientation,
    handle_plan,
    handle_pose,
    handle_priors_get,
    handle_priors_post,
    handle_reach,
    handle_relay,
    handle_runtime_tools,
    handle_sequence,
    handle_sequence_group,
    handle_stop,
    handle_trace,
    handle_trace_read,
    handle_web_js,
    json_errors,
    lan_ip,
    locate_options,
    marker_from_still,
    materialize_capture_frame,
    measure_stream_turn,
    models_url,
    new_capture_id,
    new_plan_id,
    on_cleanup,
    on_startup,
    oracle_finish,
    oracle_prepare,
    planner_call,
    read_meta,
    recordings_ingest_loop,
    resolve_calibration,
    resolve_contained_file,
    run_cartesian_coverage,
    run_coverage,
    run_refit,
    run_sweep,
    safe_media_response_meta,
    stream_turn,
    target_tip,
    token_middleware,
    trace_blob,
    trace_event,
    trace_manifest,
    trace_prune_loop,
    utc_now,
)


def build_app(args) -> web.Application:
    max_bytes = args.max_mb * 1024 * 1024
    app = web.Application(client_max_size=max_bytes,
                          middlewares=[json_errors, body_size_middleware(max_bytes),
                                       token_middleware(args.token)])
    app["args"] = args
    app["captures"] = Path(args.captures).resolve()
    app["max_bytes"] = args.max_mb * 1024 * 1024
    app["token"] = args.token
    app["tls"] = bool(args.cert and args.key)
    app["mediamtx"] = args.mediamtx.rstrip("/")
    app["whip_path"] = args.whip_path.strip("/")
    app["whip_url"] = "" if args.no_whip else "%s/%s/whip" % (app["mediamtx"], app["whip_path"])
    app["whep_url"] = "" if args.no_whip else "%s/%s/whep" % (app["mediamtx"], app["whip_path"])
    app["whip_path2"] = (getattr(args, "whip_path_2", "")
                         or os.environ.get("REBOT_WHIP_PATH_2", "phone2")).strip("/")
    app["whip2_url"] = "" if args.no_whip else "%s/%s/whip" % (app["mediamtx"], app["whip_path2"])
    app["whep2_url"] = "" if args.no_whip else "%s/%s/whep" % (app["mediamtx"], app["whip_path2"])
    app["planner"] = args.planner.rstrip("/")
    app["planner_token"] = args.planner_token
    app["arm_id"] = str(getattr(args, "pg_arm", "") or os.environ.get("REBOT_PG_ARM", "b601"))
    app["workflow_url"] = str(getattr(args, "workflow_url", "")
                              or os.environ.get("REBOT_WORKFLOW_URL", "")).rstrip("/")
    app["execute"] = bool(args.execute)
    app["calib"] = Path(args.calib_dir).resolve()
    app["calib_file"] = args.calib
    app["calib_file2"] = getattr(args, "calib_2", "") or os.environ.get("REBOT_CALIB_2", "")
    app["extrinsics_path"] = ""
    app["extrinsics_path2"] = ""
    app["witness_max_px"] = float(args.witness_max_px)
    # What the phone last said about its stream: the angle its screen had when
    # the camera started, and the frame size it published. The browser is the
    # only place that knows the sign of a quarter turn.
    app["stream_orientation"] = None
    app["stream_orientation2"] = None
    app["measured_turn"] = None
    app["measured_turn2"] = None
    app["camera"] = args.camera
    app["camera2"] = getattr(args, "camera_2", "") or os.environ.get("REBOT_CAMERA_2", "")
    app["camera_mode"] = (getattr(args, "camera_mode", "")
                          or os.environ.get("REBOT_CAMERA_MODE", "")).strip().lower()
    app["camera2_mode"] = (getattr(args, "camera2_mode", "")
                           or os.environ.get("REBOT_CAMERA2_MODE", "")).strip().lower()
    app["mediamtx_api"] = (getattr(args, "mediamtx_api", "")
                           or os.environ.get("REBOT_MEDIAMTX_API", "http://127.0.0.1:9997")).rstrip("/")
    app["recordings"] = Path(getattr(args, "recordings", "")
                             or os.environ.get("REBOT_RECORDINGS", str(WORK / "recordings"))).resolve()
    # One or more base tags in the robot's frame: supports single flat/vertical
    # specs, "flat", "dual-vertical", semicolon/pipe lists, or JSON arrays.
    marker_text = getattr(args, "marker_at", "") or os.environ.get("REBOT_MARKER_AT", "")
    marker_size = getattr(args, "marker_size", 0.0) or float(os.environ.get("REBOT_MARKER_SIZE", "0.04"))
    app["markers"] = base_marker.parse_specs(marker_text, marker_size)
    app["marker"] = app["markers"][0] if app["markers"] else None
    # The tool tip below the flange: fixed mode can take it from the rig, but a
    # handheld profile and the planner's fallback need a number.
    app["tip_m"] = float(getattr(args, "tip_mm", 0.0)
                         or os.environ.get("REBOT_TIP_MM", "35")) / 1000.0
    app["calibrating"] = False
    app["last_calibration"] = None
    app["progress"] = None
    app["calibration_started"] = None
    app["rig"] = None
    app["witness"] = None
    app["rig2"] = None
    app["witness2"] = None
    app["captures"].mkdir(parents=True, exist_ok=True)
    app["calib"].mkdir(parents=True, exist_ok=True)
    # A fitted rig is picked up from the standard path at startup. Both the tag
    # capture and the sweep write it there, so nothing has to be copied into the
    # environment. It is loaded even when the default mode is handheld: the two
    # are both available, and a request (or the page's Camera chip) picks one.
    # An explicit --extrinsics names a different file.
    rig_path = None
    if args.extrinsics:
        rig_path = Path(args.extrinsics)
    else:
        candidate = app["calib"] / "extrinsics-fixed.json"
        if candidate.is_file():
            rig_path = candidate
    if rig_path is not None:
        try:
            app["rig"] = extrinsics.load_rig(rig_path)
        except extrinsics.ExtrinsicsError as error:
            raise SystemExit(str(error)) from error
        try:
            app["witness"] = witness.load_for(app["rig"], rig_path.resolve().parent)
        except witness.WitnessError as error:
            raise SystemExit("the rig's witness frame cannot be used: %s" % error) from error
        app["extrinsics_path"] = str(rig_path)
    # Optional second fixed camera rig (extrinsics-cam2.json).
    rig2_candidate = app["calib"] / "extrinsics-cam2.json"
    if rig2_candidate.is_file():
        try:
            app["rig2"] = extrinsics.load_rig(rig2_candidate)
            app["extrinsics_path2"] = str(rig2_candidate)
            try:
                app["witness2"] = witness.load_for(app["rig2"], rig2_candidate.resolve().parent)
            except witness.WitnessError as error:
                logging.warning("cam2 rig witness cannot be used: %s", error)
                app["witness2"] = None
        except extrinsics.ExtrinsicsError as error:
            logging.warning("cam2 rig %s could not be loaded: %s", rig2_candidate, error)
    app["plane_z"] = args.plane_z
    app["tool_axis"] = args.tool_axis
    app["yaw"] = args.yaw
    # The chat sidebar's model: an OpenAI-compatible endpoint and the one model
    # that can see. Empty URL turns the sidebar off. These are deliberately not
    # settable from a page -- only from the host's environment or flags. Each
    # value falls back to the environment when the flag was not given, and 0 is
    # a meaningful temperature, so neither `or` is safe here.
    app["llm_url"] = str(getattr(args, "llm_url", "") or os.environ.get("REBOT_LLM_URL", "")).strip()
    app["llm_model"] = str(getattr(args, "llm_model", "")
                           or os.environ.get("REBOT_LLM_MODEL", "Qwen3.8-27B")).strip()
    app["llm_token"] = str(getattr(args, "llm_token", "")
                           or os.environ.get("REBOT_LLM_TOKEN", "")).strip()
    temperature = getattr(args, "llm_temperature", None)
    app["llm_temperature"] = float(temperature if temperature is not None
                                   else os.environ.get("REBOT_LLM_TEMPERATURE", "0.2"))
    max_tokens = getattr(args, "llm_max_tokens", None)
    app["llm_max_tokens"] = int(max_tokens if max_tokens is not None
                                else os.environ.get("REBOT_LLM_MAX_TOKENS", "2048"))
    thinking_raw = str(getattr(args, "llm_thinking", "")
                       or os.environ.get("REBOT_LLM_THINKING", "")).strip().lower()
    if thinking_raw in ("0", "false", "no", "off"):
        app["llm_thinking"] = False
    elif thinking_raw in ("1", "true", "yes", "on"):
        app["llm_thinking"] = True
    else:
        app["llm_thinking"] = None
    context_tokens = int(getattr(args, "llm_context_tokens", 0)
                         or os.environ.get("REBOT_LLM_CONTEXT_TOKENS", "0") or 0)
    app["llm_context"] = {
        "tokens": context_tokens,
        "source": "env" if context_tokens else "",
        "error": "",
        "checked_at": time.time() if context_tokens else 0,
    }
    timeout = getattr(args, "llm_timeout", None)
    app["llm_timeout"] = float(timeout if timeout is not None
                               else os.environ.get("REBOT_LLM_TIMEOUT", "300"))
    # Session traces (§4). getattr defaults keep older callers (the selftest's
    # hand-built args) working: tracing is on unless --no-trace says otherwise.
    app["trace_retention_days"] = int(getattr(args, "trace_retention_days", 30) or 30)
    app["traces_dir"] = Path(getattr(args, "traces_dir", "") or WORK / "traces").resolve()
    app["tool_schemas_sha256"] = None
    # The hillclimb (§7): the monitor only proposes; the accuracy map is the
    # measured envelope /sequence warns from and /health reports.
    app["identify_monitor"] = identify_mod.TriggerMonitor()
    app["pg_mirror"] = None
    pg_dsn = str(getattr(args, "pg_dsn", "") or "")
    if pg_dsn:
        # §8 cutover: PG is the system of record. Load arm_config, calib, rig,
        # witness, sag_map, monitor_state and llm_context in ONE round trip
        # (app_bootstrap), independent of --no-trace.
        pg_bridge.ensure_substrate_path()
        from pg_trace import PgTraceRecorder
        from pg_evidence import PgEvidenceMirror
        from store import SubstrateStore
        pg_store = SubstrateStore(pg_dsn)
        pg_workspace = getattr(args, "pg_workspace", "default")
        app["pg_store"] = pg_store
        app["pg_workspace"] = pg_workspace
        app["pg_mirror"] = PgEvidenceMirror(pg_store, workspace_id=pg_workspace)
        boot = pg_store.app_bootstrap(pg_workspace, app["arm_id"]) or {}
        if boot.get("arm_config"):
            b601_ik.apply_config(boot["arm_config"])
        try:
            crow = boot.get("calibration")
            if crow and crow.get("calib_doc"):
                cdoc = crow["calib_doc"]
                cname = str(cdoc.get("device") or crow["calib_fingerprint"])
                cpath = Path(app["calib"]) / ("%s.json" % cname)
                if not cpath.is_file():
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(json.dumps(cdoc, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logging.warning("intrinsics cache materialization failed: %s", exc)
        rig_boot = boot.get("rig")
        if rig_boot and rig_boot.get("rig_doc"):
            try:
                doc = rig_boot["rig_doc"]
                pg_rig = extrinsics.Rig.from_dict(doc)
                calib_dir = Path(app["calib"])
                (calib_dir / "extrinsics-fixed.json").write_text(json.dumps(doc), encoding="utf-8")
                record = getattr(pg_rig, "witness", None) or {}
                image = record.get("image")
                if image and rig_boot.get("witness_b64"):
                    wbytes = base64.b64decode(rig_boot["witness_b64"])
                    name = Path(image).name
                    (calib_dir / name).write_bytes(wbytes)
                    if Path(image).is_absolute():
                        Path(image).parent.mkdir(parents=True, exist_ok=True)
                        Path(image).write_bytes(wbytes)
                app["rig"] = pg_rig
                app["measured_turn"] = None
                app["extrinsics_path"] = str(calib_dir / "extrinsics-fixed.json")
                try:
                    app["witness"] = witness.load_for(pg_rig, calib_dir)
                except witness.WitnessError as error:
                    logging.warning("the PG rig's witness cannot be used: %s", error)
                    app["witness"] = None
            except Exception as exc:  # noqa: BLE001
                logging.warning("PG rig bootstrap failed: %s", exc)
        elif app.get("rig") is not None:
            _pg_mirror_rig(app, app["rig"])
        try:
            smap = boot.get("sag_map")
            if smap and smap.get("rig_fingerprint"):
                (Path(app["calib"]) / ("sag-%s.json" % smap["rig_fingerprint"])).write_text(
                    json.dumps(smap), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logging.warning("sag cache materialization failed: %s", exc)
        try:
            marker = app.get("marker") or {}
            if marker and marker.get("at"):
                at = list(marker["at"])
                tag_id = str(marker["id"]) if marker.get("id") is not None else "base"
                app["pg_mirror"].mirror_tag(
                    tag_id, "base",
                    float(marker.get("size_m", 0.04)) * 1000.0,
                    [float(at[0]), float(at[1]), float(at[2]), float(marker.get("yaw", 0.0))])
            cached_ctx = boot.get("llm_context")
            if cached_ctx and not app["llm_context"]["tokens"]:
                app["llm_context"] = cached_ctx
            mon_state = boot.get("monitor")
            if mon_state:
                mon = app["identify_monitor"]
                mon.ewma = mon_state.get("ewma_pixel_error_mm")
                mon.tag_baseline = mon_state.get("ewma_tag_rms_px")
                mon.proposals = (mon_state.get("last_doc") or {}).get("proposals", [])
        except Exception as exc:  # noqa: BLE001
            logging.warning("tag/context/monitor restore failed: %s", exc)

    if getattr(args, "no_trace", False):
        app["traces"] = None
    elif app.get("pg_store") is not None:
        from pg_trace import PgTraceRecorder
        app["traces"] = PgTraceRecorder(
            app["pg_store"], workspace_id=app["pg_workspace"],
            snapshot=lambda sid: trace_manifest(app, sid))
    else:
        # The snapshot callable runs lazily at a session's first event, when
        # the app state (rig, calib, gates) is fully populated.
        app["traces"] = trace_mod.TraceRecorder(
            app["traces_dir"], retention_days=app["trace_retention_days"],
            snapshot=lambda sid: trace_manifest(app, sid))

    # Compute hover_m and min_z AFTER world.arm_config has been applied to
    # b601_ik/sweep so custom min_z_m takes effect on startup.
    hover_arg = getattr(args, "hover_m", None)
    app["hover_m"] = float(hover_arg if hover_arg not in (None, 0, 0.0)
                           else os.environ.get("REBOT_HOVER_M", str(sweep.DEFAULT_MIN_Z)))
    vh_arg = getattr(args, "vertical_hover_m", None)
    app["vertical_hover_m"] = float(vh_arg if vh_arg is not None
                                    else os.environ.get("REBOT_VERTICAL_HOVER_M", "0.0"))
    # The lowest tip z the planner will accept: the worktop plane plus the
    # hover height above it -- the same sum the page's fallback and
    # .env.example use -- so a tap can never plan closer to the table than the
    # hover height, whatever plane the worktop sits at.
    app["min_z"] = float(args.plane_z) + app["hover_m"]
    app["vertical_min_z"] = float(args.plane_z) + app["vertical_hover_m"]
    # Scratch dirs for cv2 materializations and file-mode artifacts (§8 flatten):
    # in PG mode the authoritative records are in the substrate, these are cache.
    # Deriving from --captures keeps a test workdir entirely self-contained.
    app["out_dir"] = app["captures"].parent / "out"
    app["oracle_dir"] = app["captures"].parent / "oracle"
    app["telemetry_dir"] = app["captures"].parent / "telemetry"
    app["oracle_tasks"] = set()
    app["identify_last"] = None
    app["accuracy_map_path"] = app["calib"] / "accuracy-map.json"
    app["recent_plans"] = {}
    app["recent_plan_groups"] = {}
    app["recent_executions"] = {}
    app["task_stop_event"] = asyncio.Event()
    app["library"] = library_mod.LibraryStore(
        app["captures"].parent / "library",
        pg_store=app.get("pg_store"),
        workspace_id=app.get("pg_workspace", "default"),
    )

    app.router.add_get("/", handle_index)
    app.router.add_get("/live", handle_live)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/reach.json", handle_reach)
    app.router.add_get("/captures.json", handle_captures)
    app.router.add_post("/capture", handle_capture)
    app.router.add_post("/orientation", handle_orientation)
    app.router.add_post("/plan", handle_plan)
    app.router.add_post("/sequence", handle_sequence)
    app.router.add_post("/sequence_group", handle_sequence_group)
    app.router.add_post("/execute", handle_execute)
    app.router.add_post("/execute_group", handle_execute_group)
    app.router.add_post("/check_inter_arm", handle_check_inter_arm)
    app.router.add_post("/home", handle_home)
    app.router.add_post("/stop", handle_stop)
    app.router.add_get("/runtime/tools", handle_runtime_tools)
    app.router.add_get("/priors", handle_priors_get)
    app.router.add_post("/priors", handle_priors_post)
    app.router.add_post("/mcp", handle_mcp)
    app.router.add_get("/library/skills", handle_library_skills_list)
    app.router.add_post("/library/skills", handle_library_skill_create)
    app.router.add_get("/library/skills/{id}", handle_library_skill_get)
    app.router.add_patch("/library/skills/{id}", handle_library_skill_update)
    app.router.add_delete("/library/skills/{id}", handle_library_skill_delete)
    app.router.add_get("/library/skills/{id}/thumb.jpg", handle_library_skill_thumb)
    app.router.add_post("/library/skills/{id}/replay", handle_library_skill_replay)
    app.router.add_get("/library/tasks", handle_library_tasks_list)
    app.router.add_post("/library/tasks", handle_library_task_create)
    app.router.add_get("/library/tasks/{id}", handle_library_task_get)
    app.router.add_patch("/library/tasks/{id}", handle_library_task_update)
    app.router.add_delete("/library/tasks/{id}", handle_library_task_delete)
    app.router.add_post("/library/tasks/{id}/run", handle_library_task_run)
    app.router.add_post("/measure_object", handle_measure_object)
    app.router.add_post("/heightmap", handle_heightmap)
    app.router.add_post("/agent", handle_agent)
    app.router.add_post("/trace", handle_trace)
    app.router.add_get("/trace/{sid}/events", handle_trace_read)
    app.router.add_get("/trace/{sid}/manifest", handle_trace_read)
    app.router.add_get("/pose", handle_pose)
    app.router.add_post("/calibrate/extrinsics", handle_calibrate)
    app.router.add_get("/calibrate", handle_calibrate_status)
    app.router.add_post("/identify/run", handle_identify_run)
    app.router.add_post("/identify/sag", handle_identify_sag)
    app.router.add_get("/identify", handle_identify_status)
    app.router.add_post("/capture/pose", handle_capture_pose)
    for _asset in WEB_JS_ASSETS:
        app.router.add_get("/" + _asset, handle_web_js)
    app.router.add_get("/cad/manifest.json", handle_cad_manifest)
    app.router.add_get("/cad/meshes/{arm}/{name}", handle_cad_mesh)
    app.router.add_get("/cad/meshes/{name}", handle_cad_mesh)
    app.router.add_get("/captures/{id}/{name}", handle_file)
    app.router.add_get("/favicon.ico", handle_favicon)
    if not args.no_whip:
        for kind in ("whip", "whep", "whip2", "whep2"):
            app.router.add_post("/" + kind, handle_relay)
            app.router.add_patch("/" + kind + "/{session}", handle_relay)
            app.router.add_delete("/" + kind + "/{session}", handle_relay)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phone capture endpoint for the B601 host.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("REBOT_PORT", "8443")))
    parser.add_argument("--captures", default=str(WORK / "captures"))
    parser.add_argument("--cert", default=os.environ.get("REBOT_CERT", ""),
                        help="PEM certificate chain (TLS)")
    parser.add_argument("--key", default=os.environ.get("REBOT_KEY", ""),
                        help="PEM private key (TLS)")
    parser.add_argument("--token", default=os.environ.get("REBOT_TOKEN", ""),
                        help="shared secret; required on every POST")
    parser.add_argument("--allow-no-token", action="store_true",
                        default=os.environ.get("REBOT_ALLOW_NO_TOKEN", "0").strip().lower() in ("1", "true", "yes", "on"),
                        help="allow REBOT_EXECUTE=1 on a non-loopback address without REBOT_TOKEN (trusted LAN only)")
    parser.add_argument("--mediamtx", default=os.environ.get("REBOT_MEDIAMTX", "http://127.0.0.1:8889"),
                        help="MediaMTX base URL for the WHIP proxy")
    parser.add_argument("--whip-path", default="phone", help="MediaMTX path the phone publishes to")
    parser.add_argument("--whip-path-2", default=os.environ.get("REBOT_WHIP_PATH_2", "phone2"),
                        help="MediaMTX path for the second camera (/whip2, /whep2)")
    parser.add_argument("--no-whip", action="store_true", help="disable live preview publishing")
    parser.add_argument("--planner", default=os.environ.get("REBOT_PLANNER", "http://127.0.0.1:8000"),
                        help="arm gateway base URL")
    parser.add_argument("--planner-token", default=os.environ.get("REBOT_PLANNER_TOKEN", ""))
    parser.add_argument("--execute", action="store_true",
                        default=os.environ.get("REBOT_EXECUTE", "0") == "1",
                        help="allow /execute to move the arm (also needs the gateway's flag)")
    parser.add_argument("--calib-dir", default=os.environ.get("REBOT_CALIB_DIR", str(WORK / "calib")))
    parser.add_argument("--calib", default=os.environ.get("REBOT_CALIB", ""),
                        help="calibration JSON; default is the newest in --calib-dir")
    parser.add_argument("--marker-at", default=os.environ.get("REBOT_MARKER_AT", ""),
                        help="'x,y,z' or 'x,y,z,yaw' of the base marker in the robot's frame "
                             "(metres, degrees): a capture that sees it writes the rig; a "
                             "sweep needs no tap")
    parser.add_argument("--marker-size", type=float,
                        default=float(os.environ.get("REBOT_MARKER_SIZE", "0.04")),
                        help="the marker's printed side in metres (default 0.04)")
    parser.add_argument("--hover-m", type=float, default=None,
                        help="height of the tap plane above the worktop, in metres; "
                             "also the lowest tip z the planner accepts")
    parser.add_argument("--vertical-hover-m", type=float, default=None,
                        help="default tap height and floor in top-down/vertical mode, in metres (default 0.0)")
    parser.add_argument("--extrinsics", default="",
                        help="a fitted rig JSON; default is "
                             "<calib-dir>/extrinsics-fixed.json when it exists")
    parser.add_argument("--camera", default=os.environ.get("REBOT_CAMERA", ""),
                        help="rtsp://, http:// snapshot, or device:N, for the automatic sweep")
    parser.add_argument("--camera-2", default=os.environ.get("REBOT_CAMERA_2", ""),
                        help="optional second camera URL (e.g. rtsp://mediamtx:8554/phone2)")
    parser.add_argument("--calib-2", default=os.environ.get("REBOT_CALIB_2", ""),
                        help="optional intrinsics JSON for camera 2 (defaults to camera 1 calib)")
    parser.add_argument("--camera-mode", default=os.environ.get("REBOT_CAMERA_MODE", ""),
                        help="optional default mode for camera 1: fixed or handheld")
    parser.add_argument("--camera2-mode", default=os.environ.get("REBOT_CAMERA2_MODE", ""),
                        help="optional default mode for camera 2: fixed or handheld")
    parser.add_argument("--mediamtx-api", default=os.environ.get("REBOT_MEDIAMTX_API",
                                                                 "http://127.0.0.1:9997"),
                        help="MediaMTX control API, used to record a sweep")
    parser.add_argument("--recordings", default=os.environ.get("REBOT_RECORDINGS",
                                                               str(WORK / "recordings")),
                        help="where MediaMTX writes its recordings")
    parser.add_argument("--witness-max-px", type=float,
                        default=float(os.environ.get("REBOT_WITNESS_MAX_PX", "2.0")),
                        help="refuse a capture whose background drifted more than this, px")
    parser.add_argument("--plane-z", type=float, default=float(os.environ.get("REBOT_PLANE_Z", "0.0")))
    parser.add_argument("--tool-axis", default=os.environ.get("REBOT_TOOL_AXIS", "current"))
    parser.add_argument("--yaw", type=float, default=float(os.environ.get("REBOT_YAW", "0")))
    # The chat sidebar on /live. An OpenAI-compatible endpoint; set it empty to
    # disable the sidebar. The model has to be able to see, and this is the only
    # place it is named -- the page cannot change it. The default is the host's
    # own Ollama; compose overrides it with the container's view of the host.
    parser.add_argument("--llm-url",
                        default=os.environ.get("REBOT_LLM_URL",
                                               "http://localhost:11434/v1/chat/completions"),
                        help="OpenAI-compatible chat endpoint for the /live agent sidebar")
    parser.add_argument("--llm-model", default=os.environ.get("REBOT_LLM_MODEL", "Qwen3.8-27B"),
                        help="model name that endpoint expects; it must accept images")
    parser.add_argument("--llm-token", default=os.environ.get("REBOT_LLM_TOKEN", ""),
                        help="bearer token for that endpoint, if it needs one")
    parser.add_argument("--llm-temperature", type=float,
                        default=float(os.environ.get("REBOT_LLM_TEMPERATURE", "0.2")))
    parser.add_argument("--llm-max-tokens", type=int,
                        default=int(os.environ.get("REBOT_LLM_MAX_TOKENS", "2048")))
    parser.add_argument("--llm-thinking",
                        default=os.environ.get("REBOT_LLM_THINKING", ""),
                        help="override endpoint thinking mode: '0'/'false' to disable, "
                             "'1'/'true' to enable, empty to inherit endpoint default")
    parser.add_argument("--llm-context-tokens", type=int,
                        default=int(os.environ.get("REBOT_LLM_CONTEXT_TOKENS", "0") or 0),
                        help="context window override; 0 reads meta.n_ctx from /v1/models")
    parser.add_argument("--llm-timeout", type=float,
                        default=float(os.environ.get("REBOT_LLM_TIMEOUT", "300")),
                        help="seconds to wait for one model turn")
    parser.add_argument("--max-mb", type=int, default=25, help="largest accepted frame, MB")
    parser.add_argument("--traces-dir", default=os.environ.get("REBOT_TRACES_DIR",
                                                               str(WORK / "traces")),
                        help="where session traces and their blobs are written")
    parser.add_argument("--trace-retention-days", type=int,
                        default=int(os.environ.get("REBOT_TRACE_RETENTION_DAYS", "30")),
                        help="prune session dirs and unreferenced blobs older than this")
    parser.add_argument("--no-trace", action="store_true",
                        help="disable session trace collection entirely (sensitive deployments)")
    parser.add_argument("--pg-dsn", default=os.environ.get("REBOT_PG_DSN", ""),
                        help="substrate Postgres DSN; when set, traces go to PG (the new stack) "
                             "instead of the file log (spec §8 cutover)")
    parser.add_argument("--pg-workspace", default=os.environ.get("REBOT_PG_WORKSPACE", "default"),
                        help="workspace id for trace sessions in the substrate")
    parser.add_argument("--pg-arm", default=os.environ.get("REBOT_PG_ARM", "b601"),
                        help="arm id in the substrate (default: REBOT_PG_ARM or b601)")
    parser.add_argument("--workflow-url", default=os.environ.get("REBOT_WORKFLOW_URL", ""),
                        help="isolated execute/extract/detect activity URL; when set with a "
                             "PG DSN, /execute runs the durable execute->oracle workflow")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if bool(args.cert) != bool(args.key):
        raise SystemExit("--cert and --key must be given together")
    if args.cert and not (Path(args.cert).is_file() and Path(args.key).is_file()):
        # This is the state a fresh `compose up` lands in: the stack is up and
        # reachable, the camera is not. Say so once instead of crash-looping.
        print("warning: %s or %s is missing: serving plain http." % (args.cert, args.key))
        print("         The phone will refuse the camera until make_cert.py has run.")
        args.cert = args.key = ""
    if not args.cert:
        print("warning: no --cert/--key: the phone will refuse getUserMedia on plain http\n"
              "         (run make_cert.py and pass the files, or use mkcert)")

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    host_norm = args.host.strip().strip("[]").lower()
    is_loopback = host_norm in ("localhost", "::1") or host_norm.startswith("127.")
    if args.execute and not args.token.strip() and not is_loopback:
        if not args.allow_no_token:
            logging.error(
                "refusing REBOT_EXECUTE=1 on non-loopback %s without REBOT_TOKEN "
                "(set REBOT_TOKEN, bind 127.0.0.1, or pass --allow-no-token on a trusted LAN)",
                args.host,
            )
            return 2
        logging.warning(
            "REBOT_EXECUTE=1 on non-loopback %s without REBOT_TOKEN (--allow-no-token enabled)",
            args.host,
        )

    ssl_context = None
    if args.cert:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(args.cert, args.key)

    app = build_app(args)
    scheme = "https" if ssl_context else "http"
    ip = lan_ip()
    print("capture server %s" % VERSION)
    print("  listen   : %s://%s:%d" % (scheme, args.host, args.port))
    print("  phone    : %s://%s:%d/" % (scheme, ip, args.port))
    print("  captures : %s" % app["captures"])
    print("  whip     : %s" % (app["whip_url"] or "disabled"))
    print("  planner  : %s%s" % (app["planner"],
                                  "  (execute on)" if app["execute"] else "  (execute off)"))
    print("  calib    : %s" % app["calib"])
    if app["rig"] is None:
        marker = app["marker"]
        print("  marker   : %s" % ("%.0f mm at (%.3f, %.3f, %.3f), heading %.1f deg"
                                   % (marker["size_m"] * 1000, marker["at"][0], marker["at"][1],
                                      marker["at"][2], math.degrees(marker["yaw"]))
                                   if marker else "none: handheld mode will refuse, fixed needs a rig"))
    else:
        rig = app["rig"]
        print("  camera   : fixed, %s, rms %.2f px" % (rig.fingerprint, rig.rms_px))
        print("             %s" % rig.describe().splitlines()[0])
        print("             witness %s, limit %.1f px"
              % ("on" if app["witness"] is not None else "MISSING", app["witness_max_px"]))
    print("  mode     : default %s, hover %.0f mm, tip %.0f mm below the flange"
          % (effective_mode(app), app["hover_m"] * 1000, app["tip_m"] * 1000))
    if app["camera"]:
        print("  sweep    : %s (POST /calibrate/extrinsics)" % app["camera"])
    print("  agent    : %s" % ("%s at %s" % (app["llm_model"], app["llm_url"])
                                if app["llm_url"] else
                                "off (set REBOT_LLM_URL to enable the /live chat sidebar)"))
    print("  traces   : %s" % ("%s (retention %d days)" % (app["traces_dir"],
                                                            app["trace_retention_days"])
                                if app["traces"] is not None else "disabled (--no-trace)"))
    print("  auth     : %s" % ("token required on writes" if args.token else "open on the LAN"))
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_context,
                print=None, shutdown_timeout=2.0)
    return 0


if __name__ == "__main__":
    main()
