"""Isolated green-tip detection & offline post-grasp verification activity."""
from __future__ import annotations

import base64

import cv2
import numpy as np
import oracle_vision

from .common import ActivityConfig, NotFoundError, first_grasp_release_pair


def _scaled_K(K: np.ndarray, calib_size, frame: np.ndarray) -> np.ndarray:
    if calib_size and len(calib_size) >= 2 and (
        int(frame.shape[1]) != int(calib_size[0]) or int(frame.shape[0]) != int(calib_size[1])
    ):
        import calib as calib_mod
        return calib_mod.scale_K(
            K, (int(calib_size[0]), int(calib_size[1])),
            (int(frame.shape[1]), int(frame.shape[0])),
        )
    return K


def _detect_holds(req: dict, by_sha: dict[str, bytes], dry: bool,
                  K, dist, T, tip, calib_size):
    detections: dict = {}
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
        if dry:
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
            K_use = _scaled_K(K, calib_size, frame)
            found = oracle_vision.detect_tip(frame, q6, K_use, dist, T, tip, scale=scale)
        detections[str(hold["index"])] = {
            "uv": ([float(found["uv"][0]), float(found["uv"][1])] if found else None),
            "score": (float(found["score"]) if found else None),
            "detector": (found["detector"] if found else None),
            "image_size": [int(frame.shape[1]), int(frame.shape[0])],
            "grid_scale": round(float(scale), 4),
            "frame": sha,
        }
    return detections, upright_by_index, q6_by_index, cached_turn


def _verify_grasp_outcome(req: dict, by_sha: dict[str, bytes], dry: bool,
                          upright_by_index, q6_by_index, cached_turn,
                          K, dist, T, calib_size) -> dict | None:
    targets = req.get("targets") or []
    edge_checks = req.get("grasp_checks") if isinstance(req.get("grasp_checks"), list) else []
    edge_slips = req.get("grasp_slips") if isinstance(req.get("grasp_slips"), list) else []
    failed_edge_check = next(
        (gc for gc in edge_checks if isinstance(gc, dict) and gc.get("grasped") is False),
        None,
    )
    tel_end_t = float(req["telemetry_end_t"]) if req.get("telemetry_end_t") is not None else None
    if failed_edge_check is not None:
        out = {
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
            out["motor7_grasp_slips"] = edge_slips
        return out

    if dry or not req.get("sequence") or not targets or 1 not in upright_by_index:
        return None
    pick_tgt, place_tgt = first_grasp_release_pair(targets)
    pick_pt = pick_tgt.get("point") if isinstance(pick_tgt, dict) else None
    place_pt = place_tgt.get("point") if isinstance(place_tgt, dict) else None
    if not pick_pt or len(pick_pt) < 3:
        return None

    pre_img, pre_scale = upright_by_index[1]
    K_use = _scaled_K(K, calib_size, pre_img)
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
    gv = None
    if aborted_before_place:
        gv = {
            "grasped": False,
            "confidence": "high",
            "reason": "aborted_before_place",
            "source": "aborted",
            "place_arrived": False,
            "telemetry_end_t": tel_end_t,
        }
    elif pick_uv is not None and pp_img is not None:
        gv = oracle_vision.verify_grasp(
            pre_img, pp_img, pick_uv, scale=pre_scale,
            post_q6=q6_by_index.get(1), K=K_use, dist=dist, T_base_cam=T,
            place_uv=place_uv)
        gv["source"] = "post_park"
        gv["post_park_frame"] = pp_sha
    elif pick_uv is not None and 3 in upright_by_index:
        post_img, _post_scale = upright_by_index[3]
        gv = oracle_vision.verify_grasp(
            pre_img, post_img, pick_uv, scale=pre_scale,
            post_q6=q6_by_index.get(3), K=K_use, dist=dist, T_base_cam=T,
            place_uv=place_uv)
        gv["source"] = "hold_3"
    if gv is not None and edge_checks:
        gv["motor7_grasp_checks"] = edge_checks
    if gv is not None and edge_slips:
        gv["motor7_grasp_slips"] = edge_slips
    return gv


def detect(store, cfg: ActivityConfig, exec_id: str) -> dict:
    try:
        req, by_sha = store.detect_request_with_stills(exec_id)
    except Exception as exc:
        if "unknown execution" in str(exc):
            raise NotFoundError(str(exc)) from exc
        raise
    if not req or req.get("error"):
        return {"detections": {}, "error": (req or {}).get("error", "no detect request")}

    K = dist = T = tip = calib_size = None
    if not cfg.dry:
        K = np.asarray(req["K"], dtype=float)
        dist = np.asarray(req["dist"], dtype=float).reshape(-1)
        T = np.asarray(req["T_base_cam"], dtype=float)
        tip = np.asarray(req["tip_offset"], dtype=float).reshape(-1)
        calib_size = req.get("image_size")

    detections, upright_by_index, q6_by_index, cached_turn = _detect_holds(
        req, by_sha, cfg.dry, K, dist, T, tip, calib_size,
    )
    grasp_verification = _verify_grasp_outcome(
        req, by_sha, cfg.dry, upright_by_index, q6_by_index, cached_turn,
        K, dist, T, calib_size,
    )
    out = {"detections": detections}
    if grasp_verification is not None:
        out["grasp_verification"] = grasp_verification
    return out
