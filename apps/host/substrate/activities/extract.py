"""Isolated FFmpeg/OpenCV hold-frame extraction activity (DB-backed & stateless)."""
from __future__ import annotations

import base64
import binascii
import math
import os
import tempfile

import cv2
import extract as extract_mod
import media_safety
import numpy as np

from .common import BadRequestError, NotFoundError

_EDGE_TOL = 1e-6


def _frame_time(pos_ms: float, idx: int, fps: float) -> float:
    if pos_ms and pos_ms > 0:
        return pos_ms / 1000.0
    if fps and fps > 0:
        return idx / fps
    return 0.0


def decode_best_frame_for_window(fragments: list[dict], w0: float, w1: float,
                                 target_t: float) -> tuple[float, np.ndarray] | None:
    """Decode only the single frame closest to SQL-computed `target_t` within [w0, w1]."""
    best: tuple[float, float, np.ndarray] | None = None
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


def extract(store, exec_id: str) -> dict:
    """Single DB fetch (`extraction_plan` + needed fragments) + bounded single-frame decode."""
    try:
        plan, by_seq = store.extraction_plan_with_fragments(exec_id)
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
                    pp_h, pp_w = pp_frame.shape[:2]
                    post_park_sha = store.record_post_exec_still(
                        plan["episode_id"], buf_pp.tobytes(), arm_id=plan.get("arm_id"),
                        t=pp_t, width=pp_w, height=pp_h,
                    )

    if hold_metas:
        persisted = store.store_execution_stills(exec_id, hold_metas, jpeg_blobs)
        out = {
            "stored": int(persisted.get("stored") or 0),
            "holds": persisted.get("holds") or [],
            "missed": missed,
        }
    else:
        out = {"stored": 0, "holds": [], "missed": missed}
    if post_park_sha:
        out["post_park_frame"] = post_park_sha
    return out
