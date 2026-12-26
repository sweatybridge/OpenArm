#!/usr/bin/env python3
"""Extract recordings, phase-aligned storyboards, oracle hold grid, and repro metadata zip
for a batch of B601-RS executions stored in Postgres.

Run inside rebot-capture-capture-1:
    docker exec -i rebot-capture-capture-1 python - /app/work/batch_manifest.json \
        < skills/batch-validation/scripts/extract_and_bundle.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

_REPO_LIB = Path(__file__).resolve().parents[3] / "apps" / "host" / "lib"
for _candidate in ("/app/lib", "/app/substrate", str(_REPO_LIB)):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

import mcap_export  # noqa: E402
import media_safety  # noqa: E402
import oracle  # noqa: E402


DEFAULT_BATCH_GATE = oracle.Gate(
    name="batch-validation",
    accept_when=(
        oracle.Threshold(metric="motion/track_err_max_rad", maximum=0.10),
        oracle.Threshold(metric="motion/acc_meas_max_rads2", maximum=25.0),
        oracle.Threshold(metric="motion/jerk_cmd_max_rads3", maximum=150.0),
    ),
    quarantine_when=(
        oracle.Threshold(metric="video/black_frame_pct", minimum=20.0),
        oracle.Threshold(metric="witness_drift_px", minimum=10.0),
        oracle.Threshold(metric="telemetry/nan_step_count", minimum=1.0),
    ),
    quarantine_tags=("batch-quarantine",),
)


def _sanitize_json(obj):
    """Replace non-finite floats with None so strict allow_nan=False JSON always succeeds."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def dump_strict_json(obj) -> str:
    return json.dumps(_sanitize_json(obj), indent=2, default=default_json, allow_nan=False) + "\n"


def _safe_nanargmax(arr: np.ndarray) -> int | None:
    finite = np.isfinite(arr)
    if not np.any(finite):
        return None
    masked = np.where(finite, arr, -np.inf)
    return int(np.argmax(masked))


def _safe_nanstat(fn, arr: np.ndarray, *args) -> float | None:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    val = float(fn(finite, *args))
    return val if math.isfinite(val) else None


def default_json(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes:{len(obj)}>"
    return str(obj)


def analyze_motion(tel_doc: dict | None, t_offset: float = 0.0) -> dict:
    """Compute 50 Hz smoothness, tracking error, and fail-closed telemetry quality metrics.

    Never crashes on all-NaN or stalled-clock (`dt <= 0`) trajectories; withholds
    verdict-shaped velocity/acc/jerk keys when `measurable_step_count == 0`.
    """
    if not isinstance(tel_doc, dict):
        return {}
    samples = tel_doc.get("samples") or []
    tq = oracle.telemetry_quality(samples)
    out: dict = {
        "sample_count": len(samples),
        "measurable_step_count": tq["measurable_step_count"],
        "nonpositive_dt_count": tq["nonpositive_dt_count"],
        "nan_step_count": tq["nan_step_count"],
        "abort": tel_doc.get("abort"),
        "gripper_stall": tel_doc.get("gripper_stall"),
    }
    if len(samples) < 5 or tq["measurable_step_count"] == 0:
        return out

    t = np.array([
        float(s["t"]) if isinstance(s.get("t"), (int, float)) and not isinstance(s.get("t"), bool) else np.nan
        for s in samples
    ], dtype=float)
    dt = np.diff(t)
    dt_valid = dt[np.isfinite(dt) & (dt > 1e-4)]
    if len(dt_valid):
        out["dt_mean_ms"] = round(float(np.mean(dt_valid) * 1000.0), 3)
        out["dt_p95_ms"] = round(float(np.percentile(dt_valid, 95) * 1000.0), 3)
        out["dt_max_ms"] = round(float(np.max(dt_valid) * 1000.0), 3)

    def _mat(key: str) -> np.ndarray | None:
        rows = []
        for s in samples:
            v = s.get(key)
            if not isinstance(v, list) or len(v) < 6:
                return None
            rows.append([
                float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else np.nan
                for x in v
            ])
        return np.array(rows, dtype=float)

    q_cmd = _mat("cmd")
    q_meas = _mat("meas")
    if q_cmd is None or q_meas is None or q_cmd.shape != q_meas.shape:
        return out

    n_arm = min(6, q_cmd.shape[1])
    err = np.abs(q_cmd[:, :n_arm] - q_meas[:, :n_arm])
    rms = _safe_nanstat(lambda a: float(np.sqrt(np.mean(a ** 2))), err)
    p95 = _safe_nanstat(np.percentile, err, 95)
    emax = _safe_nanstat(np.max, err)
    if rms is not None:
        out["track_err_rms_rad"] = round(rms, 4)
    if p95 is not None:
        out["track_err_p95_rad"] = round(p95, 4)
    if emax is not None:
        out["track_err_max_rad"] = round(emax, 4)
        per_j = [_safe_nanstat(np.max, err[:, j]) for j in range(n_arm)]
        out["track_err_per_joint_max_rad"] = [round(v, 4) if v is not None else None for v in per_j]

    dt_col = np.where(np.isfinite(dt) & (dt > 1e-4), dt, np.nan)[:, None]
    v_meas = np.diff(q_meas[:, :n_arm], axis=0) / dt_col
    v_cmd = np.diff(q_cmd[:, :n_arm], axis=0) / dt_col
    a_meas = np.diff(v_meas, axis=0) / dt_col[1:]
    a_cmd = np.diff(v_cmd, axis=0) / dt_col[1:]
    j_meas = np.diff(a_meas, axis=0) / dt_col[2:]
    j_cmd = np.diff(a_cmd, axis=0) / dt_col[2:]

    v_meas_norm = np.linalg.norm(v_meas, axis=1)
    v_cmd_norm = np.linalg.norm(v_cmd, axis=1)
    a_meas_norm = np.linalg.norm(a_meas, axis=1)
    j_meas_norm = np.linalg.norm(j_meas, axis=1)
    j_cmd_norm = np.linalg.norm(j_cmd, axis=1)

    v_cmd_max = _safe_nanstat(np.max, v_cmd_norm)
    v_meas_max = _safe_nanstat(np.max, v_meas_norm)
    if v_cmd_max is not None:
        out["vel_cmd_max_rads"] = round(v_cmd_max, 3)
    if v_meas_max is not None:
        out["vel_meas_max_rads"] = round(v_meas_max, 3)

    v_hw = _mat("vel")
    if v_hw is not None:
        v_hw_max = _safe_nanstat(np.max, np.linalg.norm(v_hw[:, :n_arm], axis=1))
        if v_hw_max is not None:
            out["vel_hw_max_rads"] = round(v_hw_max, 3)

    rx_mat = _mat("rx_t")
    if rx_mat is not None:
        drx = np.diff(rx_mat[:, :n_arm], axis=0)
    else:
        rx_t = np.array([
            float(s["rx_t"]) if isinstance(s.get("rx_t"), (int, float)) and not isinstance(s.get("rx_t"), bool) else np.nan
            for s in samples
        ], dtype=float)
        drx = np.diff(rx_t)
    drx_valid = drx[np.isfinite(drx) & (drx > 1e-4)]
    if len(drx_valid) and len(dt_valid):
        nom_dt = float(np.median(dt_valid))
        out["rx_dt_jitter_max_ms"] = round(float(np.max(np.abs(drx_valid - nom_dt)) * 1000.0), 2)

    # Skip the initial servo-enable / stiction breakaway transient (< 0.20 s) when
    # scoring steady-state measured acceleration and jerk on full-length trajectories.
    startup_skip_s = 0.20
    a_meas_eval = a_meas_norm
    j_meas_eval = j_meas_norm
    t_finite = t[np.isfinite(t)]
    if len(t_finite) >= 2 and float(t_finite[-1] - t_finite[0]) >= 0.40:
        t0 = float(t_finite[0])
        a_mask = np.isfinite(t[1:-1]) & ((t[1:-1] - t0) >= startup_skip_s)
        j_mask = np.isfinite(t[2:-1]) & ((t[2:-1] - t0) >= startup_skip_s)
        masked_any = False
        if np.any(np.isfinite(a_meas_norm) & a_mask):
            a_meas_eval = np.where(a_mask, a_meas_norm, np.nan)
            masked_any = True
        if np.any(np.isfinite(j_meas_norm) & j_mask):
            j_meas_eval = np.where(j_mask, j_meas_norm, np.nan)
            masked_any = True
        if masked_any:
            out["startup_skip_s"] = startup_skip_s

    i_am = _safe_nanargmax(a_meas_eval)
    if i_am is not None:
        a_p95 = _safe_nanstat(np.percentile, a_meas_eval, 95)
        if a_p95 is not None:
            out["acc_meas_p95_rads2"] = round(a_p95, 2)
        out["acc_meas_max_rads2"] = round(float(a_meas_eval[i_am]), 2)
        if math.isfinite(float(t[i_am + 1])):
            out["acc_meas_max_t"] = round(float(t[i_am + 1]), 2)
            out["acc_meas_max_vid_t"] = round(float(t[i_am + 1] + t_offset), 2)
        out["acc_meas_max_per_joint"] = [
            round(float(v), 1) if math.isfinite(float(v)) else None for v in a_meas[i_am]
        ]

    i_jc = _safe_nanargmax(j_cmd_norm)
    if i_jc is not None:
        jc_rms = _safe_nanstat(lambda a: float(np.sqrt(np.mean(a ** 2))), j_cmd_norm)
        if jc_rms is not None:
            out["jerk_cmd_rms_rads3"] = round(jc_rms, 1)
        out["jerk_cmd_max_rads3"] = round(float(j_cmd_norm[i_jc]), 1)
        if math.isfinite(float(t[i_jc + 2])):
            out["jerk_cmd_max_t"] = round(float(t[i_jc + 2]), 2)
            out["jerk_cmd_max_vid_t"] = round(float(t[i_jc + 2] + t_offset), 2)
        out["jerk_cmd_max_per_joint"] = [
            round(float(v), 0) if math.isfinite(float(v)) else None for v in j_cmd[i_jc]
        ]

    i_jm = _safe_nanargmax(j_meas_eval)
    if i_jm is not None:
        jm_rms = _safe_nanstat(lambda a: float(np.sqrt(np.mean(a ** 2))), j_meas_eval)
        jm_p95 = _safe_nanstat(np.percentile, j_meas_eval, 95)
        if jm_rms is not None:
            out["jerk_meas_rms_rads3"] = round(jm_rms, 1)
        if jm_p95 is not None:
            out["jerk_meas_p95_rads3"] = round(jm_p95, 1)
        out["jerk_meas_max_rads3"] = round(float(j_meas_eval[i_jm]), 1)
        if math.isfinite(float(t[i_jm + 2])):
            out["jerk_meas_max_t"] = round(float(t[i_jm + 2]), 2)
            out["jerk_meas_max_vid_t"] = round(float(t[i_jm + 2] + t_offset), 2)
        out["jerk_meas_max_per_joint"] = [
            round(float(v), 0) if math.isfinite(float(v)) else None for v in j_meas[i_jm]
        ]

    if q_cmd.shape[1] >= 7:
        g_cmd = q_cmd[:, 6]
        g_meas = q_meas[:, 6]
        g_diff = np.abs(g_cmd - g_meas)
        gc_min, gc_max = _safe_nanstat(np.min, g_cmd), _safe_nanstat(np.max, g_cmd)
        gm_min, gm_max = _safe_nanstat(np.min, g_meas), _safe_nanstat(np.max, g_meas)
        gd_p95, gd_max = _safe_nanstat(np.percentile, g_diff, 95), _safe_nanstat(np.max, g_diff)
        if gc_min is not None and gc_max is not None:
            out["gripper_cmd_minmax"] = [round(gc_min, 3), round(gc_max, 3)]
        if gm_min is not None and gm_max is not None:
            out["gripper_meas_minmax"] = [round(gm_min, 3), round(gm_max, 3)]
        if gd_p95 is not None:
            out["gripper_err_p95"] = round(gd_p95, 3)
        if gd_max is not None:
            out["gripper_err_max"] = round(gd_max, 3)

    return out


def evaluate_batch_run_gate(
    verdict_doc: dict | None,
    tel_doc: dict | None,
    motion: dict,
    *,
    video_metrics: dict | None = None,
    gate: oracle.Gate = DEFAULT_BATCH_GATE,
) -> dict:
    """Evaluate raw evidence against declarative batch gate -> 3-state status."""
    samples = (tel_doc or {}).get("samples") if isinstance(tel_doc, dict) else None
    ev = oracle.evaluate_oracle_evidence(verdict_doc, samples=samples)
    flat_metrics = dict(ev["evidence"])
    for key in ("track_err_max_rad", "acc_meas_max_rads2", "jerk_cmd_max_rads3", "jerk_meas_max_rads3"):
        val = motion.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            flat_metrics[f"motion/{key}"] = float(val)
    for k, v in (video_metrics or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            flat_metrics[f"video/{k}"] = float(v)

    outcome = oracle.evaluate_gate(gate, flat_metrics)
    if isinstance(outcome, oracle.GateAbstained):
        gate_dict = {
            "gate": outcome.gate,
            "decision": "abstained",
            "unevaluated_patterns": list(outcome.unevaluated_patterns),
            "tags": list(outcome.tags),
        }
        runs = [{"name": gate.name, "status": "abstained"}]
    else:
        gate_dict = {
            "gate": outcome.gate,
            "decision": "quarantined" if outcome.quarantined else ("accepted" if outcome.accepted else "rejected"),
            "accepted": outcome.accepted,
            "quarantined": outcome.quarantined,
            "failed_thresholds": list(outcome.failed_thresholds),
            "triggered_quarantine": list(outcome.triggered_quarantine),
            "tags": list(outcome.tags),
        }
        runs = [{
            "name": gate.name,
            "status": "quarantined" if outcome.quarantined else "ok",
            "quarantined": outcome.quarantined,
        }]
    non_finite = any(p["kind"] == "non-finite-telemetry" for p in ev["verdict"]["problems"])
    status = oracle.episode_status(runs, quarantined=non_finite)
    return {
        "status": status,
        "gate": gate_dict,
        "evidence": flat_metrics,
        "oracle_verdict": ev["verdict"],
    }


def decode_frame_sequential(frags_paths: list[tuple[float, float, str]], vt: float) -> np.ndarray | None:
    """Seek 0.5 s before target timestamp and step forward sequentially to avoid H.264 keyframe drift."""
    for t0, t1, path in frags_paths:
        if t0 - 0.15 <= vt <= t1 + 0.15:
            cap = cv2.VideoCapture(path)
            try:
                if not cap.isOpened():
                    continue
                cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                if cap_w > 0 and cap_h > 0:
                    try:
                        media_safety.validate_frame_dimensions(cap_w, cap_h)
                    except (media_safety.UnsupportedVideo, ValueError):
                        continue
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                rel = max(0.0, vt - t0)
                if rel > 0.8:
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, rel - 0.5) * 1000.0)
                best = None
                idx = 0
                while True:
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    cur_t = t0 + (pos_ms / 1000.0 if pos_ms > 0 else idx / fps)
                    dist = abs(cur_t - vt)
                    if best is None or dist < best[0]:
                        best = (dist, frame)
                    if cur_t > vt + 0.15:
                        break
                    idx += 1
                if best is not None:
                    return best[1]
            finally:
                cap.release()
    return None


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: extract_and_bundle.py <manifest.json> [--zip-only] [--mcap]", file=sys.stderr)
        return 2
    manifest_path = Path(sys.argv[1])
    zip_only = "--zip-only" in sys.argv[2:]
    export_mcap = "--mcap" in sys.argv[2:]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    from store import SubstrateStore  # deferred so offline unit tests can import pure helpers

    out_dir = Path(manifest.get("out_dir") or "/app/work/export_batch")
    raw_dir = out_dir / "raw_frags"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = manifest.get("bundle_name") or (
        "repro-" + datetime.now(timezone.utc).strftime("%Y%m%d") + "-batch-validation.zip"
    )
    runs = manifest.get("runs") or []
    if not runs:
        print("Manifest has no 'runs' entries", file=sys.stderr)
        return 1

    store = SubstrateStore(os.environ["REBOT_PG_DSN"])

    with store.conn() as c:
        rig_row = c.execute(
            "SELECT r.*, c.k AS calib_k, c.dist AS calib_dist, c.image_size AS calib_image_size, c.calib_doc "
            "FROM world.shared_rig r JOIN world.calibration c ON c.calib_fingerprint = r.calib_fingerprint "
            "WHERE r.status = 'active' ORDER BY r.fitted DESC NULLS LAST LIMIT 1"
        ).fetchone()
        arm_cfg = c.execute("SELECT * FROM world.arm_config WHERE arm_id='b601'").fetchone()
    with store.conn() as c:
        sag_maps = c.execute(
            "SELECT * FROM learning.sag_map WHERE arm_id='b601' ORDER BY map_id DESC LIMIT 10"
        ).fetchall()
    print(f"Loaded env: rig={rig_row['rig_fingerprint'] if rig_row else None}, sag_maps={len(sag_maps)}")

    holds_rows_img = []
    run_payloads = []

    for run in runs:
        key = run["key"]
        eid = run["exec_id"]
        slug = run.get("slug") or f"{key}-{eid}"
        ep = "exec-" + eid

        with store.conn() as c:
            ex_row = c.execute("SELECT * FROM evidence.execution WHERE exec_id=%s", (eid,)).fetchone()
            plan_row = c.execute(
                "SELECT plan_id, episode_id, group_id, arm_id, blob_sha, metadata, snapshot, created_at "
                "FROM evidence.plan WHERE plan_id=%s",
                (eid,),
            ).fetchone()
            if ex_row and ex_row.get("verdict_id") is not None:
                verdict_row = c.execute(
                    "SELECT * FROM evidence.oracle_verdict WHERE id=%s",
                    (ex_row["verdict_id"],),
                ).fetchone()
            else:
                verdict_row = c.execute(
                    "SELECT * FROM evidence.oracle_verdict WHERE exec_id=%s ORDER BY id DESC LIMIT 1",
                    (eid,),
                ).fetchone()
            stills = c.execute(
                "SELECT id, purpose, arm_id, t, width, height, sha256, created_at "
                "FROM evidence.still WHERE episode_id=%s ORDER BY id",
                (ep,),
            ).fetchall()
            frags_meta = c.execute(
                "SELECT f.seq, f.t_start, f.t_end, f.codec, f.width, f.height, f.sha256, "
                "octet_length(b.bytes) AS size_bytes "
                "FROM evidence.media_fragment f JOIN evidence.blob b ON b.sha256 = f.sha256 "
                "WHERE f.episode_id=%s ORDER BY f.seq",
                (ep,),
            ).fetchall()
            frags_bytes = c.execute(
                "SELECT f.seq, f.t_start, f.t_end, b.bytes "
                "FROM evidence.media_fragment f JOIN evidence.blob b ON b.sha256 = f.sha256 "
                "WHERE f.episode_id=%s ORDER BY f.seq",
                (ep,),
            ).fetchall()
            detect_req = c.execute("SELECT execution_detect_request(%s) AS r", (eid,)).fetchone()["r"]

        plan_doc = json.loads(store.read_plan_blob(eid))
        tel_doc = store.read_telemetry_doc(eid)
        verdict_doc = (verdict_row or {}).get("doc") or {}
        t_off = float((ex_row or {}).get("t_offset") or 0.0)
        motion = analyze_motion(tel_doc, t_off)
        wps = plan_doc.get("waypoints") or []
        dur = float(wps[-1]["t"]) if wps else 0.0
        targets = ((plan_doc.get("capture") or {}).get("targets")) or []

        # Write raw MP4 fragments + generate storyboard unless --zip-only
        t_raw_dir = raw_dir / key
        t_raw_dir.mkdir(parents=True, exist_ok=True)
        storyboard_path = out_dir / f"storyboard_{key}.jpg"

        if not zip_only and frags_bytes:
            seg_paths = []
            res_summary = []
            for fb in frags_bytes:
                sp = t_raw_dir / f"seg_{fb['seq']:02d}.mp4"
                sp.write_bytes(bytes(fb["bytes"]))
                cap_v = cv2.VideoCapture(str(sp))
                w = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap_v.get(cv2.CAP_PROP_FPS)
                cap_v.release()
                res_summary.append(f"seq{fb['seq']}:{w}x{h}@{fps:.1f}fps[{fb['t_start']:.1f}-{fb['t_end']:.1f}s]")
                seg_paths.append((float(fb["t_start"]), float(fb["t_end"]), str(sp)))

            total_vid_t = float(frags_bytes[-1]["t_end"])
            if len(targets) >= 2:
                p1s, p1e = targets[0]["hold_t_start"], targets[0]["hold_t_end"]
                p2s, p2e = targets[1]["hold_t_start"], targets[1]["hold_t_end"]
                sample_ts = [
                    ("01 start", 0.5),
                    ("02 stage1", max(1.0, p1s - 2.2)),
                    ("03 enter1", max(1.5, p1s - 0.5)),
                    ("04 grasp_mid", (p1s + p1e) / 2.0),
                    ("05 grasp_end", p1e),
                    ("06 post_pick", p1e + 1.2),
                    ("07 transit_mid", (p1e + p2s) / 2.0),
                    ("08 enter2", max(p1e + 1.5, p2s - 0.6)),
                    ("09 place_start", p2s + 0.2),
                    ("10 release_end", p2e),
                    ("11 retract/ret", min(dur - 0.5, p2e + 2.0)),
                    ("12 final", min(total_vid_t - t_off - 0.3, dur + 1.5)),
                ]
            else:
                sample_ts = [(f"{i + 1:02d}", dur * i / 11.0) for i in range(12)]

            panels = []
            decoded_panels = 0
            black_panels = 0
            for lbl, pt in sample_ts:
                vt = max(0.1, min(total_vid_t - 0.2, pt + t_off))
                fr = decode_frame_sequential(seg_paths, vt)
                if fr is None:
                    fr = np.zeros((360, 640, 3), np.uint8)
                    cv2.putText(fr, "MISSING", (200, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                else:
                    decoded_panels += 1
                    if media_safety.is_black_frame(fr):
                        black_panels += 1
                    fr = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.rectangle(fr, (0, 0), (420, 34), (0, 0, 0), -1)
                cv2.putText(fr, f"{lbl}  t={pt:.1f}s (v={vt:.1f}s)", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
                panels.append(fr)
            video_metrics = {
                "storyboard_decoded_panels": decoded_panels,
                "black_frame_count": black_panels,
                "black_frame_pct": round(100.0 * black_panels / decoded_panels, 2) if decoded_panels else 100.0,
            }
            sheet = np.vstack([np.hstack(panels[r * 4:(r + 1) * 4]) for r in range(3)])
            cv2.imwrite(str(storyboard_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

            gate_eval = evaluate_batch_run_gate(verdict_doc, tel_doc, motion, video_metrics=video_metrics)

            print(f"=== {key} ({eid}) ===")
            print(f"  axis={plan_doc.get('tool_axis')} entry={plan_doc.get('entry')} pitch={plan_doc.get('marker_pitch_deg')} dur={dur:.2f}s t_off={t_off:.2f}s")
            print(f"  frags: {', '.join(res_summary)} | black_panels={black_panels}/{decoded_panels} ({video_metrics['black_frame_pct']}%)")
            print(f"  gate: status={gate_eval['status']} decision={gate_eval['gate']['decision']} tags={gate_eval['gate']['tags']}")
            print(f"  verdict={verdict_doc.get('verdict')} grasp={verdict_doc.get('grasp_verification')}")
            if motion.get("jerk_cmd_max_rads3") is not None:
                tick = (tel_doc or {}).get("tick") or {}
                print(
                    f"  motion: track_rms={motion['track_err_rms_rad']} max={motion['track_err_max_rad']}rad "
                    f"vel_cmd/meas={motion['vel_cmd_max_rads']}/{motion['vel_meas_max_rads']}rad/s "
                    f"acc_max={motion['acc_meas_max_rads2']}rad/s2@{motion['acc_meas_max_t']}s "
                    f"jerk_cmd_max={motion['jerk_cmd_max_rads3']}@{motion['jerk_cmd_max_t']}s "
                    f"jerk_meas_max={motion['jerk_meas_max_rads3']}@{motion['jerk_meas_max_t']}s "
                    f"per_joint={motion.get('jerk_meas_max_per_joint')} "
                    f"tick_mean/p95/max={tick.get('mean_ms')}/{tick.get('p95_ms')}/{tick.get('max_ms')}ms"
                )
            for h in verdict_doc.get("holds") or []:
                fl = h.get("flange_point")
                fc = h.get("tip_fk_cmd")
                fm = h.get("tip_fk_meas")
                dz_c = round(1000.0 * (fc[2] - fl[2]), 1) if fl and fc else None
                dz_m = round(1000.0 * (fm[2] - fl[2]), 1) if fl and fm else None
                herr = h.get("hold_error_rad") or []
                j2_err = round(float(herr[1]), 4) if len(herr) > 1 else None
                print(
                    f"    H{h['index']}: scale={h.get('grid_scale')} tip_err={h.get('tip_error_mm')}mm "
                    f"place_err={h.get('placement_mm')}mm dz_cmd/meas={dz_c}/{dz_m}mm j2_herr={j2_err} "
                    f"px_err={h.get('pixel_error_px')}px/{h.get('pixel_error_mm')}mm"
                )
            samples = (tel_doc or {}).get("samples") or []
            for ti, tg in enumerate(targets, 1):
                hs, he = tg.get("hold_t_start", 0), tg.get("hold_t_end", 0)
                ins = [s for s in samples if hs <= s.get("t", -1) <= he and len(s.get("cmd") or []) >= 7]
                if ins:
                    c0, c1 = ins[0]["cmd"][6], ins[-1]["cmd"][6]
                    m0, m1 = ins[0]["meas"][6], ins[-1]["meas"][6]
                    print(f"    m7 hold {ti}: cmd {c0:.2f}->{c1:.2f} meas {m0:.2f}->{m1:.2f} (end err={m1 - c1:+.3f} rad)")

        else:
            video_metrics = {}
            gate_eval = evaluate_batch_run_gate(verdict_doc, tel_doc, motion, video_metrics=video_metrics)

        mcap_info = None
        if export_mcap:
            mcap_path = out_dir / f"{slug}.mcap"
            mcap_info = mcap_export.export_bench_episode(
                mcap_path,
                episode_id=ep,
                telemetry_samples=(tel_doc or {}).get("samples") or (),
                rig_doc=dict(rig_row) if rig_row else None,
                oracle_doc=verdict_doc or None,
            )
            doc_rep = mcap_export.doctor([mcap_path])
            mcap_info["doctor_ok"] = doc_rep.ok
            mcap_info["doctor_findings"] = [
                {"code": f.code, "message": f.message} for f in doc_rep.files[0].findings
            ]
            print(f"  mcap: {mcap_path.name} ({mcap_info['bytes']} B, doctor_ok={doc_rep.ok})")

        # Build oracle hold panel row
        h_panels = []
        for h in (verdict_doc.get("holds") or [])[:3]:
            sha = h.get("frame")
            img = np.zeros((360, 640, 3), np.uint8)
            if sha:
                raw = store.get_blob(sha)
                dec = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if dec is not None:
                    img = cv2.resize(dec, (640, 360), interpolation=cv2.INTER_AREA)
            else:
                cv2.putText(img, "NO FRAME IN DOC", (140, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            info = (
                f"{key} H{h['index']} [{h['t_start']:.1f}-{h['t_end']:.1f}s] "
                f"err={h.get('pixel_error_px')}px/{h.get('pixel_error_mm')}mm sc={h.get('grid_scale')}"
            )
            cv2.rectangle(img, (0, 0), (640, 32), (0, 0, 0), -1)
            cv2.putText(img, info, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1)
            h_panels.append(img)
        while len(h_panels) < 3:
            h_panels.append(np.zeros((360, 640, 3), np.uint8))
        holds_rows_img.append(np.hstack(h_panels[:3]))

        run_payloads.append(
            (run, slug, ex_row, plan_row, plan_doc, tel_doc, verdict_doc, stills, frags_meta, detect_req, storyboard_path, motion, video_metrics, gate_eval, mcap_info)
        )

    holds_sheet_path = out_dir / "oracle_holds_all.jpg"
    if holds_rows_img:
        cv2.imwrite(str(holds_sheet_path), np.vstack(holds_rows_img), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # Package enriched repro zip atomically (sibling .tmp + os.replace)
    zip_path = out_dir / bundle_name
    summary_index = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": manifest.get("git_commit") or os.environ.get("REBOT_GIT_COMMIT") or None,
        "runs": [],
    }

    fd_tmp, tmp_zip_name = tempfile.mkstemp(prefix=f".{bundle_name}.", suffix=".tmp", dir=str(out_dir))
    os.close(fd_tmp)
    tmp_zip_path = Path(tmp_zip_name)
    try:
        with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            if rig_row:
                zf.writestr("env/rig_and_calibration.json", dump_strict_json(rig_row))
            if arm_cfg:
                zf.writestr("env/arm_config.json", dump_strict_json(arm_cfg))
            if sag_maps:
                zf.writestr("env/sag_maps.json", dump_strict_json(sag_maps))
            if holds_sheet_path.is_file():
                zf.write(holds_sheet_path, "oracle_holds_all.jpg", compress_type=zipfile.ZIP_STORED)

            for run, slug, ex_row, plan_row, plan_doc, tel_doc, verdict_doc, stills, frags_meta, detect_req, sb_path, motion, video_metrics, gate_eval, mcap_info in run_payloads:
                eid = run["exec_id"]
                prefix = f"runs/{eid}/"
                sha_to_local = {}
                for idx, st in enumerate(stills, 1):
                    local_rel = f"stills/still_{st['purpose']}_{idx}.jpg"
                    sha_to_local[st["sha256"]] = local_rel
                    try:
                        zi = zipfile.ZipInfo(prefix + local_rel)
                        zi.compress_type = zipfile.ZIP_STORED
                        zf.writestr(zi, store.get_blob(st["sha256"]))
                    except Exception:
                        pass
                if isinstance(detect_req, dict):
                    for h in detect_req.get("holds") or []:
                        if h.get("frame") in sha_to_local:
                            h["local_file"] = sha_to_local[h["frame"]]

                wps = plan_doc.get("waypoints") or []
                plan_meta = {k: v for k, v in plan_doc.items() if k != "waypoints"}
                plan_meta["waypoint_count"] = len(wps)
                plan_meta["duration_s"] = wps[-1]["t"] if wps else 0.0
                tel_summary = {k: v for k, v in (tel_doc or {}).items() if k != "samples"}
                tel_summary["sample_count"] = len((tel_doc or {}).get("samples") or [])

                meta = {
                    "key": run["key"],
                    "exec_id": eid,
                    "recording_filename": slug + ".mp4",
                    "strategy": run.get("strategy", ""),
                    "grade": run.get("grade", ""),
                    "status": gate_eval["status"],
                    "gate": gate_eval["gate"],
                    "video_metrics": video_metrics,
                    "mcap": mcap_info,
                    "plan_record": plan_row,
                    "plan_metadata": plan_meta,
                    "execution": ex_row,
                    "telemetry_summary": tel_summary,
                    "motion_metrics": motion,
                    "stills": stills,
                    "recording_fragments": frags_meta,
                }
                summary_index["runs"].append({
                    "key": run["key"],
                    "exec_id": eid,
                    "recording_filename": slug + ".mp4",
                    "strategy": run.get("strategy", ""),
                    "grade": run.get("grade", ""),
                    "status": gate_eval["status"],
                    "gate": gate_eval["gate"],
                    "video_metrics": video_metrics,
                    "mcap": mcap_info,
                    "tool_axis": plan_doc.get("tool_axis"),
                    "entry": plan_doc.get("entry"),
                    "marker_pitch_deg": plan_doc.get("marker_pitch_deg"),
                    "duration_s": plan_meta["duration_s"],
                    "waypoint_count": plan_meta["waypoint_count"],
                    "motion_metrics": motion,
                    "verdict": verdict_doc.get("verdict"),
                    "grasp_verification": verdict_doc.get("grasp_verification"),
                })

                zf.writestr(prefix + "metadata.json", dump_strict_json(meta))
                zf.writestr(prefix + "execution.json", dump_strict_json(ex_row))
                zf.writestr(prefix + "plan.json", dump_strict_json(plan_doc))
                zf.writestr(prefix + "telemetry.json", dump_strict_json(tel_doc))
                zf.writestr(prefix + "verdict.json", dump_strict_json(verdict_doc))
                zf.writestr(prefix + "detect_request.json", dump_strict_json(detect_req))
                if sb_path.is_file():
                    zf.write(sb_path, prefix + "storyboard.jpg", compress_type=zipfile.ZIP_STORED)
                after_img = Path(run["after_image"]) if run.get("after_image") else None
                if after_img and after_img.is_file():
                    zf.write(after_img, prefix + "after.jpg", compress_type=zipfile.ZIP_STORED)

            zf.writestr("summary.json", dump_strict_json(summary_index))
        os.replace(str(tmp_zip_path), str(zip_path))
    except BaseException:
        try:
            tmp_zip_path.unlink()
        except OSError:
            pass
        raise

    print(f"Wrote repro bundle: {zip_path} ({zip_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
