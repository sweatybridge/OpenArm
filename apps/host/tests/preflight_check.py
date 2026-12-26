#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only bring-up pre-flight and FK ruler-check utility for B601-RS.

Adapted from Yakamoz-27/rebot-b601-pingpong (`real/read_joints.py` and
`real/goto_pose.py` commit `c06f1f6`). Never enables motors or commands motion;
verifies starting-pose proximity, prints FK end-effector position in mm for a
physical ruler check, and computes optional mounting-offset deltas while
preserving existing return-home workflows (`ramp_home` / `POST /home`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HOST_APP = Path(__file__).resolve().parents[1] / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(Path(__file__).resolve().parents[1] / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(HOST_APP) not in sys.path:
    sys.path.insert(0, str(HOST_APP))

import b601_ik  # noqa: E402


def evaluate_preflight(
    q_rad: list[float] | np.ndarray,
    *,
    rest_q: list[float] | np.ndarray | None = None,
    max_rest_err_rad: float = 0.15,
    expected_ee_mm: tuple[float, float, float] | None = None,
    max_ee_err_mm: float = 15.0,
) -> dict:
    """Evaluate read-only joint angles for limit safety, rest-pose proximity, and FK ruler check."""
    q = np.asarray(q_rad, dtype=float).reshape(-1)
    if q.size < 6:
        raise ValueError(f"expected at least 6 joint angles, got {q.size}")
    q6 = q[:6]
    if not np.isfinite(q6).all():
        raise ValueError(f"non-finite joint angles in preflight check: {q6.tolist()}")
    limits = np.asarray(b601_ik.LIMITS, dtype=float)
    out_of_bounds = []
    for i in range(6):
        if q6[i] < limits[i, 0] - 0.01 or q6[i] > limits[i, 1] + 0.01:
            out_of_bounds.append({"joint": i + 1, "q_rad": round(float(q6[i]), 4), "limits": [float(limits[i, 0]), float(limits[i, 1])]})

    if rest_q is None:
        rest = np.zeros(6, dtype=float)
    else:
        rest_arr = np.asarray(rest_q, dtype=float).reshape(-1)
        if rest_arr.size < 6 or not np.isfinite(rest_arr[:6]).all():
            raise ValueError("rest_q must contain at least 6 finite joint angles")
        rest = rest_arr[:6]
    rest_diff = q6 - rest
    max_rest_diff = float(np.max(np.abs(rest_diff)))
    near_rest = max_rest_diff <= float(max_rest_err_rad)

    T_ee = b601_ik.forward(q6)
    ee_mm = T_ee[:3, 3] * 1000.0
    ruler_check = None
    if expected_ee_mm is not None:
        exp = np.asarray(expected_ee_mm, dtype=float).reshape(3)
        if not np.isfinite(exp).all():
            raise ValueError("expected_ee_mm must contain 3 finite coordinates")
        delta = ee_mm - exp
        norm_mm = float(np.linalg.norm(delta))
        ruler_check = {
            "expected_mm": [round(float(v), 2) for v in exp],
            "delta_mm": [round(float(v), 2) for v in delta],
            "error_mm": round(norm_mm, 2),
            "within_tol": norm_mm <= float(max_ee_err_mm),
        }

    return {
        "ok": len(out_of_bounds) == 0 and (ruler_check is None or ruler_check["within_tol"]),
        "q_rad": [round(float(v), 5) for v in q6],
        "out_of_bounds": out_of_bounds,
        "near_rest": near_rest,
        "max_rest_err_rad": round(max_rest_diff, 5),
        "ee_fk_mm": [round(float(v), 2) for v in ee_mm],
        "ruler_check": ruler_check,
    }


def fetch_pose_readonly(edge_url: str, timeout_s: float = 2.0, *, token: str | None = None) -> list[float]:
    """Read current joint angles via `GET /pose` without enabling or moving the arm."""
    parsed = urllib.parse.urlsplit(edge_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"edge_url must be an http(s) URL, got {edge_url!r}")
    url = edge_url.rstrip("/") + "/pose"
    headers = {}
    auth_token = token if token is not None else os.environ.get("REBOT_EDGE_TOKEN", "")
    if auth_token:
        headers["X-Rebot-Token"] = auth_token
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("ok") or "q" not in data:
        raise RuntimeError(f"invalid /pose response from {url}: {data}")
    return [float(v) for v in data["q"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only B601 pre-flight and FK ruler check")
    ap.add_argument("--edge", default="http://127.0.0.1:8081", help="edge HTTP URL for GET /pose")
    ap.add_argument("--token", default=None, help="Optional X-Rebot-Token (defaults to REBOT_EDGE_TOKEN env var)")
    ap.add_argument("--expected-mm", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    q = fetch_pose_readonly(args.edge, token=args.token)
    rep = evaluate_preflight(q, expected_ee_mm=tuple(args.expected_mm) if args.expected_mm else None)
    if args.as_json:
        print(json.dumps(rep, indent=2))
    else:
        x, y, z = rep["ee_fk_mm"]
        print(f"FK end-effector: x={x:.1f} mm  y={y:.1f} mm  z={z:.1f} mm  near_rest={rep['near_rest']}")
        if rep["ruler_check"]:
            rc = rep["ruler_check"]
            print(f"Ruler delta: {rc['delta_mm']} mm (|err|={rc['error_mm']:.2f} mm, ok={rc['within_tol']})")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
