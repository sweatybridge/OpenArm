#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A printed square on the base plate: the camera pose without the arm.

The tip-sweep solves for the camera from the arm's own motion, which means it has
to *see* the tip in every frame -- and on a cluttered bench, with a gripper whose
appearance changes as the wrist turns, that is where it keeps failing. A marker
pasted on the base inverts the problem: the camera's pose relative to the marker
is a plain PnP, exact to a millimetre, and the arm never enters it.

The standard placement is the upright one: the tag stands on the side of the base
column, its printed face pointing along the heading, so a phone or a fixed camera
sees it face-on. `base_from_marker` places that frame in the robot's base frame
from four numbers the installer measures once. (`mode="flat"` remains for a tag
lying on the plate; the hand-held and fixed workflows both use "vertical".)

Everything downstream gets better for free: with the camera known to a pixel, the
tip detector's projection lands on the gripper, so the sweep becomes a
*verification* rather than a search.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_ID = 0
SIZE_M = 0.04                 # the standard tag: 4 cm across the black square
QUIET_M = 0.01                # white margin the detector needs around it
# A planar tag has two mirror poses that reproject the corners almost identically
# when it is small and nearly face-on; the RMS gap can be a fraction of a pixel.
# Sub-pixel corner noise is ~0.3-0.5 px, so two front-facing branches whose RMS
# differs by less than this are statistically tied -- pixel error cannot pick the
# real one. camera_solve breaks such a tie with the physical prior (the camera is
# above the base plane) instead of leaving it to min-RMS.
BRANCH_RMS_TOL_PX = 0.5

# The standard placement, from the RS URDF's base_link.STL: a 140 x 200 x 10 mm
# foot plate under a round column of radius ~47.5 mm that rises to z = 75 mm, with
# the J1 axis through its centre. The tag is centred on the column's +y side at
# mid-height, its face pointing +y. Radius is the surface at that height, plus the
# sticker's own thickness. An installer's tape measure is within a millimetre of
# this, and a millimetre here is a millimetre at the tap.
STANDARD_AT = (0.000, 0.047, 0.043)
STANDARD_HEADING_DEG = 90.0

# Dual vertical tags on opposite faces of the base column (+y: id 0, -y: id 1)
# so cameras on opposite sides of the table each see a tag face-on without
# ever risking a 180-deg pose flip.
STANDARD_DUAL_VERTICAL = (
    {"at": (0.000, 0.047, 0.043), "yaw": math.radians(90.0), "size_m": SIZE_M,
     "id": 0, "mode": "vertical"},
    {"at": (0.000, -0.047, 0.043), "yaw": math.radians(-90.0), "size_m": SIZE_M,
     "id": 1, "mode": "vertical"},
)
# Single face-up tag lying flat on the base/table (+z out of printed face).
STANDARD_FLAT = (
    {"at": (0.000, 0.000, 0.000), "yaw": 0.0, "size_m": SIZE_M,
     "id": 0, "mode": "flat"},
)


class MarkerError(Exception):
    """The marker was not found, or its pose could not be solved."""


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(DICTIONARY)


def detect(image, marker_id=MARKER_ID):
    """The marker's four corners in the image, or raise.

    Corner order is the library's: top-left, top-right, bottom-right, bottom-left
    as seen in the frame.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parameters = cv2.aruco.DetectorParameters()
    # A 4 cm tag at a metre is a few dozen pixels: half a pixel of corner error
    # is a centimetre of depth, so the sub-pixel corners are worth having.
    refine = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", None)
    if refine is not None:
        parameters.cornerRefinementMethod = refine
    detector = cv2.aruco.ArucoDetector(_dictionary(), parameters)
    corners, ids, _rejected = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        raise MarkerError("no marker in the frame: is the tag facing the camera and lit?")
    if marker_id is None:
        # No id configured: the biggest marker in view is the one being aimed at.
        sizes = [float(cv2.contourArea(c)) for c in corners]
        return corners[int(np.argmax(sizes))].reshape(4, 2).astype(float)
    for index, found in enumerate(ids.flatten()):
        if int(found) == int(marker_id):
            return corners[index].reshape(4, 2).astype(float)
    raise MarkerError("found %s but not id %d" % (list(ids.flatten()), marker_id))


def detect_all(image, marker_ids=None):
    """Detect all ArUco 4x4_50 markers in `image`, optionally filtered by `marker_ids`.

    Returns a list of `{"id": int, "corners": 4x2 float, "area_px": float}` sorted
    largest-first (most reliable PnP geometry first).
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parameters = cv2.DetectorParameters() if hasattr(cv2, "DetectorParameters") else cv2.aruco.DetectorParameters()
    refine = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", None)
    if refine is not None:
        parameters.cornerRefinementMethod = refine
    detector = cv2.aruco.ArucoDetector(_dictionary(), parameters)
    corners, ids, _rejected = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return []
    allowed = None if marker_ids is None else {int(i) for i in marker_ids}
    found = []
    seen_ids = set()
    for index, raw_id in enumerate(ids.flatten()):
        mid = int(raw_id)
        if allowed is not None and mid not in allowed:
            continue
        pts = corners[index].reshape(4, 2).astype(float)
        area = float(abs(cv2.contourArea(pts.astype(np.float32))))
        found.append({"id": mid, "corners": pts, "area_px": area})
        seen_ids.add(mid)
    # Keep the largest instance per id, sorted largest-first overall.
    found.sort(key=lambda item: item["area_px"], reverse=True)
    deduped = []
    used = set()
    for item in found:
        if item["id"] in used:
            continue
        used.add(item["id"])
        deduped.append(item)
    return deduped


def object_points(size_m=SIZE_M):
    """The marker's corners in its own frame, matching `detect`'s order."""
    half = float(size_m) / 2.0
    return np.array([[-half, half, 0.0],
                     [half, half, 0.0],
                     [half, -half, 0.0],
                     [-half, -half, 0.0]], dtype=float)


def _pose_evidence(points, corners, rvec, tvec, K, dist, marker_id):
    """`T_cam_marker` plus the reprojection evidence for one PnP pose."""
    rotation, _jacobian = cv2.Rodrigues(rvec)
    tvec = np.asarray(tvec, dtype=float).reshape(3)
    projected, _jacobian = cv2.projectPoints(points, rvec, tvec, K, dist)
    errors = np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)
    rms_px = float(np.sqrt(np.mean(errors ** 2)))
    sides = [float(np.linalg.norm(corners[(index + 1) % 4] - corners[index]))
             for index in range(4)]
    side_px = float(np.mean(sides))
    area_px = float(abs(cv2.contourArea(corners.astype(np.float32))))
    view = -tvec / max(1e-12, float(np.linalg.norm(tvec)))
    grazing_deg = float(np.degrees(np.arccos(np.clip(
        abs(float(rotation[:, 2] @ view)), 0.0, 1.0))))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = tvec
    return {
        "T_cam_marker": matrix,
        "rms_px": rms_px,
        "side_px": side_px,
        "area_px": area_px,
        "grazing_deg": grazing_deg,
        "id": None if marker_id is None else int(marker_id),
    }


def solve(image, K, dist, size_m=SIZE_M, marker_id=MARKER_ID):
    """`T_cam_marker` and the evidence behind it, from one frame.

    The pose alone is not enough to decide whether it is worth a rig: a tag 10 px
    across or seen nearly edge-on can solve, and still be centimetres out. This
    returns the pose plus the four-corner reprojection error, the tag's side in
    pixels and its grazing angle, so the caller can refuse the bad ones.

    `T_cam_marker` maps a point in the tag frame to the camera frame, matching
    `object_points`' corner order (top-left, top-right, bottom-right, bottom-left).
    """
    corners = detect(image, marker_id=marker_id)
    K = np.asarray(K, dtype=float).reshape(3, 3)
    dist = np.asarray(dist, dtype=float).reshape(-1)
    points = object_points(size_m)

    # IPPE_SQUARE is exact for a square in theory, but it can pick a mirror
    # solution from a nearly frontal quad (a 2 px corner bias is enough). SQPnP
    # and the iterative solver are independent opinions; take the best one that
    # sees the printed face, then let LM polish it.
    candidates = []
    solvers = [cv2.SOLVEPNP_IPPE_SQUARE,
               getattr(cv2, "SOLVEPNP_SQPNP", None),
               cv2.SOLVEPNP_ITERATIVE]
    for flags in [solver for solver in solvers if solver is not None]:
        try:
            ok, rvec, tvec = cv2.solvePnP(points, corners, K, dist, flags=flags)
        except cv2.error:
            continue
        if not ok:
            continue
        rotation, _jacobian = cv2.Rodrigues(rvec)
        tvec = np.asarray(tvec, dtype=float).reshape(3)
        projected, _jacobian = cv2.projectPoints(points, rvec, tvec, K, dist)
        errors = np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)
        candidates.append({
            "rvec": rvec,
            "tvec": tvec,
            "rotation": rotation,
            "rms_px": float(np.sqrt(np.mean(errors ** 2))),
            # The tag's +z is out of the printed face: it has to point back at
            # the camera for the pattern to be readable at all.
            "front": float(rotation[:, 2] @ (-tvec)) > 0.0,
        })
    if not candidates:
        raise MarkerError("the PnP did not solve: the marker is probably too oblique or too "
                          "small in the frame")
    front = [candidate for candidate in candidates if candidate["front"]]
    if not front:
        raise MarkerError("the tag solved only from behind: is the printed face toward the "
                          "camera?")
    best = min(front, key=lambda candidate: candidate["rms_px"])

    rvec, tvec = best["rvec"], best["tvec"]
    rotation = best["rotation"]
    try:
        # LM writes through its inputs; copies keep the candidate intact if the
        # refinement turns out worse than what the solver already had.
        rvec2, tvec2 = cv2.solvePnPRefineLM(points, corners.reshape(-1, 1, 2), K, dist,
                                            rvec.copy(), tvec.copy())
    except cv2.error:
        rvec2 = tvec2 = None
    if rvec2 is not None:
        rotation2, _jacobian = cv2.Rodrigues(rvec2)
        tvec2 = np.asarray(tvec2, dtype=float).reshape(3)
        projected, _jacobian = cv2.projectPoints(points, rvec2, tvec2, K, dist)
        errors = np.linalg.norm(projected.reshape(-1, 2) - corners, axis=1)
        rms2 = float(np.sqrt(np.mean(errors ** 2)))
        if rms2 <= best["rms_px"] * 1.05 and float(rotation2[:, 2] @ (-tvec2)) > 0.0:
            rvec, tvec, rotation = rvec2, tvec2, rotation2

    return _pose_evidence(points, corners, rvec, tvec, K, dist, marker_id)


def pose(image, K, dist, size_m=SIZE_M, marker_id=MARKER_ID):
    """`T_cam_marker`: the marker's pose in the camera's frame."""
    return solve(image, K, dist, size_m=size_m, marker_id=marker_id)["T_cam_marker"]


def base_from_marker(at, yaw=0.0, mode="flat"):
    """`T_base_marker` from where the installer pasted it.

    `at` is the marker's centre in the robot's base frame (metres).

    "flat": the tag lies on the plate, its z axis (out of the printed face) is the
    base's z, and `yaw` turns it about that. `yaw` is in radians.

    "vertical": the tag stands on a side face, so its normal is horizontal at the
    heading `yaw` and its +y is the base's +z -- the printed image reads upright
    when the camera faces it.
    """
    centre = np.asarray(at, dtype=float).reshape(3)
    angle = float(yaw)
    if str(mode).lower() == "vertical":
        normal = np.array([np.cos(angle), np.sin(angle), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(up, normal)
        rotation = np.column_stack([right, up, normal])
    else:
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                             [np.sin(angle), np.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]], dtype=float)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = centre
    return matrix


def _above_plane_branch(image, K, dist, from_marker, evidence, size_m, marker_id):
    """The real mirror branch when min-RMS picked the one below the base plane.

    A square tag's two PnP poses reproject the corners almost identically at a
    near-frontal view, so the lowest-RMS front-facing candidate can be the mirror
    twin that puts the camera under the table. No real mount does. When the chosen
    solve is below the base plane, look at the other IPPE_SQUARE branch: if it
    also sees the printed face, reprojects within corner noise of the chosen one,
    and sits above the base plane, it is the real pose. Returns `(T_base_cam,
    evidence)` for it, or None when no such branch exists (the caller's gate then
    refuses the underground solve as before).
    """
    K = np.asarray(K, dtype=float).reshape(3, 3)
    dist = np.asarray(dist, dtype=float).reshape(-1)
    corners = detect(image, marker_id=marker_id)
    points = object_points(size_m)
    try:
        count, rvecs, tvecs, _errs = cv2.solvePnPGeneric(
            points, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error:
        return None
    best = None
    for index in range(count):
        rotation, _jacobian = cv2.Rodrigues(rvecs[index])
        tvec = np.asarray(tvecs[index], dtype=float).reshape(3)
        if float(rotation[:, 2] @ (-tvec)) <= 0.0:      # must see the printed face
            continue
        candidate = _pose_evidence(points, corners, rvecs[index], tvecs[index],
                                   K, dist, marker_id)
        if candidate["rms_px"] > evidence["rms_px"] + BRANCH_RMS_TOL_PX:
            continue
        matrix = from_marker @ np.linalg.inv(candidate["T_cam_marker"])
        if matrix[2, 3] <= 0.0:                          # the physical prior
            continue
        # Polish the rescued branch the same way solve() polishes its pick.
        try:
            rvec2, tvec2 = cv2.solvePnPRefineLM(
                points, corners.reshape(-1, 1, 2), K, dist,
                rvecs[index].copy(), tvecs[index].copy())
            polished = _pose_evidence(points, corners, rvec2, tvec2, K, dist, marker_id)
            polished_matrix = from_marker @ np.linalg.inv(polished["T_cam_marker"])
            if polished_matrix[2, 3] > 0.0:
                candidate, matrix = polished, polished_matrix
        except cv2.error:
            pass
        if best is None or candidate["rms_px"] < best[1]["rms_px"]:
            best = (matrix, candidate)
    return best


def camera_solve(image, K, dist, at, yaw=0.0, size_m=SIZE_M, marker_id=MARKER_ID,
                 mode="flat"):
    """`T_base_cam` from one photograph, and the PnP evidence for it."""
    from_marker = base_from_marker(at, yaw, mode=mode)
    evidence = solve(image, K, dist, size_m=size_m, marker_id=marker_id)
    matrix = from_marker @ np.linalg.inv(evidence["T_cam_marker"])
    if matrix[2, 3] < 0.0:
        rescued = _above_plane_branch(image, K, dist, from_marker, evidence,
                                      size_m, marker_id)
        if rescued is not None:
            matrix, evidence = rescued
    return matrix, evidence


def camera_pose(image, K, dist, at, yaw=0.0, size_m=SIZE_M, marker_id=MARKER_ID,
                mode="flat"):
    """`T_base_cam` from one photograph of the marker."""
    matrix, _evidence = camera_solve(image, K, dist, at, yaw, size_m=size_m,
                                     marker_id=marker_id, mode=mode)
    return matrix


def normalize_markers(markers, default_mode="vertical", default_size_m=SIZE_M):
    """Normalize one marker dict or a sequence of marker dicts into a clean list."""
    if markers is None:
        return []
    items = [markers] if isinstance(markers, dict) else list(markers)
    out = []
    for item in items:
        if not isinstance(item, dict) or item.get("at") is None:
            continue
        mode = str(item.get("mode") or default_mode).strip().lower()
        if mode not in ("flat", "vertical"):
            raise MarkerError("marker mode must be 'flat' or 'vertical', got %r" % (mode,))
        yaw = item.get("yaw")
        if yaw is None and item.get("yaw_deg") is not None:
            yaw = math.radians(float(item["yaw_deg"]))
        out.append({
            "at": tuple(float(v) for v in item["at"]),
            "yaw": 0.0 if yaw is None else float(yaw),
            "size_m": float(item.get("size_m", default_size_m)),
            "id": None if item.get("id") is None else int(item["id"]),
            "mode": mode,
        })
    return out


def camera_solve_markers(image, K, dist, markers, default_mode="vertical"):
    """Solve `T_base_cam` using 1..N configured base markers (flat and/or vertical).

    - When 1 configured tag is visible, solves with that tag's exact `T_base_marker`
      (and mirror-branch rescue).
    - When >=2 configured tags are visible simultaneously, solves a joint
      non-planar multi-tag PnP directly in the robot base frame (initialized from
      the largest tag's single-tag pose), eliminating planar mirror ambiguity.
    """
    specs = normalize_markers(markers, default_mode=default_mode)
    if not specs:
        raise MarkerError("no base markers configured")
    by_id = {}
    wildcard = None
    for spec in specs:
        if spec["id"] is None:
            if wildcard is None:
                wildcard = spec
        else:
            by_id[spec["id"]] = spec

    detected = detect_all(image, marker_ids=(None if wildcard is not None else by_id.keys()))
    matched = []
    for det in detected:
        spec = by_id.get(det["id"], wildcard)
        if spec is not None:
            matched.append((det, spec))
    if not matched:
        wanted = sorted(by_id.keys())
        raise MarkerError("none of the configured base markers %s were found in frame"
                          % (wanted if wanted else ["any"],))

    # Solve each visible tag individually to get a clean above-plane seed + fallback.
    single_solves = []
    last_err = None
    for det, spec in matched:
        try:
            mat, ev = camera_solve(
                image, K, dist,
                at=spec["at"], yaw=spec["yaw"], size_m=spec["size_m"],
                marker_id=det["id"], mode=spec["mode"],
            )
            ev = dict(ev)
            ev["mode"] = spec["mode"]
            ev["ids"] = [int(det["id"])]
            ev["multi_tag"] = False
            single_solves.append((det, spec, mat, ev))
        except MarkerError as exc:
            last_err = exc
    if not single_solves:
        raise last_err or MarkerError("no visible base marker solved")

    # Prefer above-plane solves with largest apparent area (tightest angular conditioning).
    above = [item for item in single_solves if float(item[2][2, 3]) > 0.0]
    pool = above if above else single_solves
    best_det, best_spec, best_T, best_ev = max(
        pool, key=lambda item: (item[0]["area_px"], -item[3]["rms_px"])
    )

    # Joint multi-tag PnP when >=2 distinct configured tags are visible.
    if len(single_solves) >= 2:
        K_arr = np.asarray(K, dtype=float).reshape(3, 3)
        dist_arr = np.asarray(dist, dtype=float).reshape(-1)
        obj_all = []
        img_all = []
        ids_all = []
        for det, spec, _mat, _ev in single_solves:
            T_bm = base_from_marker(spec["at"], spec["yaw"], mode=spec["mode"])
            local_pts = object_points(spec["size_m"])
            base_pts = (T_bm[:3, :3] @ local_pts.T).T + T_bm[:3, 3]
            obj_all.append(base_pts)
            img_all.append(det["corners"])
            ids_all.append(int(det["id"]))
        obj_pts = np.vstack(obj_all).astype(np.float64)
        img_pts = np.vstack(img_all).astype(np.float64)
        T_cb_init = np.linalg.inv(best_T)
        rvec_init, _ = cv2.Rodrigues(T_cb_init[:3, :3])
        tvec_init = T_cb_init[:3, 3].reshape(3, 1)
        try:
            ok, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, K_arr, dist_arr,
                rvec=rvec_init.copy(), tvec=tvec_init.copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok:
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        obj_pts, img_pts.reshape(-1, 1, 2), K_arr, dist_arr,
                        rvec.copy(), tvec.copy(),
                    )
                except cv2.error:
                    pass
                R_cb, _ = cv2.Rodrigues(rvec)
                T_cb = np.eye(4)
                T_cb[:3, :3] = R_cb
                T_cb[:3, 3] = np.asarray(tvec, dtype=float).reshape(3)
                T_bc = np.linalg.inv(T_cb)
                projected, _ = cv2.projectPoints(obj_pts, rvec, tvec, K_arr, dist_arr)
                errs = np.linalg.norm(projected.reshape(-1, 2) - img_pts, axis=1)
                joint_rms = float(np.sqrt(np.mean(errs ** 2)))
                if float(T_bc[2, 3]) > 0.0 and joint_rms <= max(best_ev["rms_px"] * 1.5, best_ev["rms_px"] + 1.5):
                    joint_ev = dict(best_ev)
                    joint_ev["rms_px"] = joint_rms
                    joint_ev["ids"] = ids_all
                    joint_ev["multi_tag"] = True
                    return T_bc, joint_ev
        except cv2.error:
            pass

    return best_T, best_ev


def _parse_one_spec(text, size_m=SIZE_M, default_mode="vertical"):
    """Parse one marker spec `'x,y,z[,yaw_deg[,id[,mode[,size_m]]]]'`."""
    raw = str(text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if low == "flat":
        item = dict(STANDARD_FLAT[0])
        item["size_m"] = float(size_m)
        return item
    parts = [piece.strip() for piece in raw.split(",") if piece.strip()]
    if len(parts) < 3 or len(parts) > 7:
        raise MarkerError(
            "marker spec wants 'x,y,z[,yaw[,id[,mode[,size_m]]]]' in metres and degrees, got %r"
            % text)
    try:
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        yaw = math.radians(float(parts[3])) if len(parts) >= 4 else 0.0
    except ValueError as error:
        raise MarkerError("marker coordinates/yaw must be numbers: %r" % text) from error
    marker_id = None
    mode = str(default_mode or "vertical").strip().lower()
    marker_size = float(size_m)
    if len(parts) >= 5:
        p5 = parts[4].lower()
        if p5 in ("flat", "vertical"):
            mode = p5
        else:
            try:
                marker_id = int(float(parts[4]))
            except ValueError as error:
                raise MarkerError("marker id must be an integer or 'flat'/'vertical': %r" % text) from error
    if len(parts) >= 6:
        p6 = parts[5].lower()
        if p6 in ("flat", "vertical"):
            mode = p6
        else:
            raise MarkerError("marker mode must be 'flat' or 'vertical', got %r" % parts[5])
    if len(parts) >= 7:
        try:
            marker_size = float(parts[6])
        except ValueError as error:
            raise MarkerError("marker size_m must be numeric: %r" % text) from error
    return {"at": (x, y, z), "yaw": yaw, "size_m": marker_size, "id": marker_id, "mode": mode}


def parse_specs(text, size_m=SIZE_M, default_mode="vertical"):
    """Parse 0..N marker specs from env/CLI string, preset, or JSON list.

    Accepted forms:
      - empty -> []
      - 'dual-vertical' -> 2 vertical tags on +y (id 0) and -y (id 1) of base column
      - 'flat' -> 1 face-up flat tag on base/table (id 0)
      - 'x,y,z[,yaw[,id[,mode[,size_m]]]]' -> single tag
      - semicolon- or pipe-separated specs -> multiple tags, e.g.
        '0,0.047,0.043,90,0,vertical;0,-0.047,0.043,-90,1,vertical'
      - JSON array of marker objects
    """
    import json as _json

    raw = str(text or "").strip()
    if not raw:
        return []
    low = raw.lower()
    if low in ("dual-vertical", "dual_vertical", "2-vertical"):
        return [dict(m, size_m=float(size_m)) for m in STANDARD_DUAL_VERTICAL]
    if low in ("flat", "single-flat", "single_flat", "face-up", "face_up"):
        return [dict(m, size_m=float(size_m)) for m in STANDARD_FLAT]
    if raw.startswith("["):
        try:
            parsed = _json.loads(raw)
        except ValueError as error:
            raise MarkerError("invalid JSON marker list: %s" % error) from error
        return normalize_markers(parsed, default_mode=default_mode, default_size_m=size_m)
    if "|" in raw:
        chunks = [c.strip() for c in raw.split("|") if c.strip()]
        return [_parse_one_spec(c, size_m=size_m, default_mode=default_mode) for c in chunks]
    if ";" in raw:
        semi_parts = [c.strip() for c in raw.split(";") if c.strip()]
        # Multi-tag `;` delimiter when segments themselves carry commas (>=3 fields);
        # preserve legacy single-tag `'x;y;z;yaw'` where each segment is one number.
        if all("," in seg for seg in semi_parts):
            return [_parse_one_spec(c, size_m=size_m, default_mode=default_mode) for c in semi_parts]
        return [_parse_one_spec(raw.replace(";", ","), size_m=size_m, default_mode=default_mode)]
    return [_parse_one_spec(raw, size_m=size_m, default_mode=default_mode)]


def parse_spec(text, size_m=SIZE_M, default_mode="vertical"):
    """`{"at", "yaw", "size_m", "id", "mode"}` from spec string, or None when empty."""
    specs = parse_specs(text, size_m=size_m, default_mode=default_mode)
    return specs[0] if specs else None


def outer_size(inner_m, bits=4, border_modules=1):
    """The side the *detector* measures, from the printed pattern's inner side.

    An ArUco marker is `bits` modules of payload inside `border_modules` of black
    border on each side, so a 4x4 tag is 6 modules across. A tape measure across
    the pattern inside the border is therefore smaller than the square the corners
    sit on, and PnP needs the latter: a 40 mm inner pattern is a 60 mm marker.
    """
    modules = float(bits) + 2.0 * float(border_modules)
    return float(inner_m) * modules / float(bits)


def marker_grid(bits=4, border=1, marker_id=MARKER_ID):
    """The marker's modules: True where a module is black.

    `bits` payload modules inside `border` modules of black border, i.e. 6 x 6 for
    a 4x4 tag. Read back from the library's own bitmap so the sheet cannot drift
    from the dictionary.
    """
    modules = int(bits) + 2 * int(border)
    bitmap = cv2.aruco.generateImageMarker(_dictionary(), int(marker_id), modules * 8)
    step = 8
    return [[bool(bitmap[row * step + step // 2, column * step + step // 2] < 128)
             for column in range(modules)] for row in range(modules)]


def sheet_pdf(path, size_m=SIZE_M, margin_m=0.015, bits=4, border=1, marker_id=MARKER_ID):
    """A one-page PDF with the marker at exactly `size_m` across.

    A PDF carries its own physical size, so the "printed at 100%" failure -- a tag
    that is 4 cm on screen and 3.7 cm on paper -- cannot happen. The modules are
    drawn as vector squares, so it prints clean at any resolution.
    """
    points = 72.0 / 25.4                     # millimetres to PDF points
    grid = marker_grid(bits, border, marker_id=marker_id)
    modules = len(grid)
    marker_mm = float(size_m) * 1000.0
    margin = float(margin_m) * 1000.0
    bar_area = 12.0
    page_w = marker_mm + 2.0 * margin
    page_h = marker_mm + 2.0 * margin + bar_area
    cell = marker_mm / modules
    left = margin
    bottom = margin + bar_area

    commands = ["0 g"]
    for row, line in enumerate(grid):
        for column, black in enumerate(line):
            if not black:
                continue
            x = left + column * cell
            y = bottom + (modules - 1 - row) * cell
            commands.append("%.4f %.4f %.4f %.4f re f" % (x * points, y * points,
                                                          cell * points, cell * points))
    # A printed scale bar, so a wrong print is visible without a ruler.
    commands.append("%.4f %.4f %.4f %.4f re f" % (left * points, (margin * 0.45) * points,
                                                  marker_mm * points, 0.8 * points))
    commands.append("BT /F1 7 Tf %.4f %.4f Td (%g cm) Tj ET"
                    % (left * points, (margin * 0.45 - 4.0) * points, float(size_m) * 100.0))

    content = "\n".join(commands).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.4f %.4f] /Contents 4 0 R "
         "/Resources << /Font << /F1 5 0 R >> >> >>" % (page_w * points, page_h * points)
         ).encode("ascii"),
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n" + content
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += ("%d 0 obj\n" % index).encode("ascii") + body + b"\nendobj\n"
    xref_at = len(out)
    out += ("xref\n0 %d\n" % (len(objects) + 1)).encode("ascii")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += ("%010d 00000 n \n" % offset).encode("ascii")
    out += ("trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, xref_at)).encode("ascii")
    Path(path).write_bytes(bytes(out))
    return {"path": str(path), "page_mm": (page_w, page_h), "marker_mm": marker_mm}


def marker_bitmap(size_m=SIZE_M, pixels_per_m=4000.0, marker_id=MARKER_ID):
    """The marker as an image whose printed size is exactly `size_m`."""
    pixels = int(round(float(size_m) * float(pixels_per_m)))
    if pixels < 16:
        raise MarkerError("a %g mm marker is too small to render" % (1000.0 * size_m))
    return cv2.aruco.generateImageMarker(_dictionary(), int(marker_id), pixels)
