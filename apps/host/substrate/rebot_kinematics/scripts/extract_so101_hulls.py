#!/usr/bin/env python3
"""Extract compact per-link convex-hull vertices from the stock SO-101 CAD STLs.

Parses `robot.urdf` `<collision>` mesh elements (from `Hebbian-Robotics/so101`,
MIT license) and writes `examples/host/substrate/rebot_kinematics/src/so101_meshes.rs`.

Why baked vertices instead of reading STLs at runtime:
`rebot_kinematics` runs inside PostgreSQL (`rebot-substrate`) without a mounted
CAD directory. The per-link convex hulls match the full STL outer envelope to
< 0.5 mm and allow microsecond B601 <-> SO-101 inter-arm collision checks.
"""
from __future__ import annotations

import math
import pathlib
import struct
import sys
import xml.etree.ElementTree as ET
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / "src" / "so101_meshes.rs"

LINK_ORDER = [
    "base_link",
    "shoulder_link",
    "upper_arm_link",
    "lower_arm_link",
    "wrist_link",
    "gripper_link",
    "moving_jaw_so101_v1_link",
]


def _rpy_matrix(rpy):
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _fibonacci_directions(n: int = 2500) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    dirs = np.column_stack([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])
    cardinals = np.array([
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
        [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
    ], dtype=np.float64)
    cardinals /= np.linalg.norm(cardinals, axis=1, keepdims=True)
    return np.vstack([cardinals, dirs])


def _load_stl_vertices(path: pathlib.Path) -> np.ndarray:
    data = path.read_bytes()
    ntri = struct.unpack_from("<I", data, 80)[0]
    expected_len = 84 + 50 * ntri
    if len(data) >= expected_len and ntri > 0:
        dtype = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])
        arr = np.frombuffer(data, dtype=dtype, offset=84, count=ntri)
        return arr["v"].reshape(-1, 3).astype(np.float64)
    # Fallback for ASCII STL
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 4 and parts[0] == "vertex":
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(verts, dtype=np.float64)


def _support_hull_vertices(pts: np.ndarray, dirs: np.ndarray,
                           tol_mm: float = 0.5, max_verts: int = 96) -> np.ndarray:
    chosen = set()
    chunk = 500
    full_max = np.empty(len(dirs), dtype=np.float64)
    for start in range(0, len(dirs), chunk):
        dots = pts @ dirs[start:start + chunk].T
        idx = np.argmax(dots, axis=0)
        full_max[start:start + chunk] = dots[idx, np.arange(len(idx))]
        chosen.update(idx.tolist())
    cand = pts[sorted(chosen)]
    cand_dots = cand @ dirs.T
    kept_idx: list[int] = []
    for d in range(6):
        best = int(np.argmax(cand_dots[:, d]))
        if best not in kept_idx:
            kept_idx.append(best)
    cur_max = np.max(cand_dots[kept_idx], axis=0)
    tol_m = tol_mm * 1e-3
    while len(kept_idx) < max_verts:
        gaps = full_max - cur_max
        worst_dir = int(np.argmax(gaps))
        if float(gaps[worst_dir]) <= tol_m:
            break
        best = int(np.argmax(cand_dots[:, worst_dir]))
        if best in kept_idx:
            break
        kept_idx.append(best)
        cur_max = np.maximum(cur_max, cand_dots[best])
    return cand[kept_idx]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: extract_so101_hulls.py <path-to-so101-assets-dir>")
    assets = pathlib.Path(sys.argv[1])
    urdf = ET.parse(assets / "robot.urdf").getroot()

    by_link: dict[str, list[np.ndarray]] = {name: [] for name in LINK_ORDER}
    for link_el in urdf.findall("link"):
        name = link_el.attrib.get("name", "")
        if name not in by_link:
            continue
        for col in link_el.findall("collision"):
            mesh_el = col.find("geometry/mesh")
            if mesh_el is None:
                continue
            stl = assets / pathlib.Path(mesh_el.attrib["filename"]).name
            verts = _load_stl_vertices(stl)
            origin = col.find("origin")
            xyz = np.asarray([float(x) for x in origin.attrib.get("xyz", "0 0 0").split()], dtype=np.float64) if origin is not None else np.zeros(3)
            rpy = [float(x) for x in origin.attrib.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rot = _rpy_matrix(rpy)
            by_link[name].append(verts @ rot.T + xyz)

    dirs = _fibonacci_directions(2500)
    lines = [
        "//! Precomputed SO-101 per-link convex-hull vertices from stock SO-101 STLs.",
        "//!",
        "//! Generated by `scripts/extract_so101_hulls.py` from `Hebbian-Robotics/so101`",
        "//! (rev `085102141021118480958f835227b46c9062af7f`, MIT license). Each slice",
        "//! holds outer boundary points in that link's URDF frame (metres), consumed",
        "//! once by `parry3d_f64` for self-collision and B601 <-> SO-101 inter-arm",
        "//! collision checks inside PostgreSQL.",
        "",
        "use crate::meshes::LinkHullDef;",
        "",
    ]

    total_verts = 0
    for link in LINK_ORDER:
        pts = np.vstack(by_link[link])
        pts = np.unique(np.round(pts, 5), axis=0)
        hull = _support_hull_vertices(pts, dirs, tol_mm=0.5, max_verts=96)
        full_max = np.max(pts @ dirs.T, axis=0)
        hull_max = np.max(hull @ dirs.T, axis=0)
        err_mm = float(np.max(np.abs(full_max - hull_max)) * 1000.0)
        total_verts += len(hull)
        print(f"{link:25s}: {len(pts):6d} unique -> {len(hull):3d} hull verts (max support err {err_mm:.3f} mm)")
        const_name = f"SO101_HULL_{link.upper()}"
        lines.append(f"const {const_name}: &[[f64; 3]] = &[")
        for v in hull:
            lines.append(f"    [{v[0]:.6}, {v[1]:.6}, {v[2]:.6}],")
        lines.append("];")
        lines.append("")

    lines.append(f"pub(crate) const SO101_LINK_HULLS: &[LinkHullDef] = &[")
    for link in LINK_ORDER:
        const_name = f"SO101_HULL_{link.upper()}"
        lines.append(f'    LinkHullDef {{ name: "{link}", vertices: {const_name} }},')
    lines.append("];")
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT} ({len(LINK_ORDER)} links, {total_verts} total vertices)")


if __name__ == "__main__":
    main()
