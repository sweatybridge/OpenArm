#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G-code-derived printed mass, COM, and inertia tensor + parallel-axis combiner.

Adapted from Yakamoz-27/rebot-b601-pingpong (`hardware/print_props.py` and
`tools/make_urdf.py`). Integrates actual slicer G0/G1 extrusion segments so
URDF/kinematics models reflect real 15-30% infill printed parts instead of
assuming solid CAD density.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

# Default PLA filament parameters (1.75 mm diameter, 1.24 g/cm^3).
PLA_DENSITY_G_CM3 = 1.24
FILAMENT_DIAMETER_MM = 1.75

_TOKEN_RE = re.compile(r"([XYZE])([-+]?\d*\.?\d+)")


def gcode_mass_inertia(
    gcode_text: str,
    *,
    filament_diameter_mm: float = FILAMENT_DIAMETER_MM,
    density_g_cm3: float = PLA_DENSITY_G_CM3,
    bed_offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict:
    """Integrate extrusion line segments in G-code -> mass (kg), COM (m), and inertia about COM (kg*m^2).

    Handles both absolute (`M82`, default) and relative (`M83`) extrusion modes,
    and `G92 E...` resets. Each extruded segment from `p0` to `p1` with mass `dm`
    is integrated as a uniform thin rod:
      second moment = (dm / 3) * (p0 p0^T + 0.5*(p0 p1^T + p1 p0^T) + p1 p1^T)
    """
    diam = float(filament_diameter_mm)
    dens = float(density_g_cm3)
    if not (math.isfinite(diam) and diam > 0.0 and math.isfinite(dens) and dens > 0.0):
        raise ValueError("filament_diameter_mm and density_g_cm3 must be finite and > 0")
    area_mm2 = math.pi * (0.5 * diam) ** 2
    # g per mm of filament: density [g/cm^3] * area [mm^2] * 1e-3 [cm^3 / mm^3]
    g_per_mm = dens * area_mm2 * 1e-3
    offset = np.asarray(bed_offset_mm, dtype=float).reshape(3)

    relative_xyz = False
    relative_e = False
    pos = np.zeros(3, dtype=float)
    e_pos = 0.0

    total_mass_g = 0.0
    first_moment = np.zeros(3, dtype=float)
    second_moment = np.zeros((3, 3), dtype=float)
    seg_count = 0

    for raw in gcode_text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        cmd = line.split(None, 1)[0].upper()
        if cmd == "G90":
            relative_xyz = False
            continue
        if cmd == "G91":
            relative_xyz = True
            continue
        if cmd == "M82":
            relative_e = False
            continue
        if cmd == "M83":
            relative_e = True
            continue
        if cmd == "G92":
            for axis, val in _TOKEN_RE.findall(line):
                if axis == "E":
                    e_pos = float(val)
                elif axis == "X":
                    pos[0] = float(val)
                elif axis == "Y":
                    pos[1] = float(val)
                elif axis == "Z":
                    pos[2] = float(val)
            continue
        if cmd not in ("G0", "G1"):
            continue

        nxt = pos.copy()
        new_e = None
        for axis, val in _TOKEN_RE.findall(line):
            v = float(val)
            if axis == "X":
                nxt[0] = pos[0] + v if relative_xyz else v
            elif axis == "Y":
                nxt[1] = pos[1] + v if relative_xyz else v
            elif axis == "Z":
                nxt[2] = pos[2] + v if relative_xyz else v
            elif axis == "E":
                new_e = v

        de = 0.0
        if new_e is not None:
            if relative_e:
                de = new_e
                e_pos += new_e
            else:
                de = new_e - e_pos
                e_pos = new_e

        if cmd == "G1" and de > 0.0 and float(np.linalg.norm(nxt - pos)) > 1e-6:
            dm = de * g_per_mm
            p0 = pos - offset
            p1 = nxt - offset
            total_mass_g += dm
            first_moment += dm * 0.5 * (p0 + p1)
            second_moment += (dm / 3.0) * (
                np.outer(p0, p0) + 0.5 * (np.outer(p0, p1) + np.outer(p1, p0)) + np.outer(p1, p1)
            )
            seg_count += 1

        pos = nxt

    if total_mass_g <= 0.0:
        raise ValueError("no positive extrusion segments found in G-code")

    com_mm = first_moment / total_mass_g
    # Parallel-axis shift to COM in g*mm^2, then convert to inertia tensor: I = tr(S)*I3 - S.
    s_com = second_moment - total_mass_g * np.outer(com_mm, com_mm)
    inertia_g_mm2 = float(np.trace(s_com)) * np.eye(3) - s_com
    # 1 g*mm^2 = 1e-9 kg*m^2
    inertia_kg_m2 = inertia_g_mm2 * 1e-9
    return {
        "mass_kg": round(total_mass_g * 1e-3, 6),
        "com_m": [round(float(v * 1e-3), 6) for v in com_mm],
        "inertia_kg_m2": [[round(float(v), 9) for v in row] for row in inertia_kg_m2],
        "extrusion_segments": seg_count,
    }


def gcode_file_mass_inertia(path: Path | str, **kwargs) -> dict:
    return gcode_mass_inertia(Path(path).read_text(encoding="utf-8", errors="replace"), **kwargs)


def combine_inertias(parts: list[tuple[float, list[float] | np.ndarray, list[list[float]] | np.ndarray]]) -> dict:
    """Combine rigid bodies `[(mass_kg, com_m, inertia_about_com_3x3), ...]` via parallel-axis theorem."""
    if not parts:
        raise ValueError("need at least one rigid body")
    masses = [float(m) for m, _, _ in parts]
    if any(not math.isfinite(m) or m < 0.0 for m in masses):
        raise ValueError("part masses must be finite and non-negative")
    total_m = sum(masses)
    if total_m <= 0.0:
        raise ValueError("total mass must be positive")
    coms = [np.asarray(c, dtype=float).reshape(3) for _, c, _ in parts]
    com = sum(m * c for m, c in zip(masses, coms)) / total_m
    inertia = np.zeros((3, 3), dtype=float)
    for m, c, I_c in zip(masses, coms, (np.asarray(I, dtype=float).reshape(3, 3) for _, _, I in parts)):
        d = c - com
        inertia += I_c + m * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return {
        "mass_kg": round(total_m, 6),
        "com_m": [round(float(v), 6) for v in com],
        "inertia_kg_m2": [[round(float(v), 9) for v in row] for row in inertia],
    }
