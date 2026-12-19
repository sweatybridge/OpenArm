#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch the RS CAD visual meshes and generate the stripped dynamics URDF.

One-off asset fetch (the STLs are ~37 MB and stay out of git): downloads every
visual mesh the URDF references from a pinned commit of Seeed's
reBotArmController_ROS2, verifies the URDF's SHA-256 checksum, writes
`ReBot_Arm_RS_dynamics.urdf` (visual/collision/material stripped for Pinocchio
and Rust dynamics), and writes `visuals.json`.

    python examples/host/app/cad/fetch.py                 # verify URDF + strip + fetch STLs
    python examples/host/app/cad/fetch.py --dynamics-only # offline: verify URDF + regenerate stripped URDF

Re-running is cheap: meshes already on disk are kept. See `SOURCES.md` for
exact provenance and checksums.
"""
import argparse
import copy
import hashlib
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

CAD = Path(__file__).resolve().parent
COMMIT = "ee3e075c107d117314f52b15fd216fdb7fee0074"
BASE = ("https://raw.githubusercontent.com/Seeed-Projects/reBotArmController_ROS2/"
        + COMMIT + "/src/rebotarm_bringup/description/RS/")
URDF_SHA256_LF = "acc142ea3c6770bfd45a942f8540f25f773b129478873dfb7926e59c47e0f6b9"


def sha256_lf(path: Path) -> str:
    """Line-ending-normalized SHA-256 so Windows CRLF checkouts match LF upstream."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def strip_dynamics_urdf(urdf_path: Path, out_path: Path) -> Path:
    """Write a mesh-free dynamics/kinematics URDF with visual/collision/material stripped."""
    tree = ET.parse(urdf_path)
    root = copy.deepcopy(tree.getroot())
    for mat in list(root.findall("material")):
        root.remove(mat)
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for el in list(link.findall(tag)):
                link.remove(el)
    ET.indent(root, space="  ")
    xml_text = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    out_path.write_text(xml_text, encoding="utf-8", newline="\n")
    return out_path


def origin(el):
    o = el.find("origin")
    if o is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
    return xyz, rpy


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify pinned URDF, strip dynamics URDF, and fetch visual STLs.")
    parser.add_argument("--dynamics-only", action="store_true",
                        help="Only verify the local URDF and regenerate ReBot_Arm_RS_dynamics.urdf (offline)")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="Skip SHA-256 verification against URDF_SHA256_LF")
    args = parser.parse_args(argv)

    urdf = CAD / "ReBot_Arm_RS.urdf"
    if not urdf.exists():
        with urllib.request.urlopen(BASE + "urdf/ReBot_Arm_RS.urdf", timeout=60) as r:
            urdf.write_bytes(r.read())

    digest = sha256_lf(urdf)
    if not args.allow_unverified and digest != URDF_SHA256_LF:
        raise SystemExit(
            "URDF SHA-256 mismatch for %s:\n  got     : %s\n  expected: %s\n"
            "Update COMMIT + URDF_SHA256_LF + SOURCES.md if intentional, or pass --allow-unverified."
            % (urdf, digest, URDF_SHA256_LF)
        )

    dyn_urdf = strip_dynamics_urdf(urdf, CAD / "ReBot_Arm_RS_dynamics.urdf")
    print("ok  dynamics URDF -> %s (%d bytes, source sha256=%s)"
          % (dyn_urdf.name, dyn_urdf.stat().st_size, digest[:12]))
    if args.dynamics_only:
        return 0

    root = ET.parse(urdf).getroot()

    visuals, meshes = [], set()
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            rel = mesh.get("filename").replace(
                "package://rebotarm_bringup/description/RS/", "")
            xyz, rpy = origin(vis)
            visuals.append({"link": link.get("name"), "mesh": rel, "xyz": xyz, "rpy": rpy})
            meshes.add(rel)

    joints = []
    for j in root.findall("joint"):
        o, ax, lim = j.find("origin"), j.find("axis"), j.find("limit")
        joints.append({
            "name": j.get("name"), "type": j.get("type"),
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "xyz": [float(v) for v in (o.get("xyz") or "0 0 0").split()] if o is not None else [0, 0, 0],
            "rpy": [float(v) for v in (o.get("rpy") or "0 0 0").split()] if o is not None else [0, 0, 0],
            "axis": [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1],
            "lower": float(lim.get("lower")) if lim is not None and lim.get("lower") else None,
            "upper": float(lim.get("upper")) if lim is not None and lim.get("upper") else None,
        })

    mesh_dir = CAD / "meshes"
    mesh_dir.mkdir(exist_ok=True)
    ok, failed = [], []
    for rel in sorted(meshes):
        dest = mesh_dir / Path(rel).name
        if dest.exists() and dest.stat().st_size > 84:
            ok.append(rel)
            continue
        try:
            with urllib.request.urlopen(BASE + rel, timeout=120) as r:
                data = r.read()
            dest.write_bytes(data)
            ok.append(rel)
            print("ok  %-60s %8d bytes" % (rel, len(data)))
        except Exception as e:
            failed.append((rel, str(e)))
            print("FAIL %-60s %s" % (rel, e))

    (CAD / "visuals.json").write_text(json.dumps(
        {"source": BASE, "visuals": visuals, "joints": joints,
         "mesh_dir": "meshes", "failed": failed}, indent=1))
    print("\n%d visuals, %d unique meshes, %d present, %d failed"
          % (len(visuals), len(meshes), len(ok), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())