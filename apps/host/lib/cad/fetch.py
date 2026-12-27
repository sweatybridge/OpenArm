#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch the RS CAD visual meshes and generate the stripped dynamics URDF.

One-off asset fetch (the STLs are ~37 MB and stay out of git): downloads every
visual mesh the URDF references from a pinned commit of Seeed's
reBotArmController_ROS2, verifies the URDF's SHA-256 checksum, writes
`ReBot_Arm_RS_dynamics.urdf` (visual/collision/material stripped for Pinocchio
and Rust dynamics), and writes `visuals.json`.

    python apps/host/lib/cad/fetch.py                 # verify URDF + strip + fetch STLs
    python apps/host/lib/cad/fetch.py --dynamics-only # offline: verify URDF + regenerate stripped URDF

Re-running is cheap: meshes already on disk are kept. See `SOURCES.md` for
exact provenance and checksums.
"""
import argparse
import copy
import hashlib
import json
import random
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

CAD = Path(__file__).resolve().parent
COMMIT = "ee3e075c107d117314f52b15fd216fdb7fee0074"
BASE = ("https://raw.githubusercontent.com/Seeed-Projects/reBotArmController_ROS2/"
        + COMMIT + "/src/rebotarm_bringup/description/RS/")
URDF_SHA256_LF = "acc142ea3c6770bfd45a942f8540f25f773b129478873dfb7926e59c47e0f6b9"

SO101_COMMIT = "085102141021118480958f835227b46c9062af7f"
SO101_BASE = ("https://raw.githubusercontent.com/Hebbian-Robotics/so101/"
              + SO101_COMMIT + "/setup/src/so101_setup/assets/robot/so101/")
SO101_URDF_SHA256_LF = "9d3c08f91c0e54826f7bcde883033bfd6e7f23afe86c6263a7f1b344a9de84f2"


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


def _parse_joints(root) -> list:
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
    return joints


_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


def _download_bytes(url: str, *, timeout: float = 120.0, attempts: int = 5) -> bytes:
    """Download URL bytes with exponential backoff on transient CDN/network errors."""
    last_err: Exception | None = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "OpenArm-CAD-Fetch/1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code not in _RETRYABLE_HTTP_CODES or attempt == attempts:
                raise
            retry_after = err.headers.get("Retry-After") if err.headers else None
            delay = None
            if retry_after:
                try:
                    delay = max(0.5, min(30.0, float(retry_after)))
                except ValueError:
                    delay = None
            if delay is None:
                delay = min(20.0, (1.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.75))
            time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_err = err
            if attempt == attempts:
                raise
            delay = min(20.0, (1.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.75))
            time.sleep(delay)
    raise RuntimeError(f"download failed for {url}: {last_err}")


def _write_atomic(dest: Path, data: bytes) -> None:
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def fetch_b601(dynamics_only: bool = False, allow_unverified: bool = False,
               mesh_dir: Path | None = None, meshes_only: bool = False) -> int:
    urdf = CAD / "ReBot_Arm_RS.urdf"
    if not urdf.exists():
        _write_atomic(urdf, _download_bytes(BASE + "urdf/ReBot_Arm_RS.urdf", timeout=60))

    digest = sha256_lf(urdf)
    if not allow_unverified and digest != URDF_SHA256_LF:
        raise SystemExit(
            "URDF SHA-256 mismatch for %s:\n  got     : %s\n  expected: %s\n"
            "Update COMMIT + URDF_SHA256_LF + SOURCES.md if intentional, or pass --allow-unverified."
            % (urdf, digest, URDF_SHA256_LF)
        )

    if not meshes_only:
        dyn_urdf = strip_dynamics_urdf(urdf, CAD / "ReBot_Arm_RS_dynamics.urdf")
        print("ok  dynamics URDF -> %s (%d bytes, source sha256=%s)"
              % (dyn_urdf.name, dyn_urdf.stat().st_size, digest[:12]))
    else:
        print("ok  B601-RS URDF -> %s (sha256=%s)" % (urdf.name, digest[:12]))
    if dynamics_only:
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

    joints = _parse_joints(root)

    target_dir = Path(mesh_dir) if mesh_dir is not None else (CAD / "meshes")
    target_dir.mkdir(parents=True, exist_ok=True)
    ok, failed = [], []
    for rel in sorted(meshes):
        dest = target_dir / Path(rel).name
        if dest.exists() and dest.stat().st_size > 84:
            ok.append(rel)
            continue
        try:
            data = _download_bytes(BASE + rel, timeout=120)
            _write_atomic(dest, data)
            ok.append(rel)
            print("ok  %-60s %8d bytes" % (rel, len(data)))
        except Exception as e:
            failed.append((rel, str(e)))
            print("FAIL %-60s %s" % (rel, e))

    if not meshes_only:
        (CAD / "visuals.json").write_text(json.dumps(
            {"source": BASE, "visuals": visuals, "joints": joints,
             "mesh_dir": "meshes", "failed": failed}, indent=1))
    print("\n%d visuals, %d unique meshes, %d present, %d failed"
          % (len(visuals), len(meshes), len(ok), len(failed)))
    return 1 if failed else 0


def fetch_so101(allow_unverified: bool = False, mesh_dir: Path | None = None,
                meshes_only: bool = False) -> int:
    urdf = CAD / "SO101_Arm.urdf"
    if not urdf.exists():
        raise SystemExit("SO-101 URDF not found: %s" % urdf)

    digest = sha256_lf(urdf)
    if not allow_unverified and digest != SO101_URDF_SHA256_LF:
        raise SystemExit(
            "URDF SHA-256 mismatch for %s:\n  got     : %s\n  expected: %s\n"
            "Update SO101_COMMIT + SO101_URDF_SHA256_LF + SOURCES.md if intentional, or pass --allow-unverified."
            % (urdf, digest, SO101_URDF_SHA256_LF)
        )

    print("ok  SO-101 URDF -> %s (sha256=%s)" % (urdf.name, digest[:12]))
    root = ET.parse(urdf).getroot()

    visuals, meshes = [], set()
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None or not mesh.get("filename"):
                continue
            fname = Path(mesh.get("filename")).name
            xyz, rpy = origin(vis)
            visuals.append({"link": link.get("name"), "mesh": fname, "xyz": xyz, "rpy": rpy})
            meshes.add(fname)

    joints = _parse_joints(root)

    target_dir = (Path(mesh_dir) / "so101") if mesh_dir is not None else (CAD / "meshes" / "so101")
    target_dir.mkdir(parents=True, exist_ok=True)
    ok, failed = [], []
    for fname in sorted(meshes):
        dest = target_dir / fname
        if dest.exists() and dest.stat().st_size > 84:
            ok.append(fname)
            continue
        try:
            data = _download_bytes(SO101_BASE + fname, timeout=120)
            _write_atomic(dest, data)
            ok.append(fname)
            print("ok  so101/%-54s %8d bytes" % (fname, len(data)))
        except Exception as e:
            failed.append((fname, str(e)))
            print("FAIL so101/%-54s %s" % (fname, e))

    if not meshes_only:
        (CAD / "visuals_so101.json").write_text(json.dumps(
            {"source": SO101_BASE, "visuals": visuals, "joints": joints,
             "mesh_dir": "meshes/so101", "failed": failed}, indent=1))
    print("\nso101: %d visuals, %d unique meshes, %d present, %d failed"
          % (len(visuals), len(meshes), len(ok), len(failed)))
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify pinned URDFs, strip dynamics URDF, and fetch visual STLs.")
    parser.add_argument("--arm", choices=["all", "b601", "so101"], default="all",
                        help="Which arm's CAD assets to fetch (default: all)")
    parser.add_argument("--dynamics-only", action="store_true",
                        help="Only verify the local URDF and regenerate ReBot_Arm_RS_dynamics.urdf (offline)")
    parser.add_argument("--meshes-only", action="store_true",
                        help="Only verify URDF SHA-256 and fetch STL meshes (do not write dynamics URDF or visuals*.json)")
    parser.add_argument("--mesh-dir", type=Path, default=None,
                        help="Override target directory for STL meshes (SO-101 goes into <mesh-dir>/so101)")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="Skip SHA-256 verification against pinned URDF hashes")
    args = parser.parse_args(argv)

    if args.dynamics_only:
        return fetch_b601(dynamics_only=True, allow_unverified=args.allow_unverified)

    rc = 0
    if args.arm in ("all", "b601"):
        rc |= fetch_b601(dynamics_only=False, allow_unverified=args.allow_unverified,
                         mesh_dir=args.mesh_dir, meshes_only=args.meshes_only)
    if args.arm in ("all", "so101"):
        rc |= fetch_so101(allow_unverified=args.allow_unverified,
                          mesh_dir=args.mesh_dir, meshes_only=args.meshes_only)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())