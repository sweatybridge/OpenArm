"""Static HTML/JS page serving, CAD manifest/mesh routes, and contained capture file downloads."""
from __future__ import annotations

from pathlib import Path
import asyncio
import gzip
import hashlib
import json
import os
import stat
import xml.etree.ElementTree as ET

from aiohttp import web

import b601_ik

from .common import (
    CAPTURE_ID,
    MEDIA_SECURITY_HEADERS,
    ROOT,
    SAFE_NAME,
    WEB_DIR,
    resolve_contained_file,
    safe_media_response_meta,
)


async def handle_index(request: web.Request) -> web.StreamResponse:
    return await _page(request, "phone.html")


async def handle_live(request: web.Request) -> web.StreamResponse:
    return await _page(request, "live.html")


WEB_JS_ASSETS = frozenset({
    "common.css", "live.css",
    "viewer.js", "api.js", "video.js", "reach-config.js", "geometry.js",
    "b601-model.js", "so101-model.js", "reach.js", "aruco.js", "markers.js",
    "height.js", "locate.js", "ekf.js", "stream.js", "chat-context.js",
    "trace.js", "fused-view.js", "cad-renderer.js",
    "live-streams.js", "live-library.js", "live-chat.js",
})


CAD_DIR = ROOT / "lib" / "cad"


CAD_MESH_DIR = CAD_DIR / "meshes"


CAD_FALLBACK_MESH_DIR = Path(os.environ.get("REBOT_CAD_MESH_DIR") or "/opt/rebot-cad/meshes")


CAD_SPECS = {
    "b601": {
        "urdf": "ReBot_Arm_RS.urdf",
        "mesh_subdir": "",
        "url_prefix": "/cad/meshes/",
        "joint_order": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    },
    "so101": {
        "urdf": "SO101_Arm.urdf",
        "mesh_subdir": "so101",
        "url_prefix": "/cad/meshes/so101/",
        "joint_order": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                        "wrist_flex", "wrist_roll", "gripper"],
    },
}


_CAD_MANIFEST_CACHE: dict = {}


def _cad_mesh_dirs(arm_kind: str) -> list:
    spec = CAD_SPECS.get(arm_kind)
    if spec is None:
        return []
    sub = spec.get("mesh_subdir", "")
    local = (CAD_MESH_DIR / sub) if sub else CAD_MESH_DIR
    fallback = (CAD_FALLBACK_MESH_DIR / sub) if sub else CAD_FALLBACK_MESH_DIR
    dirs = [local]
    if fallback != local:
        dirs.append(fallback)
    return dirs


def _find_cad_mesh(arm_kind: str, fname: str):
    for d in _cad_mesh_dirs(arm_kind):
        target = resolve_contained_file(d, fname)
        if target is not None:
            return target
    return None


def _topo_sort_joints(joints: list, root_link: str = "base_link") -> list:
    """Order URDF joints parent-before-child starting from root_link."""
    ordered = []
    seen_links = {root_link}
    remaining = list(joints)
    while remaining:
        progressed = False
        next_remaining = []
        for j in remaining:
            if j.get("parent") in seen_links:
                ordered.append(j)
                if j.get("child"):
                    seen_links.add(j["child"])
                progressed = True
            else:
                next_remaining.append(j)
        remaining = next_remaining
        if not progressed:
            ordered.extend(remaining)
            break
    return ordered


def _parse_floats(text, default):
    if not text:
        return list(default)
    parts = str(text).split()
    if len(parts) != len(default):
        return list(default)
    try:
        return [float(p) for p in parts]
    except ValueError:
        return list(default)


def _cad_manifest_stamp(kind: str, urdf_path: Path) -> tuple:
    """Stat fingerprint of URDF + mesh files so manifests stay cached until any mesh or URDF changes."""
    try:
        st_u = urdf_path.stat()
        urdf_sig = (st_u.st_mtime_ns, st_u.st_size)
    except OSError:
        urdf_sig = (-1, -1)
    mesh_sigs = []
    for d in _cad_mesh_dirs(kind):
        try:
            dir_entries = []
            for entry in os.scandir(d):
                if not entry.name.lower().endswith(".stl"):
                    continue
                try:
                    st_f = entry.stat()
                    dir_entries.append((entry.name, st_f.st_mtime_ns, st_f.st_size))
                except OSError:
                    dir_entries.append((entry.name, -1, -1))
            dir_entries.sort()
            mesh_sigs.append(tuple(dir_entries))
        except OSError:
            mesh_sigs.append(None)
    return (urdf_sig, tuple(mesh_sigs))


def _build_cad_manifest(arm_kind: str = "b601") -> dict:
    """Parse an arm URDF into a browser-ready JSON manifest (materials, joints, visuals)."""
    kind = (arm_kind or "b601").strip().lower()
    spec = CAD_SPECS.get(kind)
    if spec is None:
        return {"ok": False, "available": False, "arm": kind,
                "error": f"unknown arm kind {kind!r}",
                "materials": {}, "joints": [], "visuals": []}
    urdf_path = CAD_DIR / spec["urdf"]
    stamp = _cad_manifest_stamp(kind, urdf_path)
    cached = _CAD_MANIFEST_CACHE.get(kind)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    url_prefix = spec["url_prefix"]
    if not urdf_path.is_file():
        missing = {"ok": True, "available": False, "arm": kind, "robot": spec["urdf"],
                   "materials": {}, "joints": [], "visuals": [],
                   "error": f"{spec['urdf']} not found"}
        _CAD_MANIFEST_CACHE[kind] = (stamp, missing, None, None)
        return missing

    root = ET.parse(urdf_path).getroot()
    materials = {}
    for mat in root.findall("material"):
        name = mat.get("name")
        color = mat.find("color")
        if name and color is not None:
            materials[name] = _parse_floats(color.get("rgba"), [0.7, 0.7, 0.7, 1.0])

    joints = []
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        parent = joint.find("parent")
        child = joint.find("child")
        axis = joint.find("axis")
        limit = joint.find("limit")
        joints.append({
            "name": joint.get("name", ""),
            "type": joint.get("type", "fixed"),
            "parent": parent.get("link", "") if parent is not None else "",
            "child": child.get("link", "") if child is not None else "",
            "xyz": _parse_floats(origin.get("xyz") if origin is not None else None, [0.0, 0.0, 0.0]),
            "rpy": _parse_floats(origin.get("rpy") if origin is not None else None, [0.0, 0.0, 0.0]),
            "axis": _parse_floats(axis.get("xyz") if axis is not None else None, [0.0, 0.0, 1.0]),
            "lower": float(limit.get("lower")) if (limit is not None and limit.get("lower") is not None) else None,
            "upper": float(limit.get("upper")) if (limit is not None and limit.get("upper") is not None) else None,
        })
    joints = _topo_sort_joints(joints)

    visuals = []
    available_meshes = 0
    for link in root.findall("link"):
        link_name = link.get("name", "")
        for vis in link.findall("visual"):
            geom = vis.find("geometry")
            mesh = geom.find("mesh") if geom is not None else None
            if mesh is None or not mesh.get("filename"):
                continue
            fname = Path(mesh.get("filename")).name
            origin = vis.find("origin")
            mat_el = vis.find("material")
            mat_name = mat_el.get("name", "") if mat_el is not None else ""
            rgba = materials.get(mat_name)
            if rgba is None and mat_el is not None:
                c_el = mat_el.find("color")
                if c_el is not None:
                    rgba = _parse_floats(c_el.get("rgba"), [0.7, 0.7, 0.7, 1.0])
            if rgba is None:
                rgba = [0.7, 0.7, 0.7, 1.0]
            mesh_file = _find_cad_mesh(kind, fname)
            present = mesh_file is not None
            if present:
                available_meshes += 1
            visuals.append({
                "link": link_name,
                "mesh": fname,
                "url": url_prefix + fname,
                "bytes": mesh_file.stat().st_size if present else 0,
                "available": present,
                "xyz": _parse_floats(origin.get("xyz") if origin is not None else None, [0.0, 0.0, 0.0]),
                "rpy": _parse_floats(origin.get("rpy") if origin is not None else None, [0.0, 0.0, 0.0]),
                "material": mat_name,
                "rgba": rgba,
            })

    if kind == "so101":
        gripper = {
            "mode": "revolute",
            "motor6_closed": 0.0,
            "motor6_open": 1.5,
            "default_rad": 0.2,
        }
    else:
        gripper = {
            "motor7_closed": float(b601_ik.GRIPPER.get("motor7_closed", 0.0)),
            "motor7_open": float(b601_ik.GRIPPER.get("motor7_open", 2.0)),
            "rad_per_mm": float(b601_ik.GRIPPER.get("rad_per_mm", 0.0412)),
        }

    manifest = {
        "ok": True,
        "available": available_meshes > 0,
        "arm": kind,
        "available_meshes": available_meshes,
        "total_meshes": len(visuals),
        "robot": root.get("name", spec["urdf"]),
        "joint_order": list(spec["joint_order"]),
        "materials": materials,
        "gripper": gripper,
        "joints": joints,
        "visuals": visuals,
    }
    raw = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    etag = f'W/"{hashlib.sha256(raw).hexdigest()[:16]}"'
    gz = gzip.compress(raw, compresslevel=6) if len(raw) >= _GZIP_MIN_BYTES else b""
    _CAD_MANIFEST_CACHE[kind] = (stamp, manifest, raw, etag, gz)
    return manifest


async def handle_cad_manifest(request: web.Request) -> web.Response:
    arm = (request.query.get("arm", "b601") or "b601").strip().lower()
    manifest = await asyncio.to_thread(_build_cad_manifest, arm)
    cached = _CAD_MANIFEST_CACHE.get(arm)
    if cached is not None and cached[2] is not None and cached[3] is not None:
        raw, etag = cached[2], cached[3]
        gz = cached[4] if len(cached) > 4 else b""
        headers = {"Cache-Control": "no-cache", "ETag": etag, "Vary": "Accept-Encoding"}
        if _etag_matches(request.headers.get("If-None-Match"), etag):
            return web.Response(status=304, headers=headers)
        if gz and _accepts_gzip(request.headers.get("Accept-Encoding")):
            headers["Content-Encoding"] = "gzip"
            return web.Response(body=gz, content_type="application/json", charset="utf-8", headers=headers)
        return web.Response(body=raw, content_type="application/json", charset="utf-8", headers=headers)
    return web.json_response(manifest, headers={"Cache-Control": "no-cache"})


async def handle_cad_mesh(request: web.Request) -> web.StreamResponse:
    arm = (request.match_info.get("arm") or "b601").strip().lower()
    spec = CAD_SPECS.get(arm)
    if spec is None:
        raise web.HTTPNotFound()
    name = request.match_info.get("name", "")
    if not SAFE_NAME.match(name) or not name.lower().endswith(".stl"):
        raise web.HTTPNotFound()
    target = _find_cad_mesh(arm, name)
    if target is None:
        raise web.HTTPNotFound()
    return web.FileResponse(target, headers={
        "Content-Type": "application/octet-stream",
        "Cache-Control": "public, max-age=86400",
        **MEDIA_SECURITY_HEADERS,
    })


_STATIC_ASSET_CACHE: dict[Path, tuple[int, int, str, bytes, bytes]] = {}
_GZIP_MIN_BYTES = 1024


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    """RFC 9110 §13.1.2 weak entity-tag comparison for If-None-Match."""
    if not if_none_match:
        return False
    target = etag[2:] if etag.startswith("W/") else etag
    for raw_item in if_none_match.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if item == "*":
            return True
        if item.startswith("W/"):
            item = item[2:]
        if item == target:
            return True
    return False


def _accepts_gzip(accept_encoding: str | None) -> bool:
    if not accept_encoding or "gzip" not in accept_encoding.lower():
        return False
    for part in accept_encoding.split(","):
        tokens = [t.strip().lower() for t in part.split(";") if t.strip()]
        if not tokens or tokens[0] != "gzip":
            continue
        q = 1.0
        for param in tokens[1:]:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if q > 0.0:
            return True
    return False


def _load_static_asset(path: Path) -> tuple[str, bytes, bytes] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    cached = _STATIC_ASSET_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2], cached[3], cached[4]
    raw = path.read_bytes()
    etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
    gz = gzip.compress(raw, compresslevel=6) if len(raw) >= _GZIP_MIN_BYTES else b""
    _STATIC_ASSET_CACHE[path] = (st.st_mtime_ns, st.st_size, etag, raw, gz)
    return etag, raw, gz


async def _static_text_response(request: web.Request, path: Path, content_type: str,
                                missing_name: str) -> web.StreamResponse:
    asset = await asyncio.to_thread(_load_static_asset, path)
    if asset is None:
        return web.Response(text="%s is missing next to capture_server.py" % missing_name, status=500)
    etag, raw, gz = asset
    headers = {"Cache-Control": "no-cache", "ETag": etag, "Vary": "Accept-Encoding"}
    if _etag_matches(request.headers.get("If-None-Match"), etag):
        return web.Response(status=304, headers=headers)
    if gz and _accepts_gzip(request.headers.get("Accept-Encoding")):
        headers["Content-Encoding"] = "gzip"
        return web.Response(body=gz, content_type=content_type, charset="utf-8", headers=headers)
    return web.Response(body=raw, content_type=content_type, charset="utf-8", headers=headers)


async def handle_web_js(request: web.Request) -> web.StreamResponse:
    name = request.path.lstrip("/")
    if name not in WEB_JS_ASSETS:
        raise web.HTTPNotFound()
    ctype = "text/css" if name.endswith(".css") else "text/javascript"
    return await _static_text_response(request, WEB_DIR / name, ctype, name)


async def _page(request: web.Request, name: str) -> web.StreamResponse:
    return await _static_text_response(request, WEB_DIR / name, "text/html", name)


async def handle_file(request: web.Request) -> web.StreamResponse:
    app = request.app
    capture_id = request.match_info["id"]
    name = request.match_info["name"]
    if not CAPTURE_ID.match(capture_id) or not SAFE_NAME.match(name):
        raise web.HTTPNotFound()
    store = app.get("pg_store")
    if store is not None:
        # PG mode: the catalog serves the frame and meta; no file fallback.
        if name == "frame.jpg":
            data = await asyncio.to_thread(store.read_capture_frame, capture_id)
            if data is None:
                raise web.HTTPNotFound()
            ctype, headers, _forced = safe_media_response_meta(name, content_type="image/jpeg")
            headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
            return web.Response(body=data, content_type=ctype, headers=headers)
        if name == "meta.json":
            meta = await asyncio.to_thread(store.read_capture_meta, capture_id)
            if meta is None:
                raise web.HTTPNotFound()
            _ctype, headers, _forced = safe_media_response_meta(name, content_type="application/json")
            headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
            return web.json_response(meta, headers=headers)
    path = resolve_contained_file(app["captures"], capture_id, name)
    if path is None:
        raise web.HTTPNotFound()
    ctype, headers, forced_attachment = safe_media_response_meta(name)
    headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    if forced_attachment:
        data = await asyncio.to_thread(path.read_bytes)
        return web.Response(body=data, content_type=ctype, headers=headers)
    return web.FileResponse(path, headers=headers)


async def handle_favicon(request: web.Request) -> web.Response:
    return web.Response(status=204)
