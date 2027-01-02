"""Static HTML/JS page serving, CAD manifest/mesh routes, and contained capture file downloads."""
from __future__ import annotations

from pathlib import Path
import asyncio
import os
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
    "common.css",
    "viewer.js", "api.js", "video.js", "reach-config.js", "geometry.js",
    "b601-model.js", "so101-model.js", "reach.js", "aruco.js", "markers.js",
    "height.js", "locate.js", "ekf.js", "stream.js", "chat-context.js",
    "trace.js", "fused-view.js", "cad-renderer.js",
    "live-streams.js", "live-library.js",
})


CAD_DIR = ROOT / "lib" / "cad"


CAD_MESH_DIR = CAD_DIR / "meshes"


CAD_FALLBACK_MESH_DIR = Path(os.environ.get("REBOT_CAD_MESH_DIR") or "/opt/rebot-cad/meshes")


CAD_SPECS = {
    "b601": {
        "urdf": "ReBot_Arm_RS.urdf",
        "mesh_dir": CAD_MESH_DIR,
        "mesh_subdir": "",
        "url_prefix": "/cad/meshes/",
        "joint_order": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    },
    "so101": {
        "urdf": "SO101_Arm.urdf",
        "mesh_dir": CAD_MESH_DIR / "so101",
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


def _build_cad_manifest(arm_kind: str = "b601") -> dict:
    """Parse an arm URDF into a browser-ready JSON manifest (materials, joints, visuals)."""
    kind = (arm_kind or "b601").strip().lower()
    spec = CAD_SPECS.get(kind)
    if spec is None:
        return {"ok": False, "available": False, "arm": kind,
                "error": f"unknown arm kind {kind!r}",
                "materials": {}, "joints": [], "visuals": []}
    cached = _CAD_MANIFEST_CACHE.get(kind)
    if cached is not None:
        return cached
    import xml.etree.ElementTree as ET

    urdf_path = CAD_DIR / spec["urdf"]
    mesh_dir = spec["mesh_dir"]
    url_prefix = spec["url_prefix"]
    if not urdf_path.is_file():
        return {"ok": True, "available": False, "arm": kind, "robot": spec["urdf"],
                "materials": {}, "joints": [], "visuals": [],
                "error": f"{spec['urdf']} not found"}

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
    if available_meshes > 0 and available_meshes == len(visuals):
        _CAD_MANIFEST_CACHE[kind] = manifest
    return manifest


async def handle_cad_manifest(request: web.Request) -> web.Response:
    arm = request.query.get("arm", "b601")
    return web.json_response(_build_cad_manifest(arm),
                             headers={"Cache-Control": "no-store"})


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


def _static_text_response(request: web.Request, path: Path, content_type: str) -> web.StreamResponse:
    st = path.stat()
    etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
    headers = {"Cache-Control": "no-cache", "ETag": etag}
    if request.headers.get("If-None-Match") == etag:
        return web.Response(status=304, headers=headers)
    return web.Response(text=path.read_text(encoding="utf-8"),
                        content_type=content_type,
                        headers=headers)


async def handle_web_js(request: web.Request) -> web.StreamResponse:
    name = request.path.lstrip("/")
    if name not in WEB_JS_ASSETS:
        raise web.HTTPNotFound()
    script = WEB_DIR / name
    if not script.is_file():
        return web.Response(text="%s is missing next to capture_server.py" % name, status=500)
    ctype = "text/css" if name.endswith(".css") else "text/javascript"
    return _static_text_response(request, script, ctype)


async def _page(request: web.Request, name: str) -> web.StreamResponse:
    page = WEB_DIR / name
    if not page.is_file():
        return web.Response(text="%s is missing next to capture_server.py" % name, status=500)
    return _static_text_response(request, page, "text/html")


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
            return web.Response(body=data, content_type=ctype, headers=headers)
        if name == "meta.json":
            meta = await asyncio.to_thread(store.read_capture_meta, capture_id)
            if meta is None:
                raise web.HTTPNotFound()
            _ctype, headers, _forced = safe_media_response_meta(name, content_type="application/json")
            return web.json_response(meta, headers=headers)
    path = resolve_contained_file(app["captures"], capture_id, name)
    if path is None:
        raise web.HTTPNotFound()
    ctype, headers, forced_attachment = safe_media_response_meta(name)
    if forced_attachment:
        return web.Response(body=path.read_bytes(), content_type=ctype, headers=headers)
    return web.FileResponse(path, headers=headers)


async def handle_favicon(request: web.Request) -> web.Response:
    return web.Response(status=204)
