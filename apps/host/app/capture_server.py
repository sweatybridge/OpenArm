#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HTTPS endpoint for the phone page: capture upload, WHIP/WHEP relay, index.

The phone needs a secure origin for `getUserMedia`, so this server is the one
TLS endpoint the phone talks to; it also relays the WebRTC signaling to MediaMTX
so the page is same-origin and MediaMTX can stay on plain loopback. Nothing here
touches the arm -- the output is a directory on disk that the planner reads.

    python apps/host/app/capture_server.py --cert tls/cert.pem --key tls/key.pem

Writes one directory per capture:

    captures/20261109T023512Z-a1b2c3/
        frame.jpg     the still, exactly as the phone encoded it
        meta.json     tap, device settings, timestamps, and this server's record

The server adds a `server` block and refuses to let the client set `id`,
`frame` or `server`, so a capture cannot be made to look like another one.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import codecs
import hashlib
import hmac
import json
import math
import logging
import mimetypes
import os
import re
import socket
import ssl
import stat
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import urllib.parse
from urllib.parse import urlparse

import numpy as np
from aiohttp import ClientSession, ClientTimeout, web

# The same locate code the CLI runs: a tap and a shell command cannot drift.
import auto_calibrate
import base_marker
import camera as camera_mod
import calib as calib_mod
import extrinsics
import identify as identify_mod
import library as library_mod
import locate_target as locator
import media_safety
import mediamtx
import oracle as oracle_mod
import oracle_vision
import b601_ik
import runtime_tools
import sweep
import trace as trace_mod
import vlm_boundary
import witness

VERSION = "0.2.0"
HERE = Path(__file__).resolve().parent      # app/
ROOT = HERE.parent                          # the host directory
WEB_DIR = ROOT / "web"
# Flattened layout (§8): no state/. Authoritative data lives in the substrate
# (PG); work/ holds only disposable scratch — cv2 materializations, the MediaMTX
# spool, and file-mode artifacts when no substrate is configured (offline tests).
WORK = ROOT / "work"

CAPTURE_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
PURPOSES = {"plan", "calib", "extrinsics", "debug"}
RESERVED_META = {"id", "frame", "server"}
# Structural sanity cap on /agent messages; real payload & context size are
# governed by body_size_middleware and the page's 4-tier token-budget compactor.
AGENT_MAX_MESSAGES = 256
# One page flush of trace events: a frame is ~100 KiB of base64, so 8 MiB is
# generous for 64 events and still refuses a runaway page in one request.
TRACE_MAX_BODY = 8 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_capture_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def lan_ip() -> str:
    """Best-effort LAN address for the banner; no packet is sent."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def capture_dirs(root: Path):
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir() and CAPTURE_ID.match(p.name)),
                  key=lambda p: p.name, reverse=True)


def read_meta(directory: Path) -> dict:
    path = directory / "meta.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def capture_frame_bytes(app, capture_id):
    """The capture's JPEG: the PG blob in PG mode, the file otherwise. None if absent."""
    store = app.get("pg_store")
    if store is not None:
        return store.read_capture_frame(capture_id)
    path = Path(app["captures"]) / capture_id / "frame.jpg"
    return path.read_bytes() if path.is_file() else None


def materialize_capture_frame(app, capture_id):
    """A file path for cv2. PG mode materializes the blob into the scratch cache
    (captures are content-addressed and immutable, so a cached copy is exact)."""
    directory = Path(app["captures"]) / capture_id
    path = directory / "frame.jpg"
    if path.is_file():
        return path
    data = capture_frame_bytes(app, capture_id)
    if data is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# Strict inline media allowlist & security headers (P1.3): never serve HTML,
# SVG, XHTML, or script files inline from capture/artifact directories.
MEDIA_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
}
_INLINE_SERVABLE_MEDIA_TYPES = frozenset({
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
    "video/mp4",
    "video/webm",
    "application/json",
    "text/plain",
})


def resolve_contained_file(root: Path, *parts: str) -> Path | None:
    """Resolve ``root / parts`` strictly inside ``root``; return None on escape or non-file."""
    try:
        root_resolved = root.resolve(strict=False)
        raw = root_resolved.joinpath(*parts)
        if raw.is_symlink():
            return None
        candidate = raw.resolve(strict=True)
        if not candidate.is_relative_to(root_resolved):
            return None
        st = candidate.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
        return candidate
    except OSError:
        return None


def safe_media_response_meta(
    name: str,
    *,
    content_type: str | None = None,
    cache_control: str = "no-store",
) -> tuple[str, dict[str, str], bool]:
    """Return ``(content_type, headers, forced_attachment)`` for served capture/media files.

    Blocks inline rendering of HTML, SVG, XHTML, and script MIME types by
    downgrading them to ``application/octet-stream`` with
    ``Content-Disposition: attachment`` and sandboxed CSP headers.
    """
    guessed = content_type
    if not guessed:
        guessed, _enc = mimetypes.guess_type(str(name))
    normalized = (guessed or "application/octet-stream").split(";", 1)[0].strip().lower()
    headers = {
        "Cache-Control": cache_control,
        **MEDIA_SECURITY_HEADERS,
    }
    if normalized in _INLINE_SERVABLE_MEDIA_TYPES:
        return normalized, headers, False
    safe_filename = re.sub(r'[^A-Za-z0-9._-]', "_", Path(str(name)).name) or "download"
    headers["Content-Disposition"] = f'attachment; filename="{safe_filename}"'
    return "application/octet-stream", headers, True


class _BoundedStreamProxy:
    """Zero-copy streaming wrapper enforcing a hard byte cap on chunked/streamed bodies."""

    def __init__(self, inner, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = int(max_bytes)
        self._seen = 0

    def _account(self, data: bytes) -> bytes:
        self._seen += len(data)
        if self._seen > self._max_bytes:
            raise web.HTTPRequestEntityTooLarge(
                max_size=self._max_bytes,
                actual_size=self._seen,
            )
        return data

    async def read(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.read(*args, **kwargs))

    async def readany(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.readany(*args, **kwargs))

    async def readexactly(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.readexactly(*args, **kwargs))

    async def readline(self, *args, **kwargs) -> bytes:
        return self._account(await self._inner.readline(*args, **kwargs))

    async def readchunk(self, *args, **kwargs):
        chunk, end_of_http_chunk = await self._inner.readchunk(*args, **kwargs)
        return self._account(chunk), end_of_http_chunk

    def readnowait(self, *args, **kwargs) -> bytes:
        return self._account(self._inner.readnowait(*args, **kwargs))

    def unread_data(self, data: bytes) -> None:
        self._seen = max(0, self._seen - len(data))
        self._inner.unread_data(data)

    def iter_chunked(self, *args, **kwargs):
        async def _gen():
            async for chunk in self._inner.iter_chunked(*args, **kwargs):
                yield self._account(chunk)
        return _gen()

    def iter_any(self, *args, **kwargs):
        async def _gen():
            async for chunk in self._inner.iter_any(*args, **kwargs):
                yield self._account(chunk)
        return _gen()

    def __aiter__(self):
        return self.iter_any()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def body_size_middleware(max_bytes: int):
    """Enforce request body size cap on both Content-Length and chunked transfers."""
    limit = int(max_bytes)

    @web.middleware
    async def middleware(request: web.Request, handler):
        if request.method in ("POST", "PUT", "PATCH"):
            raw_len = request.headers.get("Content-Length")
            if raw_len is not None:
                try:
                    clen = int(raw_len)
                except ValueError:
                    return web.json_response(
                        {"ok": False, "error": "invalid Content-Length header"},
                        status=400,
                    )
                if clen < 0:
                    return web.json_response(
                        {"ok": False, "error": "negative Content-Length header"},
                        status=400,
                    )
                if clen > limit:
                    return web.json_response(
                        {"ok": False, "error": "request body exceeds size limit"},
                        status=413,
                    )
            if request._payload is not None and not isinstance(request._payload, _BoundedStreamProxy):
                request._payload = _BoundedStreamProxy(request._payload, limit)
        return await handler(request)

    return middleware


@web.middleware
async def json_errors(request: web.Request, handler):
    """Every error leaves as JSON, with its reason in `error`.

    aiohttp's `HTTPUnprocessableEntity(text=...)` answers `text/plain`, and the
    panel parses JSON -- so a 422 with a perfectly good explanation ("no
    calibration in /app/work/calib: run calibrate_intrinsics.py once") arrived
    as the useless "server said 422". JSON is the contract for this API.
    """
    try:
        return await handler(request)
    except web.HTTPException as error:
        if error.headers.get("Content-Type", "").startswith("application/json"):
            raise
        message = (error.text or "").strip() or error.reason or ("HTTP %d" % error.status)
        return web.json_response({"ok": False, "error": message}, status=error.status)


def token_middleware(token: str):
    """Reject writes without the shared token; reads stay open on the LAN."""
    @web.middleware
    async def middleware(request, handler):
        if token and request.method not in ("GET", "HEAD", "OPTIONS"):
            provided = request.headers.get("X-Rebot-Token", "")
            if not hmac.compare_digest(provided, token):
                return web.json_response({"ok": False, "error": "missing or wrong X-Rebot-Token"},
                                         status=401)
        return await handler(request)
    return middleware


async def handle_index(request: web.Request) -> web.StreamResponse:
    return await _page(request, "phone.html")


async def handle_live(request: web.Request) -> web.StreamResponse:
    return await _page(request, "live.html")


WEB_JS_ASSETS = frozenset({
    "viewer.js", "api.js", "video.js", "reach-config.js", "geometry.js",
    "b601-model.js", "so101-model.js", "reach.js", "aruco.js", "markers.js",
    "height.js", "locate.js", "ekf.js", "stream.js", "chat-context.js",
    "trace.js", "fused-view.js", "cad-renderer.js",
})

CAD_DIR = HERE / "cad"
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


async def handle_web_js(request: web.Request) -> web.StreamResponse:
    name = request.path.lstrip("/")
    if name not in WEB_JS_ASSETS:
        raise web.HTTPNotFound()
    script = WEB_DIR / name
    if not script.is_file():
        return web.Response(text="%s is missing next to capture_server.py" % name, status=500)
    return web.Response(text=script.read_text(encoding="utf-8"),
                        content_type="text/javascript",
                        headers={"Cache-Control": "no-store"})


async def trace_event(app, sid, type, **fields):
    """Record one server event; §8.4: a broken collector never fails a request.

    Every recorder call in the chat and arm paths goes through here (or the
    equally wrapped handle_trace), so a full disk degrades to "no trace for
    this session", never to a failed /agent, /sequence or /execute.
    """
    recorder = app.get("traces")
    if recorder is None or not sid:
        return None
    try:
        return await recorder.event(sid, "server", type, **fields)
    except Exception as exc:  # noqa: BLE001 - tracing is strictly additive
        logging.warning("trace %s for %s failed: %s", type, sid, exc)
        return None


def trace_manifest(app, sid):
    """The environment snapshot frozen at first sight of a session (§4.2).

    The rig and calib *file bytes* are copied into the session dir, not just
    fingerprinted: the live files may be refitted later, and a replay must see
    the geometry this session actually ran with.
    """
    is_pg = bool(getattr(app["traces"], "is_pg", False))
    directory = None if is_pg else app["traces"].session_dir(sid)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    live = WEB_DIR / "live.html"
    measured = app.get("measured_turn")
    marker = app.get("marker")
    snapshot = {
        "version": VERSION,
        "created": utc_now(),
        "live_html_sha256": (hashlib.sha256(live.read_bytes()).hexdigest()
                             if live.is_file() else None),
        "rig": (None if app["rig"] is None else
                dict(app["rig"].provenance(), fingerprint=app["rig"].fingerprint)),
        "rig_file": None,
        "calib_fingerprint": None,
        "calib_file": None,
        "plane_z": app["plane_z"],
        "tip_m": app["tip_m"],
        "min_z": app["min_z"],
        "hover_m": app["hover_m"],
        "execute": app["execute"],
        "planner_host": urlparse(app["planner"]).hostname,
        "stream_turn": ({"turns": int(measured["turns"]), "source": "measured",
                         "error_px": round(float(measured["error_px"]), 2),
                         "size": measured["size"]}
                        if measured else {"turns": None, "source": "shape"}),
        "stream_orientation": app["stream_orientation"],
        "marker": (None if marker is None else
                   {"size_m": float(marker["size_m"]),
                    "at": [float(v) for v in marker["at"]],
                    "yaw_deg": math.degrees(float(marker.get("yaw", 0.0)))}),
        # The model config minus every secret: the recorder redacts keys too,
        # but the URL never enters the snapshot in full in the first place.
        "llm": {"model": app["llm_model"],
                "temperature": app["llm_temperature"],
                "max_tokens": app["llm_max_tokens"],
                "url_host": urlparse(app["llm_url"]).hostname,
                "context_tokens": app["llm_context"]["tokens"]},
        # Pinned by the first /agent turn that carries tools; null until then.
        "tool_schemas_sha256": app.get("tool_schemas_sha256"),
    }
    try:
        calib_path = resolve_calibration(app)
        snapshot["calib_fingerprint"] = calib_mod.load(calib_path).fingerprint
        if directory is not None:
            (directory / "calib.json").write_bytes(calib_path.read_bytes())
            snapshot["calib_file"] = "calib.json"
    except Exception as exc:  # noqa: BLE001 - a session without calib still traces
        logging.warning("trace manifest for %s has no calibration: %s", sid, exc)
    if directory is not None and app["rig"] is not None and app["extrinsics_path"]:
        try:
            (directory / "rig.json").write_bytes(Path(app["extrinsics_path"]).read_bytes())
            snapshot["rig_file"] = "rig.json"
        except OSError as exc:
            logging.warning("trace manifest for %s has no rig copy: %s", sid, exc)
    return snapshot


async def handle_trace(request: web.Request) -> web.Response:
    """`POST /trace` -- one batch of page events for a sidebar session.

    Fire-and-forget from the page: the answer carries the assigned seqs, but a
    failure here only costs trace evidence, never a chat turn (§8.4).
    """
    app = request.app
    recorder = app.get("traces")
    if recorder is None:
        return web.json_response({"ok": False,
                                  "error": "tracing is disabled on this host (--no-trace)"},
                                 status=503)
    if (request.content_length or 0) > TRACE_MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=TRACE_MAX_BODY,
                                            actual_size=request.content_length)
    body = await request.read()
    if len(body) > TRACE_MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=TRACE_MAX_BODY, actual_size=len(body))
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    sid = str(data.get("session") or "")
    if not CAPTURE_ID.match(sid):
        raise web.HTTPBadRequest(text="'session' must be a session id (stamp-hex6)")
    items = data.get("events")
    if not isinstance(items, list) or not items:
        raise web.HTTPBadRequest(text="'events' must be a non-empty list")
    if len(items) > trace_mod.MAX_BATCH:
        raise web.HTTPBadRequest(text="a trace batch is limited to %d events"
                                 % trace_mod.MAX_BATCH)
    try:
        seqs = await recorder.events(sid, items)
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - the page drops the batch and moves on
        logging.warning("trace write for %s failed: %s", sid, exc)
        return web.json_response({"ok": False, "error": "the trace could not be written"},
                                 status=500)
    return web.json_response({"ok": True, "seqs": seqs})


async def handle_trace_read(request: web.Request) -> web.Response:
    """`GET /trace/{sid}/events|manifest` -- read a session back.

    token_middleware exempts GET so the LAN can read captures, but a trace
    carries prompts and kitchen frames: the token is checked explicitly here.
    """
    app = request.app
    token = app["token"]
    if token and not hmac.compare_digest(request.headers.get("X-Rebot-Token", ""), token):
        return web.json_response({"ok": False, "error": "missing or wrong X-Rebot-Token"},
                                 status=401)
    recorder = app.get("traces")
    if recorder is None:
        return web.json_response({"ok": False,
                                  "error": "tracing is disabled on this host (--no-trace)"},
                                 status=503)
    sid = request.match_info["sid"]
    if not CAPTURE_ID.match(sid):
        raise web.HTTPNotFound()
    kind = request.path.rsplit("/", 1)[-1]
    try:
        if getattr(recorder, "is_pg", False):
            exists = await asyncio.to_thread(recorder.store.episode_exists, sid)
            if not exists:
                raise FileNotFoundError(sid)
        if kind == "manifest":
            manifest = await recorder.read_manifest(sid)
            if manifest is None:
                raise FileNotFoundError(sid)
            return web.json_response({"ok": True, "session": sid, "manifest": manifest})
        events = await recorder.read_events(sid)
        return web.json_response({"ok": True, "session": sid, "events": events})
    except FileNotFoundError:
        raise web.HTTPNotFound(text="no trace %s for %s" % (kind, sid))


async def _page(request: web.Request, name: str) -> web.StreamResponse:
    page = WEB_DIR / name
    if not page.is_file():
        return web.Response(text="%s is missing next to capture_server.py" % name, status=500)
    return web.Response(text=page.read_text(encoding="utf-8"), content_type="text/html",
                        headers={"Cache-Control": "no-store"})


def models_url(llm_url):
    """The OpenAI-compatible model list for a chat-completions URL."""
    url = str(llm_url or "").rstrip("/")
    if url.endswith("/v1/chat/completions"):
        return url[:-len("/chat/completions")] + "/models"
    if "/v1/" in url:
        return url.split("/v1/", 1)[0] + "/v1/models"
    return url + "/v1/models"


async def ensure_llm_context(app):
    """Read the loaded model's configured context from /v1/models, once.

    llama.cpp exposes both `context_length` (the model's native maximum) and
    `meta.n_ctx` (the context this server allocated). The latter is the useful
    number: 262144 native does not mean 262144 is available. Other servers may
    expose neither, in which case `REBOT_LLM_CONTEXT_TOKENS` is the fallback.
    """
    if not app.get("llm_url"):
        return app["llm_context"]
    info = app["llm_context"]
    if info.get("tokens"):
        return info
    now = time.time()
    if info.get("checked_at") and now - info["checked_at"] < 60:
        return info
    lock = app.get("llm_context_lock")
    if lock is None:
        lock = asyncio.Lock()
        app["llm_context_lock"] = lock
    async with lock:
        info = app["llm_context"]
        if info.get("tokens"):
            return info
        now = time.time()
        if info.get("checked_at") and now - info["checked_at"] < 60:
            return info
        headers = {}
        if app.get("llm_token"):
            headers["Authorization"] = "Bearer " + app["llm_token"]
        info = {"tokens": 0, "source": "", "error": "", "checked_at": now}
        try:
            async with app["client"].get(models_url(app["llm_url"]), headers=headers,
                                         timeout=ClientTimeout(total=2)) as answer:
                if answer.status != 200:
                    info["error"] = "the model list answered %d" % answer.status
                else:
                    data = await answer.json()
                    entries = data.get("data") if isinstance(data, dict) else None
                    entry = next((item for item in (entries or [])
                                  if item.get("id") == app["llm_model"]), None)
                    if not isinstance(entry, dict):
                        info["error"] = "the model list has no entry for %s" % app["llm_model"]
                    else:
                        meta = entry.get("meta") or {}
                        configured = int(meta.get("n_ctx") or 0)
                        native = int(entry.get("max_model_len")
                                     or entry.get("context_length") or 0)
                        if configured:
                            info.update(tokens=configured, source="meta.n_ctx")
                        elif native:
                            info.update(tokens=native,
                                        source=("max_model_len"
                                                if entry.get("max_model_len")
                                                else "context_length"))
                        else:
                            info["error"] = "the model entry has no context length"
        except Exception as exc:  # noqa: BLE001 - a probe must not break health
            info["error"] = str(exc)
        app["llm_context"] = info
        store = app.get("pg_store")
        if store is not None:
            try:
                await asyncio.to_thread(store.set_kv, "llm_context", info)
            except Exception as exc:  # noqa: BLE001
                logging.warning("llm_context persist failed: %s", exc)
        if info["tokens"]:
            logging.info("agent context: %d tokens (%s)", info["tokens"], info["source"])
        else:
            logging.warning("agent context probe failed: %s", info["error"])
        return info


def _normalize_cam(value) -> str:
    """Normalize a camera selector into 'cam1' or 'cam2'."""
    text = str(value or "").strip().lower()
    if text in ("cam2", "2", "phone2", "secondary", "b"):
        return "cam2"
    return "cam1"


def _is_camera_url(value) -> bool:
    text = str(value or "").strip().lower()
    return "://" in text or text.startswith("device:")


def _serialize_marker(marker) -> dict:
    return {
        "size_m": float(marker["size_m"]),
        "at": [float(v) for v in marker["at"]],
        "yaw_deg": math.degrees(float(marker.get("yaw", 0.0))),
        "id": 0 if marker.get("id") is None else int(marker["id"]),
        "mode": str(marker.get("mode") or "vertical"),
        "dictionary": "4x4_50",
    }


def _app_markers(app) -> list[dict]:
    markers = app.get("markers")
    if isinstance(markers, list) and markers:
        return markers
    marker = app.get("marker")
    return [marker] if isinstance(marker, dict) else []


def _cam_slot(app, cam_key: str) -> dict:
    cam_key = _normalize_cam(cam_key)
    if cam_key == "cam2":
        return {
            "key": "cam2",
            "rig": app.get("rig2"),
            "witness": app.get("witness2"),
            "extrinsics_path": app.get("extrinsics_path2", ""),
            "camera": app.get("camera2", ""),
            "calib_file": app.get("calib_file2", ""),
            "stream_orientation": app.get("stream_orientation2"),
            "measured_turn": app.get("measured_turn2"),
            "whip_url": app.get("whip2_url", ""),
            "whep_url": app.get("whep2_url", ""),
            "whip_path": app.get("whip_path2", "phone2"),
            "mount": "cam2",
            "configured_mode": app.get("camera2_mode", ""),
        }
    return {
        "key": "cam1",
        "rig": app.get("rig"),
        "witness": app.get("witness"),
        "extrinsics_path": app.get("extrinsics_path", ""),
        "camera": app.get("camera", ""),
        "calib_file": app.get("calib_file", ""),
        "stream_orientation": app.get("stream_orientation"),
        "measured_turn": app.get("measured_turn"),
        "whip_url": app.get("whip_url", ""),
        "whep_url": app.get("whep_url", ""),
        "whip_path": app.get("whip_path", "phone"),
        "mount": "fixed",
        "configured_mode": app.get("camera_mode", ""),
    }


def _cam_effective_mode(app, cam_key: str = "cam1") -> str:
    slot = _cam_slot(app, cam_key)
    configured = slot.get("configured_mode")
    if configured in ("fixed", "handheld"):
        return configured
    return "fixed" if slot["rig"] is not None else "handheld"


def _resolve_cam_calibration(app, cam_key: str = "cam1", requested=None) -> Path:
    cam_key = _normalize_cam(cam_key)
    if requested:
        return resolve_calibration(app, requested)
    if cam_key == "cam2":
        calib2 = app.get("calib_file2")
        if calib2:
            candidate = Path(calib2)
            if not candidate.is_absolute():
                candidate = app["calib"] / candidate
            if candidate.is_file():
                return candidate
    return resolve_calibration(app, None)


def _serialize_calibration(calibration) -> dict:
    return {
        "K": np.asarray(calibration.K, dtype=float).tolist(),
        "dist": np.asarray(calibration.dist, dtype=float).reshape(-1).tolist(),
        "image_size": [int(v) for v in calibration.image_size],
        "fingerprint": calibration.fingerprint,
        "rms": calibration.rms,
        # The screen angle the board was shot at, when the phone told us: the
        # page pairs it with the published stream angle to work out the turn.
        "orientation_deg": (calibration.raw or {}).get("orientation_deg"),
    }


DEFAULT_ARMS_FALLBACK = {
    "b601": {
        "kind": "b601",
        "base_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "ok": False,
    }
}


async def _planner_arms(app, *, force: bool = False) -> dict:
    """Query planner_server `/health` for registered arms (cached briefly)."""
    now = time.monotonic()
    cached = app.get("_arms_cache")
    if not force and isinstance(cached, dict) and (now - float(cached.get("at", 0.0))) < 2.0:
        return cached["arms"]
    arms = None
    if app.get("planner"):
        try:
            st, payload = await planner_call(app, "/health", None, timeout=2.0, method="GET")
            if st == 200 and isinstance(payload, dict) and isinstance(payload.get("arms"), dict) and payload["arms"]:
                arms = payload["arms"]
        except Exception as exc:  # noqa: BLE001 - health must survive planner hiccup
            logging.debug("planner /health arm discovery failed: %s", exc)
    if not arms:
        if isinstance(cached, dict) and isinstance(cached.get("arms"), dict):
            arms = cached["arms"]
        else:
            arms = json.loads(json.dumps(DEFAULT_ARMS_FALLBACK))
    app["_arms_cache"] = {"at": now, "arms": arms}
    return arms


async def handle_health(request: web.Request) -> web.Response:
    app = request.app
    await ensure_llm_context(app)
    fresh = str(request.query.get("fresh") or "").strip().lower() in ("1", "true", "yes")
    arms = await _planner_arms(app, force=fresh)
    store = app.get("pg_store")
    pg_summary = None
    if store is not None:
        try:
            pg_summary = await asyncio.to_thread(
                store.health_summary, app.get("pg_workspace", "default"),
                app.get("arm_id", "b601"))
        except Exception as exc:  # noqa: BLE001 - health must survive DB hiccup
            logging.warning("health_summary failed: %s", exc)
    if pg_summary is not None:
        cap_count = int(pg_summary.get("captures") or 0)
        latest_cap = pg_summary.get("latest")
        trace_sessions = int(pg_summary.get("trace_sessions") or 0) if app.get("traces") is not None else 0
        acc_map = pg_summary.get("accuracy_map") or {"version": 1, "cells": {}}
        cells = acc_map.get("cells") or {}
        validated = sum(1 for cell in cells.values() if cell.get("validated_at"))
        accuracy_info = {"cells": len(cells), "validated": validated,
                         "validated_fraction": round(identify_mod.validated_fraction(acc_map), 4)}
    else:
        captures = capture_dirs(app["captures"])
        cap_count = len(captures)
        latest_cap = captures[0].name if captures else None
        trace_sessions = _trace_session_count(app)
        accuracy_info = _accuracy_health(app)
    markers = _app_markers(app)
    rig1 = app.get("rig")
    rig2 = app.get("rig2")
    return web.json_response({
        "ok": True,
        "version": VERSION,
        "server_time": utc_now(),
        "arms": arms,
        "multi_arm": len(arms) > 1,
        "captures": cap_count,
        "latest": latest_cap,
        "whip": app["whip_url"],
        "whep": app["whep_url"],
        "whip2": app.get("whip2_url", ""),
        "whep2": app.get("whep2_url", ""),
        "tls": app["tls"],
        "auth": bool(app["token"]),
        "planner": app["planner"],
        "workflow": app.get("workflow_url") or None,
        "substrate": store is not None,
        "execute": app["execute"],
        "calib": sorted(p.name for p in app["calib"].glob("*.json")
                        if not p.name.startswith(("extrinsics-", "witness-", "sag-",
                                                  "accuracy-map"))),
        "mode": effective_mode(app),
        "rig": (None if rig1 is None else
                dict(rig1.provenance(), path=str(app["extrinsics_path"]),
                     witness=bool(app["witness"]))),
        "rig2": (None if rig2 is None else
                 dict(rig2.provenance(), path=str(app.get("extrinsics_path2", "")),
                      witness=bool(app.get("witness2")))),
        "cameras": {
            "cam1": {
                "mode": _cam_effective_mode(app, "cam1"),
                "whip": "/whip" if app["whip_url"] else "",
                "whep": "/whep" if app["whep_url"] else "",
                "rig": rig1 is not None,
                "stream_orientation": app.get("stream_orientation"),
            },
            "cam2": {
                "mode": _cam_effective_mode(app, "cam2"),
                "whip": "/whip2" if app.get("whip2_url") else "",
                "whep": "/whep2" if app.get("whep2_url") else "",
                "rig": rig2 is not None,
                "stream_orientation": app.get("stream_orientation2"),
            },
        },
        "tag": (None if not markers else
                {"size_m": markers[0]["size_m"], "at": list(markers[0]["at"]),
                 "yaw_deg": math.degrees(markers[0]["yaw"]),
                 "id": int(markers[0].get("id") or 0),
                 "mode": str(markers[0].get("mode") or "vertical")}),
        "markers": [_serialize_marker(m) for m in markers],
        "markers_count": len(markers),
        "plane_z": app["plane_z"],
        "hover_m": app["hover_m"],
        "vertical_hover_m": app["vertical_hover_m"],
        "tip_m": app["tip_m"],
        "min_z": app["min_z"],
        "vertical_min_z": app["vertical_min_z"],
        "stream_orientation": app["stream_orientation"],
        "stream_turn": ({"turns": int(app["measured_turn"]["turns"]),
                         "source": "measured", "error_px":
                         round(float(app["measured_turn"]["error_px"]), 2),
                         "size": app["measured_turn"]["size"]}
                        if app.get("measured_turn") else None),
        "agent": {
            "configured": bool(app["llm_url"]),
            "model": app["llm_model"] if app["llm_url"] else "",
            "auth": bool(app["llm_token"]),
            "max_tokens": app["llm_max_tokens"],
            "context_tokens": app["llm_context"]["tokens"],
            "context_source": app["llm_context"]["source"],
            "context_error": app["llm_context"]["error"],
        },
        "traces": {
            "enabled": app.get("traces") is not None,
            "sessions": trace_sessions,
            "retention_days": app.get("trace_retention_days", 30),
        },
        "accuracy": accuracy_info,
    })


def _accuracy_health(app):
    try:
        map_doc = _accuracy_map(app)
    except Exception:  # noqa: BLE001 - health must survive a broken map file
        return {"cells": 0, "validated": 0, "validated_fraction": 0.0}
    cells = map_doc.get("cells") or {}
    validated = sum(1 for cell in cells.values() if cell.get("validated_at"))
    return {"cells": len(cells), "validated": validated,
            "validated_fraction": round(identify_mod.validated_fraction(map_doc), 4)}


def _trace_session_count(app) -> int:
    recorder = app.get("traces")
    if recorder is None:
        return 0
    try:
        return len(recorder.session_ids())
    except Exception:  # noqa: BLE001 - health must survive an unreadable store/dir
        return 0


async def _build_cam_reach(app, cam_key: str, requested_calib=None) -> dict:
    slot = _cam_slot(app, cam_key)
    calibration = calib_mod.load(_resolve_cam_calibration(app, cam_key, requested_calib))
    rig = slot["rig"]
    markers = _app_markers(app)
    if rig is not None and markers and slot["camera"]:
        await asyncio.to_thread(measure_stream_turn, app, calibration, None, cam_key)
        slot = _cam_slot(app, cam_key)
    mt = slot["measured_turn"]
    turn = stream_turn(app, calibration,
                       tuple(mt["size"]) if mt and mt.get("size") else None,
                       camera_key=cam_key)
    if turn is None:
        turns, source = None, "shape"
    else:
        turns = int(turn)
        source = "measured" if mt else "phone"
    return {
        "mode": _cam_effective_mode(app, cam_key),
        "whep": "/whep2" if cam_key == "cam2" else "/whep",
        "whip": "/whip2" if cam_key == "cam2" else "/whip",
        "calibration": _serialize_calibration(calibration),
        "stream_orientation": slot["stream_orientation"],
        "stream_turn": {"turns": turns, "source": source},
        "T_base_cam": (None if rig is None
                       else np.asarray(rig.T_base_cam, dtype=float).tolist()),
        "rig": None if rig is None else rig.provenance(),
    }


async def handle_reach(request: web.Request) -> web.Response:
    """The numbers the browser overlay needs, and nothing it can compute itself.

    `web/reach.js` owns the arm model, the reach search and the projection, so
    this route only hands it what lives on the host: the camera calibration and
    -- when a fixed rig was fitted -- `T_base_cam`. Supports both single-camera
    top-level fields (for `?cam=cam1|cam2`, default `cam1`) and dual-camera
    metadata under `cameras: {cam1, cam2}` plus multi-tag `markers`.
    """
    app = request.app
    cam_req = _normalize_cam(request.query.get("cam"))
    requested_calib = request.query.get("calib")
    cam1 = await _build_cam_reach(app, "cam1", requested_calib if cam_req == "cam1" else None)
    cam2 = await _build_cam_reach(app, "cam2", requested_calib if cam_req == "cam2" else None)
    primary = cam2 if cam_req == "cam2" else cam1
    markers = _app_markers(app)
    serialized_markers = [_serialize_marker(m) for m in markers]
    return web.json_response({
        "ok": True,
        "camera": cam_req,
        "mode": primary["mode"],
        "tool_axis": app["tool_axis"],
        "plane_z": app["plane_z"],
        "hover_m": app["hover_m"],
        "vertical_hover_m": app["vertical_hover_m"],
        "min_z": app["min_z"],
        "vertical_min_z": app["vertical_min_z"],
        "tip_m": app["tip_m"],
        "marker": serialized_markers[0] if serialized_markers else None,
        "markers": serialized_markers,
        "calibration": primary["calibration"],
        "stream_orientation": primary["stream_orientation"],
        "stream_turn": primary["stream_turn"],
        "T_base_cam": primary["T_base_cam"],
        "rig": primary["rig"],
        "cameras": {
            "cam1": cam1,
            "cam2": cam2,
        },
    }, headers={"Cache-Control": "no-store"})


async def handle_orientation(request: web.Request) -> web.Response:
    """`POST /orientation` -- the phone says which way up its stream is.

    Accepts optional `camera: "cam1" | "cam2"` (default `"cam1"`).
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    try:
        angle = int(round(float(body.get("angle")))) % 360
    except (TypeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="'angle' must be a number of degrees") from exc
    if angle not in (0, 90, 180, 270):
        raise web.HTTPBadRequest(text="'angle' must be 0, 90, 180 or 270")
    width = height = None
    size = body.get("size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            width, height = int(size[0]), int(size[1])
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text="'size' must be [width, height]") from exc
    cam_key = _normalize_cam(body.get("camera"))
    record = {"angle": angle, "width": width, "height": height, "at": utc_now()}
    if cam_key == "cam2":
        app["stream_orientation2"] = record
    else:
        app["stream_orientation"] = record
    logging.info("stream orientation (%s): %d deg (%sx%s)", cam_key, angle, width, height)
    return web.json_response({"ok": True, "camera": cam_key, "stream_orientation": record})


async def handle_captures(request: web.Request) -> web.Response:
    app = request.app
    try:
        limit = max(1, min(200, int(request.query.get("limit", "20"))))
    except ValueError:
        limit = 20
    store = app.get("pg_store")
    if store is not None:
        rows = await asyncio.to_thread(store.list_captures, limit)
        items = []
        for row in rows:
            snap = row["snapshot"] or {}
            items.append({
                "id": row["episode_id"],
                "created": snap.get("capturedAt") or (snap.get("server") or {}).get("received_at"),
                "purpose": snap.get("purpose"),
                "tap": snap.get("tap"),
                "image_size": snap.get("image_size"),
                "bytes": row["size_bytes"] or 0,
                "has_target": False,
            })
        return web.json_response({"ok": True, "captures": items})
    items = []
    for directory in capture_dirs(app["captures"])[:limit]:
        meta = read_meta(directory)
        frame = directory / "frame.jpg"
        items.append({
            "id": directory.name,
            "created": meta.get("capturedAt") or meta.get("server", {}).get("received_at"),
            "purpose": meta.get("purpose"),
            "tap": meta.get("tap"),
            "image_size": meta.get("image_size"),
            "bytes": frame.stat().st_size if frame.is_file() else 0,
            "has_target": (directory / "target.json").is_file(),
        })
    return web.json_response({"ok": True, "captures": items})


async def handle_capture(request: web.Request) -> web.Response:
    app = request.app
    if not request.content_type.startswith("multipart/"):
        raise web.HTTPBadRequest(text="expected multipart/form-data")

    limit = app["max_bytes"]
    directory = app["captures"] / new_capture_id()
    directory.mkdir(parents=True, exist_ok=False)
    frame_path = directory / "frame.jpg"
    partial = directory / "frame.part"

    meta = None
    size = 0
    digest = hashlib.sha256()
    try:
        reader = await request.multipart()
        part = await reader.next()
        while part is not None:
            if part.name == "meta":
                # Read with a running cap so an oversized part cannot buffer
                # unbounded memory before the size check rejects it.
                chunks = []
                meta_size = 0
                while True:
                    chunk = await part.read_chunk(64 * 1024)
                    if not chunk:
                        break
                    meta_size += len(chunk)
                    if meta_size > 65536:
                        raise web.HTTPBadRequest(text="meta is larger than 64 KiB")
                    chunks.append(chunk)
                body = b"".join(chunks)
                try:
                    meta = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise web.HTTPBadRequest(text="meta is not JSON: %s" % exc) from exc
            elif part.name == "frame":
                content_type = (part.headers.get("Content-Type") or "image/jpeg").lower()
                if not content_type.startswith("image/"):
                    raise web.HTTPBadRequest(text="frame must be an image, got %s" % content_type)
                with partial.open("wb") as handle:
                    while True:
                        chunk = await part.read_chunk(256 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > limit:
                            raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=size)
                        digest.update(chunk)
                        handle.write(chunk)
            part = await reader.next()

        if meta is None:
            raise web.HTTPBadRequest(text="no 'meta' part")
        if size == 0:
            raise web.HTTPBadRequest(text="no 'frame' part")
        if not isinstance(meta, dict):
            raise web.HTTPBadRequest(text="meta must be a JSON object")

        reserved = RESERVED_META & set(meta)
        if reserved:
            raise web.HTTPBadRequest(text="meta must not set %s" % sorted(reserved))
        purpose = meta.get("purpose", "plan")
        if purpose not in PURPOSES:
            raise web.HTTPBadRequest(text="purpose must be one of %s" % sorted(PURPOSES))

        tap = meta.get("tap")
        if tap is not None:
            if (not isinstance(tap, dict) or "u" not in tap or "v" not in tap
                    or not all(isinstance(tap[k], (int, float)) for k in "uv")):
                raise web.HTTPBadRequest(text="tap must be {u: number, v: number}")

        record = dict(meta)
        record["frame"] = "frame.jpg"
        record["server"] = {
            "id": directory.name,
            "received_at": utc_now(),
            "remote": request.remote,
            "bytes": size,
            "sha256": digest.hexdigest(),
            "content_type": "image/jpeg",
            "server_version": VERSION,
        }
        if purpose in ("extrinsics", "calib"):
            # The pose is taken here, not by the client: a calibration click is
            # only worth anything if the joints are the ones the arm had.
            record["server"]["pose"] = await capture_pose(app)
        mirror = app.get("pg_mirror")
        if mirror is not None:
            # PG mode: the substrate is the only capture store. The streamed
            # partial is scratch — persist it, then remove it. A capture that
            # cannot be persisted is refused, not stranded on disk.
            kind = "calibration" if purpose in ("extrinsics", "calib") else "execution"
            try:
                frame_bytes = await asyncio.to_thread(partial.read_bytes)
                await asyncio.to_thread(
                    mirror.mirror_capture, directory.name, record, frame_bytes,
                    kind=kind, image_size=meta.get("image_size"))
            except Exception as exc:  # noqa: BLE001
                partial.unlink(missing_ok=True)
                try:
                    directory.rmdir()
                except OSError:
                    pass
                raise web.HTTPServiceUnavailable(text="capture store unavailable: %s" % exc)
            partial.unlink(missing_ok=True)
            try:
                directory.rmdir()
            except OSError:
                pass
        else:
            partial.replace(frame_path)
            (directory / "meta.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    except Exception:
        (directory / "meta.json").unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        frame_path.unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
        raise

    logging.info("capture %s: %d bytes, purpose=%s, tap=%s", directory.name, size, purpose, tap)
    return web.json_response({
        "ok": True,
        "id": directory.name,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "url": "/captures/%s/frame.jpg" % directory.name,
        "target_url": "/captures/%s/target.json" % directory.name,
    }, status=201)


async def handle_relay(request: web.Request) -> web.Response:
    """Forward WHIP/WHEP (Cam 1 and Cam 2) to MediaMTX so all pages stay same-origin.

    Cam 1 publishes to /whip and reads at /whep (MediaMTX path `phone`).
    Cam 2 publishes to /whip2 and reads at /whep2 (MediaMTX path `phone2`).
    """
    app = request.app
    seg = request.path.strip("/").split("/")[0]
    if seg.endswith("2"):
        kind = seg[:-1]
        stream_path = app.get("whip_path2", "phone2")
    else:
        kind = seg
        stream_path = app["whip_path"]
    upstream = "%s/%s/%s" % (app["mediamtx"], stream_path, kind)
    session_id = request.match_info.get("session")
    url = upstream + ("/" + session_id if session_id else "")
    body = await request.read()
    headers = {"Content-Type": request.headers.get("Content-Type", "application/sdp")}
    try:
        async with app["client"].request(request.method, url, data=body, headers=headers,
                                         timeout=ClientTimeout(total=20)) as answer:
            payload = await answer.read()
            response = web.Response(status=answer.status, body=payload)
            for name in ("Location", "Content-Type"):
                if name in answer.headers:
                    response.headers[name] = answer.headers[name]
            if answer.status >= 400:
                logging.warning("relay %s %s -> %s: %s", kind, request.method, answer.status,
                                payload[:200].decode("utf-8", "replace"))
            return response
    except Exception as exc:  # noqa: BLE001 - surfaced to the browser as 502
        logging.warning("relay %s failed: %s", url, exc)
        return web.json_response({"ok": False, "error": "MediaMTX unreachable at %s" % upstream},
                                 status=502)


def resolve_calibration(app, requested=None) -> Path:
    """The calibration for this phone: explicit, the active rig's, else newest."""
    folder = app["calib"]
    if requested is not None and requested != "":
        if not isinstance(requested, str) or not SAFE_NAME.match(requested):
            raise web.HTTPBadRequest(text="invalid calibration name")
        candidate = resolve_contained_file(folder, requested)
        if candidate is None:
            bundled = ROOT / "config" / "calib"
            if folder.resolve(strict=False) == (WORK / "calib").resolve(strict=False):
                candidate = resolve_contained_file(bundled, requested)
        if candidate is None:
            raise web.HTTPUnprocessableEntity(text="no calibration %s" % requested)
        return candidate
    if app["calib_file"]:
        candidate = Path(app["calib_file"])
        if candidate.is_file():
            return candidate
    # The calib dir also holds the rig, the witness, the learned sag map and
    # the accuracy envelope: none of them is an intrinsics calibration, and
    # "the newest json" must not hand one of those to calib.load.
    options = sorted(p for p in folder.glob("*.json")
                     if not p.name.startswith(("extrinsics-", "witness-", "sag-",
                                               "accuracy-map"))) \
        if folder.is_dir() else []
    # Durable bench default: config/calib survives a wiped work/ directory and a
    # fresh checkout. Only for the default work/calib dir -- a test or caller
    # with its own --calib-dir must keep its own fixtures. An explicit --calib,
    # REBOT_CALIB, or the active rig's device file still wins above.
    bundled = ROOT / "config" / "calib"
    if bundled.is_dir() and folder.resolve() == (ROOT / "work" / "calib").resolve():
        options += [p for p in bundled.glob("*.json")
                    if not p.name.startswith(("extrinsics-", "witness-", "sag-",
                                              "accuracy-map"))]
    if not options:
        raise web.HTTPUnprocessableEntity(
            text="no calibration in %s: run calibrate_intrinsics.py once for this phone" % folder)
    # A synthetic fixture must never outrank a real device calibration just
    # because its name sorts later. Within the real ones, the newest file wins;
    # the active rig is the strongest tie to the intended camera.
    real = [p for p in options if p.stem.lower() != "synthetic"]
    pool = real or options
    rig = app.get("rig")
    if rig is not None:
        store = app.get("pg_store")
        if store is not None:
            try:
                with store._conn() as c:
                    row = c.execute(
                        "SELECT calib_doc->>'device' AS device FROM world.calibration "
                        "WHERE calib_fingerprint=%s", (rig.calib_fingerprint,)).fetchone()
                device = row["device"] if row else None
                if device:
                    candidate = folder / ("%s.json" % device)
                    if candidate.is_file():
                        return candidate
            except Exception:  # noqa: BLE001 - fall back to the file pool
                pass
    return max(pool, key=lambda p: p.stat().st_mtime)


def effective_mode(app):
    """The mode a request that does not name one gets."""
    return _cam_effective_mode(app, "cam1")


def check_camera_override(app, url):
    """Refuse a camera override that points away from the configured camera's host."""
    configured_urls = [u for u in (app.get("camera") or "", app.get("camera2") or "") if u]
    if not url or url in configured_urls or str(url).startswith("device:"):
        return
    target = urlparse(str(url))
    allowed_hosts = {urlparse(str(u)).hostname.lower() for u in configured_urls if urlparse(str(u)).hostname}
    if target.scheme not in ("rtsp", "rtmps", "http", "https") or not allowed_hosts:
        raise web.HTTPUnprocessableEntity(
            text="camera override must use the configured camera's host (%s)"
                 % (", ".join(sorted(allowed_hosts)) or "none configured"))
    if (target.hostname or "").lower() not in allowed_hosts:
        raise web.HTTPUnprocessableEntity(
            text="camera override may not point at %s (configured host: %s)"
                 % (target.hostname, ", ".join(sorted(allowed_hosts))))


def locate_options(app, body):
    """The locator's options: a rig for a fixed camera, the base marker for a handheld one."""
    cam_key = _normalize_cam(body.get("camera"))
    slot = _cam_slot(app, cam_key)
    explicit = str(body.get("mode") or "").strip().lower()
    mode = explicit or _cam_effective_mode(app, cam_key)
    plane_z = float(body.get("plane_z", app["plane_z"]))
    if mode.startswith("hand"):
        markers = _app_markers(app)
        if not markers:
            raise locator.LocateError(
                "handheld mode needs the base marker: print docs/base-marker.pdf at 100%, "
                "paste it on the base, and set REBOT_MARKER_AT")
        marker = markers[0]
        at = marker["at"]
        return locator.Options(
            tag_size=float(marker["size_m"]),
            tag_x=float(at[0]), tag_y=float(at[1]), tag_z=float(at[2]),
            tag_yaw=math.degrees(float(marker.get("yaw", 0.0))),
            tag_id=marker.get("id"),
            plane_z=plane_z,
            annotate="",
            extrinsics=None,
            witness=None,
            witness_max_px=app["witness_max_px"],
        )
    if slot["rig"] is None:
        raise locator.LocateError(
            "fixed mode needs a rig (%s): fit a rig once, or switch to handheld "
            "with the base marker" % cam_key)
    return locator.Options(
        plane_z=plane_z,
        annotate="",
        extrinsics=slot["rig"],
        witness=slot["witness"],
        witness_max_px=app["witness_max_px"],
    )


_MARKER_ACTIONS = ("grasp", "release", "press", "slide_to", "hover", "keep", "twist")


def _resolved_marker_action(target, index_1based):
    raw = target.get("action") if isinstance(target, dict) else None
    if raw is None or raw == "":
        return "grasp" if index_1based % 2 == 1 else "release"
    return str(raw).strip().lower()


def compact_target(tip, source=None):
    """Build the small wire object the planner accepts: tip plus optional audit."""
    result = {"tip": [float(tip[0]), float(tip[1]), float(tip[2])]}
    if source:
        for key in ("pixel", "tap", "capture"):
            if source.get(key) is not None:
                result[key] = source[key]
        if source.get("action") is not None:
            action = str(source["action"]).strip().lower()
            if action not in _MARKER_ACTIONS:
                raise web.HTTPBadRequest(
                    text="marker action must be one of %s, got %r"
                         % (", ".join(_MARKER_ACTIONS), source["action"]))
            result["action"] = action
        if source.get("yaw_deg") is not None:
            raw_yaw = source["yaw_deg"]
            if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)) or not math.isfinite(float(raw_yaw)):
                raise web.HTTPBadRequest(text="marker 'yaw_deg' must be a finite number")
            result["yaw_deg"] = float(raw_yaw)
        if source.get("yaw_symmetric") is not None:
            if not isinstance(source["yaw_symmetric"], bool):
                raise web.HTTPBadRequest(text="marker 'yaw_symmetric' must be a boolean")
            result["yaw_symmetric"] = source["yaw_symmetric"]
        if source.get("close_width_mm") is not None:
            raw_cw = source["close_width_mm"]
            if isinstance(raw_cw, bool) or not isinstance(raw_cw, (int, float)) or not math.isfinite(float(raw_cw)):
                raise web.HTTPBadRequest(text="marker 'close_width_mm' must be a finite number in mm")
            result["close_width_mm"] = float(raw_cw)
        if source.get("twist_deg") is not None:
            raw_td = source["twist_deg"]
            if isinstance(raw_td, bool) or not isinstance(raw_td, (int, float)) or not math.isfinite(float(raw_td)):
                raise web.HTTPBadRequest(text="marker 'twist_deg' must be a finite number")
            if not (5.0 <= abs(float(raw_td)) <= 1440.0):
                raise web.HTTPBadRequest(text="marker |'twist_deg'| must be in [5, 1440] deg")
            result["twist_deg"] = float(raw_td)
        if source.get("twist_step_deg") is not None:
            raw_ts = source["twist_step_deg"]
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(float(raw_ts)):
                raise web.HTTPBadRequest(text="marker 'twist_step_deg' must be a finite number")
            if not (15.0 <= float(raw_ts) <= 180.0):
                raise web.HTTPBadRequest(text="marker 'twist_step_deg' must be in [15, 180] deg")
            result["twist_step_deg"] = float(raw_ts)
        if source.get("twist_lift_mm") is not None:
            raw_tl = source["twist_lift_mm"]
            if isinstance(raw_tl, bool) or not isinstance(raw_tl, (int, float)) or not math.isfinite(float(raw_tl)):
                raise web.HTTPBadRequest(text="marker 'twist_lift_mm' must be a finite number in mm")
            if not (-20.0 <= float(raw_tl) <= 40.0):
                raise web.HTTPBadRequest(text="marker 'twist_lift_mm' must be in [-20, 40] mm")
            result["twist_lift_mm"] = float(raw_tl)
        if source.get("twist_open_width_mm") is not None:
            raw_ow = source["twist_open_width_mm"]
            if isinstance(raw_ow, bool) or not isinstance(raw_ow, (int, float)) or not math.isfinite(float(raw_ow)):
                raise web.HTTPBadRequest(text="marker 'twist_open_width_mm' must be a finite number in mm")
            if not (10.0 <= float(raw_ow) <= 120.0):
                raise web.HTTPBadRequest(text="marker 'twist_open_width_mm' must be in [10, 120] mm")
            result["twist_open_width_mm"] = float(raw_ow)
        if source.get("twist_rewind_lift_mm") is not None:
            raw_rl = source["twist_rewind_lift_mm"]
            if isinstance(raw_rl, bool) or not isinstance(raw_rl, (int, float)) or not math.isfinite(float(raw_rl)):
                raise web.HTTPBadRequest(text="marker 'twist_rewind_lift_mm' must be a finite number in mm")
            if not (0.0 <= float(raw_rl) <= 80.0):
                raise web.HTTPBadRequest(text="marker 'twist_rewind_lift_mm' must be in [0, 80] mm")
            result["twist_rewind_lift_mm"] = float(raw_rl)
        if source.get("twist_probe_lift_mm") is not None:
            raw_pl = source["twist_probe_lift_mm"]
            if isinstance(raw_pl, bool) or not isinstance(raw_pl, (int, float)) or not math.isfinite(float(raw_pl)):
                raise web.HTTPBadRequest(text="marker 'twist_probe_lift_mm' must be a finite number in mm")
            if not (0.0 <= float(raw_pl) <= 35.0):
                raise web.HTTPBadRequest(text="marker 'twist_probe_lift_mm' must be in [0, 35] mm")
            result["twist_probe_lift_mm"] = float(raw_pl)
        if source.get("twist_release") is not None:
            if not isinstance(source["twist_release"], bool):
                raise web.HTTPBadRequest(text="marker 'twist_release' must be a boolean")
            result["twist_release"] = source["twist_release"]
        if source.get("hold_s") is not None:
            raw_hs = source["hold_s"]
            if isinstance(raw_hs, bool) or not isinstance(raw_hs, (int, float)) or not math.isfinite(float(raw_hs)):
                raise web.HTTPBadRequest(text="marker 'hold_s' must be a finite number")
            if not (0.0 <= float(raw_hs) <= 300.0):
                raise web.HTTPBadRequest(text="marker 'hold_s' must be in [0, 300] s")
            result["hold_s"] = float(raw_hs)
        if source.get("approach_m") is not None:
            raw_am = source["approach_m"]
            if isinstance(raw_am, bool) or not isinstance(raw_am, (int, float)) or not math.isfinite(float(raw_am)):
                raise web.HTTPBadRequest(text="marker 'approach_m' must be a finite number")
            if not (0.0 <= float(raw_am) <= 0.30):
                raise web.HTTPBadRequest(text="marker 'approach_m' must be in [0, 0.30] m")
            result["approach_m"] = float(raw_am)
        if source.get("approach_dir") is not None:
            ad = str(source["approach_dir"]).strip().lower()
            if ad not in ("auto", "horizontal", "side", "top", "vertical"):
                raise web.HTTPBadRequest(text="marker 'approach_dir' must be auto, horizontal, side, top, or vertical")
            result["approach_dir"] = ad
        if source.get("wrist_roll_rad") is not None:
            raw_wr = source["wrist_roll_rad"]
            if isinstance(raw_wr, bool) or not isinstance(raw_wr, (int, float)) or not math.isfinite(float(raw_wr)):
                raise web.HTTPBadRequest(text="marker 'wrist_roll_rad' must be a finite number")
            if not (-3.15 <= float(raw_wr) <= 3.15):
                raise web.HTTPBadRequest(text="marker 'wrist_roll_rad' must be in [-3.15, 3.15] rad")
            result["wrist_roll_rad"] = float(raw_wr)
        if source.get("pitch_down_deg") is not None:
            raw_pd = source["pitch_down_deg"]
            if isinstance(raw_pd, bool) or not isinstance(raw_pd, (int, float)) or not math.isfinite(float(raw_pd)):
                raise web.HTTPBadRequest(text="marker 'pitch_down_deg' must be a finite number")
            if not (-45.0 <= float(raw_pd) <= 60.0):
                raise web.HTTPBadRequest(text="marker 'pitch_down_deg' must be in [-45, 60] deg")
            result["pitch_down_deg"] = float(raw_pd)
        # Via points are validated tip triples by handle_sequence before this
        # runs; they ride to the planner on the marker they belong to.
        if source.get("via") is not None:
            result["via"] = [[float(point[0]), float(point[1]), float(point[2])]
                             for point in source["via"]]
    return result


def target_tip(target, index):
    """Validate one compact target and return its tip as floats."""
    tip = target.get("tip") if isinstance(target, dict) else None
    if not isinstance(tip, list) or len(tip) != 3:
        raise web.HTTPBadRequest(text="target %d has no [x, y, z] tip" % index)
    try:
        point = [float(value) for value in tip]
    except (TypeError, ValueError) as error:
        raise web.HTTPBadRequest(
            text="target %d has a non-numeric tip" % index) from error
    if not all(math.isfinite(value) for value in point):
        raise web.HTTPBadRequest(text="target %d has a non-finite tip" % index)
    return point


async def capture_pose(app):
    """`GET /pose` twice, 120 ms apart, so a moving arm is caught at upload time.

    A calibration click is only useful if the arm was still when the shutter
    opened. The two reads cannot prove that, but they do catch the common case
    -- the arm still settling from the move that put it there.
    """
    status, payload = await planner_call(app, "/pose", {}, timeout=10, method="GET")
    if status != 200:
        return {"error": payload.get("error", "the arm gateway refused /pose")}
    first = payload.get("pose") or {}
    if not isinstance(first.get("q"), list):
        return {"error": "the arm gateway returned no joint angles"}
    await asyncio.sleep(0.12)
    second_status, second_payload = await planner_call(app, "/pose", {}, timeout=10, method="GET")
    second = (second_payload.get("pose") or {}) if second_status == 200 else {}
    record = dict(first)
    if isinstance(second.get("q"), list) and len(second["q"]) == len(first["q"]):
        moved = max(abs(float(a) - float(b)) for a, b in zip(first["q"], second["q"]))
        record["moved_rad"] = moved
        record["settled"] = moved < 0.005
    else:
        record["settled"] = None
    return record


async def planner_call(app, path, body, timeout=120, method="POST", sid=None):
    """Call the arm gateway; returns (status, payload).

    The method matters: `/pose` is a GET on the gateway and a POST gets a 404.
    The capture server used to POST everything, which made the panel report "the
    arm is not reachable" on a gateway that was answering fine.

    With a session id this is also the response tape (§4.2): every gateway
    interaction flows through here, so one hook records them all. The key is
    the sha256 of method|path|canonical-JSON request, the replay lookup key.
    """
    headers = {"X-Rebot-Token": app["planner_token"]} if app["planner_token"] else {}
    url = app["planner"].rstrip("/") + path
    started = time.monotonic()
    try:
        async with app["client"].request(method, url, json=body, headers=headers,
                                         timeout=ClientTimeout(total=timeout)) as answer:
            payload = await answer.json(content_type=None)
            status = answer.status
    except Exception as exc:  # noqa: BLE001 - surfaced to the viewer
        logging.warning("planner %s %s failed: %s", method, url, exc)
        status = 502
        payload = {"ok": False,
                   "error": "cannot reach the arm gateway at %s (%s)" % (url, exc),
                   "unreachable": True}
    if sid:
        canonical = json.dumps(body, sort_keys=True, ensure_ascii=False)
        await trace_event(app, sid, "gateway_call", path=path, method=method,
                          request=body, response=payload, status=status,
                          ms=round((time.monotonic() - started) * 1000),
                          key=hashlib.sha256(("%s|%s|%s" % (method, path, canonical))
                                             .encode("utf-8")).hexdigest())
    return status, payload


def _is_vertical_request(app, body) -> bool:
    opts = body.get("options") if isinstance(body, dict) else None
    opts = opts if isinstance(opts, dict) else {}
    axis = str(opts.get("tool_axis") or app["tool_axis"])
    entry = str(opts.get("entry") or ("vertical" if axis == "x+" else "front"))
    return axis == "x+" or entry == "vertical"


async def _auto_orient_grasp_targets(app, planner_targets, raw_targets, sid=""):
    """Auto-align un-oriented grasp markers to the object's narrower side via CV.

    Best-effort: runs only when an active rig and camera are configured, skips
    any marker that already supplies an explicit `yaw_deg`, and never fails a
    plan if the camera or segmentation cannot isolate the object.
    """
    rig = app.get("rig")
    if rig is None or not app.get("camera"):
        return []
    candidates = []
    for idx, (pt, raw) in enumerate(zip(planner_targets, raw_targets), start=1):
        if _resolved_marker_action(raw, idx) == "grasp" and pt.get("yaw_deg") is None:
            candidates.append((idx, pt))
    if not candidates:
        return []

    try:
        import cv2
        calib_path = resolve_calibration(app)
        calibration = calib_mod.load(calib_path)
    except Exception as exc:  # noqa: BLE001
        logging.debug("auto-orient skipped (calibration): %s", exc)
        return []

    try:
        frame = await asyncio.to_thread(_oracle_grab_frame, app)
    except Exception as exc:  # noqa: BLE001
        logging.debug("auto-orient skipped (camera grab): %s", exc)
        return []
    if frame is None:
        return []

    orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])
    st = stream_turn(app, calibration, (orig_w, orig_h))
    if st is not None:
        turns = int(st) % 4
    elif calib_mod.swapped_shape(calibration.image_size, (orig_w, orig_h)):
        turns = 1
    else:
        turns = 0
    if turns == 1:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif turns == 2:
        work_frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif turns == 3:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        work_frame = frame

    work_h, work_w = int(work_frame.shape[0]), int(work_frame.shape[1])
    K_raw = np.asarray(calibration.K, dtype=float)
    dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
    calib_size = calibration.image_size
    K = K_raw
    if calib_size and len(calib_size) >= 2 and (
        work_w != int(calib_size[0]) or work_h != int(calib_size[1])
    ):
        K = calib_mod.scale_K(
            K_raw, (int(calib_size[0]), int(calib_size[1])), (work_w, work_h))
    T_base_cam = np.asarray(rig.T_base_cam, dtype=float)
    plane_z = float(app.get("plane_z", 0.0))

    arm_mask_img = None
    try:
        p_status, p_body = await planner_call(app, "/pose", {}, timeout=3, method="GET", sid=sid)
        if p_status == 200 and isinstance((p_body.get("pose") or {}).get("q"), list):
            arm_mask_img = witness.arm_mask((work_w, work_h), rig, p_body["pose"]["q"][:6], K, dist)
    except Exception:  # noqa: BLE001
        pass

    wit = app.get("witness")
    bg_img = wit.gray if (wit is not None and getattr(wit, "gray", None) is not None) else None

    applied = []
    for idx, pt in candidates:
        uv = oracle_vision._project_point(pt["tip"], K, dist, T_base_cam)
        if uv is None:
            continue
        u, v = float(uv[0]), float(uv[1])
        if not (0.0 <= u < work_w and 0.0 <= v < work_h):
            continue
        height_m = max(0.0, float(pt["tip"][2]) - plane_z)
        try:
            measured = await asyncio.to_thread(
                oracle_vision.measure_object,
                work_frame, (u, v),
                background=bg_img, arm_mask=arm_mask_img,
                K=K, dist=dist, T_base_cam=T_base_cam,
                plane_z=plane_z, height_m=height_m,
            )
        except Exception as exc:  # noqa: BLE001
            logging.debug("auto-orient marker %d failed: %s", idx, exc)
            continue
        if (measured.get("found") and measured.get("elongated")
                and not measured.get("ambiguous")
                and measured.get("grasp_yaw_deg") is not None):
            yaw = float(measured["grasp_yaw_deg"])
            pt["yaw_deg"] = yaw
            info = {
                "marker": idx,
                "yaw_deg": yaw,
                "minor_axis_yaw_deg": measured.get("minor_axis_yaw_deg"),
                "radial_yaw_deg": measured.get("radial_yaw_deg"),
                "major_length_mm": measured.get("major_length_mm"),
                "minor_width_mm": measured.get("minor_width_mm"),
                "suggested_close_width_mm": measured.get("suggested_close_width_mm"),
                "parallax_corrected": measured.get("parallax_corrected"),
                "method": measured.get("method"),
            }
            applied.append(info)
            logging.info(
                "auto-orient marker %d: major=%.1fmm minor=%.1fmm yaw=%.1f deg (radial=%.1f deg)",
                idx, float(measured.get("major_length_mm") or 0.0),
                float(measured.get("minor_width_mm") or 0.0),
                yaw, float(measured.get("radial_yaw_deg") or 0.0),
            )
    return applied


def _prepare_arm_sequence_body(
    app,
    body: dict,
    *,
    arm_id: str = "b601",
    frame: str = "world",
) -> tuple[dict | None, dict | None]:
    """Validate targets/via/floor for one arm and assemble its planner request dict.

    Returns `(prepared, None)` on success or `(None, error_422_dict)` on floor refusal.
    Raises `web.HTTPBadRequest` on malformed inputs.
    """
    targets = body.get("targets")
    if not isinstance(targets, list) or not targets:
        raise web.HTTPBadRequest(text="'targets' must be a non-empty list")
    if len(targets) > 20:
        raise web.HTTPBadRequest(text="a marker sequence is limited to 20 targets")
    if body.get("hover_m") is not None:
        raise web.HTTPBadRequest(text="hover_m is deprecated; send tip points")

    is_b601 = (arm_id == "b601" or not arm_id)
    if is_b601:
        min_z = app["vertical_min_z"] if _is_vertical_request(app, body) else app["min_z"]
    else:
        raw_opt_min = (body.get("options") or {}).get("min_z") if isinstance(body.get("options"), dict) else None
        min_z = float(raw_opt_min) if raw_opt_min is not None else (float(app["plane_z"]) + 0.005)

    tips = [target_tip(target, index) for index, target in enumerate(targets, start=1)]
    tap_heights = [tip[2] - float(app["plane_z"]) for tip in tips]
    for index, tip in enumerate(tips, start=1):
        if tip[2] < min_z - 1e-9:
            return None, {
                "ok": False, "stage": "target", "arm": arm_id or "b601",
                "error": "marker %d: tip z %.3f m is below the minimum %.3f m"
                         % (index, tip[2], min_z),
            }
    # Via points: the same tip-space contract and the same height floor as the
    # markers they belong to. The planner re-checks reach and IK before motion.
    for index, target in enumerate(targets, start=1):
        via = target.get("via") if isinstance(target, dict) else None
        if via is None:
            continue
        if not isinstance(via, list) or len(via) > 5:
            raise web.HTTPBadRequest(
                text="marker %d: 'via' must be a list of at most 5 [x, y, z] tip points"
                     % index)
        for via_index, via_point in enumerate(via, start=1):
            if not isinstance(via_point, list) or len(via_point) != 3:
                raise web.HTTPBadRequest(
                    text="marker %d via %d has no [x, y, z] tip" % (index, via_index))
            try:
                point = [float(value) for value in via_point]
            except (TypeError, ValueError) as error:
                raise web.HTTPBadRequest(
                    text="marker %d via %d has a non-numeric tip"
                         % (index, via_index)) from error
            if not all(math.isfinite(value) for value in point):
                raise web.HTTPBadRequest(
                    text="marker %d via %d has a non-finite tip" % (index, via_index))
            if point[2] < min_z - 1e-9:
                return None, {
                    "ok": False, "stage": "target", "arm": arm_id or "b601",
                    "error": "marker %d via %d: tip z %.3f m is below the minimum %.3f m"
                             % (index, via_index, point[2], min_z),
                }

    plan_options = {
        "tool_axis": app["tool_axis"],
        "yaw": float(body.get("yaw", app["yaw"])),
        "min_z": min_z,
    }
    plan_options.update(body.get("options") or {})
    plan_options["min_z"] = min_z
    planner_targets = [compact_target(tip, target)
                       for tip, target in zip(tips, targets)]

    # Automatic transit clearance arch for horizontal tabletop pick-and-place
    # (Issue #12 #3): when moving low over the table in horizontal entry and an
    # even (place) target did not supply explicit `via` points (including
    # `via: []` or `transit_lift_m: 0` to opt out), insert elevated via points.
    raw_lift = body.get("transit_lift_m")
    if raw_lift is None:
        raw_lift = (body.get("options") or {}).get("transit_lift_m")
    default_lift = 0.16 if is_b601 else 0.11
    lift_z = default_lift if raw_lift is None else float(raw_lift)
    plan_options.pop("transit_lift_m", None)
    if (is_b601 and not _is_vertical_request(app, body) and lift_z > 0.0 and len(planner_targets) >= 2):
        for idx in range(1, len(planner_targets)):
            raw_tgt = targets[idx] if isinstance(targets[idx], dict) else {}
            if "via" in raw_tgt:
                continue
            prev_act = _resolved_marker_action(targets[idx - 1], idx)
            curr_act = _resolved_marker_action(targets[idx], idx + 1)
            if prev_act != "grasp" or curr_act != "release":
                continue
            prev_tip = planner_targets[idx - 1]["tip"]
            curr_tip = planner_targets[idx]["tip"]
            top_z = max(float(prev_tip[2]), float(curr_tip[2]))
            horiz = math.hypot(float(curr_tip[0]) - float(prev_tip[0]),
                               float(curr_tip[1]) - float(prev_tip[1]))
            if top_z < 0.14 and horiz > 0.03:
                arch_z = round(min(0.22, max(lift_z, top_z + 0.10)), 4)
                planner_targets[idx]["via"] = [
                    [float(prev_tip[0]), float(prev_tip[1]), arch_z],
                    [float(curr_tip[0]), float(curr_tip[1]), arch_z],
                ]

    gripper = str(body.get("gripper") or "alternate")
    plan_req = {
        "targets": planner_targets,
        "tip_offset_m": float(app["tip_m"]),
        "gripper": gripper,
        "options": plan_options,
    }
    if body.get("start_delay_s") is not None:
        raw_sd = body["start_delay_s"]
        if isinstance(raw_sd, bool) or not isinstance(raw_sd, (int, float)) or not math.isfinite(float(raw_sd)):
            raise web.HTTPBadRequest(text="'start_delay_s' must be a finite number")
        if not (0.0 <= float(raw_sd) <= 120.0):
            raise web.HTTPBadRequest(text="'start_delay_s' must be in [0, 120] s")
        plan_req["start_delay_s"] = float(raw_sd)
    if not is_b601:
        plan_req["arm"] = arm_id
        plan_req["frame"] = str(body.get("frame") or frame)
    elif body.get("arm"):
        plan_req["arm"] = arm_id

    return {
        "plan_req": plan_req,
        "planner_targets": planner_targets,
        "raw_targets": targets,
        "tips": tips,
        "tap_heights": tap_heights,
        "plan_options": plan_options,
    }, None


async def handle_sequence(request: web.Request) -> web.Response:
    """Plan one pass through the compact tip targets the phone/live UI collected.

    Targets are `{"tip": [x, y, z], "pixel": [u, v]}` in the shared world frame
    (B601 base frame). Supply optional `arm` ("b601" | "so101") to target a
    specific arm.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    arm_id = str(body.get("arm") or "").strip() or "b601"
    prepared, err_422 = _prepare_arm_sequence_body(
        app, body, arm_id=arm_id, frame=str(body.get("frame") or "world")
    )
    if err_422 is not None:
        return web.json_response(err_422, status=422)

    planner_targets = prepared["planner_targets"]
    targets = prepared["raw_targets"]
    tips = prepared["tips"]
    tap_heights = prepared["tap_heights"]
    plan_options = prepared["plan_options"]
    plan_req = prepared["plan_req"]

    sid = request.headers.get("X-Rebot-Session", "")
    auto_oriented = []
    if arm_id == "b601" and body.get("auto_orient", True) is not False and _is_vertical_request(app, body):
        auto_oriented = await _auto_orient_grasp_targets(app, planner_targets, targets, sid=sid)
    status, payload = await planner_call(app, "/plan", plan_req, timeout=300, sid=sid)
    # plan_id <-> session: the page's sequence_result and the server's tape
    # meet on this id, so a failed plan is replayable from either side.
    await trace_event(app, sid, "plan", plan_id=payload.get("id"), arm=arm_id,
                      targets=planner_targets, summary=payload.get("summary"),
                      execute=bool(app["execute"] and payload.get("execute", True)),
                      status=status, ok=status == 200,
                      error=payload.get("error") if status != 200 else None)
    if status != 200:
        err_body = {"ok": False, "stage": "plan", "arm": arm_id,
                    "error": payload.get("error", "sequence plan failed")}
        if isinstance(payload.get("advice"), dict):
            err_body["advice"] = payload["advice"]
        return web.json_response(err_body, status=status)

    logging.info("sequence plan %s (arm=%s): %s markers at [%s] mm tap height",
                 payload.get("id"), arm_id, (payload.get("summary") or {}).get("markers"),
                 ", ".join("%.0f" % (height * 1000) for height in tap_heights))
    # §7.4: targets in unvalidated accuracy cells get a WARNING in the plan
    # summary -- visible to the agent and the panel. The hard refusals (reach
    # band, min_z, IK) stay where they are; a missing or broken map degrades to
    # no warning, never to a failed plan (§8.4).
    if arm_id == "b601":
        try:
            map_doc = await asyncio.to_thread(_accuracy_map, app)
            warnings = identify_mod.accuracy_warnings(map_doc, tips)
        except Exception as exc:  # noqa: BLE001
            logging.warning("accuracy map read failed: %s", exc)
            warnings = []
        if warnings and isinstance(payload.get("summary"), dict):
            existing = payload["summary"].get("warnings")
            payload["summary"]["warnings"] = (list(existing) if isinstance(existing, list)
                                              else []) + warnings
    resp = {
        "ok": True,
        "arm": arm_id,
        "plan": payload,
        # Both gates must agree: the host's --execute and the gateway's.
        "execute": bool(app["execute"] and payload.get("execute", True)),
    }
    if auto_oriented:
        resp["auto_orient"] = auto_oriented
    if payload.get("id"):
        _remember_plan(app, str(payload["id"]), planner_targets, plan_options, arm_id=arm_id)
    return web.json_response(resp)


async def handle_sequence_group(request: web.Request) -> web.Response:
    """Plan a coordinated multi-arm motion group with inter-arm collision sweep."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    arms_in = body.get("arms")
    if not isinstance(arms_in, dict) or len(arms_in) < 2:
        raise web.HTTPBadRequest(text="'arms' must be an object with at least two arms (e.g. b601 and so101)")
    sync_mode = str(body.get("sync") or "simultaneous").strip().lower()
    if sync_mode not in ("simultaneous", "rendezvous"):
        raise web.HTTPBadRequest(text="'sync' must be 'simultaneous' or 'rendezvous'")
    frame = str(body.get("frame") or "world").strip().lower()
    if frame not in ("world", "arm"):
        raise web.HTTPBadRequest(text="'frame' must be 'world' or 'arm'")

    raw_clearance = body.get("min_clearance_m", 0.015)
    try:
        min_clearance_m = float(raw_clearance)
    except (TypeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="'min_clearance_m' must be a number") from exc
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise web.HTTPBadRequest(text="'min_clearance_m' must be non-negative and finite")

    sid = request.headers.get("X-Rebot-Session", "")
    planner_arms = {}
    prepared_by_arm = {}
    for arm_id, arm_body in arms_in.items():
        if not isinstance(arm_body, dict):
            raise web.HTTPBadRequest(text="arms.%s must be a JSON object" % arm_id)
        prepared, err_422 = _prepare_arm_sequence_body(
            app, arm_body, arm_id=str(arm_id), frame=frame
        )
        if err_422 is not None:
            return web.json_response(err_422, status=422)
        if str(arm_id) == "b601" and arm_body.get("auto_orient", True) is not False and _is_vertical_request(app, arm_body):
            await _auto_orient_grasp_targets(app, prepared["planner_targets"], prepared["raw_targets"], sid=sid)
        planner_arms[str(arm_id)] = prepared["plan_req"]
        prepared_by_arm[str(arm_id)] = prepared

    group_req = {
        "arms": planner_arms,
        "sync": sync_mode,
        "frame": frame,
        "min_clearance_m": min_clearance_m,
    }
    if body.get("align") is not None:
        align_mode = str(body["align"]).strip().lower()
        if align_mode not in ("retime", "pad", "none"):
            raise web.HTTPBadRequest(text="'align' must be 'retime', 'pad', or 'none'")
        group_req["align"] = align_mode
    if isinstance(body.get("base_poses"), dict):
        group_req["base_poses"] = body["base_poses"]

    status, payload = await planner_call(app, "/plan_group", group_req, timeout=300, sid=sid)
    await trace_event(app, sid, "plan_group",
                      group_id=payload.get("group_id"),
                      sync=sync_mode,
                      arms=list(planner_arms.keys()),
                      summaries=payload.get("summaries"),
                      inter_arm=payload.get("inter_arm"),
                      execute=bool(app["execute"] and payload.get("execute", True)),
                      status=status, ok=status == 200,
                      error=payload.get("error") if status != 200 else None)
    if status != 200:
        err_body = {
            "ok": False,
            "stage": "plan_group",
            "error": payload.get("error", "group plan failed"),
        }
        if isinstance(payload.get("inter_arm"), dict):
            err_body["inter_arm"] = payload["inter_arm"]
        if isinstance(payload.get("advice"), dict):
            err_body["advice"] = payload["advice"]
        return web.json_response(err_body, status=status)

    group_id = str(payload.get("group_id") or "")
    if group_id:
        _remember_plan_group(app, group_id, sync_mode, frame, prepared_by_arm, payload)
    return web.json_response({
        "ok": True,
        "group_id": group_id,
        "sync": payload.get("sync", sync_mode),
        "plans": payload.get("plans") or {},
        "summaries": payload.get("summaries") or {},
        "inter_arm": payload.get("inter_arm"),
        "rendezvous_id": payload.get("rendezvous_id"),
        "execute": bool(app["execute"] and payload.get("execute", True)),
    })


def _video_duration_s(path: Path) -> float:
    import cv2  # noqa: PLC0415
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0.0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps > 0 and frames > 0:
            return float(frames) / float(fps)
    finally:
        cap.release()
    return 0.0


def _start_group_recorders(app) -> tuple[list[tuple[str, object]], float | None]:
    """Enable MediaMTX fMP4 recording for all configured RTSP cameras (Cam 1 + Cam 2)."""
    api = app.get("mediamtx_api")
    rec_dir = app.get("recordings")
    if not api or rec_dir is None:
        return [], None
    recorders: list[tuple[str, object]] = []
    seen: set[str] = set()
    for cam_key in ("camera", "camera2"):
        cam_url = app.get(cam_key) or ""
        path_name = mediamtx.path_from_camera(cam_url) if cam_url else None
        if not path_name or path_name in seen:
            continue
        seen.add(path_name)
        rec = mediamtx.Recorder(api, path=path_name, recordings=rec_dir)
        try:
            rec.enable()
            recorders.append((path_name, rec))
        except Exception as exc:  # noqa: BLE001
            logging.warning("group recording enable failed for %s: %s", path_name, exc)
    return recorders, (time.time() if recorders else None)


def _stop_and_ingest_group_recorders(app, group_id: str, recorders: list[tuple[str, object]],
                                     record_wall: float | None) -> dict:
    """Disable MediaMTX recorders and ingest both cameras' fMP4 segments into Postgres."""
    if not recorders:
        return {}
    for path_name, rec in recorders:
        try:
            rec.disable()
        except Exception as exc:  # noqa: BLE001
            logging.warning("group recording disable failed for %s: %s", path_name, exc)
    time.sleep(0.6)
    pg_store = app.get("pg_store")
    workspace = app.get("pg_workspace", "default")
    summary: dict = {}
    for path_name, rec in recorders:
        try:
            segs = rec.segments(since=record_wall) if record_wall else []
        except Exception as exc:  # noqa: BLE001
            summary[path_name] = {"error": str(exc)}
            continue
        if not segs:
            summary[path_name] = {"segments": 0}
            continue
        if pg_store is not None:
            blobs: list[bytes] = []
            durations: list[float] = []
            paths: list[Path] = []
            for seg in segs:
                p = Path(seg.path)
                blobs.append(p.read_bytes())
                dur = _video_duration_s(p)
                durations.append(dur if dur > 0 else 10.0)
                paths.append(p)
            ep_id = f"group-{group_id}-{path_name}"
            try:
                res = pg_store.ingest_episode_segments(
                    ep_id, workspace, "dual", blobs, durations, codec="mp4"
                )
                for p in paths:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                summary[path_name] = {
                    "episode_id": ep_id,
                    "segments": len(blobs),
                    "duration_s": round(sum(durations), 2),
                    "pg": res,
                }
            except Exception as exc:  # noqa: BLE001
                logging.warning("group recording PG ingest failed for %s: %s", path_name, exc)
                summary[path_name] = {"error": str(exc), "segments": len(blobs)}
        else:
            summary[path_name] = {"segments": len(segs), "files": [str(s.path) for s in segs]}
    return summary


async def handle_execute_group(request: web.Request) -> web.Response:
    """Execute a planned multi-arm group via `planner_server` `/execute_group`."""
    app = request.app
    if not app["execute"]:
        raise web.HTTPForbidden(text="execution is disabled on this host (REBOT_EXECUTE=1 to allow it)")
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    group_id = str(body.get("group_id") or "").strip()
    if not group_id:
        raise web.HTTPBadRequest(text="'group_id' is required")

    sid = request.headers.get("X-Rebot-Session", "")
    recorders, record_wall = await asyncio.to_thread(_start_group_recorders, app)
    recordings: dict = {}
    try:
        status, payload = await planner_call(app, "/execute_group", body, timeout=360, sid=sid)
    finally:
        if recorders:
            recordings = await asyncio.to_thread(
                _stop_and_ingest_group_recorders, app, group_id, recorders, record_wall
            )
    executed_ok = bool(status == 200 and payload.get("ok") and payload.get("executed"))
    effect = oracle_vision.summarize_effect(None)
    if isinstance(payload, dict):
        payload = dict(payload)
        payload.setdefault("effect", effect)
        if recordings:
            payload["recordings"] = recordings
    await trace_event(app, sid, "execute_group",
                      group_id=group_id,
                      sync=payload.get("sync") if isinstance(payload, dict) else None,
                      status=status,
                      ok=bool(payload.get("ok")) if isinstance(payload, dict) else False,
                      executed=executed_ok,
                      rendezvous_states=payload.get("rendezvous_states") if isinstance(payload, dict) else None,
                      recordings=recordings or None,
                      error=payload.get("error") if isinstance(payload, dict) else None)
    _remember_execution(
        app, group_id,
        ok=bool(status == 200 and isinstance(payload, dict) and payload.get("ok")),
        executed=executed_ok,
        effect=effect,
    )
    return web.json_response(payload, status=status)


async def handle_check_inter_arm(request: web.Request) -> web.Response:
    """Proxy exact B601 <-> SO-101 clearance check to planner_server."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await planner_call(app, "/check_inter_arm", body, timeout=30, sid=sid)
    return web.json_response(payload, status=status)


async def handle_plan(request: web.Request) -> web.Response:
    """A tap became a capture; turn it into a target and a trajectory.

    The pixel work runs in `locate_target.py` (same image, same code the CLI
    uses); the kinematics run in the arm gateway. Neither is reimplemented here.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    capture_id = str(body.get("capture") or "")
    if not CAPTURE_ID.match(capture_id):
        raise web.HTTPBadRequest(text="'capture' must be a capture id")
    directory = app["captures"] / capture_id
    if not (directory / "frame.jpg").is_file():
        if app.get("pg_store") is not None:
            def _materialize_for_plan():
                frame_path = materialize_capture_frame(app, capture_id)
                if frame_path is None:
                    return False
                meta_path = directory / "meta.json"
                if not meta_path.is_file():
                    meta_doc = app["pg_store"].read_capture_meta(capture_id) or {}
                    meta_path.write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")
                return True
            if not await asyncio.to_thread(_materialize_for_plan):
                raise web.HTTPNotFound(text="no frame for %s" % capture_id)
        else:
            raise web.HTTPNotFound(text="no frame for %s" % capture_id)

    calibration_path = resolve_calibration(app, body.get("calib"))
    try:
        options = locate_options(app, body)
    except locator.LocateError as error:
        return web.json_response({"ok": False, "stage": "locate", "capture": capture_id,
                                  "error": str(error)}, status=422)
    options.annotate = str(directory / "annotated.jpg")

    # locate_target.py is CPU work (aruco + PnP): keep it off the event loop.
    try:
        target = await asyncio.to_thread(locator.locate_capture, directory, calibration_path,
                                         options)
    except locator.LocateError as error:
        logging.info("locate %s: %s", capture_id, error)
        return web.json_response({"ok": False, "stage": "locate", "capture": capture_id,
                                  "error": str(error),
                                  "preview": "/captures/%s/annotated.jpg" % capture_id},
                                 status=422)
    except Exception as error:  # noqa: BLE001 - a bad calibration must not kill the server
        logging.exception("locate %s crashed", capture_id)
        return web.json_response({"ok": False, "stage": "locate", "capture": capture_id,
                                  "error": "%s: %s" % (type(error).__name__, error)}, status=500)
    target.pop("_out", None)
    calibration = calib_mod.load(calibration_path,
                                 image_size=tuple(target.get("image_size") or (0, 0)))

    is_vertical = _is_vertical_request(app, body)
    default_hover = app["vertical_hover_m"] if is_vertical else app["hover_m"]
    min_z = app["vertical_min_z"] if is_vertical else app["min_z"]
    tap_height = float(body.get("hover_m", default_hover))
    if tap_height < 0:
        raise web.HTTPBadRequest(text="hover_m must be >= 0")
    tap = target.get("tap") or {}
    try:
        tip, _distance, _grazing = extrinsics.ray_plane(
            calibration.K, calibration.dist, np.asarray(target["T_base_cam"], dtype=float),
            tap["u"], tap["v"], float(app["plane_z"]) + tap_height)
    except (KeyError, TypeError, ValueError, extrinsics.ExtrinsicsError) as error:
        return web.json_response({
            "ok": False, "stage": "target", "capture": capture_id,
            "error": "cannot intersect the raised plane: %s" % error,
            "target": target,
        }, status=422)
    tip = [float(value) for value in tip]
    if tip[2] < min_z - 1e-9:
        return web.json_response({
            "ok": False, "stage": "target", "capture": capture_id,
            "error": "tip z %.3f m is below the minimum %.3f m"
                     % (tip[2], min_z),
            "target": target,
        }, status=422)

    plan_options = {
        "tool_axis": app["tool_axis"],
        "yaw": float(body.get("yaw", app["yaw"])),
        "min_z": min_z,
    }
    plan_options.update(body.get("options") or {})
    plan_options["min_z"] = min_z

    status, payload = await planner_call(app, "/plan", {
        "targets": [compact_target(tip, {"pixel": target.get("pixel"),
                                         "tap": tap, "capture": capture_id})],
        "tip_offset_m": float(app["tip_m"]),
        "gripper": "none",
        "options": plan_options,
    })
    if status != 200:
        # Return the target as well: the camera pose in it is still valid, and
        # the phone's reach overlay anchors on it even when the arm cannot go
        # there. A tap that fails is still a solved frame.
        return web.json_response({"ok": False, "stage": "plan", "capture": capture_id,
                                  "error": payload.get("error", "plan failed"),
                                  "target": target}, status=status)

    logging.info("plan %s from tap at (%s, %s) at %.0f mm: tip [%.3f %.3f %.3f]",
                 payload.get("id"), tap.get("u"), tap.get("v"), tap_height * 1000,
                 tip[0], tip[1], tip[2])
    return web.json_response({
        "ok": True,
        "capture": capture_id,
        "target": target,
        "preview": "/captures/%s/annotated.jpg" % capture_id,
        "plan": payload,
        # Both gates must agree, exactly as /sequence: the host's --execute AND
        # the gateway's. Offering execute on the host flag alone advertises a
        # move the gateway will refuse.
        "execute": bool(app["execute"] and payload.get("execute", True)),
    })


def _agent_text(value):
    """A message field as text: some servers send content parts, not a string."""
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value if isinstance(part, dict))
    return str(value or "")


def _agent_reasoning(message):
    """The chain of thought under any of the names OpenAI-compatible servers use."""
    return _agent_text(message.get("reasoning_content") or message.get("reasoning")
                       or message.get("thinking") or "")


def _agent_tool_calls(raw):
    """Normalize tool calls to the shape the page already assembles."""
    calls = []
    for index, call in enumerate(raw or []):
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments or {}, ensure_ascii=False)
        calls.append({
            "id": call.get("id") or "",
            "type": call.get("type") or "function",
            "function": {
                "name": str(function.get("name") or ""),
                "arguments": arguments,
            },
        })
    return calls


def _agent_message(data):
    """The assistant message and usage from a non-streamed completion."""
    choices = data.get("choices") or [{}]
    message = (choices[0] or {}).get("message") or {}
    return {
        "role": "assistant",
        "content": _agent_text(message.get("content")),
        "tool_calls": _agent_tool_calls(message.get("tool_calls") or []),
        "reasoning": _agent_reasoning(message),
    }, data.get("usage") or {}


def _parse_json_lenient(raw):
    """Parse a JSON object from a tool call, tolerating common quantized quirks.

    Handles double-encoded JSON strings ('"{\\"u\\": 400}"') and trailing commas
    before '}' or ']'. Returns (dict, canonical_json_str) or (None, None).
    """
    if raw is None or raw == "":
        return {}, "{}"
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    text = str(raw).strip()
    if not text:
        return {}, "{}"
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(value, str):
            inner = value.strip()
            for inner_cand in (inner, re.sub(r",\s*([}\]])", r"\1", inner)):
                try:
                    value = json.loads(inner_cand)
                    break
                except (TypeError, ValueError):
                    pass
        if isinstance(value, dict):
            return value, json.dumps(value, ensure_ascii=False)
    return None, None


_LEAKED_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_leaked_tool_calls(content, allowed_names):
    """Recover tool calls dumped into plain content when llama.cpp fails to parse them.

    Quantized models occasionally emit slightly malformed <tool_call>{...} tags
    or fenced JSON blocks that bypass the server's parser. Only recovers objects
    whose `name` matches an explicitly declared tool in this request.
    """
    if not content or not allowed_names:
        return [], content
    found = []
    cleaned = content

    def _try_parse_call(blob):
        parsed, _ = _parse_json_lenient(blob)
        if not isinstance(parsed, dict):
            return None
        name = str(parsed.get("name") or "").strip()
        if name.startswith("functions."):
            name = name[len("functions."):]
        if name not in allowed_names:
            return None
        raw_args = parsed.get("arguments")
        if raw_args is None:
            raw_args = parsed.get("parameters") or {}
        args_dict, canonical = _parse_json_lenient(raw_args)
        if args_dict is None:
            return None
        return {
            "id": "recovered_%d" % len(found),
            "type": "function",
            "function": {"name": name, "arguments": canonical},
        }

    # 1. Explicit <tool_call>...</tool_call> (or unclosed <tool_call>{...})
    matches = list(_LEAKED_TOOL_TAG_RE.finditer(cleaned))
    if matches:
        kept = []
        last = 0
        for match in matches:
            call = _try_parse_call(match.group(1))
            if call is not None:
                found.append(call)
                kept.append(cleaned[last:match.start()])
                last = match.end()
        if found:
            kept.append(cleaned[last:])
            return found, "".join(kept).strip()

    # 2. Markdown-fenced ```json {"name": ..., "arguments": ...} ```
    fenced = list(_FENCED_JSON_RE.finditer(cleaned))
    if fenced:
        kept = []
        last = 0
        for match in fenced:
            call = _try_parse_call(match.group(1))
            if call is not None:
                found.append(call)
                kept.append(cleaned[last:match.start()])
                last = match.end()
        if found:
            kept.append(cleaned[last:])
            return found, "".join(kept).strip()

    # 3. Bare JSON object as the entire content (common with Q4 drift)
    stripped = cleaned.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        call = _try_parse_call(stripped)
        if call is not None:
            found.append(call)
            return found, ""

    return [], content


def _detect_repetition_loop(text):
    """Detect degenerate token/phrase repetition loops in streamed reasoning."""
    if len(text) < 600:
        return False
    tail = text[-900:]
    # Check 4+ consecutive repeats of a 20..160 char phrase at the tail.
    for span in range(20, 161):
        if len(tail) < span * 4:
            break
        unit = tail[-span:]
        if not unit.strip():
            continue
        if tail.endswith(unit * 4):
            return True
    # Also check repeated identical non-empty lines in the last 10 lines.
    lines = [line.strip() for line in tail.splitlines() if len(line.strip()) >= 16]
    if len(lines) >= 6:
        recent = lines[-10:]
        last_line = recent[-1]
        if recent.count(last_line) >= 5:
            return True
    return False


def _is_context_overflow_error(status, text):
    """Recognize llama.cpp / OpenAI context-window overflow responses."""
    if status not in (400, 413, 422):
        return False
    low = str(text or "").lower()
    return any(needle in low for needle in (
        "exceeds the available context",
        "context_length_exceeded",
        "context size",
        "maximum context length",
        "n_ctx",
        "prompt is too long",
    ))


def _agent_tool_error(message, finish_reason=""):
    """Why this turn's tool calls must not be executed, or '' when they are sane.

    A cut-off tool call is worse than a failed one: the malformed assistant
    message cannot be sent back on the next turn (the model server rejects it),
    and a complete-looking but truncated argument object can move the arm to the
    wrong pixel. Refuse the turn instead.
    """
    calls = message.get("tool_calls") or []
    if not calls:
        return ""
    if str(finish_reason) == "length":
        return ("the model's tool call was cut off by the token limit; nothing was run. "
                "Raise REBOT_LLM_MAX_TOKENS or ask for one short tool call.")
    for call in calls:
        fn = call.get("function") or {}
        arguments = fn.get("arguments")
        if arguments is None or arguments == "":
            continue
        parsed, canonical = _parse_json_lenient(arguments)
        if parsed is None:
            # Distinguish invalid JSON vs valid non-object JSON.
            try:
                value = json.loads(arguments)
            except (TypeError, ValueError):
                return ("the model produced a tool call whose arguments are not valid JSON "
                        "(%s); nothing was run. Retry, or raise REBOT_LLM_MAX_TOKENS."
                        % str(arguments)[:80])
            if not isinstance(value, dict):
                return ("the model produced a tool call whose arguments are not a JSON object "
                        "(%s); nothing was run." % str(arguments)[:80])
        elif canonical != arguments:
            fn["arguments"] = canonical
    return ""


def _tools_sha256(tools):
    """Pin the tool contract: a replay against a changed page is flagged (§8.3)."""
    if not tools:
        return None
    return hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def _sse(event, data):
    """One Server-Sent Event frame, as bytes."""
    return ("event: %s\ndata: %s\n\n"
            % (event, json.dumps(data, ensure_ascii=False))).encode("utf-8")


def _merge_tool_delta(calls, parts):
    """Accumulate streamed tool-call fragments by index.

    OpenAI sends `function.arguments` in pieces; a tool must not run until the
    stream has finished and those pieces form valid JSON. Handles servers that
    omit `index` on subsequent tool calls by allocating a new slot on id change.
    """
    for part in parts or []:
        if not isinstance(part, dict):
            continue
        raw_index = part.get("index")
        if raw_index is None:
            part_id = str(part.get("id") or "")
            if part_id and calls:
                matched = next((idx for idx, s in calls.items() if s.get("id") == part_id), None)
                index = matched if matched is not None else (max(calls) + 1)
            else:
                index = max(calls) if calls else 0
        else:
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                index = 0
        slot = calls.setdefault(index, {
            "id": "", "type": "function",
            "function": {"name": "", "arguments": ""},
        })
        if part.get("id"):
            slot["id"] = str(part["id"])
        if part.get("type"):
            slot["type"] = str(part["type"])
        function = part.get("function") or {}
        name = function.get("name")
        if name and not slot["function"]["name"]:
            slot["function"]["name"] = str(name)
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        if arguments:
            slot["function"]["arguments"] += str(arguments)


def _sse_payload(frame):
    """The `data:` payload of one SSE frame, or None for comments/keepalives."""
    lines = []
    for line in frame.split("\n"):
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))
    return "\n".join(lines) if lines else None


async def _relay_sse(request, upstream, on_turn=None, allowed_tools=None):
    """Relay one model turn as normalized SSE events.

    The browser sees `reasoning` and `content` deltas as they arrive, then one
    `done` with the complete assistant message. Tool-call fragments are assembled
    here so the page never parses a half-written argument string.

    `on_turn` (optional) receives the assembled turn -- or the error -- so the
    recorder sees exactly what the page saw. It is awaited after the event is
    sent and guarded: tracing must not change the stream (§8.4).
    """
    async def note(payload):
        if on_turn is None:
            return
        try:
            await on_turn(payload)
        except Exception as exc:  # noqa: BLE001 - the stream outranks the trace
            logging.warning("agent turn trace failed: %s", exc)

    response = web.StreamResponse(status=200, headers={
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })
    try:
        response.enable_compression(False)
    except AttributeError:
        pass
    await response.prepare(request)

    async def send(event, data):
        await response.write(_sse(event, data))

    content_parts = []
    reasoning_parts = []
    reasoning_len = 0
    next_rep_check = 600
    loop_aborted = False
    tool_calls = {}
    finish_reason = ""
    usage = {}
    finished = False
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""

    try:
        async for chunk in upstream.content.iter_any():
            buffer += decoder.decode(chunk)
            buffer = buffer.replace("\r\n", "\n")
            frames = buffer.split("\n\n")
            buffer = frames.pop()
            for frame in frames:
                payload = _sse_payload(frame)
                if payload is None:
                    continue
                if payload.strip() == "[DONE]":
                    finished = True
                    buffer = ""
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if data.get("error"):
                    raise RuntimeError(str(data["error"]))
                if data.get("usage"):
                    usage = data["usage"]
                for choice in data.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or choice.get("message") or {}
                    reasoning = _agent_reasoning(delta)
                    if reasoning:
                        reasoning_parts.append(reasoning)
                        reasoning_len += len(reasoning)
                        await send("reasoning", {"text": reasoning})
                        if reasoning_len >= next_rep_check:
                            next_rep_check = reasoning_len + 200
                            if _detect_repetition_loop("".join(reasoning_parts)):
                                loop_aborted = True
                                break
                    content = _agent_text(delta.get("content"))
                    if content:
                        content_parts.append(content)
                        await send("content", {"text": content})
                    _merge_tool_delta(tool_calls, delta.get("tool_calls"))
                if loop_aborted:
                    break
            if finished or loop_aborted:
                break
        if loop_aborted:
            err = "the model entered a repetition loop while reasoning"
            logging.warning("agent stream aborted: %s (%d reasoning chars)", err, reasoning_len)
            await send("error", {"error": err, "retryable": True,
                                 "reason": "repetition_loop", "finish_reason": finish_reason})
            await note({"error": err})
            return response
        # A stream that closes without its final blank line: parse what is left.
        if buffer.strip():
            payload = _sse_payload(buffer)
            if payload and payload.strip() != "[DONE]":
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    data = None
                if data:
                    if data.get("usage"):
                        usage = data["usage"]
                    for choice in data.get("choices") or []:
                        if not isinstance(choice, dict):
                            continue
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") or choice.get("message") or {}
                        reasoning = _agent_reasoning(delta)
                        if reasoning:
                            reasoning_parts.append(reasoning)
                            await send("reasoning", {"text": reasoning})
                        content = _agent_text(delta.get("content"))
                        if content:
                            content_parts.append(content)
                            await send("content", {"text": content})
                        _merge_tool_delta(tool_calls, delta.get("tool_calls"))

        message = {
            "role": "assistant",
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tool_calls[index] for index in sorted(tool_calls)],
        }
        if not message["tool_calls"] and allowed_tools and finish_reason != "length":
            recovered, stripped = _extract_leaked_tool_calls(message["content"], allowed_tools)
            if recovered:
                logging.info("agent stream: recovered %d leaked tool call(s) from content",
                             len(recovered))
                message["tool_calls"] = recovered
                message["content"] = stripped
        tool_error = _agent_tool_error(message, finish_reason)
        complete = bool((finished or finish_reason) and finish_reason != "length")
        if tool_error:
            reason = "length_in_tool_call" if finish_reason == "length" else "malformed_tool_call"
            await send("error", {"error": tool_error, "retryable": True,
                                 "reason": reason, "finish_reason": finish_reason})
            await note({"error": tool_error})
        elif not message["content"].strip() and not message["tool_calls"]:
            if finish_reason == "length":
                err = ("the model hit its output token limit while reasoning before "
                       "producing a reply or tool call")
                reason = "length_in_reasoning"
            else:
                err = "the model returned neither text nor tool calls"
                reason = "empty_turn"
            await send("error", {"error": err, "retryable": True,
                                 "reason": reason, "finish_reason": finish_reason})
            await note({"error": err})
        else:
            logging.info("agent stream: %d chars, %d tool call(s), %d reasoning chars, "
                         "finish=%s complete=%s usage=%s",
                         len(message["content"]), len(message["tool_calls"]),
                         len(message["reasoning"]), finish_reason or "-", complete, usage)
            await send("done", {"message": message, "finish_reason": finish_reason,
                                "complete": complete, "usage": usage})
            await note({"message": message, "finish_reason": finish_reason,
                        "complete": complete, "usage": usage})
    except asyncio.CancelledError:
        raise
    except (ConnectionResetError, ConnectionAbortedError):
        # The page went away; the upstream is closed by the caller's context.
        pass
    except Exception as exc:  # noqa: BLE001 - a stream may fail after headers
        logging.warning("agent stream failed: %s", exc)
        try:
            await send("error", {"error": str(exc)})
        except (ConnectionResetError, ConnectionAbortedError):
            pass
        await note({"error": str(exc)})
    finally:
        try:
            await response.write_eof()
        except (ConnectionResetError, ConnectionAbortedError):
            pass
    return response


async def handle_agent(request: web.Request) -> web.StreamResponse:
    """One model turn for the page's chat sidebar.

    The page owns the conversation and the tool loop, because every tool either
    touches the page (markers, a fresh frame) or a route this server already has
    (`/sequence`, `/execute`). What lives here is the transport and its
    configuration: the endpoint, the model name and any key stay on the host, so
    the browser never holds them and no page setting can change them.

    `stream: true` asks for SSE. The upstream deltas are normalized here into
    `reasoning`, `content`, `done` and `error` events, so the page never has to
    know which provider produced them or how its tool-call deltas are shaped.
    """
    app = request.app
    if not app["llm_url"]:
        return web.json_response({
            "ok": False,
            "error": "the agent is not configured: set REBOT_LLM_URL (and REBOT_LLM_MODEL)",
        }, status=503)
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise web.HTTPBadRequest(text="'messages' must be a non-empty list")
    if len(messages) > AGENT_MAX_MESSAGES:
        raise web.HTTPBadRequest(
            text="a chat turn is limited to %d messages; drop the old frames"
                 % AGENT_MAX_MESSAGES)
    tools = body.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise web.HTTPBadRequest(text="'tools' must be a list of tool schemas")
    allowed_tools = {
        str((t.get("function") or {}).get("name") or "").strip()
        for t in (tools or []) if isinstance(t, dict)
    } - {""}

    # The sidebar names its session on every turn; without the header the turn
    # still runs, untraced. The full upstream messages array is stored per turn
    # so the log is immune to the page's context compaction (§4.2).
    sid = request.headers.get("X-Rebot-Session", "")
    tools_sha = _tools_sha256(tools)
    if tools and tools_sha:
        app["tool_schemas_sha256"] = tools_sha

    async def on_turn(payload):
        if "error" in payload:
            await trace_event(app, sid, "stream_error", error=payload["error"])
            return
        await trace_event(app, sid, "model_turn",
                          messages=messages,
                          message=payload.get("message"),
                          finish_reason=payload.get("finish_reason", ""),
                          complete=payload.get("complete"),
                          usage=payload.get("usage") or {},
                          stream=bool(body.get("stream")),
                          config={"model": app["llm_model"],
                                  "temperature": app["llm_temperature"],
                                  "max_tokens": effective_max_tokens,
                                  "tools_sha256": tools_sha})

    stream = bool(body.get("stream"))
    effective_max_tokens = app["llm_max_tokens"]
    if body.get("max_tokens_bump") and effective_max_tokens > 0:
        bumped = min(max(effective_max_tokens * 2, 2048), 4096)
        ctx_limit = int((app.get("llm_context") or {}).get("tokens") or 0)
        if ctx_limit > 1024:
            bumped = min(bumped, max(effective_max_tokens, ctx_limit // 4))
        effective_max_tokens = bumped
    payload = {
        "model": app["llm_model"],
        "messages": messages,
        "stream": stream,
        "temperature": app["llm_temperature"],
    }
    if stream and not app.get("llm_stream_options_unsupported"):
        payload["stream_options"] = {"include_usage": True}
    if effective_max_tokens > 0:
        payload["max_tokens"] = effective_max_tokens
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    thinking_pref = app.get("llm_thinking")
    if body.get("disable_thinking"):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_pref is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking_pref)}
    headers = {
        "Content-Type": "application/json",
        **vlm_boundary.SAFE_UPSTREAM_HEADERS,
    }
    if stream:
        headers["Accept"] = "text/event-stream"
    if app["llm_token"]:
        headers["Authorization"] = "Bearer " + app["llm_token"]

    # Pre-flight black-frame & image magic check on embedded image attachments.
    frame_findings = vlm_boundary.inspect_messages_for_black_frames(messages)
    if frame_findings:
        logging.warning("agent: %d suspicious/black image frame(s) attached: %s",
                        len(frame_findings), frame_findings[:3])
        await trace_event(app, sid, "black_frame_warning", findings=frame_findings[:5])

    # Bounded backoff on retryable upstream statuses (429/502/503/504),
    # honoring Retry-After clamped to 120 s, with redirects disabled.
    backoffs = (0.6, 1.2)
    text = ""
    try:
        for attempt in range(len(backoffs) + 1):
            async with app["client"].post(app["llm_url"], json=payload, headers=headers,
                                          allow_redirects=False,
                                          timeout=ClientTimeout(total=app["llm_timeout"])) as answer:
                if answer.status in vlm_boundary.RETRYABLE_HTTP_STATUSES and attempt < len(backoffs):
                    delay = vlm_boundary.compute_retry_delay(
                        attempt,
                        retry_after_header=answer.headers.get("Retry-After"),
                        base_delays=backoffs,
                    )
                    logging.info("agent %s returned %d; retrying in %.1f s",
                                 app["llm_url"], answer.status, delay)
                    await asyncio.sleep(delay)
                    continue
                if answer.status != 200:
                    try:
                        text = await vlm_boundary.read_bounded_aiohttp_text(
                            answer, max_bytes=vlm_boundary.DEFAULT_STRUCTURED_RESPONSE_CAP)
                    except vlm_boundary.VlmBoundaryError:
                        text = ""
                    if (answer.status in (400, 422) and "stream_options" in payload
                            and "stream_options" in text.lower()):
                        app["llm_stream_options_unsupported"] = True
                        payload.pop("stream_options", None)
                        logging.info("agent %s rejected stream_options; retrying without it",
                                     app["llm_url"])
                        continue
                    logging.warning("agent %s answered %d: %s", app["llm_url"],
                                    answer.status, text[:200])
                    error = "the model refused (%d): %s" % (answer.status, text[:300])
                    await trace_event(app, sid, "stream_error", error=error,
                                      status=answer.status)
                    err_body = {"ok": False, "error": error}
                    if _is_context_overflow_error(answer.status, text):
                        err_body["retryable"] = True
                        err_body["reason"] = "context_overflow"
                    return web.json_response(err_body, status=502)
                content_type = answer.headers.get("Content-Type") or ""
                if stream and "text/event-stream" in content_type:
                    return await _relay_sse(request, answer, on_turn=on_turn,
                                            allowed_tools=allowed_tools)
                # A server that ignores `stream`, or the ordinary non-streamed
                # request: read bounded bytes and validate strictly.
                text = await vlm_boundary.read_bounded_aiohttp_text(
                    answer, max_bytes=vlm_boundary.DEFAULT_CHAT_RESPONSE_CAP)
                break
    except Exception as exc:  # noqa: BLE001 - surfaced to the chat
        logging.warning("agent %s failed: %s", app["llm_url"], exc)
        await trace_event(app, sid, "stream_error", error=str(exc))
        return web.json_response({
            "ok": False,
            "error": "cannot reach the model at %s (%s)" % (app["llm_url"], exc),
        }, status=502)

    try:
        data = vlm_boundary.strict_json_loads(
            text, max_bytes=vlm_boundary.DEFAULT_CHAT_RESPONSE_CAP)
    except (json.JSONDecodeError, vlm_boundary.VlmBoundaryError) as exc:
        await trace_event(app, sid, "stream_error",
                          error="the model answered invalid or non-compliant JSON")
        return web.json_response({
            "ok": False,
            "error": "the model answered invalid JSON (%s)" % type(exc).__name__,
        }, status=502)

    message, usage = _agent_message(data)
    finish_reason = (((data.get("choices") or [{}])[0] or {}).get("finish_reason") or "")
    if not message["tool_calls"] and allowed_tools and finish_reason != "length":
        recovered, stripped = _extract_leaked_tool_calls(message["content"], allowed_tools)
        if recovered:
            logging.info("agent: recovered %d leaked tool call(s) from content", len(recovered))
            message["tool_calls"] = recovered
            message["content"] = stripped
    tool_error = _agent_tool_error(message, finish_reason)
    if tool_error:
        reason = "length_in_tool_call" if finish_reason == "length" else "malformed_tool_call"
        await trace_event(app, sid, "stream_error", error=tool_error)
        return web.json_response({"ok": False, "error": tool_error, "retryable": True,
                                  "reason": reason, "finish_reason": finish_reason}, status=502)
    if not message["content"].strip() and not message["tool_calls"]:
        if finish_reason == "length":
            err = ("the model hit its output token limit while reasoning before "
                   "producing a reply or tool call")
            reason = "length_in_reasoning"
        else:
            err = "the model returned neither text nor tool calls"
            reason = "empty_turn"
        await trace_event(app, sid, "stream_error", error=err)
        return web.json_response({
            "ok": False,
            "error": err,
            "retryable": True,
            "reason": reason,
            "finish_reason": finish_reason,
        }, status=502)
    complete = finish_reason != "length"
    logging.info("agent: %d chars, %d tool call(s), %d reasoning chars, finish=%s "
                 "complete=%s usage=%s",
                 len(message["content"]), len(message["tool_calls"]),
                 len(message["reasoning"]), finish_reason or "-", complete, usage)
    await on_turn({"message": message, "finish_reason": finish_reason,
                   "complete": complete, "usage": usage})
    return web.json_response({
        "ok": True,
        "model": data.get("model") or app["llm_model"],
        "message": message,
        "finish_reason": finish_reason,
        "complete": complete,
        "usage": usage,
    })


async def handle_execute(request: web.Request) -> web.Response:
    app = request.app
    if not app["execute"]:
        raise web.HTTPForbidden(text="execution is disabled on this host (REBOT_EXECUTE=1 to allow it)")
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    sid = request.headers.get("X-Rebot-Session", "")
    plan_id = str(body.get("id") or "")

    # Durable execute -> oracle (PG mode with an activity service configured).
    # The graph owns the whole chain: claim the play (at-most-once), run the
    # isolated execute/extract/detect activity, then fold the verdict. Capture
    # no longer schedules live hold grabs, so nothing here races playback.
    workflow_url = app.get("workflow_url")
    store = app.get("pg_store")
    has_custom_grip = (
        body.get("gripper_force_profile") is not None
        or body.get("gripper_max_torque") is not None
        or bool(body.get("probe"))
    )
    if store is not None and workflow_url and CAPTURE_ID.match(plan_id) and not has_custom_grip:
        import sys
        substrate_dir = str(ROOT / "substrate")
        if substrate_dir not in sys.path:
            sys.path.insert(0, substrate_dir)
        import execute_workflow
        # The recording episode is per execution, not per chat session: the
        # fragments must be attachable to this execution regardless of which
        # sidebar conversation triggered it.
        episode = "exec-" + plan_id
        play_timeout_s = int(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900")))
        try:
            receipt = await asyncio.to_thread(
                execute_workflow.start_execute_workflow,
                store, plan_id, plan_id, app.get("arm_id", "b601"), episode,
                workflow_url, app.get("pg_workspace", "default"),
                timeout_s=60,
                play_timeout_s=play_timeout_s,
                poll_s=2, await_s=max(600, play_timeout_s + 120),
                label="execute_oracle")
        except Exception as exc:  # noqa: BLE001 - the workflow is the execution path
            logging.exception("durable execute for %s failed to start", plan_id)
            await trace_event(app, sid, "execute", plan_id=plan_id, status=502,
                              ok=False, error=str(exc))
            return web.json_response({"ok": False, "id": plan_id, "executed": False,
                                      "error": "durable workflow failed to start: %s" % exc},
                                     status=502)
        out = receipt.get("receipt") or {}
        if out.get("pending"):
            return web.json_response({"id": plan_id, **out,
                                      "workflow_status": out.get("workflow_status")
                                      or receipt.get("status")}, status=202)
        executed = bool(out.get("ok"))
        verdict = out.get("verdict")
        error_text = out.get("error")
        gv = (out.get("doc") or {}).get("grasp_verification")
        effect = oracle_vision.summarize_effect(gv)
        await trace_event(app, sid, "execute", plan_id=plan_id, status=200 if executed else 502,
                          ok=executed, executed=bool(out.get("executed")),
                          workflow=out.get("workflow") or receipt.get("instance"),
                          effect=effect,
                          error=None if executed else error_text)
        if verdict:
            await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=verdict,
                              holds=int(out.get("holds") or 0),
                              telemetry=bool((out.get("ledger") or {}).get("telemetry_sha")),
                              source="durable_offline_extract", error=None)
        resp_body = {
            "id": plan_id,
            **out,
            "effect": effect,
            "workflow_status": out.get("workflow_status") or receipt.get("status"),
        }
        if gv is not None:
            resp_body["grasp_verification"] = gv
        _remember_execution(app, plan_id, ok=executed, executed=bool(out.get("executed")),
                            effect=effect, verdict=verdict)
        return web.json_response(resp_body, status=200 if executed else 502)

    # File mode / no activity service: the direct gateway path survives for
    # offline development. There is no live grab any more; the pre/post stills
    # are the only camera evidence, and the oracle doc reports the missing
    # holds rather than guessing them.
    prep = None
    if CAPTURE_ID.match(plan_id):
        prep = await oracle_prepare(app, plan_id)
    status, payload = await planner_call(app, "/execute", body, timeout=360, sid=sid)
    if prep is not None and status == 200 and payload.get("ok") and payload.get("executed"):
        gv = await asyncio.to_thread(_verify_execute_effect, app, prep)
        effect = oracle_vision.summarize_effect(gv)
        payload = dict(payload)
        payload["effect"] = effect
        if gv is not None:
            payload["grasp_verification"] = gv
    elif status == 200 and payload.get("ok") and payload.get("executed"):
        payload = dict(payload)
        payload.setdefault("effect", oracle_vision.summarize_effect(None))
    await trace_event(app, sid, "execute", plan_id=body.get("id"), status=status,
                      ok=payload.get("ok"), executed=payload.get("executed"),
                      effect=payload.get("effect"),
                      error=payload.get("error"))
    thumb_bytes = None
    if prep is not None and prep.get("pre_frame_path"):
        try:
            p_pre = Path(prep["pre_frame_path"])
            if p_pre.is_file():
                thumb_bytes = p_pre.read_bytes()
        except OSError:
            pass
    _remember_execution(
        app, plan_id,
        ok=bool(status == 200 and payload.get("ok")),
        executed=bool(status == 200 and payload.get("ok") and payload.get("executed")),
        effect=payload.get("effect"),
        verdict=None,
        thumbnail_bytes=thumb_bytes,
    )
    if prep is not None:
        if status == 200 and payload.get("ok") and payload.get("executed"):
            task = asyncio.create_task(oracle_finish(app, prep, sid))
            app["oracle_tasks"].add(task)
            task.add_done_callback(app["oracle_tasks"].discard)
    return web.json_response(payload, status=status)


def _first_grasp_release_targets(targets):
    pick = None
    place = None
    for idx, tgt in enumerate(targets or [], start=1):
        act = _resolved_marker_action(tgt, idx)
        if pick is None:
            if act == "grasp":
                pick = tgt
        elif act == "release":
            place = tgt
            break
    return pick, place


def _verify_execute_effect(app, prep):
    """Best-effort post-park visual grasp/place check for file-mode /execute."""
    try:
        import cv2
        oracle_cam = _normalize_cam((prep or {}).get("camera"))
        slot = _cam_slot(app, oracle_cam)
        rig = slot["rig"]
        if rig is None or not slot["camera"]:
            return None
        targets = prep.get("targets") or []
        pick, place = _first_grasp_release_targets(targets)
        if pick is None or not isinstance(pick.get("point"), list) or len(pick["point"]) < 3:
            return None
        pre_path = prep.get("pre_frame_path")
        if not pre_path:
            return None
        pre_raw = cv2.imread(str(pre_path), cv2.IMREAD_COLOR)
        post_raw = _oracle_grab_frame(app, camera_key=oracle_cam)
        if pre_raw is None or post_raw is None:
            return None
        calib_path = _resolve_cam_calibration(app, oracle_cam)
        K, dist, calib_size = calib_mod.load(calib_path)
        T = np.asarray(rig.T_base_cam, dtype=float)
        wps = prep.get("waypoints") or []
        q_park = (np.asarray(wps[0]["q"][:6], dtype=float)
                  if wps and isinstance(wps[0].get("q"), list) and len(wps[0]["q"]) >= 6
                  else np.zeros(6, dtype=float))
        pre_img, turn, pre_scale = oracle_vision.orient_frame(
            pre_raw, q_park, K, dist, T, calib_size)
        post_img, _, _ = oracle_vision.orient_frame(
            post_raw, q_park, K, dist, T, calib_size, hint_turn=turn)
        K_use = K
        if calib_size and len(calib_size) >= 2 and (
            int(pre_img.shape[1]) != int(calib_size[0])
            or int(pre_img.shape[0]) != int(calib_size[1])
        ):
            K_use = calib_mod.scale_K(
                K, (int(calib_size[0]), int(calib_size[1])),
                (int(pre_img.shape[1]), int(pre_img.shape[0])))
        pick_uv = oracle_vision._project_point(pick["point"], K_use, dist, T)
        if pick_uv is None:
            return None
        place_uv = (
            oracle_vision._project_point(place["point"], K_use, dist, T)
            if place is not None and isinstance(place.get("point"), list) and len(place["point"]) >= 3
            else None
        )
        gv = oracle_vision.verify_grasp(
            pre_img, post_img, pick_uv, scale=pre_scale,
            post_q6=q_park, K=K_use, dist=dist, T_base_cam=T,
            place_uv=place_uv)
        gv["source"] = "post_park_live"
        return gv
    except Exception as exc:  # noqa: BLE001 - verification never fails /execute
        logging.warning("live post-park grasp verification failed: %s", exc)
        return None


def _rotate_uv_cw(u, v, width, height, turns):
    """Map pixel (u, v) through `turns` 90-deg clockwise rotations."""
    t = int(turns) % 4
    if t == 1:
        return height - 1.0 - v, u
    if t == 2:
        return width - 1.0 - u, height - 1.0 - v
    if t == 3:
        return v, width - 1.0 - u
    return u, v


async def _prep_vision_cam(app, cam_key, frame_b64=None, turn_raw=None, T_raw=None, q_now=None):
    """Decode/grab one camera frame, orient it into the calibration grid, and
    prepare intrinsics, extrinsics, witness background, and kinematic arm mask.

    Returns a dict or None if no frame is available. Raises ValueError if
    `frame_b64` is supplied but malformed.
    """
    import cv2

    slot = _cam_slot(app, cam_key)
    frame = None
    if isinstance(frame_b64, str) and frame_b64.strip():
        payload_b64 = frame_b64.split(",", 1)[1] if "," in frame_b64 else frame_b64
        try:
            raw_bytes = base64.b64decode(payload_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("invalid frame_b64: %s" % exc) from exc
        if frame is None:
            raise ValueError("invalid frame_b64: could not decode image")
    elif slot["camera"]:
        def _grab_slot():
            eye = camera_mod.open_source(slot["camera"])
            try:
                return eye.read()
            finally:
                eye.close()
        try:
            frame = await asyncio.to_thread(_grab_slot)
        except Exception as exc:  # noqa: BLE001
            logging.warning("vision camera grab (%s) failed: %s", cam_key, exc)
            frame = None

    if frame is None:
        return None

    orig_h, orig_w = int(frame.shape[0]), int(frame.shape[1])

    calibration = None
    rig = slot["rig"]
    caller_T = None
    if isinstance(T_raw, list) and len(T_raw) == 4:
        try:
            cand = np.asarray(T_raw, dtype=float)
            if cand.shape == (4, 4) and np.all(np.isfinite(cand)):
                caller_T = cand
        except Exception:  # noqa: BLE001
            caller_T = None

    if rig is not None or caller_T is not None:
        try:
            calib_path = _resolve_cam_calibration(app, cam_key)
            calibration = calib_mod.load(calib_path)
        except Exception as exc:  # noqa: BLE001
            logging.warning("vision calibration load (%s) failed: %s", cam_key, exc)

    turns = None
    if turn_raw is not None:
        cand = int(turn_raw) % 4
        if calibration is None or calib_mod.swapped_shape(calibration.image_size, (orig_w, orig_h)) == (cand % 2 == 1):
            turns = cand
    if turns is None:
        if calibration is not None:
            st = stream_turn(app, calibration, (orig_w, orig_h), camera_key=cam_key)
            if st is not None:
                turns = int(st) % 4
            elif calib_mod.swapped_shape(calibration.image_size, (orig_w, orig_h)):
                turns = 1
            else:
                turns = 0
        else:
            turns = 0

    work_frame = frame
    if turns == 1:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif turns == 2:
        work_frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif turns == 3:
        work_frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    work_h, work_w = int(work_frame.shape[0]), int(work_frame.shape[1])

    K = dist = T_base_cam = arm_mask_img = bg_img = None
    if (rig is not None or caller_T is not None) and calibration is not None:
        try:
            K_raw = np.asarray(calibration.K, dtype=float)
            dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
            calib_size = calibration.image_size
            K = K_raw
            if calib_size and len(calib_size) >= 2 and (
                work_w != int(calib_size[0]) or work_h != int(calib_size[1])
            ):
                K = calib_mod.scale_K(
                    K_raw, (int(calib_size[0]), int(calib_size[1])), (work_w, work_h))
            T_base_cam = caller_T if caller_T is not None else np.asarray(rig.T_base_cam, dtype=float)
            if q_now is not None and len(q_now) >= 6:
                try:
                    arm_pad = max(10, int(round(26.0 * min(work_w, work_h) / 1080.0)))
                    arm_mask_img = witness.arm_mask(
                        (work_w, work_h), SimpleNamespace(T_base_cam=T_base_cam),
                        q_now[:6], K, dist, padding=arm_pad)
                except Exception:  # noqa: BLE001 - arm mask is best-effort
                    pass
        except Exception as exc:  # noqa: BLE001
            logging.warning("vision calibration prep (%s) failed: %s", cam_key, exc)

    wit = slot["witness"] if caller_T is None else None
    if wit is not None and getattr(wit, "gray", None) is not None:
        bg_img = wit.gray

    return {
        "cam_key": cam_key,
        "work_frame": work_frame,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "work_w": work_w,
        "work_h": work_h,
        "turns": turns,
        "K": K,
        "dist": dist,
        "T_base_cam": T_base_cam,
        "arm_mask": arm_mask_img,
        "bg": bg_img,
    }


async def _fetch_arm_q_best_effort(app, body_q=None, timeout=2.0):
    """Return current 6-joint angles from caller body or planner /pose, or None."""
    if isinstance(body_q, list) and len(body_q) >= 6:
        try:
            vals = [float(v) for v in body_q[:6]]
            if all(math.isfinite(v) for v in vals):
                return vals
        except (TypeError, ValueError):
            pass
    try:
        p_status, p_body = await planner_call(app, "/pose", {}, timeout=timeout, method="GET")
        if p_status == 200 and isinstance((p_body.get("pose") or {}).get("q"), list):
            return [float(v) for v in p_body["pose"]["q"][:6]]
    except Exception:  # noqa: BLE001
        pass
    return None


async def handle_measure_object(request: web.Request) -> web.Response:
    """Classical sub-pixel object geometry around a rough pixel seed (u, v).

    Accepts optional `frame_b64` (raw JPEG/data-URL from the browser video) or
    grabs a fresh frame from the configured camera. Reuses the rig's witness
    background frame and kinematic `arm_mask` so colorless/pale objects work
    without hardcoded HSV ranges and the arm itself is never measured.

    When a second calibrated camera view is available (via `frame2_b64` or the
    other camera's fixed rig + RTSP stream), automatically runs dual-camera 3D
    visual-hull carving to resolve true `object_height_mm`, zero-parallax
    footprint width/length, and `suggested_grasp_height_m`.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc

    try:
        u = float(body.get("u"))
        v = float(body.get("v"))
    except (TypeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="'u' and 'v' must be numeric image pixels") from exc
    if not (math.isfinite(u) and math.isfinite(v)):
        raise web.HTTPBadRequest(text="'u' and 'v' must be finite")

    raw_h = body.get("height_m")
    height_m = float(app.get("hover_m", 0.0)) if raw_h is None else float(raw_h)
    search_radius_px = int(body.get("search_radius_px") or 120)
    cam_key = _normalize_cam(body.get("camera"))
    plane_z = float(app.get("plane_z", 0.0))

    q_now = await _fetch_arm_q_best_effort(app, body.get("q"), timeout=2.5)
    try:
        c1 = await _prep_vision_cam(
            app, cam_key,
            frame_b64=body.get("frame_b64"),
            turn_raw=body.get("turn"),
            T_raw=body.get("T_base_cam"),
            q_now=q_now,
        )
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc

    if c1 is None:
        return web.json_response(
            {"ok": False, "found": False, "camera": cam_key,
             "error": "no camera frame available to measure"},
            status=503)

    turns = c1["turns"]
    su, sv = _rotate_uv_cw(u, v, c1["orig_w"], c1["orig_h"], turns)

    measured = await asyncio.to_thread(
        oracle_vision.measure_object,
        c1["work_frame"],
        (su, sv),
        background=c1["bg"],
        arm_mask=c1["arm_mask"],
        K=c1["K"],
        dist=c1["dist"],
        T_base_cam=c1["T_base_cam"],
        plane_z=plane_z,
        height_m=height_m,
        search_radius_px=search_radius_px,
    )
    measured["camera"] = cam_key

    # Dual-camera 3D height & zero-parallax footprint when the other camera is available.
    if measured.get("found") and c1["K"] is not None and c1["T_base_cam"] is not None:
        other_key = "cam2" if cam_key == "cam1" else "cam1"
        other_slot = _cam_slot(app, other_key)
        has_frame2 = isinstance(body.get("frame2_b64"), str) and bool(body["frame2_b64"].strip())
        has_rtsp2 = other_slot["rig"] is not None and bool(other_slot["camera"])
        if has_frame2 or has_rtsp2:
            try:
                c2 = await _prep_vision_cam(
                    app, other_key,
                    frame_b64=body.get("frame2_b64") if has_frame2 else None,
                    turn_raw=body.get("turn2"),
                    T_raw=body.get("T2_base_cam"),
                    q_now=q_now,
                )
            except ValueError as exc:
                logging.warning("measure_object secondary frame (%s) invalid: %s", other_key, exc)
                c2 = None
            if c2 is not None and c2["K"] is not None and c2["T_base_cam"] is not None:
                try:
                    dh = await asyncio.to_thread(
                        oracle_vision.measure_object_height_dual,
                        c1["work_frame"],
                        (su, sv),
                        K1=c1["K"],
                        dist1=c1["dist"],
                        T1=c1["T_base_cam"],
                        frame2=c2["work_frame"],
                        K2=c2["K"],
                        dist2=c2["dist"],
                        T2=c2["T_base_cam"],
                        background1=c1["bg"],
                        background2=c2["bg"],
                        arm_mask1=c1["arm_mask"],
                        arm_mask2=c2["arm_mask"],
                        plane_z=plane_z,
                        search_radius_px=max(search_radius_px, 140),
                        m1=measured,
                    )
                except Exception as exc:  # noqa: BLE001 - dual height is additive
                    logging.warning("measure_object dual height failed: %s", exc)
                    dh = {"ok": False, "reason": str(exc)}
                if c2["turns"] != 0:
                    inv2 = (4 - c2["turns"]) % 4
                    for uv_k in ("cam2_grasp_uv", "cam2_center_uv"):
                        pt2 = dh.get(uv_k)
                        if isinstance(pt2, list) and len(pt2) == 2:
                            u2, v2 = _rotate_uv_cw(pt2[0], pt2[1], c2["work_w"], c2["work_h"], inv2)
                            dh[uv_k] = [round(u2, 1), round(v2, 1)]
                measured["dual_height"] = dh
                if dh.get("ok"):
                    for k in (
                        "object_height_mm", "top_z_m", "base_center_m", "centroid_3d_m",
                        "suggested_grasp_height_m", "grasp_tip_3d_m",
                        "cam1_grasp_uv", "cam2_grasp_uv", "cam1_center_uv", "cam2_center_uv",
                    ):
                        if k in dh:
                            measured[k] = dh[k]
                    for k in (
                        "major_length_mm", "minor_width_mm", "elongated",
                        "grasp_yaw_deg", "suggested_close_width_mm", "exceeds_jaw_max",
                    ):
                        if k in dh and dh[k] is not None:
                            measured[k] = dh[k]
                    measured["parallax_corrected"] = False

    # Map Cam-1 pixel coordinates back into caller's original frame orientation if rotated.
    if turns != 0 and measured.get("found"):
        inv = (4 - turns) % 4
        work_w, work_h = c1["work_w"], c1["work_h"]
        for key in ("centroid_uv", "lower_third_uv", "seed_uv", "cam1_grasp_uv", "cam1_center_uv"):
            pt = measured.get(key)
            if isinstance(pt, list) and len(pt) == 2:
                ru, rv = _rotate_uv_cw(pt[0], pt[1], work_w, work_h, inv)
                measured[key] = [round(ru, 1), round(rv, 1)]
                if isinstance(measured.get("dual_height"), dict) and key in measured["dual_height"]:
                    measured["dual_height"][key] = measured[key]
        bb = measured.get("bbox_uv")
        if isinstance(bb, list) and len(bb) == 4:
            bx, by, bw, bh = bb
            corners = [
                _rotate_uv_cw(bx, by, work_w, work_h, inv),
                _rotate_uv_cw(bx + bw, by, work_w, work_h, inv),
                _rotate_uv_cw(bx, by + bh, work_w, work_h, inv),
                _rotate_uv_cw(bx + bw, by + bh, work_w, work_h, inv),
            ]
            xs = [c[0] for c in corners]
            ys = [c[1] for c in corners]
            measured["bbox_uv"] = [
                int(round(min(xs))), int(round(min(ys))),
                int(round(max(xs) - min(xs))), int(round(max(ys) - min(ys))),
            ]

    return web.json_response(measured)


async def handle_heightmap(request: web.Request) -> web.Response:
    """Full-bench dual-camera 3D visual-hull heightfield reconstruction.

    Accepts optional JSON with `frame1_b64`, `frame2_b64`, `turn1`, `turn2`,
    `T1_base_cam`, `T2_base_cam`, `q`, `nx`, `ny`, `nz`, `z_max_m`, `bounds`.
    Missing frames fall back to the configured RTSP cameras on cam1/cam2.
    """
    app = request.app
    try:
        raw_text = await request.text()
        body = json.loads(raw_text) if raw_text.strip() else {}
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    q_now = await _fetch_arm_q_best_effort(app, body.get("q"), timeout=1.5)
    try:
        c1 = await _prep_vision_cam(
            app, "cam1",
            frame_b64=body.get("frame1_b64"),
            turn_raw=body.get("turn1"),
            T_raw=body.get("T1_base_cam"),
            q_now=q_now,
        )
        c2 = await _prep_vision_cam(
            app, "cam2",
            frame_b64=body.get("frame2_b64"),
            turn_raw=body.get("turn2"),
            T_raw=body.get("T2_base_cam"),
            q_now=q_now,
        )
    except ValueError as exc:
        raise web.HTTPBadRequest(text=str(exc)) from exc

    if c1 is None or c2 is None:
        missing = "cam1" if c1 is None else "cam2"
        return web.json_response(
            {"ok": False, "error": "both cameras need a frame (%s missing)" % missing},
            status=422)
    if c1["K"] is None or c1["T_base_cam"] is None or c2["K"] is None or c2["T_base_cam"] is None:
        missing = "cam1" if (c1["K"] is None or c1["T_base_cam"] is None) else "cam2"
        return web.json_response(
            {"ok": False, "error": "both cameras need calibrated pose (%s uncalibrated)" % missing},
            status=422)

    nx = max(16, min(160, int(body.get("nx") or 64)))
    ny = max(16, min(200, int(body.get("ny") or 80)))
    nz = max(8, min(80, int(body.get("nz") or 30)))
    z_max_m = max(0.05, min(0.40, float(body.get("z_max_m") or 0.24)))
    raw_ref = body.get("refine_voxel_m")
    if raw_ref is None:
        refine_voxel_m = 0.0025
    else:
        rv = float(raw_ref)
        refine_voxel_m = 0.0 if rv <= 0.0 else max(0.0015, min(0.015, rv))
    bounds = body.get("bounds") if isinstance(body.get("bounds"), dict) else None
    plane_z = float(app.get("plane_z", 0.0))

    res = await asyncio.to_thread(
        oracle_vision.reconstruct_heightfield_dual,
        c1["work_frame"],
        K1=c1["K"],
        dist1=c1["dist"],
        T1=c1["T_base_cam"],
        frame2=c2["work_frame"],
        K2=c2["K"],
        dist2=c2["dist"],
        T2=c2["T_base_cam"],
        background1=c1["bg"],
        background2=c2["bg"],
        arm_mask1=c1["arm_mask"],
        arm_mask2=c2["arm_mask"],
        plane_z=plane_z,
        bounds=bounds,
        nx=nx,
        ny=ny,
        nz=nz,
        z_max_m=z_max_m,
        refine_voxel_m=refine_voxel_m,
    )
    return web.json_response(res)


async def trace_blob(app, data):
    """Content-address one frame; §8.4: a bad blob write degrades to no ref."""
    recorder = app.get("traces")
    if recorder is None:
        return None
    try:
        return await asyncio.to_thread(recorder.blob, data)
    except Exception as exc:  # noqa: BLE001 - tracing is strictly additive
        logging.warning("trace blob failed: %s", exc)
        return None


def _oracle_grab_frame(app, camera_key="cam1"):
    """One raw still from the configured camera (`cam1` or `cam2`), or None.

    Deliberately not grab_one: mid-playback the oracle must not read the arm's
    pose (the edge is busy commanding it) and must not re-solve the rig from
    the tag -- a still during a hold is evidence, not a calibration.
    """
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)
    if not slot["camera"]:
        return None
    try:
        eye = camera_mod.open_source(slot["camera"])
        try:
            return eye.read()
        finally:
            eye.close()
    except Exception as exc:  # noqa: BLE001 - a missed frame is a missed sample
        logging.info("oracle grab (%s) failed: %s", cam_key, exc)
        return None


async def oracle_prepare(app, plan_id):
    """Pre-execution evidence: one still and the plan's hold windows.

    Returns None on any failure -- the execution proceeds unverified (§8.4).
    Tries Cam 1 first and falls back to Cam 2 when Cam 1 is offline, so
    single-camera Cam 2 operation still gets visual grasp verification.
    """
    try:
        candidates = []
        if app.get("camera"):
            candidates.append(("cam1", app["camera"]))
        if app.get("camera2") and app.get("rig2") is not None:
            candidates.append(("cam2", app["camera2"]))
        if not candidates:
            return None
        store = app.get("pg_store")
        if store is not None:
            raw = await asyncio.to_thread(store.read_plan_blob, plan_id)
            if raw is None:
                return None
            trajectory = json.loads(raw)
        else:
            path = app["out_dir"] / ("%s.json" % plan_id)
            if not path.is_file():
                return None
            trajectory = json.loads(path.read_text(encoding="utf-8"))
        windows = oracle_mod.hold_windows(trajectory.get("waypoints") or [])
        if not windows:
            return None
        # A marker sequence records each target's point and raw IK solution in
        # its provenance; the oracle matches holds to them to measure the IK
        # residual (§7.4). /move plans have no such list -- empty, not an error.
        targets = ((trajectory.get("capture") or {}).get("targets")) or []
        pre = None
        oracle_cam = "cam1"
        for cam_key, cam_url in candidates:
            try:
                pre = await asyncio.to_thread(grab_one, app, cam_url, False, cam_key)
                oracle_cam = cam_key
                break
            except Exception as exc:  # noqa: BLE001
                logging.info("oracle pre-still (%s) unavailable: %s", cam_key, exc)
                pre = None
        if pre is None:
            return None
        pre_bytes = await asyncio.to_thread(capture_frame_bytes, app, pre["id"])
        if pre_bytes is None:
            return None
        # cv2 reads a path: the scratch materialization of the PG blob (PG mode)
        # or the capture file (file mode). The authoritative copy is the blob.
        frame_path = await asyncio.to_thread(materialize_capture_frame, app, pre["id"])
        if store is None:
            directory = app["oracle_dir"] / plan_id
            await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread((directory / "pre.jpg").write_bytes, pre_bytes)
        prep = {
            "plan_id": plan_id,
            "camera": oracle_cam,
            "windows": windows,
            "waypoints": trajectory.get("waypoints") or [],
            "targets": targets,
            "pre_capture": pre["id"],
            "pre_frame_path": str(frame_path),
            "pre_blob": await trace_blob(app, pre_bytes),
            # Wherever a capture path ran, its witness report is persisted.
            "witness": pre.get("verification"),
            "holds": {},
            "started": time.monotonic(),
        }
        # No live hold grabs: hold stills are extracted offline from the
        # executed-trajectory recording by the durable workflow. The pre-still
        # and the hold windows are still captured here for the coverage/legacy
        # paths that finish synchronously.
        return prep
    except Exception as exc:  # noqa: BLE001 - the oracle never fails /execute
        logging.warning("oracle prep for %s failed: %s", plan_id, exc)
        return None


# The detector lives in one module so the isolated workflow activity can run it
# without importing this aiohttp server (camera, routes, LLM client). Keep the
# old name for the selftest and the synchronous Python oracle path.
_oracle_detect = oracle_vision.detect_tip


def _oracle_tool_tip(app, rig):
    """The fitted flange-to-tip vector, or the configured offset along -z.

    plan_to_target aims `tip = gripper_end - [0, 0, tip_offset_m]`; the rig's
    fitted tip_offset is the measured version of the same vector.
    """
    if rig is not None and float(np.linalg.norm(rig.tip_offset)) > 1e-6:
        return np.asarray(rig.tip_offset, dtype=float)
    return np.array([0.0, 0.0, -float(app["tip_m"])])


def _read_robot_urdf(store):
    with store._conn() as c:
        row = c.execute("SELECT urdf FROM world.robot_model ORDER BY created_at LIMIT 1").fetchone()
    return next(iter(row.values())) if row else None


async def _oracle_pg_compute(app, prep, samples, doc, K, dist, rig, t_tip, turn):
    """PG mode: detect each hold's tip (OpenCV, isolated here in the capture
    process), then let the substrate compute the residuals + verdict
    (oracle_compute). Returns True if it populated doc; False -> Python path."""
    mirror = app.get("pg_mirror")
    if mirror is None or rig is None:
        return False
    import cv2
    store = mirror.store
    urdf = await asyncio.to_thread(_read_robot_urdf, store)
    if not urdf:
        return False
    detections = {}
    for window in prep["windows"]:
        shot = prep["holds"].get(window["index"])
        inside = [s for s in samples
                  if window["t_start"] - 1e-6 <= float(s.get("t", -1)) <= window["t_end"] + 1e-6]
        if not shot or not inside:
            continue
        q_meas = np.mean([s["meas"] for s in inside], axis=0)[:6]
        frame = await asyncio.to_thread(cv2.imread, shot["path"])
        if frame is None:
            continue
        oracle_cam = _normalize_cam(prep.get("camera"))
        calib_path = _resolve_cam_calibration(app, oracle_cam)
        frame, calib_g, _turn = locator.upright_frame(calib_path, frame, turn)
        found = await asyncio.to_thread(
            _oracle_detect, frame, q_meas, K, dist,
            np.asarray(rig.T_base_cam, dtype=float), t_tip, calib_g.scale)
        if found:
            detections[str(window["index"])] = dict(
                found, image_size=[int(frame.shape[1]), int(frame.shape[0])],
                grid_scale=round(float(calib_g.scale), 4), frame=shot["blob"])
    kp_spec = sweep.KP_DEFAULT
    tel = doc.get("telemetry") or {}
    if isinstance(tel.get("kp"), dict):
        kp_spec = ",".join("%d:%s" % (m, tel["kp"][str(m)])
                           for m in range(1, 7) if str(m) in tel["kp"])
    doc_extra = {k: doc[k] for k in (
        "telemetry", "stream_turn", "tag_reprojection_px", "witness", "landscape",
        "pre_image_size", "pre_grid_scale", "plan_id", "created", "session",
        "pre_capture", "pre_frame") if k in doc}
    K_flat = [float(v) for row in np.asarray(K, dtype=float).reshape(3, 3) for v in row]
    T_flat = [float(v) for v in np.asarray(rig.T_base_cam, dtype=float).reshape(-1)]
    dist_flat = [float(v) for v in np.asarray(dist, dtype=float).reshape(-1)]
    tip_flat = [float(v) for v in np.asarray(t_tip, dtype=float).reshape(-1)]

    def _call():
        return store.scalar(
            "SELECT oracle_compute(%s,%s::jsonb,%s::jsonb,%s::jsonb,%s::jsonb,"
            "%s,%s,%s,%s,%s,%s::jsonb,%s)",
            (urdf, json.dumps(prep["waypoints"]), json.dumps(samples),
             json.dumps(prep.get("targets") or []), json.dumps(detections),
             K_flat, dist_flat, T_flat, tip_flat, kp_spec, json.dumps(doc_extra),
             app.get("arm_id", "b601")))
    res = await asyncio.to_thread(_call)
    doc["holds"] = res["holds"]
    doc["verdict"] = res["verdict"]
    if res.get("max_radius_m"):
        doc["max_radius_m"] = res["max_radius_m"]
    return True


async def oracle_finish(app, prep, sid):
    """Post-execution verification: telemetry + FK + pixels -> the oracle doc.

    Runs after /execute returned, as a background task. Every step is wrapped:
    the worst outcome is a doc with an `error` field, never a failed execution
    (§8.4). Nothing here moves the arm.
    """
    plan_id = prep["plan_id"]
    doc = {"plan_id": plan_id, "created": utc_now(), "session": sid or None,
           "pre_capture": prep["pre_capture"], "pre_frame": prep["pre_blob"],
           "witness": prep.get("witness"), "holds": [], "telemetry": None,
           "verdict": None}
    try:
        import cv2

        # Item 5: in PG mode read telemetry straight from the substrate (skip planner HTTP hop).
        telemetry = None
        if app.get("pg_store") is not None:
            telemetry = await asyncio.to_thread(app["pg_store"].read_telemetry_doc, plan_id)
        if telemetry is None:
            status, payload = await planner_call(app, "/telemetry/" + plan_id, {},
                                                 timeout=30, method="GET", sid=sid)
            telemetry = payload.get("telemetry") if status == 200 else None
        if telemetry:
            doc["telemetry"] = {key: telemetry.get(key) for key in
                                ("version", "abort", "gripper_stall", "gripper_contacts",
                                 "grasp_checks", "grasp_slips",
                                 "tick", "follow_error_max", "kp", "kd")}
        samples = (telemetry or {}).get("samples") or []

        oracle_cam = _normalize_cam(prep.get("camera"))
        oracle_slot = _cam_slot(app, oracle_cam)
        calib_path = _resolve_cam_calibration(app, oracle_cam)
        calibration = calib_mod.load(calib_path)
        rig = oracle_slot["rig"]
        K = np.asarray(calibration.K, dtype=float)
        dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
        pre_image = cv2.imread(prep["pre_frame_path"])
        turn = stream_turn(app, calibration,
                           (pre_image.shape[1], pre_image.shape[0])
                           if pre_image is not None else None,
                           camera_key=oracle_cam)
        measured = oracle_slot["measured_turn"]
        doc["camera"] = oracle_cam
        doc["stream_turn"] = ({"turns": int(measured["turns"]), "source": "measured",
                               "error_px": round(float(measured["error_px"]), 2)}
                              if measured else
                              {"turns": turn, "source": "phone" if turn is not None else "shape"})
        # The tag reprojection error measure_stream_turn already computed, and
        # a fresh witness check on the pre-still wherever the capture path ran.
        if measured:
            doc["tag_reprojection_px"] = round(float(measured["error_px"]), 2)
        if pre_image is not None:
            doc["landscape"] = bool(pre_image.shape[1] > pre_image.shape[0])
            # Templates and the witness live in the calibration grid: turn the
            # pre-still back the same way the hold frames are turned.
            pre_image, _pre_calib, _pre_turn = locator.upright_frame(
                calib_path, pre_image, turn)
            doc["pre_image_size"] = [int(pre_image.shape[1]), int(pre_image.shape[0])]
            doc["pre_grid_scale"] = round(float(_pre_calib.scale), 4)
            if oracle_slot["witness"] is not None and doc["witness"] is None:
                try:
                    doc["witness"] = witness.check(oracle_slot["witness"], pre_image,
                                                   max_drift_px=app["witness_max_px"])
                except witness.WitnessError as exc:
                    doc["witness"] = {"error": str(exc)}
        t_tip = _oracle_tool_tip(app, rig)
        kp = sweep.kp_vector()
        if telemetry and isinstance(telemetry.get("kp"), dict):
            try:
                kp = np.asarray([float(telemetry["kp"][str(m)]) for m in range(1, 7)])
            except (KeyError, TypeError, ValueError):
                pass

        pg_handled = await _oracle_pg_compute(app, prep, samples, doc, K, dist, rig, t_tip, turn)
        matched = (oracle_mod.match_hold_targets(prep["windows"], prep.get("targets"))
                   if not pg_handled else [])
        for position, window in enumerate(prep["windows"] if not pg_handled else []):
            hold = {"index": window["index"], "t_start": window["t_start"],
                    "t_end": window["t_end"]}
            target = matched[position] if position < len(matched) else None
            inside = [s for s in samples
                      if window["t_start"] - 1e-6 <= float(s.get("t", -1))
                      <= window["t_end"] + 1e-6]
            tip_meas = None
            if inside:
                q_cmd = np.mean([s["cmd"] for s in inside], axis=0)
                q_meas = np.mean([s["meas"] for s in inside], axis=0)
                hold["q_cmd"] = [float(v) for v in q_cmd]
                hold["q_meas"] = [float(v) for v in q_meas]
                hold["hold_error_rad"] = [float(v) for v in (q_meas - q_cmd)]
                hold["hold_error_max_rad"] = float(np.max(np.abs(q_meas - q_cmd)))
                try:
                    hold["sag_rad"] = [float(v) for v in sweep.gravity_sag(q_cmd[:6], kp)]
                except ValueError:
                    pass
                fk_cmd = await planner_call(app, "/fk", {"q": hold["q_cmd"]},
                                            timeout=30, sid=sid)
                fk_meas = await planner_call(app, "/fk", {"q": hold["q_meas"]},
                                             timeout=30, sid=sid)
                tip_cmd = (fk_cmd[1].get("tip_m") if fk_cmd[0] == 200 else None)
                tip_meas = (fk_meas[1].get("tip_m") if fk_meas[0] == 200 else None)
                hold["tip_fk_cmd"] = tip_cmd
                hold["tip_fk_meas"] = tip_meas
                if tip_cmd and tip_meas:
                    hold["tip_error_mm"] = round(1000.0 * float(np.linalg.norm(
                        np.asarray(tip_meas) - np.asarray(tip_cmd))), 3)
                # The FK bridge (§7.4): with the marker's raw IK solution on
                # tape, the solver's residual and the net placement are measured
                # against the REQUESTED point, separately from the hold error.
                if target is not None:
                    hold["target_point"] = target.get("point")
                    flange_point = target.get("flange_point")
                    hold["flange_point"] = flange_point
                    q_ik = target.get("q_ik")
                    if isinstance(q_ik, (list, tuple)) and len(q_ik) >= 6:
                        hold["q_ik"] = [float(v) for v in q_ik[:6]]
                        fk_ik = await planner_call(app, "/fk",
                                                   {"q": hold["q_ik"] + [0.0]},
                                                   timeout=30, sid=sid)
                        tip_ik = (fk_ik[1].get("tip_m") if fk_ik[0] == 200 else None)
                        hold["tip_fk_ik"] = tip_ik
                        if tip_ik and flange_point:
                            hold["ik_residual_mm"] = round(1000.0 * float(np.linalg.norm(
                                np.asarray(tip_ik) - np.asarray(flange_point))), 3)
                        if tip_meas and flange_point:
                            hold["placement_mm"] = round(1000.0 * float(np.linalg.norm(
                                np.asarray(tip_meas) - np.asarray(flange_point))), 3)
                        if tip_meas and tip_ik:
                            hold["z_error_mm"] = round(1000.0 * (float(tip_meas[2]) - float(tip_ik[2])), 3)
            shot = prep["holds"].get(window["index"])
            if shot and rig is not None and tip_meas:
                frame = cv2.imread(shot["path"])
                if frame is not None:
                    frame, calibration, _turn = locator.upright_frame(
                        resolve_calibration(app), frame, turn)
                    K = np.asarray(calibration.K, dtype=float)
                    dist = np.asarray(calibration.dist, dtype=float).reshape(-1)
                    # The grid this hold was measured on: a bandwidth drop can
                    # rescale the stream between the pre-still and any hold.
                    hold["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
                    hold["grid_scale"] = round(float(calibration.scale), 4)
                    # The point the detector looks for: FK tip plus the tool
                    # offset, in the base frame (locate_target.project).
                    rotation = b601_ik.forward(np.asarray(hold["q_meas"][:6]))[:3, :3]
                    point = np.asarray(tip_meas, dtype=float) + rotation @ t_tip
                    predicted = locator.project(K, rig.T_base_cam, point, dist)
                    hold["predicted_tip_px"] = (list(predicted) if predicted else None)
                    found = await asyncio.to_thread(
                        _oracle_detect, frame, np.asarray(hold["q_meas"][:6]),
                        K, dist, np.asarray(rig.T_base_cam, dtype=float), t_tip,
                        calibration.scale)
                    hold["detected_tip_px"] = found["uv"] if found else None
                    hold["detector"] = found["detector"] if found else None
                    hold["detector_score"] = found["score"] if found else None
                    hold["frame"] = shot["blob"]
                    if found and predicted:
                        error_px = float(np.hypot(found["uv"][0] - predicted[0],
                                                  found["uv"][1] - predicted[1]))
                        hold["pixel_error_px"] = round(error_px, 2)
                        mm_per_px = witness.millimetres_per_pixel(rig, K, point=point)
                        hold["pixel_error_mm"] = (round(error_px * mm_per_px, 2)
                                                  if mm_per_px else None)
            doc["holds"].append(hold)

        # Post-execution still: the arm is back at park (the board's one-shot
        # semantics), out of the way. The pre/post difference around each
        # destination is a secondary placement signal, not ground truth.
        post = await asyncio.to_thread(_oracle_grab_frame, app)
        if post is not None:
            ok, buffer = cv2.imencode(".jpg", post, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                data = buffer.tobytes()
                mirror = app.get("pg_mirror")
                if mirror is not None:
                    try:
                        await asyncio.to_thread(
                            mirror.mirror_still, plan_id, data, "post_exec",
                            app.get("arm_id", "b601"))
                    except Exception as exc:  # noqa: BLE001
                        logging.warning("post still catalog for %s failed: %s", plan_id, exc)
                else:
                    await asyncio.to_thread(
                        (app["oracle_dir"] / plan_id / "post.jpg").write_bytes, data)
                doc["post_frame"] = await trace_blob(app, data)
            if pre_image is not None:
                post_upright, _calib, _turn = locator.upright_frame(
                    resolve_calibration(app), post, turn)
                pre_gray = cv2.cvtColor(pre_image, cv2.COLOR_BGR2GRAY)
                post_gray = cv2.cvtColor(post_upright, cv2.COLOR_BGR2GRAY)
                # A bandwidth drop between the two stills is a uniform rescale:
                # put the post on the pre's grid instead of dropping the diff.
                if pre_gray.shape != post_gray.shape and calib_mod.same_shape(
                        (pre_gray.shape[1], pre_gray.shape[0]),
                        (post_gray.shape[1], post_gray.shape[0])):
                    post_gray = cv2.resize(post_gray,
                                           (pre_gray.shape[1], pre_gray.shape[0]),
                                           interpolation=cv2.INTER_AREA)
                if pre_gray.shape == post_gray.shape:
                    for hold in doc["holds"]:
                        pixel = hold.get("predicted_tip_px")
                        if not pixel:
                            continue
                        # The prediction is on the hold's grid; the diff is on
                        # the pre-still's. They differ only by a uniform scale.
                        hold_size = hold.get("image_size")
                        factor = (pre_gray.shape[1] / float(hold_size[0])
                                  if hold_size else 1.0)
                        u, v = int(pixel[0] * factor), int(pixel[1] * factor)
                        half = 40
                        box_pre = pre_gray[max(0, v - half):v + half,
                                           max(0, u - half):u + half]
                        box_post = post_gray[max(0, v - half):v + half,
                                             max(0, u - half):u + half]
                        if box_pre.size and box_pre.shape == box_post.shape:
                            hold["pre_post_diff"] = round(float(np.mean(
                                cv2.absdiff(box_pre, box_post))), 2)
        if not pg_handled:
            radii = [float(np.hypot(h["tip_fk_cmd"][0], h["tip_fk_cmd"][1]))
                     for h in doc["holds"] if h.get("tip_fk_cmd")]
            if radii:
                doc["max_radius_m"] = round(max(radii), 4)
            doc["verdict"] = oracle_mod.attribute(doc)
        mirror = app.get("pg_mirror")
        if mirror is not None:
            # PG mode: the verdict doc is persisted to the substrate only. The
            # plan and telemetry are already there (the planner persists them).
            def _mirror_oracle():
                arm_id = app.get("arm_id", "b601")
                mirror.store.ensure_arm(arm_id)
                rig_fp = rig.fingerprint if rig is not None else None
                if sid:
                    mirror.store.create_episode(sid, mirror.workspace_id, [arm_id], kind="execution")
                mirror.mirror_oracle(plan_id, arm_id, doc, rig_fingerprint=rig_fp)
            try:
                await asyncio.to_thread(_mirror_oracle)
            except Exception as exc:  # noqa: BLE001 - the oracle never breaks /execute (§8.4)
                logging.warning("oracle persist for %s failed: %s", plan_id, exc)
        else:
            await asyncio.to_thread(
                (app["oracle_dir"] / ("%s.json" % plan_id)).write_text,
                json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=doc["verdict"],
                          holds=len(doc["holds"]),
                          telemetry=bool(telemetry), error=None)
        try:
            if app.get("pg_mirror") is None:
                identify_mod.update_accuracy_map(app["accuracy_map_path"], doc, rig=rig)
        except Exception as exc:  # noqa: BLE001
            logging.warning("accuracy map update for %s failed: %s", plan_id, exc)
        try:
            # In PG mode mirror_oracle already updated learning.monitor_state via SQL monitor_observe;
            # keep the in-process TriggerMonitor mirrored for immediate local reads.
            app["identify_monitor"].observe(doc, rig=app.get("rig"))
        except Exception as exc:  # noqa: BLE001
            logging.warning("identify monitor for %s failed: %s", plan_id, exc)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the oracle never fails /execute
        logging.warning("oracle for %s failed: %s", plan_id, exc)
        doc["error"] = "%s: %s" % (type(exc).__name__, exc)
        try:
            mirror = app.get("pg_mirror")
            if mirror is not None:
                def _mirror_error():
                    arm_id = app.get("arm_id", "b601")
                    mirror.store.ensure_arm(arm_id)
                    if sid:
                        mirror.store.create_episode(sid, mirror.workspace_id, [arm_id], kind="execution")
                    mirror.mirror_oracle(plan_id, arm_id, doc)
                await asyncio.to_thread(_mirror_error)
            else:
                await asyncio.to_thread(
                    (app["oracle_dir"] / ("%s.json" % plan_id)).write_text,
                    json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=None,
                              holds=len(doc["holds"]), error=doc["error"])
        except Exception as inner:  # noqa: BLE001 - not even the report is fatal
            logging.warning("oracle report for %s failed: %s", plan_id, inner)


def _start_coverage_recording(app):
    """Record the coverage excursion so its holds are extractable offline.

    Coverage moves are not the durable /execute path (they are driven by the
    identify session), so this function owns the recording window. A missing
    MediaMTX is reported and the run proceeds: motion is gated by the planner,
    evidence is additive (§8.4).
    """
    path = mediamtx.path_from_camera(app["camera"])
    if not path:
        return None, None
    try:
        recorder = mediamtx.Recorder(app["mediamtx_api"], path=path,
                                     recordings=app["recordings"])
        recorder.enable()
        started = time.time()
        time.sleep(0.2)
        return recorder, started
    except Exception as exc:  # noqa: BLE001 - a missing recorder costs evidence only
        logging.warning("coverage recording unavailable: %s", exc)
        return None, None


def _finish_coverage_recording(app, recorder, record_wall, episode, play_wall):
    if recorder is None or record_wall is None:
        return None
    try:
        recorder.disable()
        time.sleep(0.5)
        # mediamtx.Recorder.segments() already subtracts 2.0 s internally.
        segments = recorder.segments(since=record_wall)
        if not segments:
            return None
        store = app["pg_store"]
        import cv2

        blobs, durations, paths = [], [], []
        first_start = None
        for segment in segments:
            p = Path(segment.path)
            blobs.append(p.read_bytes())
            cap = cv2.VideoCapture(str(p))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
                duration = float(frames) / float(fps) if fps > 0 and frames > 0 else 10.0
            finally:
                cap.release()
            durations.append(duration)
            paths.append(p)
            if first_start is None:
                first_start = float(segment.start)
        store.ingest_episode_segments(
            episode, app.get("pg_workspace", "default"), app.get("arm_id", "b601"),
            blobs, durations, codec="mp4")
        for p in paths:
            try:
                p.unlink()
            except OSError:
                pass
        return float(play_wall - (first_start if first_start is not None else play_wall))
    except Exception as exc:  # noqa: BLE001 - evidence loss is reported, not fatal
        logging.warning("coverage recording ingest failed: %s", exc)
        return None


async def _recorded_coverage_oracle(app, plan_id, episode, t_offset, sid):
    """Adopt a coverage execution and run the SQL coverage graph offline.

    The graph is `coverage_workflow_start` (0022): adopt -> extract -> store
    stills -> detect -> finalize. Capture only starts/awaits it and records the
    trace event; the extract/detect decisions and the learning fold are SQL.
    """
    import sys
    substrate_dir = str(ROOT / "substrate")
    if substrate_dir not in sys.path:
        sys.path.insert(0, substrate_dir)
    import execute_workflow

    store = app["pg_store"]
    arm = app.get("arm_id", "b601")
    outcome = await asyncio.to_thread(
        execute_workflow.start_coverage_workflow,
        store, plan_id, plan_id, arm, episode, float(t_offset),
        app["workflow_url"], app.get("pg_workspace", "default"), 300,
        "coverage:" + plan_id)
    receipt = outcome.get("receipt") or {}
    doc = receipt.get("doc") or {}
    try:
        app["identify_monitor"].observe(doc, rig=app.get("rig"))
        mirror = app.get("pg_mirror")
        if mirror is not None:
            mirror.mirror_monitor(
                arm, ewma_pixel_error_mm=app["identify_monitor"].ewma,
                ewma_tag_rms_px=app["identify_monitor"].tag_baseline,
                last_doc={"proposals": app["identify_monitor"].proposals})
    except Exception as exc:  # noqa: BLE001
        logging.warning("coverage monitor for %s failed: %s", plan_id, exc)
    await trace_event(app, sid, "oracle", plan_id=plan_id, verdict=receipt.get("verdict"),
                      holds=int(receipt.get("holds") or 0),
                      source="durable_offline_extract", error=receipt.get("error"))
    return doc


async def handle_pose(request: web.Request) -> web.Response:
    app = request.app
    arm = str(request.query.get("arm") or "").strip()
    if arm == "all":
        arms_cfg = await _planner_arms(app)
        arm_ids = list(arms_cfg.keys()) or ["b601"]

        async def _fetch_one(aid: str):
            q = "?" + urllib.parse.urlencode({"arm": aid})
            st, pay = await planner_call(app, "/pose" + q, None, timeout=15, method="GET")
            info = dict(arms_cfg.get(aid) or {})
            if st == 200 and isinstance(pay, dict) and pay.get("ok"):
                return aid, {
                    "ok": True,
                    "arm": aid,
                    "kind": info.get("kind", "so101" if "so101" in aid else "b601"),
                    "base_pose": info.get("base_pose"),
                    "pose": pay.get("pose"),
                }
            return aid, {
                "ok": False,
                "arm": aid,
                "kind": info.get("kind", "so101" if "so101" in aid else "b601"),
                "base_pose": info.get("base_pose"),
                "error": (pay.get("error") if isinstance(pay, dict) else None) or ("pose failed (%d)" % st),
            }

        pairs = await asyncio.gather(*(_fetch_one(aid) for aid in arm_ids))
        arms_out = dict(pairs)
        any_ok = any(v.get("ok") for v in arms_out.values())
        primary = arms_out.get("b601") or next(iter(arms_out.values()), {})
        return web.json_response({
            "ok": any_ok,
            "arms": arms_out,
            "pose": primary.get("pose") if primary.get("ok") else None,
        }, status=200 if any_ok else 502)

    if arm:
        q = "?" + urllib.parse.urlencode({"arm": arm})
        status, payload = await planner_call(app, "/pose" + q, None, timeout=30, method="GET")
        return web.json_response(payload, status=status)

    status, payload = await planner_call(app, "/pose", {}, timeout=30, method="GET")
    return web.json_response(payload, status=status)


def click_for(app, capture_id, u, v):
    """The tap the sweep starts from: a capture id and a pixel on the tool tip."""
    capture_id = str(capture_id or "")
    if not CAPTURE_ID.match(capture_id):
        raise web.HTTPBadRequest(text="'capture' must be a capture id")
    directory = Path(app["captures"]) / capture_id
    store = app.get("pg_store")
    if store is not None:
        meta = store.read_capture_meta(capture_id)
        if meta is None:
            raise web.HTTPNotFound(text="no capture %s" % capture_id)
        # The detector reads a file path: materialize the PG blob into the cache.
        frame_path = directory / "frame.jpg"
        if not frame_path.is_file():
            data = store.read_capture_frame(capture_id)
            if data is None:
                raise web.HTTPNotFound(text="capture %s has no frame" % capture_id)
            directory.mkdir(parents=True, exist_ok=True)
            frame_path.write_bytes(data)
    else:
        meta_path = directory / "meta.json"
        if not meta_path.is_file():
            raise web.HTTPNotFound(text="no capture %s" % capture_id)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pose = (meta.get("server") or {}).get("pose") or {}
    q = pose.get("q")
    if not isinstance(q, list) or len(q) < 6:
        raise web.HTTPUnprocessableEntity(
            text="capture %s has no pose: take it with /capture/pose" % capture_id)
    width, height = (meta.get("image_size") or [0, 0])[:2]
    u, v = float(u), float(v)
    if not (0.0 <= u <= float(width) and 0.0 <= v <= float(height)):
        raise web.HTTPUnprocessableEntity(
            text="the tap (%.0f, %.0f) is outside the %dx%d frame" % (u, v, width, height))
    return {"q": [float(value) for value in q[:6]], "uv": (u, v),
            # The tap's own pixels are the gripper's appearance, so the detector
            # has a model of the thing it is looking for, not just a ray.
            "image": str(directory / "frame.jpg")}


def run_sweep(app, camera_url, calibration_path, body):
    """Drive the arm, take the stills, fit, verify, maybe write -- off the loop.

    Runs in a worker thread: it is minutes of blocking HTTP to the gateway plus
    OpenCV work, and holding the event loop would freeze the phone page's
    WebRTC relay for the whole sweep.
    """
    def note(pose, phase):
        app["progress"] = {"pose": int(pose), "of": len(sweep.POSES), "phase": phase,
                           "started": app["calibration_started"]}

    click = None
    if body.get("capture") and body.get("u") is not None and body.get("v") is not None:
        click = click_for(app, body["capture"], body.get("u"), body.get("v"))
    marker = body.get("marker") or app.get("marker")
    if click is None and not marker:
        raise auto_calibrate.AutoError(
            "a sweep needs either a tap ('capture', 'u', 'v') or a base marker: set "
            "REBOT_MARKER_AT once the tag is pasted on the plate")

    # latency=0: the sweep records continuously and picks its frames afterwards,
    # so draining the stream would only throw away frames it could have used.
    eye = camera_mod.open_source(camera_url, latency=0.0)
    try:
        probe = eye.read()
        base = calib_mod.load(calibration_path)
        turn = stream_turn(app, base, (probe.shape[1], probe.shape[0]))
        probe, calibration, turn = locator.upright_frame(
            calibration_path, probe, turn)
        if turn:
            # Every frame the sweep reads has to be in the same orientation as
            # the probe, or the tip pixels and the tag would be measured against
            # one grid and fitted with another.
            eye = UprightEye(eye, turn)
            logging.info("sweep: frames turned back by %d quarter turn(s)", turn)
        options = auto_calibrate.Options(
            plane_z=float(body.get("plane_z", app["plane_z"])),
            settle_s=float(body.get("settle", 0.5)),
            background=str(body["background"]) if body.get("background") else "median",
            click=click,
            marker=marker,
        )
        arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
        # The sweep is recorded by MediaMTX, so the camera must be its stream:
        # a USB device or a snapshot URL has no path to record.
        path = mediamtx.path_from_camera(camera_url)
        if not path:
            raise auto_calibrate.AutoError(
                "the sweep is recorded by MediaMTX, so REBOT_CAMERA must be its RTSP path "
                "(rtsp://mediamtx:8554/phone); %r cannot be recorded" % camera_url)
        recorder = mediamtx.Recorder(app["mediamtx_api"], path=path,
                                     recordings=app["recordings"])
        result = auto_calibrate.run(arm, eye, calibration, options, app["captures"],
                                    recorder=recorder, mount="fixed", progress=note,
                                    turn=turn)
    finally:
        eye.close()

    rig_path = app["calib"] / ("extrinsics-%s.json" % result.fit.rig.mount)
    _rig, verdict, written = auto_calibrate.commit(
        result, calibration, options, rig_path,
        calib_path=str(calibration_path), mount="fixed")
    payload = auto_calibrate.report(result, verdict)
    payload["written"] = str(written) if written else None
    return payload


async def handle_calibrate(request: web.Request) -> web.Response:
    """`POST /calibrate/extrinsics` -- one call, eight poses, a rig or a refusal.

    This moves the arm without a human at the panel, so it needs the same two
    gates as an execution (the host's `--execute` and the edge's
    `--allow-execute`) plus an explicit `confirm`: a stray POST must not start a
    sweep.
    """
    app = request.app
    if not app["execute"]:
        raise web.HTTPForbidden(text="the calibration sweep moves the arm: start the capture "
                                    "server with REBOT_EXECUTE=1 and the edge with "
                                    "--allow-execute")
    if not app["camera"]:
        raise web.HTTPUnprocessableEntity(text="no camera: set REBOT_CAMERA or pass camera=")
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if body.get("confirm") is not True:
        raise web.HTTPBadRequest(text='send {"confirm": true}: this moves the arm through %d poses'
                                      % len(sweep.POSES))
    marker = body.get("marker") or app.get("marker")
    if not marker:
        for field in ("capture", "u", "v"):
            if body.get(field) is None:
                raise web.HTTPBadRequest(
                    text="starting a sweep needs 'capture', 'u' and 'v' (one still with the tool "
                         "tip tapped in it), or a base marker: paste the tag and set "
                         "REBOT_MARKER_AT")
    if app["calibrating"]:
        return web.json_response({"ok": False, "error": "a calibration sweep is already running"},
                                 status=409)

    calibration_path = resolve_calibration(app, body.get("calib"))
    camera_url = body.get("camera") or app["camera"]
    check_camera_override(app, camera_url)

    app["calibrating"] = True
    app["progress"] = {"pose": 0, "of": len(sweep.POSES), "phase": "starting",
                       "started": time.time()}
    app["calibration_started"] = app["progress"]["started"]
    app["last_calibration"] = {"state": "running", "started": utc_now(), "camera": camera_url}
    try:
        payload = await asyncio.to_thread(run_sweep, app, camera_url, calibration_path, body)
    except (auto_calibrate.AutoError, camera_mod.CameraError,
            extrinsics.ExtrinsicsError) as error:
        logging.warning("calibration refused: %s", error)
        app["last_calibration"] = {"state": "failed", "error": str(error), "at": utc_now()}
        return web.json_response({"ok": False, "error": str(error)}, status=422)
    except Exception as error:      # noqa: BLE001 - a sweep must not kill the server
        logging.exception("calibration crashed")
        app["last_calibration"] = {"state": "failed", "at": utc_now(),
                                   "error": "%s: %s" % (type(error).__name__, error)}
        return web.json_response({"ok": False, "error": "%s: %s"
                                  % (type(error).__name__, error)}, status=500)
    finally:
        app["calibrating"] = False
        app["progress"] = None

    app["last_calibration"] = {"state": "ok" if payload["ok"] else "refused",
                               "at": utc_now(), "verification": payload.get("verification")}
    if payload["ok"] and payload.get("written"):
        # Use it now, not after a restart: the next tap should be on the new rig.
        try:
            rig = extrinsics.load_rig(payload["written"])
        except extrinsics.ExtrinsicsError as error:
            logging.warning("calibration wrote %s but it could not be loaded: %s",
                            payload["written"], error)
        else:
            app["rig"] = rig
            app["measured_turn"] = None
            app["extrinsics_path"] = payload["written"]
            await asyncio.to_thread(_pg_mirror_rig, app, rig)
            try:
                app["witness"] = witness.load_for(rig, Path(payload["written"]).parent)
            except witness.WitnessError as error:
                logging.warning("the new rig has no usable witness: %s", error)
                app["witness"] = None
        logging.info("calibration wrote %s", payload.get("written"))
    return web.json_response(payload, status=200 if payload["ok"] else 422)


async def handle_calibrate_status(request: web.Request) -> web.Response:
    """`GET /calibrate` -- is a sweep running, and how did the last one end?"""
    app = request.app
    return web.json_response({
        "ok": True,
        "running": bool(app["calibrating"]),
        "progress": app["progress"],
        "camera": app["camera"],
        "execute": app["execute"],
        "sweep": {"poses": len(sweep.POSES), "home": list(sweep.HOME),
                  "seconds": round(sweep.sweep_seconds())},
        "last": app["last_calibration"],
        # The base marker, when one is configured: a capture can then solve the
        # rig from the tag, and a sweep can start without asking for a tap.
        "marker": app["marker"],
        "rig": (None if app["rig"] is None else app["rig"].provenance()),
    })


def new_plan_id():
    """An id in the gateway's plan shape, so its telemetry store accepts it."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]


def run_refit(app, camera_url, calibration_path, body):
    """One tag-rig refit, off the loop (§7.3a). NO ARM MOTION, no recorder.

    Repeated stills of the base tag, each gated by `verify_marker`; the survivors
    are averaged into a candidate that a held-out capture must still reproject.
    The camera is the only thing this session touches, so it needs no execute
    gate and no MediaMTX recording -- the arm pose is read once, for the witness.
    """
    def note(index, phase):
        app["progress"] = {"pose": int(index), "of": app.get("identify_of", 0),
                           "phase": phase, "started": app["calibration_started"]}

    eye = camera_mod.open_source(camera_url, latency=0.0)
    try:
        probe = eye.read()
        base = calib_mod.load(calibration_path)
        turn = stream_turn(app, base, (probe.shape[1], probe.shape[0]))
        probe, calibration, turn = locator.upright_frame(calibration_path, probe, turn)
        if turn:
            eye = UprightEye(eye, turn)
        captures = int(body.get("captures", 5))
        holdout = int(body.get("holdout", 1))
        app["identify_of"] = captures + holdout
        q = None
        try:
            arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
            q = arm.pose().get("q")       # for the mount witness, not for motion
        except auto_calibrate.AutoError as error:
            logging.warning("the refit has no arm pose for its witness: %s", error)
        return identify_mod.refit_session(
            eye, calibration, app["marker"], app["calib"],
            plane_z=float(body.get("plane_z", app["plane_z"])), mount="fixed",
            captures=captures, holdout=holdout,
            settle_s=float(body.get("settle", 0.4)), progress=note, q=q)
    finally:
        eye.close()


async def run_coverage(app, body, sid):
    """One gated coverage excursion (§7.4): motion to MEASURE, never to fit.

    The oracle hooks are async and the motion is blocking, so the orchestration
    lives here rather than in identify.py (which stays pure policy). The order
    matters: a dry run makes the gateway build and persist the trajectory, so
    `oracle_prepare` reads the REAL hold windows and schedules each grab at a
    window's midpoint -- the same latency argument `sweep_video.select` makes.
    Only then does the arm move, through the gateway's existing /move check chain.

    A run whose oracle cannot prepare is refused: motion without measurement
    teaches nothing, and the point of coverage is the measurements.
    """
    rig = app["rig"]
    if rig is None:
        raise identify_mod.IdentifyError("coverage measures against a rig: capture the base "
                                         "marker first")
    arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
    map_doc = await asyncio.to_thread(_accuracy_map, app)
    tip = _oracle_tool_tip(app, rig)
    start = await asyncio.to_thread(arm.pose)
    q = np.asarray(start["q"], dtype=float).reshape(-1)
    current_q, gripper = q[:6], (float(q[6]) if q.size > 6 else 0.0)
    poses = identify_mod.coverage_poses(
        current_q, map_doc, tip, seed=int(body.get("seed", 11)),
        top_k=int(body.get("poses", identify_mod.COVERAGE_MAX_POSES)))
    if not poses:
        raise identify_mod.IdentifyError(
            "no safe pose from here reaches an unvalidated cell: the accuracy map is covered, "
            "or park the arm somewhere else first")
    plan = identify_mod.coverage_plan(
        current_q, poses, gripper=gripper,
        hold_s=float(body.get("hold", identify_mod.COVERAGE_HOLD_S)))
    app["identify_of"] = len(plan["targets"])

    plan_id = new_plan_id()
    await asyncio.to_thread(arm.build_sequence, plan["targets"], plan["seconds"],
                            plan["hold"], plan["gripper"], plan_id)
    prep = await oracle_prepare(app, plan_id)
    if prep is None:
        raise identify_mod.IdentifyError(
            "the oracle could not prepare for this coverage run (no hold windows, or no "
            "camera): the arm would move and nothing would be measured")
    recorded = app.get("pg_store") is not None and bool(app.get("workflow_url"))
    recorder, record_wall = (await asyncio.to_thread(_start_coverage_recording, app)
                             if recorded else (None, None))
    episode = "coverage-" + plan_id
    started = time.time()
    play_wall = time.time()
    try:
        answer = await asyncio.to_thread(arm.move_sequence, plan["targets"], plan["seconds"],
                                         plan["hold"], plan["gripper"], plan_id)
    finally:
        t_offset = (await asyncio.to_thread(
            _finish_coverage_recording, app, recorder, record_wall, episode, play_wall)
            if recorded else None)
        try:
            if t_offset is not None:
                await _recorded_coverage_oracle(app, plan_id, episode, t_offset, sid)
            else:
                # File mode / no recording: keep the synchronous evidence path.
                await oracle_finish(app, prep, sid)
        except Exception as exc:  # noqa: BLE001 - evidence never fails the move report
            logging.warning("coverage oracle for %s failed: %s", plan_id, exc)
    return dict(plan, ok=True, mode="coverage", motion=True,
                poses=len(plan["targets"]), plan_id=plan_id,
                move_id=(answer or {}).get("id"),
                leg_seconds=plan["seconds"],
                seconds=round(time.time() - started, 1),
                telemetry=bool((answer or {}).get("telemetry")))


async def run_cartesian_coverage(app, body, sid):
    """Cartesian coverage (§7.4): the task planner, run exactly as a tap sequence.

    The joint-space form (`run_coverage`) visits safe poses and FKs them into
    cells; this one aims AT the unvalidated cells' centres and lets the task
    planner's IK decide whether the arm can hold there. Same /plan -> /execute
    path as /sequence, so the peel, the capsule checks, the sag emission pass
    and the edge's aborts are the task path's own -- nothing reimplemented.

    The planner is also the screen: the sequence grows one candidate at a time
    and a candidate stays only while the whole trajectory plans, so one
    unreachable cell cannot kill the session and no proxy feasibility test can
    disagree with the real plan. The oracle prepares from the persisted plan's
    real hold windows, and the plan's per-marker q_ik lets it measure the IK
    residual separately from sag (the FK bridge).

    Writes no rig, ever. A run whose oracle cannot prepare is refused before
    any motion: coverage exists for the measurements.
    """
    rig = app["rig"]
    if rig is None:
        raise identify_mod.IdentifyError("coverage measures against a rig: capture the base "
                                         "marker first")
    map_doc = await asyncio.to_thread(_accuracy_map, app)
    wanted = int(body.get("poses", identify_mod.COVERAGE_MAX_POSES))
    # Screen the whole grid, keep the first `wanted` survivors. The need-then-
    # cell order puts the inner band first, and whole rings can be unreachable
    # with the tool down; the screen must walk past them to the cells that solve.
    candidates, skipped = identify_mod.cartesian_targets(
        map_doc, top_k=len(identify_mod.coverage_cells(map_doc)),
        min_z=float(app["min_z"]))
    if not candidates:
        raise identify_mod.IdentifyError(
            "no unvalidated cell is reachable as a Cartesian target: the map is covered, "
            "or the remaining gaps are below the safety floor / beyond reach "
            "(skipped: %s)" % skipped)

    # The planner IS the screen: grow the sequence one candidate at a time and
    # keep it only while the whole trajectory plans. No proxy -- a single-target
    # plan would test every cell as marker 1 (Cartesian approach from park),
    # but markers 2+ arrive by joint-space legs with a seed fallback, so a cell
    # that fails alone can still be reachable in sequence. Each trial is exactly
    # the trajectory shape that will run, peel and joint return included; the
    # last successful trial is the plan that gets executed.
    accepted, refused = [], []
    plan_payload = None
    for entry in candidates:
        if len(accepted) >= wanted:
            break
        trial = accepted + [entry]
        status, payload = await planner_call(app, "/plan", {
            "targets": [{"tip": item["point"]} for item in trial],
            "tip_offset_m": float(app["tip_m"]),
            "gripper": "alternate",
            "options": {"tool_axis": app["tool_axis"], "min_z": float(app["min_z"])},
        }, timeout=300, sid=sid)
        if status == 200 and payload.get("ok"):
            accepted, plan_payload = trial, payload
        else:
            refused.append({"cell": entry["cell"],
                            "error": payload.get("error", "the planner refused the target")})
    if not accepted:
        raise identify_mod.IdentifyError(
            "every candidate cell was refused by the planner: no Cartesian coverage "
            "is possible from this pose (%d refused)" % len(refused))

    plan_id = str(plan_payload["id"])
    summary = plan_payload.get("summary") or {}
    app["identify_of"] = len(accepted)
    await trace_event(app, sid, "plan", plan_id=plan_id, mode="cartesian-coverage",
                      status=200, ok=True, summary=summary,
                      screened=len(accepted) + len(refused), refused=len(refused))

    prep = await oracle_prepare(app, plan_id)
    if prep is None:
        raise identify_mod.IdentifyError(
            "the oracle could not prepare for this coverage run (no hold windows, or no "
            "camera): the arm would move and nothing would be measured")
    recorded = app.get("pg_store") is not None and bool(app.get("workflow_url"))
    recorder, record_wall = (await asyncio.to_thread(_start_coverage_recording, app)
                             if recorded else (None, None))
    episode = "coverage-" + plan_id
    started = time.time()
    play_wall = time.time()
    answer = {}
    try:
        status, answer = await planner_call(app, "/execute", {"id": plan_id},
                                            timeout=360, sid=sid)
        await trace_event(app, sid, "execute", plan_id=plan_id, mode="cartesian-coverage",
                          status=status, ok=answer.get("ok"),
                          executed=answer.get("executed"), error=answer.get("error"))
        if status != 200 or not answer.get("ok") or not answer.get("executed"):
            raise identify_mod.IdentifyError(
                answer.get("error", "the gateway refused the coverage execution"))
    finally:
        # Even a refused/aborted execution is measured: the edge persists the
        # abort log, and the oracle doc is exactly the evidence a fault needs.
        t_offset = (await asyncio.to_thread(
            _finish_coverage_recording, app, recorder, record_wall, episode, play_wall)
            if recorded else None)
        try:
            if t_offset is not None:
                await _recorded_coverage_oracle(app, plan_id, episode, t_offset, sid)
            else:
                await oracle_finish(app, prep, sid)
        except Exception as exc:  # noqa: BLE001 - evidence never fails the move report
            logging.warning("coverage oracle for %s failed: %s", plan_id, exc)
    return {
        "ok": True, "mode": "cartesian", "motion": True,
        "plan_id": plan_id,
        "poses": len(accepted),
        "cells": [entry["cell"] for entry in accepted],
        "needs": [entry["need"] for entry in accepted],
        "targets": [entry["point"] for entry in accepted],
        "skipped": skipped,
        "refused": refused,
        "worst_ik_m": summary.get("worst_ik_m"),
        "duration_s": summary.get("duration_s"),
        "waypoints": summary.get("waypoints"),
        "seconds": round(time.time() - started, 1),
        "telemetry": bool(answer.get("telemetry")),
        "writes_rig": False,
        "purpose": "measure the unvalidated accuracy cells through the task planner; "
                   "the oracle validates them and attributes the IK residual",
    }


async def handle_identify_run(request: web.Request) -> web.Response:
    """`POST /identify/run` -- the gated identification sessions (§7.1).

    `mode: "refit"` (the default) is §7.3a: repeated stills of the base tag,
    averaged into a candidate rig, verified against a held-out capture before it
    hot-loads. It moves NOTHING, so it needs the confirm but not the execute gate
    -- it is strictly less authority than /capture/pose, which already writes a
    rig from one still.

    `mode: "coverage"` is §7.4: one trajectory through the accuracy cells nobody
    has validated, so the oracle can measure them. That moves the arm, so it
    needs the execute gate on top. It writes no rig, ever -- it is coverage of
    the grid, not a fit. `mode: "cartesian"` is the same job through the TASK
    planner: cell-centre targets, IK + peel, per-marker IK residual on tape.
    Same gates, same oracle, no rig.

    Both share the gates: an explicit confirm, the `calibrating` single-flight,
    and a camera. A trigger only PROPOSES; this route is the only way a session
    starts. Candidates are verified before the hot-load below.
    """
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    mode = str(body.get("mode") or "refit").strip().lower()
    if mode not in ("refit", "coverage", "cartesian"):
        raise web.HTTPBadRequest(text='mode must be "refit" (tag stills, no motion), '
                                      '"coverage" (joint-space cell measurement) or '
                                      '"cartesian" (cell centres through the task planner)')
    if not app["camera"]:
        raise web.HTTPUnprocessableEntity(text="no camera: set REBOT_CAMERA or pass camera=")
    if body.get("confirm") is not True:
        raise web.HTTPBadRequest(
            text='send {"confirm": true}: this %s'
                 % ("moves the arm through the unvalidated accuracy cells"
                    if mode in ("coverage", "cartesian")
                    else "refits the camera rig from the base tag"))
    if mode in ("coverage", "cartesian"):
        if not app["execute"]:
            raise web.HTTPForbidden(text="coverage moves the arm: start the capture server with "
                                         "REBOT_EXECUTE=1 and the edge with --allow-execute")
        if app["rig"] is None:
            raise web.HTTPUnprocessableEntity(
                text="coverage measures against a rig: capture the base marker first")
    if app["calibrating"]:
        return web.json_response({"ok": False,
                                  "error": "a calibration or identification session is already "
                                           "running"}, status=409)

    calibration_path = resolve_calibration(app, body.get("calib"))
    camera_url = body.get("camera") or app["camera"]
    check_camera_override(app, camera_url)
    sid = request.headers.get("X-Rebot-Session", "")
    app["calibrating"] = True
    app["progress"] = {"pose": 0, "of": 0, "phase": "starting", "started": time.time()}
    app["calibration_started"] = app["progress"]["started"]
    app["identify_last"] = {"state": "running", "started": utc_now(), "camera": camera_url,
                            "mode": mode}
    try:
        if mode == "coverage":
            payload = await run_coverage(app, body, sid)
        elif mode == "cartesian":
            payload = await run_cartesian_coverage(app, body, sid)
        else:
            payload = await asyncio.to_thread(run_refit, app, camera_url, calibration_path, body)
    except (identify_mod.IdentifyError, auto_calibrate.AutoError, camera_mod.CameraError,
            base_marker.MarkerError, extrinsics.ExtrinsicsError) as error:
        logging.warning("identification (%s) refused: %s", mode, error)
        app["identify_last"] = {"state": "failed", "mode": mode,
                                "error": str(error), "at": utc_now()}
        return web.json_response({"ok": False, "mode": mode, "error": str(error)}, status=422)
    except Exception as error:      # noqa: BLE001 - a session must not kill the server
        logging.exception("identification (%s) crashed", mode)
        app["identify_last"] = {"state": "failed", "mode": mode, "at": utc_now(),
                                "error": "%s: %s" % (type(error).__name__, error)}
        return web.json_response({"ok": False, "mode": mode, "error": "%s: %s"
                                  % (type(error).__name__, error)}, status=500)
    finally:
        app["calibrating"] = False
        app["progress"] = None

    await trace_event(app, sid, "identify", mode=mode, ok=payload.get("ok"),
                      poses=payload.get("poses"), usable=payload.get("usable"),
                      cells=payload.get("cells"), written=payload.get("written"),
                      error=payload.get("error"))
    state = "ok" if payload["ok"] else "refused"
    app["identify_last"] = {"state": state, "mode": mode, "at": utc_now(),
                            "verification": payload.get("verification"),
                            "identifiability": payload.get("identifiability"),
                            "cells": payload.get("cells")}
    if payload["ok"] and payload.get("written"):
        # The candidate passed verify_marker and the held-out capture: hot-load it
        # exactly as /capture/pose's rig is hot-loaded, so the next tap uses it now.
        try:
            rig = extrinsics.load_rig(payload["written"])
        except extrinsics.ExtrinsicsError as error:
            logging.warning("identification wrote %s but it could not be loaded: %s",
                            payload["written"], error)
        else:
            app["rig"] = rig
            app["measured_turn"] = None
            app["extrinsics_path"] = payload["written"]
            await asyncio.to_thread(_pg_mirror_rig, app, rig)
            try:
                app["witness"] = witness.load_for(rig, Path(payload["written"]).parent)
            except witness.WitnessError as error:
                logging.warning("the identified rig has no usable witness: %s", error)
                app["witness"] = None
        logging.info("identification (%s) wrote %s", mode, payload.get("written"))
    return web.json_response(payload, status=200 if payload["ok"] else 422)


async def handle_identify_status(request: web.Request) -> web.Response:
    """`GET /identify` -- proposals, progress, the last session, the gaps (§7.1).

    Same shape as GET /calibrate. The proposals are the monitor's evidence;
    nothing here starts a session -- that takes POST /identify/run {confirm}.
    `unlearned` is §7.2's other half: what the sag and accuracy maps do not know
    yet, reported rather than extrapolated, so the panel can show the envelope's
    real boundary instead of implying coverage it does not have.
    """
    app = request.app
    monitor = app["identify_monitor"]
    proposals = list(monitor.proposals)
    for proposal in monitor.rig_proposals(app.get("rig")):
        if proposal["kind"] not in {p["kind"] for p in proposals}:
            proposals.append(proposal)
    try:
        def _status_gaps_and_health():
            store = app.get("pg_store")
            rig = app.get("rig")
            sag_map = (store.read_sag_map_doc(app.get("arm_id", "b601"),
                                              rig.fingerprint if rig is not None else None)
                       if store is not None
                       else identify_mod.active_sag_map(app["calib"], sweep.KP_DEFAULT))
            acc_map = _accuracy_map(app)
            gaps_list = identify_mod.unlearned(sag_map, acc_map)
            cells = acc_map.get("cells") or {}
            validated = sum(1 for cell in cells.values() if cell.get("validated_at"))
            health = {"cells": len(cells), "validated": validated,
                      "validated_fraction": round(identify_mod.validated_fraction(acc_map), 4)}
            return gaps_list, health
        gaps, acc_health = await asyncio.to_thread(_status_gaps_and_health)
    except Exception as exc:  # noqa: BLE001 - a report never fails the route
        logging.warning("the unlearned report failed: %s", exc)
        gaps = []
        acc_health = {"cells": 0, "validated": 0, "validated_fraction": 0.0}
    return web.json_response({
        "ok": True,
        "running": bool(app["calibrating"]),
        "progress": app["progress"],
        "camera": app["camera"],
        "execute": app["execute"],
        "last": app["identify_last"],
        "proposals": proposals,
        "modes": {"refit": "averaged tag stills; no arm motion, no execute gate (§7.3a)",
                  "coverage": "measure the unvalidated accuracy cells in joint space; "
                              "moves the arm (§7.4)",
                  "cartesian": "cell centres through the task planner (IK + peel), with the "
                               "IK residual attributed; moves the arm (§7.4)"},
        "unlearned": gaps,
        "rig": (None if app["rig"] is None else app["rig"].provenance()),
        "accuracy": acc_health,
    })


async def handle_identify_sag(request: web.Request) -> web.Response:
    """`POST /identify/sag` -- fit the residual map from recorded telemetry (§7.3b).

    No arm motion: the holds come from executions that already happened, so
    this needs the write token but not the execute gate. The map is stored
    keyed by the active rig's fingerprint, kp and zeros; /move applies it only
    while those keys match and the pose stays inside the explored envelope,
    and fit_sag_map's hold-out validation is what lets it be stored at all.
    """
    app = request.app
    if app["rig"] is None:
        raise web.HTTPUnprocessableEntity(
            text="the sag map is keyed by a fitted rig: run /calibrate/extrinsics first")
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    kp_spec = str(body.get("kp") or sweep.KP_DEFAULT)
    store = app.get("pg_store")
    if store is not None:
        # Item 3 + C4 fix: aggregate holds from PG telemetry corpus + fit + persist in 1 SQL call.
        try:
            result = await asyncio.to_thread(
                store.fit_sag_map_from_corpus,
                app.get("arm_id", "b601"), app["rig"].fingerprint, kp_spec,
                identify_mod.zeros_key(app["rig"]))
        except Exception as error:  # noqa: BLE001
            logging.warning("sag fit (PG) failed: %s", error)
            return web.json_response({"ok": False, "error": str(error)}, status=500)
        if result.get("ok") and result.get("map"):
            await asyncio.to_thread(identify_mod.save_sag_map, app["calib"], result["map"])
        return web.json_response(result, status=200 if result.get("ok") else 422)
    docs = []
    for directory in (app["telemetry_dir"], app["oracle_dir"]):
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                try:
                    docs.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue  # a torn log costs evidence, never the fit
    try:
        holds = identify_mod.sag_holds(docs, kp=sweep.kp_vector(kp_spec))
        result = identify_mod.fit_sag_map(
            holds, kp_key=kp_spec, rig_fingerprint=app["rig"].fingerprint,
            zeros_key=identify_mod.zeros_key(app["rig"]))
    except Exception as error:  # noqa: BLE001 - a fit must not kill the server
        logging.warning("sag fit failed: %s", error)
        return web.json_response({"ok": False, "error": str(error)}, status=500)
    if result["ok"]:
        identify_mod.save_sag_map(app["calib"], result["map"])
    return web.json_response(dict(result, holds=len(holds)),
                             status=200 if result["ok"] else 422)


def measure_stream_turn(app, calibration, frame=None, camera_key="cam1"):
    """Measure the turn against any configured base tag: the correction, in quarter turns.

    Returns `{"turns", "error_px", "size"}` or `None` when there is no rig, no
    marker, no visible tag, or the camera cannot be read.
    """
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)
    markers = _app_markers(app)
    rig = slot["rig"]
    if not markers or rig is None:
        return None
    import cv2  # noqa: F401  (the camera sources need it, and so does the detector)

    cache_key = "measured_turn2" if cam_key == "cam2" else "measured_turn"
    if frame is None:
        cache = app.get(cache_key)
        if cache and (time.time() - cache.get("at", 0.0)) < 30.0:
            return cache
        if not slot["camera"]:
            return None
        try:
            eye = camera_mod.open_source(slot["camera"])
            try:
                frame = eye.read()
            finally:
                eye.close()
        except Exception as error:  # a hint must never break the caller
            logging.info("stream turn (%s) not measured: %s", cam_key, error)
            return None

    by_id = {(base_marker.MARKER_ID if m.get("id") is None else int(m["id"])): m for m in markers}
    size = (int(frame.shape[1]), int(frame.shape[0]))
    if calib_mod.turns_for_shapes(calibration.image_size, size) == 0:
        measured = {"turns": 0, "error_px": 0.0, "size": list(size), "at": time.time()}
        if size != (int(calibration.image_size[0]), int(calibration.image_size[1])):
            try:
                scaled = calibration.rescaled(size)
                hits = base_marker.detect_all(frame, marker_ids=list(by_id.keys()))
                if hits:
                    hit = hits[0]
                    matched = by_id[hit["id"]]
                    centre = np.asarray(hit["corners"], dtype=float).reshape(-1, 2).mean(axis=0)
                    predicted = np.asarray(locator.project(scaled.K, rig.T_base_cam,
                                                           np.asarray(matched["at"], dtype=float)),
                                           dtype=float)
                    measured["error_px"] = float(np.linalg.norm(predicted - centre))
            except Exception as error:      # noqa: BLE001 - a hint must never break the caller
                logging.info("stream turn (%s) tag check skipped: %s", cam_key, error)
        app[cache_key] = measured
        return measured
    try:
        hits = base_marker.detect_all(frame, marker_ids=list(by_id.keys()))
        if not hits:
            raise base_marker.MarkerError("no configured base marker detected")
        hit = hits[0]
        matched = by_id[hit["id"]]
        centre = np.asarray(hit["corners"], dtype=float).reshape(-1, 2).mean(axis=0)
        upright_size = (size[1], size[0])
        scaled = calibration.rescaled(upright_size)
        predicted = np.asarray(locator.project(scaled.K, rig.T_base_cam,
                                               np.asarray(matched["at"], dtype=float)),
                               dtype=float)
    except Exception as error:
        logging.info("stream turn (%s) not measured: %s", cam_key, error)
        return None
    best = None
    for turn in (1, 3):
        placed = np.asarray(calib_mod.map_pixel(predicted[0], predicted[1],
                                                upright_size,
                                                (4 - turn) % 4),
                            dtype=float)
        error = float(np.linalg.norm(placed - centre))
        if best is None or error < best["error_px"]:
            best = {"turns": turn, "error_px": error}
    best["size"] = list(size)
    best["at"] = time.time()
    app[cache_key] = best
    logging.info("stream turn (%s) measured: %d quarter turn(s), tag error %.1f px",
                 cam_key, best["turns"], best["error_px"])
    return best


def stream_turn(app, calibration, frame_size=None, camera_key="cam1"):
    """Quarter turns to apply to the stream to reach the calibration grid."""
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)

    def consistent(turn):
        if frame_size is None:
            return True
        swapped = calib_mod.swapped_shape(calibration.image_size, frame_size)
        return swapped == (int(turn) % 2 == 1)

    measured = slot["measured_turn"]
    if measured and measured.get("turns") is not None:
        turn = int(measured["turns"]) % 4
        return turn if consistent(turn) else None
    orientation = slot["stream_orientation"] or {}
    angle = orientation.get("angle")
    calib_deg = (calibration.raw or {}).get("orientation_deg")
    if angle is None or calib_deg is None:
        return None
    turn = int(round((float(angle) - float(calib_deg)) / 90.0)) % 4
    return turn if consistent(turn) else None


def marker_from_still(app, frame, q=None, commit=True, camera_key="cam1", turn_override=None):
    """Solve a fixed camera (`cam1` or `cam2`) from any configured base tag(s) in one still."""
    cam_key = _normalize_cam(camera_key)
    slot = _cam_slot(app, cam_key)
    if app.get("calibrating") and cam_key == "cam1":
        return {"marker": {"detected": None,
                           "error": "a calibration sweep is running; the tag was not read"}}
    try:
        calibration_path = _resolve_cam_calibration(app, cam_key)
        base = calib_mod.load(calibration_path)
        frame_size = (frame.shape[1], frame.shape[0])
        if turn_override is not None and calib_mod.swapped_shape(base.image_size, frame_size) == (int(turn_override) % 2 == 1):
            turn = int(turn_override) % 4
        else:
            turn = stream_turn(app, base, frame_size, camera_key=cam_key)
        frame, calibration, turn = locator.upright_frame(
            calibration_path, frame, turn)
    except (calib_mod.CalibError, web.HTTPException) as error:
        return {"marker": {
            "detected": None,
            "error": "the tag needs intrinsics at this size: %s"
                     % (getattr(error, "text", None) or error)}}
    markers = _app_markers(app)
    if not markers:
        return {"marker": {"detected": None, "error": "no base marker configured"}}
    try:
        run = auto_calibrate.solve_marker(
            frame, calibration, markers, plane_z=float(app["plane_z"]),
            mount=slot["mount"])
    except base_marker.MarkerError as error:
        return {"marker": {"detected": False, "error": str(error)}}
    except auto_calibrate.AutoError as error:
        return {"marker": {"detected": None, "error": str(error)}}

    if commit:
        rig_path = app["calib"] / ("extrinsics-%s.json" % run.rig.mount)
        _rig, _verdict, written = auto_calibrate.commit_marker(
            run, calibration, rig_path, frame=frame, q=q)
    else:
        written = None
    report = auto_calibrate.marker_report(run, written)
    report["camera"] = cam_key
    report["turns"] = turn                    # what the solve had to undo
    if turn:
        report["note"] = ("the still was turned back by %d quarter turn(s) before "
                          "the solve" % turn)
    return report


class UprightEye:
    """A camera source whose frames are turned back to the calibration's grid.

    The sweep reads many frames and measures tip pixels and the tag in all of
    them; if the stream is a quarter turn from the calibration, they all have to
    be turned the same way, or the fit mixes two grids.
    """

    def __init__(self, eye, turns):
        self.eye = eye
        self.turns = int(turns) % 4

    def read(self, *args, **kwargs):
        frame = self.eye.read(*args, **kwargs)
        return locator.rotate_image(frame, self.turns) if self.turns else frame

    def close(self):
        self.eye.close()


def _pg_mirror_rig(app, rig):
    mirror = app.get("pg_mirror")
    if mirror is not None and rig is not None:
        try:
            # The witness reference frame is evidence too: store it as a blob so
            # the scratch cache can be rematerialized after a wipe (§8 flatten).
            witness_sha = None
            record = getattr(rig, "witness", None) or {}
            image = record.get("image")
            base = Path(app.get("extrinsics_path") or ".").resolve().parent
            if image:
                wpath = Path(image)
                if not wpath.is_absolute():
                    wpath = base / wpath
                if wpath.is_file():
                    witness_sha = mirror.store.put_blob(wpath.read_bytes(), "still")
            mirror.mirror_rig(rig, witness_sha=witness_sha)
        except Exception as exc:  # noqa: BLE001 - mirror never breaks the rig path (§8.4)
            logging.warning("rig mirror failed: %s", exc)


def _pg_mirror_sag(app, map_doc):
    mirror = app.get("pg_mirror")
    if mirror is not None:
        try:
            mirror.mirror_sag(app.get("arm_id", "b601"), map_doc)
        except Exception as exc:  # noqa: BLE001
            logging.warning("sag mirror failed: %s", exc)


def _accuracy_map(app):
    """The accuracy envelope: PG-only in PG mode (the cells are the record);
    the file map only in file mode."""
    store = app.get("pg_store")
    rig = app.get("rig")
    if store is not None and rig is not None:
        try:
            return store.read_accuracy_map(app.get("arm_id", "b601"), rig.fingerprint)
        except Exception as exc:  # noqa: BLE001
            logging.warning("accuracy map PG read failed: %s", exc)
            return {}
    return identify_mod.load_accuracy_map(app["accuracy_map_path"])


def _load_active_rig(app):
    """Reconstruct the active rig from PG (lossless rig_doc); None if absent/error.

    Materializes the rig doc + witness frame into the scratch calib cache so the
    file-based consumers (witness.load_for, the trace manifest's rig copy) work
    after a cache wipe. PG remains the system of record."""
    store = app.get("pg_store")
    if store is None:
        return None
    try:
        row = store.read_active_rig_row(app.get("pg_workspace", "default"))
        if row is None or row["rig_doc"] is None:
            return None
        doc = row["rig_doc"]
        rig = extrinsics.Rig.from_dict(doc)
        calib = Path(app["calib"])
        calib.mkdir(parents=True, exist_ok=True)
        (calib / "extrinsics-fixed.json").write_text(json.dumps(doc), encoding="utf-8")
        record = getattr(rig, "witness", None) or {}
        image = record.get("image")
        if image and row["witness_sha"]:
            data = store.get_blob(row["witness_sha"])
            name = Path(image).name
            (calib / name).write_bytes(data)
            if Path(image).is_absolute():
                Path(image).parent.mkdir(parents=True, exist_ok=True)
                Path(image).write_bytes(data)
        return rig
    except Exception as exc:  # noqa: BLE001
        logging.warning("PG rig load failed: %s", exc)
        return None


def grab_one(app, camera_url=None, commit=True, camera_key="cam1", frame=None, turn_override=None):
    """One still from a fixed camera (`cam1` or `cam2`), plus the pose the click path needs."""
    import cv2

    cam_key = _normalize_cam(camera_key)
    if frame is None:
        eye = camera_mod.open_source(camera_url)
        try:
            frame = eye.read()
        finally:
            eye.close()
    size = [int(frame.shape[1]), int(frame.shape[0])]

    def save_capture(pose):
        capture_id = new_capture_id()
        record = {"id": capture_id, "pose": pose, "captured_at": utc_now(),
                  "source": "capture-pose", "camera": cam_key}
        if pose is None:
            record["pose_note"] = "not read: the base tag solved the camera"
        meta = {"purpose": "extrinsics", "camera": cam_key, "image_size": size, "server": record}
        mirror = app.get("pg_mirror")
        if mirror is not None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise auto_calibrate.AutoError("cannot encode the capture frame")
            mirror.mirror_capture(capture_id, meta, buf.tobytes(),
                                  kind="calibration", image_size=size)
            return capture_id
        directory = Path(app["captures"]) / capture_id
        directory.mkdir(parents=True, exist_ok=False)
        cv2.imwrite(str(directory / "frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return capture_id

    marker_payload = None
    if _app_markers(app):
        # The tag path first: no arm pose, no motor read, no sweep.
        marker_payload = marker_from_still(
            app, frame, q=None, commit=commit, camera_key=cam_key,
            turn_override=turn_override)
        if marker_payload.get("written") or (
                not commit and (marker_payload.get("marker") or {}).get("detected")):
            capture_id = save_capture(None)
            payload = {"ok": True, "id": capture_id, "camera": cam_key,
                       "image_url": "/captures/%s/frame.jpg" % capture_id,
                       "image_size": size, "pose": None}
            payload.update(marker_payload)
            payload["ok"] = True
            return payload

    # For a browser-supplied still that didn't see the tag, report cleanly without stalling on /pose.
    if camera_url is None:
        payload = {"ok": False, "camera": cam_key, "image_size": size}
        if marker_payload is not None:
            payload.update(marker_payload)
        payload["error"] = ((marker_payload or {}).get("marker") or {}).get("error") or (
            "base tag not detected in frame")
        return payload

    # The tap path: record where the arm actually was, and that it held still.
    arm = auto_calibrate.ArmGateway(app["planner"], app["planner_token"])
    first = arm.pose()
    time.sleep(0.2)
    second = arm.pose()
    moved = max(abs(float(a) - float(b)) for a, b in zip(first["q"], second["q"]))
    if moved > 0.01:
        raise auto_calibrate.AutoError(
            "the arm moved while the frame was taken (%.0f mrad): hold it still and capture "
            "again" % (1000.0 * moved))

    capture_id = save_capture(first)
    payload = {"ok": True, "id": capture_id, "camera": cam_key,
               "image_url": "/captures/%s/frame.jpg" % capture_id,
               "image_size": size, "pose": first}
    if marker_payload is not None:
        payload.update(marker_payload)
        payload["ok"] = True
    return payload


async def handle_capture_pose(request: web.Request) -> web.Response:
    """`POST /capture/pose` -- one still; the tag solve first, the pose if needed.

    Accepts optional `camera: "cam1" | "cam2"` (or legacy camera URL) and optional
    `frame_b64` so the workstation can fit Cam 1 or Cam 2 directly from a live still.
    """
    import cv2

    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}

    raw_cam = body.get("camera")
    if raw_cam and _is_camera_url(raw_cam):
        cam_key = "cam1"
        camera_url = str(raw_cam)
    else:
        cam_key = _normalize_cam(raw_cam)
        slot = _cam_slot(app, cam_key)
        camera_url = body.get("camera_url") or slot["camera"]

    frame = None
    frame_b64 = body.get("frame_b64")
    if isinstance(frame_b64, str) and frame_b64.strip():
        payload_b64 = frame_b64.split(",", 1)[1] if "," in frame_b64 else frame_b64
        try:
            raw_bytes = base64.b64decode(payload_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:  # noqa: BLE001
            raise web.HTTPBadRequest(text="invalid frame_b64: %s" % exc) from exc
        if frame is None:
            raise web.HTTPBadRequest(text="could not decode frame_b64")
        camera_url = None
    else:
        if camera_url:
            check_camera_override(app, camera_url)
        if not camera_url:
            raise web.HTTPUnprocessableEntity(
                text="no camera (%s): set REBOT_CAMERA%s or pass frame_b64"
                     % (cam_key, "_2" if cam_key == "cam2" else ""))

    turn_override = body.get("turn")
    if turn_override is not None:
        try:
            turn_override = int(turn_override) % 4
        except (TypeError, ValueError):
            turn_override = None

    try:
        payload = await asyncio.to_thread(
            grab_one, app, camera_url, True, cam_key, frame, turn_override)
    except (auto_calibrate.AutoError, camera_mod.CameraError) as error:
        return web.json_response({"ok": False, "camera": cam_key, "error": str(error)}, status=422)

    written = payload.get("written")
    if written:
        try:
            rig = extrinsics.load_rig(written)
        except extrinsics.ExtrinsicsError as error:
            logging.warning("the tag wrote %s but it could not be loaded: %s", written, error)
        else:
            wit = None
            try:
                wit = witness.load_for(rig, Path(written).parent)
            except witness.WitnessError as error:
                logging.warning("the tag rig (%s) has no usable witness: %s", cam_key, error)
            if cam_key == "cam2":
                app["rig2"] = rig
                app["measured_turn2"] = None
                app["extrinsics_path2"] = written
                app["witness2"] = wit
            else:
                app["rig"] = rig
                app["measured_turn"] = None
                app["extrinsics_path"] = written
                app["witness"] = wit
                await asyncio.to_thread(_pg_mirror_rig, app, rig)
        app["last_calibration"] = {"state": "ok", "at": utc_now(),
                                   "camera": cam_key,
                                   "method": "base-marker",
                                   "verification": payload.get("verification")}
        logging.info("the base tag solved the rig (%s): %s", cam_key, written)
    elif (payload.get("marker") or {}).get("detected"):
        app["last_calibration"] = {"state": "refused", "at": utc_now(),
                                   "camera": cam_key,
                                   "method": "base-marker",
                                   "verification": payload.get("verification")}
    status_code = 200 if payload.get("ok", True) else 422
    return web.json_response(payload, status=status_code)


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


async def trace_prune_loop(app):
    """Retention sweep once a day (§3); off the loop, and never fatal."""
    while True:
        try:
            await asyncio.to_thread(app["traces"].prune)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - retention must not kill the server
            logging.warning("trace prune failed: %s", exc)
        await asyncio.sleep(86400)


async def recordings_ingest_loop(app):
    """Sweep ONLY orphaned MediaMTX segments into PG; never race active recordings.

    Active executions and coverage sweeps own and unlink their own segments via
    workflow_service._ingest_recording / _finish_coverage_recording. This loop
    waits until a file's mtime is older than the maximum play budget before
    sweeping it as an orphan, eliminating the mid-trajectory deletion race (C6).
    """
    mirror = app.get("pg_mirror")
    rec_dir = app.get("recordings")
    orphan_age_s = max(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900")) + 60.0, 180.0)
    seen = set()
    while True:
        try:
            if mirror is not None and rec_dir is not None and rec_dir.is_dir():
                now = time.time()
                for mp4 in sorted(rec_dir.rglob("*.mp4")):
                    key = str(mp4)
                    if key in seen:
                        continue
                    try:
                        st = mp4.stat()
                    except OSError:
                        continue
                    if (now - st.st_mtime) < orphan_age_s:
                        continue  # may belong to an in-flight execution or sweep
                    ep = "rec-" + mp4.stem
                    await asyncio.to_thread(
                        mirror.mirror_recording, ep, mp4, app.get("arm_id", "b601"))
                    try:
                        await asyncio.to_thread(mp4.unlink)
                        seen.add(key)
                    except OSError:
                        pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logging.warning("recordings ingest failed: %s", exc)
        await asyncio.sleep(60)


async def on_startup(app: web.Application):
    app["client"] = ClientSession()
    if app.get("llm_url") and not app["llm_context"]["tokens"]:
        # Do not hold up the listener; health (and the page) uses the result as
        # soon as the probe returns.
        app["llm_context_task"] = asyncio.create_task(ensure_llm_context(app))
    if app.get("traces") is not None:
        app["trace_prune_task"] = asyncio.create_task(trace_prune_loop(app))
    if app.get("pg_mirror") is not None:
        app["recordings_ingest_task"] = asyncio.create_task(recordings_ingest_loop(app))


async def on_cleanup(app: web.Application):
    task = app.get("llm_context_task")
    if task is not None:
        task.cancel()
    task = app.get("trace_prune_task")
    if task is not None:
        task.cancel()
    task = app.get("recordings_ingest_task")
    if task is not None:
        task.cancel()
    await app["client"].close()
    store = app.get("pg_store")
    if store is not None:
        await asyncio.to_thread(store.close)


async def handle_favicon(request: web.Request) -> web.Response:
    return web.Response(status=204)


# --------------------------------------------------------------------------- #
# Saved Execution Library (Skills & Composed Tasks)
# --------------------------------------------------------------------------- #

def _current_rig_fingerprint(app) -> str | None:
    rig = app.get("rig")
    if rig is None:
        return None
    fp = getattr(rig, "fingerprint", None) or getattr(rig, "calib_fingerprint", None)
    return str(fp) if fp else None


def _remember_plan(app, plan_id: str, targets, options, *, arm_id: str | None = None) -> None:
    cache = app.get("recent_plans")
    if cache is None:
        return
    cache[plan_id] = {
        "targets": json.loads(json.dumps(targets)),
        "options": json.loads(json.dumps(options)),
        "rig_fingerprint": _current_rig_fingerprint(app),
        "arm_id": str(arm_id or app.get("arm_id", "b601")),
    }
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


def _remember_plan_group(app, group_id: str, sync_mode: str, frame: str,
                         prepared_by_arm: dict, payload: dict) -> None:
    cache = app.get("recent_plan_groups")
    if cache is None:
        return
    arms_spec = {}
    for aid, prep in prepared_by_arm.items():
        arms_spec[aid] = {
            "targets": json.loads(json.dumps(prep["planner_targets"])),
            "options": json.loads(json.dumps(prep["plan_options"])),
            "gripper": prep["plan_req"].get("gripper", "alternate"),
        }
    cache[group_id] = {
        "group_id": group_id,
        "sync": sync_mode,
        "frame": frame,
        "arms": arms_spec,
        "plans": dict(payload.get("plans") or {}),
        "rig_fingerprint": _current_rig_fingerprint(app),
    }
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


def _remember_execution(app, exec_id: str, *, ok: bool, executed: bool,
                        effect=None, verdict=None, thumbnail_bytes=None) -> None:
    cache = app.get("recent_executions")
    if cache is None or not exec_id:
        return
    cache[exec_id] = {
        "exec_id": exec_id,
        "ok": bool(ok),
        "executed": bool(executed),
        "effect": effect,
        "verdict": verdict,
        "thumbnail_bytes": thumbnail_bytes,
    }
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


def _load_execution_source(app, exec_id: str) -> dict | None:
    """Resolve targets, options, status, and thumbnail for a past execution (RAM -> PG -> file)."""
    rec_exec = (app.get("recent_executions") or {}).get(exec_id)
    rec_plan = (app.get("recent_plans") or {}).get(exec_id)
    if rec_plan is not None:
        return {
            "exec_id": exec_id,
            "targets": rec_plan["targets"],
            "options": rec_plan["options"],
            "rig_fingerprint": rec_plan.get("rig_fingerprint"),
            "arm_id": rec_plan.get("arm_id", app.get("arm_id", "b601")),
            "executed": bool(rec_exec and rec_exec.get("executed")),
            "ok": bool(rec_exec and rec_exec.get("ok")),
            "effect": rec_exec.get("effect") if rec_exec else None,
            "verdict": rec_exec.get("verdict") if rec_exec else None,
            "thumbnail_bytes": rec_exec.get("thumbnail_bytes") if rec_exec else None,
            "thumbnail_sha": None,
        }

    store = app.get("pg_store")
    if store is not None:
        try:
            with store.conn() as c:
                ex_row = c.execute(
                    "SELECT * FROM evidence.execution WHERE exec_id=%s", (exec_id,)
                ).fetchone()
                plan_row = c.execute(
                    "SELECT * FROM evidence.plan WHERE plan_id=%s", (exec_id,)
                ).fetchone()
                still_row = c.execute(
                    "SELECT sha256 FROM evidence.still WHERE episode_id=%s "
                    "ORDER BY CASE purpose WHEN 'post' THEN 0 WHEN 'pre' THEN 1 ELSE 2 END, id DESC LIMIT 1",
                    ("exec-" + exec_id,),
                ).fetchone()
            if plan_row is not None:
                plan_doc = json.loads(store.read_plan_blob(exec_id))
                cap = plan_doc.get("capture") or {}
                targets = cap.get("targets") or []
                opts = {}
                if plan_doc.get("tool_axis"):
                    opts["tool_axis"] = plan_doc["tool_axis"]
                if plan_doc.get("entry"):
                    opts["entry"] = plan_doc["entry"]
                status_str = str((ex_row or {}).get("status") or "").lower()
                executed = ex_row is not None and status_str in ("completed", "done", "ok", "succeeded")
                return {
                    "exec_id": exec_id,
                    "targets": targets,
                    "options": opts,
                    "rig_fingerprint": ((cap.get("rig") or {}).get("fingerprint")
                                        or _current_rig_fingerprint(app)),
                    "arm_id": str((ex_row or {}).get("arm_id") or plan_row.get("arm_id") or app.get("arm_id", "b601")),
                    "executed": executed,
                    "ok": executed,
                    "effect": None,
                    "verdict": None,
                    "thumbnail_bytes": None,
                    "thumbnail_sha": still_row["sha256"] if still_row else None,
                }
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG lookup for execution %s failed: %s", exec_id, exc)

    # File-mode fallback: check out/<exec_id>.json + oracle/<exec_id>.json
    out_file = Path(app["out_dir"]) / (exec_id + ".json")
    if out_file.is_file():
        try:
            plan_doc = json.loads(out_file.read_text(encoding="utf-8"))
            cap = plan_doc.get("capture") or {}
            targets = cap.get("targets") or []
            opts = {}
            if plan_doc.get("tool_axis"):
                opts["tool_axis"] = plan_doc["tool_axis"]
            if plan_doc.get("entry"):
                opts["entry"] = plan_doc["entry"]
            oracle_file = Path(app["oracle_dir"]) / (exec_id + ".json")
            oracle_doc = json.loads(oracle_file.read_text(encoding="utf-8")) if oracle_file.is_file() else None
            executed = bool((rec_exec and rec_exec.get("executed")) or oracle_doc is not None)
            return {
                "exec_id": exec_id,
                "targets": targets,
                "options": opts,
                "rig_fingerprint": _current_rig_fingerprint(app),
                "arm_id": app.get("arm_id", "b601"),
                "executed": executed,
                "ok": executed,
                "effect": rec_exec.get("effect") if rec_exec else None,
                "verdict": (oracle_doc or {}).get("verdict"),
                "thumbnail_bytes": rec_exec.get("thumbnail_bytes") if rec_exec else None,
                "thumbnail_sha": None,
            }
        except (OSError, json.JSONDecodeError):
            pass
    return None


async def _replay_sequence_spec(
    app,
    targets: list[dict],
    options: dict,
    *,
    execute: bool,
    sid: str = "",
    arm_id: str = "b601",
) -> tuple[int, dict]:
    """Re-plan a world-frame target spec via `/plan` and optionally execute it."""
    arm_id = str(arm_id or "b601").strip() or "b601"
    body = {"targets": targets, "options": dict(options or {}), "arm": arm_id}
    prepared, err_422 = _prepare_arm_sequence_body(app, body, arm_id=arm_id, frame="world")
    if err_422 is not None:
        return 422, err_422

    planner_targets = prepared["planner_targets"]
    plan_options = prepared["plan_options"]
    plan_req = prepared["plan_req"]
    if arm_id == "b601":
        # Preserve exact legacy /plan payload shape for B601 single-arm replays.
        plan_req.pop("arm", None)

    p_status, plan_payload = await planner_call(app, "/plan", plan_req, timeout=300, sid=sid)
    if p_status != 200 or not plan_payload.get("id"):
        return p_status, {
            "ok": False, "stage": "plan", "arm": arm_id,
            "error": plan_payload.get("error", "replay plan failed"),
            **({"advice": plan_payload["advice"]} if isinstance(plan_payload.get("advice"), dict) else {}),
        }

    plan_id = str(plan_payload["id"])
    _remember_plan(app, plan_id, planner_targets, plan_options, arm_id=arm_id)
    can_execute = bool(app["execute"] and plan_payload.get("execute", True))
    if not execute:
        return 200, {
            "ok": True,
            "plan": plan_payload,
            "plan_id": plan_id,
            "executed": False,
            "can_execute": can_execute,
        }
    if not app["execute"]:
        return 403, {
            "ok": False, "stage": "execute", "plan_id": plan_id, "executed": False,
            "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)",
        }

    workflow_url = app.get("workflow_url")
    store = app.get("pg_store")
    has_custom_grip = (
        body.get("gripper_force_profile") is not None
        or body.get("gripper_max_torque") is not None
        or bool(body.get("probe"))
    )
    if store is not None and workflow_url and CAPTURE_ID.match(plan_id) and not has_custom_grip:
        substrate_dir = str(ROOT / "substrate")
        if substrate_dir not in sys.path:
            sys.path.insert(0, substrate_dir)
        import execute_workflow
        episode = "exec-" + plan_id
        play_timeout_s = int(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900")))
        receipt = await asyncio.to_thread(
            execute_workflow.start_execute_workflow,
            store, plan_id, plan_id, app.get("arm_id", "b601"), episode,
            workflow_url, app.get("pg_workspace", "default"),
            timeout_s=60, play_timeout_s=play_timeout_s,
            poll_s=2, await_s=max(600, play_timeout_s + 120),
            label="execute_oracle",
        )
        out = receipt.get("receipt") or {}
        executed_ok = bool(out.get("ok")) and bool(out.get("executed"))
        gv = (out.get("doc") or {}).get("grasp_verification")
        effect = oracle_vision.summarize_effect(gv)
        _remember_execution(app, plan_id, ok=executed_ok, executed=bool(out.get("executed")),
                            effect=effect, verdict=out.get("verdict"))
        return (200 if executed_ok else 502), {
            "ok": executed_ok,
            "plan": plan_payload,
            "plan_id": plan_id,
            "executed": bool(out.get("executed")),
            "grasp_missed": bool(out.get("grasp_missed")),
            "effect": effect,
            "error": None if executed_ok else (out.get("error") or "execution failed"),
        }

    e_status, e_payload = await planner_call(app, "/execute", {"id": plan_id}, timeout=360, sid=sid)
    executed_ok = bool(e_status == 200 and e_payload.get("ok") and e_payload.get("executed"))
    effect = e_payload.get("effect") or oracle_vision.summarize_effect(None)
    _remember_execution(app, plan_id, ok=executed_ok, executed=executed_ok, effect=effect)
    return (200 if executed_ok else (e_status if e_status >= 400 else 502)), {
        "ok": executed_ok,
        "plan": plan_payload,
        "plan_id": plan_id,
        "executed": executed_ok,
        "grasp_missed": bool(e_payload.get("grasp_missed")),
        "effect": effect,
        "error": None if executed_ok else (e_payload.get("error") or "execution failed"),
    }


async def _replay_group_spec(
    app,
    arms_spec: dict[str, dict],
    *,
    sync_mode: str = "simultaneous",
    min_clearance_m: float = 0.015,
    execute: bool,
    sid: str = "",
) -> tuple[int, dict]:
    """Re-plan a multi-arm group spec via `/plan_group` and optionally execute it."""
    planner_arms = {}
    prepared_by_arm = {}
    for arm_id, arm_spec in arms_spec.items():
        prepared, err_422 = _prepare_arm_sequence_body(
            app,
            {
                "targets": list(arm_spec.get("targets") or []),
                "options": dict(arm_spec.get("options") or {}),
                "gripper": arm_spec.get("gripper") or "alternate",
                "arm": arm_id,
            },
            arm_id=str(arm_id),
            frame="world",
        )
        if err_422 is not None:
            return 422, err_422
        planner_arms[str(arm_id)] = prepared["plan_req"]
        prepared_by_arm[str(arm_id)] = prepared

    p_status, plan_payload = await planner_call(app, "/plan_group", {
        "arms": planner_arms,
        "sync": sync_mode,
        "frame": "world",
        "min_clearance_m": float(min_clearance_m),
    }, timeout=300, sid=sid)
    if p_status != 200 or not plan_payload.get("group_id"):
        out = {
            "ok": False, "stage": "plan_group",
            "error": plan_payload.get("error", "group replay plan failed"),
        }
        if isinstance(plan_payload.get("inter_arm"), dict):
            out["inter_arm"] = plan_payload["inter_arm"]
        return p_status, out

    group_id = str(plan_payload["group_id"])
    _remember_plan_group(app, group_id, sync_mode, "world", prepared_by_arm, plan_payload)
    can_execute = bool(app["execute"] and plan_payload.get("execute", True))
    if not execute:
        return 200, {
            "ok": True,
            "group_id": group_id,
            "sync": plan_payload.get("sync", sync_mode),
            "plans": plan_payload.get("plans") or {},
            "summaries": plan_payload.get("summaries") or {},
            "inter_arm": plan_payload.get("inter_arm"),
            "executed": False,
            "can_execute": can_execute,
        }
    if not can_execute:
        return 403, {
            "ok": False,
            "group_id": group_id,
            "executed": False,
            "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)",
        }

    e_status, e_payload = await planner_call(
        app, "/execute_group", {"group_id": group_id}, timeout=360, sid=sid
    )
    executed_ok = bool(e_status == 200 and e_payload.get("ok") and e_payload.get("executed"))
    effect = e_payload.get("effect") or oracle_vision.summarize_effect(None)
    _remember_execution(app, group_id, ok=executed_ok, executed=executed_ok, effect=effect)
    return (200 if executed_ok else (e_status if e_status >= 400 else 502)), {
        "ok": executed_ok,
        "group_id": group_id,
        "sync": e_payload.get("sync", sync_mode),
        "plans": plan_payload.get("plans") or {},
        "summaries": plan_payload.get("summaries") or {},
        "inter_arm": plan_payload.get("inter_arm"),
        "arms": e_payload.get("arms"),
        "rendezvous_states": e_payload.get("rendezvous_states"),
        "executed": executed_ok,
        "effect": effect,
        "error": None if executed_ok else (e_payload.get("error") or "group execution failed"),
    }


async def handle_home(request: web.Request) -> web.Response:
    """`POST /home` -- safely lift and fold SO-101 back to its resting home pose."""
    app = request.app
    body = {}
    try:
        raw = await request.text()
        if raw.strip():
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                body = parsed
    except (json.JSONDecodeError, ValueError) as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await planner_call(app, "/home", body, timeout=120, sid=sid)
    return web.json_response(payload, status=status)


async def handle_runtime_tools(request: web.Request) -> web.Response:
    """`GET /runtime/tools` -- single-source runtime tool schemas & probe protocol rules."""
    return web.json_response(runtime_tools.runtime_tools_manifest())


async def handle_priors_get(request: web.Request) -> web.Response:
    """`GET /priors` -- query calibrated physical object priors from planner/substrate."""
    app = request.app
    qs = request.query_string
    path = "/priors" + (("?" + qs) if qs else "")
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await planner_call(app, path, None, timeout=30, method="GET", sid=sid)
    return web.json_response(payload, status=status)


async def handle_priors_post(request: web.Request) -> web.Response:
    """`POST /priors` -- persist calibrated physical object prior."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await planner_call(app, "/priors", body, timeout=30, sid=sid)
    return web.json_response(payload, status=status)


_MCP_ALLOWED_OPTIONS = frozenset({
    "tool_axis", "entry", "min_z", "yaw", "approach",
    "hold_s", "close_width_mm", "unpark_j2", "unpark_j3", "unpark_s", "no_return",
})


def _resolve_mcp_tip_offset(app: web.Application, raw_tip_off, *, arm: str = "b601") -> float:
    host_tip = 0.0 if arm == "so101" else float(app["tip_m"])
    if raw_tip_off is None:
        return host_tip
    if isinstance(raw_tip_off, bool) or not isinstance(raw_tip_off, (int, float)):
        raise ValueError("'tip_offset_m' must be a finite number in metres")
    tip_off = float(raw_tip_off)
    if not math.isfinite(tip_off) or tip_off < host_tip - 1e-9 or tip_off > 0.50:
        raise ValueError(
            f"'tip_offset_m' must be in [{host_tip:.4f}, 0.5000] m (cannot shorten calibrated host tip_m)"
        )
    return tip_off


async def _dispatch_mcp_tool(app: web.Application, sid: str, name: str, args: dict) -> tuple[bool, dict]:
    """Execute one runtime MCP tool against the planner while enforcing host execute gates."""
    if name == "bench_health":
        status, payload = await planner_call(app, "/health", None, timeout=15, method="GET", sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "get_arm_pose":
        arm = str(args.get("arm") or "b601").strip().lower()
        if arm not in ("b601", "so101"):
            return False, {"ok": False, "error": f"'arm' must be 'b601' or 'so101' (got {arm!r})"}
        path = "/pose?" + urllib.parse.urlencode({"arm": arm})
        status, payload = await planner_call(app, path, None, timeout=20, method="GET", sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "lookup_object_prior":
        params = {}
        if args.get("object_key"):
            params["object_key"] = str(args["object_key"])
        if args.get("cap_diameter_mm") is not None:
            params["cap_diameter_mm"] = str(args["cap_diameter_mm"])
        if args.get("tolerance_mm") is not None:
            params["tolerance_mm"] = str(args["tolerance_mm"])
        qs = urllib.parse.urlencode(params)
        path = "/priors" + (("?" + qs) if qs else "")
        status, payload = await planner_call(app, path, None, timeout=20, method="GET", sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "save_object_prior":
        status, payload = await planner_call(app, "/priors", args, timeout=20, sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    if name == "plan_and_execute_twist":
        if not isinstance(args.get("execute"), bool):
            return False, {"ok": False, "error": "'execute' must be a boolean (true or false)"}
        execute = args["execute"] is True
        if execute and not app["execute"]:
            return False, {"ok": False, "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)"}
        if execute and args.get("pose") is not None:
            return False, {"ok": False, "error": "'pose' override is only allowed for dry-run planning (execute=false)"}
        try:
            tip_off = _resolve_mcp_tip_offset(app, args.get("tip_offset_m"), arm="b601")
        except ValueError as exc:
            return False, {"ok": False, "error": str(exc)}
        target = {
            "tip": args.get("tip"),
            "action": "twist",
            "twist_deg": args.get("twist_deg"),
            "twist_open_width_mm": args.get("twist_open_width_mm", 55.0),
            "twist_rewind_lift_mm": args.get("twist_rewind_lift_mm", 30.0),
        }
        for opt_k in ("twist_step_deg", "twist_lift_mm", "twist_probe_lift_mm", "twist_release", "close_width_mm", "yaw_deg"):
            if args.get(opt_k) is not None:
                target[opt_k] = args[opt_k]
        plan_req = {
            "targets": [target],
            "tip_offset_m": tip_off,
            "gripper": "alternate",
            "options": {"tool_axis": "x+", "approach": 0.06, "min_z": float(app["vertical_min_z"])},
        }
        if args.get("partner_static_q") is not None:
            plan_req["partner_static_q"] = args["partner_static_q"]
        if args.get("pose") is not None:
            plan_req["pose"] = args["pose"]
        p_status, p_pay = await planner_call(app, "/plan", plan_req, timeout=120, sid=sid)
        if p_status != 200 or not p_pay.get("ok"):
            return False, p_pay
        if not execute:
            return True, {"ok": True, "executed": False, "plan": p_pay}
        exec_req = {"id": p_pay["id"]}
        if args.get("gripper_force_profile") is not None:
            exec_req["gripper_force_profile"] = args["gripper_force_profile"]
        if args.get("gripper_max_torque") is not None:
            exec_req["gripper_max_torque"] = args["gripper_max_torque"]
        e_status, e_pay = await planner_call(app, "/execute", exec_req, timeout=360, sid=sid)
        ok_exec = bool(e_status == 200 and e_pay.get("ok"))
        await trace_event(
            app, sid, "mcp_execute", tool=name, plan_id=p_pay["id"], status=e_status,
            ok=ok_exec, executed=bool(e_pay.get("executed")),
            probe_result=e_pay.get("probe_result"),
            error=e_pay.get("error"),
        )
        _remember_execution(app, p_pay["id"], ok=ok_exec, executed=bool(ok_exec and e_pay.get("executed")), effect=None)
        return (ok_exec, {"plan_id": p_pay["id"], **e_pay})

    if name == "plan_and_execute_grasp":
        if not isinstance(args.get("execute"), bool):
            return False, {"ok": False, "error": "'execute' must be a boolean (true or false)"}
        execute = args["execute"] is True
        if execute and not app["execute"]:
            return False, {"ok": False, "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)"}
        arm_name = str(args.get("arm") or "b601").strip().lower()
        if arm_name not in ("b601", "so101"):
            return False, {"ok": False, "error": f"'arm' must be 'b601' or 'so101' (got {arm_name!r})"}
        try:
            tip_off = _resolve_mcp_tip_offset(app, args.get("tip_offset_m"), arm=arm_name)
        except ValueError as exc:
            return False, {"ok": False, "error": str(exc)}
        raw_opts = args.get("options")
        if raw_opts is not None and not isinstance(raw_opts, dict):
            return False, {"ok": False, "error": "'options' must be an object"}
        opts = {}
        for k, v in (raw_opts or {}).items():
            if k not in _MCP_ALLOWED_OPTIONS:
                return False, {"ok": False, "error": f"option {k!r} is not allowed via MCP"}
            if isinstance(v, float) and not math.isfinite(v):
                return False, {"ok": False, "error": f"option {k!r} must be finite"}
            opts[k] = v
        axis = str(opts.get("tool_axis") or app.get("tool_axis") or "z-").strip()
        entry_val = opts.get("entry")
        entry_str = str(entry_val).strip().lower() if entry_val is not None else "auto"
        effective_vertical = (axis == "x+") and (entry_str in ("", "auto", "vertical"))
        floor_min_z = float(app["vertical_min_z"]) if effective_vertical else float(app["min_z"])
        raw_min_z = opts.get("min_z")
        if raw_min_z is None:
            opts["min_z"] = floor_min_z
        else:
            if isinstance(raw_min_z, bool) or not isinstance(raw_min_z, (int, float)):
                return False, {"ok": False, "error": "option 'min_z' must be a finite number"}
            min_z_f = float(raw_min_z)
            if not math.isfinite(min_z_f):
                return False, {"ok": False, "error": "option 'min_z' must be a finite number"}
            opts["min_z"] = max(min_z_f, floor_min_z)
        plan_req = {
            "targets": args.get("targets") or [],
            "tip_offset_m": tip_off,
            "gripper": args.get("gripper", "alternate"),
            "options": opts,
        }
        if args.get("arm"):
            plan_req["arm"] = arm_name
        if args.get("partner_static_q") is not None:
            plan_req["partner_static_q"] = args["partner_static_q"]
        p_status, p_pay = await planner_call(app, "/plan", plan_req, timeout=120, sid=sid)
        if p_status != 200 or not p_pay.get("ok"):
            return False, p_pay
        if not execute:
            return True, {"ok": True, "executed": False, "plan": p_pay}
        exec_req = {"id": p_pay["id"]}
        if args.get("arm"):
            exec_req["arm"] = arm_name
        if args.get("gripper_force_profile") is not None:
            exec_req["gripper_force_profile"] = args["gripper_force_profile"]
        if args.get("gripper_max_torque") is not None:
            exec_req["gripper_max_torque"] = args["gripper_max_torque"]
        e_status, e_pay = await planner_call(app, "/execute", exec_req, timeout=360, sid=sid)
        ok_exec = bool(e_status == 200 and e_pay.get("ok"))
        await trace_event(
            app, sid, "mcp_execute", tool=name, plan_id=p_pay["id"], status=e_status,
            ok=ok_exec, executed=bool(e_pay.get("executed")),
            probe_result=e_pay.get("probe_result"),
            error=e_pay.get("error"),
        )
        _remember_execution(app, p_pay["id"], ok=ok_exec, executed=bool(ok_exec and e_pay.get("executed")), effect=None)
        return (ok_exec, {"plan_id": p_pay["id"], **e_pay})

    if name == "home_arm":
        if not isinstance(args.get("execute"), bool):
            return False, {"ok": False, "error": "'execute' must be a boolean (true or false)"}
        execute = args["execute"] is True
        if execute and not app["execute"]:
            return False, {"ok": False, "error": "execution is disabled on this host (REBOT_EXECUTE=1 to allow it)"}
        home_arm = str(args.get("arm") or "so101").strip().lower()
        if home_arm != "so101":
            return False, {"ok": False, "error": f"home_arm only supports 'so101' (got {home_arm!r})"}
        req_body = {"arm": home_arm, "dry_run": not execute}
        if args.get("partner_static_q") is not None:
            req_body["partner_static_q"] = args["partner_static_q"]
        status, payload = await planner_call(app, "/home", req_body, timeout=120, sid=sid)
        ok_exec = bool(status == 200 and payload.get("ok"))
        if execute:
            await trace_event(
                app, sid, "mcp_execute", tool=name, plan_id=payload.get("id"), status=status,
                ok=ok_exec, executed=bool(payload.get("executed")),
                error=payload.get("error"),
            )
        return (ok_exec, payload)

    if name == "stop_arms":
        stop_ev = app.get("task_stop_event")
        if stop_ev is not None:
            stop_ev.set()
        req_body = {"arm": str(args.get("arm") or "all")}
        status, payload = await planner_call(app, "/stop", req_body, timeout=20, sid=sid)
        return (status == 200 and bool(payload.get("ok")), payload)

    return False, {"ok": False, "error": f"unknown tool: {name}"}


async def handle_mcp(request: web.Request) -> web.Response:
    """`POST /mcp` -- JSON-RPC 2.0 Streamable HTTP MCP server for external agent harnesses."""
    app = request.app
    try:
        raw_text = await request.text()
        body = vlm_boundary.strict_json_loads(raw_text)
    except (json.JSONDecodeError, vlm_boundary.VlmBoundaryError, UnicodeDecodeError) as exc:
        return web.json_response(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
            status=400,
        )
    sid = request.headers.get("X-Rebot-Session", "")
    resp = await runtime_tools.handle_mcp_rpc(
        body,
        call_tool_fn=lambda tool_name, tool_args: _dispatch_mcp_tool(app, sid, tool_name, tool_args),
    )
    if resp is None:
        return web.Response(status=202)
    return web.json_response(resp)


async def handle_stop(request: web.Request) -> web.Response:
    """Abort any active library task runner AND forward `/stop` to planner/edge."""
    app = request.app
    stop_ev = app.get("task_stop_event")
    if stop_ev is not None:
        stop_ev.set()
    body = {}
    try:
        raw = await request.text()
        if raw.strip():
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                body = parsed
    except (json.JSONDecodeError, ValueError):
        body = {}
    arm = str(body.get("arm") or "").strip()
    if not arm:
        arms_cfg = await _planner_arms(app)
        if len(arms_cfg) > 1:
            arm = "all"
    stop_req = {"arm": arm} if arm else {}
    sid = request.headers.get("X-Rebot-Session", "")
    status, payload = await planner_call(app, "/stop", stop_req, timeout=15, sid=sid)
    return web.json_response({"ok": True, "arm": arm or "b601", "planner_status": status, "planner": payload})


async def handle_library_skills_list(request: web.Request) -> web.Response:
    app = request.app
    fp = _current_rig_fingerprint(app)
    skills = await asyncio.to_thread(app["library"].list_skills, current_rig_fingerprint=fp)
    return web.json_response({"ok": True, "skills": skills, "current_rig_fingerprint": fp})


async def handle_library_skill_create(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    name = str(body.get("name") or "").strip()
    description = str(body.get("description") or "").strip()
    tags = body.get("tags") or []
    exec_id = str(body.get("exec_id") or "").strip() or None
    force = bool(body.get("force", False))
    fp = _current_rig_fingerprint(app)
    warnings: list[str] = []
    thumb_bytes = None
    thumb_sha = None
    arm_id = app.get("arm_id", "b601")

    if body.get("spec") is not None:
        spec = body["spec"]
        if exec_id:
            src = await asyncio.to_thread(_load_execution_source, app, exec_id)
            if src is not None:
                thumb_bytes = src.get("thumbnail_bytes")
                thumb_sha = src.get("thumbnail_sha")
                if isinstance(src.get("effect"), dict) and src["effect"].get("status") == "contradicted":
                    warnings.append("source execution visual check was contradicted")
    elif exec_id:
        src = await asyncio.to_thread(_load_execution_source, app, exec_id)
        if src is None:
            return web.json_response(
                {"ok": False, "error": "execution %r not found; execute a plan first" % exec_id},
                status=404,
            )
        if not src.get("executed") and not force:
            return web.json_response(
                {"ok": False, "error": "execution %r did not complete successfully (pass force=true to override)" % exec_id},
                status=422,
            )
        if not src.get("targets"):
            return web.json_response(
                {"ok": False, "error": "execution %r has no base-frame targets to save" % exec_id},
                status=422,
            )
        if isinstance(src.get("effect"), dict) and src["effect"].get("status") == "contradicted":
            warnings.append("source execution visual check was contradicted")
        arm_id = src.get("arm_id", arm_id)
        thumb_bytes = src.get("thumbnail_bytes")
        thumb_sha = src.get("thumbnail_sha")
        spec = library_mod.extract_skill_spec_from_record(
            exec_id=exec_id,
            targets=src["targets"],
            options=src.get("options"),
            rig_fingerprint=src.get("rig_fingerprint") or fp,
            arm_id=arm_id,
            effect=src.get("effect"),
            oracle_verdict=src.get("verdict"),
        )
    else:
        return web.json_response(
            {"ok": False, "error": "provide 'exec_id' of a completed execution or explicit 'spec'"},
            status=400,
        )

    if body.get("thumbnail_b64") and not thumb_bytes:
        try:
            raw_b64 = str(body["thumbnail_b64"])
            if "," in raw_b64 and raw_b64.startswith("data:image/"):
                raw_b64 = raw_b64.split(",", 1)[1]
            decoded = base64.b64decode(raw_b64, validate=True)
            vlm_boundary.sniff_image_mime(decoded)
            thumb_bytes = decoded
        except (ValueError, vlm_boundary.VlmBoundaryError) as exc:
            return web.json_response({"ok": False, "error": "invalid thumbnail: %s" % exc}, status=400)

    try:
        skill = await asyncio.to_thread(
            app["library"].create_skill,
            name=name or (f"Skill {exec_id}" if exec_id else ""),
            spec=spec,
            description=description,
            tags=tags if isinstance(tags, list) else [],
            source_exec_id=exec_id,
            arm_id=arm_id,
            thumbnail_bytes=thumb_bytes,
            thumbnail_sha=thumb_sha,
            current_rig_fingerprint=fp,
        )
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "skill": skill, "warnings": warnings}, status=201)


async def handle_library_skill_get(request: web.Request) -> web.Response:
    app = request.app
    fp = _current_rig_fingerprint(app)
    try:
        skill = await asyncio.to_thread(
            app["library"].get_skill, request.match_info["id"], current_rig_fingerprint=fp
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "skill": skill})


async def handle_library_skill_update(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    fp = _current_rig_fingerprint(app)
    try:
        skill = await asyncio.to_thread(
            app["library"].update_skill, request.match_info["id"], body, current_rig_fingerprint=fp
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "skill": skill})


async def handle_library_skill_delete(request: web.Request) -> web.Response:
    app = request.app
    try:
        await asyncio.to_thread(app["library"].delete_skill, request.match_info["id"])
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "deleted": request.match_info["id"]})


async def handle_library_skill_thumb(request: web.Request) -> web.Response:
    app = request.app
    try:
        data = await asyncio.to_thread(app["library"].read_skill_thumbnail, request.match_info["id"])
    except (library_mod.LibraryNotFound, library_mod.LibraryError):
        raise web.HTTPNotFound()
    if not data:
        raise web.HTTPNotFound()
    ctype, headers, _forced = safe_media_response_meta("thumb.jpg", content_type="image/jpeg")
    return web.Response(body=data, content_type=ctype, headers=headers)


async def handle_library_skill_replay(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    execute = bool(body.get("execute", False))
    override = body.get("override_options") if isinstance(body.get("override_options"), dict) else {}
    sid = request.headers.get("X-Rebot-Session", "")
    fp = _current_rig_fingerprint(app)
    try:
        skill = await asyncio.to_thread(
            app["library"].resolve_by_id_or_name, "skill", request.match_info["id"],
            current_rig_fingerprint=fp,
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    spec = skill.get("spec") or {}
    opts = dict(spec.get("options") or {})
    opts.update(override)
    skill_arm = str(skill.get("arm_id") or (spec.get("provenance") or {}).get("arm_id") or "b601")
    status, res = await _replay_sequence_spec(
        app, list(spec.get("targets") or []), opts, execute=execute, sid=sid, arm_id=skill_arm
    )
    if execute:
        eff = res.get("effect") or {}
        run_ok = bool(res.get("ok") and res.get("executed")
                      and not res.get("grasp_missed")
                      and eff.get("status") != "contradicted")
        await asyncio.to_thread(app["library"].record_skill_run, skill["skill_id"], ok=run_ok)
    res["skill_id"] = skill["skill_id"]
    res["skill_name"] = skill["name"]
    res["arm_id"] = skill_arm
    res["rig_match"] = skill["rig_match"]
    return web.json_response(res, status=status)


async def handle_library_tasks_list(request: web.Request) -> web.Response:
    app = request.app
    tasks = await asyncio.to_thread(app["library"].list_tasks)
    return web.json_response({"ok": True, "tasks": tasks})


async def handle_library_task_create(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    try:
        task = await asyncio.to_thread(
            app["library"].create_task,
            name=str(body.get("name") or ""),
            steps=body.get("steps") or [],
            description=str(body.get("description") or ""),
            mode=str(body.get("mode") or "sequential"),
            stop_on_error=bool(body.get("stop_on_error", True)),
        )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "task": task}, status=201)


async def handle_library_task_get(request: web.Request) -> web.Response:
    app = request.app
    try:
        task = await asyncio.to_thread(app["library"].get_task, request.match_info["id"])
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "task": task})


async def handle_library_task_update(request: web.Request) -> web.Response:
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise web.HTTPBadRequest(text="body is not JSON: %s" % exc) from exc
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")
    try:
        task = await asyncio.to_thread(app["library"].update_task, request.match_info["id"], body)
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except (library_mod.LibraryError, ValueError) as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "task": task})


async def handle_library_task_delete(request: web.Request) -> web.Response:
    app = request.app
    try:
        await asyncio.to_thread(app["library"].delete_task, request.match_info["id"])
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)
    return web.json_response({"ok": True, "deleted": request.match_info["id"]})


async def handle_library_task_run(request: web.Request) -> web.StreamResponse:
    """Execute or dry-run a composed task in either `sequential` or `chained` mode."""
    app = request.app
    try:
        body = await request.json()
    except json.JSONDecodeError:
        body = {}
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="body must be a JSON object")

    execute = bool(body.get("execute", False))
    stream = bool(body.get("stream", False))
    sid = request.headers.get("X-Rebot-Session", "")
    fp = _current_rig_fingerprint(app)

    try:
        task = await asyncio.to_thread(
            app["library"].resolve_by_id_or_name, "task", request.match_info["id"]
        )
        skills_map = {}
        for st in task["steps"]:
            sk_id = str(st["skill_id"])
            if sk_id not in skills_map:
                skills_map[sk_id] = await asyncio.to_thread(
                    app["library"].get_skill, sk_id, current_rig_fingerprint=fp
                )
    except library_mod.LibraryNotFound as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)
    except library_mod.LibraryError as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)

    stop_ev = app["task_stop_event"]
    stop_ev.clear()

    # Multi-arm group mode (`simultaneous` or `rendezvous`): group step skills by arm_id
    # and run through `/plan_group` + `/execute_group` with parry3d inter-arm checking.
    if task["mode"] in ("simultaneous", "rendezvous"):
        try:
            grouped = library_mod.group_task_skills_by_arm(skills_map, task["steps"])
        except (library_mod.LibraryError, library_mod.LibraryNotFound) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=422)
        status, res = await _replay_group_spec(
            app,
            grouped["arms"],
            sync_mode=task["mode"],
            min_clearance_m=float(body.get("min_clearance_m", 0.015)),
            execute=execute,
            sid=sid,
        )
        overall_ok = bool(res.get("ok"))
        if execute:
            overall_ok = bool(overall_ok and res.get("executed"))
            await asyncio.to_thread(app["library"].record_task_run, task["task_id"], ok=overall_ok)
        payload = {
            "ok": overall_ok,
            "task_id": task["task_id"],
            "task_name": task["name"],
            "mode": task["mode"],
            "executed": bool(res.get("executed")),
            "group_id": res.get("group_id"),
            "plans": res.get("plans"),
            "summaries": res.get("summaries"),
            "inter_arm": res.get("inter_arm"),
            "rendezvous_states": res.get("rendezvous_states"),
            "arms": list(grouped["arms"].keys()),
            "effect": res.get("effect"),
            "error": res.get("error"),
        }
        return web.json_response(payload, status=status)

    # Chained mode: fuse all step targets into one continuous /sequence plan.
    if task["mode"] == "chained":
        try:
            fused = library_mod.fuse_task_skills(skills_map, task["steps"])
        except (library_mod.LibraryError, library_mod.LibraryNotFound) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=422)
        status, res = await _replay_sequence_spec(
            app, fused["targets"], fused["options"], execute=execute, sid=sid
        )
        overall_ok = bool(res.get("ok"))
        if execute:
            eff = res.get("effect") or {}
            overall_ok = bool(overall_ok and res.get("executed")
                              and not res.get("grasp_missed")
                              and eff.get("status") != "contradicted")
            await asyncio.to_thread(app["library"].record_task_run, task["task_id"], ok=overall_ok)
        payload = {
            "ok": overall_ok,
            "task_id": task["task_id"],
            "task_name": task["name"],
            "mode": "chained",
            "executed": bool(res.get("executed")),
            "plan": res.get("plan"),
            "plan_id": res.get("plan_id"),
            "effect": res.get("effect"),
            "fused_target_count": len(fused["targets"]),
            "error": res.get("error"),
        }
        return web.json_response(payload, status=status)

    # Sequential mode: expand steps (with per-step repeat) and run one by one.
    expanded = []
    for s_idx, step in enumerate(task["steps"], start=1):
        rep = int(step.get("repeat") or 1)
        for r_idx in range(1, rep + 1):
            expanded.append((s_idx, r_idx, rep, step))

    sse_resp = None
    if stream:
        sse_resp = web.StreamResponse(status=200, headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        })
        await sse_resp.prepare(request)

    async def emit(ev_name: str, data: dict) -> None:
        if sse_resp is not None:
            await sse_resp.write(_sse(ev_name, data))

    step_results: list[dict] = []
    overall_ok = True
    any_executed = False
    stopped = False
    total = len(expanded)

    for run_idx, (s_idx, r_idx, rep, step) in enumerate(expanded, start=1):
        if stop_ev.is_set():
            stopped = True
            overall_ok = False
            await emit("stopped", {"at_step": run_idx, "total": total})
            break
        skill = skills_map[str(step["skill_id"])]
        spec = skill.get("spec") or {}
        skill_arm = str(skill.get("arm_id") or (spec.get("provenance") or {}).get("arm_id") or "b601")
        opts = dict(spec.get("options") or {})
        if isinstance(step.get("override_options"), dict):
            opts.update(step["override_options"])
        label = step.get("label") or skill["name"]
        if rep > 1:
            label = f"{label} ({r_idx}/{rep})"
        await emit("step_start", {
            "index": run_idx, "total": total, "skill_id": skill["skill_id"],
            "arm_id": skill_arm, "label": label, "execute": execute,
        })

        on_fail = str(step.get("on_fail") or ("stop" if task.get("stop_on_error", True) else "skip"))
        attempts = 2 if on_fail == "retry_once" else 1
        last_status = 500
        last_res: dict = {}
        step_ok = False
        for _attempt in range(attempts):
            if stop_ev.is_set():
                stopped = True
                break
            last_status, last_res = await _replay_sequence_spec(
                app, list(spec.get("targets") or []), opts, execute=execute, sid=sid, arm_id=skill_arm
            )
            eff = last_res.get("effect") or {}
            step_ok = bool(
                last_status == 200 and last_res.get("ok")
                and (not execute or (
                    last_res.get("executed")
                    and not last_res.get("grasp_missed")
                    and eff.get("status") != "contradicted"
                ))
            )
            if last_res.get("executed"):
                any_executed = True
            if step_ok:
                break

        if execute:
            await asyncio.to_thread(app["library"].record_skill_run, skill["skill_id"], ok=step_ok)

        entry = {
            "index": run_idx,
            "total": total,
            "skill_id": skill["skill_id"],
            "label": label,
            "ok": step_ok,
            "executed": bool(last_res.get("executed")),
            "plan_id": last_res.get("plan_id"),
            "effect": last_res.get("effect"),
            "error": last_res.get("error"),
        }
        step_results.append(entry)
        await emit("step_done", entry)

        if stopped:
            overall_ok = False
            break
        if not step_ok:
            if on_fail == "skip":
                continue
            overall_ok = False
            if task.get("stop_on_error", True) or on_fail == "stop":
                break

        delay_s = float(step.get("delay_s") or 0.0)
        if delay_s > 0.0 and run_idx < total and not stop_ev.is_set():
            try:
                await asyncio.wait_for(stop_ev.wait(), timeout=delay_s)
                stopped = True
                overall_ok = False
                break
            except asyncio.TimeoutError:
                pass

    if execute:
        await asyncio.to_thread(app["library"].record_task_run, task["task_id"], ok=overall_ok)

    summary_payload = {
        "ok": overall_ok,
        "task_id": task["task_id"],
        "task_name": task["name"],
        "mode": "sequential",
        "executed": any_executed,
        "stopped": stopped,
        "completed_steps": sum(1 for r in step_results if r["ok"]),
        "total_steps": total,
        "steps": step_results,
    }
    if sse_resp is not None:
        await emit("done", summary_payload)
        await sse_resp.write_eof()
        return sse_resp
    return web.json_response(summary_payload, status=200 if overall_ok else 502)


def build_app(args) -> web.Application:
    max_bytes = args.max_mb * 1024 * 1024
    app = web.Application(client_max_size=max_bytes,
                          middlewares=[json_errors, body_size_middleware(max_bytes),
                                       token_middleware(args.token)])
    app["args"] = args
    app["captures"] = Path(args.captures).resolve()
    app["max_bytes"] = args.max_mb * 1024 * 1024
    app["token"] = args.token
    app["tls"] = bool(args.cert and args.key)
    app["mediamtx"] = args.mediamtx.rstrip("/")
    app["whip_path"] = args.whip_path.strip("/")
    app["whip_url"] = "" if args.no_whip else "%s/%s/whip" % (app["mediamtx"], app["whip_path"])
    app["whep_url"] = "" if args.no_whip else "%s/%s/whep" % (app["mediamtx"], app["whip_path"])
    app["whip_path2"] = (getattr(args, "whip_path_2", "")
                         or os.environ.get("REBOT_WHIP_PATH_2", "phone2")).strip("/")
    app["whip2_url"] = "" if args.no_whip else "%s/%s/whip" % (app["mediamtx"], app["whip_path2"])
    app["whep2_url"] = "" if args.no_whip else "%s/%s/whep" % (app["mediamtx"], app["whip_path2"])
    app["planner"] = args.planner.rstrip("/")
    app["planner_token"] = args.planner_token
    app["arm_id"] = str(getattr(args, "pg_arm", "") or os.environ.get("REBOT_PG_ARM", "b601"))
    app["workflow_url"] = str(getattr(args, "workflow_url", "")
                              or os.environ.get("REBOT_WORKFLOW_URL", "")).rstrip("/")
    app["execute"] = bool(args.execute)
    app["calib"] = Path(args.calib_dir).resolve()
    app["calib_file"] = args.calib
    app["calib_file2"] = getattr(args, "calib_2", "") or os.environ.get("REBOT_CALIB_2", "")
    app["extrinsics_path"] = ""
    app["extrinsics_path2"] = ""
    app["witness_max_px"] = float(args.witness_max_px)
    # What the phone last said about its stream: the angle its screen had when
    # the camera started, and the frame size it published. The browser is the
    # only place that knows the sign of a quarter turn.
    app["stream_orientation"] = None
    app["stream_orientation2"] = None
    app["measured_turn"] = None
    app["measured_turn2"] = None
    app["camera"] = args.camera
    app["camera2"] = getattr(args, "camera_2", "") or os.environ.get("REBOT_CAMERA_2", "")
    app["camera_mode"] = (getattr(args, "camera_mode", "")
                          or os.environ.get("REBOT_CAMERA_MODE", "")).strip().lower()
    app["camera2_mode"] = (getattr(args, "camera2_mode", "")
                           or os.environ.get("REBOT_CAMERA2_MODE", "")).strip().lower()
    app["mediamtx_api"] = (getattr(args, "mediamtx_api", "")
                           or os.environ.get("REBOT_MEDIAMTX_API", "http://127.0.0.1:9997")).rstrip("/")
    app["recordings"] = Path(getattr(args, "recordings", "")
                             or os.environ.get("REBOT_RECORDINGS", str(WORK / "recordings"))).resolve()
    # One or more base tags in the robot's frame: supports single flat/vertical
    # specs, "flat", "dual-vertical", semicolon/pipe lists, or JSON arrays.
    marker_text = getattr(args, "marker_at", "") or os.environ.get("REBOT_MARKER_AT", "")
    marker_size = getattr(args, "marker_size", 0.0) or float(os.environ.get("REBOT_MARKER_SIZE", "0.04"))
    app["markers"] = base_marker.parse_specs(marker_text, marker_size)
    app["marker"] = app["markers"][0] if app["markers"] else None
    # The tool tip below the flange: fixed mode can take it from the rig, but a
    # handheld profile and the planner's fallback need a number.
    app["tip_m"] = float(getattr(args, "tip_mm", 0.0)
                         or os.environ.get("REBOT_TIP_MM", "35")) / 1000.0
    app["calibrating"] = False
    app["last_calibration"] = None
    app["progress"] = None
    app["calibration_started"] = None
    app["rig"] = None
    app["witness"] = None
    app["rig2"] = None
    app["witness2"] = None
    app["captures"].mkdir(parents=True, exist_ok=True)
    app["calib"].mkdir(parents=True, exist_ok=True)
    # A fitted rig is picked up from the standard path at startup. Both the tag
    # capture and the sweep write it there, so nothing has to be copied into the
    # environment. It is loaded even when the default mode is handheld: the two
    # are both available, and a request (or the page's Camera chip) picks one.
    # An explicit --extrinsics names a different file.
    rig_path = None
    if args.extrinsics:
        rig_path = Path(args.extrinsics)
    else:
        candidate = app["calib"] / "extrinsics-fixed.json"
        if candidate.is_file():
            rig_path = candidate
    if rig_path is not None:
        try:
            app["rig"] = extrinsics.load_rig(rig_path)
        except extrinsics.ExtrinsicsError as error:
            raise SystemExit(str(error)) from error
        try:
            app["witness"] = witness.load_for(app["rig"], rig_path.resolve().parent)
        except witness.WitnessError as error:
            raise SystemExit("the rig's witness frame cannot be used: %s" % error) from error
        app["extrinsics_path"] = str(rig_path)
    # Optional second fixed camera rig (extrinsics-cam2.json).
    rig2_candidate = app["calib"] / "extrinsics-cam2.json"
    if rig2_candidate.is_file():
        try:
            app["rig2"] = extrinsics.load_rig(rig2_candidate)
            app["extrinsics_path2"] = str(rig2_candidate)
            try:
                app["witness2"] = witness.load_for(app["rig2"], rig2_candidate.resolve().parent)
            except witness.WitnessError as error:
                logging.warning("cam2 rig witness cannot be used: %s", error)
                app["witness2"] = None
        except extrinsics.ExtrinsicsError as error:
            logging.warning("cam2 rig %s could not be loaded: %s", rig2_candidate, error)
    app["plane_z"] = args.plane_z
    app["tool_axis"] = args.tool_axis
    app["yaw"] = args.yaw
    # The chat sidebar's model: an OpenAI-compatible endpoint and the one model
    # that can see. Empty URL turns the sidebar off. These are deliberately not
    # settable from a page -- only from the host's environment or flags. Each
    # value falls back to the environment when the flag was not given, and 0 is
    # a meaningful temperature, so neither `or` is safe here.
    app["llm_url"] = str(getattr(args, "llm_url", "") or os.environ.get("REBOT_LLM_URL", "")).strip()
    app["llm_model"] = str(getattr(args, "llm_model", "")
                           or os.environ.get("REBOT_LLM_MODEL", "Qwen3.8-27B")).strip()
    app["llm_token"] = str(getattr(args, "llm_token", "")
                           or os.environ.get("REBOT_LLM_TOKEN", "")).strip()
    temperature = getattr(args, "llm_temperature", None)
    app["llm_temperature"] = float(temperature if temperature is not None
                                   else os.environ.get("REBOT_LLM_TEMPERATURE", "0.2"))
    max_tokens = getattr(args, "llm_max_tokens", None)
    app["llm_max_tokens"] = int(max_tokens if max_tokens is not None
                                else os.environ.get("REBOT_LLM_MAX_TOKENS", "2048"))
    thinking_raw = str(getattr(args, "llm_thinking", "")
                       or os.environ.get("REBOT_LLM_THINKING", "")).strip().lower()
    if thinking_raw in ("0", "false", "no", "off"):
        app["llm_thinking"] = False
    elif thinking_raw in ("1", "true", "yes", "on"):
        app["llm_thinking"] = True
    else:
        app["llm_thinking"] = None
    context_tokens = int(getattr(args, "llm_context_tokens", 0)
                         or os.environ.get("REBOT_LLM_CONTEXT_TOKENS", "0") or 0)
    app["llm_context"] = {
        "tokens": context_tokens,
        "source": "env" if context_tokens else "",
        "error": "",
        "checked_at": time.time() if context_tokens else 0,
    }
    timeout = getattr(args, "llm_timeout", None)
    app["llm_timeout"] = float(timeout if timeout is not None
                               else os.environ.get("REBOT_LLM_TIMEOUT", "300"))
    # Session traces (§4). getattr defaults keep older callers (the selftest's
    # hand-built args) working: tracing is on unless --no-trace says otherwise.
    app["trace_retention_days"] = int(getattr(args, "trace_retention_days", 30) or 30)
    app["traces_dir"] = Path(getattr(args, "traces_dir", "") or WORK / "traces").resolve()
    app["tool_schemas_sha256"] = None
    # The hillclimb (§7): the monitor only proposes; the accuracy map is the
    # measured envelope /sequence warns from and /health reports.
    app["identify_monitor"] = identify_mod.TriggerMonitor()
    app["pg_mirror"] = None
    pg_dsn = str(getattr(args, "pg_dsn", "") or "")
    if pg_dsn:
        # §8 cutover: PG is the system of record. Load arm_config, calib, rig,
        # witness, sag_map, monitor_state and llm_context in ONE round trip
        # (app_bootstrap), independent of --no-trace.
        substrate_dir = str(ROOT / "substrate")
        if substrate_dir not in sys.path:
            sys.path.insert(0, substrate_dir)
        from pg_trace import PgTraceRecorder
        from pg_evidence import PgEvidenceMirror
        from store import SubstrateStore
        pg_store = SubstrateStore(pg_dsn)
        pg_workspace = getattr(args, "pg_workspace", "default")
        app["pg_store"] = pg_store
        app["pg_workspace"] = pg_workspace
        app["pg_mirror"] = PgEvidenceMirror(pg_store, workspace_id=pg_workspace)
        boot = pg_store.app_bootstrap(pg_workspace, app["arm_id"]) or {}
        if boot.get("arm_config"):
            b601_ik.apply_config(boot["arm_config"])
        try:
            crow = boot.get("calibration")
            if crow and crow.get("calib_doc"):
                cdoc = crow["calib_doc"]
                cname = str(cdoc.get("device") or crow["calib_fingerprint"])
                cpath = Path(app["calib"]) / ("%s.json" % cname)
                if not cpath.is_file():
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(json.dumps(cdoc, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logging.warning("intrinsics cache materialization failed: %s", exc)
        rig_boot = boot.get("rig")
        if rig_boot and rig_boot.get("rig_doc"):
            try:
                doc = rig_boot["rig_doc"]
                pg_rig = extrinsics.Rig.from_dict(doc)
                calib_dir = Path(app["calib"])
                (calib_dir / "extrinsics-fixed.json").write_text(json.dumps(doc), encoding="utf-8")
                record = getattr(pg_rig, "witness", None) or {}
                image = record.get("image")
                if image and rig_boot.get("witness_b64"):
                    wbytes = base64.b64decode(rig_boot["witness_b64"])
                    name = Path(image).name
                    (calib_dir / name).write_bytes(wbytes)
                    if Path(image).is_absolute():
                        Path(image).parent.mkdir(parents=True, exist_ok=True)
                        Path(image).write_bytes(wbytes)
                app["rig"] = pg_rig
                app["measured_turn"] = None
                app["extrinsics_path"] = str(calib_dir / "extrinsics-fixed.json")
                try:
                    app["witness"] = witness.load_for(pg_rig, calib_dir)
                except witness.WitnessError as error:
                    logging.warning("the PG rig's witness cannot be used: %s", error)
                    app["witness"] = None
            except Exception as exc:  # noqa: BLE001
                logging.warning("PG rig bootstrap failed: %s", exc)
        elif app.get("rig") is not None:
            _pg_mirror_rig(app, app["rig"])
        try:
            smap = boot.get("sag_map")
            if smap and smap.get("rig_fingerprint"):
                (Path(app["calib"]) / ("sag-%s.json" % smap["rig_fingerprint"])).write_text(
                    json.dumps(smap), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logging.warning("sag cache materialization failed: %s", exc)
        try:
            marker = app.get("marker") or {}
            if marker and marker.get("at"):
                at = list(marker["at"])
                tag_id = str(marker["id"]) if marker.get("id") is not None else "base"
                app["pg_mirror"].mirror_tag(
                    tag_id, "base",
                    float(marker.get("size_m", 0.04)) * 1000.0,
                    [float(at[0]), float(at[1]), float(at[2]), float(marker.get("yaw", 0.0))])
            cached_ctx = boot.get("llm_context")
            if cached_ctx and not app["llm_context"]["tokens"]:
                app["llm_context"] = cached_ctx
            mon_state = boot.get("monitor")
            if mon_state:
                mon = app["identify_monitor"]
                mon.ewma = mon_state.get("ewma_pixel_error_mm")
                mon.tag_baseline = mon_state.get("ewma_tag_rms_px")
                mon.proposals = (mon_state.get("last_doc") or {}).get("proposals", [])
        except Exception as exc:  # noqa: BLE001
            logging.warning("tag/context/monitor restore failed: %s", exc)

    if getattr(args, "no_trace", False):
        app["traces"] = None
    elif app.get("pg_store") is not None:
        from pg_trace import PgTraceRecorder
        app["traces"] = PgTraceRecorder(
            app["pg_store"], workspace_id=app["pg_workspace"],
            snapshot=lambda sid: trace_manifest(app, sid))
    else:
        # The snapshot callable runs lazily at a session's first event, when
        # the app state (rig, calib, gates) is fully populated.
        app["traces"] = trace_mod.TraceRecorder(
            app["traces_dir"], retention_days=app["trace_retention_days"],
            snapshot=lambda sid: trace_manifest(app, sid))

    # Compute hover_m and min_z AFTER world.arm_config has been applied to
    # b601_ik/sweep so custom min_z_m takes effect on startup.
    hover_arg = getattr(args, "hover_m", None)
    app["hover_m"] = float(hover_arg if hover_arg not in (None, 0, 0.0)
                           else os.environ.get("REBOT_HOVER_M", str(sweep.DEFAULT_MIN_Z)))
    vh_arg = getattr(args, "vertical_hover_m", None)
    app["vertical_hover_m"] = float(vh_arg if vh_arg is not None
                                    else os.environ.get("REBOT_VERTICAL_HOVER_M", "0.0"))
    # The lowest tip z the planner will accept: the worktop plane plus the
    # hover height above it -- the same sum the page's fallback and
    # .env.example use -- so a tap can never plan closer to the table than the
    # hover height, whatever plane the worktop sits at.
    app["min_z"] = float(args.plane_z) + app["hover_m"]
    app["vertical_min_z"] = float(args.plane_z) + app["vertical_hover_m"]
    # Scratch dirs for cv2 materializations and file-mode artifacts (§8 flatten):
    # in PG mode the authoritative records are in the substrate, these are cache.
    # Deriving from --captures keeps a test workdir entirely self-contained.
    app["out_dir"] = app["captures"].parent / "out"
    app["oracle_dir"] = app["captures"].parent / "oracle"
    app["telemetry_dir"] = app["captures"].parent / "telemetry"
    app["oracle_tasks"] = set()
    app["identify_last"] = None
    app["accuracy_map_path"] = app["calib"] / "accuracy-map.json"
    app["recent_plans"] = {}
    app["recent_plan_groups"] = {}
    app["recent_executions"] = {}
    app["task_stop_event"] = asyncio.Event()
    app["library"] = library_mod.LibraryStore(
        app["captures"].parent / "library",
        pg_store=app.get("pg_store"),
        workspace_id=app.get("pg_workspace", "default"),
    )

    app.router.add_get("/", handle_index)
    app.router.add_get("/live", handle_live)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/reach.json", handle_reach)
    app.router.add_get("/captures.json", handle_captures)
    app.router.add_post("/capture", handle_capture)
    app.router.add_post("/orientation", handle_orientation)
    app.router.add_post("/plan", handle_plan)
    app.router.add_post("/sequence", handle_sequence)
    app.router.add_post("/sequence_group", handle_sequence_group)
    app.router.add_post("/execute", handle_execute)
    app.router.add_post("/execute_group", handle_execute_group)
    app.router.add_post("/check_inter_arm", handle_check_inter_arm)
    app.router.add_post("/home", handle_home)
    app.router.add_post("/stop", handle_stop)
    app.router.add_get("/runtime/tools", handle_runtime_tools)
    app.router.add_get("/priors", handle_priors_get)
    app.router.add_post("/priors", handle_priors_post)
    app.router.add_post("/mcp", handle_mcp)
    app.router.add_get("/library/skills", handle_library_skills_list)
    app.router.add_post("/library/skills", handle_library_skill_create)
    app.router.add_get("/library/skills/{id}", handle_library_skill_get)
    app.router.add_patch("/library/skills/{id}", handle_library_skill_update)
    app.router.add_delete("/library/skills/{id}", handle_library_skill_delete)
    app.router.add_get("/library/skills/{id}/thumb.jpg", handle_library_skill_thumb)
    app.router.add_post("/library/skills/{id}/replay", handle_library_skill_replay)
    app.router.add_get("/library/tasks", handle_library_tasks_list)
    app.router.add_post("/library/tasks", handle_library_task_create)
    app.router.add_get("/library/tasks/{id}", handle_library_task_get)
    app.router.add_patch("/library/tasks/{id}", handle_library_task_update)
    app.router.add_delete("/library/tasks/{id}", handle_library_task_delete)
    app.router.add_post("/library/tasks/{id}/run", handle_library_task_run)
    app.router.add_post("/measure_object", handle_measure_object)
    app.router.add_post("/heightmap", handle_heightmap)
    app.router.add_post("/agent", handle_agent)
    app.router.add_post("/trace", handle_trace)
    app.router.add_get("/trace/{sid}/events", handle_trace_read)
    app.router.add_get("/trace/{sid}/manifest", handle_trace_read)
    app.router.add_get("/pose", handle_pose)
    app.router.add_post("/calibrate/extrinsics", handle_calibrate)
    app.router.add_get("/calibrate", handle_calibrate_status)
    app.router.add_post("/identify/run", handle_identify_run)
    app.router.add_post("/identify/sag", handle_identify_sag)
    app.router.add_get("/identify", handle_identify_status)
    app.router.add_post("/capture/pose", handle_capture_pose)
    for _asset in WEB_JS_ASSETS:
        app.router.add_get("/" + _asset, handle_web_js)
    app.router.add_get("/cad/manifest.json", handle_cad_manifest)
    app.router.add_get("/cad/meshes/{arm}/{name}", handle_cad_mesh)
    app.router.add_get("/cad/meshes/{name}", handle_cad_mesh)
    app.router.add_get("/captures/{id}/{name}", handle_file)
    app.router.add_get("/favicon.ico", handle_favicon)
    if not args.no_whip:
        for kind in ("whip", "whep", "whip2", "whep2"):
            app.router.add_post("/" + kind, handle_relay)
            app.router.add_patch("/" + kind + "/{session}", handle_relay)
            app.router.add_delete("/" + kind + "/{session}", handle_relay)

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phone capture endpoint for the B601 host.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("REBOT_PORT", "8443")))
    parser.add_argument("--captures", default=str(WORK / "captures"))
    parser.add_argument("--cert", default=os.environ.get("REBOT_CERT", ""),
                        help="PEM certificate chain (TLS)")
    parser.add_argument("--key", default=os.environ.get("REBOT_KEY", ""),
                        help="PEM private key (TLS)")
    parser.add_argument("--token", default=os.environ.get("REBOT_TOKEN", ""),
                        help="shared secret; required on every POST")
    parser.add_argument("--allow-no-token", action="store_true",
                        default=os.environ.get("REBOT_ALLOW_NO_TOKEN", "0").strip().lower() in ("1", "true", "yes", "on"),
                        help="allow REBOT_EXECUTE=1 on a non-loopback address without REBOT_TOKEN (trusted LAN only)")
    parser.add_argument("--mediamtx", default=os.environ.get("REBOT_MEDIAMTX", "http://127.0.0.1:8889"),
                        help="MediaMTX base URL for the WHIP proxy")
    parser.add_argument("--whip-path", default="phone", help="MediaMTX path the phone publishes to")
    parser.add_argument("--whip-path-2", default=os.environ.get("REBOT_WHIP_PATH_2", "phone2"),
                        help="MediaMTX path for the second camera (/whip2, /whep2)")
    parser.add_argument("--no-whip", action="store_true", help="disable live preview publishing")
    parser.add_argument("--planner", default=os.environ.get("REBOT_PLANNER", "http://127.0.0.1:8000"),
                        help="arm gateway base URL")
    parser.add_argument("--planner-token", default=os.environ.get("REBOT_PLANNER_TOKEN", ""))
    parser.add_argument("--execute", action="store_true",
                        default=os.environ.get("REBOT_EXECUTE", "0") == "1",
                        help="allow /execute to move the arm (also needs the gateway's flag)")
    parser.add_argument("--calib-dir", default=os.environ.get("REBOT_CALIB_DIR", str(WORK / "calib")))
    parser.add_argument("--calib", default=os.environ.get("REBOT_CALIB", ""),
                        help="calibration JSON; default is the newest in --calib-dir")
    parser.add_argument("--marker-at", default=os.environ.get("REBOT_MARKER_AT", ""),
                        help="'x,y,z' or 'x,y,z,yaw' of the base marker in the robot's frame "
                             "(metres, degrees): a capture that sees it writes the rig; a "
                             "sweep needs no tap")
    parser.add_argument("--marker-size", type=float,
                        default=float(os.environ.get("REBOT_MARKER_SIZE", "0.04")),
                        help="the marker's printed side in metres (default 0.04)")
    parser.add_argument("--hover-m", type=float, default=None,
                        help="height of the tap plane above the worktop, in metres; "
                             "also the lowest tip z the planner accepts")
    parser.add_argument("--vertical-hover-m", type=float, default=None,
                        help="default tap height and floor in top-down/vertical mode, in metres (default 0.0)")
    parser.add_argument("--extrinsics", default="",
                        help="a fitted rig JSON; default is "
                             "<calib-dir>/extrinsics-fixed.json when it exists")
    parser.add_argument("--camera", default=os.environ.get("REBOT_CAMERA", ""),
                        help="rtsp://, http:// snapshot, or device:N, for the automatic sweep")
    parser.add_argument("--camera-2", default=os.environ.get("REBOT_CAMERA_2", ""),
                        help="optional second camera URL (e.g. rtsp://mediamtx:8554/phone2)")
    parser.add_argument("--calib-2", default=os.environ.get("REBOT_CALIB_2", ""),
                        help="optional intrinsics JSON for camera 2 (defaults to camera 1 calib)")
    parser.add_argument("--camera-mode", default=os.environ.get("REBOT_CAMERA_MODE", ""),
                        help="optional default mode for camera 1: fixed or handheld")
    parser.add_argument("--camera2-mode", default=os.environ.get("REBOT_CAMERA2_MODE", ""),
                        help="optional default mode for camera 2: fixed or handheld")
    parser.add_argument("--mediamtx-api", default=os.environ.get("REBOT_MEDIAMTX_API",
                                                                 "http://127.0.0.1:9997"),
                        help="MediaMTX control API, used to record a sweep")
    parser.add_argument("--recordings", default=os.environ.get("REBOT_RECORDINGS",
                                                               str(WORK / "recordings")),
                        help="where MediaMTX writes its recordings")
    parser.add_argument("--witness-max-px", type=float,
                        default=float(os.environ.get("REBOT_WITNESS_MAX_PX", "2.0")),
                        help="refuse a capture whose background drifted more than this, px")
    parser.add_argument("--plane-z", type=float, default=float(os.environ.get("REBOT_PLANE_Z", "0.0")))
    parser.add_argument("--tool-axis", default=os.environ.get("REBOT_TOOL_AXIS", "current"))
    parser.add_argument("--yaw", type=float, default=float(os.environ.get("REBOT_YAW", "0")))
    # The chat sidebar on /live. An OpenAI-compatible endpoint; set it empty to
    # disable the sidebar. The model has to be able to see, and this is the only
    # place it is named -- the page cannot change it. The default is the host's
    # own Ollama; compose overrides it with the container's view of the host.
    parser.add_argument("--llm-url",
                        default=os.environ.get("REBOT_LLM_URL",
                                               "http://localhost:11434/v1/chat/completions"),
                        help="OpenAI-compatible chat endpoint for the /live agent sidebar")
    parser.add_argument("--llm-model", default=os.environ.get("REBOT_LLM_MODEL", "Qwen3.8-27B"),
                        help="model name that endpoint expects; it must accept images")
    parser.add_argument("--llm-token", default=os.environ.get("REBOT_LLM_TOKEN", ""),
                        help="bearer token for that endpoint, if it needs one")
    parser.add_argument("--llm-temperature", type=float,
                        default=float(os.environ.get("REBOT_LLM_TEMPERATURE", "0.2")))
    parser.add_argument("--llm-max-tokens", type=int,
                        default=int(os.environ.get("REBOT_LLM_MAX_TOKENS", "2048")))
    parser.add_argument("--llm-thinking",
                        default=os.environ.get("REBOT_LLM_THINKING", ""),
                        help="override endpoint thinking mode: '0'/'false' to disable, "
                             "'1'/'true' to enable, empty to inherit endpoint default")
    parser.add_argument("--llm-context-tokens", type=int,
                        default=int(os.environ.get("REBOT_LLM_CONTEXT_TOKENS", "0") or 0),
                        help="context window override; 0 reads meta.n_ctx from /v1/models")
    parser.add_argument("--llm-timeout", type=float,
                        default=float(os.environ.get("REBOT_LLM_TIMEOUT", "300")),
                        help="seconds to wait for one model turn")
    parser.add_argument("--max-mb", type=int, default=25, help="largest accepted frame, MB")
    parser.add_argument("--traces-dir", default=os.environ.get("REBOT_TRACES_DIR",
                                                               str(WORK / "traces")),
                        help="where session traces and their blobs are written")
    parser.add_argument("--trace-retention-days", type=int,
                        default=int(os.environ.get("REBOT_TRACE_RETENTION_DAYS", "30")),
                        help="prune session dirs and unreferenced blobs older than this")
    parser.add_argument("--no-trace", action="store_true",
                        help="disable session trace collection entirely (sensitive deployments)")
    parser.add_argument("--pg-dsn", default=os.environ.get("REBOT_PG_DSN", ""),
                        help="substrate Postgres DSN; when set, traces go to PG (the new stack) "
                             "instead of the file log (spec §8 cutover)")
    parser.add_argument("--pg-workspace", default=os.environ.get("REBOT_PG_WORKSPACE", "default"),
                        help="workspace id for trace sessions in the substrate")
    parser.add_argument("--pg-arm", default=os.environ.get("REBOT_PG_ARM", "b601"),
                        help="arm id in the substrate (default: REBOT_PG_ARM or b601)")
    parser.add_argument("--workflow-url", default=os.environ.get("REBOT_WORKFLOW_URL", ""),
                        help="isolated execute/extract/detect activity URL; when set with a "
                             "PG DSN, /execute runs the durable execute->oracle workflow")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if bool(args.cert) != bool(args.key):
        raise SystemExit("--cert and --key must be given together")
    if args.cert and not (Path(args.cert).is_file() and Path(args.key).is_file()):
        # This is the state a fresh `compose up` lands in: the stack is up and
        # reachable, the camera is not. Say so once instead of crash-looping.
        print("warning: %s or %s is missing: serving plain http." % (args.cert, args.key))
        print("         The phone will refuse the camera until make_cert.py has run.")
        args.cert = args.key = ""
    if not args.cert:
        print("warning: no --cert/--key: the phone will refuse getUserMedia on plain http\n"
              "         (run make_cert.py and pass the files, or use mkcert)")

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    host_norm = args.host.strip().strip("[]").lower()
    is_loopback = host_norm in ("localhost", "::1") or host_norm.startswith("127.")
    if args.execute and not args.token.strip() and not is_loopback:
        if not args.allow_no_token:
            logging.error(
                "refusing REBOT_EXECUTE=1 on non-loopback %s without REBOT_TOKEN "
                "(set REBOT_TOKEN, bind 127.0.0.1, or pass --allow-no-token on a trusted LAN)",
                args.host,
            )
            return 2
        logging.warning(
            "REBOT_EXECUTE=1 on non-loopback %s without REBOT_TOKEN (--allow-no-token enabled)",
            args.host,
        )

    ssl_context = None
    if args.cert:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(args.cert, args.key)

    app = build_app(args)
    scheme = "https" if ssl_context else "http"
    ip = lan_ip()
    print("capture server %s" % VERSION)
    print("  listen   : %s://%s:%d" % (scheme, args.host, args.port))
    print("  phone    : %s://%s:%d/" % (scheme, ip, args.port))
    print("  captures : %s" % app["captures"])
    print("  whip     : %s" % (app["whip_url"] or "disabled"))
    print("  planner  : %s%s" % (app["planner"],
                                  "  (execute on)" if app["execute"] else "  (execute off)"))
    print("  calib    : %s" % app["calib"])
    if app["rig"] is None:
        marker = app["marker"]
        print("  marker   : %s" % ("%.0f mm at (%.3f, %.3f, %.3f), heading %.1f deg"
                                   % (marker["size_m"] * 1000, marker["at"][0], marker["at"][1],
                                      marker["at"][2], math.degrees(marker["yaw"]))
                                   if marker else "none: handheld mode will refuse, fixed needs a rig"))
    else:
        rig = app["rig"]
        print("  camera   : fixed, %s, rms %.2f px" % (rig.fingerprint, rig.rms_px))
        print("             %s" % rig.describe().splitlines()[0])
        print("             witness %s, limit %.1f px"
              % ("on" if app["witness"] is not None else "MISSING", app["witness_max_px"]))
    print("  mode     : default %s, hover %.0f mm, tip %.0f mm below the flange"
          % (effective_mode(app), app["hover_m"] * 1000, app["tip_m"] * 1000))
    if app["camera"]:
        print("  sweep    : %s (POST /calibrate/extrinsics)" % app["camera"])
    print("  agent    : %s" % ("%s at %s" % (app["llm_model"], app["llm_url"])
                                if app["llm_url"] else
                                "off (set REBOT_LLM_URL to enable the /live chat sidebar)"))
    print("  traces   : %s" % ("%s (retention %d days)" % (app["traces_dir"],
                                                            app["trace_retention_days"])
                                if app["traces"] is not None else "disabled (--no-trace)"))
    print("  auth     : %s" % ("token required on writes" if args.token else "open on the LAN"))
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_context,
                print=None, shutdown_timeout=2.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
