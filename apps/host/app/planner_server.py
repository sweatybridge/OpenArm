#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The arm gateway: pose, plan, execute -- one HTTP service, no web framework.

Runs inside the Pinocchio image (see Dockerfile.pinocchio). It exists so the
viewers can turn a tap into motion without the host needing Python, OpenCV or
shell access: the phone posts a tapped frame to the capture server, the capture
server posts the target here, and this container talks to the board.

The board side is `rebot-edge serve` (see apps/edge-b601), so there is no
ssh, no scp and no key on the host:

    GET  /pose on the edge   <- the `rebot-edge dump` JSON
    POST /play on the edge   <- the trajectory JSON, played (or --check'd)

Why stdlib `http.server`: the image has pinocchio and numpy and nothing else, and
a lab arm does one plan at a time. A framework would be a dependency for four
routes.

    GET  /health              what is configured, and whether the edge answers
    GET  /pose                proxy of the edge's pose
    GET  /telemetry/{id}      the persisted playback log of one execution
    POST /plan                {targets, tip_offset_m, gripper, pose?, options?}
    POST /execute             {id, kp?, kd?} -> POST /play on the edge
    POST /move                {q, seconds?, gripper?} -> joint-space move, no IK
    POST /fk                  {q: [7 floats]} -> tool tip and joint origins, read-only

The compact planner contract is tip-space only: `targets` is a list of
`{tip: [x, y, z]}` objects (optional `pixel`/`tap`/`capture` provenance, and
optional `via`: up to 5 `[x, y, z]` tip points the trajectory passes through
without stopping on the way to that marker), `tip_offset_m` is the physical
flange-to-tip distance for the whole request, and `gripper` is `"none"` (one
target, no gripper motion) or `"alternate"` (close/open through a marker
sequence). `hover`, `hover_m` and `tip_m` are deprecated; `min_z` defaults to
the default hover height and the capture server sends its value with every
request. The old `/plan-sequence` route answers 410.

`/execute` refuses unless REBOT_EXECUTE=1. The file it sends was produced by the
same `plan()` the CLI uses, and the edge re-checks limits and steps before any
frame is sent -- this service adds convenience, not a new way to bypass the gate.
"""

from __future__ import annotations

import json
import hmac
import ipaddress
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import b601_ik  # noqa: E402
import multi_arm  # noqa: E402
import object_priors  # noqa: E402
import probe_telemetry  # noqa: E402
import so101_ik  # noqa: E402
import sweep  # noqa: E402
import traj  # noqa: E402
import uncap_probe  # noqa: E402

_planner_mod = None


def _file_planner():
    """Lazy-import plan_to_target (Pinocchio) only in offline file mode."""
    global _planner_mod
    if _planner_mod is None:
        import plan_to_target as mod
        _planner_mod = mod
    return _planner_mod


@dataclass
class _GatewayOptions:
    """Pure-Python option schema matching plan_to_target.Options (no Pinocchio needed)."""
    hz: float = field(default_factory=lambda: traj.DEFAULT_HZ)
    approach: float = 0.06
    approach_s: float = 3.0
    slide_s: float = 1.5
    grasp_q: float = 2.0
    close_width_mm: float | None = None
    open_q: float = field(default_factory=lambda: b601_ik.GRIPPER["motor7_open"])
    grasp_s: float = 1.2
    hold_s: float = 0.6
    lift: float = 0.10
    lift_s: float = 1.5
    return_s: float = 3.0
    hover: bool = False
    hover_m: float = field(default_factory=lambda: sweep.DEFAULT_MIN_Z)
    tip_m: float = 0.0
    tool_axis: str = "current"
    entry: str = "auto"
    yaw: float = 0.0
    payload: float = 0.0
    min_z: float = field(default_factory=lambda: sweep.DEFAULT_MIN_Z)
    max_z: float = 0.95
    max_reach: float = 0.75
    no_return: bool = False
    unpark_j2: float = 0.0
    unpark_j3: float = 8.0
    unpark_s: float = 2.0
    ik_pos_tol: float = 0.002
    ik_angle_tol: float = 0.5
    urdf: str = ""
    quiet: bool = False
    extra: dict = field(default_factory=dict)
    kp_spec: str = ""
    calib_dir: str = ""

ROOT = HERE.parent
# Flattened layout (§8): no state/. File mode (no substrate; offline selftest)
# keeps its artifacts under work/ (transient, gitignored). PG mode persists
# plans/telemetry to the substrate only, and materializes a local read-cache of
# the active rig + sag map so the pure planner paths keep their file contract.
WORK = ROOT / "work"
OUT_DIR = Path(os.environ.get("REBOT_OUT", str(WORK / "out")))
# The edge's structured playback logs, one per execution (§5.2). The capture
# server's oracle reads them back after /execute; the 4000-char stdout tail in
# the response stays for humans.
TELEMETRY_DIR = Path(os.environ.get("REBOT_TELEMETRY", str(WORK / "telemetry")))
# The learned sag residual maps (§7.3b), keyed by rig fingerprint. The capture
# server's /identify/sag fits them; /move applies the one the active rig names.
CALIB_DIR = Path(os.environ.get("REBOT_CALIB", str(WORK / "calib")))
EDGE_URL = os.environ.get("REBOT_EDGE_URL", "http://raspberrypi:8081").rstrip("/")
EDGE_TOKEN = os.environ.get("REBOT_EDGE_TOKEN", "")
TOKEN = os.environ.get("REBOT_PLANNER_TOKEN", "")
EXECUTE = os.environ.get("REBOT_EXECUTE", "0") == "1"
SHADOW = os.environ.get("REBOT_SHADOW", "0") == "1"
KP = os.environ.get("REBOT_KP", "50,2:150,3:150")
KD = os.environ.get("REBOT_KD", "3,2:10,3:10,4:5,5:4,6:4,7:4")
MAX_AGE_S = float(os.environ.get("REBOT_PLAN_MAX_AGE", "600"))
PLAY_TIMEOUT = float(os.environ.get("REBOT_PLAY_TIMEOUT", "900"))

# §8 flatten: when REBOT_PG_DSN is set, the substrate is the system of record —
# plans/telemetry are written and read there ONLY (no file fallback). The pure
# planner paths (plan_to_target/sweep) still consume rig/sag files, so PG mode
# materializes a read-cache refreshed per plan/move. The substrate seam lives in
# apps/host/substrate (mounted at /app/substrate); psycopg must be installed.
PG_DSN = os.environ.get("REBOT_PG_DSN", "")
PG_WORKSPACE = os.environ.get("REBOT_PG_WORKSPACE", "default")
PG_ARM = os.environ.get("REBOT_PG_ARM", "b601")
PG_CALIB_CACHE = WORK / "calib-cache"
_pg_mirror = None


def pg_mirror():
    global _pg_mirror
    if not PG_DSN:
        return None
    if _pg_mirror is None:
        import sys
        sub = str(ROOT / "substrate")
        if sub not in sys.path:
            sys.path.insert(0, sub)
        from store import SubstrateStore
        from pg_evidence import PgEvidenceMirror
        _pg_mirror = PgEvidenceMirror(SubstrateStore(PG_DSN), workspace_id=PG_WORKSPACE)
        # The table is the system of record for the physical-model constants: load
        # world.arm_config and apply it to b601_ik (single Python source). The seed
        # is bit-identical to the defaults, so this is a no-op until the table changes.
        import arm_config
        arm_config.load_config(dsn=PG_DSN, arm_id=PG_ARM)
    return _pg_mirror


def _options_json(options):
    """Map the planner Options dataclass to the json the substrate cores read."""
    return {
        "hz": options.hz, "approach": options.approach, "hold_s": options.hold_s,
        "hover": options.hover, "hover_m": options.hover_m, "tip_m": options.tip_m,
        "no_return": options.no_return, "unpark_j2": options.unpark_j2,
        "unpark_j3": options.unpark_j3, "unpark_s": options.unpark_s,
        "ik_pos_tol": options.ik_pos_tol, "ik_angle_tol": options.ik_angle_tol,
        "min_z": options.min_z, "max_z": options.max_z, "max_reach": options.max_reach,
        "tool_axis": options.tool_axis, "entry": options.entry, "yaw": options.yaw, "kp_spec": options.kp_spec,
        "grasp_q": options.grasp_q, "close_width_mm": options.close_width_mm,
    }


def _check_edge_can_up():
    """Refuse to move when the edge CAN interface is down (safety gate)."""
    h_status, health = edge_request("GET", "/health", timeout=3)
    if h_status == 200 and health.get("can_up") is False:
        raise GatewayError(
            "the arm's CAN bus (can0) is down on the edge; check the interface before moving", 503)


def _is_db_outage(exc: Exception) -> bool:
    name = type(exc).__name__
    return name in ("OperationalError", "InterfaceError", "DatabaseError") and "RaiseException" not in name


_PG_INTERNAL_RE = re.compile(r"\n\s*(?:CONTEXT|DETAIL|HINT|QUERY|LINE \d+):.*$", re.S)
_CLI_HINT_OLD = (
    "The target is probably out of reach from this pose: try a smaller --yaw, "
    "a larger --approach, or start from a pose closer to the workspace."
)


def _clean_plan_error(error: Exception, options=None) -> str:
    """Strip raw PL/pgSQL CONTEXT tracebacks and replace CLI-only reach hints
    with mode-aware guidance (Issue #12 #6a), preserving verified IK advice."""
    text = _PG_INTERNAL_RE.sub("", str(error)).strip()
    if _CLI_HINT_OLD in text:
        has_verified = ("Verified alternative:" in text
                        or "Closest verified reachable tip:" in text)
        if has_verified:
            text = text.replace(_CLI_HINT_OLD, "").replace("  ", " ").strip()
        else:
            axis = str(getattr(options, "tool_axis", "") or "")
            if axis == "x+":
                replacement = (
                    "Top-down (x+) reach is limited (~0.55 m): move the target closer "
                    "or switch to horizontal (z-) entry."
                )
            else:
                replacement = (
                    "The target may be out of reach or blocked by joint limits: adjust "
                    "the target position, entry mode, or approach standoff."
                )
            text = text.replace(_CLI_HINT_OLD, replacement)
    return text

PLAN_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")


_ADVICE_MARKER_RE = re.compile(r"\b(?:marker|above|stage)\s+(\d+)\b", re.I)
_ADVICE_TIP_RE = re.compile(
    r'Closest verified reachable tip:\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]\s*m\s*'
    r'\(\s*([0-9]+(?:\.[0-9]+)?)\s*mm away,\s*tool_axis="([^"]+)"\s*\)',
)
_ADVICE_AXIS_RE = re.compile(
    r'Verified alternative:\s*try tool_axis="([^"]+)"',
)
_ADVICE_YAW_RE = re.compile(
    r'Verified alternative:\s*try yaw=([-+]?\d+(?:\.\d+)?)\s*deg with tool_axis="([^"]+)"',
)


def parse_ik_advice(text: str):
    """Extract a structured advice object from a verified IK refusal message."""
    if not text:
        return None
    m_idx = _ADVICE_MARKER_RE.search(text)
    marker = int(m_idx.group(1)) if m_idx else 1
    m_tip = _ADVICE_TIP_RE.search(text)
    if m_tip:
        return {
            "kind": "tip",
            "marker": marker,
            "tip": [float(m_tip.group(1)), float(m_tip.group(2)), float(m_tip.group(3))],
            "distance_mm": round(float(m_tip.group(4)), 1),
            "tool_axis": m_tip.group(5),
        }
    m_axis = _ADVICE_AXIS_RE.search(text)
    if m_axis:
        return {
            "kind": "tool_axis",
            "marker": marker,
            "tool_axis": m_axis.group(1),
        }
    m_yaw = _ADVICE_YAW_RE.search(text)
    if m_yaw:
        return {
            "kind": "yaw",
            "marker": marker,
            "yaw_deg": float(m_yaw.group(1)),
            "tool_axis": m_yaw.group(2),
        }
    return None


class GatewayError(Exception):
    """Reported to the caller with a status code."""

    def __init__(self, message, status=400, extra=None):
        super().__init__(message)
        self.status = status
        self.extra = dict(extra) if isinstance(extra, dict) else None

    def payload(self):
        body = {"ok": False, "error": str(self)}
        if self.extra:
            body.update(self.extra)
        return body


def get_arm_registry():
    """Current arm registry (re-reads env so tests can override EDGE_URL / SO101_EDGE_URL)."""
    return multi_arm.load_arm_registry(EDGE_URL, EDGE_TOKEN)


def get_arm_spec(arm_id: str | None) -> multi_arm.ArmSpec:
    reg = get_arm_registry()
    name = str(arm_id or PG_ARM or "b601").strip()
    if name not in reg:
        raise GatewayError(
            "unknown or unconfigured arm '%s' (configured: %s)"
            % (name, ", ".join(sorted(reg))),
            404,
        )
    return reg[name]


def edge_request(method, path, body=None, timeout=30, arm=None):
    """One call to an arm edge server (`rebot-edge` or `so101-edge`); returns (status, payload)."""
    if arm and arm != "b601":
        spec = get_arm_spec(arm)
        try:
            return multi_arm.arm_edge_request(spec, method, path, body=body, timeout=timeout)
        except RuntimeError as error:
            raise GatewayError(str(error), 502) from error
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if EDGE_TOKEN:
        headers["X-Rebot-Token"] = EDGE_TOKEN
    request = urllib.request.Request(EDGE_URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.status, json.loads(answer.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read() or b"{}")
        except (ValueError, OSError):
            payload = {"ok": False, "error": "the edge returned %s" % error.code}
        return error.code, payload
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise GatewayError("cannot reach the edge at %s: %s" % (EDGE_URL, error), 502) from error


def dump_pose(arm=None, timeout=20):
    if arm and arm != "b601":
        status, payload = edge_request("GET", "/pose", timeout=timeout, arm=arm)
    else:
        status, payload = edge_request("GET", "/pose", timeout=timeout)
    if status != 200:
        raise GatewayError(payload.get("error", "the edge refused the pose dump"), 502)
    if "ids" not in payload or "q" not in payload:
        raise GatewayError("the edge's pose has no ids/q", 502)
    return payload


def new_id() -> str:
    """One id scheme for plans and moves: stamp-hex6, like the capture server."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]


def save_telemetry(entry_id, telemetry):
    """Persist the edge's playback log; §8.4: a storage failure never fails a move.

    The block is stored exactly as the edge sent it (samples already thinned to
    the wire budget, hold windows intact); GET /telemetry/{id} reads it back.
    PG mode: the substrate only. File mode: work/telemetry.
    """
    if not isinstance(telemetry, dict):
        return None
    raw = json.dumps(telemetry, separators=(",", ":"))
    mirror = pg_mirror()
    if mirror is not None:
        try:
            mirror.mirror_telemetry(
                entry_id, entry_id, PG_ARM, raw.encode("utf-8"),
                kp_key=sweep.format_kp_spec(telemetry.get("kp")),
                summary={"abort": telemetry.get("abort"),
                         "gripper_stall": telemetry.get("gripper_stall"),
                         "gripper_contacts": telemetry.get("gripper_contacts"),
                         "grasp_checks": telemetry.get("grasp_checks"),
                         "grasp_slips": telemetry.get("grasp_slips"),
                         "tick": telemetry.get("tick")})
            return entry_id
        except Exception as exc:  # noqa: BLE001 - never fail a move (§8.4)
            logging.warning("telemetry persist for %s failed: %s", entry_id, exc)
            return None
    try:
        TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
        path = TELEMETRY_DIR / ("%s.json" % entry_id)
        path.write_text(raw, encoding="utf-8")
        return path
    except OSError as error:
        logging.warning("cannot write telemetry for %s: %s", entry_id, error)
        return None


def read_telemetry(entry_id):
    mirror = pg_mirror()
    if mirror is not None:
        try:
            doc = mirror.store.read_telemetry_doc(entry_id)
        except Exception as exc:  # noqa: BLE001
            raise GatewayError("telemetry store unavailable: %s" % exc, 503) from exc
        if doc is None:
            raise GatewayError("no telemetry %s in the substrate" % entry_id, 404)
        return doc
    path = TELEMETRY_DIR / ("%s.json" % entry_id)
    if not path.is_file():
        raise GatewayError("no telemetry %s on disk" % entry_id, 404)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GatewayError("telemetry %s cannot be read: %s" % (entry_id, error), 500) from error


def fk_one(body):
    """Forward kinematics of a measured pose: the tool tip and the joint origins.

    Supports both B601 (default: 7 angles, motor 7 gripper) and SO-101
    (`arm="so101"`: 5 or 6 angles, motor 6 gripper).
    """
    arm_name = str(body.get("arm") or "").strip().lower()
    q = body.get("q")
    if arm_name == "so101":
        if not isinstance(q, (list, tuple)) or len(q) not in (5, 6):
            raise GatewayError("SO-101 'q' must have 5 or 6 joint angles (motor 6 is the gripper)")
        try:
            values = [float(value) for value in q]
        except (TypeError, ValueError) as error:
            raise GatewayError("'q' must be numeric") from error
        if not all(math.isfinite(value) for value in values):
            raise GatewayError("'q' must be finite")
        tool, links = so101_ik.forward(np.asarray(values[:5], dtype=float), with_links=True)
        return {
            "ok": True,
            "arm": "so101",
            "tip_m": [float(v) for v in tool[:3, 3]],
            "points_m": [[float(v) for v in p] for p in links],
        }
    if not isinstance(q, (list, tuple)) or len(q) != 7:
        raise GatewayError("'q' must be seven joint angles (motor 7 is the gripper)")
    try:
        values = [float(value) for value in q]
    except (TypeError, ValueError) as error:
        raise GatewayError("'q' must be numeric") from error
    if not all(math.isfinite(value) for value in values):
        raise GatewayError("'q' must be finite")
    if pg_mirror() is not None:
        # PG mode: single-call SQL fk_one (Item 5; fixes dict_row[0] KeyError).
        try:
            res = pg_mirror().store.fk_one(values[:6], PG_ARM)
            if isinstance(res, dict) and res.get("ok"):
                return res
        except Exception:  # noqa: BLE001
            pass  # substrate unavailable -> the numpy FK below
    tool, links = b601_ik.forward(np.asarray(values[:6], dtype=float), with_links=True)
    return {
        "ok": True,
        "tip_m": [float(v) for v in tool[:3, 3]],
        # link1..link6 origins plus gripper_end: seven points, the last is the tip.
        "joint_points": [[float(v) for v in frame[:3, 3]] for frame in links],
    }


def request_tip_offset(body):
    value = body.get("tip_offset_m")
    if value is None:
        raise GatewayError("'tip_offset_m' is required (the flange-to-tip offset)")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GatewayError("'tip_offset_m' must be a number in metres")
    offset = float(value)
    if not math.isfinite(offset) or offset < 0:
        raise GatewayError("'tip_offset_m' must be finite and >= 0")
    return offset


def request_options(body):
    """Parse the small, tip-only option set; hover is gone."""
    raw = body.get("options") or {}
    for name in ("hover", "hover_m", "tip_m"):
        if name in raw:
            raise GatewayError(
                "%s is deprecated in the planner API; send tip points and "
                "'tip_offset_m' at the top level" % name)
    options = _GatewayOptions() if pg_mirror() is not None else _file_planner().Options()
    for name, value in raw.items():
        if not hasattr(options, name):
            raise GatewayError("unknown option %r" % name)
        # Validate against the field's own type so a wrong JSON type is a 4xx
        # here, not a TypeError deep in planning that surfaces as a 500.
        default = getattr(options, name)
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise GatewayError("option %r must be a boolean" % name)
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise GatewayError("option %r must be a number" % name)
            value = float(value)
            if not math.isfinite(value):
                raise GatewayError("option %r must be finite" % name)
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise GatewayError("option %r must be a string" % name)
        elif isinstance(default, dict):
            if not isinstance(value, dict):
                raise GatewayError("option %r must be an object" % name)
        elif default is None:
            # Optional numeric option (close_width_mm): a number or null.
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))):
                raise GatewayError("option %r must be a number or null" % name)
            value = None if value is None else float(value)
            if value is not None and not math.isfinite(value):
                raise GatewayError("option %r must be finite" % name)
        setattr(options, name, value)
    options.hover = True
    options.hover_m = 0.0
    options.quiet = True
    return options


def compact_targets(body):
    """`targets: [{tip:[x,y,z], via?, pixel?, tap?, capture?}]` -> internal targets."""
    items = body.get("targets")
    if not isinstance(items, list) or not items:
        raise GatewayError("'targets' must be a non-empty list of tip targets")
    if len(items) > 20:
        raise GatewayError("a sequence is limited to 20 targets")
    targets = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise GatewayError("target %d is not an object" % index)
        tip = item.get("tip")
        if not isinstance(tip, list) or len(tip) != 3:
            raise GatewayError("target %d has no [x, y, z] tip" % index)
        try:
            point = [float(value) for value in tip]
        except (TypeError, ValueError) as error:
            raise GatewayError("target %d has a non-numeric tip" % index) from error
        if not all(math.isfinite(value) for value in point):
            raise GatewayError("target %d has a non-finite tip" % index)
        target = {"format": "rebot-target", "version": 1,
                  "point_frame": "tip", "point": point}
        via = item.get("via")
        if via is not None:
            # Same cap as plan_to_target.MAX_VIAS; the planner re-checks the
            # height/reach gates on every via point before any motion.
            if not isinstance(via, list) or len(via) > 5:
                raise GatewayError("target %d 'via' must be a list of at most "
                                   "5 [x, y, z] points" % index)
            cleaned = []
            for via_index, via_point in enumerate(via, start=1):
                if not isinstance(via_point, list) or len(via_point) != 3:
                    raise GatewayError("target %d via %d has no [x, y, z] point"
                                       % (index, via_index))
                try:
                    values = [float(value) for value in via_point]
                except (TypeError, ValueError) as error:
                    raise GatewayError("target %d via %d has a non-numeric point"
                                       % (index, via_index)) from error
                if not all(math.isfinite(value) for value in values):
                    raise GatewayError("target %d via %d has a non-finite point"
                                       % (index, via_index))
                cleaned.append(values)
            target["via"] = cleaned
        for key in ("pixel", "tap", "capture"):
            if item.get(key) is not None:
                target[key] = item[key]
        if item.get("action") is not None:
            action = str(item["action"]).strip().lower()
            if action not in ("grasp", "release", "press", "slide_to", "hover", "keep", "twist"):
                raise GatewayError(
                    "target %d 'action' must be one of grasp, release, press, slide_to, hover, keep, twist"
                    % index)
            target["action"] = action
        if item.get("yaw_deg") is not None:
            raw_yaw = item["yaw_deg"]
            if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)) or not math.isfinite(float(raw_yaw)):
                raise GatewayError("target %d 'yaw_deg' must be a finite number" % index)
            target["yaw_deg"] = float(raw_yaw)
        if item.get("yaw_symmetric") is not None:
            if not isinstance(item["yaw_symmetric"], bool):
                raise GatewayError("target %d 'yaw_symmetric' must be a boolean" % index)
            target["yaw_symmetric"] = item["yaw_symmetric"]
        if item.get("close_width_mm") is not None:
            raw_cw = item["close_width_mm"]
            if isinstance(raw_cw, bool) or not isinstance(raw_cw, (int, float)) or not math.isfinite(float(raw_cw)):
                raise GatewayError("target %d 'close_width_mm' must be a finite number in mm" % index)
            target["close_width_mm"] = float(raw_cw)
        if item.get("twist_deg") is not None:
            raw_td = item["twist_deg"]
            if isinstance(raw_td, bool) or not isinstance(raw_td, (int, float)) or not math.isfinite(float(raw_td)):
                raise GatewayError("target %d 'twist_deg' must be a finite number" % index)
            if not (5.0 <= abs(float(raw_td)) <= 1440.0):
                raise GatewayError("target %d |'twist_deg'| must be in [5, 1440] deg" % index)
            target["twist_deg"] = float(raw_td)
        if item.get("twist_step_deg") is not None:
            raw_ts = item["twist_step_deg"]
            if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(float(raw_ts)):
                raise GatewayError("target %d 'twist_step_deg' must be a finite number" % index)
            if not (15.0 <= float(raw_ts) <= 180.0):
                raise GatewayError("target %d 'twist_step_deg' must be in [15, 180] deg" % index)
            target["twist_step_deg"] = float(raw_ts)
        if item.get("twist_lift_mm") is not None:
            raw_tl = item["twist_lift_mm"]
            if isinstance(raw_tl, bool) or not isinstance(raw_tl, (int, float)) or not math.isfinite(float(raw_tl)):
                raise GatewayError("target %d 'twist_lift_mm' must be a finite number in mm" % index)
            if not (-20.0 <= float(raw_tl) <= 40.0):
                raise GatewayError("target %d 'twist_lift_mm' must be in [-20, 40] mm" % index)
            target["twist_lift_mm"] = float(raw_tl)
        if item.get("twist_rewind_lift_mm") is not None:
            raw_rl = item["twist_rewind_lift_mm"]
            if isinstance(raw_rl, bool) or not isinstance(raw_rl, (int, float)) or not math.isfinite(float(raw_rl)):
                raise GatewayError("target %d 'twist_rewind_lift_mm' must be a finite number in mm" % index)
            if not (0.0 <= float(raw_rl) <= 80.0):
                raise GatewayError("target %d 'twist_rewind_lift_mm' must be in [0, 80] mm" % index)
            target["twist_rewind_lift_mm"] = float(raw_rl)
        if item.get("twist_open_width_mm") is not None:
            raw_ow = item["twist_open_width_mm"]
            if isinstance(raw_ow, bool) or not isinstance(raw_ow, (int, float)) or not math.isfinite(float(raw_ow)):
                raise GatewayError("target %d 'twist_open_width_mm' must be a finite number in mm" % index)
            if not (10.0 <= float(raw_ow) <= 120.0):
                raise GatewayError("target %d 'twist_open_width_mm' must be in [10, 120] mm" % index)
            target["twist_open_width_mm"] = float(raw_ow)
        if item.get("twist_probe_lift_mm") is not None:
            raw_pl = item["twist_probe_lift_mm"]
            if isinstance(raw_pl, bool) or not isinstance(raw_pl, (int, float)) or not math.isfinite(float(raw_pl)):
                raise GatewayError("target %d 'twist_probe_lift_mm' must be a finite number in mm" % index)
            if not (0.0 <= float(raw_pl) <= 35.0):
                raise GatewayError("target %d 'twist_probe_lift_mm' must be in [0, 35] mm" % index)
            target["twist_probe_lift_mm"] = float(raw_pl)
        if item.get("twist_release") is not None:
            if not isinstance(item["twist_release"], bool):
                raise GatewayError("target %d 'twist_release' must be a boolean" % index)
            target["twist_release"] = item["twist_release"]
        targets.append(target)
    gripper = body.get("gripper")
    if gripper not in ("none", "alternate"):
        raise GatewayError("'gripper' must be \"none\" or \"alternate\"")
    if gripper == "none" and any(target.get("via") for target in targets):
        raise GatewayError("via points need gripper \"alternate\" (a marker sequence)")
    return targets, gripper


def _save_plan_payload(plan_id: str, arm_id: str, payload: dict, summary: dict) -> tuple[str, int]:
    """Persist one trajectory payload to PG substrate (when configured) or OUT_DIR."""
    raw = json.dumps(payload, separators=(",", ":"))
    mirror = pg_mirror()
    if mirror is not None:
        try:
            mirror.store.create_episode(plan_id, PG_WORKSPACE, [arm_id], kind="execution")
            mirror.mirror_plan(plan_id, plan_id, arm_id, raw.encode("utf-8"), summary)
            return "pg:evidence.plan/%s" % plan_id, len(raw)
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG plan persist for %s/%s failed, falling back to OUT_DIR: %s",
                            arm_id, plan_id, exc)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("%s.json" % plan_id)
    path.write_text(raw, encoding="utf-8")
    return str(path), path.stat().st_size


def _load_plan_payload(plan_id: str) -> dict:
    mirror = pg_mirror()
    if mirror is not None:
        try:
            row = mirror.store.plan_fetch(plan_id, MAX_AGE_S)
        except Exception as exc:  # noqa: BLE001
            raise GatewayError("plan store unavailable: %s" % exc, 503) from exc
        if row is not None:
            if row["expired"]:
                raise GatewayError("plan %s is %.0f s old (limit %.0f s): plan again"
                                   % (plan_id, row["age_s"], MAX_AGE_S), 409)
            return json.loads(row["bytes"])
    path = OUT_DIR / ("%s.json" % plan_id)
    if not path.is_file():
        raise GatewayError("no plan %s found" % plan_id, 404)
    age = time.time() - path.stat().st_mtime
    if age > MAX_AGE_S:
        raise GatewayError("plan %s is %.0f s old (limit %.0f s): plan again" % (plan_id, age, MAX_AGE_S),
                           409)
    return json.loads(path.read_text(encoding="utf-8"))


def _check_partner_static_clearance(body, arm_id: str, traj_doc: dict):
    """Optionally validate a single-arm plan against a stationary partner arm pose.

    Used by two-stage closed-loop execution (e.g. SO-101 holds a workpiece while
    cameras re-localize it and B601 plans a motion around the held pose). Fails
    closed (HTTP 422) whenever clearance drops below `min_clearance_m`.
    """
    spec_req = body.get("partner_static_q")
    if spec_req is None:
        return None
    if not isinstance(spec_req, dict):
        raise GatewayError("'partner_static_q' must be an object {arm, q, min_clearance_m?}")
    partner_arm = str(spec_req.get("arm") or "").strip().lower()
    this_arm = (arm_id or "b601").strip().lower()
    if {this_arm, partner_arm} != {"b601", "so101"}:
        raise GatewayError(
            "'partner_static_q.arm' must be the complementary arm ('so101' for b601, 'b601' for so101)"
        )
    raw_q = spec_req.get("q")
    expected_len = (6,) if partner_arm == "so101" else (6, 7)
    if not isinstance(raw_q, list) or len(raw_q) not in expected_len:
        raise GatewayError(
            "'partner_static_q.q' for %s must have %s joint angles"
            % (partner_arm, "/".join(str(n) for n in expected_len))
        )
    partner_q = []
    for idx, val in enumerate(raw_q):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise GatewayError("'partner_static_q.q[%d]' must be a finite number" % idx)
        partner_q.append(float(val))
    raw_min = spec_req.get("min_clearance_m", 0.015)
    if isinstance(raw_min, bool) or not isinstance(raw_min, (int, float)):
        raise GatewayError("'partner_static_q.min_clearance_m' must be a number")
    min_clearance_m = float(raw_min)
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise GatewayError("'partner_static_q.min_clearance_m' must be a non-negative finite number")

    wps = traj_doc.get("waypoints") or []
    dur = float(wps[-1]["t"]) if wps else float(traj_doc.get("duration_s") or 1.0)
    dur = max(0.1, dur)
    partner_traj = {
        "format": "rebot-joint-trajectory",
        "arm_kind": partner_arm,
        "duration_s": dur,
        "waypoints": [
            {"t": 0.0, "q": list(partner_q)},
            {"t": dur, "q": list(partner_q)},
        ],
    }

    reg = get_arm_registry()
    poses = spec_req.get("base_poses") if isinstance(spec_req.get("base_poses"), dict) else {}
    b_default = reg["b601"].base_pose if "b601" in reg else multi_arm.DEFAULT_B601_BASE_POSE
    s_default = reg["so101"].base_pose if "so101" in reg else multi_arm.DEFAULT_SO101_BASE_POSE
    b_pose = multi_arm.parse_base_pose(poses.get("b601"), b_default)
    s_pose = multi_arm.parse_base_pose(poses.get("so101"), s_default)

    b_traj = traj_doc if this_arm == "b601" else partner_traj
    s_traj = traj_doc if this_arm == "so101" else partner_traj
    store = pg_mirror().store if pg_mirror() is not None else None
    report = multi_arm.check_inter_arm_trajectories(
        b_traj, s_traj, b_pose, s_pose,
        min_clearance_m=min_clearance_m,
        pg_store=store,
    )
    if not report["safe"]:
        raise GatewayError(
            "inter-arm collision/clearance violation at t=%.2fs (%s <-> %s, clearance=%.1f mm < %.1f mm)"
            % (
                report["worst_t_s"],
                report["b601_link"],
                report["so101_link"],
                report["min_clearance_m"] * 1000.0,
                min_clearance_m * 1000.0,
            ),
            422,
            extra={"inter_arm": report},
        )
    return report


def plan_targets(body):
    """One planning route for one or many tip points (B601 or SO-101)."""
    arm_id = str(body.get("arm") or "").strip()
    if arm_id:
        spec = get_arm_spec(arm_id)
        if spec.kind == "so101":
            started = time.time()
            mirror = pg_mirror()
            pg_plan_res = None
            if mirror is not None and hasattr(mirror.store, "plan_so101_one"):
                try:
                    pose = body.get("pose")
                    if pose is None:
                        pose = multi_arm.dump_arm_pose(spec)
                    opts = dict(body.get("options")) if isinstance(body.get("options"), dict) else {}
                    opts["frame"] = str(body.get("frame") or "arm").lower()
                    opts["base_pose"] = list(multi_arm.parse_base_pose(body.get("base_pose"), spec.base_pose))
                    if body.get("start_delay_s") is not None and "start_delay_s" not in opts:
                        opts["start_delay_s"] = body["start_delay_s"]
                    pg_plan_res = mirror.store.plan_so101_one(
                        PG_WORKSPACE,
                        pose,
                        body.get("targets"),
                        opts,
                        str(body.get("gripper") or "none").lower(),
                        spec.arm_id,
                    )
                except Exception as error:
                    if _is_db_outage(error):
                        raise GatewayError(str(error), 503) from error
                    raise GatewayError(str(error), 422) from error
            if isinstance(pg_plan_res, dict) and pg_plan_res.get("plan_id"):
                payload = pg_plan_res["payload"]
                summary = dict(pg_plan_res["summary"])
                plan_id = pg_plan_res["plan_id"]
                inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
                summary["compute_s"] = round(time.time() - started, 3)
                location, size = "pg:evidence.plan/%s" % plan_id, 0
            else:
                try:
                    payload, summary = multi_arm.plan_so101_request(body, spec)
                except (ValueError, RuntimeError) as error:
                    raise GatewayError(str(error), 422) from error
                inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
                plan_id = new_id()
                summary["compute_s"] = round(time.time() - started, 3)
                location, size = _save_plan_payload(plan_id, spec.arm_id, payload, summary)
            resp = {
                "ok": True,
                "id": plan_id,
                "arm": spec.arm_id,
                "path": location,
                "bytes": size,
                "summary": summary,
                "execute": EXECUTE,
            }
            if inter_arm is not None:
                resp["inter_arm"] = inter_arm
            return resp
    targets, gripper = compact_targets(body)
    pose = body.get("pose")
    if pose is None:
        pose = dump_pose()
    elif not isinstance(pose, dict) or "ids" not in pose:
        raise GatewayError("'pose' must be a rebot-edge dump when supplied")

    options = request_options(body)
    options.tip_m = request_tip_offset(body)
    # The same sag policy as /move (§7.3b): model compensation at the gains the
    # trajectory will be played at, plus the learned residual where a keyed map
    # exists for the active rig.
    options.kp_spec = str(body.get("kp") or KP)
    options.ik_pos_tol = max(float(options.ik_pos_tol), 0.010)
    has_action = any(bool(t.get("action")) for t in targets)
    started = time.time()
    if pg_mirror() is not None:
        # PG mode: 1 SQL round trip (plan_one computes + persists; no disk cache writes).
        # Route single targets with an explicit action (e.g. "twist", "grasp", "release")
        # through sequence planning so per-marker actions are never silently dropped.
        if gripper == "none" and not has_action and len(targets) != 1:
            raise GatewayError('gripper "none" takes exactly one target')
        target_arg = targets[0] if (gripper == "none" and not has_action) else targets
        try:
            res = pg_mirror().store.plan_one(
                PG_WORKSPACE, pose, target_arg, _options_json(options), PG_ARM)
        except Exception as error:
            status_code = 503 if _is_db_outage(error) else 422
            msg = str(error) if status_code == 503 else _clean_plan_error(error, options)
            advice = None if status_code == 503 else parse_ik_advice(msg)
            extra = {"advice": advice} if advice else None
            raise GatewayError(msg, status_code, extra=extra) from error
        plan_id = res["plan_id"]
        inter_arm = None
        if body.get("partner_static_q") is not None:
            inter_arm = _check_partner_static_clearance(
                body, "b601", _load_plan_payload(plan_id)
            )
            _remember_plan_partner(plan_id, body["partner_static_q"].get("arm"))
        summary = res["summary"]
        summary["compute_s"] = round(time.time() - started, 2)
        if any(
            t.get("action") == "twist"
            and abs(float(t.get("twist_deg", 360.0))) >= 180.0
            and float(t.get("twist_probe_lift_mm") or 0.0) <= 0.0
            for t in targets
        ):
            summary["advice_note"] = (
                "Uncalibrated multi-turn twist: if required turns are unknown, prefer single-stroke "
                "90 deg twists with twist_probe_lift_mm=12 and inspect probe_result."
            )
        logging.info("plan %s (substrate): %d waypoints, %.2f s, %.2f s to compute",
                     plan_id, summary["waypoints"], summary["duration_s"],
                     time.time() - started)
        resp = {"ok": True, "id": plan_id, "path": "pg:evidence.plan/%s" % plan_id,
                "bytes": 0, "summary": summary, "execute": EXECUTE}
        if inter_arm is not None:
            resp["inter_arm"] = inter_arm
        return resp
    options.calib_dir = str(CALIB_DIR)
    fp = _file_planner()
    try:
        if gripper == "none" and not has_action:
            if len(targets) != 1:
                raise GatewayError('gripper "none" takes exactly one target')
            payload, summary = fp.plan(pose, targets[0], options)
            label = "plan"
        else:
            payload, summary = fp.plan_sequence(pose, targets, options)
            label = "sequence"
    except fp.PlanError as error:
        msg = _clean_plan_error(error, options)
        advice = parse_ik_advice(msg)
        extra = {"advice": advice} if advice else None
        raise GatewayError(msg, 422, extra=extra) from error

    inter_arm = _check_partner_static_clearance(body, "b601", payload)
    plan_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    if inter_arm is not None and isinstance(body.get("partner_static_q"), dict):
        _remember_plan_partner(plan_id, body["partner_static_q"].get("arm"))
    raw = json.dumps(payload, separators=(",", ":"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("%s.json" % plan_id)
    path.write_text(raw, encoding="utf-8")
    location, size = str(path), path.stat().st_size

    if label == "sequence":
        tap_heights = summary.get("tap_heights_m") or []
        if tap_heights and all(value is not None for value in tap_heights):
            logging.info("sequence %s: %d markers, tap heights [%s] mm, %d waypoints, "
                         "%.2f s, %.2f s to compute",
                         plan_id, summary["markers"],
                         ", ".join("%.0f" % (float(height) * 1000) for height in tap_heights),
                         summary["waypoints"], summary["duration_s"],
                         time.time() - started)
        else:
            logging.info("sequence %s: %d markers, %d waypoints, %.2f s, %.2f s to compute",
                         plan_id, summary["markers"], summary["waypoints"],
                         summary["duration_s"], time.time() - started)
    else:
        logging.info("plan %s: tip offset %.0f mm, %d waypoints, %.2f s, "
                     "%.2f s to compute",
                     plan_id, options.tip_m * 1000, summary["waypoints"],
                     summary["duration_s"], time.time() - started)

    summary["compute_s"] = round(time.time() - started, 2)
    if any(
        t.get("action") == "twist"
        and abs(float(t.get("twist_deg", 360.0))) >= 180.0
        and float(t.get("twist_probe_lift_mm") or 0.0) <= 0.0
        for t in targets
    ):
        summary["advice_note"] = (
            "Uncalibrated multi-turn twist: if required turns are unknown, prefer single-stroke "
            "90 deg twists with twist_probe_lift_mm=12 and inspect probe_result."
        )
    resp = {"ok": True, "id": plan_id, "path": location, "bytes": size,
            "summary": summary, "execute": EXECUTE}
    if inter_arm is not None:
        resp["inter_arm"] = inter_arm
    return resp


def move_one(body):
    """Move the arm to a joint pose, in joint space, through the same gate.

    This exists for the automatic calibration sweep: it has to put the arm in
    eight specific poses without a human pressing a button eight times. It is
    not a general motion API -- there is no Cartesian target here, so there is
    no IK to fail, no singularity to cross, and no path that a collision check
    has not already approved against the capsule model.
    """
    if not EXECUTE:
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    # Moves are taped too (§5.2): the calibration sweeps are executions, and
    # their holds are the oracle's measurement points just like a plan's.
    # A caller that measures those holds afterwards needs to know the id the
    # telemetry lands under, so it may name the move itself (§7.4 coverage).
    requested_id = str(body.get("id") or "")
    if requested_id and not PLAN_ID.match(requested_id):
        raise GatewayError("'id' must look like %s, got %r" % (PLAN_ID.pattern, requested_id))
    move_id = requested_id or new_id()
    requested = body.get("targets")
    if requested is None:
        q = body.get("q")
        if not isinstance(q, (list, tuple)) or len(q) != 6:
            raise GatewayError("'q' must be six joint angles, or 'targets' a list of them")
        requested = [q]
    if not isinstance(requested, (list, tuple)) or not requested:
        raise GatewayError("'targets' must be a non-empty list")

    targets = []
    for item in requested:
        if not isinstance(item, (list, tuple)) or len(item) != 6:
            raise GatewayError("every target must be six joint angles")
        pose = np.asarray([float(v) for v in item], dtype=float)
        if not np.all(np.isfinite(pose)):
            raise GatewayError("every target must be finite")
        if not sweep.command_ok(pose):
            raise GatewayError("a target is outside the joint limits: [%s]"
                               % ", ".join("%+.3f" % v for v in pose), 422)
        if not sweep.within_limits(pose, margin=0.02):
            # The park pose sits on j2/j3's zero limit by design; commanding it is
            # fine, but a pose pressed against a limit is worth a line in the log.
            logging.info("a target is within 0.02 rad of a limit: [%s]",
                         ", ".join("%+.3f" % v for v in pose))
        targets.append(pose)

    current = dump_pose()
    if not isinstance(current.get("q"), list) or len(current["q"]) < 6:
        raise GatewayError("the edge's pose has no q", 502)
    q_from = np.asarray([float(v) for v in current["q"]], dtype=float)
    if q_from.size < 7:
        q_from = np.append(q_from, 0.0)
    # A torque-off joint can sag a few mrad past its limit at park (j2 rests just
    # below 0). Command the clamped start so every waypoint stays in the envelope;
    # the edge's align leg ramps from the measured pose to it. Only a small sag is
    # clamped -- a large excursion is a fault symptom, and validate must refuse it
    # rather than silently ramp the arm back from an abnormal pose. The task path
    # clamps its start the same way (plan_to_target).
    lower, upper = b601_ik.LIMITS[:, 0], b601_ik.LIMITS[:, 1]
    excursion = float(np.max(np.maximum(lower - q_from[:6], q_from[:6] - upper)))
    if 0.0 < excursion <= 0.02:
        logging.info("start pose sagged %.1f mrad past a limit: clamped to the envelope",
                     1000.0 * excursion)
        q_from[:6] = np.clip(q_from[:6], lower, upper)
    gripper = float(body["gripper"]) if "gripper" in body else float(q_from[6])

    if pg_mirror() is not None:
        # PG mode: 1 SQL call computes + persists + returns trajectory inline,
        # honoring requested_id (fixes coverage C5) and enforcing CAN bus health.
        opts = {"kp_spec": str(body.get("kp") or KP), "gripper": gripper,
                "hold": max(0.0, min(30.0, float(body.get("hold") or 0.0)))}
        if body.get("seconds") is not None:
            opts["seconds"] = body["seconds"]
        pose_arg = {"ids": current["ids"], "q": [float(v) for v in q_from]}
        tgt_arg = [[float(v) for v in t] for t in targets]
        try:
            res = pg_mirror().store.move_one(
                PG_WORKSPACE, pose_arg, tgt_arg, opts, PG_ARM, plan_id=requested_id or None)
        except Exception as error:
            status_code = 503 if _is_db_outage(error) else 422
            msg = str(error) if status_code == 503 else _clean_plan_error(error)
            raise GatewayError(msg, status_code) from error
        move_id = res["plan_id"]
        summary = res["summary"]
        trajectory = res["payload"]
        seconds = summary.get("leg_seconds") or [summary["seconds"]]
        hold = summary["hold"]
        applied = summary["sag_mrad"]
        location = "pg:evidence.plan/%s" % move_id
        if body.get("dry_run"):
            return {"ok": True, "id": move_id, "dry_run": True, "path": location,
                    "bytes": 0, "poses": summary["poses"],
                    "seconds": [round(float(v), 3) for v in seconds], "hold": hold,
                    "waypoints": len(trajectory["waypoints"]),
                    "duration_s": trajectory.get("duration_s")}
        _check_edge_can_up()
        query = urllib.parse.urlencode({"kp": str(body.get("kp") or KP),
                                        "kd": str(body.get("kd") or KD)})
        total = sum(seconds) + hold * len(targets)
        status, payload = edge_request("POST", "/play?" + query, body=trajectory,
                                       timeout=max(PLAY_TIMEOUT, 4.0 * total))
        if status != 200:
            save_telemetry(move_id, payload.get("telemetry"))
            logging.warning("edge aborted move %s: %s", move_id, payload.get("error"))
            raise GatewayError(payload.get("error", "the edge refused the move"), 502)
        logging.info("moved (substrate) through %d pose(s), %.1f s, sag %s mrad",
                     len(targets), sum(seconds), applied)
        save_telemetry(move_id, payload.get("telemetry"))
        answer = {"ok": True, "id": move_id, "seconds": round(sum(seconds), 2),
                  "hold": hold, "poses": summary["poses"], "sag_mrad": applied,
                  "pose": dump_pose()}
        if payload.get("telemetry") is not None:
            answer["telemetry"] = payload["telemetry"]
        return answer

    # Startup peel, shared with plan_to_target's unpark: the parked arm rests j4's
    # hinge on the j2 casing, and a wrist-driving first leg stalls motor 4 against
    # that contact. Always prepend the elbow lift when starting from rest so the arm
    # breaks contact before any such leg -- every /move from rest peels, exactly as
    # the task planner does. A caller already off the stops gets no extra leg.
    lift = sweep.unpark_pose(q_from[:6])
    unparked = not np.allclose(lift, q_from[:6], atol=1e-9)
    if unparked:
        targets.insert(0, lift)

    # Every leg, not just the first: a chain is only as safe as its worst
    # interpolation, and the segments between poses are new ground. It is checked
    # on the *targets*, because that is where the arm will actually be: the
    # gravity compensation below only raises the commands to get it there.
    chain = [q_from[:6]] + targets
    for index, (start, end) in enumerate(zip(chain, chain[1:]), start=1):
        if not sweep.path_safe(start, end):
            raise GatewayError(
                "leg %d of the move dips within a link radius of the worktop; move the arm "
                "clear first" % index, 422)

    _check_edge_can_up()

    # The controller has no integral term, so a joint under load rests tau_g/kp
    # away from its command. Command the offset so the arm *holds* the poses the
    # table was validated at -- it is the geometry that matters, not the number
    # in the file, and a 6 deg set-down is 60 mm at the tool.
    kp_spec = str(body.get("kp") or KP)
    kp = sweep.kp_vector(kp_spec)
    calib_dir = str(CALIB_DIR)
    commands = []
    applied = []
    for index, target in enumerate(targets):
        # The learned residual term (§7.3b), when a validated map exists for the
        # active rig and these gains; zeros otherwise. aim() clips the total.
        extra = sweep.active_sag_extra(target, kp_spec, calib_dir)
        command = sweep.aim(target, kp, extra_sag=extra)
        clipped = np.clip(command, b601_ik.LIMITS[:, 0], b601_ik.LIMITS[:, 1])
        if not np.allclose(clipped, command, atol=1e-9):
            logging.warning("pose %d is at a joint limit: %.0f mrad of sag cannot be "
                            "compensated", index + 1,
                            1000.0 * float(np.max(np.abs(command - clipped))))
        commands.append(clipped)
        applied.append(round(1000.0 * float(np.max(np.abs(clipped - target))), 1))

    chain = [q_from[:6]] + commands
    wanted = [sweep.seconds_for(start, end) for start, end in zip(chain, chain[1:])]
    given = body.get("seconds")
    if unparked and isinstance(given, (list, tuple)):
        # The caller's per-leg seconds describe its original targets; the peel leg
        # the gateway prepended takes the policy duration.
        given = [wanted[0]] + list(given)
    if given is None:
        seconds = list(wanted)
    elif isinstance(given, (list, tuple)):
        if len(given) != len(wanted):
            raise GatewayError("'seconds' must be one per leg (%d, got %d)"
                               % (len(wanted), len(given)))
        seconds = [max(value, float(given[index])) for index, value in enumerate(wanted)]
    else:
        seconds = [max(value, float(given)) for value in wanted]
    # A caller may ask for a slower leg, never a quicker one: the policy is the
    # floor, so even the error-path return to park cannot snap back.
    seconds = [max(sweep.MIN_SECONDS, min(sweep.MAX_SECONDS, value)) for value in seconds]
    # The board returns the arm to `q_from` when the file ends, so a hold at each
    # pose is the only window in which that pose physically exists -- the
    # calibration sweep picks its frames out of exactly those windows.
    hold = max(0.0, min(30.0, float(body.get("hold") or 0.0)))
    limits = [[float(lo), float(hi)] for lo, hi in b601_ik.LIMITS] + [[-0.1, 5.0]]
    points = [np.append(pose, gripper) for pose in chain]
    try:
        if len(targets) == 1:
            trajectory = traj.joint_move(q_from, points[-1], seconds[0], limits=limits,
                                         hold_s=hold,
                                         label="calibration move to [%s]"
                                               % ", ".join("%+.2f" % v for v in targets[0]))
        else:
            trajectory = traj.joint_sequence(points, seconds, hold_s=hold, limits=limits,
                                             label="%d poses, one pass" % len(targets))
    except ValueError as error:
        raise GatewayError(str(error), 422) from error

    # Persist the trajectory beside the telemetry it is about to produce, exactly
    # as /plan persists a plan. The oracle reads the hold windows out of this
    # record, so a move's holds are measurable the same way a plan's are (§5.2) --
    # and a dry run lets the caller read the REAL windows before the arm moves,
    # which is what schedules the coverage session's hold grabs (§7.4).
    raw = json.dumps(trajectory, separators=(",", ":"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("%s.json" % move_id)
    path.write_text(raw, encoding="utf-8")
    location, size = str(path), path.stat().st_size
    if body.get("dry_run"):
        return {"ok": True, "id": move_id, "dry_run": True, "path": location,
                "bytes": size, "poses": len(targets),
                "seconds": [round(float(value), 3) for value in seconds], "hold": hold,
                "waypoints": len(trajectory["waypoints"]),
                "duration_s": trajectory.get("duration_s")}

    query = urllib.parse.urlencode({
        "kp": str(body.get("kp") or KP),
        "kd": str(body.get("kd") or KD),
    })
    total = sum(seconds) + hold * len(targets)
    status, payload = edge_request("POST", "/play?" + query, body=trajectory,
                                   timeout=max(PLAY_TIMEOUT, 4.0 * total))
    if status != 200:
        # The edge attaches the playback log even on abort (§5.1): the abort
        # timestamp and the per-sample cmd/meas pairs are exactly the evidence
        # a fault needs. Persist it before raising, or the record dies with the
        # error and the fault becomes undiagnosable.
        save_telemetry(move_id, payload.get("telemetry"))
        logging.warning("edge aborted move %s: %s", move_id, payload.get("error"))
        raise GatewayError(payload.get("error", "the edge refused the move"), 502)

    # The arm is back at q_from now: that is the board's one-shot semantics, not
    # a failure. Whether the move *happened* is the sweep's question, and it
    # answers it from the poses recorded during the holds.
    logging.info("moved through %d pose(s), %.1f s of motion, held %.1f s each, "
                 "sag compensation %s mrad", len(targets), sum(seconds), hold, applied)
    telemetry = payload.get("telemetry")
    save_telemetry(move_id, telemetry)
    answer = {"ok": True, "id": move_id, "seconds": round(sum(seconds), 2), "hold": hold,
              "poses": len(targets), "sag_mrad": applied, "pose": dump_pose()}
    if telemetry is not None:
        answer["telemetry"] = telemetry
        gs = summarize_grasp_telemetry(telemetry)
        if gs is not None:
            answer["grasp_summary"] = gs
    return answer


def home_arm_request(body):
    """Plan (and optionally execute) a safe lift-then-fold return-home move for SO-101."""
    arm_id = str(body.get("arm") or "so101").strip().lower()
    spec = get_arm_spec(arm_id)
    if spec.kind != "so101":
        raise GatewayError(
            "POST /home is currently implemented for SO-101 arms (B601 returns home automatically at end of /play)",
            400,
        )
    started = time.time()
    mirror = pg_mirror()
    pg_home_res = None
    if mirror is not None and hasattr(mirror.store, "plan_so101_home_one"):
        try:
            pose = body.get("pose")
            if pose is None:
                pose = multi_arm.dump_arm_pose(spec)
            opts = dict(body.get("options")) if isinstance(body.get("options"), dict) else {}
            if body.get("home_q") is not None and "home_q" not in opts:
                opts["home_q"] = body["home_q"]
            if body.get("start_delay_s") is not None and "start_delay_s" not in opts:
                opts["start_delay_s"] = body["start_delay_s"]
            pg_home_res = mirror.store.plan_so101_home_one(PG_WORKSPACE, pose, opts, spec.arm_id)
        except Exception as error:
            if _is_db_outage(error):
                raise GatewayError(str(error), 503) from error
            raise GatewayError(str(error), 422) from error
    if isinstance(pg_home_res, dict) and pg_home_res.get("plan_id"):
        payload = pg_home_res["payload"]
        summary = dict(pg_home_res["summary"])
        plan_id = pg_home_res["plan_id"]
        inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
        summary["compute_s"] = round(time.time() - started, 3)
        location, size = "pg:evidence.plan/%s" % plan_id, 0
    else:
        try:
            payload, summary = multi_arm.plan_so101_home_request(body, spec)
        except (ValueError, RuntimeError) as error:
            raise GatewayError(str(error), 422) from error
        inter_arm = _check_partner_static_clearance(body, spec.arm_id, payload)
        plan_id = new_id()
        summary["compute_s"] = round(time.time() - started, 3)
        location, size = _save_plan_payload(plan_id, spec.arm_id, payload, summary)

    if body.get("dry_run") or body.get("plan_only"):
        resp = {
            "ok": True,
            "id": plan_id,
            "arm": spec.arm_id,
            "dry_run": True,
            "path": location,
            "bytes": size,
            "summary": summary,
            "execute": EXECUTE,
        }
        if inter_arm is not None:
            resp["inter_arm"] = inter_arm
        return resp

    if not EXECUTE:
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    exec_body = {"id": plan_id}
    if body.get("fast"):
        exec_body["fast"] = True
    if body.get("speed") is not None:
        exec_body["speed"] = body["speed"]
    answer = execute_one(exec_body)
    answer["arm"] = spec.arm_id
    answer["summary"] = summary
    if inter_arm is not None:
        answer["inter_arm"] = inter_arm
    return answer


def stop_playback(body=None):
    """Interrupt in-progress edge playback (one arm, or arm='all' to stop every configured arm)."""
    arm = str((body or {}).get("arm") or "").strip()
    if arm == "all":
        reg = get_arm_registry()
        results = {}
        for arm_id, spec in reg.items():
            try:
                st, pay = multi_arm.arm_edge_request(spec, "POST", "/stop", timeout=10)
                results[arm_id] = {"ok": st == 200, **pay}
            except RuntimeError as error:
                results[arm_id] = {"ok": False, "error": str(error)}
        return {"ok": all(r.get("ok") for r in results.values()), "arms": results}
    if arm and arm != "b601":
        status, payload = edge_request("POST", "/stop", timeout=10, arm=arm)
    else:
        status, payload = edge_request("POST", "/stop", timeout=10)
    if status != 200:
        raise GatewayError(payload.get("error", "the edge refused /stop"), 502)
    return {"ok": True, **payload}


def _audit_plan_for_shadow(trajectory):
    """Run the trajectory saturation audit without touching hardware."""
    tests_dir = str(ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import check_trajectory_log
    return check_trajectory_log.audit_trajectory(trajectory)


GRIPPER_FORCE_PROFILES = {
    "gentle": 1.5,    # hollow caps, paper cups, fragile/soft objects
    "standard": 2.2,  # plastic bottles, boxes, everyday bench objects
    "firm": 3.5,      # heavy/dense rigid tools and full containers
}


def summarize_grasp_telemetry(telemetry) -> dict | None:
    """Extract compact contact, stiffness, deformation, and slip signals for agents."""
    if not isinstance(telemetry, dict):
        return None
    contacts = [c for c in (telemetry.get("gripper_contacts") or []) if isinstance(c, dict)]
    slips = [s for s in (telemetry.get("grasp_slips") or []) if isinstance(s, dict)]
    samples = [s for s in (telemetry.get("samples") or []) if isinstance(s, dict)]
    if not contacts and not slips and not samples:
        return None

    latched_reason = None
    stiffness = None
    max_deform = None
    slip_escalations = 0
    for c in contacts:
        r = c.get("reason")
        if r:
            latched_reason = str(r)
        if r == "slip_escalate":
            slip_escalations += 1
        raw_k = c.get("stiffness_nm_per_rad")
        if not isinstance(raw_k, bool) and isinstance(raw_k, (int, float)) and math.isfinite(float(raw_k)):
            stiffness = round(float(raw_k), 2)
        raw_d = c.get("deformation_rad")
        if not isinstance(raw_d, bool) and isinstance(raw_d, (int, float)) and math.isfinite(float(raw_d)):
            d = float(raw_d)
            max_deform = round(d if max_deform is None else max(max_deform, d), 4)

    peak_j7 = 0.0
    peak_tq6 = 0.0
    for s in samples:
        tau = s.get("tau")
        if isinstance(tau, list):
            if len(tau) >= 6:
                v5 = tau[5]
                if not isinstance(v5, bool) and isinstance(v5, (int, float)) and math.isfinite(float(v5)):
                    peak_tq6 = max(peak_tq6, abs(float(v5)))
            if len(tau) >= 7:
                v6 = tau[6]
                if not isinstance(v6, bool) and isinstance(v6, (int, float)) and math.isfinite(float(v6)):
                    peak_j7 = max(peak_j7, max(0.0, -float(v6)))

    if latched_reason == "deformation_cap" or (stiffness is not None and stiffness < 12.0):
        suggested_profile = "gentle"
    elif slip_escalations >= 2 or len(slips) > 0:
        suggested_profile = "firm"
    else:
        suggested_profile = "standard"

    return {
        "contacts_count": len(contacts),
        "latched_reason": latched_reason,
        "stiffness_nm_per_rad": stiffness,
        "deformation_rad": max_deform,
        "slip_escalations": slip_escalations,
        "grasp_slips": len(slips),
        "peak_j7_torque_nm": round(peak_j7, 3),
        "peak_tq6_nm": round(peak_tq6, 3),
        "suggested_profile": suggested_profile,
    }


def _prior_store() -> object_priors.ObjectPriorStore:
    mirror = pg_mirror()
    return object_priors.ObjectPriorStore(
        OUT_DIR.parent / "object_priors.json",
        pg_store=mirror.store if mirror is not None else None,
        workspace_id=PG_WORKSPACE,
    )


def _b601_play_query(body) -> str:
    """Build `/play` query params for B601, validating `gripper_max_torque` / `gripper_force_profile`."""
    params = {
        "kp": str(body.get("kp") or KP),
        "kd": str(body.get("kd") or KD),
    }
    raw_tq = body.get("gripper_max_torque")
    if raw_tq is None:
        raw_prof = body.get("gripper_force_profile")
        if raw_prof is None:
            raw_prof = (os.environ.get("REBOT_GRIPPER_FORCE_PROFILE") or "").strip() or None
        if raw_prof is not None:
            prof = str(raw_prof).strip().lower()
            if prof not in GRIPPER_FORCE_PROFILES:
                raise GatewayError(
                    "'gripper_force_profile' must be one of %s (got %r)"
                    % (", ".join(sorted(GRIPPER_FORCE_PROFILES)), raw_prof)
                )
            raw_tq = GRIPPER_FORCE_PROFILES[prof]
    if raw_tq is None:
        env_tq = (os.environ.get("REBOT_GRIPPER_MAX_TORQUE") or "").strip()
        if env_tq:
            raw_tq = env_tq
    if raw_tq is not None:
        if isinstance(raw_tq, bool):
            raise GatewayError("'gripper_max_torque' must be a finite number in [0.5, 6.0] Nm")
        try:
            tq_nm = float(raw_tq)
        except (TypeError, ValueError) as error:
            raise GatewayError("'gripper_max_torque' must be a finite number in [0.5, 6.0] Nm") from error
        if not math.isfinite(tq_nm) or not (0.5 <= tq_nm <= 6.0):
            raise GatewayError("'gripper_max_torque' must be in [0.5, 6.0] Nm (got %r)" % (raw_tq,))
        params["gripper_max_torque"] = f"{tq_nm:.3f}"
    return urllib.parse.urlencode(params)


_PLAN_PARTNER_LOCK = threading.Lock()
_PLAN_PARTNER_ARM: dict[str, str] = {}


def _remember_plan_partner(plan_id: str, arm_name) -> None:
    if not plan_id or not arm_name:
        return
    clean_arm = str(arm_name).strip().lower()
    with _PLAN_PARTNER_LOCK:
        _PLAN_PARTNER_ARM[str(plan_id)] = clean_arm
        while len(_PLAN_PARTNER_ARM) > 256:
            _PLAN_PARTNER_ARM.pop(next(iter(_PLAN_PARTNER_ARM)))
    mirror = pg_mirror()
    if mirror is not None and hasattr(mirror.store, "plan_set_partner"):
        try:
            mirror.store.plan_set_partner(str(plan_id), clean_arm)
        except Exception as exc:  # noqa: BLE001 - best-effort provenance
            logging.debug("plan_set_partner(%s, %s) failed: %s", plan_id, clean_arm, exc)


def _get_plan_partner(plan_id: str) -> str | None:
    with _PLAN_PARTNER_LOCK:
        cached = _PLAN_PARTNER_ARM.get(str(plan_id))
    if cached:
        return cached
    mirror = pg_mirror()
    if mirror is not None and hasattr(mirror.store, "plan_get_partner"):
        try:
            val = mirror.store.plan_get_partner(str(plan_id))
            if val:
                with _PLAN_PARTNER_LOCK:
                    _PLAN_PARTNER_ARM[str(plan_id)] = str(val)
                return str(val)
        except Exception as exc:  # noqa: BLE001
            logging.debug("plan_get_partner(%s) failed: %s", plan_id, exc)
    return None


def execute_one(body):
    shadow = bool(body.get("shadow")) or SHADOW
    if not shadow and not EXECUTE:
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    plan_id = str(body.get("id") or "")
    if not PLAN_ID.match(plan_id):
        raise GatewayError("'id' must be a plan id")
    trajectory = _load_plan_payload(plan_id)
    if shadow:
        audit = _audit_plan_for_shadow(trajectory)
        logging.info("shadow mode plan %s: audit_ok=%s warnings=%d",
                     plan_id, audit.get("ok"), len(audit.get("warnings") or []))
        return {
            "ok": True,
            "id": plan_id,
            "executed": False,
            "shadow": True,
            "stopped": False,
            "grasp_missed": False,
            "audit": audit,
            "log": "shadow mode: trajectory audited without commanding the arm",
        }
    arm_id = str(
        body.get("arm")
        or trajectory.get("arm_id")
        or ("so101" if trajectory.get("arm_kind") == "so101" else "b601")
    ).strip()
    spec = get_arm_spec(arm_id)
    probe_plan = None
    so101_baseline_loads = None
    so101_probe_samples: list[dict] = []
    so101_samples_lock = threading.Lock()
    poll_stop = threading.Event()
    poll_thread = None
    if spec.kind == "so101":
        qparams = {}
        if body.get("fast"):
            qparams["fast"] = "1"
        if body.get("speed") is not None:
            qparams["speed"] = str(body["speed"])
        path = "/play" + (("?" + urllib.parse.urlencode(qparams)) if qparams else "")
        status, payload = edge_request("POST", path, body=trajectory, timeout=PLAY_TIMEOUT, arm=spec.arm_id)
    else:
        query = _b601_play_query(body)
        probe_plan = probe_telemetry.detect_probe_plan(trajectory)
        raw_mon = body.get("monitor_partner")
        has_partner_plan = _get_plan_partner(plan_id) == "so101"
        should_poll_partner = (
            probe_plan is not None
            and probe_plan.get("monitor_partner")
            and raw_mon is not False
            and (
                raw_mon is True
                or has_partner_plan
                or probe_plan.get("probe_kind") == "twist_detachment"
            )
        )
        if should_poll_partner:
            reg = get_arm_registry()
            if "so101" in reg:
                try:
                    partner_pose = dump_pose(arm="so101", timeout=1.0)
                    if isinstance(partner_pose.get("load_pct"), list):
                        loads = [float(v) for v in partner_pose["load_pct"]]
                        if all(math.isfinite(v) for v in loads):
                            so101_baseline_loads = loads
                except Exception as exc:  # noqa: BLE001 - best-effort load sampling; collision already checked at /plan
                    logging.debug("execute_one: could not read SO-101 baseline loads for probe: %s", exc)
                if so101_baseline_loads is not None:
                    poll_thread = threading.Thread(
                        target=uncap_probe.poll_partner_loads,
                        args=(
                            lambda: dump_pose(arm="so101", timeout=1.0),
                            poll_stop,
                            time.monotonic(),
                            so101_probe_samples,
                        ),
                        kwargs={"lock": so101_samples_lock},
                        daemon=True,
                    )
                    poll_thread.start()
        try:
            status, payload = edge_request("POST", "/play?" + query, body=trajectory, timeout=PLAY_TIMEOUT)
        finally:
            if poll_thread is not None:
                poll_stop.set()
                poll_thread.join(timeout=2.0)
    if status != 200:
        # Same rule as /move: an aborted playback's log is evidence, not noise.
        save_telemetry(plan_id, payload.get("telemetry"))
        logging.warning("edge aborted plan %s: %s", plan_id, payload.get("error"))
        raise GatewayError(payload.get("error", "the edge refused the trajectory"), 502)

    stopped = bool(payload.get("stopped"))
    grasp_missed = bool(payload.get("grasp_missed"))
    aborted = stopped or grasp_missed
    logging.info("edge played %s: executed=%s stopped=%s grasp_missed=%s",
                 plan_id, payload.get("executed"), stopped, grasp_missed)
    # The full log as the edge sent it goes to disk for the oracle; the same
    # (already downsampled) block rides in the response next to executed/log.
    telemetry = payload.get("telemetry")
    with so101_samples_lock:
        so101_snapshot = list(so101_probe_samples)

    pg_probe_done = False
    pg_gs = None
    pg_pr = None
    mirror = pg_mirror()
    if (
        mirror is not None
        and spec.kind == "b601"
        and isinstance(telemetry, dict)
        and hasattr(mirror.store, "record_probe_telemetry")
    ):
        try:
            raw_tel = json.dumps(telemetry, separators=(",", ":")).encode("utf-8")
            thresh_arg = body.get("probe_thresholds") if isinstance(body.get("probe_thresholds"), dict) else None
            rec = mirror.store.record_probe_telemetry(
                PG_WORKSPACE,
                plan_id,
                plan_id,
                PG_ARM,
                raw_tel,
                sweep.format_kp_spec(telemetry.get("kp")),
                aborted=aborted,
                so101_baseline=so101_baseline_loads,
                so101_samples=so101_snapshot or None,
                thresholds=thresh_arg,
            )
            if isinstance(rec, dict):
                pg_gs = rec.get("grasp_summary")
                pg_pr = rec.get("probe_result")
                pg_probe_done = True
        except Exception as exc:  # noqa: BLE001 - §8.4: DB failure never fails a move
            logging.warning("PG record_probe_telemetry for %s failed, falling back to Python: %s", plan_id, exc)

    if not pg_probe_done:
        save_telemetry(plan_id, telemetry)

    answer = {
        "ok": not aborted,
        "id": plan_id,
        "executed": False if aborted else bool(payload.get("executed", True)),
        "stopped": stopped,
        "grasp_missed": grasp_missed,
        "log": str(payload.get("output", ""))[-4000:],
    }
    if aborted:
        answer["error"] = str(
            payload.get("error")
            or payload.get("note")
            or ("grasp missed (motor-7 proprioception)" if grasp_missed else "playback stopped early via /stop")
        )
    if telemetry is not None:
        answer["telemetry"] = telemetry
        if pg_probe_done:
            if pg_gs is not None:
                answer["grasp_summary"] = pg_gs
            if pg_pr is not None:
                answer["probe_result"] = pg_pr
        else:
            gs = summarize_grasp_telemetry(telemetry)
            if gs is not None:
                answer["grasp_summary"] = gs
            if probe_plan is not None and not aborted:
                try:
                    thresh = uncap_probe.parse_thresholds(body.get("probe_thresholds"))
                except ValueError:
                    thresh = uncap_probe.ProbeThresholds()
                pr = probe_telemetry.evaluate_trajectory_probe(
                    trajectory,
                    telemetry,
                    probe_plan=probe_plan,
                    so101_baseline_loads=so101_baseline_loads,
                    so101_probe_samples=so101_snapshot,
                    uncap_thresholds=thresh,
                )
                if pr is not None:
                    answer["probe_result"] = pr
    return answer


def check_inter_arm_request(body):
    """Read-only B601 <-> SO-101 clearance check at a pair of joint poses."""
    b601_q = body.get("b601_q")
    so101_q = body.get("so101_q")
    if not isinstance(b601_q, list) or not isinstance(so101_q, list):
        raise GatewayError("'b601_q' and 'so101_q' must be joint angle lists")
    reg = get_arm_registry()
    poses = body.get("base_poses") if isinstance(body.get("base_poses"), dict) else {}
    b_pose = poses.get("b601", reg["b601"].base_pose if "b601" in reg else multi_arm.DEFAULT_B601_BASE_POSE)
    s_pose = poses.get("so101", reg["so101"].base_pose if "so101" in reg else multi_arm.DEFAULT_SO101_BASE_POSE)
    store = pg_mirror().store if pg_mirror() is not None else None
    try:
        res = multi_arm.check_inter_arm_pose(b601_q, so101_q, b_pose, s_pose, pg_store=store)
    except ValueError as error:
        raise GatewayError(str(error), 400) from error
    return {"ok": True, **res}


def _persist_group_record(group_id: str, record: dict) -> str:
    """Persist a multi-arm plan group to OUT_DIR and (when configured) Postgres."""
    mirror = pg_mirror()
    if mirror is not None:
        try:
            with multi_arm._pg_connect(mirror.store) as conn:
                ep_id = group_id
                conn.execute(
                    "INSERT INTO evidence.episode (episode_id, workspace_id, arm_ids, kind) "
                    "VALUES (%s, %s, %s::jsonb, 'execution') ON CONFLICT (episode_id) DO NOTHING",
                    (ep_id, PG_WORKSPACE, json.dumps(sorted(record["plans"].keys()))),
                )
                conn.execute(
                    "INSERT INTO evidence.plan_group (group_id, episode_id, workspace_id, arm_ids) "
                    "VALUES (%s, %s, %s, %s::jsonb) ON CONFLICT (group_id) DO NOTHING",
                    (group_id, ep_id, PG_WORKSPACE, json.dumps(sorted(record["plans"].keys()))),
                )
                arm_ids = sorted(record["plans"].keys())
                if record.get("sync") == "rendezvous" and len(arm_ids) >= 2:
                    row = conn.execute(
                        "INSERT INTO coord.rendezvous (group_id, arm_a, arm_b) "
                        "VALUES (%s, %s, %s) RETURNING id",
                        (group_id, arm_ids[0], arm_ids[1]),
                    ).fetchone()
                    rv_id = multi_arm._row_first(row, "id")
                    if rv_id is not None:
                        record["rendezvous_id"] = int(rv_id)
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG plan_group persist for %s failed: %s", group_id, exc)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("%s.group.json" % group_id)
    path.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    return str(path)


def plan_group_request(body):
    """Plan a coordinated B601 + SO-101 motion group with inter-arm collision checking."""
    arms_req = body.get("arms")
    if not isinstance(arms_req, dict) or len(arms_req) < 2:
        raise GatewayError("'arms' must be an object with at least two arms (e.g. b601 and so101)")
    sync_mode = str(body.get("sync") or "simultaneous").strip().lower()
    if sync_mode not in ("simultaneous", "rendezvous"):
        raise GatewayError("'sync' must be 'simultaneous' or 'rendezvous'")
    align_mode = str(body.get("align") or "retime").strip().lower()
    if align_mode not in ("retime", "pad", "none"):
        raise GatewayError("'align' must be 'retime', 'pad', or 'none'")
    frame = str(body.get("frame") or "world").strip().lower()
    if frame not in ("world", "arm"):
        raise GatewayError("'frame' must be 'world' or 'arm'")
    min_clearance_m = float(body.get("min_clearance_m", 0.015))
    if not math.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise GatewayError("'min_clearance_m' must be a non-negative finite number")

    reg = get_arm_registry()
    base_poses_override = body.get("base_poses") if isinstance(body.get("base_poses"), dict) else {}
    planned_trajs = {}
    planned_summaries = {}
    resolved_base_poses = {}

    for arm_id, arm_body in arms_req.items():
        if arm_id not in reg:
            raise GatewayError("arm '%s' is not configured (available: %s)"
                               % (arm_id, ", ".join(sorted(reg))), 404)
        if not isinstance(arm_body, dict):
            raise GatewayError("arms.%s must be a JSON object" % arm_id)
        spec = reg[arm_id]
        base_pose = multi_arm.parse_base_pose(base_poses_override.get(arm_id), spec.base_pose)
        resolved_base_poses[arm_id] = list(base_pose)

        if spec.kind == "so101":
            req_copy = dict(arm_body)
            raw_delay = req_copy.pop("start_delay_s", 0.0)
            if isinstance(raw_delay, bool):
                raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id)
            try:
                delay_s = float(raw_delay or 0.0)
            except (TypeError, ValueError) as error:
                raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id) from error
            if not math.isfinite(delay_s) or not (0.0 <= delay_s <= 120.0):
                raise GatewayError("arms.%s.start_delay_s must be in [0, 120]" % arm_id)
            req_copy.setdefault("frame", frame)
            req_copy["base_pose"] = list(base_pose)
            try:
                traj_doc, summary = multi_arm.plan_so101_request(req_copy, spec)
            except (ValueError, RuntimeError) as error:
                raise GatewayError("so101 plan failed: %s" % error, 422) from error
            if delay_s > 0.0:
                traj_doc = so101_ik.prepend_dwell(traj_doc, delay_s)
                summary["duration_s"] = traj_doc.get("duration_s", summary.get("duration_s"))
                summary["waypoints"] = len(traj_doc.get("waypoints") or [])
            planned_trajs[arm_id] = traj_doc
            planned_summaries[arm_id] = summary
        else:
            req_copy = dict(arm_body)
            raw_delay = req_copy.pop("start_delay_s", 0.0)
            raw_grasp_hold = req_copy.pop("grasp_hold_s", 0.0)
            if isinstance(raw_delay, bool):
                raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id)
            if isinstance(raw_grasp_hold, bool):
                raise GatewayError("arms.%s.grasp_hold_s must be a number" % arm_id)
            try:
                delay_s = float(raw_delay or 0.0)
            except (TypeError, ValueError) as error:
                raise GatewayError("arms.%s.start_delay_s must be a number" % arm_id) from error
            try:
                grasp_hold_s = float(raw_grasp_hold or 0.0)
            except (TypeError, ValueError) as error:
                raise GatewayError("arms.%s.grasp_hold_s must be a number" % arm_id) from error
            if not math.isfinite(delay_s) or not (0.0 <= delay_s <= 120.0):
                raise GatewayError("arms.%s.start_delay_s must be in [0, 120]" % arm_id)
            if not math.isfinite(grasp_hold_s) or not (0.0 <= grasp_hold_s <= 120.0):
                raise GatewayError("arms.%s.grasp_hold_s must be in [0, 120]" % arm_id)
            req_copy["targets"] = multi_arm.convert_targets_frame(
                arm_body.get("targets") or [], frame, base_pose
            )
            req_copy.setdefault("gripper", "none")
            res = plan_targets(req_copy)
            traj_doc = _load_plan_payload(res["id"])
            if grasp_hold_s > 0.0:
                try:
                    traj_doc = so101_ik.insert_dwell_at_grasp(traj_doc, grasp_hold_s)
                except ValueError as error:
                    raise GatewayError("arms.%s.grasp_hold_s failed: %s" % (arm_id, error), 422) from error
                res["summary"]["duration_s"] = traj_doc.get("duration_s", res["summary"].get("duration_s"))
                res["summary"]["waypoints"] = len(traj_doc.get("waypoints") or [])
            if delay_s > 0.0:
                traj_doc = so101_ik.prepend_dwell(traj_doc, delay_s)
                res["summary"]["duration_s"] = traj_doc.get("duration_s", res["summary"].get("duration_s"))
                res["summary"]["waypoints"] = len(traj_doc.get("waypoints") or [])
            traj_doc["arm_id"] = arm_id
            planned_trajs[arm_id] = traj_doc
            planned_summaries[arm_id] = res["summary"]

    # In simultaneous mode with align="retime" (default), stretch shorter trajectories
    # to match the longest arm without speeding up either arm. With align="pad" or "none",
    # preserve exact per-arm phase timings (e.g. fast clamp + hold while partner twists).
    if sync_mode == "simultaneous" and align_mode == "retime":
        max_dur = max(float(t["waypoints"][-1]["t"]) for t in planned_trajs.values())
        for arm_id, tdoc in list(planned_trajs.items()):
            aligned = so101_ik.retime_trajectory(tdoc, max_dur)
            planned_trajs[arm_id] = aligned
            planned_summaries[arm_id]["duration_s"] = aligned.get("duration_s", max_dur)

    # Inter-arm collision sweep for B601 <-> SO-101 pairs.
    inter_arm_report = None
    if "b601" in planned_trajs and "so101" in planned_trajs:
        store = pg_mirror().store if pg_mirror() is not None else None
        inter_arm_report = multi_arm.check_inter_arm_trajectories(
            planned_trajs["b601"],
            planned_trajs["so101"],
            resolved_base_poses["b601"],
            resolved_base_poses["so101"],
            min_clearance_m=min_clearance_m,
            pg_store=store,
        )
        if not inter_arm_report["safe"]:
            raise GatewayError(
                "inter-arm collision/clearance violation at t=%.2fs (%s <-> %s, clearance=%.1f mm < %.1f mm)"
                % (
                    inter_arm_report["worst_t_s"],
                    inter_arm_report["b601_link"],
                    inter_arm_report["so101_link"],
                    inter_arm_report["min_clearance_m"] * 1000.0,
                    min_clearance_m * 1000.0,
                ),
                422,
                extra={"inter_arm": inter_arm_report},
            )

    group_id = new_id()
    plan_ids = {arm_id: new_id() for arm_id in planned_trajs}
    mirror = pg_mirror()
    pg_group_saved = False
    rv_id = None
    if mirror is not None and hasattr(mirror.store, "plan_group_save"):
        try:
            plans_payload = {
                arm_id: {"plan_id": plan_ids[arm_id], "payload": tdoc}
                for arm_id, tdoc in planned_trajs.items()
            }
            pg_res = mirror.store.plan_group_save(
                PG_WORKSPACE,
                group_id,
                sync=sync_mode,
                align=align_mode,
                frame=frame,
                base_poses=resolved_base_poses,
                plans=plans_payload,
                summaries=planned_summaries,
                inter_arm=inter_arm_report,
                ttl_s=MAX_AGE_S,
            )
            if isinstance(pg_res, dict):
                plan_ids = pg_res.get("plans") or plan_ids
                rv_id = pg_res.get("rendezvous_id")
                pg_group_saved = True
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG plan_group_save for %s failed, falling back to disk: %s", group_id, exc)

    if not pg_group_saved:
        for arm_id, tdoc in planned_trajs.items():
            _save_plan_payload(plan_ids[arm_id], arm_id, tdoc, planned_summaries[arm_id])
        record = {
            "group_id": group_id,
            "sync": sync_mode,
            "align": align_mode,
            "frame": frame,
            "created_at": time.time(),
            "base_poses": resolved_base_poses,
            "plans": plan_ids,
            "summaries": planned_summaries,
            "inter_arm": inter_arm_report,
        }
        _persist_group_record(group_id, record)
        rv_id = record.get("rendezvous_id")

    return {
        "ok": True,
        "group_id": group_id,
        "sync": sync_mode,
        "align": align_mode,
        "plans": plan_ids,
        "summaries": planned_summaries,
        "inter_arm": inter_arm_report,
        "rendezvous_id": rv_id,
        "execute": EXECUTE,
    }


def execute_group_request(body):
    """Execute a planned multi-arm group with synchronized start and partner-abort `/stop`."""
    if not EXECUTE:
        raise GatewayError("execution is disabled on this host (REBOT_EXECUTE=1 to allow it)", 403)
    group_id = str(body.get("group_id") or "")
    if not PLAN_ID.match(group_id):
        raise GatewayError("'group_id' must be a valid plan group id")

    record = None
    mirror = pg_mirror()
    if mirror is not None and hasattr(mirror.store, "group_fetch"):
        try:
            fetched = mirror.store.group_fetch(group_id, max_age_s=MAX_AGE_S)
            if isinstance(fetched, dict):
                if fetched.get("expired"):
                    raise GatewayError(
                        "plan group %s is %.0f s old (limit %.0f s): plan again"
                        % (group_id, float(fetched.get("age_s") or MAX_AGE_S), MAX_AGE_S),
                        409,
                    )
                record = fetched
        except GatewayError:
            raise
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG group_fetch for %s failed, checking disk fallback: %s", group_id, exc)

    if record is None:
        group_path = OUT_DIR / ("%s.group.json" % group_id)
        if not group_path.is_file():
            raise GatewayError("no plan group %s found" % group_id, 404)
        record = json.loads(group_path.read_text(encoding="utf-8"))
        age = time.time() - float(record.get("created_at") or group_path.stat().st_mtime)
        if age > MAX_AGE_S:
            raise GatewayError("plan group %s is %.0f s old (limit %.0f s): plan again"
                               % (group_id, age, MAX_AGE_S), 409)

    reg = get_arm_registry()
    arm_specs = {}
    arm_trajs = {}
    for arm_id, pid in record["plans"].items():
        if arm_id not in reg:
            raise GatewayError("arm '%s' is no longer configured" % arm_id, 503)
        arm_specs[arm_id] = reg[arm_id]
        arm_trajs[arm_id] = _load_plan_payload(pid)

    def query_for(spec: multi_arm.ArmSpec) -> str:
        if spec.kind == "so101":
            qp = {}
            if body.get("fast"):
                qp["fast"] = "1"
            return urllib.parse.urlencode(qp)
        return _b601_play_query(body)

    rv_id = record.get("rendezvous_id")
    mirror = pg_mirror()

    def on_rv(event: str):
        if rv_id is None or mirror is None:
            return event
        try:
            with multi_arm._pg_connect(mirror.store) as conn:
                row = conn.execute("SELECT rendezvous_transition(%s, %s) AS state", (rv_id, event)).fetchone()
                return multi_arm._row_first(row, "state")
        except Exception as exc:  # noqa: BLE001
            logging.warning("rendezvous_transition(%s, %s) failed: %s", rv_id, event, exc)
            return None

    raw_lead = body.get("start_lead_ms", 350)
    try:
        start_lead_ms = max(0, min(15_000, int(raw_lead)))
    except (TypeError, ValueError) as error:
        raise GatewayError("'start_lead_ms' must be an integer in 0..15000") from error

    result = multi_arm.execute_group_trajectories(
        group_id,
        str(record.get("sync") or "simultaneous"),
        arm_specs,
        arm_trajs,
        play_query_for=query_for,
        play_timeout=PLAY_TIMEOUT,
        start_lead_ms=start_lead_ms,
        on_rendezvous_event=on_rv,
    )
    for arm_id, arm_res in result["arms"].items():
        tel = arm_res.get("telemetry")
        if tel is not None:
            pid = record["plans"][arm_id]
            pg_done = False
            if (
                mirror is not None
                and arm_specs[arm_id].kind == "b601"
                and isinstance(tel, dict)
                and hasattr(mirror.store, "record_probe_telemetry")
            ):
                try:
                    rec = mirror.store.record_probe_telemetry(
                        PG_WORKSPACE,
                        pid,
                        pid,
                        PG_ARM,
                        json.dumps(tel, separators=(",", ":")).encode("utf-8"),
                        sweep.format_kp_spec(tel.get("kp")),
                        aborted=not bool(arm_res.get("ok")),
                    )
                    if isinstance(rec, dict):
                        if rec.get("grasp_summary") is not None:
                            arm_res["grasp_summary"] = rec["grasp_summary"]
                        if rec.get("probe_result") is not None:
                            arm_res["probe_result"] = rec["probe_result"]
                        pg_done = True
                except Exception as exc:  # noqa: BLE001
                    logging.warning("PG record_probe_telemetry for group %s/%s failed: %s", group_id, arm_id, exc)
            if not pg_done:
                save_telemetry(pid, tel)
                gs = summarize_grasp_telemetry(tel)
                if gs is not None:
                    arm_res["grasp_summary"] = gs
    return result


def priors_get_request(query: dict):
    """Lookup one object prior (by object_key or cap_diameter_mm) or list recent priors."""
    store = _prior_store()
    raw_key = (query.get("object_key") or [None])[0]
    raw_diam = (query.get("cap_diameter_mm") or [None])[0]
    raw_tol = (query.get("tolerance_mm") or [None])[0]
    if raw_key or raw_diam is not None:
        try:
            diam = float(raw_diam) if raw_diam is not None else None
            tol = float(raw_tol) if raw_tol is not None else 4.0
            match = store.lookup(object_key=raw_key, cap_diameter_mm=diam, tolerance_mm=tol)
        except ValueError as error:
            raise GatewayError(str(error), 400) from error
        return {
            "ok": True,
            "found": match is not None,
            "calibrated": match is not None,
            "prior": match,
        }
    return {"ok": True, "priors": store.list_priors()}


def priors_upsert_request(body: dict):
    """Persist or update a calibrated physical object prior."""
    try:
        saved = _prior_store().upsert(body)
    except ValueError as error:
        raise GatewayError(str(error), 400) from error
    return {"ok": True, "prior": saved}


class Handler(BaseHTTPRequestHandler):
    server_version = "rebot-arm-gateway/1"

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        logging.info("%s %s", self.address_string(), format % args)

    def _authorised(self):
        if not TOKEN:
            return True
        # Constant-time compare: a timing side channel on the token is a real
        # risk for a server that can move the arm.
        return hmac.compare_digest(self.headers.get("X-Rebot-Token", ""), TOKEN)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise GatewayError("body too large", 413)
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GatewayError("body is not JSON: %s" % error) from error

    def _send(self, status, payload):
        blob = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)

    def do_GET(self):  # noqa: N802 - stdlib signature
        try:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if path == "/health":
                reg = get_arm_registry()
                arms_health = {}
                for arm_id, spec in reg.items():
                    info = {
                        "kind": spec.kind,
                        "url": spec.edge_url,
                        "base_pose": list(spec.base_pose),
                        "ok": False,
                    }
                    try:
                        st, payload = multi_arm.arm_edge_request(spec, "GET", "/health", timeout=3)
                        info["ok"] = st == 200
                        for key in ("version", "can_up", "allow_execute", "playing", "mock"):
                            if key in payload:
                                info[key] = payload.get(key)
                    except RuntimeError as error:
                        info["error"] = str(error)
                    arms_health[arm_id] = info
                edge = dict(arms_health.get("b601", {"url": EDGE_URL, "ok": False}))
                mirror = pg_mirror()
                if mirror is not None:
                    try:
                        plans = mirror.store.count_plans()
                    except Exception:  # noqa: BLE001
                        plans = -1
                    stores = {"out": "pg:evidence.plan", "telemetry": "pg:evidence.telemetry"}
                else:
                    plans = len(list(OUT_DIR.glob("*.json"))) if OUT_DIR.is_dir() else 0
                    stores = {"out": str(OUT_DIR), "telemetry": str(TELEMETRY_DIR)}
                self._send(200, {
                    "ok": True,
                    "execute": EXECUTE,
                    "edge": edge,
                    "arms": arms_health,
                    "out": stores["out"],
                    "telemetry": stores["telemetry"],
                    "plans": plans,
                })
            elif path == "/pose":
                arm = (query.get("arm") or [None])[0]
                self._send(200, {"ok": True, "arm": arm or PG_ARM, "pose": dump_pose(arm=arm)})
            elif path == "/priors":
                self._send(200, priors_get_request(query))
            elif path.startswith("/telemetry/"):
                # GET is open on the other routes, but a playback log carries
                # the whole motion record: the token is checked here explicitly.
                if not self._authorised():
                    raise GatewayError("missing or wrong X-Rebot-Token", 401)
                entry_id = path[len("/telemetry/"):]
                if not PLAN_ID.match(entry_id):
                    raise GatewayError("not a plan or move id", 404)
                self._send(200, {"ok": True, "id": entry_id,
                                 "telemetry": read_telemetry(entry_id)})
            else:
                self._send(404, {"ok": False, "error": "no such route"})
        except GatewayError as error:
            self._send(error.status, error.payload())

    def do_POST(self):  # noqa: N802 - stdlib signature
        try:
            if not self._authorised():
                raise GatewayError("missing or wrong X-Rebot-Token", 401)
            path = urllib.parse.urlsplit(self.path).path
            if path == "/plan":
                self._send(200, plan_targets(self._body()))
            elif path == "/plan_group":
                self._send(200, plan_group_request(self._body()))
            elif path == "/plan-sequence":
                raise GatewayError(
                    "/plan-sequence is deprecated; POST /plan with targets and gripper", 410)
            elif path == "/execute":
                self._send(200, execute_one(self._body()))
            elif path == "/execute_group":
                self._send(200, execute_group_request(self._body()))
            elif path == "/priors":
                self._send(200, priors_upsert_request(self._body()))
            elif path == "/check_inter_arm":
                self._send(200, check_inter_arm_request(self._body()))
            elif path == "/stop":
                self._send(200, stop_playback(self._body()))
            elif path == "/home":
                self._send(200, home_arm_request(self._body()))
            elif path == "/move":
                self._send(200, move_one(self._body()))
            elif path == "/fk":
                self._send(200, fk_one(self._body()))
            else:
                self._send(404, {"ok": False, "error": "no such route"})
        except GatewayError as error:
            logging.warning("%s -> %s: %s", self.path, error.status, error)
            self._send(error.status, error.payload())
        except Exception as error:  # noqa: BLE001 - never kill the server on one request
            logging.exception("unhandled error on %s", self.path)
            self._send(500, {"ok": False, "error": "%s: %s" % (type(error).__name__, error)})


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _validate_startup_auth(host: str, execute: bool, token: str, allow_no_token: bool = False) -> None:
    if execute and not token and not allow_no_token and not _is_loopback_host(host):
        raise RuntimeError(
            "refusing to start planner with REBOT_EXECUTE=1 on non-loopback host "
            f"{host!r} without REBOT_PLANNER_TOKEN (set REBOT_PLANNER_TOKEN, "
            "bind REBOT_PLANNER_HOST=127.0.0.1, or pass REBOT_ALLOW_NO_TOKEN=1 to override)"
        )


def main():
    host = os.environ.get("REBOT_PLANNER_HOST", "0.0.0.0")
    port = int(os.environ.get("REBOT_PLANNER_PORT", "8000"))
    allow_no_token = os.environ.get("REBOT_ALLOW_NO_TOKEN", "0") == "1"
    try:
        _validate_startup_auth(host, EXECUTE, TOKEN, allow_no_token)
    except RuntimeError as exc:
        logging.error("%s", exc)
        sys.exit(2)
    if pg_mirror() is None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.info("arm gateway on %s:%d, edge=%s, execute=%s, edge_token=%s, store=%s",
                 host, port, EDGE_URL, "on" if EXECUTE else "off (REBOT_EXECUTE=1 to enable)",
                 "set" if EDGE_TOKEN else "none",
                 "substrate" if PG_DSN else "work/ (file mode)")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
