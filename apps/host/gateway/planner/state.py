"""Gateway options, config/runtime hook, error formatting, and PG/file persistence."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import b601_ik
import object_priors
import pg_bridge
import sweep
import traj

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parent
WORK = ROOT / "work"

# Default config values (read dynamically from `planner_server` facade when loaded so
# tests overriding `planner_server.EXECUTE`, `OUT_DIR`, `EDGE_URL`, `PG_DSN`, etc. work seamlessly).
OUT_DIR = Path(os.environ.get("REBOT_OUT", str(WORK / "out")))
TELEMETRY_DIR = Path(os.environ.get("REBOT_TELEMETRY", str(WORK / "telemetry")))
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
PG_DSN = os.environ.get("REBOT_PG_DSN", "")
PG_WORKSPACE = os.environ.get("REBOT_PG_WORKSPACE", "default")
PG_ARM = os.environ.get("REBOT_PG_ARM", "b601")
PG_CALIB_CACHE = WORK / "calib-cache"
_pg_mirror = None
_planner_mod = None

PLAN_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{6}$")

_PG_INTERNAL_RE = re.compile(r"\n\s*(?:CONTEXT|DETAIL|HINT|QUERY|LINE \d+):.*$", re.S)
_CLI_HINT_OLD = (
    "The target is probably out of reach from this pose: try a smaller --yaw, "
    "a larger --approach, or start from a pose closer to the workspace."
)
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

_PLAN_PARTNER_LOCK = threading.Lock()
_PLAN_PARTNER_ARM: dict[str, str] = {}


def facade():
    """Return the `planner_server` facade module if imported, else this module."""
    return sys.modules.get("planner_server") or sys.modules[__name__]


def cfg(name: str):
    """Read a live config attribute from `planner_server` (honoring test overrides)."""
    mod = facade()
    if hasattr(mod, name):
        return getattr(mod, name)
    return globals()[name]


def current_pg_mirror():
    """Call `planner_server.pg_mirror()` when patched on the facade, else `pg_mirror()`."""
    mod = facade()
    fn = getattr(mod, "pg_mirror", pg_mirror)
    return fn()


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


def pg_mirror():
    mod = facade()
    dsn = getattr(mod, "PG_DSN", PG_DSN)
    if not dsn:
        return None
    mirror = getattr(mod, "_pg_mirror", None)
    if mirror is None:
        pg_bridge.ensure_substrate_path()
        from pg_evidence import PgEvidenceMirror  # noqa: PLC0415
        from store import SubstrateStore  # noqa: PLC0415
        workspace = getattr(mod, "PG_WORKSPACE", PG_WORKSPACE)
        arm = getattr(mod, "PG_ARM", PG_ARM)
        mirror = PgEvidenceMirror(SubstrateStore(dsn), workspace_id=workspace)
        setattr(mod, "_pg_mirror", mirror)
        # The table is the system of record for the physical-model constants: load
        # world.arm_config and apply it to b601_ik (single Python source). The seed
        # is bit-identical to the defaults, so this is a no-op until the table changes.
        import arm_config  # noqa: PLC0415
        arm_config.load_config(dsn=dsn, arm_id=arm)
    return mirror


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


def _is_db_outage(exc: Exception) -> bool:
    name = type(exc).__name__
    return name in ("OperationalError", "InterfaceError", "DatabaseError") and "RaiseException" not in name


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
    mirror = current_pg_mirror()
    if mirror is not None:
        try:
            mirror.mirror_telemetry(
                entry_id, entry_id, cfg("PG_ARM"), raw.encode("utf-8"),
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
    telemetry_dir = cfg("TELEMETRY_DIR")
    try:
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        path = telemetry_dir / ("%s.json" % entry_id)
        path.write_text(raw, encoding="utf-8")
        return path
    except OSError as error:
        logging.warning("cannot write telemetry for %s: %s", entry_id, error)
        return None


def read_telemetry(entry_id):
    mirror = current_pg_mirror()
    if mirror is not None:
        try:
            doc = mirror.store.read_telemetry_doc(entry_id)
        except Exception as exc:  # noqa: BLE001
            raise GatewayError("telemetry store unavailable: %s" % exc, 503) from exc
        if doc is None:
            raise GatewayError("no telemetry %s in the substrate" % entry_id, 404)
        return doc
    telemetry_dir = cfg("TELEMETRY_DIR")
    path = telemetry_dir / ("%s.json" % entry_id)
    if not path.is_file():
        raise GatewayError("no telemetry %s on disk" % entry_id, 404)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GatewayError("telemetry %s cannot be read: %s" % (entry_id, error), 500) from error


def _save_plan_payload(plan_id: str, arm_id: str, payload: dict, summary: dict) -> tuple[str, int]:
    """Persist one trajectory payload to PG substrate (when configured) or OUT_DIR."""
    raw = json.dumps(payload, separators=(",", ":"))
    mirror = current_pg_mirror()
    if mirror is not None:
        try:
            mirror.store.create_episode(plan_id, cfg("PG_WORKSPACE"), [arm_id], kind="execution")
            mirror.mirror_plan(plan_id, plan_id, arm_id, raw.encode("utf-8"), summary)
            return "pg:evidence.plan/%s" % plan_id, len(raw)
        except Exception as exc:  # noqa: BLE001
            logging.warning("PG plan persist for %s/%s failed, falling back to OUT_DIR: %s",
                            arm_id, plan_id, exc)
    out_dir = cfg("OUT_DIR")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("%s.json" % plan_id)
    path.write_text(raw, encoding="utf-8")
    return str(path), path.stat().st_size


def _load_plan_payload(plan_id: str) -> dict:
    max_age_s = cfg("MAX_AGE_S")
    mirror = current_pg_mirror()
    if mirror is not None:
        try:
            row = mirror.store.plan_fetch(plan_id, max_age_s)
        except Exception as exc:  # noqa: BLE001
            raise GatewayError("plan store unavailable: %s" % exc, 503) from exc
        if row is not None:
            if row["expired"]:
                raise GatewayError("plan %s is %.0f s old (limit %.0f s): plan again"
                                   % (plan_id, row["age_s"], max_age_s), 409)
            return json.loads(row["bytes"])
    out_dir = cfg("OUT_DIR")
    path = out_dir / ("%s.json" % plan_id)
    if not path.is_file():
        raise GatewayError("no plan %s found" % plan_id, 404)
    age = time.time() - path.stat().st_mtime
    if age > max_age_s:
        raise GatewayError("plan %s is %.0f s old (limit %.0f s): plan again" % (plan_id, age, max_age_s),
                           409)
    return json.loads(path.read_text(encoding="utf-8"))


def _prior_store() -> object_priors.ObjectPriorStore:
    mirror = current_pg_mirror()
    return object_priors.ObjectPriorStore(
        cfg("OUT_DIR").parent / "object_priors.json",
        pg_store=mirror.store if mirror is not None else None,
        workspace_id=cfg("PG_WORKSPACE"),
    )


def _remember_plan_partner(plan_id: str, arm_name) -> None:
    if not plan_id or not arm_name:
        return
    clean_arm = str(arm_name).strip().lower()
    with _PLAN_PARTNER_LOCK:
        _PLAN_PARTNER_ARM[str(plan_id)] = clean_arm
        while len(_PLAN_PARTNER_ARM) > 256:
            _PLAN_PARTNER_ARM.pop(next(iter(_PLAN_PARTNER_ARM)))
    mirror = current_pg_mirror()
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
    mirror = current_pg_mirror()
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
