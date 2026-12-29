"""Gateway options, config/runtime hook, error formatting, and PG/file persistence."""
from __future__ import annotations

import contextlib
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


# ---------------------------------------------------------------------------
# P0-2 / P1-7 / P1-8 / P1-9: Safety state primitives
# ---------------------------------------------------------------------------

_STOP_EPOCH_LOCK = threading.Lock()
_STOP_EPOCH = 0

_ARM_EXEC_LOCKS_GUARD = threading.Lock()
_ARM_EXEC_LOCKS: dict[str, threading.Lock] = {}
_THREAD_HELD_ARMS = threading.local()

_PLAN_META_LOCK = threading.Lock()
_CONSUMED_PLANS: dict[str, float] = {}
_CONSUMED_GROUPS: dict[str, float] = {}
_DRY_RUN_ONLY_PLANS: dict[str, bool] = {}
_GROUP_MEMBER_PLANS: dict[str, str] = {}
_PLAN_EPOCHS: dict[str, int] = {}
_PLAN_ARMS: dict[str, str] = {}
_REJECTED_PLANS: dict[str, bool] = {}
_PLAN_PARTNER_SPEC: dict[str, dict] = {}


def _bounded_put(store: dict, key: str, value, limit: int = 1024) -> None:
    store[str(key)] = value
    while len(store) > limit:
        store.pop(next(iter(store)))


def get_stop_epoch() -> int:
    """Return the monotonic E-Stop epoch counter (incremented on every /stop, never cleared)."""
    with _STOP_EPOCH_LOCK:
        return int(_STOP_EPOCH)


def bump_stop_epoch() -> int:
    """Atomically increment and return the monotonic E-Stop epoch counter."""
    global _STOP_EPOCH
    with _STOP_EPOCH_LOCK:
        _STOP_EPOCH += 1
        return int(_STOP_EPOCH)


def check_stop_epoch(expected_epoch: int | None, context: str = "execution") -> None:
    """Refuse to dispatch motion (HTTP 409) if an E-Stop occurred after `expected_epoch`."""
    if expected_epoch is None:
        return
    if get_stop_epoch() != int(expected_epoch):
        raise GatewayError(
            "aborted %s: emergency /stop was triggered before launch" % context,
            409,
            extra={"stopped": True},
        )


def parse_optional_bool(body, key: str, default: bool = False) -> bool:
    """Strictly parse an optional boolean field from a JSON object (reject strings/ints)."""
    if not isinstance(body, dict) or key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, bool):
        raise GatewayError("'%s' must be a boolean (true or false)" % key, 400)
    return val is True


def parse_shadow_flag(body) -> bool:
    """Validate optional `body['shadow']` as bool and combine with host `REBOT_SHADOW`."""
    req_shadow = parse_optional_bool(body, "shadow", default=False)
    return bool(cfg("SHADOW")) or req_shadow


def _arm_lock_for(arm_id: str) -> threading.Lock:
    key = str(arm_id).strip().lower()
    with _ARM_EXEC_LOCKS_GUARD:
        lock = _ARM_EXEC_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ARM_EXEC_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def acquire_arm_locks(arm_ids):
    """Acquire per-arm non-blocking execution locks in sorted order (HTTP 409 on contention).

    Reentrant within the same thread so `home_arm_request -> execute_one` keeps the
    arm lock continuously held while blocking all concurrent callers with 409.
    """
    ordered = sorted({str(a).strip().lower() for a in (arm_ids or ()) if str(a or "").strip()})
    held_local = getattr(_THREAD_HELD_ARMS, "arms", None)
    if held_local is None:
        held_local = set()
        _THREAD_HELD_ARMS.arms = held_local

    newly_acquired: list[tuple[str, threading.Lock]] = []
    try:
        for aid in ordered:
            if aid in held_local:
                continue
            lock = _arm_lock_for(aid)
            if not lock.acquire(blocking=False):
                raise GatewayError("arm '%s' is already executing another command" % aid, 409)
            newly_acquired.append((aid, lock))
            held_local.add(aid)
        yield
    finally:
        for aid, lock in reversed(newly_acquired):
            held_local.discard(aid)
            lock.release()


def try_consume_plan(plan_id: str) -> bool:
    """Atomically mark a single-arm plan consumed; return False if already consumed."""
    pid = str(plan_id or "")
    if not pid:
        return False
    with _PLAN_META_LOCK:
        if pid in _CONSUMED_PLANS:
            return False
        _bounded_put(_CONSUMED_PLANS, pid, time.time())
        return True


def is_plan_consumed(plan_id: str) -> bool:
    with _PLAN_META_LOCK:
        return str(plan_id or "") in _CONSUMED_PLANS


def parse_optional_speed(body, key: str = "speed", *, min_val: float = 0.05, max_val: float = 2.0) -> float | None:
    """Strictly parse an optional positive finite speed multiplier (reject bool/NaN/Inf/out-of-range)."""
    if not isinstance(body, dict) or key not in body or body[key] is None:
        return None
    raw = body[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise GatewayError("'%s' must be a finite number in [%s, %s]" % (key, min_val, max_val), 400)
    val = float(raw)
    import math as _math
    if not _math.isfinite(val) or val < min_val or val > max_val:
        raise GatewayError("'%s' must be a finite number in [%s, %s]" % (key, min_val, max_val), 400)
    return val


def try_consume_group(group_id: str) -> bool:
    """Atomically mark a plan group consumed; return False if already consumed."""
    gid = str(group_id or "")
    if not gid:
        return False
    with _PLAN_META_LOCK:
        if gid in _CONSUMED_GROUPS:
            return False
        _bounded_put(_CONSUMED_GROUPS, gid, time.time())
        return True


def try_consume_group_and_plans(group_id: str, plan_ids) -> tuple[bool, str | None]:
    """Atomically consume a group and all its member plans iff NONE have been executed yet."""
    gid = str(group_id or "")
    if not gid:
        return False, "invalid group id"
    pids = [str(p or "") for p in (plan_ids or ()) if str(p or "")]
    with _PLAN_META_LOCK:
        if gid in _CONSUMED_GROUPS:
            return False, "plan group %s has already been executed; plan again" % gid
        for pid in pids:
            if pid in _CONSUMED_PLANS:
                return (
                    False,
                    "member plan %s of group %s has already been executed; plan again" % (pid, gid),
                )
        now = time.time()
        _bounded_put(_CONSUMED_GROUPS, gid, now)
        for pid in pids:
            _bounded_put(_CONSUMED_PLANS, pid, now)
        return True, None


def mark_plan_dry_run_only(plan_id: str) -> None:
    if not plan_id:
        return
    with _PLAN_META_LOCK:
        _bounded_put(_DRY_RUN_ONLY_PLANS, str(plan_id), True)


def is_plan_dry_run_only(plan_id: str, payload: dict | None = None) -> bool:
    if isinstance(payload, dict) and payload.get("dry_run_only") is True:
        return True
    with _PLAN_META_LOCK:
        return str(plan_id or "") in _DRY_RUN_ONLY_PLANS


def mark_plan_group_member(plan_id: str, group_id: str) -> None:
    if not plan_id or not group_id:
        return
    with _PLAN_META_LOCK:
        _bounded_put(_GROUP_MEMBER_PLANS, str(plan_id), str(group_id))


def get_plan_group_id(plan_id: str, payload: dict | None = None) -> str | None:
    if isinstance(payload, dict):
        gid = str(payload.get("group_id") or "").strip()
        if gid:
            return gid
    with _PLAN_META_LOCK:
        return _GROUP_MEMBER_PLANS.get(str(plan_id or ""))


def mark_plan_epoch(plan_id: str, epoch: int) -> None:
    if not plan_id or isinstance(epoch, bool):
        return
    with _PLAN_META_LOCK:
        _bounded_put(_PLAN_EPOCHS, str(plan_id), int(epoch))


def get_plan_epoch(plan_id: str, payload: dict | None = None) -> int | None:
    if isinstance(payload, dict):
        raw = payload.get("stop_epoch")
        if isinstance(raw, int) and not isinstance(raw, bool):
            return int(raw)
    with _PLAN_META_LOCK:
        val = _PLAN_EPOCHS.get(str(plan_id or ""))
        return int(val) if val is not None else None


def mark_plan_arm(plan_id: str, arm_id: str) -> None:
    aid = str(arm_id or "").strip()
    if not plan_id or not aid:
        return
    with _PLAN_META_LOCK:
        _bounded_put(_PLAN_ARMS, str(plan_id), aid)


def get_plan_arm(plan_id: str, payload: dict | None = None) -> str:
    if isinstance(payload, dict):
        aid = str(payload.get("arm_id") or "").strip()
        if aid:
            return aid
    with _PLAN_META_LOCK:
        return str(_PLAN_ARMS.get(str(plan_id or "")) or "").strip()


def mark_plan_rejected(plan_id: str) -> None:
    if not plan_id:
        return
    with _PLAN_META_LOCK:
        _bounded_put(_REJECTED_PLANS, str(plan_id), True)


def is_plan_rejected(plan_id: str) -> bool:
    with _PLAN_META_LOCK:
        return str(plan_id or "") in _REJECTED_PLANS


def remember_plan_partner_spec(plan_id: str, spec: dict) -> None:
    if not plan_id or not isinstance(spec, dict):
        return
    with _PLAN_PARTNER_LOCK:
        _bounded_put(_PLAN_PARTNER_SPEC, str(plan_id), json.loads(json.dumps(spec)), limit=256)
    if spec.get("arm"):
        _remember_plan_partner(plan_id, spec["arm"])


def get_plan_partner_spec(plan_id: str) -> dict | None:
    with _PLAN_PARTNER_LOCK:
        val = _PLAN_PARTNER_SPEC.get(str(plan_id or ""))
        return json.loads(json.dumps(val)) if val is not None else None

