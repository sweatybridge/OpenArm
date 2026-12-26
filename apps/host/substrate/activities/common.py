"""Shared config, domain errors, and HTTP/target helpers for activity handlers."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class NotFoundError(Exception):
    """Domain 404 (distinct from internal KeyError which must be 500)."""


class BadRequestError(Exception):
    """Domain 400 (malformed payload; never triggers durable retries)."""


class ServiceUnavailableError(Exception):
    """503 when a DB-backed route is called in stateless mode (no REBOT_PG_DSN)."""


@dataclass(frozen=True)
class ActivityConfig:
    dsn: str
    workspace: str
    planner: str
    planner_token: str
    activity_token: str
    mediamtx_api: str
    recordings: Path
    camera: str
    dry: bool
    execute: bool
    grasp_verify: bool
    visual_grasp_guard: bool
    kp: str
    kd: str
    play_timeout: int
    plan_max_age_s: float
    max_body_bytes: int = 32 * 1024 * 1024

    @classmethod
    def from_env(cls, root: Path) -> "ActivityConfig":
        return cls(
            dsn=os.environ.get("REBOT_PG_DSN", ""),
            workspace=os.environ.get("REBOT_PG_WORKSPACE", "default"),
            planner=os.environ.get("REBOT_PLANNER", "http://planner:8000").rstrip("/"),
            planner_token=os.environ.get("REBOT_PLANNER_TOKEN", ""),
            activity_token=os.environ.get("REBOT_ACTIVITY_TOKEN", ""),
            mediamtx_api=os.environ.get("REBOT_MEDIAMTX_API", "http://mediamtx:9997").rstrip("/"),
            recordings=Path(os.environ.get("REBOT_RECORDINGS", str(root / "work" / "recordings"))),
            camera=os.environ.get("REBOT_CAMERA", "rtsp://mediamtx:8554/phone"),
            dry=os.environ.get("REBOT_WORKFLOW_DRY", "0") == "1",
            execute=os.environ.get("REBOT_EXECUTE", "0") == "1",
            grasp_verify=os.environ.get("REBOT_GRASP_VERIFY", "1") == "1",
            visual_grasp_guard=os.environ.get("REBOT_VISUAL_GRASP_GUARD", "0") == "1",
            kp=os.environ.get("REBOT_KP", "50,2:150,3:150"),
            kd=os.environ.get("REBOT_KD", "3,2:10,3:10,4:5,5:4,6:4,7:4"),
            play_timeout=int(float(os.environ.get("REBOT_PLAY_TIMEOUT", "900"))),
            plan_max_age_s=float(os.environ.get("REBOT_PLAN_MAX_AGE", "600")),
        )


def http_json(url: str, body, timeout: int = 360, method: str = "POST", token: str = ""):
    data = json.dumps(body, allow_nan=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Rebot-Token"] = token
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.status, json.loads(answer.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read() or b"{}")
        except (ValueError, OSError):
            payload = {"ok": False, "error": "gateway returned %s" % error.code}
        return error.code, payload
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError("cannot reach %s: %s" % (url, error)) from error


def _target_action(target: dict, index_1based: int) -> str:
    raw = target.get("action") if isinstance(target, dict) else None
    if raw is None or raw == "":
        return "grasp" if index_1based % 2 == 1 else "release"
    return str(raw).strip().lower()


def first_grasp_release_pair(targets: list) -> tuple[dict | None, dict | None]:
    """Return the first (grasp, release) pair from sequence targets, or (grasp, None)."""
    pick = None
    place = None
    for idx, tgt in enumerate(targets or [], start=1):
        act = _target_action(tgt, idx)
        if pick is None:
            if act == "grasp":
                pick = tgt
        elif act == "release":
            place = tgt
            break
    return pick, place
