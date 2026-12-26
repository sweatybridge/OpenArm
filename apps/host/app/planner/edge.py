"""Arm registry and edge HTTP transport (`rebot-edge` and `so101-edge`)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import multi_arm

from .state import GatewayError, cfg, facade


def get_arm_registry():
    """Current arm registry (re-reads env so tests can override EDGE_URL / SO101_EDGE_URL)."""
    return multi_arm.load_arm_registry(cfg("EDGE_URL"), cfg("EDGE_TOKEN"))


def get_arm_spec(arm_id: str | None) -> multi_arm.ArmSpec:
    reg = get_arm_registry()
    name = str(arm_id or cfg("PG_ARM") or "b601").strip()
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
    edge_url = cfg("EDGE_URL")
    edge_token = cfg("EDGE_TOKEN")
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if edge_token:
        headers["X-Rebot-Token"] = edge_token
    request = urllib.request.Request(edge_url + path, data=data, headers=headers, method=method)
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
        raise GatewayError("cannot reach the edge at %s: %s" % (edge_url, error), 502) from error


def _call_edge_request(method, path, body=None, timeout=30, arm=None):
    fn = getattr(facade(), "edge_request", edge_request)
    if arm is not None:
        return fn(method, path, body=body, timeout=timeout, arm=arm)
    if body is not None:
        return fn(method, path, body=body, timeout=timeout)
    return fn(method, path, timeout=timeout)


def _check_edge_can_up():
    """Refuse to move when the edge CAN interface is down (safety gate)."""
    h_status, health = _call_edge_request("GET", "/health", timeout=3)
    if h_status == 200 and health.get("can_up") is False:
        raise GatewayError(
            "the arm's CAN bus (can0) is down on the edge; check the interface before moving", 503)


def dump_pose(arm=None, timeout=20):
    if arm and arm != "b601":
        status, payload = _call_edge_request("GET", "/pose", timeout=timeout, arm=arm)
    else:
        status, payload = _call_edge_request("GET", "/pose", timeout=timeout)
    if status != 200:
        raise GatewayError(payload.get("error", "the edge refused the pose dump"), 502)
    if "ids" not in payload or "q" not in payload:
        raise GatewayError("the edge's pose has no ids/q", 502)
    return payload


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
        status, payload = _call_edge_request("POST", "/stop", timeout=10, arm=arm)
    else:
        status, payload = _call_edge_request("POST", "/stop", timeout=10)
    if status != 200:
        raise GatewayError(payload.get("error", "the edge refused /stop"), 502)
    return {"ok": True, **payload}
