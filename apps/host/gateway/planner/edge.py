"""Arm registry and edge HTTP transport (`rebot-edge` and `so101-edge`)."""
from __future__ import annotations

import concurrent.futures
import inspect
import json
import urllib.error
import urllib.request

import multi_arm

from .state import GatewayError, bump_stop_epoch, cfg, facade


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


def _accepts_arm_kwarg(fn) -> bool:
    if fn is edge_request:
        return True
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "arm":
            return True
    return False


def _call_edge_request(method, path, body=None, timeout=30, arm=None):
    fn = getattr(facade(), "edge_request", edge_request)
    if arm is not None:
        if arm != "b601" or _accepts_arm_kwarg(fn):
            return fn(method, path, body=body, timeout=timeout, arm=arm)
    if body is not None:
        return fn(method, path, body=body, timeout=timeout)
    return fn(method, path, timeout=timeout)


def _check_edge_can_up(arm="b601"):
    """Refuse to move when the edge CAN interface is down (safety gate)."""
    h_status, health = _call_edge_request("GET", "/health", timeout=3, arm=arm)
    if h_status == 200 and isinstance(health, dict) and health.get("can_up") is False:
        raise GatewayError(
            "the arm's CAN bus (can0) is down on the edge; check the interface before moving", 503)


def dump_pose(arm=None, timeout=20):
    target_arm = arm or "b601"
    status, payload = _call_edge_request("GET", "/pose", timeout=timeout, arm=target_arm)
    if status != 200:
        raise GatewayError(payload.get("error", "the edge refused the pose dump"), 502)
    if "ids" not in payload or "q" not in payload:
        raise GatewayError("the edge's pose has no ids/q", 502)
    return payload


def stop_playback(body=None):
    """Interrupt in-progress edge playback (defaults to arm='all' with parallel fan-out)."""
    epoch = bump_stop_epoch()
    arm = str((body or {}).get("arm") or "").strip() or "all"
    stop_timeout = 5.0
    if arm == "all":
        reg = get_arm_registry()
        fn = getattr(facade(), "edge_request", edge_request)
        custom_edge_patched = fn is not edge_request

        def _stop_one(arm_id: str, spec: multi_arm.ArmSpec) -> tuple[str, dict]:
            try:
                if custom_edge_patched and (arm_id == "b601" or _accepts_arm_kwarg(fn)):
                    st, pay = _call_edge_request("POST", "/stop", timeout=stop_timeout, arm=arm_id)
                else:
                    st, pay = multi_arm.arm_edge_request(spec, "POST", "/stop", timeout=stop_timeout)
                pay_dict = pay if isinstance(pay, dict) else {}
                ok = (st == 200) and (pay_dict.get("ok") is not False)
                return arm_id, {**pay_dict, "ok": ok, "status": st}
            except (GatewayError, RuntimeError, Exception) as error:  # noqa: BLE001
                return arm_id, {"ok": False, "error": str(error)}

        results: dict[str, dict] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(reg))) as pool:
            futs = [pool.submit(_stop_one, aid, spec) for aid, spec in reg.items()]
            for fut in futs:
                aid, res = fut.result()
                results[aid] = res

        failed = [aid for aid, r in results.items() if r.get("ok") is not True]
        if failed or not results:
            raise GatewayError(
                "E-Stop failed on arm(s): %s" % (", ".join(sorted(failed)) or "none configured"),
                502,
                extra={"arm": "all", "arms": results, "stop_epoch": epoch},
            )
        return {"ok": True, "arm": "all", "arms": results, "stop_epoch": epoch}

    spec = get_arm_spec(arm)
    status, payload = _call_edge_request("POST", "/stop", timeout=stop_timeout, arm=spec.arm_id)
    pay_dict = payload if isinstance(payload, dict) else {}
    if status != 200 or pay_dict.get("ok") is False:
        raise GatewayError(
            str(pay_dict.get("error") or ("the edge refused /stop (%s)" % status)),
            502,
            extra={"arm": spec.arm_id, "stop_epoch": epoch},
        )
    return {"ok": True, "arm": spec.arm_id, "stop_epoch": epoch, **pay_dict}
