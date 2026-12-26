"""Object physical prior GET/POST request handlers."""
from __future__ import annotations

from .state import GatewayError, _prior_store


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
