"""Isolated frame embedding activity (by-reference `still_sha` or stateless `data_b64`)."""
from __future__ import annotations

import base64
import binascii
import threading

from .common import BadRequestError, NotFoundError, ServiceUnavailableError


def embed_frame(store, body: dict, embedder, lock: threading.Lock) -> dict:
    still_sha = body.get("still_sha")
    if isinstance(still_sha, str) and still_sha:
        if store is None:
            raise ServiceUnavailableError("still_sha requires REBOT_PG_DSN")
        try:
            raw = store.get_blob(still_sha)
        except KeyError as exc:
            raise NotFoundError("unknown blob %s" % still_sha) from exc
    else:
        data_b64 = body.get("data_b64")
        if not isinstance(data_b64, str) or not data_b64:
            raise BadRequestError("still_sha or data_b64 is required")
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise BadRequestError("invalid base64 data_b64") from exc
    with lock:
        vec = embedder.embed(raw)
        return {
            "ok": True,
            "model_id": embedder.model_id,
            "name": embedder.name,
            "version": embedder.version,
            "dim": embedder.dim,
            "vector": vec,
        }
