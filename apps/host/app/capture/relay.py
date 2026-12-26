"""MediaMTX WHIP/WHEP stream relay, background recording ingest, and aiohttp lifecycle hooks."""
from __future__ import annotations

import asyncio
import logging
import os
import time

from aiohttp import web

from aiohttp import ClientSession
from aiohttp import ClientTimeout

from .agent import ensure_llm_context
from .trace_routes import trace_prune_loop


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
