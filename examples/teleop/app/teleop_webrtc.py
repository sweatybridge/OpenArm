#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WebRTC DataChannel transport for low-latency internet SO-101 teleoperation.

Uses an unordered, zero-retransmit SCTP DataChannel (`ordered=False, maxRetransmits=0`)
over UDP/ICE/DTLS for 50 Hz leader control poses, paired with a binary `"video"`
DataChannel pumping raw H.264 Annex-B frames straight from the host USB camera (or
optional RTSP source) into browser WebCodecs.

`aiortc` is imported lazily so offline CPU tests work without WebRTC peers.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Awaitable, Callable


DEFAULT_STUN_URL = "stun:stun.l.google.com:19302"


def parse_ice_servers(raw: str | None = None) -> list[dict[str, Any]]:
    """Parse `REBOT_ICE_SERVERS` JSON or comma-separated STUN/TURN URLs."""
    text = (os.environ.get("REBOT_ICE_SERVERS", "") if raw is None else raw).strip()
    if not text:
        return [{"urls": [DEFAULT_STUN_URL]}]
    if text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            raise ValueError("REBOT_ICE_SERVERS JSON must be a list or object")
        out: list[dict[str, Any]] = []
        for item in parsed:
            if not isinstance(item, dict) or not item.get("urls"):
                continue
            urls = item["urls"]
            entry: dict[str, Any] = {"urls": [urls] if isinstance(urls, str) else list(urls)}
            if item.get("username"):
                entry["username"] = str(item["username"])
            if item.get("credential"):
                entry["credential"] = str(item["credential"])
            out.append(entry)
        return out or [{"urls": [DEFAULT_STUN_URL]}]
    urls = [u.strip() for u in text.split(",") if u.strip()]
    return [{"urls": urls}] if urls else [{"urls": [DEFAULT_STUN_URL]}]


def build_rtc_configuration(raw: str | None = None):
    """Build an `aiortc.RTCConfiguration` from `REBOT_ICE_SERVERS`."""
    from aiortc import RTCConfiguration, RTCIceServer

    servers = []
    for entry in parse_ice_servers(raw):
        servers.append(
            RTCIceServer(
                urls=entry["urls"],
                username=entry.get("username"),
                credential=entry.get("credential"),
            )
        )
    return RTCConfiguration(iceServers=servers)


async def wait_for_ice_gathering(pc, timeout: float = 5.0) -> None:
    """Wait until vanilla ICE gathering finishes (or timeout expires)."""
    if pc.iceGatheringState == "complete":
        return
    done = asyncio.Event()

    @pc.on("icegatheringstatechange")
    def _on_ice():
        if pc.iceGatheringState == "complete":
            done.set()

    try:
        await asyncio.wait_for(done.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        logging.warning("ICE gathering timed out after %.1fs; proceeding with gathered candidates", timeout)


class LatestWinsForwarder:
    """Single-slot latest-wins async forwarder for unordered teleop frames.

    If multiple frames arrive while the previous edge call is in flight,
    intermediate frames are overwritten so the arm always receives the freshest
    operator pose instead of draining a stale queue.
    """

    def __init__(
        self,
        session_id: str,
        forward_fn: Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]],
        reply_fn: Callable[[dict[str, Any]], None],
    ) -> None:
        self.session_id = session_id
        self._forward_fn = forward_fn
        self._reply_fn = reply_fn
        self._pending: dict[str, Any] | None = None
        self._event = asyncio.Event()
        self._closed = False
        self.coalesced_drops = 0
        self.forwarded = 0
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    def submit(self, frame: dict[str, Any]) -> None:
        if self._closed:
            return
        if self._pending is not None:
            self.coalesced_drops += 1
            cur_seq = self._pending.get("seq")
            new_seq = frame.get("seq")
            if isinstance(cur_seq, int) and isinstance(new_seq, int) and new_seq <= cur_seq:
                return
        self._pending = frame
        self._event.set()

    async def close(self) -> None:
        self._closed = True
        self._event.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run(self) -> None:
        while not self._closed:
            await self._event.wait()
            self._event.clear()
            while self._pending is not None and not self._closed:
                frame = self._pending
                self._pending = None
                payload = dict(frame)
                payload["session_id"] = self.session_id
                try:
                    status, reply = await self._forward_fn(payload)
                    self.forwarded += 1
                    if status != 200:
                        self._reply_fn({"ok": False, "status": status, **reply})
                    else:
                        self._reply_fn(reply)
                except Exception as exc:  # noqa: BLE001
                    logging.warning("teleop WebRTC forward failed: %s", exc)
                    self._reply_fn({"ok": False, "error": str(exc)})


class WebRTCTeleopPeer:
    """Host-side WebRTC peer managing unordered control + optional video DataChannels."""

    def __init__(
        self,
        pc,
        session_id: str,
        forward_fn: Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]],
        on_close: Callable[[str], Awaitable[None]],
        video_source=None,
    ) -> None:
        self.pc = pc
        self.session_id = session_id
        self._forward_fn = forward_fn
        self._on_close = on_close
        self._channel = None
        self._forwarder: LatestWinsForwarder | None = None
        self._video_feeder = None
        self._video_source = video_source
        self._closed = False
        self._bg_tasks: set[asyncio.Task] = set()

        def _spawn(coro) -> None:
            task = asyncio.create_task(coro)
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        @pc.on("datachannel")
        def _on_datachannel(channel):
            if self._closed:
                return
            if getattr(channel, "label", "") == "video":
                import teleop_video

                prev_vid = self._video_feeder
                if prev_vid is not None:
                    _spawn(prev_vid.close())

                src = self._video_source if self._video_source is not None else teleop_video.default_video_source()
                if getattr(src, "mode", None) == "none":
                    return

                def _send_video(buf: bytes) -> None:
                    if getattr(channel, "readyState", "") != "open":
                        return
                    try:
                        channel.send(buf)
                    except Exception:  # noqa: BLE001
                        pass

                try:
                    feeder = teleop_video.VideoStreamFeeder(
                        source=src,
                        send_bytes=_send_video,
                        get_buffered_amount=lambda: int(getattr(channel, "bufferedAmount", 0)),
                    )
                except ValueError as exc:
                    logging.warning("rejected invalid teleop video source: %s", exc)
                    return

                self._video_feeder = feeder
                feeder.start()

                @channel.on("close")
                def _on_vid_close():
                    if self._video_feeder is feeder:
                        self._video_feeder = None
                    _spawn(feeder.close())

                return

            prev_fwd = self._forwarder
            if prev_fwd is not None:
                _spawn(prev_fwd.close())
            self._channel = channel
            forwarder = LatestWinsForwarder(
                session_id=session_id,
                forward_fn=self._forward_fn,
                reply_fn=self._send_reply,
            )
            self._forwarder = forwarder
            forwarder.start()

            @channel.on("message")
            def _on_message(message):
                if isinstance(message, bytes):
                    message = message.decode("utf-8", errors="replace")
                try:
                    frame = json.loads(message)
                except json.JSONDecodeError:
                    self._send_reply({"ok": False, "error": "invalid JSON frame"})
                    return
                if not isinstance(frame, dict):
                    return
                if frame.get("type") == "stop":
                    _spawn(self.close())
                    return
                forwarder.submit(frame)

            @channel.on("close")
            def _on_ch_close():
                _spawn(self.close())

        @pc.on("connectionstatechange")
        def _on_state():
            if pc.connectionState in ("failed", "closed", "disconnected"):
                _spawn(self.close())

    def _send_reply(self, payload: dict[str, Any]) -> None:
        ch = self._channel
        if ch is not None and getattr(ch, "readyState", "") == "open":
            try:
                ch.send(json.dumps(payload, separators=(",", ":")))
            except Exception:  # noqa: BLE001
                pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._video_feeder is not None:
            feeder = self._video_feeder
            self._video_feeder = None
            await feeder.close()
        if self._forwarder is not None:
            await self._forwarder.close()
        try:
            await self.pc.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            await self._on_close(self.session_id)
        except Exception as exc:  # noqa: BLE001
            logging.warning("teleop WebRTC on_close failed: %s", exc)


async def accept_webrtc_offer(
    offer_sdp: str,
    offer_type: str,
    session_id: str,
    forward_fn: Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]],
    on_close: Callable[[str], Awaitable[None]],
    ice_servers_raw: str | None = None,
    video_source=None,
) -> tuple[WebRTCTeleopPeer, dict[str, str]]:
    """Create host `RTCPeerConnection`, accept offer, gather ICE, and return `(peer, answer)`."""
    from aiortc import RTCPeerConnection, RTCSessionDescription

    pc = RTCPeerConnection(configuration=build_rtc_configuration(ice_servers_raw))
    peer = WebRTCTeleopPeer(pc, session_id, forward_fn, on_close, video_source=video_source)
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        await wait_for_ice_gathering(pc)
    except Exception:
        peer._closed = True
        if peer._video_feeder is not None:
            await peer._video_feeder.close()
            peer._video_feeder = None
        try:
            await pc.close()
        except Exception:  # noqa: BLE001
            pass
        raise
    return peer, {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    }
