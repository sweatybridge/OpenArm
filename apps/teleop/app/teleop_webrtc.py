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
import ipaddress
import json
import logging
import os
import socket
from typing import Any, Awaitable, Callable


DEFAULT_STUN_URL = "stun:stun.l.google.com:19302"
MAX_CONTROL_MSG_BYTES = 4096
DEFAULT_HANDSHAKE_TIMEOUT_S = 15.0
_AIOICE_HOST_FILTER_INSTALLED = False


def _is_usable_ice_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0].strip())
    except ValueError:
        return False
    return not (addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified)


def _matches_family(ip_str: str, *, use_ipv4: bool, use_ipv6: bool) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split("%", 1)[0].strip())
    except ValueError:
        return False
    return (addr.version == 4 and use_ipv4) or (addr.version == 6 and use_ipv6)


def default_route_host_addresses(*, use_ipv4: bool = True, use_ipv6: bool = True) -> list[str]:
    """Return local source IP(s) selected by the OS default route via zero-packet UDP connect."""
    probes: list[tuple[int, tuple[str, int]]] = []
    if use_ipv4:
        probes.append((socket.AF_INET, ("1.1.1.1", 80)))
    if use_ipv6:
        probes.append((socket.AF_INET6, ("2606:4700:4700::1111", 80)))
    found: list[str] = []
    for fam, target in probes:
        sock = None
        try:
            sock = socket.socket(fam, socket.SOCK_DGRAM)
            sock.connect(target)
            ip_str = sock.getsockname()[0].split("%", 1)[0].strip()
            if _is_usable_ice_ip(ip_str) and ip_str not in found:
                found.append(ip_str)
        except OSError:
            continue
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    return found


def select_ice_host_addresses(
    raw_addresses: list[str],
    *,
    use_ipv4: bool = True,
    use_ipv6: bool = True,
    explicit_ips_raw: str | None = None,
    default_ips: list[str] | None = None,
) -> list[str]:
    """Filter ICE host candidates to drop link-local/APIPA and prefer OS default-route IPs."""
    raw_explicit = (
        os.environ.get("REBOT_ICE_HOST_IPS", "") if explicit_ips_raw is None else explicit_ips_raw
    ).strip()
    if raw_explicit:
        explicit: list[str] = []
        for item in raw_explicit.split(","):
            ip_str = item.split("%", 1)[0].strip()
            if (
                _is_usable_ice_ip(ip_str)
                and _matches_family(ip_str, use_ipv4=use_ipv4, use_ipv6=use_ipv6)
                and ip_str not in explicit
            ):
                explicit.append(ip_str)
        if explicit:
            return explicit

    usable: list[str] = []
    for item in raw_addresses:
        ip_str = str(item).split("%", 1)[0].strip()
        if (
            _is_usable_ice_ip(ip_str)
            and _matches_family(ip_str, use_ipv4=use_ipv4, use_ipv6=use_ipv6)
            and ip_str not in usable
        ):
            usable.append(ip_str)

    if default_ips is None:
        defaults = default_route_host_addresses(use_ipv4=use_ipv4, use_ipv6=use_ipv6)
    else:
        defaults = [
            ip_str
            for item in default_ips
            if (ip_str := str(item).split("%", 1)[0].strip())
            and _is_usable_ice_ip(ip_str)
            and _matches_family(ip_str, use_ipv4=use_ipv4, use_ipv6=use_ipv6)
        ]

    default_set = set(defaults)
    routable = [ip_str for ip_str in usable if ip_str in default_set]
    if routable:
        return routable
    if defaults:
        return defaults
    if usable:
        return usable
    return list(raw_addresses)


def install_aioice_host_filter() -> None:
    """Wrap `aioice.ice.get_host_addresses` once to skip APIPA and unrouted virtual switches."""
    global _AIOICE_HOST_FILTER_INSTALLED
    if _AIOICE_HOST_FILTER_INSTALLED:
        return
    import aioice.ice as aioice_ice

    orig = aioice_ice.get_host_addresses

    def _filtered_get_host_addresses(use_ipv4: bool = True, use_ipv6: bool = True) -> list[str]:
        raw = orig(use_ipv4=use_ipv4, use_ipv6=use_ipv6)
        return select_ice_host_addresses(raw, use_ipv4=use_ipv4, use_ipv6=use_ipv6)

    aioice_ice.get_host_addresses = _filtered_get_host_addresses
    _AIOICE_HOST_FILTER_INSTALLED = True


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
        peer_id: str,
        forward_fn: Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]],
        reply_fn: Callable[[dict[str, Any]], None],
    ) -> None:
        self.peer_id = peer_id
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
            if (
                isinstance(cur_seq, int)
                and not isinstance(cur_seq, bool)
                and isinstance(new_seq, int)
                and not isinstance(new_seq, bool)
                and new_seq <= cur_seq
            ):
                return
        self._pending = frame
        self._event.set()

    async def close(self) -> None:
        self._closed = True
        self._pending = None
        self._event.set()
        if self._task is not None:
            task = self._task
            self._task = None
            try:
                await asyncio.wait_for(task, timeout=0.5)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while not self._closed:
            await self._event.wait()
            self._event.clear()
            while self._pending is not None and not self._closed:
                frame = self._pending
                self._pending = None
                payload = dict(frame)
                payload.setdefault("peer_id", self.peer_id)
                try:
                    status, reply = await self._forward_fn(payload)
                    self.forwarded += 1
                    if status != 200:
                        self._reply_fn({"ok": False, "status": status, **reply})
                    else:
                        self._reply_fn(reply)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logging.warning("teleop WebRTC forward failed: %s", exc)
                    self._reply_fn({"ok": False, "error": str(exc)})


class WebRTCTeleopPeer:
    """Host-side WebRTC peer managing unordered control + shared multi-viewer video DataChannels."""

    def __init__(
        self,
        pc,
        peer_id: str,
        forward_fn: Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]],
        on_close: Callable[[str], Awaitable[None]],
        *,
        on_stop_control: Callable[[str, bool], Awaitable[None]] | None = None,
        video_source=None,
        video_hubs=None,
        handshake_timeout_s: float = DEFAULT_HANDSHAKE_TIMEOUT_S,
    ) -> None:
        self.pc = pc
        self.peer_id = peer_id
        self._forward_fn = forward_fn
        self._on_close = on_close
        self._on_stop_control = on_stop_control
        self._channel = None
        self._forwarder: LatestWinsForwarder | None = None
        self._video_source = video_source
        self._video_hubs = video_hubs
        self._owns_video_hubs = False
        self._video_subscribed_source = None
        self._closed = False
        self._bg_tasks: set[asyncio.Task] = set()
        self._handshake_timer: asyncio.TimerHandle | None = None

        def _spawn(coro) -> None:
            task = asyncio.create_task(coro)
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        def _cancel_handshake_timer() -> None:
            if self._handshake_timer is not None:
                self._handshake_timer.cancel()
                self._handshake_timer = None

        if handshake_timeout_s > 0:
            try:
                loop = asyncio.get_running_loop()
                self._handshake_timer = loop.call_later(
                    handshake_timeout_s,
                    lambda: _spawn(self.close()) if not self._closed else None,
                )
            except RuntimeError:
                pass

        @pc.on("datachannel")
        def _on_datachannel(channel):
            if self._closed:
                return
            label = getattr(channel, "label", "")
            if label == "video":
                _cancel_handshake_timer()
                import teleop_video

                src = self._video_source if self._video_source is not None else teleop_video.default_video_source()
                if getattr(src, "mode", None) == "none":
                    return

                if self._video_hubs is None:
                    self._video_hubs = teleop_video.VideoHubRegistry()
                    self._owns_video_hubs = True

                prev_src = self._video_subscribed_source
                if prev_src is not None:
                    _spawn(self._video_hubs.unsubscribe(prev_src, self.peer_id))
                    self._video_subscribed_source = None

                def _send_video(buf: bytes) -> bool:
                    if getattr(channel, "readyState", "") != "open":
                        return False
                    try:
                        channel.send(buf)
                        return True
                    except Exception:  # noqa: BLE001
                        return False

                try:
                    hub = self._video_hubs.subscribe(
                        src,
                        self.peer_id,
                        _send_video,
                        lambda: int(getattr(channel, "bufferedAmount", 0)),
                    )
                except ValueError as exc:
                    logging.warning("rejected invalid teleop video source: %s", exc)
                    return

                if hub is not None:
                    self._video_subscribed_source = src

                @channel.on("close")
                def _on_vid_close():
                    if self._video_subscribed_source == src and self._video_hubs is not None:
                        self._video_subscribed_source = None
                        _spawn(self._video_hubs.unsubscribe(src, self.peer_id))

                return

            if label != "teleop":
                logging.debug("ignoring unexpected WebRTC DataChannel label %r", label)
                return

            _cancel_handshake_timer()
            prev_fwd = self._forwarder
            if prev_fwd is not None:
                _spawn(prev_fwd.close())
            self._channel = channel
            forwarder = LatestWinsForwarder(
                peer_id=peer_id,
                forward_fn=self._forward_fn,
                reply_fn=self.send_event,
            )
            self._forwarder = forwarder
            forwarder.start()

            @channel.on("message")
            def _on_message(message):
                if isinstance(message, bytes):
                    if len(message) > MAX_CONTROL_MSG_BYTES:
                        self.send_event({"ok": False, "error": "control message too large"})
                        return
                    message = message.decode("utf-8", errors="replace")
                elif isinstance(message, str) and len(message) > MAX_CONTROL_MSG_BYTES:
                    self.send_event({"ok": False, "error": "control message too large"})
                    return
                try:
                    frame = json.loads(message)
                except json.JSONDecodeError:
                    self.send_event({"ok": False, "error": "invalid JSON frame"})
                    return
                if not isinstance(frame, dict):
                    return
                if frame.get("type") == "stop":
                    if self._forwarder is not None:
                        self._forwarder._pending = None
                    if self._on_stop_control is not None:
                        is_estop = bool(frame.get("emergency", False) or frame.get("force", False))
                        _spawn(self._on_stop_control(self.peer_id, is_estop))
                    else:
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

    def send_event(self, payload: dict[str, Any]) -> None:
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
        if self._handshake_timer is not None:
            self._handshake_timer.cancel()
            self._handshake_timer = None
        if self._forwarder is not None:
            self._forwarder._closed = True
            self._forwarder._pending = None
        # Release any robot control lease FIRST so teardown is never delayed by FFmpeg or HTTP.
        try:
            await self._on_close(self.peer_id)
        except Exception as exc:  # noqa: BLE001
            logging.warning("teleop WebRTC on_close failed: %s", exc)
        if self._video_subscribed_source is not None and self._video_hubs is not None:
            src = self._video_subscribed_source
            self._video_subscribed_source = None
            try:
                await self._video_hubs.unsubscribe(src, self.peer_id)
            except Exception:  # noqa: BLE001
                pass
        if self._owns_video_hubs and self._video_hubs is not None:
            try:
                await self._video_hubs.close_all()
            except Exception:  # noqa: BLE001
                pass
        if self._forwarder is not None:
            fwd = self._forwarder
            self._forwarder = None
            await fwd.close()
        try:
            await self.pc.close()
        except Exception:  # noqa: BLE001
            pass


async def accept_webrtc_offer(
    offer_sdp: str,
    offer_type: str,
    peer_id: str,
    forward_fn: Callable[[dict[str, Any]], Awaitable[tuple[int, dict[str, Any]]]],
    on_close: Callable[[str], Awaitable[None]],
    *,
    on_stop_control: Callable[[str, bool], Awaitable[None]] | None = None,
    ice_servers_raw: str | None = None,
    video_source=None,
    video_hubs=None,
    handshake_timeout_s: float = DEFAULT_HANDSHAKE_TIMEOUT_S,
) -> tuple[WebRTCTeleopPeer, dict[str, str]]:
    """Create host `RTCPeerConnection`, accept offer, gather ICE, and return `(peer, answer)`."""
    from aiortc import RTCPeerConnection, RTCSessionDescription

    install_aioice_host_filter()
    pc = RTCPeerConnection(configuration=build_rtc_configuration(ice_servers_raw))
    peer = WebRTCTeleopPeer(
        pc,
        peer_id,
        forward_fn,
        on_close,
        on_stop_control=on_stop_control,
        video_source=video_source,
        video_hubs=video_hubs,
        handshake_timeout_s=handshake_timeout_s,
    )
    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        await wait_for_ice_gathering(pc)
    except Exception:
        peer._closed = True
        if peer._handshake_timer is not None:
            peer._handshake_timer.cancel()
            peer._handshake_timer = None
        if peer._video_subscribed_source is not None and peer._video_hubs is not None:
            src = peer._video_subscribed_source
            peer._video_subscribed_source = None
            await peer._video_hubs.unsubscribe(src, peer.peer_id)
        try:
            await pc.close()
        except Exception:  # noqa: BLE001
            pass
        raise
    return peer, {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
    }
