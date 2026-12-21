#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Raw H.264 Annex-B splitter and MTU-safe binary DataChannel feeder for WebCodecs.

Supports two low-latency video ingest modes:
1. Direct host USB UVC camera (`mode="usb"`, default): spawns FFmpeg using the native
   OS backend (Linux `v4l2`, Windows `dshow`, macOS `avfoundation`) straight to raw
   H.264 Annex-B stdout (periodic 1 s IDR keyframes, `sliced-threads=1`, low VBV) and
   pipes Access Units directly into the WebRTC `"video"` DataChannel.
2. Optional RTSP fallback (`mode="rtsp"`): pulls an existing `rtsp://` or `rtsps://`
   stream into Annex-B stdout with `-fflags +nobuffer+discardcorrupt -flags low_delay`.

Binary packet layout (13-byte big-endian header + payload):
  byte  0     : flags (bit 0 = keyframe/IDR, bit 1 = contains SPS/PPS)
  bytes 1..5  : u32 frame_id (monotonic)
  bytes 5..7  : u16 chunk_idx (0 .. chunk_count - 1)
  bytes 7..9  : u16 chunk_count
  bytes 9..13 : u32 ts_us (relative timestamp in microseconds, wraps at 2^32)
  bytes 13..  : Annex-B slice bytes (<= 15360 bytes per SCTP message)
"""
from __future__ import annotations

import asyncio
import logging
import os
import struct
import sys
import time
import urllib.parse
from dataclasses import dataclass
from typing import Callable

HEADER_STRUCT = struct.Struct(">BIHHI")
HEADER_BYTES = HEADER_STRUCT.size  # 13 bytes
DEFAULT_MAX_CHUNK_BYTES = 15360  # safe under 16 KiB cross-browser WebRTC DataChannel limit
MAX_BUFFERED_AMOUNT = 65536  # drop frames if SCTP send buffer exceeds 64 KiB
MAX_SPLITTER_BUFFER_BYTES = 4 * 1024 * 1024  # cap buffered Annex-B bytes on corrupt input

FLAG_KEYFRAME = 1 << 0
FLAG_HAS_CONFIG = 1 << 1

NAL_SLICE = 1
NAL_IDR = 5
NAL_SEI = 6
NAL_SPS = 7
NAL_PPS = 8
NAL_AUD = 9

VALID_BACKENDS = ("v4l2", "dshow", "avfoundation")


def default_capture_backend(platform: str | None = None) -> str:
    """Select the native FFmpeg USB camera input backend for the current OS."""
    plat = (sys.platform if platform is None else platform).lower()
    if plat.startswith("win"):
        return "dshow"
    if plat == "darwin":
        return "avfoundation"
    return "v4l2"


def resolve_capture_backend(backend: str | None = None, *, platform: str | None = None) -> str:
    raw = (backend or "auto").strip().lower()
    if raw in ("", "auto"):
        return default_capture_backend(platform)
    if raw not in VALID_BACKENDS:
        raise ValueError(f"unsupported capture backend {backend!r} (expected auto, {', '.join(VALID_BACKENDS)})")
    return raw


def default_capture_device(backend: str) -> str:
    if backend == "dshow":
        return "video=USB Video Device"
    if backend == "avfoundation":
        return "0"
    return "/dev/video0"


def format_dshow_device(device: str) -> str:
    text = device.strip()
    if not text:
        return "video=USB Video Device"
    if text.lower().startswith("video="):
        return text
    return f"video={text}"


def single_frame_vbv_kbps(bitrate_kbps: int, fps: int) -> int:
    """Compute a ~1-frame VBV buffer size in kbit (minimum 16 kbit)."""
    return max(16, int(round(max(100, bitrate_kbps) / max(1, fps))))


def idr_vbv_kbps(bitrate_kbps: int, fps: int, frames: int = 3) -> int:
    """Compute a small multi-frame VBV buffer in kbit so periodic IDR frames stay sharp."""
    return max(48, int(round(max(100, bitrate_kbps) / max(1, fps) * max(1, frames))))


_ROTATE_VF = {
    0: None,
    90: "transpose=1",
    180: "hflip,vflip",
    270: "transpose=2",
}


def normalize_rotate_deg(raw: int | str | None) -> int:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 0
    try:
        deg = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"REBOT_USB_ROTATE must be 0, 90, 180, or 270 (got {raw!r})") from exc
    if deg not in _ROTATE_VF:
        raise ValueError(f"REBOT_USB_ROTATE must be 0, 90, 180, or 270 (got {deg})")
    return deg


@dataclass(frozen=True)
class AccessUnit:
    data: bytes
    is_key: bool
    has_config: bool


@dataclass(frozen=True)
class VideoSourceSpec:
    """Resolved video ingest configuration for a teleop session."""

    mode: str = "usb"  # "usb" | "rtsp" | "none"
    rtsp_url: str = ""
    backend: str = "auto"  # "auto" | "v4l2" | "dshow" | "avfoundation"
    usb_device: str = ""
    width: int = 1280
    height: int = 720
    fps: int = 60
    bitrate_kbps: int = 2500
    input_format: str = "mjpeg"
    encoder: str = "libx264"
    rotate_deg: int = 0

    def resolved_backend(self) -> str:
        return resolve_capture_backend(self.backend)

    def resolved_device(self) -> str:
        backend = self.resolved_backend()
        return self.usb_device.strip() or default_capture_device(backend)

    def public_summary(self) -> dict[str, str]:
        if self.mode == "none":
            return {"mode": "none", "detail": ""}
        if self.mode == "rtsp":
            parsed = urllib.parse.urlsplit(self.rtsp_url)
            host = parsed.hostname or ""
            path = parsed.path or ""
            return {"mode": "rtsp", "detail": f"{host}{path}"}
        backend = self.resolved_backend()
        rot = f" rot={self.rotate_deg}" if self.rotate_deg else ""
        return {
            "mode": "usb",
            "detail": f"{backend}:{self.resolved_device()} {self.width}x{self.height}@{self.fps}{rot}",
        }


def validate_video_source_url(raw: str | None) -> str | None:
    """Validate an optional RTSP/RTSPS video source URL before passing it to FFmpeg.

    Rejects non-RTSP schemes (file://, http://, local paths), whitespace/control
    characters, and leading hyphens so untrusted request bodies cannot trigger
    arbitrary file reads, SSRF, or FFmpeg argument injection.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("-") or any(c.isspace() or ord(c) < 0x20 for c in text):
        raise ValueError("video_source must be a valid rtsp:// or rtsps:// URL without whitespace")
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme.lower() not in ("rtsp", "rtsps") or not parsed.netloc:
        raise ValueError("video_source must use the rtsp:// or rtsps:// scheme with a host")
    return text


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name, "").strip()
    return max(minimum, int(raw) if raw else default)


def _usb_spec_from_env() -> VideoSourceSpec:
    backend = resolve_capture_backend(os.environ.get("REBOT_USB_BACKEND", "auto"))
    device = os.environ.get("REBOT_USB_DEVICE", "").strip() or default_capture_device(backend)
    return VideoSourceSpec(
        mode="usb",
        backend=backend,
        usb_device=device,
        width=_env_int("REBOT_USB_WIDTH", 1280, 160),
        height=_env_int("REBOT_USB_HEIGHT", 720, 120),
        fps=_env_int("REBOT_USB_FPS", 60, 5),
        bitrate_kbps=_env_int("REBOT_USB_BITRATE_KBPS", 2500, 100),
        input_format=os.environ.get("REBOT_USB_FORMAT", "mjpeg").strip() or "mjpeg",
        encoder=os.environ.get("REBOT_USB_ENCODER", "libx264").strip() or "libx264",
        rotate_deg=normalize_rotate_deg(os.environ.get("REBOT_USB_ROTATE", "0")),
    )


def default_video_source() -> VideoSourceSpec:
    """Resolve the server's default video ingest mode from environment variables."""
    env_url = os.environ.get("REBOT_TELEOP_VIDEO_URL", "").strip()
    mode = os.environ.get("REBOT_VIDEO_MODE", "").strip().lower()
    if not mode:
        mode = "rtsp" if env_url else "usb"
    if mode in ("none", "off", "disabled"):
        return VideoSourceSpec(mode="none")
    if mode == "rtsp":
        validated = validate_video_source_url(env_url)
        if not validated:
            raise ValueError("REBOT_VIDEO_MODE=rtsp requires a valid rtsp:// REBOT_TELEOP_VIDEO_URL")
        return VideoSourceSpec(mode="rtsp", rtsp_url=validated)
    if mode == "usb":
        return _usb_spec_from_env()
    raise ValueError(f"unsupported REBOT_VIDEO_MODE={mode!r} (expected usb, rtsp, or none)")


def resolve_video_source(
    raw: str | None,
    *,
    default: VideoSourceSpec | None = None,
    allow_client_rtsp: bool = False,
) -> VideoSourceSpec:
    """Resolve a client-supplied `video_source` field safely against server policy.

    By default (`allow_client_rtsp=False`), clients may only select:
    - empty / omitted -> server default (`usb`, `rtsp`, or `none`)
    - `"none"` / `"off"` -> disable video for this viewer
    - `"usb"` -> allowed only when the server default is already `"usb"`

    Arbitrary client-supplied `rtsp://` URLs are rejected unless `allow_client_rtsp=True`
    (internal/server-side construction), preventing SSRF and FFmpeg spawn DoS.
    """
    base = default if default is not None else default_video_source()
    if raw is None:
        return base
    text = str(raw).strip()
    if not text:
        return base
    low = text.lower()
    if low in ("none", "off"):
        return VideoSourceSpec(mode="none")
    if low == "usb":
        if base.mode == "usb":
            return base
        if allow_client_rtsp:
            return _usb_spec_from_env()
        raise ValueError("video_source='usb' is disabled (server video mode is not usb)")
    if not allow_client_rtsp:
        raise ValueError(
            "client-supplied RTSP video_source is disabled; configure REBOT_VIDEO_MODE=rtsp on the server"
        )
    validated = validate_video_source_url(text)
    assert validated is not None
    return VideoSourceSpec(mode="rtsp", rtsp_url=validated)


def _find_start_codes(buf: bytes | bytearray) -> list[tuple[int, int]]:
    """Return list of `(start_index, code_len)` for `00 00 01` and `00 00 00 01`."""
    out: list[tuple[int, int]] = []
    n = len(buf)
    i = 0
    while i < n - 2:
        pos = buf.find(b"\x00\x00\x01", i)
        if pos < 0:
            break
        if pos > 0 and buf[pos - 1] == 0:
            out.append((pos - 1, 4))
            i = pos + 3
        else:
            out.append((pos, 3))
            i = pos + 3
    return out


def _is_first_slice_of_picture(nal_bytes: bytes, sc_len: int) -> bool:
    """Return True when an H.264 VCL slice header starts with `first_mb_in_slice == 0`.

    In H.264 Exp-Golomb `ue(v)`, value 0 is encoded as a single `1` bit, so the
    MSB (`0x80`) of the first byte after the 1-byte NAL header is set iff this
    slice begins a new picture (grouping multi-slice `sliced-threads` frames).
    """
    hdr_idx = sc_len + 1
    if hdr_idx >= len(nal_bytes):
        return True
    return (nal_bytes[hdr_idx] & 0x80) != 0


class AnnexBSplitter:
    """Incrementally splits an H.264 Annex-B byte stream into complete Access Units.

    Caches the latest SPS and PPS NALUs and prepends them whenever the encoder emits
    config headers (e.g. `x264 repeat-headers=1` intra-refresh cycles) or keyframes,
    so late-joining or recovering WebCodecs decoders can configure immediately.
    Properly groups multi-slice frames emitted by `x264 --sliced-threads` and keeps
    leading SEI NALUs attached to their picture.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self._sps: bytes | None = None
        self._pps: bytes | None = None
        self._pending_nals: list[tuple[int, bytes]] = []
        self._has_vcl = False
        self._need_config = True

    @property
    def sps(self) -> bytes | None:
        return self._sps

    @property
    def pps(self) -> bytes | None:
        return self._pps

    def feed(self, data: bytes) -> list[AccessUnit]:
        if data:
            self._buf.extend(data)
        codes = _find_start_codes(self._buf)
        if len(codes) < 2:
            if len(self._buf) > MAX_SPLITTER_BUFFER_BYTES:
                self._buf.clear()
                self._pending_nals.clear()
                self._has_vcl = False
                self._need_config = True
            return []

        units: list[AccessUnit] = []
        for idx in range(len(codes) - 1):
            nal_start, sc_len = codes[idx]
            nal_end = codes[idx + 1][0]
            nal_bytes = bytes(self._buf[nal_start:nal_end])
            if len(nal_bytes) <= sc_len:
                continue
            nal_type = nal_bytes[sc_len] & 0x1F
            self._ingest_nal(nal_type, nal_bytes, sc_len, units)

        last_start = codes[-1][0]
        del self._buf[:last_start]
        return units

    def flush(self) -> list[AccessUnit]:
        codes = _find_start_codes(self._buf)
        units: list[AccessUnit] = []
        for idx, (nal_start, sc_len) in enumerate(codes):
            nal_end = codes[idx + 1][0] if idx + 1 < len(codes) else len(self._buf)
            nal_bytes = bytes(self._buf[nal_start:nal_end])
            if len(nal_bytes) <= sc_len:
                continue
            nal_type = nal_bytes[sc_len] & 0x1F
            self._ingest_nal(nal_type, nal_bytes, sc_len, units)
        self._buf.clear()
        self._emit_pending(units)
        return units

    def _ingest_nal(self, nal_type: int, nal_bytes: bytes, sc_len: int, out: list[AccessUnit]) -> None:
        if nal_type in (NAL_AUD, NAL_SPS, NAL_PPS):
            if self._has_vcl:
                self._emit_pending(out)
            if nal_type == NAL_SPS:
                self._sps = nal_bytes
                self._need_config = True
            elif nal_type == NAL_PPS:
                self._pps = nal_bytes
                self._need_config = True
            return
        if nal_type == NAL_SEI:
            if self._has_vcl:
                self._emit_pending(out)
            self._pending_nals.append((nal_type, nal_bytes))
            return
        if nal_type in (NAL_SLICE, NAL_IDR):
            if self._has_vcl and _is_first_slice_of_picture(nal_bytes, sc_len):
                self._emit_pending(out)
            self._pending_nals.append((nal_type, nal_bytes))
            self._has_vcl = True

    def _emit_pending(self, out: list[AccessUnit]) -> None:
        if not self._has_vcl:
            self._pending_nals.clear()
            return
        is_key = any(t == NAL_IDR for t, _ in self._pending_nals)
        parts: list[bytes] = []
        has_config = False
        if (is_key or self._need_config) and self._sps and self._pps:
            parts.append(self._sps)
            parts.append(self._pps)
            has_config = True
            self._need_config = False
        for _t, b in self._pending_nals:
            parts.append(b)
        self._pending_nals.clear()
        self._has_vcl = False
        out.append(AccessUnit(data=b"".join(parts), is_key=is_key, has_config=has_config))


def chunk_access_unit(
    frame_id: int,
    au: AccessUnit,
    ts_us: int,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> list[bytes]:
    """Split an AccessUnit into MTU-safe binary DataChannel frames."""
    if max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be positive")
    payload = au.data
    if not payload:
        return []
    flags = (FLAG_KEYFRAME if au.is_key else 0) | (FLAG_HAS_CONFIG if au.has_config else 0)
    total = (len(payload) + max_chunk_bytes - 1) // max_chunk_bytes
    if total > 0xFFFF:
        raise ValueError(f"access unit requires {total} chunks (exceeds u16 max 65535)")
    ts32 = int(ts_us) & 0xFFFFFFFF
    fid32 = int(frame_id) & 0xFFFFFFFF
    packets: list[bytes] = []
    for idx in range(total):
        start = idx * max_chunk_bytes
        end = start + max_chunk_bytes
        hdr = HEADER_STRUCT.pack(flags, fid32, idx, total, ts32)
        packets.append(hdr + payload[start:end])
    return packets


def build_usb_annexb_cmd(
    *,
    device: str | None = None,
    backend: str = "auto",
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
    bitrate_kbps: int = 2500,
    input_format: str = "mjpeg",
    encoder: str = "libx264",
    rotate_deg: int = 0,
) -> list[str]:
    """Build an FFmpeg command capturing a USB camera straight to raw H.264 Annex-B stdout."""
    resolved_backend = resolve_capture_backend(backend)
    resolved_device = (device or "").strip() or default_capture_device(resolved_backend)
    gop = max(1, int(fps))
    vbv_buf = idr_vbv_kbps(bitrate_kbps, fps)
    vf = _ROTATE_VF[normalize_rotate_deg(rotate_deg)]

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-fflags", "+nobuffer+discardcorrupt",
        "-flags", "low_delay",
    ]
    if resolved_backend == "dshow":
        cmd.extend(["-f", "dshow", "-rtbufsize", "32M"])
        if input_format:
            cmd.extend(["-vcodec", input_format])
        cmd.extend([
            "-video_size", f"{width}x{height}",
            "-framerate", str(fps),
            "-i", format_dshow_device(resolved_device),
        ])
    elif resolved_backend == "avfoundation":
        cmd.extend([
            "-f", "avfoundation",
            "-framerate", str(fps),
            "-video_size", f"{width}x{height}",
        ])
        if input_format and input_format.lower() != "mjpeg":
            cmd.extend(["-pixel_format", input_format])
        cmd.extend(["-i", resolved_device])
    else:
        cmd.extend(["-f", "v4l2"])
        if input_format:
            cmd.extend(["-input_format", input_format])
        cmd.extend([
            "-video_size", f"{width}x{height}",
            "-framerate", str(fps),
            "-i", resolved_device,
        ])

    cmd.extend(["-an", "-pix_fmt", "yuv420p"])
    if vf:
        cmd.extend(["-vf", vf])
    if encoder.lower().strip() == "h264_nvenc":
        cmd.extend([
            "-c:v", "h264_nvenc",
            "-preset", "p1",
            "-tune", "ull",
            "-zerolatency", "1",
            "-rc", "cbr",
            "-bf", "0",
            "-forced-idr", "1",
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{vbv_buf}k",
            "-g", str(gop),
        ])
    else:
        x264_params = (
            f"sliced-threads=1:sync-lookahead=0:rc-lookahead=0:"
            f"bframes=0:scenecut=0:repeat-headers=1:"
            f"keyint={gop}:min-keyint={gop}:"
            f"vbv-maxrate={bitrate_kbps}:vbv-bufsize={vbv_buf}"
        )
        cmd.extend([
            "-c:v", "libx264",
            "-profile:v", "baseline",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-bf", "0",
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{vbv_buf}k",
            "-g", str(gop),
            "-keyint_min", str(gop),
            "-x264-params", x264_params,
        ])
    cmd.extend(["-f", "h264", "pipe:1"])
    return cmd


def build_rtsp_annexb_cmd(source_url: str) -> list[str]:
    """Build FFmpeg command copying an RTSP H.264 stream into raw Annex-B stdout with zero buffering."""
    validated = validate_video_source_url(source_url)
    if not validated:
        raise ValueError("source_url is required")
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-fflags", "+nobuffer+discardcorrupt",
        "-flags", "low_delay",
        "-rtsp_transport", "tcp",
        "-i", validated,
        "-an",
        "-c:v", "copy",
        "-bsf:v", "h264_mp4toannexb",
        "-f", "h264",
        "pipe:1",
    ]


def build_annexb_cmd(source: VideoSourceSpec) -> list[str]:
    """Build the FFmpeg Annex-B stdout command for either direct USB or RTSP ingest."""
    if source.mode == "usb":
        return build_usb_annexb_cmd(
            device=source.resolved_device(),
            backend=source.resolved_backend(),
            width=source.width,
            height=source.height,
            fps=source.fps,
            bitrate_kbps=source.bitrate_kbps,
            input_format=source.input_format,
            encoder=source.encoder,
            rotate_deg=source.rotate_deg,
        )
    if source.mode == "rtsp":
        return build_rtsp_annexb_cmd(source.rtsp_url)
    raise ValueError(f"cannot build ffmpeg command for video mode {source.mode!r}")


@dataclass
class _VideoSubscriber:
    sub_id: str
    send_bytes: Callable[[bytes], object]
    get_buffered_amount: Callable[[], int]
    needs_keyframe: bool = True


class VideoHub:
    """Single-capture, multi-viewer H.264 Annex-B broadcaster for WebRTC DataChannels.

    Starts ONE FFmpeg process (direct USB camera or RTSP pull) when the first viewer
    subscribes, fans out already-encoded chunks to every connected viewer with per-viewer
    backpressure dropping and cached SPS/PPS priming for late joiners, and shuts FFmpeg
    down automatically when the last viewer unsubscribes.
    """

    def __init__(
        self,
        source: VideoSourceSpec | str,
        *,
        wait_for_prev: asyncio.Task | None = None,
    ) -> None:
        spec = (
            source
            if isinstance(source, VideoSourceSpec)
            else resolve_video_source(source, allow_client_rtsp=True)
        )
        if spec.mode == "rtsp":
            validate_video_source_url(spec.rtsp_url)
        self.source = spec
        self._wait_for_prev = wait_for_prev
        self._subscribers: dict[str, _VideoSubscriber] = {}
        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._stderr_tail = bytearray()
        self._stopping = False
        self.frames_sent = 0
        self.frames_dropped_backpressure = 0

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(
        self,
        sub_id: str,
        send_bytes: Callable[[bytes], None],
        get_buffered_amount: Callable[[], int],
    ) -> None:
        if self.source.mode == "none":
            return
        self._subscribers[sub_id] = _VideoSubscriber(
            sub_id=sub_id,
            send_bytes=send_bytes,
            get_buffered_amount=get_buffered_amount,
            needs_keyframe=True,
        )
        if self._task is None or self._task.done():
            self._stopping = False
            self._task = asyncio.create_task(self._run())

    def remove_subscriber(self, sub_id: str) -> int:
        self._subscribers.pop(sub_id, None)
        return len(self._subscribers)

    async def unsubscribe(self, sub_id: str) -> None:
        if self.remove_subscriber(sub_id) == 0:
            await self._stop_process()

    async def close(self) -> None:
        self._subscribers.clear()
        await self._stop_process()

    async def _stop_process(self) -> None:
        self._stopping = True
        proc = self._proc
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        if self._task is not None:
            task = self._task
            self._task = None
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    def _broadcast_au(
        self,
        frame_id: int,
        au: AccessUnit,
        ts_us: int,
        sps: bytes | None,
        pps: bytes | None,
    ) -> None:
        subs = list(self._subscribers.values())
        if not subs:
            return
        normal_pkts: list[bytes] | None = None
        primed_pkts: list[bytes] | None = None
        sent_any = False
        for sub in subs:
            if sub.get_buffered_amount() > MAX_BUFFERED_AMOUNT and not au.is_key:
                self.frames_dropped_backpressure += 1
                sub.needs_keyframe = True
                continue
            if sub.needs_keyframe:
                if not au.is_key:
                    continue
                if au.has_config:
                    if normal_pkts is None:
                        normal_pkts = chunk_access_unit(frame_id, au, ts_us)
                    pkts = normal_pkts
                elif sps and pps:
                    if primed_pkts is None:
                        primed_au = AccessUnit(data=sps + pps + au.data, is_key=True, has_config=True)
                        primed_pkts = chunk_access_unit(frame_id, primed_au, ts_us)
                    pkts = primed_pkts
                else:
                    continue
            else:
                if normal_pkts is None:
                    normal_pkts = chunk_access_unit(frame_id, au, ts_us)
                pkts = normal_pkts
            all_sent = True
            for pkt in pkts:
                if sub.send_bytes(pkt) is False:
                    all_sent = False
                    break
            if all_sent:
                sub.needs_keyframe = False
                sent_any = True
            else:
                sub.needs_keyframe = True
        if sent_any:
            self.frames_sent += 1

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                chunk = await stream.read(2048)
                if not chunk:
                    break
                self._stderr_tail.extend(chunk)
                if len(self._stderr_tail) > 4096:
                    del self._stderr_tail[:-4096]
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass

    async def _run(self) -> None:
        prev_task = self._wait_for_prev
        self._wait_for_prev = None
        if prev_task is not None and not prev_task.done():
            try:
                await asyncio.shield(prev_task)
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                if self._stopping:
                    return
        if self._stopping or not self._subscribers:
            return

        if self.source.mode == "usb" and self.source.resolved_backend() == "v4l2":
            dev = self.source.resolved_device()
            if not os.path.exists(dev):
                logging.warning(
                    "USB camera %s not found; teleop control active without video stream",
                    dev,
                )
                return

        cmd = build_annexb_cmd(self.source)
        self._stderr_tail.clear()
        proc: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._proc = proc
        except FileNotFoundError:
            logging.warning("ffmpeg not installed; WebCodecs DataChannel video stream disabled")
            return

        assert proc.stdout is not None
        if proc.stderr is not None:
            stderr_task = asyncio.create_task(self._drain_stderr(proc.stderr))
            self._stderr_task = stderr_task

        splitter = AnnexBSplitter()
        frame_id = 0
        t0 = time.monotonic()
        try:
            while not self._stopping and self._subscribers:
                raw = await proc.stdout.read(8192)
                if not raw:
                    break
                for au in splitter.feed(raw):
                    frame_id += 1
                    ts_us = int((time.monotonic() - t0) * 1_000_000)
                    self._broadcast_au(frame_id, au, ts_us, splitter.sps, splitter.pps)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logging.warning("WebCodecs video hub stopped: %s", exc)
        finally:
            rc: int | None = None
            if proc is not None:
                if proc.returncode is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        rc = await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        try:
                            proc.kill()
                            rc = await asyncio.wait_for(proc.wait(), timeout=1.0)
                        except (ProcessLookupError, asyncio.TimeoutError):
                            pass
                else:
                    rc = proc.returncode
                if self._proc is proc:
                    self._proc = None
            if stderr_task is not None:
                if self._stderr_task is stderr_task:
                    self._stderr_task = None
                try:
                    await asyncio.wait_for(stderr_task, timeout=0.5)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                    stderr_task.cancel()
            if not self._stopping and rc not in (None, 0):
                detail = self._stderr_tail.decode("utf-8", errors="replace").strip()
                logging.warning(
                    "ffmpeg (%s) exited with code %s%s",
                    self.source.public_summary()["detail"] or self.source.mode,
                    rc,
                    f": {detail[-400:]}" if detail else "",
                )


class VideoHubRegistry:
    """Shares one `VideoHub` per unique `VideoSourceSpec` across all connected peers."""

    def __init__(self) -> None:
        self._hubs: dict[VideoSourceSpec, VideoHub] = {}
        self._retiring: dict[VideoSourceSpec, asyncio.Task] = {}

    def subscribe(
        self,
        source: VideoSourceSpec,
        sub_id: str,
        send_bytes: Callable[[bytes], None],
        get_buffered_amount: Callable[[], int],
    ) -> VideoHub | None:
        if source.mode == "none":
            return None
        hub = self._hubs.get(source)
        if hub is None:
            retiring = self._retiring.get(source)
            hub = VideoHub(source, wait_for_prev=retiring)
            self._hubs[source] = hub
        hub.subscribe(sub_id, send_bytes, get_buffered_amount)
        return hub

    async def unsubscribe(self, source: VideoSourceSpec, sub_id: str) -> None:
        hub = self._hubs.get(source)
        if hub is None:
            return
        remaining = hub.remove_subscriber(sub_id)
        if remaining > 0:
            return
        # Evict the empty hub synchronously BEFORE awaiting FFmpeg termination so a
        # new subscriber creates a fresh hub chained after this close task instead of
        # colliding on the same V4L2 device or orphaning the subprocess.
        if self._hubs.get(source) is hub:
            self._hubs.pop(source, None)
        close_task = asyncio.create_task(hub.close())
        self._retiring[source] = close_task
        try:
            await close_task
        finally:
            if self._retiring.get(source) is close_task:
                self._retiring.pop(source, None)

    async def close_all(self) -> None:
        hubs = list(self._hubs.values())
        self._hubs.clear()
        retiring = list(self._retiring.values())
        self._retiring.clear()
        for hub in hubs:
            await hub.close()
        for task in retiring:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
