"""Hardened media subprocess execution, frame budgets, H.264 inspection, and black-frame checks.

Implements P0.1 (FFmpeg/media subprocess hardening) and P0.2 (H.264 bitstream
and clean-reference-chain verification) using only the Python standard library
plus numpy/cv2 when image decoding is requested.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from field_guards import require_int_in_range, require_positive_float


DEFAULT_MAXIMUM_FRAME_PIXELS = 33_554_432  # 32 Mi pixels (e.g., 8K 7680x4320)
FFMPEG_MAX_PIXELS_INT32_CAP = (1 << 31) - 1
DEFAULT_MEDIA_TIMEOUT_S = 30.0
DEFAULT_MAX_STDOUT_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_STDERR_BYTES = 64 * 1024

# BT.601 studio-black floor is 16; <= 17 catches crushed-black / lens-cap /
# dead-stream frames while ignoring genuine low-light bench scenes.
BLACK_LUMA_THRESHOLD = 17
DEFAULT_BLACK_SHARE_THRESHOLD = 0.98

# Operational failure markers are checked BEFORE media-corruption markers so a
# missing binary, OOM, disk full, or permission error is never misclassified as
# a corrupt input recording.
_OPERATIONAL_STDERR_MARKERS = (
    "no such file or directory",
    "permission denied",
    "no space left on device",
    "cannot allocate memory",
    "out of memory",
    "read-only file system",
    "is a directory",
    "resource temporarily unavailable",
    "too many open files",
    "broken pipe",
    "input/output error",
    "protocol not found",
    "unrecognized option",
    "option not found",
    "unknown encoder",
    "unknown decoder",
    "unknown input format",
    "killed",
)

_MEDIA_REJECTION_STDERR_MARKERS = (
    "invalid data found when processing input",
    "moov atom not found",
    "invalid nal unit",
    "error splitting the input into nal units",
    "could not find codec parameters",
    "contradictory stsc",
    "non-existing pps",
    "no frame!",
    "partial file",
    "truncated",
    "corrupt",
    "exceeds maximum",
    "image size",
    "invalid dimensions",
    "unspecified size",
    "end of file",
)


class MediaToolError(RuntimeError):
    """Operational media tool failure (timeout, signal, OOM, missing binary, byte cap)."""


class UnreadableVideo(ValueError):
    """Input video is corrupt, truncated, or rejected by the demuxer/decoder."""


class UnsupportedVideo(ValueError):
    """Input video violates safety or canonical format constraints."""


@dataclass(frozen=True)
class MediaCommandResult:
    """Bounded result from :func:`run_media_command`.

    ``stderr`` is excluded from ``repr`` so verbose diagnostics or host paths
    do not leak into logs or exception tracebacks by accident.
    """

    returncode: int
    stdout: bytes = field(repr=False)
    stderr: bytes = field(repr=False)
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    elapsed_s: float = 0.0


def protocol_whitelist_args(protocols: Sequence[str] = ("file", "pipe")) -> list[str]:
    """Return FFmpeg CLI arguments restricting allowed I/O protocols."""
    cleaned = [str(p).strip() for p in protocols if str(p).strip()]
    if not cleaned:
        raise ValueError("protocols must be non-empty")
    return ["-protocol_whitelist", ",".join(cleaned)]


def ffmpeg_decoder_maximum_pixels(
    max_pixels: int = DEFAULT_MAXIMUM_FRAME_PIXELS,
) -> int:
    """Return FFmpeg ``-max_pixels`` with 2x stride-alignment headroom, capped to int32."""
    budget = require_int_in_range(max_pixels, "max_pixels", minimum=1)
    return min(budget * 2, FFMPEG_MAX_PIXELS_INT32_CAP)


def validate_frame_dimensions(
    width: int,
    height: int,
    *,
    max_pixels: int = DEFAULT_MAXIMUM_FRAME_PIXELS,
) -> tuple[int, int]:
    """Validate positive integer frame dimensions against the pixel budget."""
    w = require_int_in_range(width, "width", minimum=1)
    h = require_int_in_range(height, "height", minimum=1)
    budget = require_int_in_range(max_pixels, "max_pixels", minimum=1)
    if w * h > budget:
        raise UnsupportedVideo(
            f"frame dimensions {w}x{h} ({w * h} px) exceed maximum pixel budget ({budget})"
        )
    return w, h


def canonical_x264_params(gop_frames: int) -> str:
    """Canonical x264 parameters: fixed GOP, no B-frames, repeated SPS/PPS, AUD."""
    g = require_int_in_range(gop_frames, "gop_frames", minimum=1)
    return f"keyint={g}:min-keyint={g}:scenecut=0:bframes=0:repeat-headers=1:aud=1"


def media_input_was_rejected(stderr: bytes | str) -> bool:
    """Return True iff stderr indicates bad/corrupt media rather than an operational error.

    Checks operational markers first so host/OS errors (ENOENT, ENOSPC, OOM,
    permission denied, bad CLI option) are NEVER misclassified as corrupt media.
    """
    text = (
        stderr.decode("utf-8", errors="replace")
        if isinstance(stderr, (bytes, bytearray))
        else str(stderr)
    ).lower()
    if not text.strip():
        return False
    for marker in _OPERATIONAL_STDERR_MARKERS:
        if marker in text:
            return False
    return any(marker in text for marker in _MEDIA_REJECTION_STDERR_MARKERS)


def _drain_stream_bounded(
    stream,
    limit: int,
    *,
    abort_event: threading.Event | None = None,
    result_slot: list,
) -> None:
    """Drain a subprocess pipe up to ``limit`` bytes, setting ``abort_event`` if exceeded."""
    chunks: list[bytes] = []
    total = 0
    truncated = False
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if total < limit:
                take = min(len(chunk), limit - total)
                chunks.append(chunk[:take])
                total += take
                if take < len(chunk):
                    truncated = True
                    if abort_event is not None:
                        abort_event.set()
                        break
            else:
                truncated = True
                if abort_event is not None:
                    abort_event.set()
                    break
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
        result_slot.append(b"".join(chunks))
        result_slot.append(truncated)


def run_media_command(
    argv: Sequence[str],
    *,
    stdin_bytes: bytes | None = None,
    timeout_s: float = DEFAULT_MEDIA_TIMEOUT_S,
    max_stdout_bytes: int = DEFAULT_MAX_STDOUT_BYTES,
    max_stderr_bytes: int = DEFAULT_MAX_STDERR_BYTES,
    check: bool = False,
) -> MediaCommandResult:
    """Execute a media subprocess (ffmpeg/ffprobe) with strict safety boundaries.

    - Passes ``stdin=subprocess.DEVNULL`` unless ``stdin_bytes`` is explicitly
      supplied (prevents FFmpeg interactive ``'q'`` keystroke poisoning).
    - Drains stdout and stderr concurrently with bounded memory.
    - Enforces a single monotonic deadline across the entire execution.
    - Terminates/kills and reaps the subprocess in ``finally`` on timeout,
      stdout overflow, or exception.
    - Treats negative returncodes (signal termination) as :class:`MediaToolError`.
    """
    if not argv:
        raise ValueError("argv must be non-empty")
    deadline_s = require_positive_float(timeout_s, "timeout_s")
    stdout_cap = require_int_in_range(max_stdout_bytes, "max_stdout_bytes", minimum=1)
    stderr_cap = require_int_in_range(max_stderr_bytes, "max_stderr_bytes", minimum=1)

    start = time.monotonic()
    deadline = start + deadline_s
    stdin_pipe = subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=stdin_pipe,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise MediaToolError(f"failed to start media command {argv[0]!r}: {exc}") from exc

    stdout_slot: list = []
    stderr_slot: list = []
    stdout_overflow = threading.Event()
    t_out = threading.Thread(
        target=_drain_stream_bounded,
        args=(proc.stdout, stdout_cap),
        kwargs={"abort_event": stdout_overflow, "result_slot": stdout_slot},
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream_bounded,
        args=(proc.stderr, stderr_cap),
        kwargs={"abort_event": None, "result_slot": stderr_slot},
        daemon=True,
    )
    t_out.start()
    t_err.start()

    stdin_err: list[BaseException] = []

    def _feed_stdin() -> None:
        assert proc.stdin is not None
        try:
            if stdin_bytes:
                proc.stdin.write(stdin_bytes)
        except OSError as exc:
            stdin_err.append(exc)
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    t_in: threading.Thread | None = None
    if stdin_bytes is not None:
        t_in = threading.Thread(target=_feed_stdin, daemon=True)
        t_in.start()

    timed_out = False
    try:
        while proc.poll() is None:
            if stdout_overflow.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                proc.wait(timeout=min(0.05, remaining))
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        if t_in is not None:
            t_in.join(timeout=2.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    elapsed = time.monotonic() - start
    out_bytes = stdout_slot[0] if len(stdout_slot) >= 1 else b""
    out_trunc = bool(stdout_slot[1]) if len(stdout_slot) >= 2 else False
    err_bytes = stderr_slot[0] if len(stderr_slot) >= 1 else b""
    err_trunc = bool(stderr_slot[1]) if len(stderr_slot) >= 2 else False

    if timed_out:
        raise MediaToolError(
            f"media command {argv[0]!r} timed out after {deadline_s:.2f}s"
        )
    if stdout_overflow.is_set() or out_trunc:
        raise MediaToolError(
            f"media command {argv[0]!r} exceeded stdout limit ({stdout_cap} bytes)"
        )

    rc = proc.returncode if proc.returncode is not None else -1
    if rc < 0:
        raise MediaToolError(
            f"media command {argv[0]!r} terminated by signal {-rc}"
        )

    result = MediaCommandResult(
        returncode=rc,
        stdout=out_bytes,
        stderr=err_bytes,
        stdout_truncated=out_trunc,
        stderr_truncated=err_trunc,
        elapsed_s=elapsed,
    )
    if check and rc != 0:
        if media_input_was_rejected(err_bytes):
            raise UnreadableVideo(
                f"media command {argv[0]!r} rejected input (exit {rc})"
            )
        raise MediaToolError(
            f"media command {argv[0]!r} failed with exit code {rc}"
        )
    return result


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write ``data`` to a unique sibling temp file and atomically replace ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(str(tmp_path), str(target))
        return target
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# P0.2: Pure-Python H.264 Annex B NAL / slice-header inspection & clean GOPs
# ---------------------------------------------------------------------------

_CANONICAL_AUD = b"\x00\x00\x00\x01\x09\xf0"


def _find_start_codes(data: bytes) -> list[tuple[int, int]]:
    """Return ``[(start_offset, payload_offset), ...]`` for all Annex B start codes."""
    n = len(data)
    found: list[tuple[int, int]] = []
    i = 0
    while i < n - 2:
        pos = data.find(b"\x00\x00", i)
        if pos < 0 or pos >= n - 2:
            break
        if data[pos + 2] == 1:
            if pos > 0 and data[pos - 1] == 0:
                # Prefer 4-byte start code if not overlapping previous payload start.
                if not found or pos - 1 >= found[-1][1]:
                    found.append((pos - 1, pos + 3))
                else:
                    found.append((pos, pos + 3))
            else:
                found.append((pos, pos + 3))
            i = pos + 3
        elif pos + 3 < n and data[pos + 2] == 0 and data[pos + 3] == 1:
            found.append((pos, pos + 4))
            i = pos + 4
        else:
            i = pos + 1
    return found


def split_annex_b_nals(data: bytes) -> list[bytes]:
    """Split an Annex B byte buffer into raw NAL units (without start codes)."""
    if not data:
        return []
    codes = _find_start_codes(data)
    if not codes:
        return []
    nals: list[bytes] = []
    for idx, (_start, payload_start) in enumerate(codes):
        payload_end = codes[idx + 1][0] if idx + 1 < len(codes) else len(data)
        if payload_end > payload_start:
            nals.append(data[payload_start:payload_end])
    return nals


def _strip_emulation_prevention_bytes(raw: bytes, limit: int = 32) -> bytes:
    """Remove H.264 emulation-prevention bytes (0x00 0x00 0x03 -> 0x00 0x00)."""
    out = bytearray()
    zeros = 0
    for b in raw:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        if len(out) >= limit:
            break
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


class _BitReader:
    """Minimal MSB-first bit reader supporting unsigned Exp-Golomb ``ue(v)``."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._bit_pos = 0
        self._total_bits = len(data) * 8

    def read_bit(self) -> int | None:
        if self._bit_pos >= self._total_bits:
            return None
        byte = self._data[self._bit_pos >> 3]
        shift = 7 - (self._bit_pos & 7)
        self._bit_pos += 1
        return (byte >> shift) & 1

    def read_bits(self, count: int) -> int | None:
        val = 0
        for _ in range(count):
            bit = self.read_bit()
            if bit is None:
                return None
            val = (val << 1) | bit
        return val

    def read_ue(self) -> int | None:
        leading_zeros = 0
        while True:
            bit = self.read_bit()
            if bit is None:
                return None
            if bit == 1:
                break
            leading_zeros += 1
            if leading_zeros > 31:
                return None
        if leading_zeros == 0:
            return 0
        suffix = self.read_bits(leading_zeros)
        if suffix is None:
            return None
        return ((1 << leading_zeros) - 1) + suffix


def _parse_slice_type_mod5(nal: bytes) -> int | None:
    """Parse ``slice_type % 5`` from a VCL slice NAL (0=P, 1=B, 2=I, 3=SP, 4=SI)."""
    if len(nal) < 2:
        return None
    nal_type = nal[0] & 0x1F
    if nal_type not in (1, 2, 5, 19):
        return None
    rbsp = _strip_emulation_prevention_bytes(nal[1:24], limit=16)
    reader = _BitReader(rbsp)
    if reader.read_ue() is None:  # first_mb_in_slice
        return None
    st = reader.read_ue()
    if st is None or st > 9:
        return None
    return st % 5


@dataclass(frozen=True)
class H264AccessUnitInfo:
    """Parsed structural summary of one H.264 Annex B access unit."""

    nal_types: tuple[int, ...]
    starts_with_aud: bool
    has_sps: bool
    has_pps: bool
    has_parameter_sets: bool
    is_idr: bool
    has_b_slice: bool
    slice_types: tuple[int, ...]
    aud_count: int


def inspect_h264_access_unit(payload: bytes) -> H264AccessUnitInfo:
    """Inspect an H.264 Annex B payload for AUD, IDR, SPS/PPS, and B-pictures."""
    nals = split_annex_b_nals(payload)
    nal_types = tuple(n[0] & 0x1F for n in nals if n)
    starts_with_aud = bool(nal_types) and nal_types[0] == 9
    has_sps = 7 in nal_types
    has_pps = 8 in nal_types
    is_idr = 5 in nal_types
    aud_count = sum(1 for t in nal_types if t == 9)
    slice_types: list[int] = []
    for n in nals:
        st = _parse_slice_type_mod5(n)
        if st is not None:
            slice_types.append(st)
    return H264AccessUnitInfo(
        nal_types=nal_types,
        starts_with_aud=starts_with_aud,
        has_sps=has_sps,
        has_pps=has_pps,
        has_parameter_sets=has_sps and has_pps,
        is_idr=is_idr,
        has_b_slice=1 in slice_types,
        slice_types=tuple(slice_types),
        aud_count=aud_count,
    )


def ensure_aud_prefix(payload: bytes) -> bytes:
    """Ensure ``payload`` starts with an H.264 Access Unit Delimiter NAL."""
    info = inspect_h264_access_unit(payload)
    if info.starts_with_aud:
        return payload
    return _CANONICAL_AUD + payload


def split_h264_access_units(stream: bytes) -> list[bytes]:
    """Split an AUD-delimited Annex B H.264 byte stream into individual access units."""
    codes = _find_start_codes(stream)
    if not codes:
        raise UnreadableVideo("empty or non-Annex-B H.264 stream")
    aud_starts: list[int] = []
    for start, payload_start in codes:
        if payload_start < len(stream) and (stream[payload_start] & 0x1F) == 9:
            aud_starts.append(start)
    if not aud_starts or aud_starts[0] != codes[0][0]:
        raise UnsupportedVideo("H.264 stream is not AUD-delimited from the first NAL")
    units: list[bytes] = []
    for idx, start in enumerate(aud_starts):
        end = aud_starts[idx + 1] if idx + 1 < len(aud_starts) else len(stream)
        units.append(stream[start:end])
    return units


def cleanly_decoded_frame_indices(
    frame_count: int,
    keyframe_indices: Iterable[int],
    decoded_indices: Iterable[int],
) -> set[int]:
    """Return the subset of frame indices with an unbroken reference chain from a keyframe.

    A frame ``i`` is cleanly decoded iff:
    1. ``i`` itself was decoded,
    2. there is a keyframe ``k <= i``, and
    3. every frame ``j`` with ``k <= j <= i`` was also decoded.

    Frames before the first keyframe (mid-GOP prefix) and frames after any
    dropped/corrupt reference frame within the same GOP are excluded until the
    next clean keyframe resets the reference chain.
    """
    total = require_int_in_range(frame_count, "frame_count", minimum=0)
    keyframes = {i for i in keyframe_indices if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < total}
    decoded = {i for i in decoded_indices if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < total}

    clean: set[int] = set()
    chain_clean = False
    for idx in range(total):
        if idx in keyframes:
            chain_clean = idx in decoded
        elif idx not in decoded:
            chain_clean = False
        if chain_clean and idx in decoded:
            clean.add(idx)
    return clean


# ---------------------------------------------------------------------------
# Black-frame / dead-camera pre-check (shared by extraction & VLM boundary)
# ---------------------------------------------------------------------------

def measure_frame_luma_black(
    frame,
    *,
    luma_threshold: int = BLACK_LUMA_THRESHOLD,
    rgb: bool = False,
) -> float:
    """Return fraction in [0.0, 1.0] of pixels whose BT.601 luma <= ``luma_threshold``."""
    import numpy as np

    arr = np.asarray(frame)
    if arr.size == 0:
        return 1.0
    if arr.ndim == 2:
        luma = arr.astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        c0 = arr[:, :, 0].astype(np.float32, copy=False)
        c1 = arr[:, :, 1].astype(np.float32, copy=False)
        c2 = arr[:, :, 2].astype(np.float32, copy=False)
        if rgb:
            luma = 0.299 * c0 + 0.587 * c1 + 0.114 * c2
        else:
            # OpenCV BGR default
            luma = 0.114 * c0 + 0.587 * c1 + 0.299 * c2
    else:
        raise ValueError(f"unsupported frame shape for luma calculation: {arr.shape!r}")
    thresh = require_int_in_range(luma_threshold, "luma_threshold", minimum=0, maximum=255)
    return float(np.mean(luma <= float(thresh)))


def is_black_frame(
    frame,
    *,
    luma_threshold: int = BLACK_LUMA_THRESHOLD,
    share_threshold: float = DEFAULT_BLACK_SHARE_THRESHOLD,
    rgb: bool = False,
) -> bool:
    """Return True if at least ``share_threshold`` of frame pixels are black."""
    share = measure_frame_luma_black(frame, luma_threshold=luma_threshold, rgb=rgb)
    return share >= float(share_threshold)


def check_encoded_image_black(
    image_bytes: bytes,
    *,
    luma_threshold: int = BLACK_LUMA_THRESHOLD,
    share_threshold: float = DEFAULT_BLACK_SHARE_THRESHOLD,
    max_pixels: int = DEFAULT_MAXIMUM_FRAME_PIXELS,
) -> tuple[bool, float]:
    """Decode JPEG/PNG/WebP bytes with pixel-budget guard and return ``(is_black, share)``."""
    import cv2
    import numpy as np

    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    if buf.size == 0:
        return True, 1.0
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        raise UnreadableVideo("could not decode encoded image bytes")
    h, w = int(frame.shape[0]), int(frame.shape[1])
    validate_frame_dimensions(w, h, max_pixels=max_pixels)
    share = measure_frame_luma_black(frame, luma_threshold=luma_threshold, rgb=False)
    return share >= float(share_threshold), share
