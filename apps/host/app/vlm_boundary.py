"""Leak-proof VLM/LLM wire boundary, strict JSON parsing, and black-frame pre-checks.

Implements P0.3 from the hflow lessons roadmap:
- Bounded response reads (prevents runaway upstream payloads or gzip bombs).
- Strict JSON decoding rejecting duplicate object keys, NaN/Infinity,
  overflowing floats, and excessive nesting depth, without leaking raw model
  payloads in exception messages.
- Magic-byte image sniffing with a 10 MiB per-frame cap.
- Retryable HTTP status classification ({429, 502, 503, 504}) with clamped
  Retry-After parsing (capped at 120s).
- Pre-flight black-frame detection on base64 image frames before spending VLM
  tokens on dead/covered cameras.
"""
from __future__ import annotations

import base64
import email.utils
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from field_guards import require_int_in_range
from media_safety import (
    BLACK_LUMA_THRESHOLD,
    DEFAULT_BLACK_SHARE_THRESHOLD,
    UnreadableVideo,
    UnsupportedVideo,
    check_encoded_image_black,
)


DEFAULT_STRUCTURED_RESPONSE_CAP = 64 * 1024       # 64 KiB for structured VLM verdicts
DEFAULT_CHAT_RESPONSE_CAP = 512 * 1024            # 512 KiB for full chat/reasoning turns
MAX_IMAGE_BYTES = 10 * 1024 * 1024                # 10 MiB per encoded image frame
RETRYABLE_HTTP_STATUSES = frozenset({429, 502, 503, 504})
MAX_RETRY_AFTER_S = 120.0

SAFE_UPSTREAM_HEADERS = {
    "Accept-Encoding": "identity",
}


class VlmBoundaryError(ValueError):
    """Strict boundary rejection without leaking raw upstream payloads."""


@dataclass(frozen=True)
class ParsedVlmOutcome:
    """Validated structured JSON response from a VLM/LLM completion."""

    payload: dict[str, Any]
    model: str
    finish_reason: str
    usage: dict[str, int] = field(default_factory=dict)
    raw_text: str = field(default="", repr=False)


@dataclass(frozen=True)
class UnparsedVlmOutcome:
    """Explicit failure to obtain a valid structured outcome (refusal, truncation, bad JSON)."""

    reason: str
    finish_reason: str = ""
    refusal: str = ""
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SkippedBlackFrameOutcome:
    """Short-circuit outcome when a camera frame is all-black before calling a VLM."""

    reason: str = "black_frame"
    black_share: float = 1.0
    frame_index: int = 0


def require_bounded_bytes(
    data: bytes | str,
    *,
    max_bytes: int = DEFAULT_STRUCTURED_RESPONSE_CAP,
    label: str = "response",
) -> bytes:
    """Ensure ``data`` fits within ``max_bytes`` without echoing its contents on error."""
    cap = require_int_in_range(max_bytes, "max_bytes", minimum=1)
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    if len(raw) > cap:
        raise VlmBoundaryError(
            f"VLM {label} size ({len(raw)} bytes) exceeds maximum allowed ({cap} bytes)"
        )
    return raw


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise VlmBoundaryError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_non_finite_constant(token: str) -> Any:
    raise VlmBoundaryError(f"non-finite JSON constant {token!r} is not permitted")


def _strict_parse_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise VlmBoundaryError("JSON float literal overflows finite float range")
    return val


def strict_json_loads(
    raw: str | bytes,
    *,
    max_bytes: int | None = DEFAULT_STRUCTURED_RESPONSE_CAP,
) -> Any:
    """Parse JSON strictly: bounded size, no duplicate keys, no NaN/Infinity/overflow.

    Syntax errors propagate as ``json.JSONDecodeError`` so callers can distinguish
    malformed JSON from structural boundary rejections (:class:`VlmBoundaryError`).
    """
    if max_bytes is not None:
        raw_bytes = require_bounded_bytes(raw, max_bytes=max_bytes, label="JSON payload")
        text = raw_bytes.decode("utf-8")
    else:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
            parse_float=_strict_parse_float,
        )
    except RecursionError as exc:
        raise VlmBoundaryError("JSON nesting depth exceeded") from exc


def sniff_image_mime(data: bytes, *, max_bytes: int = MAX_IMAGE_BYTES) -> str:
    """Sniff JPEG/PNG/WebP MIME type from magic bytes and enforce size cap."""
    cap = require_int_in_range(max_bytes, "max_bytes", minimum=1)
    if not data:
        raise VlmBoundaryError("image payload is empty")
    if len(data) > cap:
        raise VlmBoundaryError(
            f"image payload ({len(data)} bytes) exceeds maximum allowed ({cap} bytes)"
        )
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise VlmBoundaryError("unsupported or unrecognized image magic bytes")


def parse_retry_after(
    header_value: str | None,
    *,
    max_seconds: float = MAX_RETRY_AFTER_S,
    now: float | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (delta-seconds or HTTP-date), clamped to [0, max_seconds]."""
    if not header_value or not isinstance(header_value, str):
        return None
    text = header_value.strip()
    if not text:
        return None
    try:
        secs = float(text)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if dt is None:
            return None
        now_ts = time.time() if now is None else float(now)
        secs = dt.timestamp() - now_ts
    if not math.isfinite(secs):
        return None
    return max(0.0, min(float(max_seconds), secs))


def compute_retry_delay(
    attempt: int,
    *,
    retry_after_header: str | None = None,
    base_delays: Sequence[float] = (0.6, 1.2, 2.4),
    max_seconds: float = MAX_RETRY_AFTER_S,
) -> float:
    """Return bounded retry delay honoring ``Retry-After`` when present."""
    parsed = parse_retry_after(retry_after_header, max_seconds=max_seconds)
    if parsed is not None:
        return parsed
    idx = min(max(0, int(attempt)), max(0, len(base_delays) - 1))
    fallback = float(base_delays[idx]) if base_delays else 1.0
    return max(0.0, min(float(max_seconds), fallback))


def extract_usage_tokens(raw_usage: Any) -> dict[str, int]:
    """Extract non-negative integer token counts, rejecting bools and invalid values."""
    if not isinstance(raw_usage, dict):
        return {}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = raw_usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            out[key] = val
    return out


def validate_chat_completion(
    data: Any,
    *,
    require_single_choice: bool = True,
) -> dict[str, Any]:
    """Validate the top-level OpenAI-compatible chat completion envelope."""
    if not isinstance(data, dict):
        raise VlmBoundaryError("chat completion response must be a JSON object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise VlmBoundaryError("chat completion response has no choices")
    if require_single_choice and len(choices) != 1:
        raise VlmBoundaryError(
            f"chat completion response expected 1 choice, got {len(choices)}"
        )
    if not isinstance(choices[0], dict):
        raise VlmBoundaryError("chat completion choice[0] must be an object")
    return data


def _strip_single_json_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            first = lines[0].strip().lower()
            if first in ("```", "```json"):
                return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_structured_vlm_reply(
    raw_response: str | bytes,
    *,
    max_bytes: int = DEFAULT_STRUCTURED_RESPONSE_CAP,
) -> ParsedVlmOutcome | UnparsedVlmOutcome:
    """Parse an OpenAI-compatible VLM response whose content must be a strict JSON object."""
    try:
        envelope = strict_json_loads(raw_response, max_bytes=max_bytes)
        validate_chat_completion(envelope, require_single_choice=True)
    except (json.JSONDecodeError, VlmBoundaryError) as exc:
        return UnparsedVlmOutcome(reason=f"envelope_invalid: {exc}")

    choice = envelope["choices"][0]
    finish_reason = str(choice.get("finish_reason") or "")
    usage = extract_usage_tokens(envelope.get("usage"))
    message = choice.get("message")
    if not isinstance(message, dict):
        return UnparsedVlmOutcome(
            reason="missing_message",
            finish_reason=finish_reason,
            usage=usage,
        )
    refusal = str(message.get("refusal") or "").strip()
    if refusal:
        return UnparsedVlmOutcome(
            reason="model_refusal",
            finish_reason=finish_reason,
            refusal=refusal[:200],
            usage=usage,
        )
    if finish_reason == "length":
        return UnparsedVlmOutcome(
            reason="truncated_length",
            finish_reason=finish_reason,
            usage=usage,
        )
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return UnparsedVlmOutcome(
            reason="empty_content",
            finish_reason=finish_reason,
            usage=usage,
        )
    candidate = _strip_single_json_fence(content)
    try:
        parsed = strict_json_loads(candidate, max_bytes=max_bytes)
    except (json.JSONDecodeError, VlmBoundaryError) as exc:
        return UnparsedVlmOutcome(
            reason=f"content_json_invalid: {exc}",
            finish_reason=finish_reason,
            usage=usage,
        )
    if not isinstance(parsed, dict):
        return UnparsedVlmOutcome(
            reason="content_not_object",
            finish_reason=finish_reason,
            usage=usage,
        )
    return ParsedVlmOutcome(
        payload=parsed,
        model=str(envelope.get("model") or ""),
        finish_reason=finish_reason,
        usage=usage,
        raw_text=candidate,
    )


def _decode_data_url_image(url: str) -> bytes | None:
    if not isinstance(url, str) or not url.startswith("data:image/"):
        return None
    comma = url.find(",")
    if comma < 0:
        return None
    header = url[:comma].lower()
    if ";base64" not in header:
        return None
    b64_payload = url[comma + 1:]
    # Quick bound before decoding (base64 expands 4/3).
    if len(b64_payload) > (MAX_IMAGE_BYTES * 4 // 3) + 64:
        raise VlmBoundaryError("base64 image data URL exceeds maximum image size")
    try:
        return base64.b64decode(b64_payload, validate=True)
    except (ValueError, TypeError) as exc:
        raise VlmBoundaryError("invalid base64 image data URL") from exc


def inspect_messages_for_black_frames(
    messages: Sequence[dict[str, Any]],
    *,
    luma_threshold: int = BLACK_LUMA_THRESHOLD,
    share_threshold: float = DEFAULT_BLACK_SHARE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Inspect embedded image data URLs in OpenAI-style messages for black/corrupt frames.

    Returns a list of findings (empty when all embedded images are valid and non-black).
    """
    findings: list[dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages or ()):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            img_obj = part.get("image_url")
            url = img_obj.get("url") if isinstance(img_obj, dict) else None
            if not isinstance(url, str) or not url.startswith("data:image/"):
                continue
            try:
                raw = _decode_data_url_image(url)
                if raw is None:
                    continue
                mime = sniff_image_mime(raw)
                is_black, share = check_encoded_image_black(
                    raw,
                    luma_threshold=luma_threshold,
                    share_threshold=share_threshold,
                )
                if is_black:
                    findings.append({
                        "message_index": msg_idx,
                        "part_index": part_idx,
                        "issue": "black_frame",
                        "mime": mime,
                        "black_share": round(share, 4),
                    })
            except (VlmBoundaryError, UnreadableVideo, UnsupportedVideo) as exc:
                findings.append({
                    "message_index": msg_idx,
                    "part_index": part_idx,
                    "issue": "invalid_image",
                    "error": str(exc),
                })
    return findings


async def read_bounded_aiohttp_text(
    response,
    *,
    max_bytes: int = DEFAULT_CHAT_RESPONSE_CAP,
) -> str:
    """Read an aiohttp response body incrementally with a hard byte cap."""
    cap = require_int_in_range(max_bytes, "max_bytes", minimum=1)
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(16384):
        total += len(chunk)
        if total > cap:
            raise VlmBoundaryError(
                f"upstream response exceeded maximum allowed size ({cap} bytes)"
            )
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")
