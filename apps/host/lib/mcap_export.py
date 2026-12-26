#!/usr/bin/env python3
"""Canonical MCAP v0 episode exporter, Foxglove/Rerun protobuf video codec, and ``doctor`` CLI.

Implements P1.2 from the hflow lessons roadmap with zero external dependencies
(pure Python standard library + ``field_guards`` + ``media_safety``):

- Spec-conforming MCAP v0 writer and reader (Magic, Header, Chunk with IEEE
  CRC32, MessageIndex, DataEnd, Schema, Channel, Statistics, ChunkIndex,
  Attachment/AttachmentIndex, Metadata/MetadataIndex, SummaryOffset, Footer
  with Summary CRC32).
- Read-pattern topic-group chunking: ``cameras``, ``state``, and ``bulk``
  (mean message size > 16 KiB) are never mixed inside a chunk.
- Native ``foxglove.CompressedVideo`` protobuf schema descriptor + encoder/
  decoder for H.264 Annex B camera streams.
- Neutral ``episode/v1`` and ``provenance/v1`` Metadata records (no vendor
  prefix, no tool version in Header ``library``) plus URDF/calibration
  Attachments.
- ``doctor`` conformance validator with stable kebab-case finding codes,
  3-per-code detail capping + suppression counts, and 4-value CLI exit codes
  (0=clean, 1=findings, 2=usage/path error, 3=internal error).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from field_guards import require_int_in_range, require_non_empty_str, require_positive_float
from media_safety import atomic_write_bytes, inspect_h264_access_unit


MCAP_MAGIC = b"\x89MCAP0\r\n"
HEADER_LIBRARY = "rebot-export"  # Deliberately unversioned for deterministic diffs.

# MCAP v0 opcodes
OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_CHUNK = 0x06
OP_MESSAGE_INDEX = 0x07
OP_CHUNK_INDEX = 0x08
OP_ATTACHMENT = 0x09
OP_ATTACHMENT_INDEX = 0x0A
OP_STATISTICS = 0x0B
OP_METADATA = 0x0C
OP_METADATA_INDEX = 0x0D
OP_SUMMARY_OFFSET = 0x0E
OP_DATA_END = 0x0F

GROUP_CAMERAS = "cameras"
GROUP_STATE = "state"
GROUP_BULK = "bulk"

BULK_MESSAGE_MEAN_BYTES = 16_384
MIN_CHUNK_BYTES = 800 * 1024
MAX_CHUNK_BYTES = 8 * 1024 * 1024

CAMERA_SCHEMA_NAMES = frozenset({
    "foxglove.CompressedVideo",
    "foxglove.CompressedImage",
    "foxglove.RawImage",
    "sensor_msgs/msg/CompressedImage",
    "sensor_msgs/msg/Image",
})

FOXGLOVE_COMPRESSED_VIDEO_SCHEMA = "foxglove.CompressedVideo"

PIPELINE_CONVENTION_VERSION = hashlib.sha256(
    b"rebot-mcap-v1:groups=cameras,state,bulk:bulk=16384:video=foxglove.CompressedVideo"
).hexdigest()[:16]

MAX_DETAILS_PER_CODE = 3

EXIT_CLEAN = 0
EXIT_FINDINGS = 1
EXIT_USAGE_ERROR = 2
EXIT_INTERNAL_ERROR = 3


# ---------------------------------------------------------------------------
# Minimal Protobuf wire helpers (for foxglove.CompressedVideo & FileDescriptorSet)
# ---------------------------------------------------------------------------

def _pb_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    result = 0
    n = len(buf)
    while pos < n:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 63:
            raise ValueError("protobuf varint overflow")
    raise ValueError("truncated protobuf varint")


def _pb_field_varint(field_num: int, value: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(value)


def _pb_field_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_field_str(field_num: int, text: str) -> bytes:
    return _pb_field_bytes(field_num, text.encode("utf-8"))


def _build_field_desc(
    name: str,
    number: int,
    label: int,
    pb_type: int,
    *,
    type_name: str = "",
    json_name: str = "",
) -> bytes:
    parts = [
        _pb_field_str(1, name),
        _pb_field_varint(3, number),
        _pb_field_varint(4, label),   # 1=OPTIONAL
        _pb_field_varint(5, pb_type), # 3=INT64, 5=INT32, 9=STRING, 11=MESSAGE, 12=BYTES
    ]
    if type_name:
        parts.append(_pb_field_str(6, type_name))
    if json_name:
        parts.append(_pb_field_str(10, json_name))
    return b"".join(parts)


def build_compressed_video_descriptor_set() -> bytes:
    """Build a valid protobuf ``FileDescriptorSet`` for ``foxglove.CompressedVideo``."""
    # google/protobuf/timestamp.proto
    ts_msg = b"".join([
        _pb_field_str(1, "Timestamp"),
        _pb_field_bytes(2, _build_field_desc("seconds", 1, 1, 3, json_name="seconds")),
        _pb_field_bytes(2, _build_field_desc("nanos", 2, 1, 5, json_name="nanos")),
    ])
    ts_file = b"".join([
        _pb_field_str(1, "google/protobuf/timestamp.proto"),
        _pb_field_str(2, "google.protobuf"),
        _pb_field_bytes(4, ts_msg),
        _pb_field_str(12, "proto3"),
    ])
    # foxglove/CompressedVideo.proto
    cv_msg = b"".join([
        _pb_field_str(1, "CompressedVideo"),
        _pb_field_bytes(
            2,
            _build_field_desc(
                "timestamp", 1, 1, 11,
                type_name=".google.protobuf.Timestamp",
                json_name="timestamp",
            ),
        ),
        _pb_field_bytes(2, _build_field_desc("frame_id", 2, 1, 9, json_name="frameId")),
        _pb_field_bytes(2, _build_field_desc("data", 3, 1, 12, json_name="data")),
        _pb_field_bytes(2, _build_field_desc("format", 4, 1, 9, json_name="format")),
    ])
    cv_file = b"".join([
        _pb_field_str(1, "foxglove/CompressedVideo.proto"),
        _pb_field_str(2, "foxglove"),
        _pb_field_str(3, "google/protobuf/timestamp.proto"),
        _pb_field_bytes(4, cv_msg),
        _pb_field_str(12, "proto3"),
    ])
    return _pb_field_bytes(1, ts_file) + _pb_field_bytes(1, cv_file)


COMPRESSED_VIDEO_DESCRIPTOR_SET = build_compressed_video_descriptor_set()


def encode_compressed_video(
    *,
    timestamp_ns: int,
    frame_id: str,
    data: bytes,
    fmt: str = "h264",
) -> bytes:
    """Encode a ``foxglove.CompressedVideo`` protobuf message."""
    ts_ns = require_int_in_range(timestamp_ns, "timestamp_ns", minimum=0)
    seconds = ts_ns // 1_000_000_000
    nanos = ts_ns % 1_000_000_000
    ts_parts: list[bytes] = []
    if seconds:
        ts_parts.append(_pb_field_varint(1, seconds))
    if nanos:
        ts_parts.append(_pb_field_varint(2, nanos))
    parts = [_pb_field_bytes(1, b"".join(ts_parts))]
    if frame_id:
        parts.append(_pb_field_str(2, frame_id))
    if data:
        parts.append(_pb_field_bytes(3, data))
    if fmt:
        parts.append(_pb_field_str(4, fmt))
    return b"".join(parts)


def decode_compressed_video(payload: bytes) -> dict[str, Any]:
    """Decode a ``foxglove.CompressedVideo`` protobuf message."""
    pos = 0
    n = len(payload)
    timestamp_ns = 0
    frame_id = ""
    data = b""
    fmt = ""
    while pos < n:
        tag, pos = _pb_read_varint(payload, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            _val, pos = _pb_read_varint(payload, pos)
        elif wire_type == 2:
            length, pos = _pb_read_varint(payload, pos)
            if pos + length > n:
                raise ValueError("truncated protobuf length-delimited field")
            chunk = payload[pos:pos + length]
            pos += length
            if field_num == 1:
                tpos = 0
                secs = 0
                nanos = 0
                while tpos < len(chunk):
                    ttag, tpos = _pb_read_varint(chunk, tpos)
                    tfn = ttag >> 3
                    twt = ttag & 0x07
                    if twt == 0:
                        tval, tpos = _pb_read_varint(chunk, tpos)
                        if tfn == 1:
                            secs = tval
                        elif tfn == 2:
                            nanos = tval
                    else:
                        raise ValueError(f"unexpected wire type {twt} in Timestamp")
                timestamp_ns = secs * 1_000_000_000 + nanos
            elif field_num == 2:
                frame_id = chunk.decode("utf-8", errors="replace")
            elif field_num == 3:
                data = chunk
            elif field_num == 4:
                fmt = chunk.decode("utf-8", errors="replace")
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
    return {
        "timestamp_ns": timestamp_ns,
        "frame_id": frame_id,
        "data": data,
        "format": fmt,
    }


# ---------------------------------------------------------------------------
# MCAP binary encoding/decoding primitives
# ---------------------------------------------------------------------------

def _pack_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _pack_bytes(value: bytes) -> bytes:
    return struct.pack("<I", len(value)) + value


def _pack_str_map(mapping: Mapping[str, str]) -> bytes:
    inner = b"".join(_pack_str(str(k)) + _pack_str(str(v)) for k, v in mapping.items())
    return struct.pack("<I", len(inner)) + inner


def _pack_record(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def _unpack_str(buf: bytes, pos: int) -> tuple[str, int]:
    if pos + 4 > len(buf):
        raise ValueError("truncated MCAP string length")
    (length,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    if pos + length > len(buf):
        raise ValueError("truncated MCAP string payload")
    return buf[pos:pos + length].decode("utf-8"), pos + length


def _unpack_bytes(buf: bytes, pos: int) -> tuple[bytes, int]:
    if pos + 4 > len(buf):
        raise ValueError("truncated MCAP bytes length")
    (length,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    if pos + length > len(buf):
        raise ValueError("truncated MCAP bytes payload")
    return buf[pos:pos + length], pos + length


def _unpack_str_map(buf: bytes, pos: int) -> tuple[dict[str, str], int]:
    if pos + 4 > len(buf):
        raise ValueError("truncated MCAP map length")
    (byte_len,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    end = pos + byte_len
    if end > len(buf):
        raise ValueError("truncated MCAP map payload")
    out: dict[str, str] = {}
    while pos < end:
        k, pos = _unpack_str(buf, pos)
        v, pos = _unpack_str(buf, pos)
        out[k] = v
    if pos != end:
        raise ValueError("misaligned MCAP map payload")
    return out, end


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Topic-group classification & derived chunk sizing
# ---------------------------------------------------------------------------

def classify_topic_group(schema_name: str, mean_message_bytes: float) -> str:
    """Assign a topic to ``cameras``, ``bulk`` (>16 KiB/msg), or ``state``."""
    if schema_name in CAMERA_SCHEMA_NAMES:
        return GROUP_CAMERAS
    if float(mean_message_bytes) > float(BULK_MESSAGE_MEAN_BYTES):
        return GROUP_BULK
    return GROUP_STATE


def derive_chunk_size(bytes_per_second: float, *, window_s: float = 2.0) -> int:
    """Closed-form chunk size clamped to ``[800 KiB, 8 MiB]``."""
    if bytes_per_second <= 0:
        return MIN_CHUNK_BYTES
    target = int(round(float(bytes_per_second) * float(window_s)))
    return max(MIN_CHUNK_BYTES, min(MAX_CHUNK_BYTES, target))


# ---------------------------------------------------------------------------
# Canonical MCAP Episode Exporter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TopicMessage:
    topic: str
    log_time_ns: int
    data: bytes
    publish_time_ns: int | None = None
    sequence: int = 0


@dataclass(frozen=True)
class TopicSpec:
    topic: str
    schema_name: str
    schema_encoding: str
    schema_data: bytes
    message_encoding: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeAttachment:
    name: str
    media_type: str
    data: bytes
    log_time_ns: int = 0
    create_time_ns: int = 0


def _build_chunk_and_indexes(
    *,
    messages: Sequence[tuple[int, int, int, int, bytes]],
    chunk_start_offset: int,
    schemas_by_id: Mapping[int, bytes],
    channels_by_id: Mapping[int, bytes],
    emitted_schemas: set[int],
    emitted_channels: set[int],
) -> tuple[bytes, dict[str, Any]]:
    """Build one uncompressed Chunk + its MessageIndex records, returning bytes and ChunkIndex info."""
    chunk_records = bytearray()
    msg_index_by_channel: dict[int, list[tuple[int, int]]] = defaultdict(list)

    min_t: int | None = None
    max_t: int | None = None

    for ch_id, seq, log_t, pub_t, payload in messages:
        # Include schema/channel definitions inside the chunk if not yet seen inside this chunk?
        # MCAP allows Schema/Channel in Data (or inside Chunks) and MUST repeat them in Summary.
        if min_t is None or log_t < min_t:
            min_t = log_t
        if max_t is None or log_t > max_t:
            max_t = log_t
        offset_in_chunk = len(chunk_records)
        msg_body = struct.pack("<HIQQ", ch_id, seq, log_t, pub_t) + payload
        chunk_records.extend(_pack_record(OP_MESSAGE, msg_body))
        msg_index_by_channel[ch_id].append((log_t, offset_in_chunk))

    raw_records = bytes(chunk_records)
    uncompressed_size = len(raw_records)
    uncompressed_crc = _crc32(raw_records)
    t_start = min_t or 0
    t_end = max_t or 0

    chunk_body = (
        struct.pack("<QQQI", t_start, t_end, uncompressed_size, uncompressed_crc)
        + _pack_str("")  # uncompressed (universally readable with zero external codecs)
        + struct.pack("<Q", len(raw_records))
        + raw_records
    )
    chunk_record = _pack_record(OP_CHUNK, chunk_body)
    chunk_length = len(chunk_record)

    out = bytearray(chunk_record)
    msg_index_offsets: dict[int, int] = {}
    msg_index_start = chunk_start_offset + chunk_length
    cursor = msg_index_start
    for ch_id in sorted(msg_index_by_channel.keys()):
        msg_index_offsets[ch_id] = cursor
        entries = b"".join(struct.pack("<QQ", ts, off) for ts, off in msg_index_by_channel[ch_id])
        mi_body = struct.pack("<HI", ch_id, len(entries)) + entries
        mi_rec = _pack_record(OP_MESSAGE_INDEX, mi_body)
        out.extend(mi_rec)
        cursor += len(mi_rec)
    msg_index_length = cursor - msg_index_start

    return bytes(out), {
        "message_start_time": t_start,
        "message_end_time": t_end,
        "chunk_start_offset": chunk_start_offset,
        "chunk_length": chunk_length,
        "message_index_offsets": msg_index_offsets,
        "message_index_length": msg_index_length,
        "compression": "",
        "compressed_size": uncompressed_size,
        "uncompressed_size": uncompressed_size,
    }


def write_canonical_mcap(
    output_path: str | Path,
    *,
    episode_id: str,
    topics: Sequence[TopicSpec],
    messages: Sequence[TopicMessage],
    gop_seconds: float = 2.0,
    arm_id: str = "b601",
    source: str = "rebot-host",
    episode_metadata: Mapping[str, str] | None = None,
    attachments: Sequence[EpisodeAttachment] = (),
    chunk_size_override: int | None = None,
) -> dict[str, Any]:
    """Write a canonical, topic-group-chunked MCAP v0 file atomically.

    Guarantees:
    - Each topic has a single unique channel ID.
    - Topics are classified into ``cameras``, ``state``, or ``bulk`` (>16 KiB/msg).
    - Chunks never mix topic groups and are ordered monotonically in time per group.
    - Writes ``episode/v1`` and ``provenance/v1`` Metadata records, Attachments,
      DataEnd CRC, full Summary (Schemas, Channels, Statistics, ChunkIndexes,
      AttachmentIndexes, MetadataIndexes, SummaryOffsets), and Footer with
      Summary CRC32.
    - Atomically stages to a sibling ``.tmp`` file and replaces ``output_path``.
    """
    require_non_empty_str(episode_id, "episode_id")
    gop_s = require_positive_float(gop_seconds, "gop_seconds")

    # Deduplicate/validate topics
    spec_by_topic: dict[str, TopicSpec] = {}
    for spec in topics:
        require_non_empty_str(spec.topic, "TopicSpec.topic")
        if spec.topic in spec_by_topic:
            raise ValueError(f"duplicate topic specification for {spec.topic!r}")
        spec_by_topic[spec.topic] = spec

    # Validate & bucket messages per topic
    msgs_by_topic: dict[str, list[TopicMessage]] = defaultdict(list)
    for msg in messages:
        if msg.topic not in spec_by_topic:
            raise ValueError(f"message references undeclared topic {msg.topic!r}")
        require_int_in_range(msg.log_time_ns, "log_time_ns", minimum=0)
        msgs_by_topic[msg.topic].append(msg)

    # Sort each topic's messages by log_time_ns (preserving input order on equal timestamps)
    for t_name in msgs_by_topic:
        msgs_by_topic[t_name].sort(key=lambda m: m.log_time_ns)

    # Assign schema IDs and channel IDs
    schema_id_by_key: dict[tuple[str, str, bytes], int] = {}
    schema_records: list[tuple[int, bytes]] = []
    channel_id_by_topic: dict[str, int] = {}
    channel_records: list[tuple[int, bytes]] = []
    group_by_topic: dict[str, str] = {}

    for t_name in sorted(spec_by_topic.keys()):
        spec = spec_by_topic[t_name]
        s_key = (spec.schema_name, spec.schema_encoding, spec.schema_data)
        if s_key not in schema_id_by_key:
            sid = len(schema_id_by_key) + 1
            schema_id_by_key[s_key] = sid
            s_body = (
                struct.pack("<H", sid)
                + _pack_str(spec.schema_name)
                + _pack_str(spec.schema_encoding)
                + _pack_bytes(spec.schema_data)
            )
            schema_records.append((sid, _pack_record(OP_SCHEMA, s_body)))
        sid = schema_id_by_key[s_key]
        cid = len(channel_id_by_topic) + 1
        channel_id_by_topic[t_name] = cid
        c_body = (
            struct.pack("<HH", cid, sid)
            + _pack_str(spec.topic)
            + _pack_str(spec.message_encoding)
            + _pack_str_map(spec.metadata)
        )
        channel_records.append((cid, _pack_record(OP_CHANNEL, c_body)))

        t_msgs = msgs_by_topic.get(t_name, [])
        mean_bytes = (
            sum(len(m.data) for m in t_msgs) / len(t_msgs) if t_msgs else 0.0
        )
        group_by_topic[t_name] = classify_topic_group(spec.schema_name, mean_bytes)

    # Build data section
    buf = bytearray()
    buf.extend(MCAP_MAGIC)
    header_body = _pack_str("") + _pack_str(HEADER_LIBRARY)
    buf.extend(_pack_record(OP_HEADER, header_body))

    # Emit Schema and Channel records in data section
    schemas_by_id = dict(schema_records)
    channels_by_id = dict(channel_records)
    for _sid, rec in schema_records:
        buf.extend(rec)
    for _cid, rec in channel_records:
        buf.extend(rec)

    # Group messages by topic group (cameras, state, bulk) so chunks NEVER mix groups.
    msgs_by_group: dict[str, list[tuple[int, int, int, int, bytes]]] = defaultdict(list)
    channel_msg_counts: dict[int, int] = defaultdict(int)
    global_min_t: int | None = None
    global_max_t: int | None = None
    total_msg_count = 0

    for t_name in sorted(msgs_by_topic.keys()):
        cid = channel_id_by_topic[t_name]
        grp = group_by_topic[t_name]
        for idx, m in enumerate(msgs_by_topic[t_name]):
            pub_t = m.log_time_ns if m.publish_time_ns is None else m.publish_time_ns
            seq = m.sequence if m.sequence else idx
            msgs_by_group[grp].append((cid, seq, m.log_time_ns, pub_t, m.data))
            channel_msg_counts[cid] += 1
            total_msg_count += 1
            if global_min_t is None or m.log_time_ns < global_min_t:
                global_min_t = m.log_time_ns
            if global_max_t is None or m.log_time_ns > global_max_t:
                global_max_t = m.log_time_ns

    chunk_indexes: list[dict[str, Any]] = []
    emitted_schemas: set[int] = set(schemas_by_id.keys())
    emitted_channels: set[int] = set(channels_by_id.keys())

    for grp in (GROUP_CAMERAS, GROUP_STATE, GROUP_BULK):
        g_msgs = msgs_by_group.get(grp)
        if not g_msgs:
            continue
        g_msgs.sort(key=lambda item: item[2])  # time-major within group
        total_group_bytes = sum(len(item[4]) + 32 for item in g_msgs)
        span_ns = max(1, g_msgs[-1][2] - g_msgs[0][2])
        bps = total_group_bytes / (span_ns / 1e9)
        target_chunk_bytes = (
            require_int_in_range(chunk_size_override, "chunk_size_override", minimum=1)
            if chunk_size_override is not None
            else derive_chunk_size(bps, window_s=gop_s)
        )

        batch: list[tuple[int, int, int, int, bytes]] = []
        batch_bytes = 0
        for item in g_msgs:
            item_size = len(item[4]) + 32
            if batch and batch_bytes + item_size > target_chunk_bytes:
                chunk_bytes, cidx = _build_chunk_and_indexes(
                    messages=batch,
                    chunk_start_offset=len(buf),
                    schemas_by_id=schemas_by_id,
                    channels_by_id=channels_by_id,
                    emitted_schemas=emitted_schemas,
                    emitted_channels=emitted_channels,
                )
                buf.extend(chunk_bytes)
                chunk_indexes.append(cidx)
                batch = []
                batch_bytes = 0
            batch.append(item)
            batch_bytes += item_size
        if batch:
            chunk_bytes, cidx = _build_chunk_and_indexes(
                messages=batch,
                chunk_start_offset=len(buf),
                schemas_by_id=schemas_by_id,
                channels_by_id=channels_by_id,
                emitted_schemas=emitted_schemas,
                emitted_channels=emitted_channels,
            )
            buf.extend(chunk_bytes)
            chunk_indexes.append(cidx)

    # Attachments in data section
    attachment_indexes: list[dict[str, Any]] = []
    for att in attachments:
        require_non_empty_str(att.name, "EpisodeAttachment.name")
        require_non_empty_str(att.media_type, "EpisodeAttachment.media_type")
        att_offset = len(buf)
        att_pre_crc = (
            struct.pack("<QQ", att.log_time_ns, att.create_time_ns)
            + _pack_str(att.name)
            + _pack_str(att.media_type)
            + struct.pack("<Q", len(att.data))
            + att.data
        )
        att_crc = _crc32(att_pre_crc)
        att_rec = _pack_record(OP_ATTACHMENT, att_pre_crc + struct.pack("<I", att_crc))
        buf.extend(att_rec)
        attachment_indexes.append({
            "offset": att_offset,
            "length": len(att_rec),
            "log_time": att.log_time_ns,
            "create_time": att.create_time_ns,
            "data_size": len(att.data),
            "name": att.name,
            "media_type": att.media_type,
        })

    # Metadata records in data section (neutral /v1 keys)
    duration_ns = (
        (global_max_t - global_min_t)
        if (global_min_t is not None and global_max_t is not None)
        else 0
    )
    ep_meta: dict[str, str] = {
        "schema_version": "1",
        "episode_id": episode_id,
        "arm_id": str(arm_id),
        "source": str(source),
        "duration_ns": str(duration_ns),
    }
    if episode_metadata:
        for k, v in episode_metadata.items():
            ep_meta[str(k)] = str(v)

    prov_meta: dict[str, str] = {
        "schema_version": "1",
        "pipeline_version": PIPELINE_CONVENTION_VERSION,
        "gop_seconds": f"{gop_s:g}",
    }
    for t_name in sorted(group_by_topic.keys()):
        prov_meta[f"group/{t_name}"] = group_by_topic[t_name]

    metadata_indexes: list[dict[str, Any]] = []
    for meta_name, meta_dict in (("episode/v1", ep_meta), ("provenance/v1", prov_meta)):
        m_offset = len(buf)
        m_body = _pack_str(meta_name) + _pack_str_map(meta_dict)
        m_rec = _pack_record(OP_METADATA, m_body)
        buf.extend(m_rec)
        metadata_indexes.append({
            "offset": m_offset,
            "length": len(m_rec),
            "name": meta_name,
        })

    # DataEnd record with exact CRC32 over entire Data section up to DataEnd
    data_section_crc = _crc32(bytes(buf))
    buf.extend(_pack_record(OP_DATA_END, struct.pack("<I", data_section_crc)))

    # Summary section
    summary_start = len(buf)
    summary_offsets: list[tuple[int, int, int]] = []

    def _emit_summary_group(opcode: int, records: Sequence[bytes]) -> None:
        if not records:
            return
        g_start = len(buf)
        for rec in records:
            buf.extend(rec)
        summary_offsets.append((opcode, g_start, len(buf) - g_start))

    _emit_summary_group(OP_SCHEMA, [rec for _sid, rec in schema_records])
    _emit_summary_group(OP_CHANNEL, [rec for _cid, rec in channel_records])

    # Statistics record
    cmc_inner = b"".join(
        struct.pack("<HQ", cid, channel_msg_counts.get(cid, 0))
        for cid in sorted(channel_id_by_topic.values())
    )
    stats_body = (
        struct.pack(
            "<QHIIIIQQI",
            total_msg_count,
            len(schema_records),
            len(channel_records),
            len(attachment_indexes),
            len(metadata_indexes),
            len(chunk_indexes),
            global_min_t or 0,
            global_max_t or 0,
            len(cmc_inner),
        )
        + cmc_inner
    )
    _emit_summary_group(OP_STATISTICS, [_pack_record(OP_STATISTICS, stats_body)])

    # ChunkIndex records
    cidx_records: list[bytes] = []
    for cidx in chunk_indexes:
        mio_inner = b"".join(
            struct.pack("<HQ", cid, off)
            for cid, off in sorted(cidx["message_index_offsets"].items())
        )
        cidx_body = (
            struct.pack(
                "<QQQQI",
                cidx["message_start_time"],
                cidx["message_end_time"],
                cidx["chunk_start_offset"],
                cidx["chunk_length"],
                len(mio_inner),
            )
            + mio_inner
            + struct.pack("<Q", cidx["message_index_length"])
            + _pack_str(cidx["compression"])
            + struct.pack("<QQ", cidx["compressed_size"], cidx["uncompressed_size"])
        )
        cidx_records.append(_pack_record(OP_CHUNK_INDEX, cidx_body))
    _emit_summary_group(OP_CHUNK_INDEX, cidx_records)

    # AttachmentIndex records
    aidx_records: list[bytes] = []
    for aidx in attachment_indexes:
        aidx_body = (
            struct.pack(
                "<QQQQQ",
                aidx["offset"],
                aidx["length"],
                aidx["log_time"],
                aidx["create_time"],
                aidx["data_size"],
            )
            + _pack_str(aidx["name"])
            + _pack_str(aidx["media_type"])
        )
        aidx_records.append(_pack_record(OP_ATTACHMENT_INDEX, aidx_body))
    _emit_summary_group(OP_ATTACHMENT_INDEX, aidx_records)

    # MetadataIndex records
    midx_records: list[bytes] = []
    for midx in metadata_indexes:
        midx_body = struct.pack("<QQ", midx["offset"], midx["length"]) + _pack_str(midx["name"])
        midx_records.append(_pack_record(OP_METADATA_INDEX, midx_body))
    _emit_summary_group(OP_METADATA_INDEX, midx_records)

    # SummaryOffset section
    summary_offset_start = len(buf)
    for g_op, g_start, g_len in summary_offsets:
        buf.extend(_pack_record(OP_SUMMARY_OFFSET, struct.pack("<BQQ", g_op, g_start, g_len)))

    # Footer: summary_crc covers [summary_start .. end of footer.summary_offset_start]
    footer_prefix = struct.pack("<BQQQ", OP_FOOTER, 20, summary_start, summary_offset_start)
    summary_crc = _crc32(bytes(buf[summary_start:]) + footer_prefix)
    buf.extend(footer_prefix + struct.pack("<I", summary_crc))
    buf.extend(MCAP_MAGIC)

    written_path = atomic_write_bytes(output_path, bytes(buf))
    return {
        "path": str(written_path),
        "bytes": len(buf),
        "episode_id": episode_id,
        "messages": total_msg_count,
        "chunks": len(chunk_indexes),
        "channels": len(channel_records),
        "attachments": len(attachment_indexes),
        "groups": dict(group_by_topic),
    }


def export_bench_episode(
    output_path: str | Path,
    *,
    episode_id: str,
    telemetry_samples: Sequence[Mapping[str, Any]] = (),
    camera_streams: Mapping[str, Sequence[tuple[int, bytes]]] | None = None,
    rig_doc: Mapping[str, Any] | None = None,
    oracle_doc: Mapping[str, Any] | None = None,
    urdf_path: str | Path | None = None,
    gop_seconds: float = 2.0,
    arm_id: str = "b601",
    base_time_ns: int = 1_700_000_000_000_000_000,
) -> dict[str, Any]:
    """High-level exporter for a reBot B601 bench episode into a canonical MCAP file."""
    topics: list[TopicSpec] = []
    messages: list[TopicMessage] = []
    attachments: list[EpisodeAttachment] = []

    if telemetry_samples:
        state_schema = json.dumps({
            "type": "object",
            "properties": {
                "t": {"type": "number"},
                "cmd": {"type": "array", "items": {"type": "number"}},
                "meas": {"type": "array", "items": {"type": "number"}},
            },
        }).encode("utf-8")
        topics.append(TopicSpec(
            topic="/arm/joint_state",
            schema_name="rebot.JointState",
            schema_encoding="jsonschema",
            schema_data=state_schema,
            message_encoding="json",
        ))
        for idx, sample in enumerate(telemetry_samples):
            t_s = float(sample.get("t", idx * 0.02))
            ts_ns = base_time_ns + max(0, int(round(t_s * 1e9)))
            payload = json.dumps(dict(sample), allow_nan=False, separators=(",", ":")).encode("utf-8")
            messages.append(TopicMessage(
                topic="/arm/joint_state",
                log_time_ns=ts_ns,
                data=payload,
                sequence=idx,
            ))

    for cam_name, frames in sorted((camera_streams or {}).items()):
        topic = cam_name if cam_name.startswith("/") else f"/camera/{cam_name}/video"
        frame_id = cam_name.strip("/").replace("/", "_") or "camera"
        topics.append(TopicSpec(
            topic=topic,
            schema_name=FOXGLOVE_COMPRESSED_VIDEO_SCHEMA,
            schema_encoding="protobuf",
            schema_data=COMPRESSED_VIDEO_DESCRIPTOR_SET,
            message_encoding="protobuf",
        ))
        for idx, (ts_ns, h264_au) in enumerate(frames):
            encoded = encode_compressed_video(
                timestamp_ns=int(ts_ns),
                frame_id=frame_id,
                data=bytes(h264_au),
                fmt="h264",
            )
            messages.append(TopicMessage(
                topic=topic,
                log_time_ns=int(ts_ns),
                data=encoded,
                sequence=idx,
            ))

    if rig_doc is not None:
        attachments.append(EpisodeAttachment(
            name="calibration/rig.json",
            media_type="application/json",
            data=json.dumps(rig_doc, indent=2, sort_keys=True, allow_nan=False).encode("utf-8"),
            log_time_ns=base_time_ns,
            create_time_ns=base_time_ns,
        ))
    if oracle_doc is not None:
        attachments.append(EpisodeAttachment(
            name="oracle/verdict.json",
            media_type="application/json",
            data=json.dumps(oracle_doc, indent=2, sort_keys=True, allow_nan=False).encode("utf-8"),
            log_time_ns=base_time_ns,
            create_time_ns=base_time_ns,
        ))
    if urdf_path is not None:
        up = Path(urdf_path)
        if up.is_file():
            attachments.append(EpisodeAttachment(
                name=f"urdf/{up.name}",
                media_type="application/xml",
                data=up.read_bytes(),
                log_time_ns=base_time_ns,
                create_time_ns=base_time_ns,
            ))

    return write_canonical_mcap(
        output_path,
        episode_id=episode_id,
        topics=topics,
        messages=messages,
        gop_seconds=gop_seconds,
        arm_id=arm_id,
        attachments=attachments,
    )


# ---------------------------------------------------------------------------
# MCAP v0 Reader + Canonical ``doctor`` Conformance Checker
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoctorFinding:
    file: str
    code: str
    message: str


@dataclass
class DoctorFileReport:
    file: str
    ok: bool
    findings: list[DoctorFinding] = field(default_factory=list)
    suppressed_counts: dict[str, int] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class DoctorReport:
    files: list[DoctorFileReport] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(f.ok for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "files": [
                {
                    "file": fr.file,
                    "ok": fr.ok,
                    "findings": [
                        {"code": fd.code, "message": fd.message}
                        for fd in fr.findings
                    ],
                    "suppressed_counts": dict(fr.suppressed_counts),
                    "summary": dict(fr.summary),
                }
                for fr in self.files
            ],
        }


def _iter_records(buf: bytes, start: int, end: int):
    pos = start
    while pos < end:
        if pos + 9 > end:
            raise ValueError(f"truncated record header at offset {pos}")
        opcode, length = struct.unpack_from("<BQ", buf, pos)
        body_start = pos + 9
        body_end = body_start + length
        if body_end > end:
            raise ValueError(f"record opcode 0x{opcode:02x} at {pos} exceeds bounds")
        yield opcode, pos, buf[body_start:body_end]
        pos = body_end


def inspect_mcap_file(path: str | Path) -> DoctorFileReport:
    """Validate one MCAP file against the canonical container and H.264 invariants."""
    fpath = Path(path)
    report = DoctorFileReport(file=str(fpath), ok=True)
    code_counts: dict[str, int] = defaultdict(int)

    def add_finding(code: str, message: str) -> None:
        report.ok = False
        code_counts[code] += 1
        if code_counts[code] <= MAX_DETAILS_PER_CODE:
            report.findings.append(DoctorFinding(file=str(fpath), code=code, message=message))
        else:
            report.suppressed_counts[code] = code_counts[code] - MAX_DETAILS_PER_CODE

    try:
        raw = fpath.read_bytes()
    except OSError as exc:
        add_finding("read-failed", f"could not read file: {exc}")
        return report

    min_len = len(MCAP_MAGIC) * 2 + 29  # leading magic + Footer(9+20) + trailing magic
    if len(raw) < min_len or not raw.startswith(MCAP_MAGIC) or not raw.endswith(MCAP_MAGIC):
        add_finding("unreadable", "missing or invalid MCAP v0 leading/trailing magic bytes")
        return report

    footer_rec_pos = len(raw) - len(MCAP_MAGIC) - 29
    f_op, f_len = struct.unpack_from("<BQ", raw, footer_rec_pos)
    if f_op != OP_FOOTER or f_len != 20:
        add_finding("unreadable", "invalid or misplaced MCAP Footer record")
        return report
    summary_start, summary_offset_start, footer_summary_crc = struct.unpack_from(
        "<QQI", raw, footer_rec_pos + 9
    )

    if summary_start == 0:
        add_finding("no-summary", "MCAP file has no Summary section (summary_start=0)")
        return report
    if summary_start < len(MCAP_MAGIC) or summary_start >= footer_rec_pos:
        add_finding("unreadable", f"summary_start ({summary_start}) is out of file bounds")
        return report

    if footer_summary_crc != 0:
        computed_summary_crc = _crc32(raw[summary_start:footer_rec_pos + 25])
        if computed_summary_crc != footer_summary_crc:
            add_finding(
                "unreadable",
                f"summary CRC32 mismatch (expected 0x{footer_summary_crc:08x}, got 0x{computed_summary_crc:08x})",
            )
            return report

    # Parse Summary section
    schemas: dict[int, dict[str, Any]] = {}
    channels: dict[int, dict[str, Any]] = {}
    chunk_indexes: list[dict[str, Any]] = []
    metadata_indexes: list[dict[str, Any]] = []
    stats: dict[str, Any] | None = None

    summary_end = summary_offset_start if summary_offset_start else footer_rec_pos
    if summary_end < summary_start or summary_end > footer_rec_pos:
        add_finding("unreadable", "summary_offset_start is out of bounds")
        return report

    try:
        for opcode, _off, body in _iter_records(raw, summary_start, summary_end):
            if opcode == OP_SCHEMA:
                (sid,) = struct.unpack_from("<H", body, 0)
                name, p = _unpack_str(body, 2)
                enc, p = _unpack_str(body, p)
                sdata, _p = _unpack_bytes(body, p)
                schemas[sid] = {"id": sid, "name": name, "encoding": enc, "data": sdata}
            elif opcode == OP_CHANNEL:
                cid, sid = struct.unpack_from("<HH", body, 0)
                topic, p = _unpack_str(body, 4)
                menc, p = _unpack_str(body, p)
                meta, _p = _unpack_str_map(body, p)
                channels[cid] = {
                    "id": cid, "schema_id": sid, "topic": topic,
                    "message_encoding": menc, "metadata": meta,
                }
            elif opcode == OP_STATISTICS:
                (
                    msg_cnt, s_cnt, ch_cnt, att_cnt, meta_cnt, chk_cnt,
                    m_start, m_end,
                ) = struct.unpack_from("<QHIIIIQQ", body, 0)
                stats = {
                    "message_count": msg_cnt,
                    "schema_count": s_cnt,
                    "channel_count": ch_cnt,
                    "attachment_count": att_cnt,
                    "metadata_count": meta_cnt,
                    "chunk_count": chk_cnt,
                    "message_start_time": m_start,
                    "message_end_time": m_end,
                }
            elif opcode == OP_CHUNK_INDEX:
                m_start, m_end, chk_off, chk_len, mio_len = struct.unpack_from("<QQQQI", body, 0)
                p = 36
                mio: dict[int, int] = {}
                mio_end = p + mio_len
                while p < mio_end:
                    cid, moff = struct.unpack_from("<HQ", body, p)
                    mio[cid] = moff
                    p += 10
                (mi_len,) = struct.unpack_from("<Q", body, p)
                p += 8
                comp, p = _unpack_str(body, p)
                c_sz, u_sz = struct.unpack_from("<QQ", body, p)
                chunk_indexes.append({
                    "message_start_time": m_start,
                    "message_end_time": m_end,
                    "chunk_start_offset": chk_off,
                    "chunk_length": chk_len,
                    "message_index_offsets": mio,
                    "message_index_length": mi_len,
                    "compression": comp,
                    "compressed_size": c_sz,
                    "uncompressed_size": u_sz,
                })
            elif opcode == OP_METADATA_INDEX:
                moff, mlen = struct.unpack_from("<QQ", body, 0)
                mname, _p = _unpack_str(body, 16)
                metadata_indexes.append({"offset": moff, "length": mlen, "name": mname})
    except (ValueError, struct.error) as exc:
        add_finding("unreadable", f"corrupt Summary section: {exc}")
        return report

    if stats is None:
        add_finding("no-statistics", "Summary section is missing a Statistics record")
    else:
        report.summary = dict(stats)

    # Check duplicate channels for the same topic
    channels_by_topic: dict[str, list[int]] = defaultdict(list)
    for cid, ch in channels.items():
        channels_by_topic[ch["topic"]].append(cid)
    for topic, cids in sorted(channels_by_topic.items()):
        if len(cids) > 1:
            add_finding(
                "multiple-channels-for-topic",
                f"topic {topic!r} has multiple channel IDs: {sorted(cids)}",
            )

    # Read metadata records referenced by MetadataIndex
    metadata_records: dict[str, dict[str, str]] = {}
    for midx in metadata_indexes:
        moff = midx["offset"]
        mlen = midx["length"]
        if moff + mlen > summary_start:
            add_finding("unreadable", f"metadata {midx['name']!r} offset out of bounds")
            continue
        try:
            mop, mblen = struct.unpack_from("<BQ", raw, moff)
            if mop != OP_METADATA:
                add_finding("unreadable", f"metadata index for {midx['name']!r} does not point to Metadata record")
                continue
            mbody = raw[moff + 9:moff + 9 + mblen]
            mname, p = _unpack_str(mbody, 0)
            mvals, _p = _unpack_str_map(mbody, p)
            metadata_records[mname] = mvals
        except (ValueError, struct.error) as exc:
            add_finding("unreadable", f"corrupt metadata {midx['name']!r}: {exc}")

    if "episode/v1" not in metadata_records:
        add_finding("missing-episode-record", "missing required 'episode/v1' Metadata record")

    prov = metadata_records.get("provenance/v1")
    declared_groups: dict[str, str] = {}
    if prov is None:
        add_finding("missing-provenance", "missing required 'provenance/v1' Metadata record")
    else:
        for req_key in ("schema_version", "pipeline_version", "gop_seconds"):
            if not prov.get(req_key):
                add_finding("provenance-missing-key", f"provenance/v1 missing key {req_key!r}")
        for topic in sorted(channels_by_topic.keys()):
            gkey = f"group/{topic}"
            gval = prov.get(gkey)
            if not gval:
                add_finding("provenance-missing-key", f"provenance/v1 missing key {gkey!r}")
            else:
                declared_groups[topic] = gval

    # Validate ChunkIndexes and inspect chunk payloads
    if stats and stats.get("chunk_count", 0) > 0 and not chunk_indexes:
        add_finding("no-chunk-indexes", "file has chunks in Statistics but no ChunkIndex records")

    last_chunk_start_by_group: dict[str, int] = {}
    last_time_by_topic: dict[str, int] = {}
    first_frame_checked_by_topic: set[str] = set()

    for c_i, cidx in enumerate(chunk_indexes):
        mio = cidx["message_index_offsets"]
        if not mio or cidx["message_index_length"] == 0:
            add_finding("chunk-missing-message-indexes", f"chunk {c_i} has no MessageIndex entries")

        groups_in_chunk: set[str] = set()
        for cid in sorted(mio.keys()):
            ch = channels.get(cid)
            if ch is None:
                add_finding("chunk-channel-missing", f"chunk {c_i} references unknown channel_id {cid}")
                continue
            topic = ch["topic"]
            grp = declared_groups.get(topic)
            if grp is None:
                sname = schemas.get(ch["schema_id"], {}).get("name", "")
                grp = GROUP_CAMERAS if sname in CAMERA_SCHEMA_NAMES else GROUP_STATE
            groups_in_chunk.add(grp)

        if len(groups_in_chunk) > 1:
            add_finding(
                "chunk-mixes-groups",
                f"chunk {c_i} mixes topic groups: {sorted(groups_in_chunk)}",
            )
        elif len(groups_in_chunk) == 1:
            grp = next(iter(groups_in_chunk))
            prev_t = last_chunk_start_by_group.get(grp)
            cur_t = cidx["message_start_time"]
            if prev_t is not None and cur_t < prev_t:
                add_finding(
                    "group-chunks-out-of-order",
                    f"group {grp!r} chunk {c_i} starts at {cur_t} < previous chunk start {prev_t}",
                )
            last_chunk_start_by_group[grp] = cur_t

        # Read and CRC-verify the chunk body
        chk_off = cidx["chunk_start_offset"]
        chk_len = cidx["chunk_length"]
        if chk_off + chk_len > summary_start:
            add_finding("unreadable", f"chunk {c_i} range exceeds Data section")
            continue
        try:
            cop, cblen = struct.unpack_from("<BQ", raw, chk_off)
            if cop != OP_CHUNK:
                add_finding("unreadable", f"chunk {c_i} offset does not point to a Chunk record")
                continue
            cbody = raw[chk_off + 9:chk_off + 9 + cblen]
            _ms, _me, u_sz, u_crc = struct.unpack_from("<QQQI", cbody, 0)
            comp, p = _unpack_str(cbody, 28)
            (rec_len,) = struct.unpack_from("<Q", cbody, p)
            p += 8
            rec_bytes = cbody[p:p + rec_len]
            if comp != "":
                add_finding("unreadable", f"chunk {c_i} uses unsupported compression {comp!r}")
                continue
            if len(rec_bytes) != u_sz:
                add_finding("unreadable", f"chunk {c_i} uncompressed_size mismatch")
                continue
            if u_crc != 0 and _crc32(rec_bytes) != u_crc:
                add_finding("unreadable", f"chunk {c_i} CRC32 mismatch")
                continue

            for mop, _moff, mbody in _iter_records(rec_bytes, 0, len(rec_bytes)):
                if mop != OP_MESSAGE:
                    continue
                cid, _seq, log_t, _pub_t = struct.unpack_from("<HIQQ", mbody, 0)
                payload = mbody[22:]
                ch = channels.get(cid)
                if ch is None:
                    add_finding("chunk-channel-missing", f"message in chunk {c_i} references unknown channel {cid}")
                    continue
                topic = ch["topic"]
                prev_topic_t = last_time_by_topic.get(topic)
                if prev_topic_t is not None and log_t < prev_topic_t:
                    add_finding(
                        "topic-time-order",
                        f"topic {topic!r} log_time decreased ({log_t} < {prev_topic_t})",
                    )
                last_time_by_topic[topic] = log_t

                sname = schemas.get(ch["schema_id"], {}).get("name", "")
                if sname == FOXGLOVE_COMPRESSED_VIDEO_SCHEMA:
                    try:
                        cv = decode_compressed_video(payload)
                    except ValueError as exc:
                        add_finding("unreadable", f"corrupt CompressedVideo on {topic!r}: {exc}")
                        continue
                    if cv["format"].lower() != "h264":
                        add_finding(
                            "video-format",
                            f"topic {topic!r} uses format {cv['format']!r}, expected 'h264'",
                        )
                        continue
                    au = inspect_h264_access_unit(cv["data"])
                    if topic not in first_frame_checked_by_topic:
                        first_frame_checked_by_topic.add(topic)
                        if not au.is_idr:
                            add_finding(
                                "video-stream-starts-mid-gop",
                                f"topic {topic!r} first frame is not an IDR keyframe",
                            )
                    if not au.starts_with_aud:
                        add_finding(
                            "video-not-aud-delimited",
                            f"topic {topic!r} access unit at t={log_t} does not start with AUD",
                        )
                    if au.is_idr and not au.has_parameter_sets:
                        add_finding(
                            "video-keyframe-missing-parameter-sets",
                            f"topic {topic!r} IDR frame at t={log_t} missing SPS/PPS",
                        )
                    if au.has_b_slice:
                        add_finding(
                            "video-b-picture",
                            f"topic {topic!r} frame at t={log_t} contains a B-slice",
                        )
        except (ValueError, struct.error) as exc:
            add_finding("unreadable", f"corrupt chunk {c_i}: {exc}")

    return report


def doctor(paths: Sequence[str | Path]) -> DoctorReport:
    """Run canonical MCAP conformance validation over one or more files."""
    return DoctorReport(files=[inspect_mcap_file(p) for p in paths])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint with 4-value exit codes: 0=clean, 1=findings, 2=usage/path, 3=internal."""
    parser = argparse.ArgumentParser(
        prog="mcap_export",
        description="Validate canonical reBot MCAP episode files (doctor).",
    )
    sub = parser.add_subparsers(dest="cmd")
    doc_p = sub.add_parser("doctor", help="Inspect MCAP files for canonical conformance.")
    doc_p.add_argument("files", nargs="+", help="Path(s) to .mcap files")
    doc_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report")

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else EXIT_USAGE_ERROR

    if args.cmd != "doctor":
        parser.print_help(sys.stderr)
        return EXIT_USAGE_ERROR

    targets = [Path(f) for f in args.files]
    for t in targets:
        if not t.exists() or not t.is_file():
            sys.stderr.write(f"error: file not found or not a regular file: {t}\n")
            return EXIT_USAGE_ERROR

    try:
        report = doctor(targets)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"internal error: {exc}\n")
        return EXIT_INTERNAL_ERROR

    if args.as_json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        for fr in report.files:
            status = "OK" if fr.ok else "FAIL"
            sys.stdout.write(f"[{status}] {fr.file}\n")
            for fd in fr.findings:
                sys.stdout.write(f"  - {fd.code}: {fd.message}\n")
            for code, suppressed in sorted(fr.suppressed_counts.items()):
                sys.stdout.write(f"  - {code}: (+{suppressed} more suppressed)\n")
    return EXIT_CLEAN if report.ok else EXIT_FINDINGS


if __name__ == "__main__":
    raise SystemExit(main())
