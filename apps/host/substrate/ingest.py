"""HLS fragment ingester (spec §5 / §11).

Hardened against path traversal in `playlist.m3u8` (every segment path must
resolve inside `spool_dir`), uses natural numeric sorting when no playlist is
present, ensures workspace exists, and ingests segments atomically in one call.
"""
from __future__ import annotations

import os
import re
import stat
from pathlib import Path


def _nat_key(name: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def _safe_segment_path(root: Path, entry: str) -> Path:
    if not isinstance(entry, str) or not entry or "\x00" in entry:
        raise ValueError("invalid playlist segment entry")
    root_resolved = root.resolve(strict=True)
    raw_candidate = root_resolved / entry
    if raw_candidate.is_symlink():
        raise ValueError("playlist segment must not be a symlink")
    try:
        candidate = raw_candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError("playlist segment not found") from exc
    if not candidate.is_relative_to(root_resolved):
        raise ValueError("playlist segment escapes spool_dir")
    try:
        st = candidate.stat()
    except OSError as exc:
        raise ValueError("playlist segment unreadable") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("playlist segment is not a regular file")
    return candidate


def _read_regular_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("segment is not a regular file")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def ingest_hls(store, episode_id: str, workspace_id: str, arm_ids, spool_dir: str,
               codec: str = "h264") -> int:
    root = Path(spool_dir).resolve()
    store.ensure_workspace(workspace_id)
    store.create_episode(episode_id, workspace_id, arm_ids)
    playlist = root / "playlist.m3u8"
    segments: list[tuple[str, float]] = []
    if playlist.is_file():
        dur = None
        with playlist.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                m = re.match(r"#EXTINF:([0-9.]+)", line)
                if m:
                    dur = float(m.group(1))
                elif line and not line.startswith("#"):
                    segments.append((line, dur or 0.0))
                    dur = None
    else:
        for fn in sorted(os.listdir(root), key=_nat_key):
            if fn.endswith((".m4s", ".ts", ".mp4")):
                segments.append((fn, 0.0))

    if not segments:
        return 0
    blobs: list[bytes] = []
    durations: list[float] = []
    for fn, dur in segments:
        seg_path = _safe_segment_path(root, fn)
        blobs.append(_read_regular_bytes(seg_path))
        durations.append(dur)

    arm_id = list(arm_ids)[0] if arm_ids else None
    store.ingest_episode_segments(episode_id, workspace_id, arm_id, blobs, durations, codec=codec)
    return len(blobs)
