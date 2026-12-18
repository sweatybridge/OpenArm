#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Low-latency USB UVC camera publisher for MediaMTX or raw H.264 Annex-B stdout.

Applies Sunshine-style latency tuning:
- Direct host USB capture (no Wi-Fi phone hop)
- 60 fps Constrained Baseline H.264, zero B-frames (`-bf 0`)
- Rolling intra-refresh (`intra-refresh=1`) instead of periodic giant IDR bursts
- Single-frame VBV buffer (`vbv-bufsize ≈ bitrate_kbps / fps`) to prevent router bufferbloat
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys


def single_frame_vbv_kbps(bitrate_kbps: int, fps: int) -> int:
    """Compute a ~1-frame VBV buffer size in kbit (minimum 16 kbit)."""
    return max(16, int(round(max(100, bitrate_kbps) / max(1, fps))))


def build_ffmpeg_cmd(
    *,
    device: str = "/dev/video0",
    width: int = 1280,
    height: int = 720,
    fps: int = 60,
    bitrate_kbps: int = 2500,
    input_format: str = "mjpeg",
    encoder: str = "libx264",
    output_url: str = "rtsp://127.0.0.1:8554/usb",
    stdout_annexb: bool = False,
) -> list[str]:
    """Build an FFmpeg command for ultra-low-latency H.264 USB camera streaming."""
    vbv_buf = single_frame_vbv_kbps(bitrate_kbps, fps)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-fflags", "+nobuffer+discardcorrupt",
        "-flags", "low_delay",
        "-f", "v4l2",
        "-input_format", input_format,
        "-video_size", f"{width}x{height}",
        "-framerate", str(fps),
        "-i", device,
        "-an",
        "-pix_fmt", "yuv420p",
    ]

    enc = encoder.lower().strip()
    if enc == "h264_nvenc":
        cmd.extend([
            "-c:v", "h264_nvenc",
            "-preset", "p1",
            "-tune", "ull",
            "-zerolatency", "1",
            "-rc", "cbr",
            "-bf", "0",
            "-intra-refresh", "1",
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{vbv_buf}k",
            "-g", str(fps * 2),
        ])
    else:
        x264_params = (
            f"intra-refresh=1:sliced-threads=1:sync-lookahead=0:rc-lookahead=0:"
            f"bframes=0:scenecut=0:repeat-headers=1:"
            f"vbv-maxrate={bitrate_kbps}:vbv-bufsize={vbv_buf}"
        )
        cmd.extend([
            "-c:v", "libx264",
            "-profile:v", "constrained_baseline",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-bf", "0",
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{vbv_buf}k",
            "-g", str(fps * 2),
            "-x264-params", x264_params,
        ])

    if stdout_annexb:
        cmd.extend(["-f", "h264", "pipe:1"])
    else:
        cmd.extend([
            "-f", "rtsp",
            "-rtsp_transport", "tcp",
            output_url,
        ])
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Low-latency USB camera publisher (intra-refresh + single-frame VBV)")
    p.add_argument("--device", default=os.environ.get("REBOT_USB_DEVICE", "/dev/video0"))
    p.add_argument("--width", type=int, default=int(os.environ.get("REBOT_USB_WIDTH", "1280")))
    p.add_argument("--height", type=int, default=int(os.environ.get("REBOT_USB_HEIGHT", "720")))
    p.add_argument("--fps", type=int, default=int(os.environ.get("REBOT_USB_FPS", "60")))
    p.add_argument("--bitrate-kbps", type=int, default=int(os.environ.get("REBOT_USB_BITRATE_KBPS", "2500")))
    p.add_argument("--input-format", default=os.environ.get("REBOT_USB_FORMAT", "mjpeg"))
    p.add_argument("--encoder", default=os.environ.get("REBOT_USB_ENCODER", "libx264"), choices=["libx264", "h264_nvenc"])
    p.add_argument("--output", default=os.environ.get("REBOT_USB_RTSP", "rtsp://mediamtx:8554/usb"))
    p.add_argument("--stdout-annexb", action="store_true", help="Write raw H.264 Annex-B to stdout instead of RTSP")
    p.add_argument("--print-cmd", action="store_true", help="Print the FFmpeg command and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = build_ffmpeg_cmd(
        device=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
        bitrate_kbps=args.bitrate_kbps,
        input_format=args.input_format,
        encoder=args.encoder,
        output_url=args.output,
        stdout_annexb=args.stdout_annexb,
    )
    if args.print_cmd:
        print(" ".join(cmd))
        return 0
    if not shutil.which("ffmpeg"):
        print("error: ffmpeg is required on PATH to stream a USB camera", file=sys.stderr)
        return 1
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
