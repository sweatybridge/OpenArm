#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic CPU unit tests for the Sunshine-style low-latency video stack.

Covers:
1. `usb_camera_stream`: single-frame & IDR VBV math and FFmpeg CLI flags (libx264 & h264_nvenc).
2. `teleop_video`: URL validation (rejecting non-RTSP / injection), H.264 Annex-B splitter
   (SPS/PPS caching, IDR keyframe tagging, multi-slice `sliced-threads` grouping, SEI
   attachment, incremental feed/flush), and MTU-safe 13-byte binary chunking.
3. Cross-language round-trip: Python `chunk_access_unit` -> Node.js `webcodecs-player.js`
   (`parseChunkHeader`, `extractAvcCodecFromAnnexB`, out-of-order `FrameReassembler`,
   latest-wins incomplete-frame drop, IDR-only startup, and VideoDecoder error recovery).
4. `teleop_webrtc.WebRTCTeleopPeer`: handling a `"video"` DataChannel cleanly alongside `"teleop"`.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

HOST_DIR = Path(__file__).resolve().parents[1]
APP_DIR = HOST_DIR / "app"
WEB_DIR = HOST_DIR / "web"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import teleop_video  # noqa: E402
import teleop_webrtc  # noqa: E402


# Minimal synthetic H.264 Annex-B NALUs:
# SPS (type 7): profile=0x42 (Baseline), constraints=0xe0, level=0x1f (3.1) -> avc1.42e01f
SPS_NAL = b"\x00\x00\x00\x01\x67\x42\xe0\x1f\xda\x01\x40\x16\xec\x04\x40"
# PPS (type 8)
PPS_NAL = b"\x00\x00\x00\x01\x68\xce\x3c\x80"
# SEI (type 6)
SEI_NAL = b"\x00\x00\x00\x01\x06\x06\x01\x80"
# IDR keyframe (type 5), first_mb_in_slice=0 (0x88 has MSB=1)
IDR_NAL = b"\x00\x00\x00\x01\x65\x88\x84\x00\x10" + b"\xaa" * 64
# Non-IDR P-slice (type 1), first_mb_in_slice=0 (0x9a has MSB=1)
SLICE_NAL = b"\x00\x00\x01\x41\x9a\x22\x11" + b"\xbb" * 32
# Continuation P-slice of the SAME picture (type 1), first_mb_in_slice>0 (0x41 has MSB=0)
SLICE_CONT_NAL = b"\x00\x00\x01\x41\x41\x33\x44" + b"\xdd" * 24


class TestUsbCameraStream(unittest.TestCase):
    def test_single_frame_and_idr_vbv_kbps(self) -> None:
        # 2500 kbps / 60 fps = 41.67 -> 42 kbit
        self.assertEqual(teleop_video.single_frame_vbv_kbps(2500, 60), 42)
        # Floor at 16 kbit
        self.assertEqual(teleop_video.single_frame_vbv_kbps(200, 60), 16)
        # 3-frame IDR VBV: 2500/60*3 = 125, 2500/30*3 = 250, floor 48
        self.assertEqual(teleop_video.idr_vbv_kbps(2500, 60), 125)
        self.assertEqual(teleop_video.idr_vbv_kbps(2500, 30), 250)
        self.assertEqual(teleop_video.idr_vbv_kbps(200, 60), 48)

    def test_build_usb_annexb_cmd_libx264_linux(self) -> None:
        cmd = teleop_video.build_usb_annexb_cmd(
            backend="v4l2",
            device="/dev/video2",
            width=1280,
            height=720,
            fps=60,
            bitrate_kbps=2500,
            encoder="libx264",
        )
        self.assertEqual(cmd[cmd.index("-f") + 1], "v4l2")
        self.assertEqual(cmd[cmd.index("-i") + 1], "/dev/video2")
        self.assertIn("libx264", cmd)
        self.assertIn("baseline", cmd)
        self.assertIn("zerolatency", cmd)
        self.assertEqual(cmd[cmd.index("-bf") + 1], "0")
        self.assertEqual(cmd[cmd.index("-g") + 1], "60")
        self.assertEqual(cmd[cmd.index("-keyint_min") + 1], "60")
        self.assertEqual(cmd[cmd.index("-bufsize") + 1], "125k")
        x264_params = cmd[cmd.index("-x264-params") + 1]
        self.assertNotIn("intra-refresh", x264_params)
        self.assertIn("keyint=60", x264_params)
        self.assertIn("min-keyint=60", x264_params)
        self.assertIn("vbv-bufsize=125", x264_params)
        self.assertIn("vbv-maxrate=2500", x264_params)
        self.assertIn("repeat-headers=1", x264_params)
        self.assertEqual(cmd[-2:], ["h264", "pipe:1"])

    def test_build_usb_annexb_cmd_nvenc(self) -> None:
        cmd = teleop_video.build_usb_annexb_cmd(
            backend="v4l2",
            fps=60,
            bitrate_kbps=3000,
            encoder="h264_nvenc",
        )
        self.assertIn("h264_nvenc", cmd)
        self.assertIn("ull", cmd)
        self.assertNotIn("-intra-refresh", cmd)
        self.assertEqual(cmd[cmd.index("-forced-idr") + 1], "1")
        self.assertEqual(cmd[cmd.index("-g") + 1], "60")
        self.assertEqual(cmd[cmd.index("-bufsize") + 1], "150k")
        self.assertEqual(cmd[-2:], ["h264", "pipe:1"])

    def test_build_usb_annexb_cmd_windows_dshow_and_macos_avfoundation(self) -> None:
        self.assertEqual(teleop_video.default_capture_backend("win32"), "dshow")
        self.assertEqual(teleop_video.default_capture_backend("darwin"), "avfoundation")
        self.assertEqual(teleop_video.default_capture_backend("linux"), "v4l2")

        win_cmd = teleop_video.build_usb_annexb_cmd(
            backend="dshow",
            device="USB Video Device",
            width=1280,
            height=720,
            fps=60,
            input_format="mjpeg",
        )
        self.assertEqual(win_cmd[win_cmd.index("-f") + 1], "dshow")
        self.assertEqual(win_cmd[win_cmd.index("-vcodec") + 1], "mjpeg")
        self.assertEqual(win_cmd[win_cmd.index("-i") + 1], "video=USB Video Device")
        self.assertEqual(win_cmd[-2:], ["h264", "pipe:1"])

        # Already-prefixed dshow device string is not double-prefixed
        win_cmd2 = teleop_video.build_usb_annexb_cmd(
            backend="dshow",
            device="video=Logitech BRIO",
        )
        self.assertEqual(win_cmd2[win_cmd2.index("-i") + 1], "video=Logitech BRIO")

        mac_cmd = teleop_video.build_usb_annexb_cmd(
            backend="avfoundation",
            device="0",
            fps=60,
        )
        self.assertEqual(mac_cmd[mac_cmd.index("-f") + 1], "avfoundation")
        self.assertEqual(mac_cmd[mac_cmd.index("-i") + 1], "0")
        self.assertEqual(mac_cmd[-2:], ["h264", "pipe:1"])

        # Spec summary + build_annexb_cmd work cleanly for Windows dshow
        spec = teleop_video.VideoSourceSpec(mode="usb", backend="dshow", usb_device="USB Video Device")
        self.assertEqual(spec.public_summary()["detail"], "dshow:USB Video Device 1280x720@60")
        spec_cmd = teleop_video.build_annexb_cmd(spec)
        self.assertEqual(spec_cmd[spec_cmd.index("-f") + 1], "dshow")
        self.assertEqual(spec_cmd[spec_cmd.index("-i") + 1], "video=USB Video Device")

    def test_build_usb_annexb_cmd_rotation(self) -> None:
        cmd0 = teleop_video.build_usb_annexb_cmd(backend="dshow", device="Cam", rotate_deg=0)
        self.assertNotIn("-vf", cmd0)

        cmd180 = teleop_video.build_usb_annexb_cmd(backend="dshow", device="Cam", rotate_deg=180)
        self.assertEqual(cmd180[cmd180.index("-vf") + 1], "hflip,vflip")

        cmd90 = teleop_video.build_usb_annexb_cmd(backend="dshow", device="Cam", rotate_deg=90)
        self.assertEqual(cmd90[cmd90.index("-vf") + 1], "transpose=1")

        cmd270 = teleop_video.build_usb_annexb_cmd(backend="dshow", device="Cam", rotate_deg=270)
        self.assertEqual(cmd270[cmd270.index("-vf") + 1], "transpose=2")

        for bad in (45, "180;id"):
            with self.assertRaises(ValueError):
                teleop_video.build_usb_annexb_cmd(backend="dshow", device="Cam", rotate_deg=bad)  # type: ignore[arg-type]

        with mock.patch.dict(os.environ, {"REBOT_USB_ROTATE": "180", "REBOT_USB_BACKEND": "dshow", "REBOT_USB_DEVICE": "Cam"}):
            spec = teleop_video._usb_spec_from_env()
        self.assertEqual(spec.rotate_deg, 180)
        self.assertIn("rot=180", spec.public_summary()["detail"])
        env_cmd = teleop_video.build_annexb_cmd(spec)
        self.assertEqual(env_cmd[env_cmd.index("-vf") + 1], "hflip,vflip")


class TestAnnexBSplitterAndChunking(unittest.TestCase):
    def test_validate_video_source_url_enforces_rtsp_only(self) -> None:
        self.assertIsNone(teleop_video.validate_video_source_url(None))
        self.assertIsNone(teleop_video.validate_video_source_url("   "))
        self.assertEqual(
            teleop_video.validate_video_source_url("rtsp://mediamtx:8554/usb"),
            "rtsp://mediamtx:8554/usb",
        )
        self.assertEqual(
            teleop_video.validate_video_source_url("rtsps://cam.example:8322/live"),
            "rtsps://cam.example:8322/live",
        )
        for bad in (
            "/etc/passwd",
            "file:///etc/passwd",
            "http://169.254.169.254/latest/meta-data",
            "-f lavfi -i testsrc",
            "rtsp://mediamtx:8554/usb\n-f",
            "rtsp:///missing-host",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                teleop_video.validate_video_source_url(bad)

    def test_splitter_caches_sps_pps_and_tags_keyframes(self) -> None:
        splitter = teleop_video.AnnexBSplitter()
        stream = SPS_NAL + PPS_NAL + IDR_NAL + SLICE_NAL + IDR_NAL

        # Feed in small arbitrary chunks to verify incremental boundary handling
        units: list[teleop_video.AccessUnit] = []
        for i in range(0, len(stream), 11):
            units.extend(splitter.feed(stream[i : i + 11]))
        units.extend(splitter.flush())

        self.assertEqual(len(units), 3)
        # Unit 0: IDR with SPS+PPS prepended
        self.assertTrue(units[0].is_key)
        self.assertTrue(units[0].has_config)
        self.assertEqual(units[0].data, SPS_NAL + PPS_NAL + IDR_NAL)
        # Unit 1: P-slice without repeated SPS+PPS
        self.assertFalse(units[1].is_key)
        self.assertFalse(units[1].has_config)
        self.assertEqual(units[1].data, SLICE_NAL)
        # Unit 2: Second IDR gets cached SPS+PPS automatically
        self.assertTrue(units[2].is_key)
        self.assertTrue(units[2].has_config)
        self.assertEqual(units[2].data, SPS_NAL + PPS_NAL + IDR_NAL)

    def test_splitter_groups_multi_slice_frames_and_leading_sei(self) -> None:
        # Simulate x264 sliced-threads=1 + intra-refresh=1 + repeat-headers=1:
        # Frame 1: SPS + PPS + SEI + slice0(mb=0) + slice1(mb>0) -> has_config=True
        # Frame 2: slice0(mb=0) + slice1(mb>0) -> has_config=False
        # Frame 3: periodic SPS + PPS + slice0(mb=0) -> has_config=True (for recovery/late-join)
        splitter = teleop_video.AnnexBSplitter()
        stream = (
            SPS_NAL + PPS_NAL + SEI_NAL + SLICE_NAL + SLICE_CONT_NAL
            + SLICE_NAL + SLICE_CONT_NAL
            + SPS_NAL + PPS_NAL + SLICE_NAL
        )
        units = splitter.feed(stream) + splitter.flush()

        self.assertEqual(len(units), 3)
        self.assertFalse(units[0].is_key)
        self.assertTrue(units[0].has_config)
        self.assertEqual(units[0].data, SPS_NAL + PPS_NAL + SEI_NAL + SLICE_NAL + SLICE_CONT_NAL)
        self.assertFalse(units[1].is_key)
        self.assertFalse(units[1].has_config)
        self.assertEqual(units[1].data, SLICE_NAL + SLICE_CONT_NAL)
        self.assertFalse(units[2].is_key)
        self.assertTrue(units[2].has_config)
        self.assertEqual(units[2].data, SPS_NAL + PPS_NAL + SLICE_NAL)

    def test_chunk_access_unit_mtu_and_header(self) -> None:
        au = teleop_video.AccessUnit(data=b"\x01" * 100, is_key=True, has_config=True)
        pkts = teleop_video.chunk_access_unit(frame_id=7, au=au, ts_us=123456, max_chunk_bytes=40)
        self.assertEqual(len(pkts), 3)
        self.assertEqual(len(pkts[0]), teleop_video.HEADER_BYTES + 40)
        self.assertEqual(len(pkts[1]), teleop_video.HEADER_BYTES + 40)
        self.assertEqual(len(pkts[2]), teleop_video.HEADER_BYTES + 20)

        flags, fid, idx, total, ts = teleop_video.HEADER_STRUCT.unpack_from(pkts[1], 0)
        self.assertEqual(flags, teleop_video.FLAG_KEYFRAME | teleop_video.FLAG_HAS_CONFIG)
        self.assertEqual(fid, 7)
        self.assertEqual(idx, 1)
        self.assertEqual(total, 3)
        self.assertEqual(ts, 123456)

    def test_build_rtsp_annexb_cmd(self) -> None:
        copy_cmd = teleop_video.build_rtsp_annexb_cmd("rtsp://mediamtx:8554/usb")
        self.assertIn("h264_mp4toannexb", copy_cmd)
        self.assertEqual(copy_cmd[-2:], ["h264", "pipe:1"])


class TestWebCodecsJsRoundTrip(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is required for JS round-trip tests")
    def test_python_to_js_reassembly_and_latest_wins(self) -> None:
        au1 = teleop_video.AccessUnit(data=SPS_NAL + PPS_NAL + IDR_NAL, is_key=True, has_config=True)
        au2 = teleop_video.AccessUnit(data=SLICE_NAL, is_key=False, has_config=False)
        au3 = teleop_video.AccessUnit(data=b"\x00\x00\x01\x41\x9a\x33" + b"\xcc" * 50, is_key=False, has_config=False)

        # Frame 1 in 3 chunks, delivered out of order (2, 0, 1)
        f1_pkts = teleop_video.chunk_access_unit(1, au1, 10_000, max_chunk_bytes=40)
        self.assertEqual(len(f1_pkts), 3)
        # Frame 2 in 2 chunks, but we intentionally drop chunk 1 so frame 2 stays incomplete
        f2_pkts = teleop_video.chunk_access_unit(2, au2, 26_666, max_chunk_bytes=24)
        self.assertGreaterEqual(len(f2_pkts), 2)
        # Frame 3 in 2 chunks, delivered complete -> should supersede & drop incomplete frame 2
        f3_pkts = teleop_video.chunk_access_unit(3, au3, 43_333, max_chunk_bytes=32)

        wire_sequence = [
            f1_pkts[2],
            f1_pkts[0],
            f1_pkts[1],
            f2_pkts[0],  # incomplete frame 2
            f3_pkts[0],  # triggers latest-wins drop of frame 2
            f2_pkts[1],  # stale packet for frame 2 -> ignored
            f3_pkts[1],
        ]
        encoded_packets = [base64.b64encode(p).decode("ascii") for p in wire_sequence]

        js_script = f"""
const player = require({json.dumps(str(WEB_DIR / "webcodecs-player.js"))});
const pkts = {json.dumps(encoded_packets)}.map((b64) => new Uint8Array(Buffer.from(b64, "base64")));
const reassembler = new player.FrameReassembler();
const out = [];
for (const p of pkts) {{
  const res = reassembler.push(p);
  if (res) {{
    out.push({{
      frameId: res.frameId,
      isKey: res.isKey,
      hasConfig: res.hasConfig,
      tsUs: res.tsUs,
      codec: player.extractAvcCodecFromAnnexB(res.data),
      dataB64: Buffer.from(res.data).toString("base64"),
    }});
  }}
}}
console.log(JSON.stringify({{ out, droppedIncomplete: reassembler.droppedIncomplete }}));
"""
        proc = subprocess.run(
            ["node", "-e", js_script],
            check=True,
            capture_output=True,
            text=True,
        )
        result = json.loads(proc.stdout)
        self.assertEqual(result["droppedIncomplete"], 1)
        self.assertEqual(len(result["out"]), 2)

        # Frame 1 reassembled identically despite out-of-order chunks
        self.assertEqual(result["out"][0]["frameId"], 1)
        self.assertTrue(result["out"][0]["isKey"])
        self.assertTrue(result["out"][0]["hasConfig"])
        self.assertEqual(result["out"][0]["tsUs"], 10_000)
        self.assertEqual(result["out"][0]["codec"], "avc1.42e01f")
        self.assertEqual(base64.b64decode(result["out"][0]["dataB64"]), au1.data)

        # Frame 3 reassembled cleanly; Frame 2 was dropped
        self.assertEqual(result["out"][1]["frameId"], 3)
        self.assertFalse(result["out"][1]["isKey"])
        self.assertEqual(base64.b64decode(result["out"][1]["dataB64"]), au3.data)

    @unittest.skipUnless(shutil.which("node"), "node is required for JS round-trip tests")
    def test_webcodecs_player_recovers_from_error_and_requires_idr(self) -> None:
        sps_high = b"\x00\x00\x00\x01\x67\x64\x00\x28\xda\x01\x40\x16\xec\x04\x40"
        au_non_idr_cfg = teleop_video.AccessUnit(data=SPS_NAL + PPS_NAL + SLICE_NAL, is_key=False, has_config=True)
        au_idr = teleop_video.AccessUnit(data=SPS_NAL + PPS_NAL + IDR_NAL, is_key=True, has_config=True)
        au_p = teleop_video.AccessUnit(data=SLICE_NAL, is_key=False, has_config=False)
        au_reconf_p = teleop_video.AccessUnit(data=sps_high + PPS_NAL + SLICE_NAL, is_key=False, has_config=True)
        au_reconf_idr = teleop_video.AccessUnit(data=sps_high + PPS_NAL + IDR_NAL, is_key=True, has_config=True)
        pkt0 = base64.b64encode(teleop_video.chunk_access_unit(1, au_non_idr_cfg, 500)[0]).decode("ascii")
        pkt1 = base64.b64encode(teleop_video.chunk_access_unit(2, au_idr, 1_000)[0]).decode("ascii")
        pkt2 = base64.b64encode(teleop_video.chunk_access_unit(3, au_p, 17_000)[0]).decode("ascii")
        pkt3 = base64.b64encode(teleop_video.chunk_access_unit(4, au_non_idr_cfg, 30_000)[0]).decode("ascii")
        pkt4 = base64.b64encode(teleop_video.chunk_access_unit(5, au_idr, 33_000)[0]).decode("ascii")
        pkt5 = base64.b64encode(teleop_video.chunk_access_unit(6, au_reconf_p, 48_000)[0]).decode("ascii")
        pkt6 = base64.b64encode(teleop_video.chunk_access_unit(7, au_reconf_idr, 50_000)[0]).decode("ascii")
        pkt7 = base64.b64encode(teleop_video.chunk_access_unit(8, au_p, 66_000)[0]).decode("ascii")
        pkt8 = base64.b64encode(teleop_video.chunk_access_unit(9, au_p, 83_000)[0]).decode("ascii")
        pkt9 = base64.b64encode(teleop_video.chunk_access_unit(10, au_reconf_idr, 100_000)[0]).decode("ascii")

        js_script = f"""
const assert = require("assert");
const playerMod = require({json.dumps(str(WEB_DIR / "webcodecs-player.js"))});

// Oversized chunkCount (> 512) must be rejected before allocating array
const badHdr = new Uint8Array(16);
new DataView(badHdr.buffer).setUint16(7, 1000, false);
assert.strictEqual(playerMod.parseChunkHeader(badHdr), null);

let instances = 0;
let configured = [];
let decoded = [];
let lastErrorCb = null;

global.EncodedVideoChunk = class EncodedVideoChunk {{
  constructor(init) {{
    this.type = init.type;
    this.timestamp = init.timestamp;
    this.data = init.data;
  }}
}};

global.VideoDecoder = class VideoDecoder {{
  constructor(init) {{
    instances += 1;
    this._output = init.output;
    this._error = init.error;
    lastErrorCb = init.error;
    this.state = "unconfigured";
    this.decodeQueueSize = 0;
  }}
  configure(cfg) {{
    this.codec = cfg.codec;
    configured.push(cfg);
    this.state = "configured";
  }}
  decode(chunk) {{
    if (this.state !== "configured") throw new Error("decode on non-configured decoder");
    decoded.push({{ type: chunk.type, ts: chunk.timestamp, inst: instances }});
  }}
  close() {{
    this.state = "closed";
  }}
}};

const fakeCanvas = {{ width: 0, height: 0, getContext: () => ({{ drawImage() {{}} }}) }};
const p = new playerMod.WebCodecsCanvasPlayer(fakeCanvas);

// 1. Non-IDR config-bearing P-slice must NOT seed VideoDecoder
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt0)}, "base64"))), false);
assert.strictEqual(instances, 0);
assert.strictEqual(decoded.length, 0);

// 2. Real IDR configures (hardwareAcceleration: "no-preference") and seeds with type="key"
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt1)}, "base64"))), true);
assert.strictEqual(configured[0].hardwareAcceleration, "no-preference");
assert.strictEqual(decoded[0].type, "key");
assert.strictEqual(instances, 1);

// 3. Subsequent delta frame decodes as delta
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt2)}, "base64"))), true);
assert.strictEqual(decoded[1].type, "delta");

// 4. Simulate WebCodecs error (which permanently closes the VideoDecoder)
p._decoder.state = "closed";
lastErrorCb(new Error("synthetic decode failure"));

// 5. Non-IDR config frame still cannot recover; next real IDR recreates VideoDecoder
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt3)}, "base64"))), false);
assert.strictEqual(instances, 1);
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt4)}, "base64"))), true);
assert.strictEqual(instances, 2);
assert.strictEqual(decoded[2].type, "key");

// 6. New SPS changing avc1.PPCCLL reconfigures and waits for the next IDR before decoding
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt5)}, "base64"))), false);
assert.strictEqual(configured[configured.length - 1].codec, "avc1.640028");
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt6)}, "base64"))), true);
assert.strictEqual(decoded[3].type, "key");

// 7. decodeQueueSize > 2 drops the frame AND waits for the next IDR keyframe before resuming
p._decoder.decodeQueueSize = 3;
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt7)}, "base64"))), false);
p._decoder.decodeQueueSize = 0;
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt8)}, "base64"))), false);
assert.strictEqual(p.feedPacket(new Uint8Array(Buffer.from({json.dumps(pkt9)}, "base64"))), true);
assert.strictEqual(decoded[4].type, "key");
p.close();
console.log("WEBCODECS_RECOVERY_OK");
"""
        proc = subprocess.run(["node", "-e", js_script], check=True, capture_output=True, text=True)
        self.assertIn("WEBCODECS_RECOVERY_OK", proc.stdout)

    @unittest.skipUnless(shutil.which("node"), "node is required for JS round-trip tests")
    def test_teleop_js_attaches_and_closes_webcodecs_player(self) -> None:
        js_script = f"""
const assert = require("assert");
const teleopMod = require({json.dumps(str(WEB_DIR / "teleop.js"))});

let created = 0;
let closed = 0;
let fed = 0;
let lastOpts = null;

globalThis.RebotWebCodecsPlayer = {{
  isSupported: () => true,
  WebCodecsCanvasPlayer: class FakePlayer {{
    constructor(canvas, opts) {{
      created += 1;
      this.canvas = canvas;
      this.opts = opts;
      lastOpts = opts;
    }}
    feedPacket(buf) {{
      fed += 1;
      return true;
    }}
    close() {{
      closed += 1;
    }}
  }},
}};

class FakeChannel {{
  constructor(label) {{
    this.label = label;
    this.readyState = "open";
    this.binaryType = "arraybuffer";
    this.onmessage = null;
    this.onclose = null;
    this.onopen = null;
  }}
  send() {{}}
  close() {{ this.readyState = "closed"; }}
}}

class FakePC {{
  constructor() {{
    this.channels = [];
    this.iceGatheringState = "complete";
    this.localDescription = {{ sdp: "v=0\\r\\n", type: "offer" }};
    this.connectionState = "connected";
    this.onconnectionstatechange = null;
  }}
  createDataChannel(label) {{
    const ch = new FakeChannel(label);
    this.channels.push(ch);
    return ch;
  }}
  async createOffer() {{ return {{ type: "offer", sdp: "v=0\\r\\n" }}; }}
  async setLocalDescription(d) {{ this.localDescription = d; }}
  async setRemoteDescription() {{}}
  close() {{}}
}}

globalThis.RTCPeerConnection = FakePC;
globalThis.fetch = async () => ({{
  ok: true,
  status: 200,
  json: async () => ({{ ok: true, sdp: "v=0\\r\\n", type: "answer", peer_id: "p1" }}),
}});

(async () => {{
  // 1. Happy path + remote disconnect closes videoPlayer cleanly
  let pcRef = null;
  const OrigPC = globalThis.RTCPeerConnection;
  globalThis.RTCPeerConnection = class extends OrigPC {{
    constructor() {{ super(); pcRef = this; }}
  }};
  const errCb = () => {{}};
  const conn = await teleopMod.connectWebRTCTeleop({{
    videoCanvas: {{}},
    videoSource: "rtsp://mediamtx:8554/usb",
    onVideoError: errCb,
  }});
  assert.strictEqual(conn.peerId, "p1");
  assert.strictEqual(created, 1);
  assert.strictEqual(lastOpts.onError, errCb);
  const vidCh = pcRef.channels.find((c) => c.label === "video");
  assert.ok(vidCh);
  vidCh.onmessage({{ data: new Uint8Array([1, 2, 3]).buffer }});
  assert.strictEqual(fed, 1);
  pcRef.connectionState = "failed";
  pcRef.onconnectionstatechange();
  assert.strictEqual(closed, 1);
  // Idempotent stop must not double-close
  await conn.stop();
  assert.strictEqual(closed, 1);

  // 2. Handshake failure closes already-created videoPlayer
  globalThis.fetch = async () => ({{
    ok: false,
    status: 500,
    json: async () => ({{ error: "boom" }}),
  }});
  let threw = false;
  try {{
    await teleopMod.connectWebRTCTeleop({{ videoCanvas: {{}} }});
  }} catch (e) {{
    threw = true;
  }}
  assert.strictEqual(threw, true);
  assert.strictEqual(created, 2);
  assert.strictEqual(closed, 2);
  console.log("TELEOP_JS_VIDEO_OK");
}})().catch((err) => {{ console.error(err); process.exit(1); }});
"""
        proc = subprocess.run(["node", "-e", js_script], check=True, capture_output=True, text=True)
        self.assertIn("TELEOP_JS_VIDEO_OK", proc.stdout)


class _FakeChannel:
    def __init__(self, label: str) -> None:
        self.label = label
        self.readyState = "open"
        self.bufferedAmount = 0
        self._handlers: dict[str, list] = {}
        self.sent: list = []

    def on(self, event: str):
        def _reg(fn):
            self._handlers.setdefault(event, []).append(fn)
            return fn
        return _reg

    def emit(self, event: str, *args) -> None:
        for fn in self._handlers.get(event, []):
            fn(*args)

    def send(self, data) -> None:
        self.sent.append(data)


class _FakePC:
    def __init__(self) -> None:
        self.connectionState = "connected"
        self._handlers: dict[str, list] = {}
        self.closed = False

    def on(self, event: str):
        def _reg(fn):
            self._handlers.setdefault(event, []).append(fn)
            return fn
        return _reg

    def emit(self, event: str, *args) -> None:
        for fn in self._handlers.get(event, []):
            fn(*args)

    async def close(self) -> None:
        self.closed = True


class TestWebRTCVideoChannel(unittest.TestCase):
    def test_resolve_video_source_and_direct_usb_cmd(self) -> None:
        usb_default = teleop_video.VideoSourceSpec(mode="usb", usb_device="/dev/video0", fps=60, bitrate_kbps=2500)
        self.assertEqual(teleop_video.resolve_video_source("", default=usb_default), usb_default)
        self.assertEqual(teleop_video.resolve_video_source("usb", default=usb_default), usb_default)
        self.assertEqual(teleop_video.resolve_video_source("none", default=usb_default).mode, "none")
        # Untrusted client requests must NOT inject arbitrary RTSP URLs or local paths.
        with self.assertRaises(ValueError):
            teleop_video.resolve_video_source("rtsp://cam.local:8554/live", default=usb_default)
        with self.assertRaises(ValueError):
            teleop_video.resolve_video_source("/dev/video9", default=usb_default)
        # Explicit internal/server-side resolution still supports RTSP URLs.
        rtsp_spec = teleop_video.resolve_video_source(
            "rtsp://cam.local:8554/live", default=usb_default, allow_client_rtsp=True
        )
        self.assertEqual(rtsp_spec.mode, "rtsp")
        self.assertEqual(rtsp_spec.rtsp_url, "rtsp://cam.local:8554/live")

        usb_cmd = teleop_video.build_annexb_cmd(usb_default)
        self.assertIn("-f", usb_cmd)
        self.assertIn("v4l2", usb_cmd)
        self.assertEqual(usb_cmd[-2:], ["h264", "pipe:1"])

    def test_video_hub_fans_out_to_multiple_viewers_and_primes_late_joiner(self) -> None:
        hub = teleop_video.VideoHub(teleop_video.VideoSourceSpec(mode="usb", usb_device="/dev/video0"))
        v1_pkts: list[bytes] = []
        v2_pkts: list[bytes] = []
        v3_pkts: list[bytes] = []
        v2_buf = [0]
        v3_allow = [False]

        def _send_v3(pkt: bytes) -> bool:
            if not v3_allow[0]:
                return False
            v3_pkts.append(pkt)
            return True

        # Register viewer 1 directly (without spawning real ffmpeg) and broadcast frame 1 (SPS+PPS+IDR)
        hub._subscribers["v1"] = teleop_video._VideoSubscriber("v1", v1_pkts.append, lambda: 0, needs_keyframe=True)
        au1 = teleop_video.AccessUnit(data=SPS_NAL + PPS_NAL + IDR_NAL, is_key=True, has_config=True)
        hub._broadcast_au(1, au1, 1_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v1_pkts), 1)

        # Late-joining viewer 2 arrives on P-frame 2 -> must wait for a real IDR keyframe
        hub._subscribers["v2"] = teleop_video._VideoSubscriber("v2", v2_pkts.append, lambda: v2_buf[0], needs_keyframe=True)
        au2 = teleop_video.AccessUnit(data=SLICE_NAL, is_key=False, has_config=False)
        hub._broadcast_au(2, au2, 17_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v1_pkts), 2)
        self.assertEqual(len(v2_pkts), 0)

        # IDR frame 3 without inline SPS/PPS -> viewer 2 gets primed with cached SPS+PPS + KEYFRAME+HAS_CONFIG
        au3 = teleop_video.AccessUnit(data=IDR_NAL, is_key=True, has_config=False)
        hub._broadcast_au(3, au3, 33_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v1_pkts), 3)
        self.assertEqual(len(v2_pkts), 1)
        flags_v2, fid_v2, *_ = teleop_video.HEADER_STRUCT.unpack_from(v2_pkts[0], 0)
        self.assertEqual(fid_v2, 3)
        self.assertTrue(flags_v2 & teleop_video.FLAG_KEYFRAME)
        self.assertTrue(flags_v2 & teleop_video.FLAG_HAS_CONFIG)
        self.assertTrue(v2_pkts[0][teleop_video.HEADER_BYTES:].startswith(SPS_NAL + PPS_NAL))

        # Backpressure on viewer 2 drops P-frame 4 and re-arms needs_keyframe; P-frame 5 is skipped too
        v2_buf[0] = teleop_video.MAX_BUFFERED_AMOUNT + 1
        hub._broadcast_au(4, au2, 50_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v1_pkts), 4)
        self.assertEqual(len(v2_pkts), 1)
        self.assertEqual(hub.frames_dropped_backpressure, 1)
        v2_buf[0] = 0
        hub._broadcast_au(5, au2, 66_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v1_pkts), 5)
        self.assertEqual(len(v2_pkts), 1)

        # Viewer 3 rejects send on IDR frame 6 -> stays needs_keyframe=True; viewer 2 resumes on frame 6
        hub._subscribers["v3"] = teleop_video._VideoSubscriber("v3", _send_v3, lambda: 0, needs_keyframe=True)
        hub._broadcast_au(6, au1, 83_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v2_pkts), 2)
        self.assertEqual(len(v3_pkts), 0)
        self.assertTrue(hub._subscribers["v3"].needs_keyframe)

        # Viewer 3 skips P-frame 7 and finally primes on IDR frame 8 once send succeeds
        hub._broadcast_au(7, au2, 100_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v3_pkts), 0)
        v3_allow[0] = True
        hub._broadcast_au(8, au1, 116_000, SPS_NAL, PPS_NAL)
        self.assertEqual(len(v3_pkts), 1)
        self.assertFalse(hub._subscribers["v3"].needs_keyframe)

    def test_video_datachannel_shares_single_hub_across_multiple_peers(self) -> None:
        async def _run() -> None:
            created_hubs: list = []

            class _StubHub:
                def __init__(self, source, *, wait_for_prev=None) -> None:
                    self.source = source
                    self.wait_for_prev = wait_for_prev
                    self._subs: dict[str, tuple] = {}
                    self.closed = False
                    created_hubs.append(self)

                @property
                def subscriber_count(self) -> int:
                    return len(self._subs)

                def subscribe(self, sub_id, send_bytes, get_buffered_amount) -> None:
                    self._subs[sub_id] = (send_bytes, get_buffered_amount)

                def remove_subscriber(self, sub_id) -> int:
                    self._subs.pop(sub_id, None)
                    return len(self._subs)

                async def unsubscribe(self, sub_id) -> None:
                    if self.remove_subscriber(sub_id) == 0:
                        self.closed = True

                async def close(self) -> None:
                    self._subs.clear()
                    self.closed = True

            async def _forward(payload):
                return 200, {"ok": True}

            closed_peers: list[str] = []

            async def _on_close(pid: str):
                closed_peers.append(pid)

            usb_src = teleop_video.VideoSourceSpec(mode="usb", usb_device="/dev/video0")
            registry = teleop_video.VideoHubRegistry()
            with mock.patch.object(teleop_video, "VideoHub", _StubHub):
                pc1, pc2 = _FakePC(), _FakePC()
                peer1 = teleop_webrtc.WebRTCTeleopPeer(
                    pc1, "viewer-1", _forward, _on_close,
                    video_source=usb_src, video_hubs=registry, handshake_timeout_s=0,
                )
                peer2 = teleop_webrtc.WebRTCTeleopPeer(
                    pc2, "viewer-2", _forward, _on_close,
                    video_source=usb_src, video_hubs=registry, handshake_timeout_s=0,
                )
                pc1.emit("datachannel", _FakeChannel("video"))
                pc2.emit("datachannel", _FakeChannel("video"))
                # Both viewers MUST share ONE VideoHub instance
                self.assertEqual(len(created_hubs), 1)
                self.assertEqual(created_hubs[0].subscriber_count, 2)

                # Closing viewer 1 leaves hub alive for viewer 2
                await peer1.close()
                self.assertEqual(created_hubs[0].subscriber_count, 1)
                self.assertFalse(created_hubs[0].closed)

                # Closing viewer 2 stops the shared hub
                await peer2.close()
                self.assertEqual(created_hubs[0].subscriber_count, 0)
                self.assertTrue(created_hubs[0].closed)
                self.assertEqual(closed_peers, ["viewer-1", "viewer-2"])

            # mode="none" must not create a video hub at all
            created_hubs.clear()
            pc3 = _FakePC()
            with mock.patch.object(teleop_video, "VideoHub", _StubHub):
                peer3 = teleop_webrtc.WebRTCTeleopPeer(
                    pc3, "viewer-none", _forward, _on_close,
                    video_source=teleop_video.VideoSourceSpec(mode="none"),
                    video_hubs=registry,
                    handshake_timeout_s=0,
                )
                pc3.emit("datachannel", _FakeChannel("video"))
                self.assertEqual(created_hubs, [])
                await peer3.close()

        asyncio.run(_run())

    def test_video_hub_registry_unsubscribe_resubscribe_chains_cleanly(self) -> None:
        async def _run() -> None:
            close_gate = asyncio.Event()
            created: list = []

            class _SlowCloseHub:
                def __init__(self, source, *, wait_for_prev=None) -> None:
                    self.source = source
                    self.wait_for_prev = wait_for_prev
                    self._subs: dict[str, tuple] = {}
                    self.closed = False
                    created.append(self)

                def subscribe(self, sub_id, send_bytes, get_buffered_amount) -> None:
                    self._subs[sub_id] = (send_bytes, get_buffered_amount)

                def remove_subscriber(self, sub_id) -> int:
                    self._subs.pop(sub_id, None)
                    return len(self._subs)

                async def close(self) -> None:
                    self._subs.clear()
                    if len(created) == 1:
                        await close_gate.wait()
                    self.closed = True

            src = teleop_video.VideoSourceSpec(mode="usb", usb_device="/dev/video0")
            reg = teleop_video.VideoHubRegistry()
            with mock.patch.object(teleop_video, "VideoHub", _SlowCloseHub):
                reg.subscribe(src, "v1", lambda _b: None, lambda: 0)
                # Start unsubscribing v1 (blocks on close_gate, simulating slow FFmpeg exit).
                unsub_task = asyncio.create_task(reg.unsubscribe(src, "v1"))
                await asyncio.sleep(0)
                # v2 subscribes while hub #1 is still closing: must get a NEW hub chained after hub #1.
                hub2 = reg.subscribe(src, "v2", lambda _b: None, lambda: 0)
                self.assertEqual(len(created), 2)
                self.assertIs(hub2, created[1])
                self.assertIsNotNone(hub2.wait_for_prev)
                self.assertFalse(hub2.wait_for_prev.done())

                close_gate.set()
                await unsub_task
                self.assertTrue(created[0].closed)
                self.assertTrue(hub2.wait_for_prev.done())
                self.assertFalse(hub2.closed)
                await reg.close_all()
                self.assertTrue(hub2.closed)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
