#!/usr/bin/env python3
"""Comprehensive offline verification suite for P0 & P1 hardening (hflow lessons).

Covers:
- P0 foundation: strict bool-rejecting finite numeric guards (field_guards.py)
- P0.1: hardened media subprocess runner, pixel budgets, operational-vs-media stderr
- P0.2: H.264 Annex B NAL/slice inspection (AUD, SPS/PPS, B-slice, EPB), clean GOP chains
- P0.3: leak-proof VLM wire boundary, strict JSON parsing, magic-byte sniffing, black frames
- P1.1: oracle evidence/verdict separation, declarative Gate, 3-state status, NaN fail-closed
- P1.2: canonical MCAP v0 writer/reader, Foxglove CompressedVideo, topic-group chunking, doctor CLI
- P1.3: capture_server MIME allowlist, nosniff/CSP headers, path containment, streaming body cap
"""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
HOST_DIR = TESTS_DIR.parent
APP_DIR = HOST_DIR / "lib"
for _sub in ("lib", "gateway", "cli"):
    _p = str(HOST_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
SUBSTRATE_DIR = HOST_DIR / "substrate"
for _p in (str(APP_DIR), str(SUBSTRATE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
from aiohttp import web

import capture_server
import extract
import field_guards
import ingest
import mcap_export
import media_safety
import oracle
import vlm_boundary


# ---------------------------------------------------------------------------
# Synthetic H.264 Annex B NAL builders (bit-exact Exp-Golomb slice headers)
# ---------------------------------------------------------------------------

def _encode_ue_bits(values: list[int]) -> bytes:
    bits: list[int] = []
    for val in values:
        code = val + 1
        bit_len = code.bit_length()
        leading_zeros = bit_len - 1
        bits.extend([0] * leading_zeros)
        for shift in range(bit_len - 1, -1, -1):
            bits.append((code >> shift) & 1)
    while len(bits) % 8 != 0:
        bits.append(0)
    out = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for b in bits[i:i + 8]:
            byte = (byte << 1) | b
        out.append(byte)
    return bytes(out)


def _make_au(
    *,
    aud: bool = True,
    sps: bool = False,
    pps: bool = False,
    idr: bool = False,
    slice_type: int = 2,  # 0=P, 1=B, 2=I
    with_epb: bool = False,
) -> bytes:
    parts: list[bytes] = []
    if aud:
        parts.append(b"\x00\x00\x00\x01\x09\xf0")
    if sps:
        parts.append(b"\x00\x00\x00\x01\x67\x42\xc0\x1e\xd9\x00\xa0\x47\xfe\xc8")
    if pps:
        parts.append(b"\x00\x00\x00\x01\x68\xce\x3c\x80")
    nal_hdr = b"\x65" if idr else b"\x41"
    rbsp = _encode_ue_bits([0, slice_type, 0])
    if with_epb:
        # Insert 0x00 0x00 0x03 emulation prevention sequence after first_mb=0 / slice_type
        rbsp = b"\x00\x00\x03" + rbsp
        # Wait: prepend 16 leading zeros would change ue(v); test EPB inside payload:
        # Encode first_mb_in_slice=15 (000010000 -> 0x08, ...) or place 0x00 0x00 0x03
        # inside multi-byte Exp-Golomb: first_mb_in_slice = 0 (1), slice_type = 1 (010),
        # so rbsp starts 0b1010_0000 = 0xA0. Better: test EPB via direct helper test too.
        rbsp = _encode_ue_bits([0, slice_type, 0])
    parts.append(b"\x00\x00\x00\x01" + nal_hdr + rbsp + b"\x80")
    return b"".join(parts)


def _encode_jpeg(rgb_value: int, width: int = 64, height: int = 48) -> bytes:
    img = np.full((height, width, 3), rgb_value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


class TestFieldGuards(unittest.TestCase):
    def test_rejects_bool_everywhere(self):
        for fn in (
            field_guards.require_int,
            field_guards.require_finite_float,
            field_guards.require_positive_float,
            field_guards.require_non_negative_float,
        ):
            with self.assertRaises(ValueError):
                fn(True, "x")
            with self.assertRaises(ValueError):
                fn(False, "x")
        self.assertFalse(field_guards.is_finite_number(True))
        self.assertFalse(field_guards.is_finite_number(False))

    def test_rejects_non_finite_and_giant_int_overflow(self):
        for bad in (float("nan"), float("inf"), float("-inf"), 10**400, -10**400, "1.0", None):
            self.assertFalse(field_guards.is_finite_number(bad))
            with self.assertRaises(ValueError):
                field_guards.require_finite_float(bad, "x")

    def test_ranges(self):
        self.assertEqual(field_guards.require_int_in_range(5, "n", minimum=1, maximum=10), 5)
        with self.assertRaises(ValueError):
            field_guards.require_int_in_range(0, "n", minimum=1)
        with self.assertRaises(ValueError):
            field_guards.require_positive_float(0.0, "p")
        self.assertEqual(field_guards.require_non_negative_float(0, "z"), 0.0)


class TestMediaSafety(unittest.TestCase):
    def test_run_media_command_basic_and_stderr_hidden_in_repr(self):
        res = media_safety.run_media_command(
            [sys.executable, "-c", "import sys; sys.stdout.write('ok'); sys.stderr.write('SECRET_PATH')"],
            timeout_s=5.0,
        )
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout, b"ok")
        self.assertEqual(res.stderr, b"SECRET_PATH")
        self.assertNotIn("SECRET_PATH", repr(res))

    def test_run_media_command_stdin_devnull(self):
        # Reading stdin must immediately return EOF rather than hanging.
        res = media_safety.run_media_command(
            [sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"],
            timeout_s=5.0,
        )
        self.assertEqual(res.stdout.strip(), b"0")

    def test_run_media_command_timeout_kills_process(self):
        with self.assertRaises(media_safety.MediaToolError):
            media_safety.run_media_command(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                timeout_s=0.25,
            )

    def test_run_media_command_stdout_cap_kills_process(self):
        with self.assertRaises(media_safety.MediaToolError):
            media_safety.run_media_command(
                [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'x' * 200000)"],
                timeout_s=5.0,
                max_stdout_bytes=4096,
            )

    def test_operational_stderr_takes_precedence_over_media_markers(self):
        self.assertFalse(media_safety.media_input_was_rejected("No such file or directory: corrupt.mp4"))
        self.assertFalse(media_safety.media_input_was_rejected("No space left on device (truncated)"))
        self.assertFalse(media_safety.media_input_was_rejected("Cannot allocate memory: Invalid NAL unit"))
        self.assertTrue(media_safety.media_input_was_rejected("moov atom not found"))
        self.assertTrue(media_safety.media_input_was_rejected("Invalid data found when processing input"))
        self.assertFalse(media_safety.media_input_was_rejected("unknown weird warning"))

    def test_pixel_budget_and_x264_params(self):
        self.assertEqual(media_safety.validate_frame_dimensions(1920, 1080), (1920, 1080))
        with self.assertRaises(media_safety.UnsupportedVideo):
            media_safety.validate_frame_dimensions(10000, 10000)
        with self.assertRaises(ValueError):
            media_safety.validate_frame_dimensions(True, 100)  # type: ignore[arg-type]
        self.assertEqual(media_safety.ffmpeg_decoder_maximum_pixels(1000), 2000)
        self.assertEqual(
            media_safety.ffmpeg_decoder_maximum_pixels(2**30),
            media_safety.FFMPEG_MAX_PIXELS_INT32_CAP,
        )
        self.assertEqual(
            media_safety.canonical_x264_params(60),
            "keyint=60:min-keyint=60:scenecut=0:bframes=0:repeat-headers=1:aud=1",
        )

    def test_h264_inspection_and_epb_stripping(self):
        idr_au = _make_au(aud=True, sps=True, pps=True, idr=True, slice_type=2)
        info = media_safety.inspect_h264_access_unit(idr_au)
        self.assertTrue(info.starts_with_aud)
        self.assertTrue(info.is_idr)
        self.assertTrue(info.has_parameter_sets)
        self.assertFalse(info.has_b_slice)
        self.assertEqual(info.slice_types, (2,))

        p_au = _make_au(aud=True, idr=False, slice_type=0)
        p_info = media_safety.inspect_h264_access_unit(p_au)
        self.assertFalse(p_info.is_idr)
        self.assertFalse(p_info.has_b_slice)
        self.assertEqual(p_info.slice_types, (0,))

        b_au = _make_au(aud=False, idr=False, slice_type=1)
        b_info = media_safety.inspect_h264_access_unit(b_au)
        self.assertFalse(b_info.starts_with_aud)
        self.assertTrue(b_info.has_b_slice)
        self.assertEqual(b_info.slice_types, (1,))

        # Emulation prevention byte removal (0x00 0x00 0x03 -> 0x00 0x00)
        self.assertEqual(
            media_safety._strip_emulation_prevention_bytes(b"\x00\x00\x03\x01\x02"),
            b"\x00\x00\x01\x02",
        )

        # ensure_aud_prefix and stream splitting
        fixed_b = media_safety.ensure_aud_prefix(b_au)
        self.assertTrue(media_safety.inspect_h264_access_unit(fixed_b).starts_with_aud)
        self.assertEqual(media_safety.ensure_aud_prefix(fixed_b), fixed_b)
        split = media_safety.split_h264_access_units(idr_au + p_au)
        self.assertEqual(len(split), 2)

    def test_cleanly_decoded_frame_indices(self):
        # 10 frames, keyframes at 2 and 6; frames 0,1 are mid-GOP prefix; frame 4 dropped
        clean = media_safety.cleanly_decoded_frame_indices(
            frame_count=10,
            keyframe_indices=[2, 6],
            decoded_indices=[0, 1, 2, 3, 5, 6, 7, 8, 9],
        )
        # 0,1 excluded (before first keyframe); 5 excluded (4 dropped in same GOP); 6..9 clean
        self.assertEqual(clean, {2, 3, 6, 7, 8, 9})

    def test_black_frame_detection_and_atomic_write(self):
        black_jpg = _encode_jpeg(16)  # studio-black floor
        lit_jpg = _encode_jpeg(120)
        is_blk, share_blk = media_safety.check_encoded_image_black(black_jpg)
        is_lit, share_lit = media_safety.check_encoded_image_black(lit_jpg)
        self.assertTrue(is_blk)
        self.assertGreaterEqual(share_blk, 0.98)
        self.assertFalse(is_lit)
        self.assertLess(share_lit, 0.05)

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "out.bin"
            media_safety.atomic_write_bytes(target, b"hello")
            self.assertEqual(target.read_bytes(), b"hello")
            self.assertEqual(list(Path(td).iterdir()), [target])


class TestVlmBoundary(unittest.TestCase):
    def test_strict_json_rejects_duplicates_nan_inf_overflow_and_size(self):
        with self.assertRaises(vlm_boundary.VlmBoundaryError):
            vlm_boundary.strict_json_loads('{"a": 1, "a": 2}')
        for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e400}'):
            with self.assertRaises(vlm_boundary.VlmBoundaryError):
                vlm_boundary.strict_json_loads(bad)
        with self.assertRaises(json.JSONDecodeError):
            vlm_boundary.strict_json_loads('{"x": ')
        secret = "TOP_SECRET_PAYLOAD"
        with self.assertRaises(vlm_boundary.VlmBoundaryError) as ctx:
            vlm_boundary.strict_json_loads(json.dumps({"s": secret * 20}), max_bytes=32)
        self.assertNotIn(secret, str(ctx.exception))

    def test_sniff_image_mime(self):
        self.assertEqual(vlm_boundary.sniff_image_mime(_encode_jpeg(80)), "image/jpeg")
        self.assertEqual(vlm_boundary.sniff_image_mime(b"\x89PNG\r\n\x1a\nxxxx"), "image/png")
        self.assertEqual(vlm_boundary.sniff_image_mime(b"RIFF1234WEBPxxxx"), "image/webp")
        with self.assertRaises(vlm_boundary.VlmBoundaryError):
            vlm_boundary.sniff_image_mime(b"<svg xmlns='http://www.w3.org/2000/svg'/>")
        with self.assertRaises(vlm_boundary.VlmBoundaryError):
            vlm_boundary.sniff_image_mime(b"\xff\xd8\xff" + b"0" * 100, max_bytes=16)

    def test_retry_after_and_structured_reply(self):
        self.assertEqual(vlm_boundary.parse_retry_after("5"), 5.0)
        self.assertEqual(vlm_boundary.parse_retry_after("9999"), vlm_boundary.MAX_RETRY_AFTER_S)
        self.assertEqual(vlm_boundary.parse_retry_after("-5"), 0.0)
        self.assertEqual(
            vlm_boundary.compute_retry_delay(0, retry_after_header="3.5"),
            3.5,
        )

        good_env = json.dumps({
            "model": "qwen-vl",
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": True},
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": '```json\n{"ok": true, "score": 0.9}\n```'},
            }],
        })
        out = vlm_boundary.parse_structured_vlm_reply(good_env)
        self.assertIsInstance(out, vlm_boundary.ParsedVlmOutcome)
        assert isinstance(out, vlm_boundary.ParsedVlmOutcome)
        self.assertEqual(out.payload, {"ok": True, "score": 0.9})
        self.assertEqual(out.usage, {"prompt_tokens": 100, "completion_tokens": 20})

        refusal_env = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": "", "refusal": "cannot comply"}}],
        })
        ref = vlm_boundary.parse_structured_vlm_reply(refusal_env)
        self.assertIsInstance(ref, vlm_boundary.UnparsedVlmOutcome)
        assert isinstance(ref, vlm_boundary.UnparsedVlmOutcome)
        self.assertEqual(ref.reason, "model_refusal")

    def test_black_frame_message_inspection(self):
        black_b64 = base64.b64encode(_encode_jpeg(10)).decode("ascii")
        lit_b64 = base64.b64encode(_encode_jpeg(140)).decode("ascii")
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{lit_b64}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{black_b64}"}},
                ],
            }
        ]
        findings = vlm_boundary.inspect_messages_for_black_frames(msgs)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["issue"], "black_frame")
        self.assertEqual(findings[0]["part_index"], 1)


class TestOracleAndExtractP11(unittest.TestCase):
    def test_telemetry_quality_withholds_verdict_keys_on_zero_measurable_steps(self):
        # All NaN or dt <= 0 -> measurable_step_count == 0, verdict keys omitted!
        bad_samples = [
            {"t": 0.0, "meas": [float("nan"), 0.0]},
            {"t": 0.0, "meas": [0.1, 0.0]},
            {"t": -0.1, "meas": [0.2, 0.0]},
        ]
        tq = oracle.telemetry_quality(bad_samples, velocity_limit=2.0)
        self.assertEqual(tq["measurable_step_count"], 0)
        self.assertNotIn("max_abs_velocity", tq)
        self.assertNotIn("velocity_violation_pct", tq)

        good_samples = [
            {"t": 0.0, "meas": [0.0, 0.0]},
            {"t": 0.5, "meas": [0.5, 0.0]},  # 1.0 rad/s
            {"t": 1.0, "meas": [2.0, 0.0]},  # 3.0 rad/s (> 2.0)
        ]
        tq_good = oracle.telemetry_quality(good_samples, velocity_limit=2.0)
        self.assertEqual(tq_good["measurable_step_count"], 2)
        self.assertAlmostEqual(tq_good["max_abs_velocity"], 3.0)
        self.assertAlmostEqual(tq_good["velocity_violation_pct"], 50.0)

    def test_extract_joint_speeds_fail_closed_on_nan_and_zero_dt(self):
        samples = [
            {"t": 0.0, "meas": [0.0, 0.0]},
            {"t": 0.5, "meas": [float("nan"), 0.0]},  # corrupted at midpoint!
            {"t": 1.0, "meas": [0.0, 0.0]},
            {"t": 1.5, "meas": [0.0, 0.0]},
            {"t": 2.0, "meas": [0.0, 0.0]},
        ]
        choice = extract.select_hold_frame([0.5, 1.5], samples, {"t_start": 0.0, "t_end": 2.0})
        self.assertIsNotNone(choice)
        # Must pick t=1.5 (genuinely still) over t=0.5 (corrupted NaN neighborhood)
        self.assertAlmostEqual(choice["t"], 1.5)
        self.assertAlmostEqual(choice["score"], 0.0)

    def test_gate_asymmetric_conjunction_and_abstention(self):
        with self.assertRaises(ValueError):
            oracle.Gate(name="empty", accept_when=())
        with self.assertRaises(ValueError):
            oracle.Threshold(metric="x", maximum=float("nan"))
        with self.assertRaises(ValueError):
            oracle.Threshold(metric="x", maximum=True)  # type: ignore[arg-type]

        gate = oracle.Gate(
            name="bench-accept",
            accept_when=(
                oracle.Threshold(metric="max_pixel_error_mm", maximum=15.0),
                oracle.Threshold(metric="telemetry/max_abs_velocity", maximum=2.0),
            ),
            quarantine_when=(
                oracle.Threshold(metric="witness_drift_px", minimum=10.0),
            ),
            quarantine_tags=("stale-camera",),
        )

        # Missing telemetry velocity -> abstain with gate-unevaluated tag
        abstained = oracle.evaluate_gate(gate, {"max_pixel_error_mm": 5.0})
        self.assertIsInstance(abstained, oracle.GateAbstained)
        assert isinstance(abstained, oracle.GateAbstained)
        self.assertIn("gate-unevaluated:telemetry/max_abs_velocity", abstained.tags)

        # Failed pixel error -> definitive reject EVEN IF telemetry velocity is missing
        rejected = oracle.evaluate_gate(gate, {"max_pixel_error_mm": 40.0})
        self.assertIsInstance(rejected, oracle.GateDecided)
        assert isinstance(rejected, oracle.GateDecided)
        self.assertFalse(rejected.accepted)
        self.assertFalse(rejected.quarantined)

        # Quarantine fires immediately even when accept_when metrics are missing
        quarantined = oracle.evaluate_gate(gate, {"witness_drift_px": 18.0})
        self.assertIsInstance(quarantined, oracle.GateDecided)
        assert isinstance(quarantined, oracle.GateDecided)
        self.assertTrue(quarantined.quarantined)
        self.assertIn("stale-camera", quarantined.tags)

        # Clean pass
        accepted = oracle.evaluate_gate(
            gate, {"max_pixel_error_mm": 4.0, "telemetry/max_abs_velocity": 1.2}
        )
        self.assertIsInstance(accepted, oracle.GateDecided)
        assert isinstance(accepted, oracle.GateDecided)
        self.assertTrue(accepted.accepted)

    def test_episode_status_three_state_and_nan_attribution(self):
        self.assertEqual(oracle.episode_status([]), "unverified")
        self.assertEqual(oracle.episode_status([{"status": "abstained"}]), "unverified")
        self.assertEqual(oracle.episode_status([{"status": "ok"}]), "ok")
        self.assertEqual(
            oracle.episode_status([{"status": "ok"}, {"status": "abstained"}]),
            "unverified",
        )
        self.assertEqual(
            oracle.episode_status([{"status": "ok"}], quarantined=True),
            "quarantined",
        )
        # NaN in oracle doc fails closed
        nan_verdict = oracle.attribute({"holds": [{"pixel_error_mm": float("nan")}]})
        self.assertTrue(any(p["kind"] == "non-finite-telemetry" for p in nan_verdict["problems"]))


class TestMcapExportAndDoctorP12(unittest.TestCase):
    def test_canonical_export_and_doctor_clean(self):
        base_ns = 1_700_000_000_000_000_000
        cam_frames = [
            (base_ns + 0, _make_au(aud=True, sps=True, pps=True, idr=True, slice_type=2)),
            (base_ns + 33_333_333, _make_au(aud=True, idr=False, slice_type=0)),
            (base_ns + 66_666_667, _make_au(aud=True, idr=False, slice_type=0)),
        ]
        telemetry = [
            {"t": i * 0.02, "cmd": [0.0] * 7, "meas": [0.0] * 7}
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ep001.mcap"
            info = mcap_export.export_bench_episode(
                out,
                episode_id="ep-001",
                telemetry_samples=telemetry,
                camera_streams={"front": cam_frames},
                rig_doc={"device": "test-cam", "method": "base-marker"},
                oracle_doc={"layer": "none", "problems": [], "confidence": "high"},
                base_time_ns=base_ns,
            )
            self.assertEqual(info["groups"]["/camera/front/video"], mcap_export.GROUP_CAMERAS)
            self.assertEqual(info["groups"]["/arm/joint_state"], mcap_export.GROUP_STATE)
            self.assertEqual(info["attachments"], 2)

            rep = mcap_export.doctor([out])
            self.assertTrue(rep.ok, f"unexpected findings: {rep.to_dict()}")
            self.assertEqual(mcap_export.main(["doctor", str(out)]), mcap_export.EXIT_CLEAN)

    def test_topic_group_bulk_separation(self):
        base_ns = 1_700_000_000_000_000_000
        topics = [
            mcap_export.TopicSpec(
                topic="/arm/state",
                schema_name="rebot.State",
                schema_encoding="jsonschema",
                schema_data=b"{}",
                message_encoding="json",
            ),
            mcap_export.TopicSpec(
                topic="/sensor/depth_blob",
                schema_name="rebot.Depth",
                schema_encoding="raw",
                schema_data=b"",
                message_encoding="raw",
            ),
        ]
        msgs = [
            mcap_export.TopicMessage("/arm/state", base_ns, b'{"q":0}'),
            mcap_export.TopicMessage("/sensor/depth_blob", base_ns, b"\x00" * 20_000),
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bulk.mcap"
            info = mcap_export.write_canonical_mcap(
                out, episode_id="ep-bulk", topics=topics, messages=msgs
            )
            self.assertEqual(info["groups"]["/arm/state"], mcap_export.GROUP_STATE)
            self.assertEqual(info["groups"]["/sensor/depth_blob"], mcap_export.GROUP_BULK)
            self.assertEqual(info["chunks"], 2)  # state and bulk never share a chunk
            self.assertTrue(mcap_export.doctor([out]).ok)

    def test_doctor_detects_h264_violations_and_caps_details(self):
        base_ns = 1_700_000_000_000_000_000
        # 5 bad frames: first is non-IDR (starts mid-GOP), all missing AUD and carrying B-slices
        bad_frames = [
            (base_ns + i * 33_333_333, _make_au(aud=False, idr=False, slice_type=1))
            for i in range(5)
        ]
        # Plus an IDR missing SPS/PPS
        bad_frames.append(
            (base_ns + 5 * 33_333_333, _make_au(aud=True, sps=False, pps=False, idr=True, slice_type=2))
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad_video.mcap"
            mcap_export.export_bench_episode(
                out,
                episode_id="ep-bad",
                camera_streams={"front": bad_frames},
                base_time_ns=base_ns,
            )
            rep = mcap_export.doctor([out])
            self.assertFalse(rep.ok)
            codes = {f.code for f in rep.files[0].findings}
            self.assertIn("video-stream-starts-mid-gop", codes)
            self.assertIn("video-not-aud-delimited", codes)
            self.assertIn("video-b-picture", codes)
            self.assertIn("video-keyframe-missing-parameter-sets", codes)
            # 5 B-frames -> 3 emitted + 2 suppressed
            self.assertEqual(rep.files[0].suppressed_counts.get("video-b-picture"), 2)
            self.assertEqual(mcap_export.main(["doctor", str(out)]), mcap_export.EXIT_FINDINGS)

            # Corrupt CRC -> unreadable
            data = bytearray(out.read_bytes())
            data[-15] ^= 0xFF
            corrupt = Path(td) / "corrupt.mcap"
            corrupt.write_bytes(bytes(data))
            c_rep = mcap_export.doctor([corrupt])
            self.assertFalse(c_rep.ok)
            self.assertEqual(c_rep.files[0].findings[0].code, "unreadable")

            # Missing path -> exit code 2
            self.assertEqual(
                mcap_export.main(["doctor", str(Path(td) / "does_not_exist.mcap")]),
                mcap_export.EXIT_USAGE_ERROR,
            )


class TestHttpAndPathHardeningP13(unittest.TestCase):
    def test_inline_mime_allowlist_and_security_headers(self):
        ctype_jpg, hdrs_jpg, forced_jpg = capture_server.safe_media_response_meta("frame.jpg")
        self.assertEqual(ctype_jpg, "image/jpeg")
        self.assertFalse(forced_jpg)
        self.assertEqual(hdrs_jpg["X-Content-Type-Options"], "nosniff")
        self.assertIn("sandbox", hdrs_jpg["Content-Security-Policy"])

        for dangerous in ("payload.html", "vector.svg", "page.xhtml", "script.js"):
            ctype, hdrs, forced = capture_server.safe_media_response_meta(dangerous)
            self.assertEqual(ctype, "application/octet-stream", f"{dangerous} must not serve inline")
            self.assertTrue(forced)
            self.assertIn("attachment;", hdrs["Content-Disposition"])
            self.assertEqual(hdrs["X-Content-Type-Options"], "nosniff")
            self.assertIn("sandbox", hdrs["Content-Security-Policy"])

    def test_resolve_contained_file_and_ingest_segment_path(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            outside = Path(td) / "outside.txt"
            root.mkdir()
            inside = root / "ok.mp4"
            inside.write_bytes(b"data")
            outside.write_bytes(b"secret")

            self.assertEqual(capture_server.resolve_contained_file(root, "ok.mp4"), inside.resolve())
            self.assertIsNone(capture_server.resolve_contained_file(root, "..", "outside.txt"))
            self.assertIsNone(capture_server.resolve_contained_file(root, "missing.mp4"))

            self.assertEqual(ingest._safe_segment_path(root, "ok.mp4"), inside.resolve())
            with self.assertRaises(ValueError):
                ingest._safe_segment_path(root, "../outside.txt")
            with self.assertRaises(ValueError):
                ingest._safe_segment_path(root, "missing.mp4")

    def test_bounded_stream_proxy_blocks_chunked_overflow(self):
        class FakePayload:
            def __init__(self, chunks):
                self._chunks = list(chunks)

            async def readany(self):
                return self._chunks.pop(0) if self._chunks else b""

            async def readline(self, *, max_line_length=None):
                assert max_line_length == 1024
                return self._chunks.pop(0) if self._chunks else b""

            def unread_data(self, data):
                self._chunks.insert(0, data)

        def _run_sync(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            raise AssertionError("coroutine unexpectedly yielded")

        async def _run():
            proxy = capture_server._BoundedStreamProxy(FakePayload([b"1234", b"5678", b"90"]), max_bytes=8)
            self.assertEqual(await proxy.readline(max_line_length=1024), b"1234")
            proxy.unread_data(b"34")  # push back 2 bytes -> seen=2
            self.assertEqual(await proxy.readany(), b"34")  # seen=4
            self.assertEqual(await proxy.readany(), b"5678")  # seen=8 (exact limit OK)
            with self.assertRaises(web.HTTPRequestEntityTooLarge):
                await proxy.readany()  # seen=10 > 8 -> 413!

        _run_sync(_run())


class TestBatchValidationHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script_path = HOST_DIR.parent.parent / "skills" / "batch-validation" / "scripts" / "extract_and_bundle.py"
        spec = importlib.util.spec_from_file_location("batch_extract_and_bundle", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.mod = mod

    def test_analyze_motion_survives_nan_and_stalled_clock(self):
        stalled = {
            "samples": [
                {"t": 1.0, "cmd": [0.0] * 7, "meas": [float("nan")] * 7},
                {"t": 1.0, "cmd": [0.0] * 7, "meas": [0.0] * 7},
                {"t": 1.0, "cmd": [0.0] * 7, "meas": [0.0] * 7},
                {"t": 1.0, "cmd": [0.0] * 7, "meas": [0.0] * 7},
                {"t": 1.0, "cmd": [0.0] * 7, "meas": [0.0] * 7},
                {"t": 1.0, "cmd": [0.0] * 7, "meas": [0.0] * 7},
            ]
        }
        motion = self.mod.analyze_motion(stalled)
        self.assertEqual(motion["measurable_step_count"], 0)
        self.assertNotIn("acc_meas_max_rads2", motion)
        self.assertNotIn("jerk_cmd_max_rads3", motion)
        # Strict JSON must never emit NaN/Infinity
        parsed = vlm_boundary.strict_json_loads(self.mod.dump_strict_json(motion))
        self.assertEqual(parsed["measurable_step_count"], 0)

    def test_analyze_motion_skips_startup_breakaway_and_reports_diagnostics(self):
        # 1.0 s smooth trajectory (51 samples @ 50 Hz) with a large stiction
        # breakaway impulse at t=0.04 s that must be excluded from steady-state
        # acc_meas_max / jerk_meas_max, plus per-joint vel and rx_t diagnostics.
        samples = []
        for i in range(51):
            t = i * 0.02
            q0 = 0.2 * t
            meas0 = q0 + (0.04 if i == 2 else 0.0)  # breakaway spike at t=0.04s
            rx_jitter = 0.002 if (i % 2 == 1) else 0.0
            samples.append({
                "t": t,
                "cmd": [q0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.9],
                "meas": [meas0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.9],
                "vel": [0.25 if i == 10 else 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "rx_t": [t + rx_jitter] * 7,
            })
        motion = self.mod.analyze_motion({"samples": samples})
        self.assertEqual(motion.get("startup_skip_s"), 0.20)
        self.assertGreaterEqual(motion["acc_meas_max_t"], 0.20)
        self.assertGreaterEqual(motion["jerk_meas_max_t"], 0.20)
        self.assertLess(motion["acc_meas_max_rads2"], 1.0)
        self.assertLess(motion["jerk_meas_max_rads3"], 10.0)
        self.assertAlmostEqual(motion["vel_hw_max_rads"], 0.25, places=3)
        self.assertAlmostEqual(motion["rx_dt_jitter_max_ms"], 2.0, places=2)

    def test_batch_gate_three_state_outcomes(self):
        # Smooth 50 Hz trajectory -> ok + accepted
        smooth_samples = [
            {
                "t": i * 0.02,
                "cmd": [0.01 * i, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "meas": [0.01 * i, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
            for i in range(15)
        ]
        tel_ok = {"samples": smooth_samples}
        motion_ok = self.mod.analyze_motion(tel_ok)
        ev_ok = self.mod.evaluate_batch_run_gate(
            {"holds": []}, tel_ok, motion_ok, video_metrics={"black_frame_pct": 0.0}
        )
        self.assertEqual(ev_ok["status"], "ok")
        self.assertEqual(ev_ok["gate"]["decision"], "accepted")

        # Dead camera (>=20% black panels) -> quarantined
        ev_black = self.mod.evaluate_batch_run_gate(
            {"holds": []}, tel_ok, motion_ok, video_metrics={"black_frame_pct": 50.0}
        )
        self.assertEqual(ev_black["status"], "quarantined")
        self.assertEqual(ev_black["gate"]["decision"], "quarantined")

        # Empty telemetry -> unverified (abstained with gate-unevaluated tag)
        ev_empty = self.mod.evaluate_batch_run_gate(
            {"holds": []}, {"samples": []}, self.mod.analyze_motion({"samples": []})
        )
        self.assertEqual(ev_empty["status"], "unverified")
        self.assertEqual(ev_empty["gate"]["decision"], "abstained")
        self.assertTrue(any(t.startswith("gate-unevaluated:") for t in ev_empty["gate"]["tags"]))

    def test_p1_capture_server_calib_traversal_and_non_loopback_execute_auth(self):
        import capture_server
        from aiohttp import web

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            calib_dir = root / "calib"
            calib_dir.mkdir()
            valid = calib_dir / "phone.json"
            valid.write_text("{}", encoding="utf-8")
            outside = root / "secret.json"
            outside.write_text("{}", encoding="utf-8")
            fake_app = {"calib": calib_dir, "calib_file": ""}

            self.assertEqual(capture_server.resolve_calibration(fake_app, "phone.json"), valid.resolve())
            for bad in ("../secret.json", str(outside), "/etc/passwd", "sub/phone.json"):
                with self.assertRaises(web.HTTPBadRequest):
                    capture_server.resolve_calibration(fake_app, bad)

        # Non-loopback --execute without --token or --allow-no-token must fail closed (exit code 2).
        prev_tok = os.environ.pop("REBOT_TOKEN", None)
        prev_allow = os.environ.pop("REBOT_ALLOW_NO_TOKEN", None)
        try:
            rc = capture_server.main(["--host", "0.0.0.0", "--execute"])
            self.assertEqual(rc, 2)
        finally:
            if prev_tok is not None:
                os.environ["REBOT_TOKEN"] = prev_tok
            if prev_allow is not None:
                os.environ["REBOT_ALLOW_NO_TOKEN"] = prev_allow


class TestPlannerStartupAuth(unittest.TestCase):
    def test_planner_refuses_non_loopback_execute_without_token(self):
        import planner_server
        with self.assertRaises(RuntimeError):
            planner_server._validate_startup_auth("0.0.0.0", True, "", False)
        planner_server._validate_startup_auth("127.0.0.1", True, "", False)
        planner_server._validate_startup_auth("0.0.0.0", True, "secret", False)
        planner_server._validate_startup_auth("0.0.0.0", False, "", False)
        planner_server._validate_startup_auth("0.0.0.0", True, "", True)

    def test_prepend_dwell_caps_start_delay(self):
        import so101_ik
        traj = {"control_hz": 50, "waypoints": [{"t": 0.0, "q": [0.0]*6}, {"t": 0.1, "q": [0.0]*6}]}
        with self.assertRaises(ValueError):
            so101_ik.prepend_dwell(traj, 121.0)
        with self.assertRaises(ValueError):
            so101_ik.prepend_dwell(traj, -1.0)
        with self.assertRaises(ValueError):
            so101_ik.prepend_dwell(traj, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
