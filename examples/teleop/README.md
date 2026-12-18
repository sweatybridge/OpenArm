# Standalone Low-Latency Teleoperation (`examples/teleop`)

A self-contained teleoperation stack for driving an **SO-101** or **reBot B601-RS** follower arm from a browser-connected **SO-101 leader arm** over **Web Serial + WebRTC DataChannel + WebCodecs**.

It runs independently of `examples/host` — **no Postgres, no MediaMTX, no OpenCV, and no Pinocchio**.

## Data & Video Path

- **Shared Video (60 fps, multi-viewer, zero `<video>` jitter buffer):**
  `Host USB UVC camera (or RTSP) -> 1 shared FFmpeg VideoHub (Constrained Baseline, intra-refresh=1, sliced-threads=1, single-frame VBV -> Annex-B stdout) -> AnnexBSplitter -> N binary WebRTC DataChannels ("video") -> Browser WebCodecs VideoDecoder -> <canvas>`
  - Multiple browser tabs/operators can watch the same camera simultaneously with a single FFmpeg capture/encode process (and late joiners receive cached SPS/PPS on their first frame).
  - Set `REBOT_VIDEO_MODE=rtsp` and `REBOT_TELEOP_VIDEO_URL=rtsp://...` to pull an existing RTSP camera instead, or `REBOT_VIDEO_MODE=none` for control-only operation.
- **Exclusive Control (50 Hz, unordered UDP, one operator at a time):**
  `SO-101 Leader (USB) -> Chrome Web Serial (teleop.js) -> POST /teleop/start (exclusive lease) -> WebRTC DataChannel ("teleop", ordered=false, maxRetransmits=0) -> teleop_server.py (in-process TeleopManager + pure-NumPy IK/filtering) -> HTTP POST -> edge-rust / so101-edge`
  - Any viewer with a locally plugged-in calibrated SO-101 leader can click **Connect Leader** once the arm is free; releasing control keeps everyone's camera stream live so another operator can take over immediately.

## Quickstart (Local Python — Linux, Windows, macOS)

```bash
pip install -r examples/teleop/requirements.txt

# Dry-run UI check (REBOT_EXECUTE=0 allows viewing video but refuses arm motion):
python examples/teleop/app/teleop_server.py --port 8444

# Linux (direct V4L2 USB camera, default /dev/video0):
REBOT_EXECUTE=1 \
SO101_EDGE_URL=http://192.168.1.50:8082 \
REBOT_EDGE_URL=http://192.168.1.51:8081 \
python examples/teleop/app/teleop_server.py --port 8444
```

On **Windows** (PowerShell, native DirectShow capture — no Docker/WSL2 USB passthrough needed):

```powershell
# Find your camera name:
ffmpeg -list_devices true -f dshow -i dummy

$env:REBOT_EXECUTE="1"
$env:SO101_EDGE_URL="http://192.168.1.50:8082"
$env:REBOT_USB_DEVICE="USB Video Device"
python examples/teleop/app/teleop_server.py --port 8444
```

On **macOS** (`avfoundation`, list devices with `ffmpeg -f avfoundation -list_devices true -i ""`):

```bash
REBOT_EXECUTE=1 SO101_EDGE_URL=http://192.168.1.50:8082 REBOT_USB_DEVICE=0 \
python examples/teleop/app/teleop_server.py --port 8444
```

Open `http://localhost:8444` in Chrome or Edge (Web Serial + WebCodecs work over plain HTTP on `localhost`; pass `--cert` and `--key` for HTTPS over LAN/WAN).

## Leader Calibration (Zero-Config via EEPROM)

No calibration JSON files are needed on client or server for any SO-101 leader calibrated with `so101-edge calibrate` or LeRobot:

- On connect, `teleop.js` reads `min_position_limit` and `max_position_limit` (STS3215 EEPROM addrs `9..12`) from **all 6 servos (`IDs 1..6`)** in one `SYNC_READ`.
- **Uncalibrated leaders are rejected** (factory-default `0..4095`, span `< 100` ticks, hardware error flag, or missing servo reply) so un-homed joints cannot produce warped kinematics on B601 or wrap around `0 / 4095`.
- Because calibration lives in each leader arm's EEPROM, different operators can swap in different physical SO-101 leaders without changing server configuration.
- Joints `1..5` use each servo's hardware-applied EEPROM `homing_offset`; gripper (`id: 6`) maps its EEPROM `[range_min, range_max]` linearly to `[0.0, 1.5]` rad.

## Safety Guarantees

- **Multi-viewer camera, exclusive control lease & deadman watchdog**: Multiple clients can view the live camera simultaneously, while only one operator holds control of an arm at a time. Both `examples/edge-rust` and `examples/so101-edge` hold an exclusive lease and stop/hold the arm automatically if frames pause longer than `watchdog_ms` (default 250 ms). Do not run `examples/host` planner executions against the same arm concurrently.
- **Pose-match gate & deadman clutch**: SO-101→SO-101 waits until the leader matches the follower pose within `0.15 rad` (or uses `relative_clutch`), and SO-101→B601 requires holding **Space** (or press-and-hold **Hold Clutch**) for relative Cartesian retargeting.
- **Gentle return home on every stop**: Releasing control (**Disconnect Leader**), idle timeout, or pressing **Esc** / **E-Stop** (available to any viewer) stops teleop immediately and gently returns B601 home while holding the current gripper jaw position before disabling torque (matching agent mode so the arm never drops under gravity).

## Tests

```bash
cd examples/teleop
python3 -m unittest discover -s tests -p "test_*.py" -v
```
