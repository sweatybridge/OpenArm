# Standalone Low-Latency Teleoperation (`examples/teleop`)

A self-contained teleoperation stack for driving an **SO-101** or **reBot B601-RS** follower arm from a browser-connected **SO-101 leader arm** over **Web Serial + WebRTC DataChannel + WebCodecs**.

It runs independently of `examples/host` — **no Postgres, no MediaMTX, no OpenCV, and no Pinocchio**.

## Data & Video Path

- **Control (50 Hz, unordered UDP):**
  `SO-101 Leader (USB) -> Chrome Web Serial (teleop.js) -> WebRTC DataChannel (ordered=false, maxRetransmits=0) -> teleop_server.py (in-process TeleopManager + pure-NumPy IK/filtering) -> HTTP POST -> edge-rust / so101-edge`
- **Video (60 fps, zero `<video>` jitter buffer):**
  `Host USB UVC camera -> FFmpeg (Constrained Baseline, intra-refresh=1, sliced-threads=1, single-frame VBV -> Annex-B stdout) -> AnnexBSplitter -> binary WebRTC DataChannel ("video") -> Browser WebCodecs VideoDecoder -> <canvas>`
  - Set `REBOT_VIDEO_MODE=rtsp` and `REBOT_TELEOP_VIDEO_URL=rtsp://...` to pull an existing RTSP camera instead, or `REBOT_VIDEO_MODE=none` for control-only operation.

## Quickstart (Local Python — Linux, Windows, macOS)

```bash
pip install -r examples/teleop/requirements.txt

# Dry-run UI check (REBOT_EXECUTE=0 refuses arm motion):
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

## Quickstart (Docker Compose)

```bash
cd examples/teleop
cp .env.example .env
# Edit .env: set REBOT_EXECUTE=1 and your edge URL(s)

# Without USB camera device passthrough (or using RTSP / video=none):
docker compose up -d --build

# With a Linux host USB camera (/dev/video0):
docker compose -f compose.yaml -f compose.usb.yaml up -d --build
```

## Leader Calibration (Zero-Config via EEPROM)

No calibration JSON files are needed on client or server for any SO-101 leader calibrated with `so101-edge calibrate` or LeRobot:

- On connect, `teleop.js` reads `min_position_limit` and `max_position_limit` (STS3215 EEPROM addrs `9..12`) from **all 6 servos (`IDs 1..6`)** in one `SYNC_READ`.
- **Uncalibrated leaders are rejected** (factory-default `0..4095`, span `< 100` ticks, or missing servo reply) so un-homed joints cannot produce warped kinematics on B601 or wrap around `0 / 4095`.
- Joints `1..5` use each servo's hardware-applied EEPROM `homing_offset`; gripper (`id: 6`) maps its EEPROM `[range_min, range_max]` linearly to `[0.0, 1.5]` rad.

## Safety Guarantees

- **Single-operator edge lease & deadman watchdog**: Both `examples/edge-rust` and `examples/so101-edge` hold an exclusive teleop lease and stop/hold the arm automatically if frames pause longer than `watchdog_ms` (default 250 ms). Do not run `examples/host` planner executions against the same arm concurrently.
- **Pose-match gate & clutch**: SO-101→SO-101 waits until the leader matches the follower pose within `0.15 rad` (or uses `relative_clutch`), and SO-101→B601 requires holding **Space** (or clicking **Clutch**) for relative Cartesian retargeting.
- **Instant E-Stop**: Pressing **Esc** or clicking **E-Stop** closes the WebRTC peer and calls `POST /teleop/stop`.

## Tests

```bash
cd examples/teleop
python3 -m unittest discover -s tests -p "test_*.py" -v
```
