# OpenArm Applications

All runnable software in the repository lives under `apps/`. Planning, vision, and teleop run off-board on a workstation (or browser), while lightweight static Rust binaries run on the Raspberry Pi wired to each arm.

```text
apps/
├── edge-b601/   B601-RS edge player: static Rust binary (`rebot-edge`, SocketCAN, :8081)
├── edge-so101/  SO-101 edge player: static Rust binary (`so101-edge`, Feetech serial, :8082)
├── host/        Workstation capture, calibration, planning, Postgres substrate, /live UI, benchmarks
├── teleop/      Standalone browser Web Serial + WebRTC/WebCodecs teleoperation stack
└── mobile/      Native iOS capture client (SwiftUI + RebotCore)
```

## Build & Deploy Edge Binaries

Cross-compile, unit-test, and selectively deploy changed edge binaries (`rebot-edge` / `so101-edge`) to a Raspberry Pi from the repository root:

```bash
bash scripts/deploy_edge.sh --dry-run
bash scripts/deploy_edge.sh
```

Or build a single ARMv6 static binary directly:

```bash
docker build --target bin --output apps/edge-b601/dist apps/edge-b601
docker build --target bin --output apps/edge-so101/dist apps/edge-so101
```

See [`edge-b601/README.md`](edge-b601/README.md) and [`edge-so101/README.md`](edge-so101/README.md) for target architectures, trajectory schemas, and options.

## Host Capture, Planning & `/live`

`apps/host/` turns a phone browser or fixed camera into a calibrated sensor, plans joint-space trajectories with gravity feedforward (`tau`) and collision checks, and drives one or more arms over HTTP to `rebot-edge serve` / `so101-edge serve`.

```bash
python apps/host/tests/selftest.py                # offline: no phone, no arm
docker compose -f apps/host/compose.yaml up -d --build
```

See [`host/README.md`](host/README.md) for the service map and [`host/docs/phone-camera.md`](host/docs/phone-camera.md) for calibration and `/live` usage.

## Teleoperation

`apps/teleop/` runs independently of `apps/host/` (no Postgres, MediaMTX, OpenCV, or Pinocchio). An operator connects an SO-101 leader arm directly to Chrome/Edge over Web Serial and streams commands over an unordered WebRTC DataChannel to control an SO-101 or B601-RS follower arm. See [`teleop/README.md`](teleop/README.md).

## B601-RS Reference Model & Measured Tracking

`apps/host/app/rebot_ik.py` carries the B601-RS kinematic/dynamic chain transcribed from Seeed's `ReBot_Arm_RS.urdf` (checked to 0.000 Nm against Pinocchio RNEA and the Postgres `rebot_kinematics` extension):

![model](host/docs/arm_model.png)

| configuration | hold error | orientation | dip at lift start |
|---|---|---|---|
| plan + `tau`, no peel | 61 mm | 6.6° | -15 mm |
| + elbow peel | 60 mm | 6.3° | 0.0 mm |
| **+ vendor gains (default)** | **23.6 mm** | **2.64°** | **0.0 mm** |

- **Dry run is the default:** nothing moves without `--execute` (CLI) or `--allow-execute` / `REBOT_EXECUTE=1` (HTTP).
- **Limits are re-checked on the edge:** `rebot-edge` refuses out-of-range waypoints, ±4π MIT range violations, and >0.5 rad step jumps before sending any CAN frame.
