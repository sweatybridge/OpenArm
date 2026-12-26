# OpenArm — Full-Stack Control, Vision & Teleop for Seeed reBot B601-RS

[![edge CI](https://github.com/sweatybridge/OpenArm/actions/workflows/edge.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/edge.yml)
[![host CI](https://github.com/sweatybridge/OpenArm/actions/workflows/host.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/host.yml)
[![teleop CI](https://github.com/sweatybridge/OpenArm/actions/workflows/teleop.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/teleop.yml)
[![mobile CI](https://github.com/sweatybridge/OpenArm/actions/workflows/mobile.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/mobile.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Multi-arm robotics stack built for **[Seeed Studio reBot Arm B601-RS](https://github.com/Seeed-Projects/reBot-DevArm)** (6+1 DOF RobStride CAN arm) with optional **[SO-101](https://github.com/TheRobotStudio/SO-ARM100)** leader/partner arm coordination: static Rust edge players on Raspberry Pi, workstation vision/planning/VLM host, Postgres kinematics & durable evidence substrate, standalone browser Web Serial + WebRTC teleoperation, native iOS capture client, CPU digital twin & sysid tooling, and bilingual B601-RS hardware bring-up guides.

> [!NOTE]
> This repository is an open-source software, vision, and control stack for **Seeed Studio's reBot Arm B601-RS** (and SO-101) — it is independent of the Enactic `openarm.dev` hardware arm.

## Demo — Dual-Arm Closed-Loop Cap Twist

[![Dual-arm closed-loop +90° CCW cap twist (4× speed, side-by-side Cam 1 | Cam 2)](docs/assets/dual-arm-90deg-twist-4x.gif)](https://github.com/sweatybridge/OpenArm/issues/20)

> Dual-arm closed-loop `+90°` CCW cap twist (**4× speed** preview, side-by-side Cam 1 | Cam 2) — full **1× real-time** HD video and telemetry in [Issue #20](https://github.com/sweatybridge/OpenArm/issues/20).

### Dual-Arm Bench & Camera Geometry (Live `/live` WebGL 3D View)

![Dual-arm WebGL 3D bench render showing reBot B601-RS, SO-101, workspace reach rings, and calibrated Cam 1 and Cam 2 optical frustums](docs/assets/dual-arm-webgl-cameras.png)

> Rendered directly by the browser WebGL CAD viewer ([`cad-renderer.js`](apps/host/web/cad-renderer.js) + [`fused-view.js`](apps/host/web/fused-view.js)): **reBot B601-RS** (left, green/orange reach rings), **SO-101** (right, blue reach ring), and calibrated optical frustums for **Cam 1** (cyan, upper-left) and **Cam 2** (violet, right) relative to the shared worktop frame.

## Hardware Requirements

| Role | Supported Hardware | Notes |
|---|---|---|
| **Primary Arm** | **Seeed reBot Arm B601-RS** (RobStride RS-06 × 3, RS-00 × 4) | Built against Seeed's official [`ReBot_Arm_RS.urdf`](apps/host/lib/cad/SOURCES.md) with measured link & finger inertials |
| **Edge Board & CAN** | Raspberry Pi Zero W / Pi 4 / Pi 5 + **MCP2515 SPI CAN HAT** (or Linux SocketCAN USB-CAN) | Runs a single ~650 KB static Rust binary (`rebot-edge`) over `can0` @ 1 Mbit/s — no Python/ROS required on the Pi |
| **Workstation** | Linux, macOS, or Windows (Docker + Python 3.11+) | Runs vision calibration, Pinocchio/Postgres planning, `/live` UI, or standalone teleop |
| **Camera(s)** | Smartphone browser (iOS/Android), native iOS app, or USB UVC / RTSP camera | Supports single-camera or dual-camera triangulation & ArUco/tool-tip extrinsics calibration |
| **Optional Partner / Leader** | **SO-101** (Feetech STS3215 serial bus) | Works as a second follower arm (`so101-edge` on `:8082`) or as a browser Web Serial leader arm in `apps/teleop/` |

## Quick Start (reBot B601-RS)

> [!CAUTION]
> **Dry-run is the default across every layer.** Motors will not move unless both the edge service (`--allow-execute`) and host/teleop (`REBOT_EXECUTE=1`) are explicitly enabled. Always clear the workspace and keep a physical power/E-Stop switch within reach before energizing the B601-RS.

### 1. Try Offline First (No Hardware Required)

```bash
# Run the offline host capture, kinematics, and calibration suite
python apps/host/tests/selftest.py

# Or launch the CPU MIT-mode digital twin speaking rebot-edge's HTTP API on :8081
python apps/host/tests/mujoco_edge.py --port 8081 --allow-execute
```

### 2. Build & Deploy `rebot-edge` to Your Raspberry Pi

If you are bringing up a brand-new B601-RS arm (motor IDs 1–7, zero calibration, MCP2515 CAN HAT), follow the bilingual guides under [`setup/b601/`](#hardware-setup--b601-rs-setupb601) first.

```bash
# Cross-compile, unit-test, and compare binary hashes without modifying the Pi
bash scripts/deploy_edge.sh --dry-run

# Deploy updated static binary to the Pi (never overwrites live systemd units or tokens)
bash scripts/deploy_edge.sh

# Read-only pre-flight & physical FK ruler check (queries GET /pose; never enables motors)
python apps/host/tests/preflight_check.py --edge http://raspberrypi.local:8081
```

### 3. Run the Workstation Stack or Browser Teleop

- **Vision, Planning & `/live` VLM Control (`apps/host/`):**
  ```bash
  cp apps/host/.env.example apps/host/.env   # set REBOT_HOST_IP, REBOT_EDGE_URL, tokens
  docker compose -f apps/host/compose.yaml up -d --build
  ```
- **Standalone Low-Latency Teleop (`apps/teleop/`, no Docker/Postgres required):**
  ```bash
  pip install -r apps/teleop/requirements.txt
  python apps/teleop/app/teleop_server.py --port 8444   # dry-run video/UI check; see apps/teleop/README.md for live control
  ```

## Apps (`apps/`)

| Component | Stack | Purpose & Interface |
|---|---|---|
| [`apps/edge-b601/`](apps/edge-b601/README.md) | Rust (`musl`) | Static edge player (`rebot-edge`) for B601-RS over SocketCAN (MIT frames, dry-run default, HTTP `:8081`) |
| [`apps/edge-so101/`](apps/edge-so101/README.md) | Rust (`musl`) | Static edge player (`so101-edge`) for SO-101 over Feetech serial (`:8082`) |
| [`apps/host/`](apps/host/README.md) | Python, Rust/PG | Workstation capture, camera calibration, Pinocchio/Postgres planning (`rebot_kinematics` + `parry3d`), `/live` VLM UI, digital twin & sysid, and `x-as-policies` benchmarks ([Phone Capture](apps/host/docs/phone-camera.md), [X-Harness Benchmarks](apps/host/docs/xharness-benchmarks.md)) |
| [`apps/teleop/`](apps/teleop/README.md) | Python, JS, WebRTC | Standalone browser Web Serial + WebRTC/WebCodecs leader-follower teleoperation (SO-101 → SO-101 or B601-RS) |
| [`apps/mobile/`](apps/mobile/README.md) | Swift (`SwiftUI`) | Native iOS ARKit capture client (`RebotCapture` + `RebotCore` Swift package) |

See [`apps/README.md`](apps/README.md) for the full architecture map, Pi cross-compile targets, and measured B601-RS tracking results.

## Safety Architecture

Control code is separated into strict review tiers (see [`AGENTS.md`](AGENTS.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), and [`skills/robot-safety-review/SKILL.md`](skills/robot-safety-review/SKILL.md)):

- **T0 — Safety Kernel (`apps/edge-b601/`, `apps/edge-so101/`):** Hardware limits, torque/slew ceilings, dry-run default, E-Stop (`/stop`), single-writer bus locking, gentle B601 return-home on stop/idle timeout, and motor proprioception.
- **T1 — Control Proxy & Planner (`apps/host/gateway/`, `apps/host/lib/`, `apps/teleop/app/`):** Deadman gating, IK & worktop-clearance checks, `parry3d` inter-arm collision sweeps, SHA-256 calibration pinning, and lease liveness.
- **T2 — Operator UI (`apps/host/web/`, `apps/teleop/web/`):** Untrusted client with fail-closed clutch and unconditional E-Stop (`Esc`).
- **T3 — Media & Evidence:** Dual-camera MediaMTX recording and Postgres ingestion, isolated so media faults never block T0/T1.

## Quick Verification

```bash
# Edge players (Rust unit & simulated-bus tests, no hardware required)
docker build --target test apps/edge-b601
docker build --target test apps/edge-so101

# Host capture, calibration, digital-twin & planning suites (offline)
python apps/host/tests/selftest.py
python apps/host/tests/test_pingpong_p0_p1.py
python -m unittest apps/host/tests/test_pingpong_non_rl_v2.py -v

# Teleop proxy & browser UI syntax
pytest apps/teleop/tests/ && node --check apps/teleop/web/*.js

# iOS core math cross-validated against web JS fixtures
node apps/mobile/tools/gen_fixtures.js /tmp/fixtures . && (cd apps/mobile/RebotCore && swift test)
```

## Documentation & Manuals

- [Durable State Spec](docs/rebot-durable-state-spec.md) — Postgres substrate (`pg_durable` + `pgvector` + `rebot_kinematics`)
- [Trace Collector Spec](docs/rebot-trace-collector-spec.md) — Collector, oracle, and offline replay design
- [Kitchen Deployment Manuals](manuals/README.md) — Three kitchen layouts, hood/under-cabinet cameras, and 15 mess-cleaning scenarios for the B601-RS
- [CAD & URDF Provenance](apps/host/lib/cad/SOURCES.md) — Pinned Seeed B601-RS and SO-101 URDF commits and SHA-256 checksums

## Hardware Setup — B601-RS (`setup/b601/`)

> [!NOTE]
> All hardware reference documents are beta versions and for reference only. If you have any questions or encounter issues, please contact Seeed for support.

### English

To let an agent help initialize a new B601-RS arm, send this prompt:

```text
Please follow the workflow in AGENTS.md (https://github.com/sweatybridge/OpenArm/blob/main/setup/b601/en/AGENTS.md) to help me initialize the robotic arm.
```

- [AGENTS Workflow](setup/b601/en/AGENTS.md) — Complete B601-RS initialization workflow
- [Environment Setup](setup/b601/en/references/setup-environment.md) — Python, `motorbridge`, platform config
- [CAN HAT Setup](setup/b601/en/references/setup-can-hat.md) — Raspberry Pi + MCP2515 CAN HAT (SPI)
- [Demo Development & Validation](setup/b601/en/references/demo-validation-pi-zero.md) — Building and validating motion on a Pi Zero W
- [Write Motor ID](setup/b601/en/references/write-motor-id.md) — Set motor IDs 1–7
- [Zero Calibration](setup/b601/en/references/write-motor-zero.md) — Calibrate motor zero positions

### 中文

将以下提示词发送给 Agent，即可协助完成新 B601-RS 机械臂的初始化：

```text
请参考 AGENTS.md（https://github.com/sweatybridge/OpenArm/blob/main/setup/b601/zh/AGENTS.md）中的流程，帮助用户完成新机械臂的初始化。
```

- [AGENTS 工作流](setup/b601/zh/AGENTS.md) — B601-RS 机械臂初始化完整流程
- [环境初始化](setup/b601/zh/references/setup-environment.md) — Python、`motorbridge`、平台配置
- [CAN HAT 配置](setup/b601/zh/references/setup-can-hat.md) — 树莓派 + SPI 接口 MCP2515 CAN HAT
- [演示开发与验证](setup/b601/zh/references/demo-validation-pi-zero.md) — 在 Pi Zero W 上构建并验证运动演示
- [写入电机 ID](setup/b601/zh/references/write-motor-id.md) — 写入电机 ID 1–7
- [零点校准](setup/b601/zh/references/write-motor-zero.md) — 校准电机零点

## Acknowledgments

Built on the open-source hardware and robotics ecosystem:

- **[Seeed Studio reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm)** & **[reBotArmController_ROS2](https://github.com/Seeed-Projects/reBotArmController_ROS2)** — B601-RS hardware, URDF/STL models, and MotorBridge bring-up guides
- **[Yakamoz-27/rebot-b601-pingpong](https://github.com/Yakamoz-27/rebot-b601-pingpong)** — friction feedforward, MuJoCo MIT torque clipping, compliance sysid, calibration guards, and live telemetry patterns
- **[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)** & **[Hebbian-Robotics/so101](https://github.com/Hebbian-Robotics/so101)** — SO-101 URDF/meshes and Feetech serial driver
- **[Pinocchio](https://github.com/stack-of-tasks/pinocchio)**, **[openrr/k](https://github.com/openrr/k)**, **[parry3d](https://github.com/dimforge/parry)**, **[pgrx](https://github.com/pgcentralfoundation/pgrx)**, and **[MediaMTX](https://github.com/bluenviron/mediamtx)**

## License

- Repository code is licensed under the **[MIT License](LICENSE)** (matching `apps/edge-b601` and `apps/edge-so101`).
- The Postgres kinematics extension (`apps/host/substrate/rebot_kinematics/`) is licensed under **[Apache-2.0](apps/host/substrate/rebot_kinematics/Cargo.toml)**.
- Upstream B601-RS and SO-101 URDF/CAD files retain their respective upstream licenses and provenance as documented in [`apps/host/lib/cad/SOURCES.md`](apps/host/lib/cad/SOURCES.md).
