# OpenArm

[![edge CI](https://github.com/sweatybridge/OpenArm/actions/workflows/edge.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/edge.yml)
[![host CI](https://github.com/sweatybridge/OpenArm/actions/workflows/host.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/host.yml)
[![teleop CI](https://github.com/sweatybridge/OpenArm/actions/workflows/teleop.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/teleop.yml)
[![mobile CI](https://github.com/sweatybridge/OpenArm/actions/workflows/mobile.yml/badge.svg)](https://github.com/sweatybridge/OpenArm/actions/workflows/mobile.yml)

Multi-arm robotics stack for **reBot B601-RS** (6+1 DOF RobStride CAN arm) and **SO-101** (5+1 DOF Feetech serial arm): Rust edge players on Raspberry Pi, workstation vision/planning/VLM host, Postgres kinematics & durable evidence substrate, browser Web Serial + WebRTC teleoperation, iOS capture app, and bilingual hardware bring-up guides.

## Demo — Dual-Arm Closed-Loop Cap Twist

https://github.com/user-attachments/assets/5d7b1ab3-d009-4c18-9f56-6999830c8823

> **Task:** Two-stage closed-loop `+90°` CCW screw-cap twist on a `68 mm × 29 mm` vial — **SO-101** clamps and holds the vial body horizontally (`stopped_short` at `0.241 rad`), calibrated Cam 1 re-localizes the clamped cap live (`14.9 mm` shift), Postgres `parry3d` verifies `+61.0 mm` 3D mesh clearance against SO-101's held pose, and **reBot B601-RS** twists the cap top-down (`tq7 = -2.74 Nm` unlatched, `tq6 = +0.15..+0.22 Nm`) before SO-101 releases cleanly upright.  
> **Playback speed:** **1× real-time** (`~54 s`, `30 fps`, side-by-side Cam 1 | Cam 2) — full run telemetry and notes in [Issue #20](https://github.com/sweatybridge/OpenArm/issues/20).

### Dual-Arm Bench & Camera Geometry (Live `/live` WebGL 3D View)

![Dual-arm WebGL 3D bench render showing reBot B601-RS, SO-101, workspace reach rings, and calibrated Cam 1 and Cam 2 optical frustums](docs/assets/dual-arm-webgl-cameras.png)

> Rendered directly by the browser WebGL CAD viewer ([`cad-renderer.js`](apps/host/web/cad-renderer.js) + [`fused-view.js`](apps/host/web/fused-view.js)): **reBot B601-RS** (left, green/orange reach rings), **SO-101** (right, blue reach ring), and calibrated optical frustums for **Cam 1** (cyan, upper-left) and **Cam 2** (violet, right) relative to the shared worktop frame.

## Apps (`apps/`)

| Component | Stack | Purpose & Interface |
|---|---|---|
| [`apps/edge-b601/`](apps/edge-b601/README.md) | Rust (`musl`) | Static edge player (`rebot-edge`) for B601-RS over SocketCAN (MIT frames, dry-run default, HTTP `:8081`) |
| [`apps/edge-so101/`](apps/edge-so101/README.md) | Rust (`musl`) | Static edge player (`so101-edge`) for SO-101 over Feetech serial (`:8082`) |
| [`apps/host/`](apps/host/README.md) | Python, Rust/PG | Workstation capture, camera calibration, Pinocchio/Postgres planning (`rebot_kinematics` + `parry3d`), `/live` VLM UI, and `x-as-policies` benchmarks ([Phone Capture](apps/host/docs/phone-camera.md), [X-Harness Benchmarks](apps/host/docs/xharness-benchmarks.md)) |
| [`apps/teleop/`](apps/teleop/README.md) | Python, JS, WebRTC | Standalone browser Web Serial + WebRTC/WebCodecs leader-follower teleoperation (SO-101 → SO-101 or B601-RS) |
| [`apps/mobile/`](apps/mobile/README.md) | Swift (`SwiftUI`) | Native iOS capture client (`RebotCapture` + `RebotCore` Swift package) |

See [`apps/README.md`](apps/README.md) for the full architecture map, Pi cross-compile/deploy commands, and measured B601-RS reference results.

## Safety Architecture

Control code is separated into strict review tiers (see [`AGENTS.md`](AGENTS.md) and [`skills/robot-safety-review/SKILL.md`](skills/robot-safety-review/SKILL.md)):

- **T0 — Safety Kernel (`apps/edge-b601/`, `apps/edge-so101/`):** Hardware limits, dry-run default, E-Stop (`/stop`), single-writer bus locking, and motor proprioception.
- **T1 — Control Proxy & Planner (`apps/host/app/`, `apps/teleop/app/`):** Deadman gating, IK & worktop-clearance checks, `parry3d` inter-arm collision sweeps, and lease liveness.
- **T2 — Operator UI (`apps/host/web/`, `apps/teleop/web/`):** Untrusted client with fail-closed clutch and E-Stop controls.
- **T3 — Media & Evidence:** Dual-camera MediaMTX recording and Postgres ingestion, isolated so media faults never block T0/T1.

## Quick Verification

```bash
# Edge players (Rust unit tests, no hardware required)
docker build --target test apps/edge-b601
docker build --target test apps/edge-so101

# Host capture & planning pipeline (offline)
python apps/host/tests/selftest.py

# Teleop proxy & browser UI syntax
pytest apps/teleop/tests/ && node --check apps/teleop/web/*.js

# iOS core math cross-validated against web JS fixtures
node apps/mobile/tools/gen_fixtures.js /tmp/fixtures . && (cd apps/mobile/RebotCore && swift test)
```

## Documentation & Manuals

- [Durable State Spec](docs/rebot-durable-state-spec.md) — Postgres substrate (`pg_durable` + `pgvector` + `rebot_kinematics`)
- [Trace Collector Spec](docs/rebot-trace-collector-spec.md) — Collector, oracle, and offline replay design
- [Kitchen Deployment Manuals](manuals/README.md) — Three kitchen layouts, hood/under-cabinet cameras, and 15 mess-cleaning scenarios for the B601-RS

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
