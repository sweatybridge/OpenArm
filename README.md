# OpenArm

Multi-arm robotics stack for **reBot B601-RS** (6+1 DOF RobStride CAN arm) and **SO-101** (5+1 DOF Feetech serial arm): Rust edge players on Raspberry Pi, workstation vision/planning/VLM host, browser Web Serial + WebRTC teleoperation, iOS capture app, and bilingual hardware setup guides.

## Apps (`apps/`)

- [`apps/edge-b601/`](apps/edge-b601/README.md) — Static Rust edge player (`rebot-edge`) for B601-RS over SocketCAN (MIT frames, dry-run default, HTTP server on `:8081`)
- [`apps/edge-so101/`](apps/edge-so101/README.md) — Static Rust edge player (`so101-edge`) for SO-101 over Feetech serial (`:8082`)
- [`apps/host/`](apps/host/README.md) — Workstation capture, calibration, Pinocchio/Postgres planning (`rebot_kinematics`), `/live` VLM control UI, and `x-as-policies` benchmarks ([Phone Capture Guide](apps/host/docs/phone-camera.md), [X-Harness Benchmarks](apps/host/docs/xharness-benchmarks.md))
- [`apps/teleop/`](apps/teleop/README.md) — Standalone browser Web Serial + WebRTC/WebCodecs leader-follower teleoperation (SO-101 → SO-101 or B601-RS)
- [`apps/mobile/`](apps/mobile/README.md) — Native iOS capture client (`RebotCapture` / `RebotCore`)
- [Apps Overview](apps/README.md) — Architecture map, build/deploy commands, and B601-RS measured reference results

## Documentation & Manuals

- [Durable State Spec](docs/rebot-durable-state-spec.md) — Postgres substrate (`pg_durable` + `pgvector` + `rebot_kinematics`)
- [Trace Collector Spec](docs/rebot-trace-collector-spec.md) — Collector, oracle, and offline replay design
- [Kitchen Deployment Manuals](manuals/README.md) — Three kitchen layouts, hood/under-cabinet cameras, and 15 mess-cleaning scenarios for the B601-RS

## Hardware Setup — B601-RS (`setup/b601/`)

> **Note: All hardware reference documents are beta versions and for reference only. If you have any questions or encounter issues, please contact Seeed for support.**

### English

To let an agent help initialize a new B601-RS arm, send this prompt:

```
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

```
请参考 AGENTS.md（https://github.com/sweatybridge/OpenArm/blob/main/setup/b601/zh/AGENTS.md）中的流程，帮助用户完成新机械臂的初始化。
```

- [AGENTS 工作流](setup/b601/zh/AGENTS.md) — B601-RS 机械臂初始化完整流程
- [环境初始化](setup/b601/zh/references/setup-environment.md) — Python、`motorbridge`、平台配置
- [CAN HAT 配置](setup/b601/zh/references/setup-can-hat.md) — 树莓派 + SPI 接口 MCP2515 CAN HAT
- [演示开发与验证](setup/b601/zh/references/demo-validation-pi-zero.md) — 在 Pi Zero W 上构建并验证运动演示
- [写入电机 ID](setup/b601/zh/references/write-motor-id.md) — 写入电机 ID 1–7
- [零点校准](setup/b601/zh/references/write-motor-zero.md) — 校准电机零点
