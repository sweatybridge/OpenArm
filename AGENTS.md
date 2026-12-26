# OpenArm — Coding Agent Guide

This file orients coding agents working on the **OpenArm** repository. For **physical B601-RS hardware bring-up** (CAN HAT, `motorbridge`, motor IDs/zeroing), use [`setup/b601/en/AGENTS.md`](setup/b601/en/AGENTS.md) or [`setup/b601/zh/AGENTS.md`](setup/b601/zh/AGENTS.md).

## Repository Layout

| Path | Purpose |
|---|---|
| `apps/edge-b601/` | Rust edge player (`rebot-edge`) for B601-RS over SocketCAN (`:8081`) |
| `apps/edge-so101/` | Rust edge player (`so101-edge`) for SO-101 over Feetech serial (`:8082`) |
| `apps/host/` | Workstation capture & planner (`gateway/`), shared IK/vision/calib (`lib/`), one-shot CLIs (`cli/`), Postgres/Pinocchio `substrate/`, `/live` UI, and `benchmarks/` |
| `apps/teleop/` | Standalone browser Web Serial + WebRTC/WebCodecs teleop proxy (imports `b601_ik`, `so101_ik`, `multi_arm` from `apps/host/lib/`) |
| `apps/mobile/` | Native iOS capture client (`RebotCapture` + `RebotCore` Swift package) |
| `setup/b601/{en,zh}/` | Bilingual B601-RS hardware initialization runbooks and references |
| `docs/` | Architecture specifications (`rebot-durable-state-spec.md`, `rebot-trace-collector-spec.md`) |
| `manuals/` | Kitchen deployment layouts and 15 mess-cleaning scenarios |
| `skills/` | Repository agent skills (see `.agents/skills.json`) |
| `scripts/` | Build/deploy helpers (e.g., `scripts/deploy_edge.sh`) |

## Safety & Review Contract

Any change touching actuators, kinematics, teleop, or edge control must follow [`skills/robot-safety-review/SKILL.md`](skills/robot-safety-review/SKILL.md):

- **T0 (Safety Kernel):** `apps/edge-b601/`, `apps/edge-so101/` — hardware limits, dry-run default, E-Stop, single-writer bus safety.
- **T1 (Control Proxy / Planner):** `apps/teleop/app/`, `apps/host/gateway/`, `apps/host/lib/` — deadman gating, IK/collision checks, lease liveness.
- **T2 (Operator UI):** `apps/teleop/web/`, `apps/host/web/` — untrusted client; fail-closed clutch and E-Stop.
- **T3 (Media & Support):** video streams, tooling, docs — must never block T0/T1.

Never run `--execute` / `REBOT_EXECUTE=1` against physical hardware without explicit operator confirmation, and never overwrite live Raspberry Pi systemd units, tokens (`/etc/rebot-edge.token`), or calibration files.

## Verification Commands

- **Edge (Rust):** `docker build --target test apps/edge-b601` and `docker build --target test apps/edge-so101` (or `bash scripts/deploy_edge.sh --dry-run`)
- **Host (Python offline):** `python apps/host/tests/selftest.py`
- **Teleop (Python + JS):** `pytest apps/teleop/tests/` and `node --check apps/teleop/web/*.js`
- **Mobile core (Swift):** `node apps/mobile/tools/gen_fixtures.js /tmp/fixtures .` followed by `swift test` in `apps/mobile/RebotCore`
