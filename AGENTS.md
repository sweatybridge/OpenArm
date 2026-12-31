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

## Placement & Separation-of-Concerns Contract

Any change touching `apps/host/` or `apps/edge-*` must follow [`skills/substrate-architecture/SKILL.md`](skills/substrate-architecture/SKILL.md) to keep `apps/host/` thin and `apps/edge-*` minimal:

| Layer | Put it here when it is... | Never put here |
|---|---|---|
| `apps/edge-b601/`, `apps/edge-so101/` (**T0**) | Real-time actuator control, hardware/torque/slew limits, watchdogs, E-Stop, single-writer bus safety | IK/FK, gravity `tau` math, 3D collision, DB calls |
| `apps/host/substrate/` (**Postgres + `pgrx` + `pg_durable`**) | Durable state, execution guards (`stop_epoch`, claims), pure Rust `pgrx` math (`rebot_kinematics`), multi-step workflows (`pg_durable`) | Unsafe C/C++ (FFmpeg, OpenCV, Pinocchio, ONNX), live VLM streaming, direct edge/CAN I/O |
| `apps/host/substrate/workflow_service.py` (**Activities**) | Crash-isolated native compute (OpenCV, FFmpeg, CLIP/ONNX) & external I/O (MediaMTX, edge HTTP) called via `df.http()` | Durable state, retry/orchestration loops, planning math |
| `apps/host/gateway/` (**Thin Host**) | TLS, static UI/CAD serving, WHIP/WHEP relay, live VLM SSE proxy, MCP transport, thin HTTP/SSE -> SQL adapters | In-memory locks/epochs/job loops, multi-step orchestration, kinematics/collision math |

Core invariants:
- **Crash-isolation:** Unsafe native code (FFmpeg, OpenCV, Pinocchio, ONNX) never runs inside a Postgres backend process; isolate it in `activities` behind `df.http()`.
- **Single source of truth:** Authoritative state, per-arm config (`world.arm_config`), and multi-step orchestration live in Postgres; `work/` is disposable scratch.
- **Operator-gated motion:** Drift detection in Postgres may trigger passive tag/sag refits, but active physical arm sweeps or executions always require explicit operator confirmation.

## Verification Commands

- **Edge (Rust):** `docker build --target test apps/edge-b601` and `docker build --target test apps/edge-so101` (or `bash scripts/deploy_edge.sh --dry-run`)
- **Host (Python offline):** `python apps/host/tests/selftest.py`
- **Teleop (Python + JS):** `pytest apps/teleop/tests/` and `node --check apps/teleop/web/*.js`
- **Mobile core (Swift):** `node apps/mobile/tools/gen_fixtures.js /tmp/fixtures .` followed by `swift test` in `apps/mobile/RebotCore`
