---
name: substrate-architecture
description: >-
  Architectural placement and separation-of-concerns contract for OpenArm (Edge T0, Postgres
  substrate, isolated activities, and thin host gateway). Use when designing features, adding
  endpoints or workflows, refactoring apps/host, or reviewing PRs to prevent logic, state, or
  unsafe native code from leaking across boundaries.
version: 1.0.0
---

# Substrate & Thin-Host Architecture (`substrate-architecture`)

Keep `apps/edge-*` minimal (T0 Safety Kernel) and `apps/host/gateway/` as a thin I/O adapter by
placing all durable state, memory-safe numeric compute, and multi-step orchestration in
`apps/host/substrate/` (Postgres + `rebot_kinematics` Rust `pgrx` + `pg_durable`), while
isolating unsafe native compute and external I/O in `workflow_service.py` activities.

## 1. Placement Decision Matrix

| Layer | Repo Paths | Owns | Must NOT Own |
| :--- | :--- | :--- | :--- |
| **Edge Safety Kernel (T0)** | `apps/edge-b601/`, `apps/edge-so101/` | Real-time SocketCAN/serial control, joint/velocity/torque/slew bounds, watchdogs, E-Stop, motor proprioception | IK/FK, gravity `tau` calculation, 3D/inter-arm collision sweeps, DB access |
| **Durable Substrate** | `apps/host/substrate/migrations/`, `rebot_kinematics/`, `repos/`, `store.py` | Authoritative state (`world.*`, `evidence.*`, `learning.*`, `library.*`, `coord.*`), transactional execution guards (`stop_epoch`, `execution_claim_play`), pure Rust `pgrx` math (FK/IK, gravity `tau`, collision, planning, calibration fit, probe grading), `pg_durable` workflows | Unsafe C/C++ (FFmpeg, OpenCV, Pinocchio, ONNX/PyTorch), live VLM token streaming, direct CAN/edge HTTP I/O |
| **Isolated Activities** | `apps/host/substrate/workflow_service.py`, `activities/` | Crash-isolated native compute (OpenCV detection/witness/ArUco, FFmpeg hold-frame decode, CLIP/ONNX embedding) and external I/O (MediaMTX control, edge HTTP dispatch) invoked via `df.http()` | Authoritative state, workflow retry/state machines, duplicate kinematics/planning math |
| **Thin Host Gateway** | `apps/host/gateway/` | LAN HTTPS/TLS, static `web/` & CAD serving, MediaMTX WHIP/WHEP relay, live VLM SSE streaming proxy (`agent.py`), Streamable HTTP MCP transport, thin HTTP/SSE -> SQL adapters | In-memory locks/epochs/plan consumption dicts, background Python job loops, kinematics/collision math, `work/` as primary storage |
| **Shared Pure-Python Lib** | `apps/host/lib/` | Minimal pure-Python helpers required by standalone `apps/teleop/` (which runs without Postgres), offline CLIs, and isolated activities | Live host-stack business state or new duplicated tuning constants (must read `world.arm_config` in PG mode) |

## 2. Four Non-Negotiable Invariants

1. **Minimal T0 TCB (`apps/edge-*`):** Never pull URDF parsing, RNEA dynamics, or 3D geometry engines into edge binaries. Edge validates and enforces joint-space bounds on T1 outputs; T1/substrate computes them.
2. **Postgres Crash-Isolation:** Any deterministic `SIGSEGV`/`SIGABRT` in a postmaster child resets the entire Postgres cluster and creates a crash-loop under `pg_durable` retries. Only memory-safe Rust (`pgrx`) and SQL run inside Postgres; all C/C++ media, vision, and ML code runs out-of-process in `activities` via `df.http()`.
3. **Thin Host & Single Source of Truth:** Authoritative state, per-arm constants (`world.arm_config`), and multi-step orchestration live in Postgres. `work/` is strictly disposable scratch. Never introduce new in-memory Python dicts, locks, or background `asyncio` task loops for durable state or multi-step execution.
4. **Operator-Gated Physical Motion:** Drift detection (`monitor_observe`) in Postgres may automatically trigger passive, zero-motion updates (tag-only rig refits, sag-map fits), but any physical arm sweep or trajectory execution must be gated on explicit operator confirmation and claimed at-most-once via Postgres.

## 3. Pre-PR Placement Checklist

Before opening or approving a PR touching `apps/host/` or `apps/edge-*`, verify:
- [ ] **State:** Does all new persistent or lifecycle state (locks, epochs, run status, priors) live in Postgres rather than `app` memory or `work/`?
- [ ] **Orchestration:** Does any new multi-step flow run as a `pg_durable` workflow rather than a background Python task?
- [ ] **Isolation:** Does all new OpenCV, FFmpeg, or ML/VLM code stay outside Postgres (in `activities` or `capture/agent.py`)?
- [ ] **No Constant Drift:** Are new physical/tuning thresholds added to `world.arm_config` (and covered by `arm_config_parity.py`) instead of hardcoded in Python or Rust?
- [ ] **Motion Safety:** Is every new physical motion path operator-gated and protected by T0 bounds and at-most-once claim semantics?
