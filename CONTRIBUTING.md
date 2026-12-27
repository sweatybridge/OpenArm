# Contributing to OpenArm (reBot B601-RS & SO-101 Stack)

Thank you for your interest in contributing. Because this repository controls physical robotic arms (including the 6+1 DOF RobStride **reBot B601-RS**), all contributions prioritize **physical safety and reproducible offline verification**.

## Safety Review Tiers

Any pull request touching actuators, kinematics, teleoperation, or edge control must respect the four-tier trust boundary defined in [`AGENTS.md`](AGENTS.md) and [`skills/robot-safety-review/SKILL.md`](skills/robot-safety-review/SKILL.md):

- **T0 — Safety Kernel (`apps/edge-b601/`, `apps/edge-so101/`):** Hardware limits, torque/slew ceilings, dry-run default, E-Stop (`/stop`), and single-writer bus locking. T0 must protect hardware unconditionally regardless of upstream bugs.
- **T1 — Control Proxy & Planner (`apps/host/gateway/`, `apps/host/lib/`, `apps/teleop/app/`):** Deadman gating, IK/worktop/inter-arm collision sweeps (`parry3d`), calibration gates, and lease liveness.
- **T2 — Operator UI (`apps/host/web/`, `apps/teleop/web/`):** Untrusted browser clients; fail-closed clutch and reachable E-Stop.
- **T3 — Media, Simulation & Tooling:** Must never block, crash, or starve T0/T1.

Never run `--execute` / `REBOT_EXECUTE=1` against physical hardware without a clear workspace and a physical power/E-Stop switch within reach.

## Running Offline Verification Locally

All suites run without physical arms or cameras:

```bash
# Edge players (Rust unit & simulated-bus tests)
docker build --target test apps/edge-b601
docker build --target test apps/edge-so101

# Host capture, calibration, kinematics & digital-twin tests
python apps/host/tests/selftest.py
python apps/host/tests/test_pingpong_p0_p1.py
python -m unittest apps/host/tests/test_pingpong_non_rl_v2.py -v

# Teleop proxy & browser UI syntax
pytest apps/teleop/tests/ && node --check apps/teleop/web/*.js

# iOS core math cross-validated against web JS fixtures (macOS / Swift toolchain)
node apps/mobile/tools/gen_fixtures.js /tmp/fixtures . && (cd apps/mobile/RebotCore && swift test)
```

## Pull Request Checklist

- Keep PRs focused and include unit tests covering both normal operation and failure/boundary cases (e.g., `NaN`/out-of-bounds inputs, watchdog expiry, or disconnect races for T0/T1 changes).
- Do not commit local secrets, `.env` files, TLS private keys, or Pi tokens (`/etc/rebot-edge.token`).
- Ensure relative links across Markdown documentation remain valid.
- For hardware URDF/CAD updates, follow [`apps/host/lib/cad/SOURCES.md`](apps/host/lib/cad/SOURCES.md) to preserve upstream commit hashes and SHA-256 verification.

## Licensing

By contributing to this repository, you agree that your contributions will be licensed under the repository's [MIT License](LICENSE) (or [Apache-2.0](apps/host/substrate/rebot_kinematics/Cargo.toml) for `apps/host/substrate/rebot_kinematics/`).
