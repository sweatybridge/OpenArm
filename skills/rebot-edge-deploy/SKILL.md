---
name: rebot-edge-deploy
description: >-
  Cross-compile, unit-test, and safely deploy the rebot-edge (B601-RS, :8081) and so101-edge
  (SO-101, :8082) static Rust binaries to the Raspberry Pi Zero W on the local network
  (arm-unknown-linux-musleabihf), preserving live systemd units, tokens, and calibration files.
  Use when the user asks to build, update, or deploy the edge binaries to the Raspberry Pi.
version: 1.1.0
---

# Edge Binary Build & Pi Deploy (`rebot-edge-deploy`)

Delegate testing, cross-compiling, SHA-256 diffing, idle gating, on-board `--help` smoke tests,
backup/install/restart, verification, and rollback to
[scripts/deploy_edge.sh](../../scripts/deploy_edge.sh). It only uploads and restarts binaries whose
SHA-256 differs from `/usr/local/bin/<bin>` on the Pi.

## Command

```bash
# Test, build, and deploy only changed binaries
bash scripts/deploy_edge.sh --user qh812

# Preview what would update without touching the Pi
bash scripts/deploy_edge.sh --user qh812 --dry-run

# Single binary, or force redeploy even when SHA-256 matches
bash scripts/deploy_edge.sh --user qh812 rebot-edge
bash scripts/deploy_edge.sh --user qh812 --targets so101-edge --force
```

Export `REBOT_PI_USER=qh812` (or set it in `examples/host/.env`) to omit `--user`.

## Bench Context

- **Board:** Raspberry Pi Zero W (`armv6l`, target `arm-unknown-linux-musleabihf`), SSH user `qh812`
  with passwordless SSH (`-o BatchMode=yes`) and `sudo -n`.
- **Services & discovery:** `rebot-edge.service` (`:8081`, `REBOT_EDGE_URL`) and
  `so101-edge.service` (`:8082`, `SO101_EDGE_URL`). Host and port are read automatically from
  `examples/host/.env` (token values are never read).
- **Windows sandbox note:** Running Git Bash (`C:\Program Files\Git\bin\bash.exe`), Docker Engine,
  and LAN SSH/SCP requires unsandboxed execution inside a sandboxed harness.

## Guardrails & Judgment Checks

- **Never overwrite live Pi config:** `/etc/systemd/system/rebot-edge.service`,
  `/etc/systemd/system/so101-edge.service`, `/etc/rebot-edge.token`, `/etc/so101/edge.env`, and
  `/etc/so101/calibration.json`.
- **Check CLI flag compatibility first** when recent commits touched CLI parsing in
  `examples/edge-rust/src/main.rs` or `examples/so101-edge/src/main.rs`:
  ```bash
  ssh -o BatchMode=yes qh812@<host> "grep '^ExecStart=' /etc/systemd/system/rebot-edge.service /etc/systemd/system/so101-edge.service"
  ```
- **Respect the idle gate:** if the script aborts on `playing=true` or `teleop_active=true`, stop
  and ask the user to park/stop the arm instead of passing `--force`.
- **On rollback:** read the printed `journalctl` output, confirm the rolled-back `/health` endpoint
  is back to `ok:true`, and report the root cause before retrying.
