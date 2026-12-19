---
name: rebot-edge-deploy
description: >-
  Cross-compile, unit-test, and safely deploy the rebot-edge (B601-RS, :8081) and so101-edge
  (SO-101, :8082) static Rust binaries to the Raspberry Pi Zero W on the local network
  (arm-unknown-linux-musleabihf), preserving live systemd units, tokens, and calibration files.
  Use when the user asks to build, update, or deploy the edge binaries to the Raspberry Pi.
version: 1.0.0
---

# Edge Binary Build & Pi Deploy (`rebot-edge-deploy`)

Build, test, and safely roll out updated static Rust edge binaries for both arms hosted on the
bench Raspberry Pi Zero W, with pre-deploy idle gates, on-board smoke testing, checksum
verification, and clean rollback.

## Quick Start (Script — Updates Changed Binaries Only)

Use [scripts/deploy_edge.sh](../../scripts/deploy_edge.sh) (Linux, macOS, WSL, or Git Bash on Windows)
to test, cross-compile, compare SHA-256 hashes against the Pi, and upload/restart **only** the
binaries that actually changed:

```bash
# Check & deploy both (unchanged binaries are skipped without restarting their service)
bash scripts/deploy_edge.sh --user qh812

# Preview what would update without touching the Pi
bash scripts/deploy_edge.sh --user qh812 --dry-run

# Single binary, or force redeploy even when hash matches
bash scripts/deploy_edge.sh --user qh812 rebot-edge
bash scripts/deploy_edge.sh --user qh812 --targets so101-edge --force
```

(You can also export `REBOT_PI_USER=qh812` or add `REBOT_PI_USER=qh812` to `examples/host/.env`
to omit `--user`.)

The script automatically:
- Resolves each target's Pi host/port and optional SSH user from `REBOT_EDGE_URL`,
  `SO101_EDGE_URL`, and `REBOT_PI_USER` in `examples/host/.env` (never reading token values;
  override with `--host` / `--user`, fallbacks `raspberrypi.local` and `pi`).
- Verifies `uname -m` matches `--rust-target` (`arm-unknown-linux-musleabihf` by default) and
  `sudo -n`.
- Runs `docker build --target test` and `--target bin` (skip with `--skip-tests` / `--skip-build`).
- Compares local vs. remote SHA-256 and skips upload/stop/restart for any unchanged binary.
- Gates only the changed targets on `playing=false` / `teleop_active=false`, runs `--help` on the
  Pi before stopping the service, backs up to `/tmp/<bin>.bak`, installs `0755 root:root`,
  verifies post-restart SHA-256 + `/health` `ok:true` (rolling back automatically on failure), and
  removes `.bak` only after verification succeeds.

## Targets & Bench Layout

| Crate | Binary | Default Target | Pi Install Path | Systemd Unit | Port | Host `.env` Key |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `examples/edge-rust` | `rebot-edge` | `arm-unknown-linux-musleabihf` | `/usr/local/bin/rebot-edge` | `rebot-edge.service` | `8081` | `REBOT_EDGE_URL` |
| `examples/so101-edge` | `so101-edge` | `arm-unknown-linux-musleabihf` | `/usr/local/bin/so101-edge` | `so101-edge.service` | `8082` | `SO101_EDGE_URL` |

- Default bench board: `qh812@192.168.50.142` (`raspberrypi`, `armv6l`, 32-bit Raspbian 12) with
  passwordless SSH (`-o BatchMode=yes`) and passwordless `sudo -n`. Confirm the host IP from
  `examples/host/.env` (`REBOT_EDGE_URL` / `SO101_EDGE_URL`) in case DHCP changed it.
- Other Raspberry Pi targets (pass `--build-arg TARGET=...` to `docker build`):
  - Pi 2/3/4 32-bit OS: `armv7-unknown-linux-musleabihf`
  - Pi Zero 2 W / Pi 4 / Pi 5 64-bit OS: `aarch64-unknown-linux-musl`
- Output directories `examples/edge-rust/dist/` and `examples/so101-edge/dist/` are both in
  `.gitignore`.

## Hard Guardrails

- **Preserve live bench configuration.** Never overwrite:
  - `/etc/systemd/system/rebot-edge.service`
  - `/etc/systemd/system/so101-edge.service`
  - `/etc/rebot-edge.token`
  - `/etc/so101/edge.env`
  - `/etc/so101/calibration.json`
- **Never interrupt active motion.** Abort before stopping services if either `/health` endpoint
  reports `"playing":true` or `"teleop_active":true`.
- **Gate on tests and on-board smoke test.** Do not upload if `docker build --target test` fails,
  and do not stop/overwrite `/usr/local/bin/*` if `--help` fails on the target board.
- **Check CLI flag compatibility.** If recent commits touched CLI parsing in either `src/main.rs`,
  verify every flag in the Pi's live `ExecStart=` lines is still accepted before deploying.
- **Single-target deploys are fine.** If the user only asked for one crate, run Steps 2–7 for that
  binary only.

## Environment Quirks (Windows + Sandbox)

- **Docker Engine** (`npipe:////./pipe/docker_engine`) and **LAN access** (`ssh`, `scp`,
  `curl.exe` to the Pi) fail inside the standard sandbox; run those commands outside the sandbox.
- Keep local-only checks (`git status`, `Get-FileHash`) inside the sandbox.
- `ssh` executes a remote POSIX shell on the Pi, so `&&` inside the quoted remote command string
  is valid Linux syntax even when invoked from Windows PowerShell 5.1.

## Procedure

### 1. Pre-flight check

1. Confirm Docker Engine is reachable:
   ```powershell
   docker version --format '{{.Server.Version}}'
   ```
2. Read `REBOT_EDGE_URL` / `SO101_EDGE_URL` from `examples/host/.env` (if present) and probe the Pi:
   ```powershell
   ssh -o BatchMode=yes -o ConnectTimeout=5 qh812@192.168.50.142 "uname -a; sudo -n true && echo SUDO_OK; grep -E '^(ExecStart|User)' /etc/systemd/system/rebot-edge.service /etc/systemd/system/so101-edge.service; systemctl is-active rebot-edge so101-edge"
   ```
3. Confirm the Pi's `uname -m` matches the build target (`armv6l` -> `arm-unknown-linux-musleabihf`).
   If CLI flags in either `ExecStart` might be affected by recent commits, verify them in
   `examples/edge-rust/src/main.rs` and `examples/so101-edge/src/main.rs`.

### 2. Run unit tests in Docker (parallel)

```powershell
docker build --target test examples/edge-rust
docker build --target test examples/so101-edge
```

Both must exit `0` with all tests passing before building/deploying to hardware.

### 3. Cross-compile static binaries (parallel)

```powershell
docker build --target bin --output examples/edge-rust/dist examples/edge-rust
docker build --target bin --output examples/so101-edge/dist examples/so101-edge
```

(Pass `--build-arg TARGET=<triple>` if the Pi is not `armv6l`.)

### 4. Record local SHA-256 hashes

```powershell
Get-FileHash -Algorithm SHA256 examples\edge-rust\dist\rebot-edge, examples\so101-edge\dist\so101-edge | Format-Table -AutoSize
```

On POSIX hosts, use `sha256sum examples/edge-rust/dist/rebot-edge examples/so101-edge/dist/so101-edge`.

### 5. Verify idle state and upload staged binaries

Check both health endpoints over LAN first; abort if either shows `"playing":true` or
`"teleop_active":true`:

```powershell
curl.exe -s http://192.168.50.142:8081/health
curl.exe -s http://192.168.50.142:8082/health
```

Upload to `/tmp/*.new` (never overwrite running binaries directly):

```powershell
scp -o BatchMode=yes examples/edge-rust/dist/rebot-edge qh812@192.168.50.142:/tmp/rebot-edge.new
scp -o BatchMode=yes examples/so101-edge/dist/so101-edge qh812@192.168.50.142:/tmp/so101-edge.new
```

### 6. Smoke-test on the Pi, back up, install, and restart

Run the smoke test **before** stopping services so a bad binary never disrupts the live board:

```powershell
ssh -o BatchMode=yes qh812@192.168.50.142 "chmod +x /tmp/rebot-edge.new /tmp/so101-edge.new && /tmp/rebot-edge.new --help > /dev/null && /tmp/so101-edge.new --help > /dev/null && echo SMOKE_OK"
```

Once `SMOKE_OK` is confirmed, back up the current binaries, swap them in, clean up `.new`, and
restart both services:

```powershell
ssh -o BatchMode=yes qh812@192.168.50.142 "cp /usr/local/bin/rebot-edge /tmp/rebot-edge.bak && cp /usr/local/bin/so101-edge /tmp/so101-edge.bak && sudo systemctl stop rebot-edge so101-edge && sudo install -m 755 -o root -g root /tmp/rebot-edge.new /usr/local/bin/rebot-edge && sudo install -m 755 -o root -g root /tmp/so101-edge.new /usr/local/bin/so101-edge && rm -f /tmp/rebot-edge.new /tmp/so101-edge.new && sudo systemctl start rebot-edge so101-edge && echo DEPLOY_OK"
```

### 7. Verify deployment

On the Pi:

```powershell
ssh -o BatchMode=yes qh812@192.168.50.142 "sha256sum /usr/local/bin/rebot-edge /usr/local/bin/so101-edge; ls -la /usr/local/bin/rebot-edge /usr/local/bin/so101-edge; systemctl is-active rebot-edge so101-edge; journalctl -u rebot-edge -u so101-edge -n 20 --no-pager"
```

Confirm:
- Both SHA-256 digests match Step 4 (case-insensitive).
- Both units report `active` with clean startup logs.
- Both LAN `/health` probes return `"ok":true`, `"allow_execute":true`, `"playing":false`,
  `"teleop_active":false` (if present in that build), `"can_up":true` on `:8081`, and a fresh low
  `uptime_s`:

```powershell
curl.exe -s http://192.168.50.142:8081/health
curl.exe -s http://192.168.50.142:8082/health
```

### 8. Clean up backups and check git hygiene

Once Step 7 passes:

```powershell
ssh -o BatchMode=yes qh812@192.168.50.142 "rm -f /tmp/rebot-edge.bak /tmp/so101-edge.bak"
git status --short
```

Confirm no build artifacts appear as untracked files.

## Stop & Rollback Conditions

| Failure | Action |
| :--- | :--- |
| `docker build --target test` fails or base image pull fails | Stop; do not build/upload. Report the failing test or image tag. |
| Either `/health` shows `"playing":true` or `"teleop_active":true` | Stop; do not interrupt an active arm. Ask the user to stop/park first. |
| `--help` smoke test fails on the Pi | Stop; remove `/tmp/*.new` and leave running services untouched. |
| Post-restart service fails `is-active` or `/health` | Restore from `/tmp/*.bak` (`sudo install -m 755 -o root -g root /tmp/<bin>.bak /usr/local/bin/<bin>`), restart, capture `journalctl -u <unit> -n 40 --no-pager`, and report. |
