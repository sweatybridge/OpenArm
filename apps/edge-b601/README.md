# rebot-edge — the edge player as one Rust binary

The edge half of the B601-RS pipeline, in one static executable. Input is the
trajectory JSON that `host/app/plan_to_target.py` (or the Postgres planner) writes:

```
seq_pino_peel.json ──► rebot-edge ──► SocketCAN can0 ──► motors 1-7
```

Everything lives in `src/main.rs` (serde + libc only): the wire format, the
re-checked limits, the eased alignment, the dry-run default and the shutdown
ramp. There is no Python, numpy or `RobStride_Control` checkout to install on
the board.

## Build with Docker

The default target is **ARMv6 hard-float, statically linked musl** — the
Raspberry Pi Zero W (`armv6l`) running 32-bit Raspberry Pi OS:

```bash
# from examples/edge-rust
docker build --target bin --output dist .
file dist/rebot-edge
# ELF 32-bit LSB executable, ARM, EABI5 version 1 (SYSV), statically linked, stripped
```

`dist/rebot-edge` is the whole deliverable (~650 KB); copy it to the board. Other
boards are one build argument away:

| board | `--build-arg TARGET=` |
|---|---|
| Pi Zero W / Pi 1, 32-bit OS (default) | `arm-unknown-linux-musleabihf` |
| Pi 2 / 3 / 4, 32-bit OS | `armv7-unknown-linux-musleabihf` |
| Pi Zero 2 W / Pi 4 / 5, 64-bit OS | `aarch64-unknown-linux-musl` |
| workstation / CI | `x86_64-unknown-linux-musl` |

```bash
docker build --target bin --output dist \
    --build-arg TARGET=aarch64-unknown-linux-musl .
```

The musl targets are self-contained: rustc links its bundled libc with
`rust-lld`, so the image needs no cross C toolchain and the result has no glibc
version to match on the board.

Run the unit tests (host architecture, inside the build image):

```bash
docker build --target test .
```

The tests include byte-for-byte golden vectors for the MIT frame encoding, so
a change to the frame scaling fails the build. A second test
runs bring-up and the whole playback loop against an in-memory motor simulator,
so the control loop is covered without hardware.

`--check` on a workstation, without a CAN interface:

```bash
docker build --target hostrun -t rebot-edge-host .
docker run --rm -v "$PWD/../trajectories:/data:ro" rebot-edge-host \
    --check /data/seq_pino_peel.json
```

(Docker Desktop must be allowed to share the repository path for the bind mount;
on Linux this just works.)

## Run on the board

```bash
scp dist/rebot-edge pi@raspberrypi.local:~
ssh pi@raspberrypi.local
chmod +x rebot-edge

sudo systemctl start can0-setup.service      # bring can0 up at 1 Mbit/s
ip -details link show can0

./rebot-edge --check trajectories/seq_pino_peel.json   # offline sanity check
./rebot-edge trajectories/seq_pino_peel.json           # dry run: reads poses, no frames
sudo ./rebot-edge trajectories/seq_pino_peel.json --execute --track
```

The dry run still opens the CAN socket and reads `0x7019` from every motor
(read-only, no torque). `--check` is the only mode that touches nothing at all.

`--execute` prints the drift between the plan's start pose and the measured one,
refuses to start if it is more than 20°, eases onto the plan start with
`--ramp`, streams the waypoints, then ramps home and disables torque. Every
exit -- normal end, fault, Ctrl-C or SIGTERM -- takes the same single ramp
home: a cosine ease capped at 1.05 rad/s, at least 3 s, timed by the distance
it covers rather than a constant, so a long return is not rushed. At that cap
an open gripper auto-closes in about 7.3 s (half-closed in about 3.7 s); the
arm joints return at the same rate. On a gripper stall the measured blocked
opening is held instead, so the return does not resume the press. Ctrl-C or
SIGTERM interrupts at the next tick, ramps home the same way and then disables.

## Pose snapshot

The planner's `--joints` input is a read-only pose JSON, produced by the `dump`
subcommand:

```bash
./rebot-edge dump --ids 1,2,3,4,5,6,7 > current.json
# {"ids":[...],"q":[...],"timestamp":"...Z","channel":"can0","note":"..."}
```

`dump` reads parameter `0x7019` from each motor, enables nothing and sends no
torque. It needs `can0` up, like the player.

## HTTP server

`serve` exposes the same two operations over the network, so the host does not
need ssh, a key, or anything copied onto the board:

```bash
sudo ./rebot-edge serve --listen 0.0.0.0:8081 --token "$(cat /etc/rebot-edge.token)"
# dry runs only until you say otherwise:
sudo ./rebot-edge serve --listen 0.0.0.0:8081 --token ... --allow-execute
```

| request | does |
|---|---|
| `GET /health` | version, channel, `can_up`, `allow_execute`, `gripper_stall_s`, `playing`, uptime; no token needed |
| `GET /pose` | the `dump` JSON, same fields, read-only |
| `POST /play?dry=1` | validates the body (`--check`), moves nothing |
| `POST /play` | plays the body's trajectory; needs `--allow-execute` and the token |
| `POST /stop` | SIGTERM to the playing child: ramp home, then drop torque |

The body of `POST /play` is the trajectory JSON itself -- the host posts the file
it just planned, so nothing is copied onto the board and there is no second
transport. `?kp=` and `?kd=` override the gains the server was started with.

The server does not reimplement the player. It writes the body to a temp file and
re-executes this same binary with `--check` or `--execute`, which means one
validation, one playback loop and one signal handler for both paths; an invalid
body is rejected before any child starts, and a crash in the player cannot take
the server with it. One trajectory at a time: a second `POST /play` while playing
gets `409`, and `POST /stop` is the way out. Bodies are capped at 4 MB and the
connection count at 32, so a stray client cannot exhaust the board.

**Auth and exposure.** A non-loopback `--listen` without `--token` is refused at
startup (override with `--allow-no-token` on a bench you trust). There is no TLS:
this is a LAN service, and the honest boundary is "the board's network plus a
shared secret". Do not port-forward it.

### Deploying it

```bash
# 1. cross-build for the board (armv6 here; see the TARGET list at the top)
docker build --target bin --output dist \
    --build-arg TARGET=arm-unknown-linux-musleabihf examples/edge-rust

# 2. copy and install
scp dist/rebot-edge qh812@raspberrypi:/tmp/
scp examples/edge-rust/rebot-edge.service qh812@raspberrypi:/tmp/
ssh qh812@raspberrypi
  sudo install -m 755 /tmp/rebot-edge /usr/local/bin/rebot-edge
  head -c 32 /dev/urandom | base64 | tr -d '\n' | sudo tee /etc/rebot-edge.token
  sudo chmod 600 /etc/rebot-edge.token
  sudo install -m 644 /tmp/rebot-edge.service /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl enable --now rebot-edge

# 3. check it from the workstation
curl -s http://<board-ip>:8081/health
```

[`rebot-edge.service`](rebot-edge.service) is the unit: it starts after
`can0-setup.service` when that unit is enabled (the CAN HAT guide enables it;
the unit only orders after it, it does not pull it in), restarts on failure,
and reads the token from `/etc/rebot-edge.token` so it never appears in `ps`.
Drop `--allow-execute` from its `ExecStart` to keep the board read-only over
HTTP.

## Input

The file is the planner's `rebot-joint-trajectory` format. Only a subset is used
at runtime; everything else is shown in the banner.

```jsonc
{
  "format": "rebot-joint-trajectory",
  "control_hz": 30,                    // replayed at this rate (clamped 5..200)
  "ids": [1, 2, 3, 4, 5, 6, 7],        // motor IDs, 1..7, unique
  "limits": [[-2.8, 2.8], ...],        // re-checked here, +/- 2 mrad tolerance
  "duration_s": 22.0,                  // banner only
  "hold_start_s": 10.0, "hold_end_s": 12.0,
  "waypoints": [
    {"t": 0.033, "q": [0.0049, ...], "tau": [-0.0, 1.54, ...]}
  ]
}
```

Checks performed before anything is enabled:

- `format`, at least two waypoints, monotonic `t`, one `q` per motor;
- every `q` inside the file's `limits` (when the lengths match) and outside no
  limit by more than 2 mrad;
- at most 0.5 rad between consecutive waypoints (sanity);
- every `q` inside the MIT frame's ±4π range, rather than letting the frame
  encoder clip it silently;
- `tau` present on every waypoint or none, finite, one per motor;
- finite numbers throughout, no duplicate motor IDs.

## Options

| option | meaning |
|---|---|
| `--channel IFACE` | SocketCAN interface, default `can0` |
| `--model MODEL` | fallback MIT model, default `rs-00` |
| `--model-spec SPEC` | per-joint models, default `1:rs-06,2:rs-06,3:rs-06` |
| `--kp SPEC` | default `50,2:150,3:150` (vendor gains) |
| `--kd SPEC` | default `3,2:10,3:10,4:5,5:4,6:4,7:4` |
| `--ramp S` | ease-on time, default 2.0 s (clamped 0.5..10) |
| `--speed X` | time scale, default 1.0 (clamped 0.1..5) |
| `--delay S` | hold the start pose before moving |
| `--max-follow-error RAD` | abort when a joint lags by more than this (checked once a second of trajectory time) |
| `--gripper-stall SECONDS` | abort when motor 7 is >0.15 rad from its command and moving <0.08 rad/s for this long; `0` disables, otherwise 0.1..5.0 s |
| `--can-watchdog-ms MS` | firmware CAN timeout (`0x7028`, 20 ticks/ms) programmed and read back before enable; default `500` ms (`0` disables) |
| `--watchdog-ms MS` | host supervisory command-completion watchdog; default `500` ms (`0` disables) |
| `--feedback-timeout S` | abort playback if any motor stops replying with status frames for this long; default `0.5` s (`0` disables) |
| `--tx-pace-us US` | inter-frame spacing between consecutive motor CAN TX writes; default `120` µs (`0` disables, max `2000`) |
| `--log FILE` | write commanded/measured angles as `rebot-trajectory-log` JSON |
| `--allow-kp-mismatch` | replay a sag-compensated file at another `kp` |
| `--stay-enabled` | leave torque on at exit |
| `--active-report` | enable Type-24 motor active reporting during playback |
| `--track` | print measured angles at 25/50/75/100 % |
| `--execute` | actually move; without it the player is read-only |
| `--check` | validate/describe the file offline, no CAN |
| `--fast-frames` | accepted for command-line compatibility; frames are always hand-built |

`--sdk-path` is rejected with a hint: there is no SDK to find.

## Higher rates

`control_hz` is accepted up to 200 Hz. Playback is driven by the waypoint
timestamps, so generate a trajectory at the rate you want — either replan with
`plan_to_target.py --hz 100` (which also recomputes `tau`) or resample an
existing file (which preserves its path but linearly interpolates `tau`).
`--speed` is not a rate control: it shortens the whole motion and makes the arm
move faster.

Telemetry never waits in the control tick. With `--active-report` a reader
thread owns the receive side; otherwise each tick drains the status replies
already queued and keeps the last sample per joint. A 200 Hz run with `--log
--track` and no active reporting measured mean 5.0 ms, p95 5.0 ms, max 7.0 ms,
0 late ticks of 4400. The snapshot is typically the previous tick's reply, so a
logged `meas` can trail `cmd` by one tick — 5 ms at 200 Hz, 33 ms at 30 Hz.
Keep that in mind if the log is used for trim analysis.

## Motor active reporting

`--active-report` starts the reader thread, switches every motor to Type-24
active reporting after bring-up, and sends the disable frame on the way out
(including errors and SIGINT/SIGTERM; `CanBus::drop` retries if needed). The
request is the manual's `01 02 03 04 05 06 F_CMD` Type-24 frame, with `F_CMD=01`
to enable and `00` to disable.

Reports are Type-24 frames carrying the same position, velocity, torque and
temperature payload as Type 2. This firmware sends Type 24 even though the
manual summary calls it "report type 2", so the reader accepts both. The
interval comes from `EPScan_time` (0x7026, 5 ms units); the motor default is
10 ms (about 100 Hz), and the floor measured on this unit was roughly 13-17 ms
at the lowest setting, so 200 Hz reports are not available. Command replies
continue, so active reporting adds telemetry rather than replacing per-command
feedback.

Measured on this arm, with `--log --track`:

| control rate | actual | mean / p95 / max tick | late ticks | new CAN RX errors |
|---|---|---|---|---|
| 100 Hz | 22.00 s | 10.0 / 10.0 / 10.6 ms | 0 of 2200 | 5 |
| 200 Hz | 22.65 s | 5.1 / 6.4 / 12.7 ms | 24 of 4400 | 28 |

At 100 Hz the combination is usable: the control loop holds its 10 ms deadline,
though the MCP2515 still counted five RX errors from the report bursts. At
200 Hz the extra ~700 report frames/s (about 2,100 frames/s total) overloads the
Pi Zero W and MCP2515: the 22 s motion stretched to 22.65 s, 24 ticks were late,
and tracking degraded (gripper peak 0.77 rad vs 0.29 rad at 100 Hz active).
Use active reporting at 100 Hz or below; at 200 Hz leave it off. Both runs
switched reporting off at exit — zero Type-24 frames were seen afterwards.

## Behavior worth knowing

- **One static binary.** No Python, numpy, `python-can` or `RobStride_Control`
  on the board. MIT frames are built with integer scaling in `mit_frame`; the
  tests pin the exact wire bytes.
- **`--check`.** Validates and prints the plan on the workstation or in CI.
- **Strict input checks.** Duplicate IDs, non-finite values, partially present
  `tau`, angles outside ±4π, feedforward torque above `min(URDF effort, motor torque)`,
  velocities above `min(URDF velocity, motor velocity)`, and invalid/duplicate
  `--kp`/`--kd`/`--model-spec` values are refused up front, before any frame is sent.
- **Pre-enable checks & ownership-only cleanup.** `bring_up` requires every motor to
  report disabled (`mode=0`) and fault-free before enabling, programs and reads back
  the firmware CAN watchdog (`0x7028`), emits an immediate in-place hold batch, and
  records exact motor ownership so a partial startup failure disables only motors
  this process enabled.
- **Atomic tick emission & TX pacing.** Every command batch is validated across all
  joints before frame 0 is transmitted, with configurable inter-frame TX pacing
  (`--tx-pace-us`, default 120 µs) to avoid overloading the MCP2515 TX/RX buffers.
- **Watchdogs & feedback freshness.** Playback tracks per-motor RX packet counts and
  receive timestamps (`--feedback-timeout`) to catch silent RX loss, runs a host
  command-completion supervisor (`--watchdog-ms`), and coalesces overdue interior
  motion ticks instead of blasting catch-up bursts onto the CAN bus.
- **Reads have timeouts.** A missing motor reports after 500 ms instead of
  hanging forever in a blocking parameter read.
- **Non-blocking telemetry.** With `--active-report`, a reader thread owns the
  CAN receive side and publishes the latest status per joint. Without it, the
  playback loop drains already-queued status frames with a zero-timeout read,
  so `--log`, `--track` and follow-error checks never wait on the bus either.
- **`operstate` accepts `unknown`.** CAN interfaces (and `vcan`) often report
  `unknown` when administratively up; only `down` is treated as down, so the
  player also works against `vcan0` for bench tests.
- **Log timestamps are UTC** (`...Z`), not local time. The log uses the
  `rebot-trajectory-log` format.
- **Dump is included.** `rebot-edge dump` produces the planner's `--joints`
  input. It enables nothing; the playback path still needs only the trajectory.

## Measured on the reference arm

Raspberry Pi Zero W, kernel `6.6.20+rpt-rpi-v6`, `can0` at 1 Mbit/s (mcp251x),
2026-11-04. The same 22 s peel/lift/return path was played seven times; the 50,
100 and 200 Hz files were resampled from the 30 Hz plan (same path, `tau`
linearly interpolated between the 30 Hz samples):

| rate | waypoints | actual | mean / p95 / max tick | late ticks | post-run drift |
|---|---|---|---|---|---|
| 30 Hz (`--log`, blocking) | 660 | 22.00 s | 33.3 / 33.4 / 147.0 ms | 2 of 659 | 0.0056 rad |
| 50 Hz | 1101 | 22.00 s | 20.0 / 20.0 / 21.8 ms | 0 of 1100 | 0.0048 rad |
| 100 Hz | 2201 | 22.00 s | 10.0 / 10.0 / 13.4 ms | 0 of 2200 | 0.0053 rad |
| 200 Hz (unlogged) | 4401 | 22.00 s | 5.0 / 5.0 / 7.2 ms | 0 of 4400 | 0.0187 rad |
| 200 Hz (`--log --track`, no-wait) | 4401 | 22.00 s | 5.0 / 5.0 / 7.0 ms | 0 of 4400 | 0.0181 rad |
| 100 Hz + active report | 2201 | 22.00 s | 10.0 / 10.0 / 10.6 ms | 0 of 2200 | 0.0183 rad |
| 200 Hz + active report | 4401 | **22.65 s** | 5.1 / 6.4 / 12.7 ms | 24 of 4400 | 0.0185 rad |

All runs exited 0, returned to the start pose and disabled torque. The 30 Hz row
predates the zero-wait/reader split, so its 147 ms maximum and two late ticks
are the blocking status poll. The active-report rows add 700 Type-24 frames/s
to the command replies; 100 Hz is the highest rate that stayed on schedule on
this board.

The 200 Hz post-run drift is a joint-6 wrist sag after torque is dropped (the
200 Hz runs started about 0.019 rad off and the align ramp corrected it), not a
tracking error at speed. Per-waypoint tracking: at 30 Hz, joints 1-6 peak at
1-87 mrad and the gripper at 0.41 rad; at 200 Hz without active reporting
(one-tick-old snapshot) joints 1-6 peak at 1.3-66 mrad and the gripper at
0.28 rad. With active reporting at 100 Hz the gripper peak is 0.30 rad; at
200 Hz it climbs to 0.77 rad as the timing slips. `--track` and `--log` share
the same snapshot instead of competing for the status stream.

## Gripper stall guard

The gripper is position-controlled, so a rigid body wider than the commanded
opening does not stop the motor by itself: the jaw sits at a position error and
the position loop keeps pressing. `--gripper-stall 0.3` watches motor 7 during
playback and aborts when the commanded-vs-measured gap stays above 0.15 rad while
the measured jaw speed is below 0.08 rad/s for 0.3 s. On a stall the player holds
the measured opening for the return ramp instead of closing further, then ramps
home and drops torque. The flag is off by default; the shipped
[`rebot-edge.service`](rebot-edge.service) enables 0.3 s.

This is a stall guard, not a force limit: a slightly oversized object that only
costs a few hundredths of a radian still presses gently, and a compliant object
can settle at a gap below the threshold. Size the object inside the commanded
opening when the grip matters.

## Safety

- Nothing moves without `--execute`.
- Torque is never enabled before the measured pose has been read and compared
  with the plan start.
- A fault frame, a failed status read or a follow-error aborts playback; the arm
  is ramped back to the pose captured at enable before torque is dropped.
- A gravity-loaded joint will sag when torque drops. Make sure the arm is
  resting safely before running.
- Active reporting is telemetry only, but it is switched off on exit. If the
  process is SIGKILLed, the motors keep reporting until the next power cycle;
  use `--active-report` with the normal Ctrl-C/SIGTERM path.

## Layout

```
examples/edge-rust/
  src/main.rs              the whole player: CLI, JSON, CAN, MIT frames, playback
  testdata/mini_trajectory.json   fixture used by the parser tests
  Dockerfile               cross-build (musl) + test + host-run stages
  Cargo.toml / Cargo.lock  pinned dependencies (libc, serde, serde_json)
```
