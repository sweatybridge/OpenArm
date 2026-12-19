# B601-RS trajectory pipeline

One trajectory, two machines, one hand-off.

```
edge-rust/     the edge player: one static Rust binary (Raspberry Pi Zero W + MCP2515 HAT)
host/          planning runs in a Docker container (Pinocchio has no Windows wheels)
trajectories/  the hand-off: joint-space JSON with gravity feedforward
```

Why the split: `motorbridge` has no armv6l wheels and a damping-least-squares IK
solve costs ~1.3 s on a Pi Zero W, so **all planning happens off the board** and
the edge only ever sends joint angles and torques it was handed.

## The loop

```
  edge-rust dump          host/app/plan_with_pinocchio.py (container)        edge-rust
arm ───────────► current.json ──────────────────────────────► seq.json ───────────► arm
     (read 0x7019,          (their IK + Pinocchio g(q),         (50 Hz frames,
      no torque)             one tau per waypoint)               dry run by default)
```

```bash
# 1. edge: snapshot where the arm is (read-only)
./rebot-edge dump --ids 1,2,3,4,5,6,7 > current.json

# 2. host: plan with Seeed's stack, inside the container
docker build -t rebot-pino -f examples/host/Dockerfile.pinocchio .
pwsh -File examples/host/deploy/repeat_pino.ps1            # plan and save

# 3. edge: replay it (dry run first)
./rebot-edge trajectories/seq_pino_peel.json
sudo ./rebot-edge trajectories/seq_pino_peel.json --execute --track
```

On a POSIX host, the container can be run with a bind mount instead of
`docker cp` (from the repository root):

```bash
docker run --rm -v "$PWD:/work" rebot-pino python \
    /work/examples/host/app/plan_with_pinocchio.py --joints /work/current.json --out /work/seq.json
```

## Build the Rust player

```bash
# from the repository root; ARMv6 static binary for a Pi Zero W
docker build --target bin --output examples/edge-rust/dist examples/edge-rust
scp examples/edge-rust/dist/rebot-edge pi@raspberrypi.local:~

# or test, cross-compile, and selectively deploy only changed edge binaries (rebot-edge / so101-edge)
bash scripts/deploy_edge.sh --dry-run
bash scripts/deploy_edge.sh
```

Other targets (armv7, aarch64, x86_64) and every option are in
[`edge-rust/README.md`](edge-rust/README.md).

`rebot-edge dump` is the read-only pose snapshot: it reads parameter `0x7019`
from each motor and prints JSON. It enables nothing and sends no torque.
`rebot-edge` with a trajectory JSON is the player; `--execute` is the gate and
`--check` validates a file without touching CAN.

## The trajectory

`trajectories/seq_pino_peel.json` — 22.00 s, 660 waypoints at 30 Hz, motors 1-7:

| phase | time | what happens |
|---|---|---|
| peel + jaws open | 0 - 2.5 s | elbow +8° lifts the arm off its stop while the jaws open to 4.90 rad |
| transfer | 2.5 - 7.5 s | straight line +0.20 m forward, +0.30 m up, gripper held flat |
| close | 7.5 - 10 s | jaws to 2.46 rad (6 cm) |
| hold | 10 - 12 s | measurement window |
| return | 12 - 17 s | exact retrace |
| jaws | 17 - 22 s | open, close, back on the stops |

Every waypoint carries `tau`, the Pinocchio gravity torque of that pose, which
the edge player sends in the MIT frame's torque field.

![trajectory](trajectories/seq_pino_peel.png)

## Measured on the arm

| | hold error | orientation | dip at lift start |
|---|---|---|---|
| plan + `tau`, no peel | 61 mm | 6.6° | -15 mm |
| + elbow peel | 60 mm | 6.3° | 0.0 mm |
| **+ vendor gains (default)** | **23.6 mm** | **2.64°** | 0.0 mm |

The residual is the model's own error: the URDF under-predicts j2/j3 by ~3 Nm at
the folded pose, and `sag = residual / kp`. Stiffer joints therefore help
directly, which is why the vendor gains (kp 150 on j2/j3) are the default.

The Rust player has been measured from 30 Hz to 200 Hz on this arm; see
[`edge-rust/README.md`](edge-rust/README.md#measured-on-the-reference-arm).

## The model

`host/app/rebot_ik.py` carries the B601-RS chain transcribed from Seeed's
`urdf/RS/urdf/ReBot_Arm_RS.urdf`; the container reads the original file through
Pinocchio. The two were checked against each other: joint origins, axes and
limits identical, link masses and CoMs agreeing to 4e-9 m, gravity torques
agreeing to 0.000 Nm.

![model](host/docs/arm_model.png)

## Vendor configuration

`config/rebotarm_rs.yaml` in `reBotArm_control_py` is the reference:

| item | vendor | this repo |
|---|---|---|
| motor models | rs-06 on j1-j3, rs-00 on j4-j6 + gripper | same (`--model-spec` default) |
| motor ids | 0x01-0x07 | 1-7 |
| MIT kp | 50 / 150 / 150 / 50 / 50 / 50 / 50 | same (default) |
| MIT kd | 3 / 10 / 10 / 5 / 4 / 4 / 4 | same (default) |
| URDF / end frame | `ReBot_Arm_RS.urdf`, `gripper_end` | same model |

Not adopted: `tau_scale` 1.0/0.98/0.98/1/1/1 (2 % next to the model's 30-40 %
gap) and CAN `rate: 500` (this rig runs 1 Mbit/s).

## Phone camera -> plan

`host/` turns one still from a phone browser into a point in the base frame and
then into the same trajectory JSON. The live preview is WebRTC (WHIP through
MediaMTX); planning never sees the video. In both the phone page and the
workstation's `/live` page, one tap plans a point and a confirmed second tap
executes it -- or a run of numbered markers becomes one pass in a single
**Move arm**.

The workstation page also has a chat sidebar. A vision model reads the camera
still and calls a handful of tools to place those markers and run **Move arm**;
it never computes a pose, so the correspondence between what it sees and where
the arm goes stays the calibrated rig's business. Its endpoint and model live on
the host (`REBOT_LLM_*`), not in the page.

The extrinsics come from one of two places. On a bracket, they are fitted once
from the arm itself: take one still, tap the tool tip in it, and the rig sweeps
eight poses and fits -- no tag, no printed target, no measured position, and a
witness frame then refuses taps if the camera has moved since. One
`POST /calibrate/extrinsics` does the whole pass. On a handheld phone, an ArUco
tag in the frame supplies them per tap, so the tag has to stay in the same frame
as the target.

```bash
python examples/host/tests/selftest.py          # offline: no phone, no arm
docker compose -f examples/host/compose.yaml up -d --build
```

The host side is one compose file -- capture server, MediaMTX, the arm gateway
(Pinocchio, over HTTP to `rebot-edge serve` on the board) and a `tools` image for
the CLIs. See [`host/README.md`](host/README.md) for the map and
[`host/docs/phone-camera.md`](host/docs/phone-camera.md) for the detail.

## Files

| file | job |
|---|---|
| `edge-rust/src/main.rs` | the whole edge: CLI, dump, HTTP server, CAN, MIT frames, playback, logging |
| `edge-rust/Dockerfile` | static musl cross-build for armv6/armv7/aarch64 + host tests |
| `edge-rust/README.md` | build targets, trajectory schema, options, measured results |
| `host/Dockerfile.pinocchio` | python 3.11 + Pinocchio + `reBotArm_control_py`, pinned |
| `host/app/plan_with_pinocchio.py` | plans with their IK, adds `tau`, writes the JSON (runs in the container) |
| `host/deploy/repeat_pino.ps1` | one-shot: dump pose, plan, save, optionally replay |
| `host/app/rebot_ik.py` | the URDF transcription (model reference, used by the docs) |
| `host/compose.yaml` | capture, MediaMTX, arm gateway and tools |
| `host/app/` | the services, the vision code and both planners |
| `host/web/` | the phone page, the live viewer and their shared tap module |
| `host/tests/` | `selftest.py` (offline) and `browser_check.py` (headless Chrome) |
| `trajectories/seq_pino_peel.json` | the trajectory |

## Notes

- **The peel** exists because the parked pose rests on the j2 and j3 lower stops
  (both within 7 mrad of 0.000). Peeling the wrist and shoulder instead leaves j3
  pinned and the dip grows to -18 mm; the elbow is the binding stop, and 8° over
  the jaw-opening leg removes the dip entirely.
- **Dry run is the default.** Nothing moves without `--execute`.
- **The default 50 Hz stream needs no special frame path.** The Rust player
  builds MIT frames directly and is timestamp-driven; on the Zero W it measured
  20.0 ms mean ticks with 0 of 1100 late at 50 Hz (edge-rust README's rate table).
- **`--payload kg`** on the planner folds a held mass into `tau` (1 kg at the tool
  adds -2.77 / +5.08 / +2.84 Nm on j2/j3/j4 at the parked pose).
- **Limits are re-checked on the edge**; when the file's `limits` block matches
  the motor list, a waypoint outside it is refused before any frame is sent.
  The ±4π MIT range and 0.5 rad step checks always apply.
- The trajectory is bound to the gains only through the file's `trim` block (this
  file has none), so `--kp`/`--kd` can be changed freely.
