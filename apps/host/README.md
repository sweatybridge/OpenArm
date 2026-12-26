# Host side

Everything that runs off the board: the phone camera, the planner, and the two
pipelines that turn a pose into a trajectory.

```
phone / workstation  --tap-->  capture_server (opencv)  -->  planner_server (Pinocchio)
                                      |                              |
                                      |  durable execute->oracle     |
                                      v                              v
                              activities (decode/extract/detect)   rebot-edge serve
                              <-- df.http -- Postgres -- HTTP -->  (board, :8081)
```

## What runs where

| service | image | listens on | job |
|---|---|---|---|
| `capture` | `Dockerfile` | `:8443` (LAN) | HTTPS for the phone, `/capture`, `/plan`, `/execute`, WHIP/WHEP relay |
| `mediamtx` | `bluenviron/mediamtx` | `:8189/udp`, `:8554` (RTSP), `127.0.0.1:9997` (API, host loopback) | WebRTC relay: phone publishes, `/live` reads |
| `planner` | `Dockerfile.pinocchio` | nothing | the arm gateway: edge `/pose`, planning, gated `/execute` |
| `activities` | `rebot-capture:local` | `:8766` (compose network) | isolated execute + recording ingest + extract + detect for the durable workflow |
| `tools` | `Dockerfile` | nothing | one-shot: calibration, tag, certificate, selftest |

`docker compose up -d --build` starts the first four; `tools` is a profile.
Paths inside and outside the containers are the same: the project root is `/app`,
shared libraries live in `lib/`, HTTP gateways in `gateway/`, one-shot tools in `cli/`,
the pages in `web/`, and authoritative state lives in the substrate (Postgres);
`work/` is disposable scratch.

## Two pipelines, one trajectory format

Both end in `rebot-joint-trajectory` JSON, validated by the player on the board.

**CLI planning** (offline / Pinocchio fallback):

```bash
docker build -t rebot-pino -f apps/host/Dockerfile.pinocchio .
docker run --rm -v "$PWD:/work" rebot-pino python \
    /work/apps/host/lib/plan_to_target.py \
    --joints /work/current.json --target /work/target.json --out /work/seq.json
```

**Tap pipeline** — phone or `/live`, no shell in the loop:

```bash
docker compose up -d --build
# tap an object in either viewport; the panel plans, then offers "Move the arm"
# switch either page to markers to collect points and run them in one pass
# or say what you want in /live's sidebar and let the agent place the markers
```

The `/live` sidebar is off until the host is told which model to use: see
`REBOT_LLM_URL` and `REBOT_LLM_MODEL` in `.env.example` and
[`docs/phone-camera.md`](docs/phone-camera.md#talking-to-it-the-agent-sidebar).
Its conversations are replayable without a browser:

```bash
python apps/host/tests/agent_eval.py --list    # cases and uncovered captures
python apps/host/tests/agent_eval.py --runs 3  # same set, three times each
```

The tap pipeline is documented end to end in
[`docs/phone-camera.md`](docs/phone-camera.md); the board side is
[`../edge-b601/README.md`](../edge-b601/README.md#http-server). Once a rig has
been fitted, it is stored in the Postgres substrate (and materialized to
`work/calib/extrinsics-fixed.json` as scratch cache at startup): the
camera is fixed and no tag is placed anywhere. Until then, the handheld phone
path uses the ArUco tag. The rig comes either from one still that sees the base
tag (`POST /capture/pose` — no arm motion) or from one tap:
`POST /calibrate/extrinsics` drives the arm through eight poses, takes the
stills, and writes the rig or refuses with the reason.

## Layout

```
compose.yaml              the host stack
Dockerfile                host image: aiohttp + opencv  (capture, activities, tools, tests)
Dockerfile.pinocchio      planner image: Pinocchio + reBotArm_control_py
requirements.txt          the host image only; the planner installs its own
.env.example              REBOT_HOST_IP, REBOT_EDGE_URL, camera, tag, gates

gateway/                  long-running HTTP / WebRTC / MCP servers & app-layer stores
  capture_server.py       HTTPS endpoint facade + capture/{common,assets,planning,calibration,agent,mcp,...}
  planner_server.py       arm gateway facade + planner/{state,edge,planning,execution,groups,priors}
  runtime_tools.py        MCP tool catalog and JSON-RPC handler
  library.py              saved skill/task store
  trace.py                file-mode session trace recorder
  object_priors.py        calibrated physical object prior store
  arm_config.py           world.arm_config loader
  healthcheck.py          compose healthcheck for the capture service

cli/                      pure one-shot operator CLIs
  calibrate_intrinsics.py checkerboard fit -> work/calib/<device>.json
  calibrate_extrinsics.py capture -> base-tag rig or tool-tip sweep -> extrinsics-<mount>.json
  identify_cad.py         whole-pose CAD projection hillclimb CLI
  make_cert.py            local CA + leaf certificate for the phone (writes config/tls/)

lib/                      shared Python IK, vision, calib, oracle, media safety, CAD (imported downward by gateway/, cli/, substrate/, benchmarks/, teleop/)
  b601_ik.py              the B601-RS URDF transcription, FK/IK & gravity model
  so101_ik.py             the SO-101 URDF transcription & FK/IK model
  multi_arm.py            multi-arm workspace & partner-arm coordination helpers
  traj.py                 payload assembly, friction feedforward + the player's schema checks
  sweep.py                the fixed eight-pose calibration sweep + clearance check
  plan_to_target.py       Pinocchio offline/fallback planner facade + pinocchio_plan/
  probe_telemetry.py      generalized grasp/twist/press/slide telemetry evaluator
  uncap_probe.py          uncap probe windowing and partner load polling
  locate_target.py        capture -> base-frame point (rig or tag PnP + plane)
  calib.py                intrinsics: load, rescale, fingerprint
  extrinsics.py           the rig: DLT + LM, burst/pinning guards, covariance, predicted click error
  calib_guard.py          12-DOF Huber-IRLS eye-to-hand tag solver with conditioning & hold-out checks
  base_marker.py          the base ArUco tag: printable sheet, placement spec, PnP pose
  witness.py              did the camera move? background patches, arm masked
  auto_calibrate.py       drives the sweep, grabs the stills, finds the tip
  identify.py             accuracy map, sag-map fitting, coverage planning
  oracle.py               hold matching, residual attribution, verdict rules
  oracle_vision.py        green-tip detection, grasp verification, single/dual-cam measurement
  camera.py               RTSP / HTTP snapshot / device frames
  mediamtx.py             MediaMTX control API: record a sweep, find its segments
  sweep_video.py          the sweep's pose log -> the recorded frame for each pose
  media_safety.py         FFmpeg / H.264 / response safety guards
  field_guards.py         bounded numeric/string validators
  vlm_boundary.py         strict JSON & VLM payload boundary checks
  mcap_export.py          canonical MCAP episode writer & doctor validator
  live_trace.py           non-blocking binary servo telemetry, ordinal freshness tracker, camera-servo join
  tool_props.py           G-code printed mass/COM/inertia integrator & parallel-axis combiner
  pg_bridge.py            shared substrate sys.path & SubstrateStore session helper
  cad/                    pinned B601-RS & SO-101 URDFs, visuals.json, fetch.py, SOURCES.md

substrate/                Postgres substrate: pgrx rebot_kinematics, migrations/, migrate.py,
                          store.py + repos/, workflow_service.py + activities/, unified test runner
web/                      phone page, shared api/stream/video/geometry modules, reach, locate, WebGL CAD viewer
tests/                    selftest.py (full offline pipeline), mujoco_edge.py (CPU MIT digital twin),
                          preflight_check.py (read-only FK ruler check), servo_report.py, sysid.py,
                          test_pingpong_p0_p1.py, test_pingpong_non_rl_v2.py, browser_check.py, agent_eval.py
benchmarks/               X-Harness CPU evaluation suites and reference programs
deploy/                   mediamtx.yml
docs/                     phone-camera.md, xharness-benchmarks.md, arm_model.png
config/                   tls + bootstrap + calib/ (bench-default intrinsics, durable)
work/                     captures, calib cache, tags, out, recordings (disposable)
```

## Notes

- The planner image mounts `lib/` and `gateway/` read-only instead of copying them, so editing a
  planner does not need a rebuild: `docker compose restart planner`.
- `capture` and `tools` share one image; `tools` overrides the entry point.
- The arm gateway is the only process that talks to the board, and it publishes
  no port. The capture server is the only one exposed to the LAN.
- Execution is off twice: `REBOT_EXECUTE=0` on the host and, on the board,
  `rebot-edge serve` without `--allow-execute`.
