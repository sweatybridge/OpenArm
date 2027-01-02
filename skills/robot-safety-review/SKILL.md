---
name: robot-safety-review
description: >-
  Structured robotics safety audit for reBot (B601-RS / SO-101) edge kernels, teleop proxies,
  planners, WebRTC/media servers, and browser control UIs. Categorizes findings by strict
  severity tiers (P0 Safety Kernel -> P1 Control Path -> P2 Boundary/Media -> P3 Hygiene),
  putting Safety Kernel violations first, and verifies automated safety-invariant test coverage.
  Use when the user asks for a safety review, safety audit, hazard analysis, or pre-hardware
  check of robot control code or PRs.
version: 1.1.0
---

# Robotics Safety Review (`robot-safety-review`)

Perform an adversarial, read-only safety audit of robot control, teleoperation, planning, or
hardware-facing changes. Prioritize **physical hardware protection** over UX polish by anchoring
every finding to a **Trusted Safety Kernel** model.

> **Read-only by default:** Never edit files, apply fixes, or push commits during a review turn
> unless the user explicitly asks to apply fixes. Present the categorized report first and ask
> which findings to remediate.

---

## 1. Trust Boundary & Architecture Model

Before reading code, classify every file in scope into one of four trust tiers:

| Tier | Role | Repo Examples | Trust Assumption |
| :--- | :--- | :--- | :--- |
| **T0 — Safety Kernel** | Real-time actuator control & hardware limits | `apps/edge-b601/`, `apps/edge-so101/` | **Trusted Computing Base (TCB).** Must unconditionally protect hardware even if all higher layers are buggy, frozen, or malicious. |
| **T1 — Control Proxy / Planner** | Retargeting, IK, filtering, lease coordination | `apps/teleop/app/teleop.py`, `teleop_server.py`, `teleop_webrtc.py`, `apps/host/gateway/`, `apps/host/lib/` | **Untrusted by T0**, but responsible for deadman gating, collision checks, lease liveness, and safe error recovery. |
| **T2 — Client / Operator UI** | Leader input, deadman clutch, E-Stop trigger | `apps/teleop/web/teleop.js`, `index.html` | **Untrusted.** Browser tabs can freeze, lose focus, unplug USB, or drop packets at any millisecond. |
| **T3 — Media & Support** | Video capture, fan-out, tooling, docs | `apps/teleop/app/teleop_video.py`, `webcodecs-player.js` | **Isolated.** Must never block, crash, or starve T0/T1 or expose host SSRF / process leaks. |

---

## 2. Severity Taxonomy (Strict Ordering)

Always assign **exactly one** severity tier to every finding. **Any defect in the Safety Kernel
(T0) that weakens physical safety invariants is automatically `P0`.**

### `P0` — Critical (Safety Kernel Violation / Unbounded Hardware Risk)
**Verdict impact: Automatic `BLOCKED` — never run on physical hardware until fixed.**

Bugs in `T0` (or hardware drivers/bus code) that can violate physical invariants or bypass the
Safety Kernel:
- **Motion & torque bounds:** Missing, bypassable, or client-widenable joint limits, effort/torque
  limits (`tau_ff`), velocity limits, per-tick slew-rate clamps, or NaN/Inf handling.
- **Watchdog & deadman guarantees:** Broken or widenable setpoint watchdog, missing hardware CAN
  watchdog, or failure to hold/auto-park when the upstream sender disappears.
- **Stop & fault semantics:**
  - `POST /stop` returning `200` before motors are safely parked/disabled (e.g., startup-vs-stop
    or playback-vs-stop thread races).
  - Heavy arms (B601-RS) dropping under gravity instead of executing a gentle return home on normal
    stop / E-Stop / idle timeout, OR ramping a faulting actuator instead of cutting torque
    immediately on a hardware motor fault.
  - Fault frames ignored, cleared prematurely, or failing to abort the real-time loop.
- **Single-writer bus safety:** Concurrent CAN/serial access (e.g., teleop overlapping with
  trajectory playback or `GET /pose` racing on the bus).
- **Execution gate bypass:** Moving motors when `--allow-execute` is off or unauthenticated.

### `P1` — High (Control-Path Safety, E-Stop Reachability & Lease Integrity)
**Verdict impact: `BLOCKED` for live `REBOT_EXECUTE=1` hardware sessions.**

Bugs in `T1` / `T2` where T0 bounds still hold, but operator intent, E-Stop, or exclusive control
can fail:
- **E-Stop failure or masking:** `Esc` or E-Stop button ignored (e.g., blocked by focused inputs),
  blocked behind slow network/FFmpeg teardown, or rejected by wrong session/owner checks.
- **Deadman / calibration / pose-match bypass:** Omitted clutch defaulting open (`true`), clutch
  latching on blur/tab-switch/key-repeat, uncalibrated leader arms accepted, or pose-match gate
  skipped unexpectedly.
- **State divergence:** Speculative `q_cmd` or filter state advancing while edge rejects/drops
  setpoints, causing catch-up surges when connectivity returns.
- **Collision / workspace guards:** Broken worktop `min_z`, intermediate-link clearance, or
  inter-arm collision checks.
- **Orphaned or wedged control leases:** Peer disconnect, tab close (`pagehide`), or USB unplug
  during startup/claim leaving an energized arm or permanently wedged `In use` lock; missing idle
  reaper for frozen clients.

### `P2` — Medium (Boundary Hardening, Auth, Media & Resource Isolation)
**Verdict impact: `CONDITIONAL` — fix before LAN/multi-user deployment.**

Security exposure, resource exhaustion, or UX desyncs that do not violate motion safety directly:
- **Network/auth boundaries:** Unauthenticated non-loopback `REBOT_EXECUTE=1` without explicit
  opt-in, client-overridable safety parameters, or missing payload size caps.
- **SSRF / subprocess / resource leaks:** Client-supplied `rtsp://` or file paths passed to
  FFmpeg, argument injection, unbounded viewer/peer connections, or `VideoHub` subscribe/unsubscribe
  races orphaning FFmpeg processes or triggering `Device busy`.
- **UI/state desync:** Client continuing to poll/display active control after server release,
  fault, or restart (`403`/`409`/`502` or `/health` mismatch).

### `P3` — Low (Fail-Safe Defaults, Validation Hygiene & Diagnostics)
**Verdict impact: Non-blocking — address opportunistically.**

- Permissive parsing where strict `400` is cleaner (e.g., coercing missing `seq` to `0`).
- Minor protocol/naming inconsistencies (e.g., `force` vs `emergency` flag parity).
- Conservative geometry checks that cause benign false-positive holds without risking collision.
- Missing warning/fault surfacing in logs or HUD.

---

## 3. Audit Procedure

Execute these steps in order so Safety Kernel defects are never missed in noise:

1. **Map scope & trust tiers:** Inspect `git diff` / target files and list every touched file by
   tier (`T0` -> `T1` -> `T2` -> `T3`). Read the full relevant functions — never rely on diff
   hunks alone for locking, thread joins, or teardown paths.
2. **Audit `T0` (Safety Kernel) exhaustively:**
   - Check every constant ceiling (`watchdog_ms`, `max_step_rad`, joint/effort/velocity limits)
     both at HTTP ingress and inside the real-time loop.
   - Trace all lifecycle transitions: `Idle -> Starting -> Active -> Stopping -> Idle`, `Fault`,
     `Timeout`, and `Teleop <-> Play` handoffs. Verify `POST /stop` at *any* millisecond joins
     the control thread before returning `200`.
   - Verify shutdown semantics (e.g., B601 gentle return home holding gripper on software stop vs.
     immediate disable on hardware motor fault; SO-101 torque release).
3. **Audit `T1` (Control Proxy) & `T2` (Client UI):**
   - Trace concurrent failure scenarios: peer disconnect mid-start, USB unplug mid-claim, edge
     `503`/`409`/`ConnectionError` mid-track, frozen browser tab, tab blur/visibility loss, and
     `Esc` pressed while any input/select/button is focused.
   - Verify fail-closed defaults (`clutch = false`), calibration gates, and non-speculative
     state updates.
4. **Audit `T3` (Media & Boundaries):**
   - Check subprocess lifecycle (`terminate`/`kill`, `finally` cleanup, rapid viewer churn),
     URL/device validation, peer caps, and non-loopback auth gates.
5. **Audit Invariant Test Coverage:**
   - Verify that every `P0` and `P1` guarantee is backed by an automated test (adversarial
     inputs, ceiling clamping, fault/error injection, concurrent start/stop/disconnect races),
     not only happy-path tests.
6. **Look for structural simplifications:**
   - Whenever a `P1`/`P2` finding stems from cross-layer state synchronization, note if moving
     the invariant down into `T0` (the Safety Kernel) eliminates the whole bug class.

---

## 4. Required Output Format

Present the review using this exact structure:

```markdown
## Safety Review Verdict: BLOCKED | CONDITIONAL | PASS

**Scope audited:** <commit/PR/files grouped by T0–T3>
**Summary:** <count of P0 / P1 / P2 / P3 findings and overall hardware readiness>

### P0 — Critical (Safety Kernel)
1. **<Concise title>**
   - **Where:** [`symbol`](file:///abs/path#L10-L20)
   - **Hazard / Failure scenario:** <Concrete trigger and physical/kernel impact>
   - **Fix:** <Minimal, structural fix — prefer enforcing in T0>

### P1 — High (Control Path & Lease Integrity)
...

### P2 — Medium (Boundary, Auth & Media Isolation)
...

### P3 — Low (Defaults & Hygiene)
...

### Safety-Invariant Test Gaps
- <Bullet list of any P0/P1 invariants lacking automated tests>
```

Rules for the report:
- Omit empty severity sections (or write `None found.` under `P0` explicitly so the user sees
  the Safety Kernel passed).
- Every finding MUST cite verified file paths and line numbers — never report speculative bugs
  without reading the exact lines.
- Conclude by asking the user which findings they want fixed (e.g., all `P0`+`P1`, or everything)
  before editing any files.

---

## 5. Multi-Round Audit & Fix Loop Orchestration (Token-Efficient Fresh Eyes)

When asked to review, fix, and loop until no `P0`/`P1` findings remain across the repository,
preserve **true fresh-eyes coverage** while avoiding redundant exploration and multi-round churn:

1. **Pre-index production slices before delegating:**
   - Run [`scripts/area_index.py`](./scripts/area_index.py) (`--since <prev_clean_sha>` on Round 2+)
     to get the canonical sorted list of production files and `1-N` line cutoffs (automatically
     stopping before `#[cfg(test)]` in Rust and skipping `tests/`, `Dockerfile`, and build files).
   - Paste the exact target file paths and `1-N` line bounds into each auditor's prompt in
     canonical order so auditors spend turns auditing instead of hunting, and independent fresh-eyes
     passes over the same commit maximize prompt-cache reuse.
2. **One auditor per area (never overlapping lens subagents):**
   - Delegate **1 fresh-eyes read-only (`research`) auditor per area** (`edge-b601`, `edge-so101`,
     `teleop`, `host-gateway`, `host-substrate-lib`).
   - Only split a large area along **disjoint** code partitions (e.g., `gateway/planner/` vs.
     `gateway/capture/`) when it exceeds a comfortable single-context window — never spawn multiple
     auditors over the same files by hazard lens (that multiplies input tokens and misses
     cross-cutting bugs).
   - Apply fixes directly in the parent agent rather than spawning `self` fixer subagents.
3. **Require in-agent orthogonal axis sign-off (prevent early stopping):**
   - Instruct each single auditor not to stop after finding 3–5 bugs; require a 1-line `PASS` or
     finding reference for every applicable hazard axis before finishing:
     - **Bounds & Quantization:** joint/velocity/torque/gain ceilings, NaN/Inf, wire encoding.
     - **Timing & Watchdogs:** CAN/serial/host watchdogs, keepalives during slow/sparse waits, RX
       freshness/stale-feedback timeouts.
     - **Concurrency, Lifecycle & E-Stop:** lock ordering, `/stop` preemption & thread join,
       partial disable failures, hardware-fault vs. software-stop shutdown, lease/SQL exclusion
       locks.
     - **Boundaries & Geometry:** CSRF/Origin/Content-Type, `stop_epoch`, arm identity,
       world/arm frame transforms, worktop/self/inter-arm collision guards.
4. **Run an invariant-class sibling sweep before committing each round:**
   - Whenever fixing a `P0`/`P1`, immediately grep (`rg`) the repo for all sibling sites sharing
     that invariant class (e.g., every plan persistence site for `stop_epoch`, every arm-ID/kind
     check, every `frame` parser, every blocking sleep inside a watchdog-protected loop) and close
     all siblings in the same commit so the next fresh-eyes round finds genuinely new defects
     instead of trivial siblings.
5. **Graduate clean areas and cap concurrency:**
   - Maintain a short ledger of verified invariants + `last_clean_sha` per area. Once an unmodified
     area returns `0 P0, 0 P1 — CLEAN` across **two** independent fresh-eyes passes (or remains
     unmodified since its last clean pass after Round 2), freeze it unless a later edit touches its
     files or shared interfaces.
   - Keep active subagent concurrency at **1–2** (strictly 1 on tight quotas) to avoid mid-flight
     quota failures, and retire finished subagents cleanly.
   - If the user explicitly opts into tiered models, use a two-stage fresh-eyes funnel (`flash`
     wide scan for candidate sites → top-tier model for deep proof & trigger verification).

