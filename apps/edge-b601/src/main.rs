//! rebot-edge - play a planned joint-space trajectory on a B601-RS over SocketCAN.
//!
//! A single-file, dependency-light player. It reads the trajectory JSON
//! produced by `host/app/plan_with_pinocchio.py`, re-checks it against the
//! file's own limits, and streams MIT frames at the file's control rate.
//! Planning stays on the workstation; the board only sends joint angles, the
//! optional gravity feedforward, and the optional velocity feedforward (the
//! MIT frame's kd term damps toward the commanded velocity; with v=0 it brakes
//! the motion itself).
//!
//! Safety model:
//!
//! * dry run is the default; nothing moves without `--execute`
//! * the file's joint limits and the per-waypoint step are checked again here
//! * the arm eases onto the planned start pose instead of jumping to it
//! * a fault frame or a follow error aborts, and the arm is ramped home before
//!   torque is dropped (unless `--stay-enabled`)
//! * Ctrl-C / SIGTERM ramp home before disabling
//!
//! `--check` validates a file and prints the plan without touching CAN, which is
//! useful on the workstation and in CI.
//!
//! Protocol reference: Seeed's `robstride_dynamics` (python/robstride_dynamics),
//! mirrored here byte for byte: extended CAN id = (type << 24) | (extra << 8) |
//! device id, host id 0xFF, big-endian MIT payload, little-endian parameter I/O.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::process::{Command as Process, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

// --------------------------------------------------------------------------- //
// Constants
// --------------------------------------------------------------------------- //

const TRAJECTORY_FORMAT: &str = "rebot-joint-trajectory";
const MAX_JOINT_STEP: f64 = 0.5; // rad between consecutive waypoints, sanity only
const MAX_COALESCE_STEP_RAD: f64 = 0.25; // rad cumulative jump cap when coalescing late ticks
const MIN_WAYPOINT_DT_S: f64 = 1e-4; // s minimum strictly-increasing timestamp step
const MAX_WAYPOINT_DT_S: f64 = 0.25; // s maximum initial offset or gap between consecutive waypoints
const MAX_TRAJECTORY_DURATION_S: f64 = 3600.0; // s hard ceiling on waypoint/trajectory timestamps
const MAX_DELAY_S: f64 = 300.0; // s hard ceiling on --delay
const DEFAULT_MAX_FOLLOW_ERROR_RAD: f64 = 0.35; // rad default arm following-error limit for serve
const PLAY_FOLLOW_ERR_DEBOUNCE_TICKS: u32 = 5; // consecutive ticks before following-error abort
const EXIT_DISABLE_FAILED: i32 = 2; // child exit code when torque disable fails
const LIMIT_TOL: f64 = 0.002; // encoders read a few mrad past a stop at rest
const MAX_KP: f64 = 150.0; // Nm/rad, vendor j2/j3 value
const MAX_KD: f64 = 10.0; // Nm/(rad/s), vendor j2/j3 value
const MIN_HZ: f64 = 5.0;
const MAX_HZ: f64 = 200.0;
const MIT_POSITION_LIMIT: f64 = 4.0 * std::f64::consts::PI;
const DEFAULT_MODEL_SPEC: &str = "1:rs-06,2:rs-06,3:rs-06";
const HOST_ID: u8 = 0xFF;
// Motor 7 is the gripper on the reference arm. `--gripper-stall` watches it
// during playback: a blocked jaw can sit at a position error indefinitely, with
// the position loop pressing, while every other joint tracks normally.
const GRIPPER_ID: u8 = 7;
const GRIPPER_OPEN_RAD: f64 = 4.90;          // rad, full open jaw position (matches b601_ik/config.rs)
const GRIPPER_OPEN_PEAK_SPEED: f64 = 3.0;    // rad/s, post-home gripper open speed cap
const GRIPPER_OPEN_MIN_S: f64 = 0.8;         // s, minimum post-home gripper open leg duration
const GRIPPER_STALL_ERROR: f64 = 0.15; // rad of commanded-vs-measured gap
const GRIPPER_STALL_VELOCITY: f64 = 0.08; // rad/s below which the jaw is "not moving"
const GRIPPER_STALL_MIN_S: f64 = 0.10;
const GRIPPER_STALL_MAX_S: f64 = 5.0;
// In `latch` mode, closing onto a rigid object clamps the jaw setpoint just
// inside the measured contact angle (~2 mm preload at kp=50 -> ~4 Nm) so the
// jaws keep a steady grasp through lift & transfer instead of aborting or
// over-pressing.
const GRIPPER_CONTACT_PRELOAD: f64 = 0.08; // rad (~1.9 mm) nominal preload at kp=50
const GRIPPER_PRELOAD_MIN_RAD: f64 = 0.04; // rad floor at high kp
const GRIPPER_PRELOAD_MAX_RAD: f64 = 0.14; // rad ceiling at low kp
const GRIPPER_NOMINAL_KP: f64 = 50.0;
const GRIPPER_RELEASE_MARGIN: f64 = 0.15;  // rad above latched angle to unlatch on open
// Closed-loop motor-7 closing-torque cutoff (`--gripper-max-torque`): watches
// live motor-7 torque feedback (-state.torque) every tick and latches the jaw
// setpoint as soon as closing torque hits the configured ceiling so fragile
// objects (e.g. plastic bottle caps) are never over-squeezed.
const GRIPPER_MAX_TORQUE_MIN_NM: f64 = 0.5;
const GRIPPER_MAX_TORQUE_CEILING_NM: f64 = 6.0;
const DEFAULT_GRIPPER_MAX_TORQUE_NM: f64 = 3.5;
const GRIPPER_TORQUE_DEBOUNCE_TICKS: u32 = 2; // 2 consecutive ticks (~40 ms at 50 Hz)
const GRIPPER_TORQUE_PRELOAD_MIN_RAD: f64 = 0.015;
// Adaptive object-stiffness & deformation cap: bounds inward jaw crush travel
// past first touch so soft/hollow/fragile objects (paper cups, thin caps, sponges)
// latch gently even under a higher torque ceiling.
const GRIPPER_TOUCH_TORQUE_NM: f64 = 0.50;
const GRIPPER_SOFT_STIFFNESS_NM_PER_RAD: f64 = 12.0;
const GRIPPER_MAX_DEFORMATION_RAD: f64 = 0.16;       // ~3.8 mm max inward crush past touch
const GRIPPER_STIFFNESS_MIN_TRAVEL_RAD: f64 = 0.03;  // ~0.7 mm travel before estimating k_obj
// Slip-triggered grip escalation: if a gently latched object starts slipping
// during carry/twist, tighten latched_q in bounded steps up to gripper_max_torque.
const GRIPPER_SLIP_ESCALATE_STEP_NM: f64 = 0.40;
const GRIPPER_SLIP_ESCALATE_SOFT_STEP_NM: f64 = 0.25;
const GRIPPER_SLIP_ESCALATE_MAX_STEPS: u32 = 4;
const GRIPPER_SLIP_ESCALATE_SOFT_MAX_STEPS: u32 = 1;
const GRIPPER_SLIP_ESCALATE_COOLDOWN_S: f64 = 0.25;
const GRIPPER_SLIP_DIP_FRAC: f64 = 0.55;
const GRIPPER_SLIP_INWARD_DRIFT_RAD: f64 = 0.025;    // ~0.6 mm inward slip drift
// Motor-7 proprioceptive grasp verification (replaces camera-based mid-transit
// guard): checks settled jaw compliance + hardware motor torque after close so
// both soft compliant bodies and hard rigid objects pass while empty air aborts
// before transit.
const EXIT_GRASP_MISSED: i32 = 3;
const GRASP_MIN_COMPLIANCE_RAD: f64 = 0.010; // rad at nominal kp=50 (~0.50 Nm)
const GRASP_MIN_TORQUE_NM: f64 = 0.45;       // Nm hardware closing torque (-state.torque)
const GRASP_TORQUE_MIN_DEFLECTION_RAD: f64 = 0.004; // rad deflection guard against zero-load torque noise
const GRASP_CLOSED_STOP_FLOOR_RAD: f64 = 0.04; // rad (~1 mm); below this, jaws are on the mechanical stop
const GRASP_SLIP_COMPLIANCE_RAD: f64 = 0.004;
const GRASP_SLIP_TORQUE_NM: f64 = 0.20;
const GRASP_SLIP_SUSTAIN_S: f64 = 0.20;
// The return ramp. The duration follows the same rule as the way out -- the
// cosine-calibrated peak-speed cap (peak = pi/2 x average) -- so a long way home
// is not rushed, and a short nudge still takes long enough to have a beginning
// and an end. The trapezoid profile's cruise stays under that cap for any ramp
// longer than ~0.4 s, so the formula remains a conservative floor.
const RETURN_PEAK_SPEED: f64 = 0.35; // rad/s, base speed for the return cap
const RETURN_MIN_S: f64 = 3.0;       // s, floor for any return ramp
// Every exit (normal end, fault, Ctrl-C/SIGTERM) ramps home at three times the
// base speed, so a fully open jaw closes in ~7.3 s (half-closed in ~3.7 s).
// The arm joints use the same duration.
const SHUTDOWN_PEAK_SPEED: f64 = 3.0 * RETURN_PEAK_SPEED;
// Velocity ramp at each end of an internally generated leg, seconds. Mirrors
// traj.py's RAMP_S: trapezoid velocity (short ramps, constant cruise) so slow
// legs do not linger below the drive's stiction breakaway speed (~0.2 rad/s).
const MOVE_RAMP_S: f64 = 0.25;

// RobStride communication types (see robstride_dynamics/protocol.py).
const COMM_OPERATION_CONTROL: u32 = 1;
const COMM_OPERATION_STATUS: u32 = 2;
const COMM_ENABLE: u32 = 3;
const COMM_DISABLE: u32 = 4;
const COMM_READ_PARAMETER: u32 = 17;
const COMM_WRITE_PARAMETER: u32 = 18;
const COMM_FAULT_REPORT: u32 = 21;
const COMM_ACTIVE_REPORT: u32 = 24;

const PARAM_MODE: u16 = 0x7005; // run_mode, int8: 0 = MIT
const PARAM_MECHANICAL_POSITION: u16 = 0x7019; // float32, rad
const PARAM_CAN_TIMEOUT: u16 = 0x7028; // canTimeout, uint32, 20000 ticks = 1 s (0 = off)
const CAN_TIMEOUT_TICKS_PER_MS: u32 = 20;
const DEFAULT_CAN_WATCHDOG_MS: u32 = 500;
const MAX_CAN_WATCHDOG_MS: u32 = 10_000;
const DEFAULT_HOST_WATCHDOG_MS: u32 = 500;
const MAX_HOST_WATCHDOG_MS: u32 = 10_000;
const DEFAULT_FEEDBACK_TIMEOUT_S: f64 = 0.5;
const MAX_FEEDBACK_TIMEOUT_S: f64 = 10.0;
const DEFAULT_TX_PACE_US: u64 = 120;
const MAX_TX_PACE_US: u64 = 2_000;

// URDF joint effort (Nm) and velocity (rad/s) limits from ReBot_Arm_RS.urdf
// (j1..j3: effort 36 Nm / vel 50 rad/s; j4..j6: effort 14 Nm / vel 40 rad/s;
// j7 gripper RS-00: effort 17 Nm / vel 50 rad/s).
fn urdf_effort_limit(motor_id: u8) -> f64 {
    match motor_id {
        1..=3 => 36.0,
        4..=6 => 14.0,
        _ => 17.0,
    }
}

fn urdf_velocity_limit(motor_id: u8) -> f64 {
    match motor_id {
        1..=3 => 50.0,
        4..=6 => 40.0,
        _ => 50.0,
    }
}

// Linux SocketCAN (avoid depending on libc definitions that musl may lack).
const AF_CAN: libc::c_int = 29;
const CAN_RAW: libc::c_int = 1;
// `struct can_frame.can_id` needs this flag for a 29-bit id; without it the
// kernel transmits an 11-bit standard frame and the motors silently ignore it.
const CAN_EFF_FLAG: u32 = 0x8000_0000;

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

// --------------------------------------------------------------------------- //
// Errors
// --------------------------------------------------------------------------- //

#[derive(Debug)]
struct Error(String);

impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self(error.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Self(error.to_string())
    }
}

type Result<T> = std::result::Result<T, Error>;

macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(Error::new(format!($($arg)*)))
    };
}

// --------------------------------------------------------------------------- //
// Trajectory file
// --------------------------------------------------------------------------- //

#[derive(Debug, Deserialize)]
#[allow(dead_code)] // `version` and `steps` are parsed for completeness, not printed
struct TrajectoryFile {
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    version: Option<u32>,
    #[serde(default)]
    created: Option<String>,
    #[serde(default)]
    control_hz: Option<f64>,
    #[serde(default)]
    ids: Vec<u8>,
    #[serde(default)]
    limits: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    steps: Option<String>,
    #[serde(default)]
    duration_s: Option<f64>,
    #[serde(default)]
    hold_start_s: Option<f64>,
    #[serde(default)]
    hold_end_s: Option<f64>,
    #[serde(default)]
    start_tcp: Option<Vec<f64>>,
    #[serde(default)]
    end_tcp: Option<Vec<f64>>,
    #[serde(default)]
    delta_xyz: Option<Vec<f64>>,
    #[serde(default)]
    peak_joint_speed: Option<f64>,
    #[serde(default)]
    worst_ik_residual_m: Option<f64>,
    #[serde(default)]
    sag_compensation: Option<Correction>,
    #[serde(default)]
    trim: Option<Correction>,
    #[serde(default)]
    grasp_checks: Vec<GraspCheckSpec>,
    #[serde(default)]
    gripper: Option<GripperMeta>,
    #[serde(default)]
    waypoints: Vec<Waypoint>,
}

#[derive(Debug, Clone, Deserialize)]
struct GripperMeta {
    #[serde(default)]
    open: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct GraspCheckSpec {
    #[serde(default)]
    marker: usize,
    t_start: f64,
    t_end: f64,
    #[serde(default)]
    #[allow(dead_code)]
    close_end_t: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    target_q: Option<f64>,
    #[serde(default)]
    min_meas_rad: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Waypoint {
    t: f64,
    q: Vec<f64>,
    #[serde(default)]
    tau: Option<Vec<f64>>,
    /// Velocity feedforward, rad/s. The MIT frame's kd term damps toward this
    /// velocity; without it (v=0) kd brakes the motion itself and the arm
    /// pulses at the waypoint rate. Optional: older files play with v=0.
    #[serde(default)]
    v: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct Correction {
    #[serde(default)]
    kp: BTreeMap<String, f64>,
}

#[derive(Debug)]
struct Trajectory {
    path: PathBuf,
    raw: TrajectoryFile,
    ids: Vec<u8>,
    hz: u32,
    has_tau: bool,
    peak_tau: f64,
    has_v: bool,
    peak_v: f64,
    start: Vec<f64>,
    last_t: f64,
    duration_s: f64,
}

fn load_trajectory(path: &Path) -> Result<Trajectory> {
    let text = fs::read_to_string(path)
        .map_err(|error| Error::new(format!("cannot read {}: {error}", path.display())))?;
    parse_trajectory(path, &text)
}

fn parse_trajectory(path: &Path, text: &str) -> Result<Trajectory> {
    let raw: TrajectoryFile = serde_json::from_str(text).map_err(|error| {
        Error::new(format!(
            "{}: cannot parse trajectory JSON: {error}",
            path.display()
        ))
    })?;
    let ids = raw.ids.clone();

    match raw.format.as_deref() {
        Some(TRAJECTORY_FORMAT) => {}
        other => bail!(
            "{}: not a {TRAJECTORY_FORMAT} file (found {})",
            path.display(),
            other
                .map(|value| format!("{value:?}"))
                .unwrap_or_else(|| "no 'format'".into())
        ),
    }

    if raw.waypoints.len() < 2 {
        bail!("{}: needs at least two waypoints", path.display());
    }
    if ids.is_empty() || ids.iter().any(|id| !(1..=7).contains(id)) {
        bail!("{}: 'ids' must list motor IDs 1..7", path.display());
    }
    for (index, id) in ids.iter().enumerate() {
        if ids[..index].contains(id) {
            bail!("{}: motor ID {id} is listed twice", path.display());
        }
    }

    for (index, waypoint) in raw.waypoints.iter().enumerate() {
        if waypoint.q.len() != ids.len() {
            bail!(
                "{}: waypoint {} has {} values for {} motors",
                path.display(),
                index,
                waypoint.q.len(),
                ids.len()
            );
        }
    }

    for (index, waypoint) in raw.waypoints.iter().enumerate() {
        if !waypoint.t.is_finite() {
            bail!("{}: waypoint {index} has a non-finite time", path.display());
        }
        if waypoint.t < 0.0 || waypoint.t > MAX_TRAJECTORY_DURATION_S {
            bail!(
                "{}: waypoint {index} time {} is outside [0, {MAX_TRAJECTORY_DURATION_S:.0}] s",
                path.display(),
                waypoint.t
            );
        }
        if waypoint.q.iter().any(|q| !q.is_finite()) {
            bail!(
                "{}: waypoint {index} has a non-finite joint angle",
                path.display()
            );
        }
        if let Some(tau) = &waypoint.tau {
            if tau.len() != ids.len() {
                bail!(
                    "{}: waypoint {} has {} tau values for {} motors",
                    path.display(),
                    index,
                    tau.len(),
                    ids.len()
                );
            }
            if tau.iter().any(|value| !value.is_finite()) {
                bail!(
                    "{}: waypoint {index} has a non-finite torque",
                    path.display()
                );
            }
        }
        if let Some(v) = &waypoint.v {
            if v.len() != ids.len() {
                bail!(
                    "{}: waypoint {} has {} v values for {} motors",
                    path.display(),
                    index,
                    v.len(),
                    ids.len()
                );
            }
            if v.iter().any(|value| !value.is_finite()) {
                bail!(
                    "{}: waypoint {index} has a non-finite velocity",
                    path.display()
                );
            }
        }
    }

    if raw.waypoints[0].t > MAX_WAYPOINT_DT_S {
        bail!(
            "{}: waypoint 0 time {:.6} s exceeds maximum initial offset {MAX_WAYPOINT_DT_S} s",
            path.display(),
            raw.waypoints[0].t
        );
    }

    for (index, pair) in raw.waypoints.windows(2).enumerate() {
        if pair[1].t < pair[0].t {
            bail!("{}: waypoint times are not monotonic", path.display());
        }
        let dt = pair[1].t - pair[0].t;
        if dt < MIN_WAYPOINT_DT_S {
            bail!(
                "{}: waypoints {} and {} have dt={dt:.6} s below minimum {MIN_WAYPOINT_DT_S} s \
                 (timestamps must be strictly increasing)",
                path.display(),
                index,
                index + 1
            );
        }
        if dt > MAX_WAYPOINT_DT_S {
            bail!(
                "{}: waypoints {} and {} have dt={dt:.6} s above maximum {MAX_WAYPOINT_DT_S} s",
                path.display(),
                index,
                index + 1
            );
        }
    }

    // Refuse anything that the MIT frame would silently clip: on a corrupt file
    // that means commanding +-4*pi instead of the angle that was asked for.
    for (index, waypoint) in raw.waypoints.iter().enumerate() {
        for (joint, q) in waypoint.q.iter().enumerate() {
            if q.abs() > MIT_POSITION_LIMIT + LIMIT_TOL {
                bail!(
                    "{}: joint {} at waypoint {} is {:+.3} rad, outside the MIT frame's +-{:.3} rad range",
                    path.display(),
                    ids[joint],
                    index,
                    q,
                    MIT_POSITION_LIMIT
                );
            }
        }
    }

    // Hardware joint limits + planner's own limits, re-applied here: a hand-edited
    // or truncated file must not be able to drive the arm outside hardware bounds
    // or somewhere the planner would have refused.
    check_against_limits(&raw, &ids)?;

    let has_tau = raw.waypoints.iter().any(|waypoint| waypoint.tau.is_some());
    if has_tau && raw.waypoints.iter().any(|waypoint| waypoint.tau.is_none()) {
        bail!(
            "{}: 'tau' is present on some waypoints but not all; add it everywhere or nowhere",
            path.display()
        );
    }
    let peak_tau = raw
        .waypoints
        .iter()
        .filter_map(|waypoint| waypoint.tau.as_ref())
        .flat_map(|tau| tau.iter())
        .fold(0.0_f64, |peak, value| peak.max(value.abs()));

    let has_v = raw.waypoints.iter().any(|waypoint| waypoint.v.is_some());
    if has_v && raw.waypoints.iter().any(|waypoint| waypoint.v.is_none()) {
        bail!(
            "{}: 'v' is present on some waypoints but not all; add it everywhere or nowhere",
            path.display()
        );
    }
    let peak_v = raw
        .waypoints
        .iter()
        .filter_map(|waypoint| waypoint.v.as_ref())
        .flat_map(|v| v.iter())
        .fold(0.0_f64, |peak, value| peak.max(value.abs()));

    let hz = raw.control_hz.unwrap_or(20.0);
    if !hz.is_finite() {
        bail!("{}: 'control_hz' is not a finite number", path.display());
    }
    let hz = hz.clamp(MIN_HZ, MAX_HZ) as u32;

    // The velocity must agree with the step gate: the fastest motion 0.5 rad
    // per waypoint permits at this rate is MAX_JOINT_STEP * hz. A v that
    // outruns the q series is corrupt, and the MIT frame would silently clip
    // it. The 0.1% slack absorbs the planner's six-decimal time rounding.
    if has_v {
        let ceiling = MAX_JOINT_STEP * f64::from(hz) * 1.001 + 1e-6;
        for (index, waypoint) in raw.waypoints.iter().enumerate() {
            if let Some(v) = &waypoint.v {
                for (joint, value) in v.iter().enumerate() {
                    if value.abs() > ceiling {
                        bail!(
                            "{}: joint {} at waypoint {} commands {:+.3} rad/s, above the \
                             {ceiling:.3} rad/s the step gate permits at {hz} Hz",
                            path.display(),
                            ids[joint],
                            index,
                            value
                        );
                    }
                }
            }
        }
    }

    let last_t = raw
        .waypoints
        .last()
        .map(|waypoint| waypoint.t)
        .unwrap_or(0.0);
    let duration_s = raw.duration_s.unwrap_or(last_t);
    if !duration_s.is_finite() || duration_s < 0.0 || duration_s > MAX_TRAJECTORY_DURATION_S {
        bail!(
            "{}: 'duration_s' ({duration_s}) must be finite and within [0, {MAX_TRAJECTORY_DURATION_S:.0}] s",
            path.display()
        );
    }

    for (ci, gc) in raw.grasp_checks.iter().enumerate() {
        if !gc.t_start.is_finite()
            || !gc.t_end.is_finite()
            || gc.t_start < 0.0
            || gc.t_end > MAX_TRAJECTORY_DURATION_S
            || gc.t_end <= gc.t_start
        {
            bail!(
                "{}: grasp_checks[{ci}] has invalid window [{}, {}]",
                path.display(),
                gc.t_start,
                gc.t_end
            );
        }
        if let Some(m) = gc.min_meas_rad {
            if !m.is_finite() || m < -0.1 {
                bail!(
                    "{}: grasp_checks[{ci}] has invalid min_meas_rad {m}",
                    path.display()
                );
            }
        }
    }

    Ok(Trajectory {
        path: path.to_path_buf(),
        ids,
        hz,
        has_tau,
        peak_tau,
        has_v,
        peak_v,
        start: raw.waypoints[0].q.clone(),
        last_t,
        duration_s,
        raw,
    })
}

fn b601_trajectory_hardware_limits(motor_id: u8) -> (f64, f64) {
    // Gripper motor 7 can rest slightly past 0.0 / 4.90 rad (matches planner's [-0.1, 5.0]);
    // arm joints 1..=6 strictly follow URDF hardware stops.
    if motor_id == GRIPPER_ID {
        (-0.10, 5.00)
    } else {
        b601_joint_limits(motor_id)
    }
}

fn check_against_limits(raw: &TrajectoryFile, ids: &[u8]) -> Result<()> {
    // Always enforce B601 hardware joint limits regardless of whether the file
    // omits or widens `raw.limits`.
    for (joint, &id) in ids.iter().enumerate() {
        let (hw_lower, hw_upper) = b601_trajectory_hardware_limits(id);
        let low = raw
            .waypoints
            .iter()
            .map(|waypoint| waypoint.q[joint])
            .fold(f64::INFINITY, f64::min);
        let high = raw
            .waypoints
            .iter()
            .map(|waypoint| waypoint.q[joint])
            .fold(f64::NEG_INFINITY, f64::max);
        if low < hw_lower - LIMIT_TOL || high > hw_upper + LIMIT_TOL {
            bail!(
                "joint {id} leaves its hardware limit [{hw_lower:.3}, {hw_upper:.3}]: {low:.3}..{high:.3}",
            );
        }
    }

    // Additionally enforce any caller-supplied limits as a tightening bound.
    if let Some(limits) = &raw.limits {
        if limits.len() == ids.len() {
            for (joint, limit) in limits.iter().enumerate() {
                if limit.len() != 2 {
                    bail!(
                        "limits[{}] must be [lower, upper], found {} values",
                        joint,
                        limit.len()
                    );
                }
                let (lower, upper) = (limit[0], limit[1]);
                if !lower.is_finite() || !upper.is_finite() || lower > upper {
                    bail!("limits[{joint}] is not a valid [lower, upper] pair");
                }
                let column: Vec<f64> = raw
                    .waypoints
                    .iter()
                    .map(|waypoint| waypoint.q[joint])
                    .collect();
                let low = column.iter().copied().fold(f64::INFINITY, f64::min);
                let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if low < lower - LIMIT_TOL || high > upper + LIMIT_TOL {
                    bail!(
                        "joint {} leaves its limit [{lower:.3}, {upper:.3}]: {low:.3}..{high:.3}",
                        ids[joint],
                    );
                }
            }
        }
    }

    if let Some(first) = raw.waypoints.first() {
        if first.t > MAX_WAYPOINT_DT_S {
            bail!(
                "waypoint 0 time {:.6} s exceeds maximum initial offset {MAX_WAYPOINT_DT_S} s",
                first.t
            );
        }
    }

    for (index, pair) in raw.waypoints.windows(2).enumerate() {
        let step = pair[0]
            .q
            .iter()
            .zip(&pair[1].q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if step > MAX_JOINT_STEP {
            bail!("waypoints jump {step:.3} rad, above the {MAX_JOINT_STEP:.2} sanity limit");
        }
        let dt = pair[1].t - pair[0].t;
        if dt < MIN_WAYPOINT_DT_S {
            bail!(
                "waypoints {} and {} have dt={dt:.6} s below minimum {MIN_WAYPOINT_DT_S} s",
                index,
                index + 1
            );
        }
        if dt > MAX_WAYPOINT_DT_S {
            bail!(
                "waypoints {} and {} have dt={dt:.6} s above maximum {MAX_WAYPOINT_DT_S} s",
                index,
                index + 1
            );
        }
        for (joint, &id) in ids.iter().enumerate() {
            let dq = (pair[1].q[joint] - pair[0].q[joint]).abs();
            let implied_vel = dq / dt;
            let urdf_lim = urdf_velocity_limit(id);
            if implied_vel > urdf_lim * 1.05 + 1e-6 {
                bail!(
                    "joint {id} between waypoints {} and {} implies velocity {implied_vel:.2} rad/s \
                     (|dq|={dq:.3} rad over dt={dt:.4} s), above URDF velocity limit {urdf_lim:.1} rad/s",
                    index,
                    index + 1
                );
            }
        }
    }

    Ok(())
}

/// Refuse any feedforward torque or velocity that exceeds the tighter of the
/// URDF joint limit, the configured motor model's MIT range, and (for motor 7)
/// `gripper_max_torque` — instead of letting `mit_frame()` silently clip it on
/// the wire or letting a trajectory crush a grasped object past the gripper cap.
fn check_against_models(
    trajectory: &Trajectory,
    models: &[Model],
    speed: f64,
    gripper_max_torque: f64,
) -> Result<()> {
    debug_assert_eq!(trajectory.ids.len(), models.len());
    let eff_speed = if speed.is_finite() && speed > 0.0 {
        speed
    } else {
        bail!("{}: non-finite or non-positive playback speed {speed}", trajectory.path.display());
    };
    for (index, waypoint) in trajectory.raw.waypoints.iter().enumerate() {
        if let Some(tau) = &waypoint.tau {
            for (joint, value) in tau.iter().enumerate() {
                let id = trajectory.ids[joint];
                let mut limit = urdf_effort_limit(id).min(models[joint].torque);
                if id == GRIPPER_ID && gripper_max_torque.is_finite() && gripper_max_torque > 0.0 {
                    limit = limit.min(gripper_max_torque);
                }
                if value.abs() > limit + 1e-6 {
                    bail!(
                        "{}: joint {} at waypoint {} commands feedforward torque {:+.3} Nm, \
                         above the {:.1} Nm limit (URDF {:.1} Nm / {} {:.1} Nm / gripper cap {:.1} Nm)",
                        trajectory.path.display(),
                        id,
                        index,
                        value,
                        limit,
                        urdf_effort_limit(id),
                        models[joint].name,
                        models[joint].torque,
                        if id == GRIPPER_ID && gripper_max_torque > 0.0 {
                            gripper_max_torque
                        } else {
                            limit
                        }
                    );
                }
            }
        }
        if let Some(v) = &waypoint.v {
            for (joint, value) in v.iter().enumerate() {
                let id = trajectory.ids[joint];
                let limit = urdf_velocity_limit(id).min(models[joint].velocity);
                let scaled_v = value * eff_speed;
                if value.abs() > limit + 1e-6 || scaled_v.abs() > limit + 1e-6 {
                    bail!(
                        "{}: joint {} at waypoint {} commands velocity {:+.3} rad/s \
                         (scaled {:+.3} rad/s at speed {:.2}x), \
                         above the {:.1} rad/s limit (URDF {:.1} rad/s / {} {:.1} rad/s)",
                        trajectory.path.display(),
                        id,
                        index,
                        value,
                        scaled_v,
                        eff_speed,
                        limit,
                        urdf_velocity_limit(id),
                        models[joint].name,
                        models[joint].velocity
                    );
                }
            }
        }
    }
    // Also check finite-difference |dq|/dt (scaled by playback speed) against the
    // tighter model velocity limit even when explicit `v` feedforward is omitted.
    for (index, pair) in trajectory.raw.waypoints.windows(2).enumerate() {
        let dt = pair[1].t - pair[0].t;
        if dt < MIN_WAYPOINT_DT_S {
            bail!(
                "{}: waypoints {} and {} have dt={dt:.6} s below minimum {MIN_WAYPOINT_DT_S} s",
                trajectory.path.display(),
                index,
                index + 1
            );
        }
        for (joint, &id) in trajectory.ids.iter().enumerate() {
            let dq = (pair[1].q[joint] - pair[0].q[joint]).abs();
            let implied_vel = (dq / dt) * eff_speed;
            let limit = urdf_velocity_limit(id).min(models[joint].velocity);
            if implied_vel > limit * 1.05 + 1e-6 {
                bail!(
                    "{}: joint {} between waypoints {} and {} implies velocity {implied_vel:.2} rad/s \
                     (at speed {:.2}x), above the {:.1} rad/s limit (URDF {:.1} rad/s / {} {:.1} rad/s)",
                    trajectory.path.display(),
                    id,
                    index,
                    index + 1,
                    eff_speed,
                    limit,
                    urdf_velocity_limit(id),
                    models[joint].name,
                    models[joint].velocity
                );
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- //
// Motor models and MIT frames
// --------------------------------------------------------------------------- //

#[derive(Clone, Copy, Debug)]
struct Model {
    name: &'static str,
    position: f64,
    velocity: f64,
    kp: f64,
    kd: f64,
    torque: f64,
}

fn model_by_name(name: &str) -> Option<Model> {
    let (name, velocity, torque, kp, kd): (&'static str, f64, f64, f64, f64) = match name {
        "rs-00" => ("rs-00", 50.0, 17.0, 500.0, 5.0),
        "rs-01" => ("rs-01", 44.0, 17.0, 500.0, 5.0),
        "rs-02" => ("rs-02", 44.0, 17.0, 500.0, 5.0),
        "rs-03" => ("rs-03", 50.0, 60.0, 5000.0, 100.0),
        "rs-04" => ("rs-04", 15.0, 120.0, 5000.0, 100.0),
        "rs-05" => ("rs-05", 33.0, 17.0, 500.0, 5.0),
        "rs-06" => ("rs-06", 20.0, 60.0, 5000.0, 100.0),
        _ => return None,
    };
    Some(Model {
        name,
        position: MIT_POSITION_LIMIT,
        velocity,
        kp,
        kd,
        torque,
    })
}

fn parse_model_spec(spec: &str, default: &str, ids: &[u8]) -> Result<Vec<Model>> {
    let fallback =
        model_by_name(default).ok_or_else(|| Error::new(format!("unknown --model '{default}'")))?;
    let mut models = vec![fallback; ids.len()];

    if spec.trim().is_empty() {
        return Ok(models);
    }

    let mut seen: BTreeSet<u8> = BTreeSet::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (key, value) = part.split_once(':').ok_or_else(|| {
            Error::new(format!(
                "--model-spec: cannot parse '{part}' (expected ID:MODEL)"
            ))
        })?;
        let motor_id: u8 = key
            .trim()
            .parse()
            .map_err(|_| Error::new(format!("--model-spec: cannot parse ID in '{part}'")))?;
        if !seen.insert(motor_id) {
            bail!("--model-spec: duplicate motor ID {motor_id}");
        }
        let Some(index) = ids.iter().position(|id| *id == motor_id) else {
            bail!(
                "--model-spec: motor IDs are {} (got {motor_id})",
                ids.iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        };
        let model = model_by_name(value.trim()).ok_or_else(|| {
            Error::new(format!(
                "--model-spec: unknown model '{}' (known: rs-00 .. rs-06)",
                value.trim()
            ))
        })?;
        models[index] = model;
    }
    Ok(models)
}

fn clamp_u16(value: f64) -> u16 {
    if !value.is_finite() {
        // NaN must not decode to the extreme: u16 0 is -max (−4π position,
        // −Tmax torque). Mid-scale is the neutral zero for the symmetric
        // fields, the safest direction for a defensive clamp to fail in.
        0x7FFF
    } else if value <= 0.0 {
        0
    } else if value >= 65535.0 {
        0xFFFF
    } else {
        value as u16
    }
}

fn clamp_u16_unsigned(value: f64) -> u16 {
    if !value.is_finite() || value <= 0.0 {
        // Unsigned fields (kp, kd) map 0 -> zero gain; non-finite values must
        // fail closed to 0 rather than mid-scale (which would be 2500 Nm/rad).
        0
    } else if value >= 65535.0 {
        0xFFFF
    } else {
        value as u16
    }
}

/// Build the MIT operation frame (RobStride MIT-mode layout).
///
/// The model matters: rs-06 shares the 4*pi position range with rs-00 but not
/// the gain ranges (5000 vs 500 Nm/rad) or the torque range (60 vs 17 Nm).
fn mit_frame(
    model: Model,
    motor_id: u8,
    position: f64,
    kp: f64,
    kd: f64,
    velocity: f64,
    torque: f64,
) -> (u32, [u8; 8]) {
    let position = if position.is_finite() {
        position.clamp(-model.position, model.position)
    } else {
        f64::NAN
    };
    let velocity = if velocity.is_finite() {
        velocity.clamp(-model.velocity, model.velocity)
    } else {
        f64::NAN
    };
    let kp = if kp.is_finite() {
        kp.clamp(0.0, model.kp)
    } else {
        f64::NAN
    };
    let kd = if kd.is_finite() {
        kd.clamp(0.0, model.kd)
    } else {
        f64::NAN
    };
    let torque = if torque.is_finite() {
        torque.clamp(-model.torque, model.torque)
    } else {
        f64::NAN
    };

    let position_u16 = clamp_u16(((position / model.position) + 1.0) * 0x7FFF as f64);
    let velocity_u16 = clamp_u16(((velocity / model.velocity) + 1.0) * 0x7FFF as f64);
    let kp_u16 = clamp_u16_unsigned((kp / model.kp) * 0xFFFF as f64);
    let kd_u16 = clamp_u16_unsigned((kd / model.kd) * 0xFFFF as f64);
    let torque_u16 = clamp_u16(((torque / model.torque) + 1.0) * 0x7FFF as f64);

    let mut data = [0u8; 8];
    data[0..2].copy_from_slice(&position_u16.to_be_bytes());
    data[2..4].copy_from_slice(&velocity_u16.to_be_bytes());
    data[4..6].copy_from_slice(&kp_u16.to_be_bytes());
    data[6..8].copy_from_slice(&kd_u16.to_be_bytes());

    let id = (COMM_OPERATION_CONTROL << 24) | ((torque_u16 as u32) << 8) | (motor_id as u32);
    (id, data)
}

#[derive(Clone, Copy, Debug)]
struct State {
    position: f64,
    velocity: f64,
    torque: f64,
    temperature: f64,
    /// RobStride Type-2 CAN ID bits 22..23: 0 = Reset/Disabled, 1 = Calibration, 2 = Motor/Run.
    mode: u8,
    /// RobStride Type-2 CAN ID bits 16..21: non-zero when a hardware fault is active.
    fault_bits: u8,
}

fn format_fault_bits(bits: u8) -> String {
    const NAMES: [(u8, &str); 6] = [
        (1 << 0, "undervoltage"),
        (1 << 1, "overcurrent"),
        (1 << 2, "overtemperature"),
        (1 << 3, "magnetic-encoder"),
        (1 << 4, "stall-overload"),
        (1 << 5, "uncalibrated"),
    ];
    let mut parts = Vec::new();
    for (mask, name) in NAMES {
        if bits & mask != 0 {
            parts.push(name);
        }
    }
    if parts.is_empty() {
        format!("{bits:#04x}")
    } else {
        format!("{} ({bits:#04x})", parts.join(","))
    }
}

fn decode_status(model: Model, data: &[u8]) -> Result<State> {
    if data.len() < 8 {
        bail!("short status payload ({} bytes)", data.len());
    }
    let position_u16 = u16::from_be_bytes([data[0], data[1]]);
    let velocity_u16 = u16::from_be_bytes([data[2], data[3]]);
    let torque_u16 = u16::from_be_bytes([data[4], data[5]]);
    let temperature_i16 = i16::from_be_bytes([data[6], data[7]]);

    Ok(State {
        position: (f64::from(position_u16) / 0x7FFF as f64 - 1.0) * model.position,
        velocity: (f64::from(velocity_u16) / 0x7FFF as f64 - 1.0) * model.velocity,
        torque: (f64::from(torque_u16) / 0x7FFF as f64 - 1.0) * model.torque,
        temperature: f64::from(temperature_i16) * 0.1,
        mode: 0,
        fault_bits: 0,
    })
}

fn decode_status_frame(model: Model, frame: Frame) -> Result<State> {
    let mut state = decode_status(model, &frame.data[..frame.len])?;
    state.mode = frame.status_mode();
    state.fault_bits = frame.status_fault_bits();
    Ok(state)
}

fn ext_id(communication_type: u32, extra_data: u16, device_id: u8) -> u32 {
    (communication_type << 24) | ((extra_data as u32) << 8) | u32::from(device_id)
}

/// Type-24 request that switches active reporting on/off. The 01..06 prefix is
/// the magic sequence from the manual; byte 6 is the report switch.
fn active_report_frame(id: u8, enabled: bool) -> (u32, [u8; 8]) {
    let mut data = [0u8; 8];
    data[0..6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    data[6] = u8::from(enabled);
    (ext_id(COMM_ACTIVE_REPORT, HOST_ID as u16, id), data)
}

// --------------------------------------------------------------------------- //
// SocketCAN
// --------------------------------------------------------------------------- //

#[repr(C)]
struct CanFrameRaw {
    can_id: u32,
    can_dlc: u8,
    __pad: u8,
    __res0: u8,
    __len8_dlc: u8,
    data: [u8; 8],
}

#[repr(C)]
struct SockAddrCan {
    can_family: libc::sa_family_t,
    can_ifindex: libc::c_int,
    can_addr: [u8; 8],
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    id: u32,
    data: [u8; 8],
    len: usize,
}

impl Frame {
    fn comm(&self) -> u32 {
        (self.id >> 24) & 0x1F
    }

    fn status_device(&self) -> u8 {
        ((self.id >> 8) & 0xFF) as u8
    }

    fn status_fault_bits(&self) -> u8 {
        ((self.id >> 16) & 0x3F) as u8
    }

    fn status_mode(&self) -> u8 {
        ((self.id >> 22) & 0x03) as u8
    }

    fn target(&self) -> u8 {
        (self.id & 0xFF) as u8
    }

    /// Responses put the host in the low byte and the motor in the next byte
    /// (see the RX layout in Seeed's `TWAI_CAN_MI_Motor.h`), while an echoing
    /// firmware may simply return the request id. Only one parameter read is
    /// outstanding at a time, so accepting either layout is unambiguous and
    /// keeps both kinds of firmware working.
    fn is_from(&self, id: u8) -> bool {
        self.target() == id || self.status_device() == id
    }
}

struct CanBus {
    fd: RawFd,
    channel: String,
    reader: Option<Reader>,
    /// Motors with Type-24 active reporting enabled, so `Drop` can switch them
    /// back off even on an error path.
    active_reports: Vec<u8>,
}

impl CanBus {
    fn open(channel: &str) -> Result<Self> {
        let name = CString::new(channel)
            .map_err(|_| Error::new(format!("channel name contains a NUL: {channel:?}")))?;
        let ifindex = unsafe { libc::if_nametoindex(name.as_ptr()) };
        if ifindex == 0 {
            bail!("CAN channel '{channel}' does not exist");
        }

        let fd = unsafe { libc::socket(AF_CAN, libc::SOCK_RAW | libc::SOCK_CLOEXEC, CAN_RAW) };
        if fd < 0 {
            let error = io::Error::last_os_error();
            bail!(
                "cannot open a CAN_RAW socket ({error}).\n\
                 This needs root or CAP_NET_RAW:\n  \
                 sudo ./rebot-edge ..."
            );
        }

        let address = SockAddrCan {
            can_family: AF_CAN as libc::sa_family_t,
            can_ifindex: ifindex as libc::c_int,
            can_addr: [0u8; 8],
        };
        let rc = unsafe {
            libc::bind(
                fd,
                &address as *const SockAddrCan as *const libc::sockaddr,
                std::mem::size_of::<SockAddrCan>() as libc::socklen_t,
            )
        };
        if rc != 0 {
            let error = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            bail!("cannot bind CAN socket to '{channel}': {error}");
        }

        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            let error = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            bail!("cannot make '{channel}' non-blocking: {error}");
        }

        Ok(Self {
            fd,
            channel: channel.to_string(),
            reader: None,
            active_reports: Vec::new(),
        })
    }

    fn send(&self, id: u32, data: &[u8]) -> Result<()> {
        if data.len() > 8 {
            bail!("CAN payload is {} bytes (max 8)", data.len());
        }
        let mut frame = CanFrameRaw {
            can_id: CAN_EFF_FLAG | id,
            can_dlc: data.len() as u8,
            __pad: 0,
            __res0: 0,
            __len8_dlc: 0,
            data: [0u8; 8],
        };
        frame.data[..data.len()].copy_from_slice(data);

        let mut attempts = 0;
        loop {
            let written = unsafe {
                libc::write(
                    self.fd,
                    &frame as *const CanFrameRaw as *const libc::c_void,
                    std::mem::size_of::<CanFrameRaw>(),
                )
            };
            if written == std::mem::size_of::<CanFrameRaw>() as isize {
                return Ok(());
            }
            if written < 0 {
                let error = io::Error::last_os_error();
                match error.raw_os_error() {
                    Some(code) if code == libc::EINTR => continue,
                    Some(code)
                        if (code == libc::EAGAIN || code == libc::ENOBUFS) && attempts < 20 =>
                    {
                        attempts += 1;
                        self.wait_writable(Duration::from_millis(5));
                        continue;
                    }
                    _ => {
                        bail!("write to {} failed: {error}", self.channel);
                    }
                }
            }
            bail!("short write to {} ({written} bytes)", self.channel);
        }
    }

    fn wait_writable(&self, timeout: Duration) {
        let mut pollfd = libc::pollfd {
            fd: self.fd,
            events: libc::POLLOUT,
            revents: 0,
        };
        let millis = timeout.as_millis().min(i32::MAX as u128) as i32;
        unsafe { libc::poll(&mut pollfd, 1, millis) };
    }

    fn recv(&self, timeout: Duration) -> Result<Option<Frame>> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::new("recv timeout overflow"))?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let millis = remaining.as_millis().min(i32::MAX as u128) as i32;
            let mut pollfd = libc::pollfd {
                fd: self.fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pollfd, 1, millis) };
            if ready < 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                bail!("poll on {} failed: {error}", self.channel);
            }
            if ready == 0 {
                return Ok(None);
            }
            // POLLERR/POLLHUP/POLLNVAL make poll return immediately with no
            // POLLIN; continuing would busy-spin to the deadline. The bus is
            // gone (interface down / fd invalid) -- report it, do not spin.
            if pollfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
                bail!("{}: poll error (revents {:#x})", self.channel, pollfd.revents);
            }
            if pollfd.revents & libc::POLLIN == 0 {
                continue;
            }

            let mut raw: CanFrameRaw = unsafe { std::mem::zeroed() };
            let read = unsafe {
                libc::read(
                    self.fd,
                    &mut raw as *mut CanFrameRaw as *mut libc::c_void,
                    std::mem::size_of::<CanFrameRaw>(),
                )
            };
            if read < 0 {
                let error = io::Error::last_os_error();
                match error.raw_os_error() {
                    Some(code) if code == libc::EINTR || code == libc::EAGAIN => continue,
                    _ => bail!("read from {} failed: {error}", self.channel),
                }
            }
            if read as usize != std::mem::size_of::<CanFrameRaw>() {
                continue;
            }
            return Ok(Some(Frame {
                id: raw.can_id,
                data: raw.data,
                len: (raw.can_dlc as usize).min(8),
            }));
        }
    }

    fn recv_nowait(&self) -> Result<Option<Frame>> {
        self.recv(Duration::ZERO)
    }

    /// Discard queued status frames so the socket buffer cannot back up, and
    /// refuse to keep commanding a motor that has already reported a fault.
    fn drain(&self, budget: usize) -> Result<()> {
        for _ in 0..budget {
            let Some(frame) = self.recv_nowait()? else {
                break;
            };
            if frame.comm() == COMM_FAULT_REPORT {
                bail!(
                    "motor id {} reported a fault frame: {}",
                    frame.status_device(),
                    hex(&frame.data)
                );
            }
            if (frame.comm() == COMM_OPERATION_STATUS || frame.comm() == COMM_ACTIVE_REPORT)
                && frame.status_fault_bits() != 0
            {
                bail!(
                    "motor id {} reported status fault bits: {}",
                    frame.status_device(),
                    format_fault_bits(frame.status_fault_bits())
                );
            }
        }
        Ok(())
    }

    fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&PARAM_MECHANICAL_POSITION.to_le_bytes());
        self.send(ext_id(COMM_READ_PARAMETER, HOST_ID as u16, id), &payload)?;

        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::new("read_position timeout overflow"))?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("no reply to the 0x7019 read from motor {id}");
            }
            let Some(frame) = self.recv(remaining.min(Duration::from_millis(10)))? else {
                continue;
            };
            if let Some(value) = decode_position_reply(id, frame)? {
                return Ok(value);
            }
        }
    }

    fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&index.to_le_bytes());
        self.send(ext_id(COMM_READ_PARAMETER, HOST_ID as u16, id), &payload)?;

        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::new("read_u32_param timeout overflow"))?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("no reply to the {index:#06x} read from motor {id}");
            }
            let Some(frame) = self.recv(remaining.min(Duration::from_millis(10)))? else {
                continue;
            };
            if frame.comm() == COMM_FAULT_REPORT {
                bail!(
                    "motor id {} reported a fault frame: {}",
                    frame.status_device(),
                    hex(&frame.data)
                );
            }
            if (frame.comm() == COMM_OPERATION_STATUS || frame.comm() == COMM_ACTIVE_REPORT)
                && frame.status_fault_bits() != 0
            {
                bail!(
                    "motor id {} reported status fault bits: {}",
                    frame.status_device(),
                    format_fault_bits(frame.status_fault_bits())
                );
            }
            if frame.comm() != COMM_READ_PARAMETER || !frame.is_from(id) {
                continue;
            }
            if frame.len < 8 {
                continue;
            }
            let reply_index = u16::from_le_bytes([frame.data[0], frame.data[1]]);
            if reply_index != index {
                continue;
            }
            return Ok(u32::from_le_bytes([
                frame.data[4],
                frame.data[5],
                frame.data[6],
                frame.data[7],
            ]));
        }
    }

    fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&index.to_le_bytes());
        payload[4..8].copy_from_slice(&value.to_le_bytes());
        self.send(ext_id(COMM_WRITE_PARAMETER, HOST_ID as u16, id), &payload)
    }

    /// Latest status frame for one motor, matched by device ID. No request is
    /// sent: this is the reply to the operation frame that was just written.
    fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::new("read_status timeout overflow"))?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            let Some(frame) = self.recv(remaining.min(Duration::from_millis(10)))? else {
                continue;
            };
            if frame.comm() == COMM_FAULT_REPORT {
                bail!(
                    "motor id {} reported a fault frame: {}",
                    frame.status_device(),
                    hex(&frame.data)
                );
            }
            if (frame.comm() == COMM_OPERATION_STATUS || frame.comm() == COMM_ACTIVE_REPORT)
                && frame.status_fault_bits() != 0
            {
                bail!(
                    "motor id {} reported status fault bits: {}",
                    frame.status_device(),
                    format_fault_bits(frame.status_fault_bits())
                );
            }
            if frame.comm() != COMM_OPERATION_STATUS || frame.status_device() != id {
                continue;
            }
            return decode_status_frame(model, frame).map(Some);
        }
    }

    /// One pass over the socket, filling every joint asked for. Blocking reads
    /// per joint are wasteful at 30 Hz; misses are simply absent.
    fn poll_states(
        &self,
        ids: &[u8],
        models: &[Model],
        timeout: Duration,
    ) -> Result<Vec<Option<State>>> {
        let mut found: Vec<Option<State>> = vec![None; ids.len()];
        let mut remaining = ids.len();
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::new("poll_states timeout overflow"))?;

        while remaining > 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            let Some(frame) = self.recv(left.min(Duration::from_millis(5)))? else {
                continue;
            };
            if frame.comm() == COMM_FAULT_REPORT {
                bail!(
                    "motor id {} reported a fault frame: {}",
                    frame.status_device(),
                    hex(&frame.data)
                );
            }
            if frame.comm() != COMM_OPERATION_STATUS {
                continue;
            }
            let device = frame.status_device();
            let Some(index) = ids.iter().position(|id| *id == device) else {
                continue;
            };
            if found[index].is_none() {
                let state = decode_status_frame(models[index], frame)?;
                if state.fault_bits != 0 {
                    bail!(
                        "motor id {device} reported status fault bits: {}",
                        format_fault_bits(state.fault_bits)
                    );
                }
                found[index] = Some(state);
                remaining -= 1;
            }
        }
        Ok(found)
    }

    /// Drain frames that are already queued, without ever waiting. This is the
    /// no-reader-thread path: the status replies to the previous command have
    /// normally arrived by the next tick, and a missing joint keeps its cached
    /// value. No `poll(2)` wait is involved. Any fault frame or non-zero status
    /// fault bit aborts immediately.
    fn poll_available(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        let mut found: Vec<Option<State>> = vec![None; ids.len()];
        for _ in 0..1024 {
            let Some(frame) = self.recv_nowait()? else {
                break;
            };
            if frame.comm() == COMM_FAULT_REPORT {
                bail!(
                    "motor id {} reported a fault frame: {}",
                    frame.status_device(),
                    hex(&frame.data)
                );
            }
            if frame.comm() != COMM_OPERATION_STATUS && frame.comm() != COMM_ACTIVE_REPORT {
                continue;
            }
            let device = frame.status_device();
            let Some(index) = ids.iter().position(|id| *id == device) else {
                continue;
            };
            let state = decode_status_frame(models[index], frame)?;
            if state.fault_bits != 0 {
                bail!(
                    "motor id {device} reported status fault bits: {}",
                    format_fault_bits(state.fault_bits)
                );
            }
            found[index] = Some(state);
        }
        Ok(found)
    }
}

/// Validate a Type-17 parameter read reply for `PARAM_MECHANICAL_POSITION (0x7019)`.
/// Verifies sender identity, `frame.len >= 8`, and matching parameter index so a
/// truncated or stale reply for another parameter (e.g. 0x7028) is never decoded
/// as a joint angle.
fn decode_position_reply(id: u8, frame: Frame) -> Result<Option<f64>> {
    if frame.comm() == COMM_FAULT_REPORT {
        bail!(
            "motor id {} reported a fault frame: {}",
            frame.status_device(),
            hex(&frame.data)
        );
    }
    if (frame.comm() == COMM_OPERATION_STATUS || frame.comm() == COMM_ACTIVE_REPORT)
        && frame.status_fault_bits() != 0
    {
        bail!(
            "motor id {} reported status fault bits: {}",
            frame.status_device(),
            format_fault_bits(frame.status_fault_bits())
        );
    }
    if frame.comm() != COMM_READ_PARAMETER || !frame.is_from(id) {
        return Ok(None);
    }
    if frame.len < 8 {
        return Ok(None);
    }
    let reply_index = u16::from_le_bytes([frame.data[0], frame.data[1]]);
    if reply_index != PARAM_MECHANICAL_POSITION {
        return Ok(None);
    }
    let bytes = [frame.data[4], frame.data[5], frame.data[6], frame.data[7]];
    let value = f32::from_le_bytes(bytes) as f64;
    if !value.is_finite() {
        bail!("motor {id} returned a non-finite position");
    }
    Ok(Some(value))
}

impl Drop for CanBus {
    fn drop(&mut self) {
        // Leave the motors quiet: active reporting survives until power-off and
        // would keep filling the bus after this process exits.
        let active = self.active_reports.clone();
        for id in active {
            let _ = self.set_active_report(id, false);
        }
        self.stop_reader();
        unsafe { libc::close(self.fd) };
    }
}

impl CanBus {
    /// A second fd on the same socket for the receive thread. `dup` shares the
    /// socket but not the descriptor, so each side closes only its own.
    fn try_clone(&self) -> Result<Self> {
        let fd = unsafe { libc::dup(self.fd) };
        if fd < 0 {
            bail!(
                "cannot duplicate the CAN socket: {}",
                io::Error::last_os_error()
            );
        }
        Ok(Self {
            fd,
            channel: self.channel.clone(),
            reader: None,
            active_reports: Vec::new(),
        })
    }

    /// Start the background receiver. From this point on the main thread must
    /// not call `recv()`/`read_status()`/`drain()` on this socket; it only
    /// sends, and reads the published snapshot.
    fn start_reader(&mut self, ids: &[u8], models: &[Model]) -> Result<()> {
        if self.reader.is_some() {
            return Ok(());
        }
        let reader_bus = self.try_clone()?;
        let telemetry = Arc::new(Telemetry::new(ids.to_vec(), models.to_vec()));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_telemetry = Arc::clone(&telemetry);
        let thread_stop = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("can-rx".into())
            .spawn(move || reader_loop(reader_bus, thread_telemetry, thread_stop))
            .map_err(|error| Error::new(format!("cannot start the CAN reader thread: {error}")))?;
        self.reader = Some(Reader {
            stop,
            handle: Some(handle),
            telemetry,
        });
        Ok(())
    }

    fn stop_reader(&mut self) {
        if let Some(mut reader) = self.reader.take() {
            reader.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = reader.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn latest_states(&self) -> Option<Vec<Option<State>>> {
        self.reader
            .as_ref()
            .and_then(|reader| reader.telemetry.latest())
    }

    fn latest_telemetry(&self) -> Option<TelemetrySnapshot> {
        self.reader
            .as_ref()
            .and_then(|reader| reader.telemetry.latest_snapshot())
    }

    fn reader_fault(&self) -> Option<String> {
        self.reader
            .as_ref()
            .and_then(|reader| reader.telemetry.fault())
    }

    /// Enable/disable Type-24 active reporting. Reports arrive as Type-24 frames
    /// at the motor's default interval (10 ms); EPScan_time can change it, but
    /// the firmware's floor is around 10-20 ms.
    fn set_active_report(&mut self, id: u8, enabled: bool) -> Result<()> {
        let (frame_id, data) = active_report_frame(id, enabled);
        self.send(frame_id, &data)?;
        if enabled {
            if !self.active_reports.contains(&id) {
                self.active_reports.push(id);
            }
        } else {
            self.active_reports.retain(|active| *active != id);
        }
        Ok(())
    }
}

struct Reader {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    telemetry: Arc<Telemetry>,
}

/// Single-tick encoder jump floor (rad) within `MAX_ENCODER_GLITCH_WINDOW_MS`:
/// a jump exceeding `max(0.25, max_vel * dt)` in <= 50 ms is a corrupted CAN
/// status reading, not physical motion (adapted from Yakamoz-27/rebot-b601-pingpong).
const MAX_ENCODER_STEP_RAD: f64 = 0.25;
const MAX_ENCODER_GLITCH_WINDOW_MS: u64 = 50;
const MAX_ARM_ENCODER_VEL_RAD_S: f64 = 20.0;
const MAX_GRIPPER_ENCODER_VEL_RAD_S: f64 = 50.0;

#[derive(Clone, Debug)]
struct TelemetrySnapshot {
    states: Vec<Option<State>>,
    rx_seq: Vec<u64>,
    rx_at: Vec<Option<Instant>>,
    glitches: Vec<u64>,
}

/// Latest status frames plus per-motor RX packet counter and receive timestamp,
/// published by the receive thread. Locking is only ever held for an assignment
/// or a clone, so the control tick never waits on the bus; a busy cache simply
/// falls back to the previous sample.
struct Telemetry {
    ids: Vec<u8>,
    models: Vec<Model>,
    snapshot: Mutex<TelemetrySnapshot>,
    fault_flag: AtomicBool,
    fault: Mutex<Option<String>>,
}

impl Telemetry {
    fn new(ids: Vec<u8>, models: Vec<Model>) -> Self {
        let count = ids.len();
        Self {
            ids,
            models,
            snapshot: Mutex::new(TelemetrySnapshot {
                states: vec![None; count],
                rx_seq: vec![0; count],
                rx_at: vec![None; count],
                glitches: vec![0; count],
            }),
            fault_flag: AtomicBool::new(false),
            fault: Mutex::new(None),
        }
    }

    fn handle(&self, frame: Frame) {
        if frame.comm() == COMM_FAULT_REPORT {
            self.set_fault(format!(
                "motor id {} reported a fault frame: {}",
                frame.status_device(),
                hex(&frame.data)
            ));
            return;
        }
        if frame.comm() != COMM_OPERATION_STATUS && frame.comm() != COMM_ACTIVE_REPORT {
            return;
        }

        let device = frame.status_device();
        let Some(index) = self.ids.iter().position(|id| *id == device) else {
            return;
        };
        match decode_status_frame(self.models[index], frame) {
            Ok(state) => {
                if state.fault_bits != 0 {
                    self.set_fault(format!(
                        "motor id {device} reported status fault bits: {}",
                        format_fault_bits(state.fault_bits)
                    ));
                    return;
                }
                {
                    let mut snap = self.snapshot.lock().unwrap_or_else(|e| e.into_inner());
                    let now = Instant::now();
                    let max_vel = if device == GRIPPER_ID {
                        MAX_GRIPPER_ENCODER_VEL_RAD_S
                    } else {
                        MAX_ARM_ENCODER_VEL_RAD_S
                    };
                    let is_glitch = match (snap.states[index], snap.rx_at[index]) {
                        (Some(prev), Some(prev_at)) => {
                            let elapsed = now.saturating_duration_since(prev_at);
                            let step_limit = MAX_ENCODER_STEP_RAD.max(max_vel * elapsed.as_secs_f64());
                            elapsed <= Duration::from_millis(MAX_ENCODER_GLITCH_WINDOW_MS)
                                && (state.position - prev.position).abs() > step_limit
                        }
                        _ => false,
                    };
                    if is_glitch {
                        snap.glitches[index] = snap.glitches[index].saturating_add(1);
                    } else {
                        snap.states[index] = Some(state);
                        snap.rx_seq[index] = snap.rx_seq[index].saturating_add(1);
                        snap.rx_at[index] = Some(now);
                    }
                }
            }
            Err(error) => self.set_fault(error.to_string()),
        }
    }

    fn latest(&self) -> Option<Vec<Option<State>>> {
        self.snapshot
            .try_lock()
            .ok()
            .map(|snap| snap.states.clone())
    }

    fn latest_snapshot(&self) -> Option<TelemetrySnapshot> {
        self.snapshot.try_lock().ok().map(|snap| snap.clone())
    }

    fn set_fault(&self, message: String) {
        // Store the message before publishing the flag, so a reader that sees
        // the flag can always recover the reason.
        let mut fault = self.fault.lock().unwrap_or_else(|e| e.into_inner());
        if fault.is_none() {
            *fault = Some(message);
        }
        drop(fault);
        self.fault_flag.store(true, Ordering::SeqCst);
    }

    fn fault(&self) -> Option<String> {
        if !self.fault_flag.load(Ordering::SeqCst) {
            return None;
        }
        self.fault
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[cfg(test)]
    fn clear_fault(&self) {
        *self.fault.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.fault_flag.store(false, Ordering::SeqCst);
    }
}

fn reader_loop(bus: CanBus, telemetry: Arc<Telemetry>, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        match bus.recv(Duration::from_millis(20)) {
            Ok(Some(frame)) => telemetry.handle(frame),
            Ok(None) => {}
            Err(error) => {
                telemetry.set_fault(error.to_string());
                break;
            }
        }
    }
}

fn hex(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len() * 2);
    for byte in data {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// The part of the CAN layer the control loop needs. `CanBus` is the real
/// implementation; tests use an in-memory motor simulator so bring-up, the
/// playback loop and shutdown can be exercised without hardware or `vcan`.
trait Transport {
    fn send(&self, id: u32, data: &[u8]) -> Result<()>;
    fn drain(&self, budget: usize) -> Result<()>;
    fn read_position(&self, id: u8, timeout: Duration) -> Result<f64>;
    fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32>;
    fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()>;
    fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>>;
    fn poll_states(
        &self,
        ids: &[u8],
        models: &[Model],
        timeout: Duration,
    ) -> Result<Vec<Option<State>>>;

    /// Non-blocking snapshot of already-queued status frames.
    fn poll_available(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        self.poll_states(ids, models, Duration::ZERO)
    }

    /// Start a background receiver. The real bus returns true; test doubles
    /// keep the synchronous path and return false.
    fn start_reader(&mut self, _ids: &[u8], _models: &[Model]) -> Result<bool> {
        Ok(false)
    }

    fn stop_reader(&mut self) {}

    fn latest_states(&self) -> Option<Vec<Option<State>>> {
        None
    }

    fn latest_telemetry(&self) -> Option<TelemetrySnapshot> {
        None
    }

    fn reader_fault(&self) -> Option<String> {
        None
    }

    fn set_active_report(&mut self, _id: u8, _enabled: bool) -> Result<()> {
        Ok(())
    }
}

impl Transport for CanBus {
    fn send(&self, id: u32, data: &[u8]) -> Result<()> {
        CanBus::send(self, id, data)
    }

    fn drain(&self, budget: usize) -> Result<()> {
        CanBus::drain(self, budget)
    }

    fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
        CanBus::read_position(self, id, timeout)
    }

    fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
        CanBus::read_u32_param(self, id, index, timeout)
    }

    fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
        CanBus::write_u32_param(self, id, index, value)
    }

    fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
        CanBus::read_status(self, model, id, timeout)
    }

    fn poll_states(
        &self,
        ids: &[u8],
        models: &[Model],
        timeout: Duration,
    ) -> Result<Vec<Option<State>>> {
        CanBus::poll_states(self, ids, models, timeout)
    }

    fn poll_available(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        CanBus::poll_available(self, ids, models)
    }

    fn start_reader(&mut self, ids: &[u8], models: &[Model]) -> Result<bool> {
        CanBus::start_reader(self, ids, models)?;
        Ok(true)
    }

    fn stop_reader(&mut self) {
        CanBus::stop_reader(self)
    }

    fn latest_states(&self) -> Option<Vec<Option<State>>> {
        CanBus::latest_states(self)
    }

    fn latest_telemetry(&self) -> Option<TelemetrySnapshot> {
        CanBus::latest_telemetry(self)
    }

    fn reader_fault(&self) -> Option<String> {
        CanBus::reader_fault(self)
    }

    fn set_active_report(&mut self, id: u8, enabled: bool) -> Result<()> {
        CanBus::set_active_report(self, id, enabled)
    }
}

// --------------------------------------------------------------------------- //
// Arm / control loop
// --------------------------------------------------------------------------- //

struct Arm<T: Transport> {
    bus: T,
    ids: Vec<u8>,
    models: Vec<Model>,
    kp: Vec<f64>,
    kd: Vec<f64>,
    period: Duration,
    start: Vec<f64>,
    last: Vec<f64>,
    last_tau: Vec<f64>,
    last_vel: Vec<f64>,
    /// Exact set of motors enabled by THIS process, so cleanup and partial
    /// bring-up failures disable only motors we own.
    enabled_motors: BTreeSet<u8>,
    telemetry_active: bool,
    /// Sticky latch set on any hardware motor fault (COMM_FAULT_REPORT, Type-2
    /// fault_bits != 0, or CAN I/O failure). Preserved across stop_telemetry().
    hardware_fault: bool,
    /// Firmware CAN watchdog timeout (0x7028) in ms; 0 disables programming it.
    can_watchdog_ms: u32,
    /// Inter-frame spacing between consecutive motor TX writes in a tick.
    tx_pace: Duration,
    /// Target open angle (rad) for motor 7 after ramping home.
    gripper_open_rad: f64,
    /// Motor-7 feedforward torque ceiling (Nm); 0.0 defers to URDF/model limit.
    gripper_max_torque: f64,
    /// When true (stall, stop, latched object), hold motor 7 instead of opening on shutdown.
    hold_gripper_on_shutdown: bool,
    /// When true (software stop/E-Stop or non-hardware abort), force torque disable on shutdown.
    disable_on_shutdown: bool,
}

impl<T: Transport> Drop for Arm<T> {
    fn drop(&mut self) {
        if self.is_enabled() {
            self.stop_telemetry();
            let _ = self.disable_owned();
        } else if self.telemetry_active {
            self.stop_telemetry();
        }
    }
}

impl<T: Transport> Arm<T> {
    fn new(bus: T, ids: Vec<u8>, models: Vec<Model>, kp: Vec<f64>, kd: Vec<f64>, hz: u32) -> Self {
        let count = ids.len();
        let period = Duration::try_from_secs_f64(1.0 / f64::from(hz.max(1)))
            .unwrap_or(Duration::from_millis(33));
        Self {
            bus,
            ids,
            models,
            kp,
            kd,
            period,
            start: vec![f64::NAN; count],
            last: vec![f64::NAN; count],
            last_tau: vec![0.0; count],
            last_vel: vec![0.0; count],
            enabled_motors: BTreeSet::new(),
            telemetry_active: false,
            hardware_fault: false,
            can_watchdog_ms: DEFAULT_CAN_WATCHDOG_MS,
            tx_pace: Duration::ZERO,
            gripper_open_rad: GRIPPER_OPEN_RAD,
            gripper_max_torque: 0.0,
            hold_gripper_on_shutdown: false,
            disable_on_shutdown: false,
        }
    }

    fn with_runtime_safety(mut self, can_watchdog_ms: u32, tx_pace_us: u64) -> Self {
        self.can_watchdog_ms = can_watchdog_ms;
        self.tx_pace = Duration::from_micros(tx_pace_us);
        if can_watchdog_ms > 0 {
            let max_period = Duration::from_millis(u64::from(can_watchdog_ms / 3).max(10));
            self.period = self.period.min(max_period);
        }
        self
    }

    fn with_gripper_max_torque(mut self, gripper_max_torque: f64) -> Self {
        if gripper_max_torque.is_finite() && gripper_max_torque > 0.0 {
            self.gripper_max_torque = gripper_max_torque;
        }
        self
    }

    fn is_enabled(&self) -> bool {
        !self.enabled_motors.is_empty()
    }

    /// Start the background receiver. From here on `command()` only sends,
    /// and `latest_states()`/`reader_fault()` are the only ways to read the bus.
    fn start_telemetry(&mut self) -> Result<()> {
        self.telemetry_active = self.bus.start_reader(&self.ids, &self.models)?;
        Ok(())
    }

    fn stop_telemetry(&mut self) {
        if self.telemetry_active {
            // Preserve any latched reader hardware fault BEFORE stopping and
            // dropping the reader thread.
            if self.bus.reader_fault().is_some() {
                self.hardware_fault = true;
            }
            self.bus.stop_reader();
            self.telemetry_active = false;
        }
    }

    fn start_active_reports(&mut self) -> Result<()> {
        for joint in 0..self.ids.len() {
            if let Err(error) = self.bus.set_active_report(self.ids[joint], true) {
                self.stop_active_reports();
                return Err(error);
            }
        }
        Ok(())
    }

    fn stop_active_reports(&mut self) {
        for joint in 0..self.ids.len() {
            let _ = self.bus.set_active_report(self.ids[joint], false);
        }
    }

    fn write_mode_mit(&self, id: u8) -> Result<()> {
        let mut payload = [0u8; 6];
        payload[0..2].copy_from_slice(&PARAM_MODE.to_le_bytes());
        // run_mode = 0 (MIT), then the two padding bytes the SDK sends.
        self.bus
            .send(ext_id(COMM_WRITE_PARAMETER, HOST_ID as u16, id), &payload)
    }

    fn enable(&self, id: u8) -> Result<()> {
        self.bus
            .send(ext_id(COMM_ENABLE, HOST_ID as u16, id), &[0u8; 8])
    }

    fn disable(&self, id: u8) -> Result<()> {
        self.bus
            .send(ext_id(COMM_DISABLE, HOST_ID as u16, id), &[0u8; 8])
    }

    /// Best-effort disable of ONLY the motors enabled by this process, including
    /// partial bring-up. Retains any motor whose disable failed in
    /// `self.enabled_motors` and ONLY clears `PARAM_CAN_TIMEOUT = 0` on motors
    /// whose disable succeeded, so failed motors keep their firmware watchdog.
    fn disable_owned(&mut self) -> Result<()> {
        let owned: Vec<u8> = self.enabled_motors.iter().copied().collect();
        let mut first_error = None;
        let mut disabled_ok = Vec::with_capacity(owned.len());
        for id in &owned {
            match self.disable(*id) {
                Ok(()) => {
                    self.enabled_motors.remove(id);
                    disabled_ok.push(*id);
                }
                Err(error) => {
                    self.hardware_fault = true;
                    first_error.get_or_insert(error);
                }
            }
        }
        if self.can_watchdog_ms > 0 {
            // Clear the RAM CAN timeout ONLY on motors whose disable succeeded
            // so offline tools do not see a leftover watchdog timer while any
            // motor that failed to disable stays protected by firmware timeout.
            for id in &disabled_ok {
                let _ = self.bus.write_u32_param(*id, PARAM_CAN_TIMEOUT, 0);
            }
        }
        // Never race with an active background can-rx reader thread.
        if !owned.is_empty() && !self.telemetry_active {
            if let Err(error) = self.bus.drain(64) {
                if !self.hardware_fault {
                    first_error.get_or_insert(error);
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn cleanup_bring_up_abort(&mut self, cause: Error) -> Error {
        if let Err(disable_err) = self.disable_owned() {
            Error::new(format!("{cause}; torque disable failed: {disable_err}"))
        } else {
            cause
        }
    }

    #[cfg(test)]
    fn bring_up(&mut self) -> Result<()> {
        static NEVER: AtomicBool = AtomicBool::new(false);
        self.bring_up_cancellable(&NEVER)
    }

    fn bring_up_cancellable(&mut self, cancel: &AtomicBool) -> Result<()> {
        let is_cancelled = || cancel.load(Ordering::SeqCst) || interrupted();

        // 1. Pre-enable safety check: set MIT mode and read back every motor's
        //    Type-2 status before enabling ANY motor. Refuse already-enabled or
        //    faulted motors instead of hijacking them or auto-clearing faults.
        for joint in 0..self.ids.len() {
            if is_cancelled() {
                bail!("bring-up cancelled before enable");
            }
            let id = self.ids[joint];
            self.write_mode_mit(id)?;
            let status = match self
                .bus
                .read_status(self.models[joint], id, Duration::from_millis(500))?
            {
                Some(state) => state,
                None => bail!("no pre-enable status frame from motor {id}"),
            };
            if status.fault_bits != 0 {
                self.hardware_fault = true;
                bail!(
                    "motor {id} reports an active fault before startup ({}); \
                     inspect and clear hardware faults manually before retrying",
                    format_fault_bits(status.fault_bits)
                );
            }
            if status.mode != 0 {
                bail!(
                    "motor {id} is not disabled before startup (mode={}, expected 0/Reset); \
                     stop any other controller and disable motors first",
                    status.mode
                );
            }
        }
        self.bus.drain(64)?;

        // 2. Program and read back the firmware CAN watchdog (0x7028) before
        //    enabling torque, so a host stall or SIGKILL drops torque in firmware.
        if self.can_watchdog_ms > 0 {
            let ticks = self.can_watchdog_ms.saturating_mul(CAN_TIMEOUT_TICKS_PER_MS);
            for joint in 0..self.ids.len() {
                if is_cancelled() {
                    bail!("bring-up cancelled during watchdog setup");
                }
                let id = self.ids[joint];
                self.bus.write_u32_param(id, PARAM_CAN_TIMEOUT, ticks)?;
                let readback = self.bus.read_u32_param(
                    id,
                    PARAM_CAN_TIMEOUT,
                    Duration::from_millis(500),
                )?;
                if readback != ticks {
                    bail!(
                        "motor {id} CAN watchdog readback mismatch: wrote {ticks} ticks \
                         ({} ms), read back {readback}",
                        self.can_watchdog_ms
                    );
                }
            }
            self.bus.drain(64)?;
        }

        // 3. Enable each motor one by one, checking cancellation before each
        //    enable and recording ownership immediately so a partial bring-up
        //    failure or cancellation disables only the motors we enabled.
        for joint in 0..self.ids.len() {
            if is_cancelled() {
                return Err(self.cleanup_bring_up_abort(Error::new("bring-up cancelled")));
            }
            let id = self.ids[joint];
            if let Err(error) = self.enable(id) {
                self.hardware_fault = true;
                return Err(self.cleanup_bring_up_abort(error));
            }
            self.enabled_motors.insert(id);
            let state =
                match self
                    .bus
                    .read_status(self.models[joint], id, Duration::from_millis(500))
                {
                    Ok(Some(state)) => state,
                    Ok(None) => {
                        self.hardware_fault = true;
                        return Err(self.cleanup_bring_up_abort(Error::new(format!(
                            "no status frame from motor {id} after enable"
                        ))));
                    }
                    Err(error) => {
                        self.hardware_fault = true;
                        return Err(self.cleanup_bring_up_abort(error));
                    }
                };
            if state.fault_bits != 0 {
                self.hardware_fault = true;
                return Err(self.cleanup_bring_up_abort(Error::new(format!(
                    "motor {id} reported fault bits right after enable: {}",
                    format_fault_bits(state.fault_bits)
                ))));
            }
            self.start[joint] = state.position;
            self.last[joint] = state.position;
            println!(
                "  motor {:<2} start={:+.4} rad (vel={:+.3}, tq={:+.2}, {:.1} C)",
                id, state.position, state.velocity, state.torque, state.temperature
            );
            if let Err(error) = self.bus.drain(64) {
                self.hardware_fault = true;
                return Err(self.cleanup_bring_up_abort(error));
            }
        }

        if is_cancelled() {
            return Err(self.cleanup_bring_up_abort(Error::new("bring-up cancelled")));
        }

        // 4. Emit an immediate zero-velocity hold batch matching the observed
        //    pose so there is no unguarded gap after arming the CAN watchdog.
        let initial_hold = self.start.clone();
        if let Err(error) = self.command(&initial_hold, None, None, false) {
            return Err(self.cleanup_bring_up_abort(error));
        }
        Ok(())
    }

    fn command(
        &mut self,
        targets: &[f64],
        torques: Option<&[f64]>,
        velocities: Option<&[f64]>,
        drain: bool,
    ) -> Result<()> {
        if targets.len() != self.ids.len() {
            bail!(
                "command batch has {} targets for {} motors",
                targets.len(),
                self.ids.len()
            );
        }
        if let Some(values) = torques {
            if values.len() != self.ids.len() {
                bail!(
                    "command batch has {} torques for {} motors",
                    values.len(),
                    self.ids.len()
                );
            }
        }
        if let Some(values) = velocities {
            if values.len() != self.ids.len() {
                bail!(
                    "command batch has {} velocities for {} motors",
                    values.len(),
                    self.ids.len()
                );
            }
        }
        if self.telemetry_active {
            if let Some(fault) = self.bus.reader_fault() {
                self.hardware_fault = true;
                bail!("{fault}");
            }
        }

        // Validate and pack the complete batch BEFORE transmitting frame 0 so a
        // bad value on a later joint never produces a partial tick on the bus.
        let mut batch: Vec<(u32, [u8; 8])> = Vec::with_capacity(self.ids.len());
        for joint in 0..self.ids.len() {
            let id = self.ids[joint];
            let model = self.models[joint];
            let target = targets[joint];
            let velocity = velocities.map_or(0.0, |values| values[joint]);
            let torque = torques.map_or(0.0, |values| values[joint]);
            let kp = self.kp[joint];
            let kd = self.kd[joint];

            if !target.is_finite() || target.abs() > MIT_POSITION_LIMIT + LIMIT_TOL {
                bail!("motor {id} target {target} is non-finite or outside MIT position range");
            }
            // Defensively enforce B601 hardware joint limits, allowing tolerance
            // around self.start[joint] so holding or returning from an out-of-range
            // initial pose stays permitted without ever moving further outside.
            let (hw_lo, hw_hi) = b601_trajectory_hardware_limits(id);
            let mut eff_lo = hw_lo - LIMIT_TOL;
            let mut eff_hi = hw_hi + LIMIT_TOL;
            if self.start[joint].is_finite() {
                if self.start[joint] < eff_lo {
                    eff_lo = self.start[joint] - LIMIT_TOL;
                }
                if self.start[joint] > eff_hi {
                    eff_hi = self.start[joint] + LIMIT_TOL;
                }
            }
            if target < eff_lo || target > eff_hi {
                bail!(
                    "motor {id} target {target:+.4} rad is outside hardware limit [{hw_lo:.2}, {hw_hi:.2}]"
                );
            }
            let vel_limit = urdf_velocity_limit(id).min(model.velocity);
            if !velocity.is_finite() || velocity.abs() > vel_limit + 1e-6 {
                bail!(
                    "motor {id} velocity {velocity} is non-finite or above {vel_limit:.1} rad/s"
                );
            }
            let mut tau_limit = urdf_effort_limit(id).min(model.torque);
            if id == GRIPPER_ID
                && self.gripper_max_torque.is_finite()
                && self.gripper_max_torque > 0.0
            {
                tau_limit = tau_limit.min(self.gripper_max_torque);
            }
            if !torque.is_finite() || torque.abs() > tau_limit + 1e-6 {
                bail!(
                    "motor {id} feedforward torque {torque} is non-finite or above {tau_limit:.1} Nm"
                );
            }
            if !kp.is_finite() || kp < 0.0 || kp > model.kp {
                bail!("motor {id} kp {kp} is outside [0, {:.1}]", model.kp);
            }
            if !kd.is_finite() || kd < 0.0 || kd > model.kd {
                bail!("motor {id} kd {kd} is outside [0, {:.1}]", model.kd);
            }
            batch.push(mit_frame(model, id, target, kp, kd, velocity, torque));
        }

        for (joint, (frame_id, data)) in batch.into_iter().enumerate() {
            if joint > 0 && !self.tx_pace.is_zero() {
                thread::sleep(self.tx_pace);
            }
            if let Err(error) = self.bus.send(frame_id, &data) {
                self.hardware_fault = true;
                return Err(error);
            }
            self.last[joint] = targets[joint];
            self.last_vel[joint] = velocities.map_or(0.0, |values| values[joint]);
            self.last_tau[joint] = torques.map_or(0.0, |values| values[joint]);
        }
        // The reader owns the receive queue while it is active; draining here
        // would steal its status frames.
        if drain && !self.telemetry_active {
            if let Err(error) = self.bus.drain(64) {
                self.hardware_fault = true;
                return Err(error);
            }
        }
        Ok(())
    }

    /// Cosine-eased leg from where we last commanded to `targets`.
    ///
    /// The start point is the last commanded position, not the pose captured at
    /// bring-up: a leg that returns to that pose must ramp into it, not step.
    #[cfg(test)]
    fn move_leg(
        &mut self,
        targets: &[f64],
        duration: f64,
        label: &str,
        track: bool,
        honor_interrupt: bool,
    ) -> Result<()> {
        self.move_leg_with_tau(
            targets,
            duration,
            label,
            track,
            honor_interrupt,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn move_leg_with_tau(
        &mut self,
        targets: &[f64],
        duration: f64,
        label: &str,
        track: bool,
        honor_interrupt: bool,
        stop: Option<&AtomicBool>,
        tau_from: Option<&[f64]>,
        tau_to: Option<&[f64]>,
    ) -> Result<()> {
        let begin: Vec<f64> = self.last[..targets.len()].to_vec();
        let t0 = Instant::now();
        // One step per tick period, at least one.
        let steps = (duration / self.period.as_secs_f64()).round().max(1.0) as u32;
        let sample_at: BTreeSet<u32> = if track {
            [0.25_f64, 0.5, 0.75, 1.0]
                .iter()
                .map(|fraction| (f64::from(steps) * fraction).round() as u32)
                .collect()
        } else {
            BTreeSet::new()
        };
        let mut latest: Vec<Option<State>> = vec![None; self.ids.len()];
        // Trapezoid velocity profile (mirrors traj.py): short ramps into a
        // constant-velocity cruise, so slow legs do not linger below the drive's
        // stiction breakaway speed. The analytic derivative feeds the MIT frame's
        // v field; with v=0 the kd term brakes the leg itself.
        let leg_seconds = f64::from(steps) * self.period.as_secs_f64();
        let blend_tau = tau_from.is_some() || tau_to.is_some();

        for step in 0..=steps {
            if honor_interrupt
                && (interrupted() || stop.is_some_and(|flag| flag.load(Ordering::SeqCst)))
            {
                break;
            }
            if !self.telemetry_active {
                let states = match self.bus.poll_available(&self.ids, &self.models) {
                    Ok(states) => states,
                    Err(error) => {
                        self.hardware_fault = true;
                        return Err(error);
                    }
                };
                for (joint, state) in states.iter().enumerate() {
                    if let Some(state) = state {
                        latest[joint] = Some(*state);
                    }
                }
            }
            let u = f64::from(step) / f64::from(steps);
            let fraction = ease_fraction(u, leg_seconds, MOVE_RAMP_S);
            let command: Vec<f64> = begin
                .iter()
                .zip(targets)
                .map(|(from, to)| from + (to - from) * fraction)
                .collect();
            let speed = ease_velocity(u, leg_seconds, MOVE_RAMP_S);
            let velocities: Vec<f64> = begin
                .iter()
                .zip(targets)
                .map(|(from, to)| (to - from) * speed)
                .collect();
            let torques_buf: Option<Vec<f64>> = if blend_tau {
                Some(
                    (0..targets.len())
                        .map(|j| {
                            let a = tau_from.map_or(0.0, |v| v[j]);
                            let b = tau_to.map_or(0.0, |v| v[j]);
                            a + (b - a) * fraction
                        })
                        .collect(),
                )
            } else {
                None
            };
            let is_sample = sample_at.contains(&step);
            self.command(&command, torques_buf.as_deref(), Some(&velocities), false)?;

            if is_sample {
                let percent = (100.0 * f64::from(step) / f64::from(steps)).round() as i32;
                if self.telemetry_active {
                    if let Some(states) = self.bus.latest_states() {
                        for (joint, state) in states.iter().enumerate() {
                            if let Some(state) = state {
                                println!(
                                    "    {:<8} {:3}% commanded {:+.4} measured {:+.4}",
                                    label, percent, self.last[joint], state.position
                                );
                            }
                        }
                    }
                } else {
                    for (joint, state) in latest.iter().enumerate() {
                        if let Some(state) = state {
                            println!(
                                "    {:<8} {:3}% commanded {:+.4} measured {:+.4}",
                                label, percent, self.last[joint], state.position
                            );
                        }
                    }
                }
            }

            if let Some(deadline) = self
                .period
                .checked_mul(step.saturating_add(1))
                .and_then(|d| t0.checked_add(d))
            {
                sleep_until(deadline);
            }
        }

        println!(
            "    {:<8} done in {:+.2}s",
            label,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn hold(&mut self, targets: &[f64], seconds: f64, honor_interrupt: bool) -> Result<()> {
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < seconds {
            if honor_interrupt && interrupted() {
                break;
            }
            self.command(targets, None, None, true)?;
            thread::sleep(self.period);
        }
        Ok(())
    }

    /// Smoothly decelerate moving joints to rest before reversing onto the
    /// shutdown return ramp, holding the last feedforward torque constant so
    /// neither velocity nor gravity feedforward steps discontinuously.
    /// Targets are clamped to hardware joint limits (never coasting further
    /// outside if already outside at entry, zeroing velocity if clamped).
    fn brake_to_rest(&mut self, seconds: f64) -> Result<()> {
        const MAX_BRAKE_COAST_RAD: f64 = 0.15;
        let v0 = self.last_vel.clone();
        let max_v = v0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_v.is_finite() || max_v <= 0.05 {
            return Ok(());
        }
        let dt = self.period.as_secs_f64();
        // Scale braking time at high velocities so no joint coasts more than MAX_BRAKE_COAST_RAD
        // past the E-Stop pose while keeping full `seconds` smooth braking at normal speeds.
        let eff_seconds = seconds.min(2.0 * MAX_BRAKE_COAST_RAD / max_v);
        let steps = (eff_seconds / dt).round().max(1.0) as u32;
        let hold_tau = self.last_tau.clone();
        let q0 = self.last.clone();
        let mut q = q0.clone();
        let t0 = Instant::now();
        for step in 1..=steps {
            if !self.telemetry_active {
                if let Err(error) = self.bus.poll_available(&self.ids, &self.models) {
                    self.hardware_fault = true;
                    return Err(error);
                }
            }
            let u = f64::from(step) / f64::from(steps);
            let scale = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
            let mut vel = Vec::with_capacity(v0.len());
            for j in 0..q.len() {
                let id = self.ids[j];
                let (hw_lo, hw_hi) = b601_trajectory_hardware_limits(id);
                let eff_lo = if q0[j].is_finite() {
                    hw_lo.min(q0[j]).max(q0[j] - MAX_BRAKE_COAST_RAD)
                } else {
                    hw_lo
                };
                let eff_hi = if q0[j].is_finite() {
                    hw_hi.max(q0[j]).min(q0[j] + MAX_BRAKE_COAST_RAD)
                } else {
                    hw_hi
                };
                let mut vj = v0[j] * scale;
                let candidate = q[j] + vj * dt;
                let clamped = candidate.clamp(eff_lo, eff_hi);
                if (clamped - candidate).abs() > 1e-12 {
                    vj = 0.0;
                }
                q[j] = clamped;
                vel.push(vj);
            }
            self.command(&q, Some(&hold_tau), Some(&vel), false)?;
            if let Some(deadline) = self
                .period
                .checked_mul(step)
                .and_then(|d| t0.checked_add(d))
            {
                sleep_until(deadline);
            }
        }
        Ok(())
    }

    fn shut_down(&mut self, stay_enabled: bool, track: bool) -> Result<()> {
        self.shut_down_inner(stay_enabled, track, interrupted())
    }

    fn shut_down_inner(
        &mut self,
        stay_enabled: bool,
        track: bool,
        is_interrupted: bool,
    ) -> Result<()> {
        if !self.is_enabled() {
            self.stop_telemetry();
            return Ok(());
        }
        // Detect any latched reader fault or queued synchronous hardware fault
        // before deciding whether a gentle return ramp is safe.
        if self.telemetry_active {
            if let Some(fault) = self.bus.reader_fault() {
                println!("  hardware fault latched during playback: {fault}");
                self.hardware_fault = true;
            }
        } else if !self.hardware_fault {
            if let Err(fault) = self.bus.poll_available(&self.ids, &self.models) {
                println!("  hardware fault detected before shutdown: {fault}");
                self.hardware_fault = true;
            }
        }

        // Strict T0 safety-kernel invariant: on hardware motor fault, NEVER
        // ramp a faulting actuator, NEVER open the gripper, and NEVER honor
        // stay_enabled — cut torque immediately.
        if self.hardware_fault {
            println!("  hardware fault active: cutting torque immediately without ramping");
            self.stop_telemetry();
            return self.disable_owned();
        }

        if is_interrupted {
            self.hold_gripper_on_shutdown = true;
            self.disable_on_shutdown = true;
        }
        let stay_enabled = stay_enabled
            && !self.hardware_fault
            && !self.disable_on_shutdown
            && !is_interrupted;

        println!("  returning to the start pose...");
        // Arm joints return to the pose measured before playback. For motor 7
        // (the gripper), on a normal exit (no stall, stop, latched object, or
        // fault) we preserve any wider opening during the return ramp so an
        // already-open jaw is never closed on the way home, and after the arm
        // reaches home we smoothly open motor 7 to full open so the next run
        // starts ready in the open position. On a gripper stall, `/stop`,
        // latched grasp, or software abort, `hold_gripper_on_shutdown` holds
        // `self.last[gripper]` directly so an unlatched grasp never opens back
        // to `self.start[gripper]` (e.g. 4.90 rad) and drops a held object.
        let mut home = self.start.clone();
        let gripper_idx = self.ids.iter().position(|id| *id == GRIPPER_ID);
        let open_after_home = gripper_idx.is_some() && !self.hold_gripper_on_shutdown;
        if let Some(g) = gripper_idx {
            if self.last[g].is_finite() {
                if self.hold_gripper_on_shutdown {
                    home[g] = self.last[g];
                    self.last_vel[g] = 0.0;
                    self.last_tau[g] = 0.0;
                } else if open_after_home {
                    home[g] = self.last[g].max(home[g]).min(self.gripper_open_rad);
                }
            }
        }

        // 1. Brake any in-flight motion smoothly while holding `last_tau` so an
        //    abort mid-leg never slams `v_cmd -> 0` or drops `tau_ff -> 0` in one
        //    tick (which causes a planetary gear click under load).
        // 2. When returning an extended 6-DOF arm to park, fold via the lifted
        //    25-deg unpark staging pose first so j4 clears j2's casing before
        //    gently lowering onto the mechanical zero stops, tapering `tau_ff -> 0`.
        // 3. Once home, open the gripper to full open if not already open.
        let ramp = self.brake_to_rest(0.25).and_then(|_| {
            let start_tau = self.last_tau.clone();
            let zero_tau = vec![0.0_f64; self.ids.len()];
            let has_tau = start_tau.iter().any(|t| t.abs() > 1e-4);
            let j2_idx = self.ids.iter().position(|id| *id == 2);
            let j3_idx = self.ids.iter().position(|id| *id == 3);
            let has_six_arm = (1..=6).all(|id| self.ids.contains(&id));
            let two_stage_park = match (has_six_arm, j2_idx, j3_idx) {
                (true, Some(j2), Some(j3)) => {
                    home[j2] < 0.15
                        && home[j3] < 0.15
                        && (self.last[j2] > 0.50 || self.last[j3] > 0.50)
                }
                _ => false,
            };
            if two_stage_park {
                let j2 = j2_idx.unwrap();
                let j3 = j3_idx.unwrap();
                let unpark_rad = 25.0_f64.to_radians();
                let mut stage = home.clone();
                stage[j2] = unpark_rad;
                stage[j3] = unpark_rad;
                let stage_tau: Vec<f64> = start_tau.iter().map(|t| t * 0.25).collect();
                let d1 = shutdown_ramp_duration(&self.last, &stage);
                self.move_leg_with_tau(
                    &stage,
                    d1,
                    "unpark",
                    track,
                    false,
                    None,
                    if has_tau { Some(&start_tau) } else { None },
                    if has_tau { Some(&stage_tau) } else { None },
                )?;
                self.move_leg_with_tau(
                    &home,
                    1.5,
                    "home",
                    track,
                    false,
                    None,
                    if has_tau { Some(&stage_tau) } else { None },
                    if has_tau { Some(&zero_tau) } else { None },
                )?;
                self.hold(&home, 0.5, false)?;
            } else {
                let duration = shutdown_ramp_duration(&self.last, &home);
                self.move_leg_with_tau(
                    &home,
                    duration,
                    "home",
                    track,
                    false,
                    None,
                    if has_tau { Some(&start_tau) } else { None },
                    if has_tau { Some(&zero_tau) } else { None },
                )?;
                self.hold(&home, 0.5, false)?;
            }

            if open_after_home {
                if let Some(g) = gripper_idx {
                    if home[g] < self.gripper_open_rad - 0.02 {
                        println!(
                            "  opening gripper to full open ({:.2} rad)...",
                            self.gripper_open_rad
                        );
                        let mut open_pose = home.clone();
                        open_pose[g] = self.gripper_open_rad;
                        let open_s = gripper_open_duration(home[g], self.gripper_open_rad);
                        self.move_leg_with_tau(
                            &open_pose,
                            open_s,
                            "open",
                            track,
                            false,
                            None,
                            if has_tau { Some(&zero_tau) } else { None },
                            if has_tau { Some(&zero_tau) } else { None },
                        )?;
                        self.hold(&open_pose, 0.3, false)?;
                    }
                }
            }
            Ok(())
        });

        let stay_enabled = stay_enabled
            && !self.hardware_fault
            && !self.disable_on_shutdown
            && !is_interrupted
            && !interrupted()
            && ramp.is_ok();
        if stay_enabled {
            println!("  --stay-enabled: leaving torque ON (motors keep holding).");
            return ramp;
        }

        println!("  disabling torque (gravity-loaded joints may sag)");
        self.stop_telemetry();
        let disable_result = self.disable_owned();
        match (ramp, disable_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(ramp_err), Ok(())) => Err(ramp_err),
            (Ok(()), Err(disable_err)) => Err(disable_err),
            (Err(ramp_err), Err(disable_err)) => Err(Error::new(format!(
                "{ramp_err}; torque disable also failed: {disable_err}"
            ))),
        }
    }
}

/// C2 quintic S-ramp trapezoid velocity profile: fraction of travel at
/// normalized time u, with smootherstep velocity ramps (10x^3 - 15x^4 + 6x^5)
/// of `ramp` seconds at each end (mirrors traj.py's ease_fraction). Both
/// acceleration and jerk are zero at rest and at cruise.
fn ease_fraction(u: f64, duration: f64, ramp: f64) -> f64 {
    let r = (ramp / duration.max(1e-9)).clamp(1e-9, 0.5);
    let vc = 1.0 / (1.0 - r);
    let u = u.clamp(0.0, 1.0);
    if u <= r {
        let x = u / r;
        vc * r * (2.5 * x.powi(4) - 3.0 * x.powi(5) + x.powi(6))
    } else if u >= 1.0 - r {
        let y = (1.0 - u) / r;
        1.0 - vc * r * (2.5 * y.powi(4) - 3.0 * y.powi(5) + y.powi(6))
    } else {
        vc * (u - 0.5 * r)
    }
}

/// d(ease_fraction)/dt in 1/s; multiply by the joint travel for rad/s.
fn ease_velocity(u: f64, duration: f64, ramp: f64) -> f64 {
    let duration = duration.max(1e-9);
    let r = (ramp / duration).clamp(1e-9, 0.5);
    let vc = 1.0 / (1.0 - r);
    let u = u.clamp(0.0, 1.0);
    if u <= r {
        let x = u / r;
        vc * (10.0 * x.powi(3) - 15.0 * x.powi(4) + 6.0 * x.powi(5)) / duration
    } else if u >= 1.0 - r {
        let y = (1.0 - u) / r;
        vc * (10.0 * y.powi(3) - 15.0 * y.powi(4) + 6.0 * y.powi(5)) / duration
    } else {
        vc / duration
    }
}

fn ramp_duration_at(from: &[f64], to: &[f64], peak_speed: f64) -> f64 {
    let travel = from
        .iter()
        .zip(to)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    if !travel.is_finite() {
        return RETURN_MIN_S;
    }
    (0.5 * std::f64::consts::PI * travel / peak_speed).max(RETURN_MIN_S)
}

#[cfg(test)]
fn ramp_duration(from: &[f64], to: &[f64]) -> f64 {
    ramp_duration_at(from, to, RETURN_PEAK_SPEED)
}

fn shutdown_ramp_duration(from: &[f64], to: &[f64]) -> f64 {
    ramp_duration_at(from, to, SHUTDOWN_PEAK_SPEED)
}

fn gripper_open_duration(from: f64, to: f64) -> f64 {
    let travel = (to - from).abs();
    if !travel.is_finite() {
        return GRIPPER_OPEN_MIN_S;
    }
    (0.5 * std::f64::consts::PI * travel / GRIPPER_OPEN_PEAK_SPEED).max(GRIPPER_OPEN_MIN_S)
}

fn sleep_until(deadline: Instant) {
    let now = Instant::now();
    if deadline > now {
        thread::sleep(deadline - now);
    }
}

fn sleep_until_interruptible(deadline: Instant, mut should_stop: impl FnMut() -> bool) {
    loop {
        if should_stop() {
            break;
        }
        let now = Instant::now();
        if deadline <= now {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        thread::sleep(remaining.min(Duration::from_millis(10)));
    }
}

fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

extern "C" fn on_signal(_signal: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() -> Result<()> {
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        action.sa_flags = 0;
        for signal in [libc::SIGINT, libc::SIGTERM] {
            if libc::sigaction(signal, &action, std::ptr::null_mut()) != 0 {
                bail!(
                    "cannot install the signal handler: {}",
                    io::Error::last_os_error()
                );
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- //
// CLI
// --------------------------------------------------------------------------- //

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GripperStallMode {
    /// Closing stall latches the jaw at measured contact angle and continues playback;
    /// opening stall still aborts.
    Latch,
    /// Any gripper stall aborts playback and ramps home.
    Abort,
}

impl GripperStallMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Latch => "latch",
            Self::Abort => "abort",
        }
    }
}

fn parse_gripper_stall_mode(text: &str) -> Result<GripperStallMode> {
    match text.trim().to_ascii_lowercase().as_str() {
        "latch" => Ok(GripperStallMode::Latch),
        "abort" => Ok(GripperStallMode::Abort),
        other => bail!("--gripper-stall-mode must be 'latch' or 'abort' (got '{other}')"),
    }
}

#[derive(Debug)]
struct Args {
    trajectory: PathBuf,
    channel: String,
    model: String,
    model_spec: String,
    kp_spec: String,
    kd_spec: String,
    ramp: f64,
    speed: f64,
    max_follow_error: f64,
    gripper_stall: f64,
    gripper_stall_mode: GripperStallMode,
    gripper_max_torque: f64,
    grasp_check: bool,
    can_watchdog_ms: u32,
    watchdog_ms: u32,
    feedback_timeout: f64,
    tx_pace_us: u64,
    allow_kp_mismatch: bool,
    log: Option<PathBuf>,
    delay: f64,
    start_at_ms: Option<u64>,
    execute: bool,
    stay_enabled: bool,
    track: bool,
    check: bool,
    active_report: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            trajectory: PathBuf::new(),
            channel: "can0".into(),
            model: "rs-00".into(),
            model_spec: DEFAULT_MODEL_SPEC.into(),
            kp_spec: "50,2:150,3:150".into(),
            kd_spec: "3,2:10,3:10,4:5,5:4,6:4,7:4".into(),
            ramp: 2.0,
            speed: 1.0,
            max_follow_error: 0.0,
            gripper_stall: 0.0,
            gripper_stall_mode: GripperStallMode::Latch,
            gripper_max_torque: 0.0,
            grasp_check: true,
            can_watchdog_ms: DEFAULT_CAN_WATCHDOG_MS,
            watchdog_ms: DEFAULT_HOST_WATCHDOG_MS,
            feedback_timeout: DEFAULT_FEEDBACK_TIMEOUT_S,
            tx_pace_us: DEFAULT_TX_PACE_US,
            allow_kp_mismatch: false,
            log: None,
            delay: 0.0,
            start_at_ms: None,
            execute: false,
            stay_enabled: false,
            track: false,
            check: false,
            active_report: false,
        }
    }
}

#[derive(Debug)]
struct DumpArgs {
    channel: String,
    ids_spec: String,
}

/// `rebot-edge serve`: the same binary, reachable over HTTP instead of argv.
///
/// The server does not reimplement the player. `POST /play` writes the body to a
/// temp file and re-executes this binary with the configured flags, so a
/// trajectory over HTTP and the same file on the command line go through one
/// code path, one validation, and one signal handler. `/stop` is a SIGTERM to
/// that child, which is exactly what Ctrl-C does: ramp home, then drop torque.
#[derive(Debug, Clone)]
struct ServeArgs {
    listen: String,
    token: String,
    token_file: String,
    allow_execute: bool,
    allow_no_token: bool,
    channel: String,
    ids_spec: String,
    model: String,
    model_spec: String,
    kp_spec: String,
    kd_spec: String,
    ramp: f64,
    max_follow_error: f64,
    gripper_stall: f64,
    gripper_stall_mode: GripperStallMode,
    gripper_max_torque: f64,
    grasp_check: bool,
    can_watchdog_ms: u32,
    watchdog_ms: u32,
    feedback_timeout: f64,
    tx_pace_us: u64,
    stay_enabled: bool,
    track: bool,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:8081".into(),
            token: String::new(),
            token_file: String::new(),
            allow_execute: false,
            allow_no_token: false,
            channel: "can0".into(),
            ids_spec: "1,2,3,4,5,6,7".into(),
            model: "rs-00".into(),
            model_spec: DEFAULT_MODEL_SPEC.into(),
            kp_spec: "50,2:150,3:150".into(),
            kd_spec: "3,2:10,3:10,4:5,5:4,6:4,7:4".into(),
            ramp: 2.0,
            max_follow_error: DEFAULT_MAX_FOLLOW_ERROR_RAD,
            gripper_stall: 0.0,
            gripper_stall_mode: GripperStallMode::Latch,
            gripper_max_torque: DEFAULT_GRIPPER_MAX_TORQUE_NM,
            grasp_check: true,
            can_watchdog_ms: DEFAULT_CAN_WATCHDOG_MS,
            watchdog_ms: DEFAULT_HOST_WATCHDOG_MS,
            feedback_timeout: DEFAULT_FEEDBACK_TIMEOUT_S,
            tx_pace_us: DEFAULT_TX_PACE_US,
            stay_enabled: false,
            track: false,
        }
    }
}

#[derive(Debug)]
enum Command {
    Help,
    Version,
    Dump(Box<DumpArgs>),
    Serve(Box<ServeArgs>),
    Run(Box<Args>),
}

const USAGE: &str = "\
rebot-edge - replay a planned joint-space trajectory on a B601-RS over SocketCAN

USAGE:
    rebot-edge [OPTIONS] <TRAJECTORY.json>
    rebot-edge dump [--channel IFACE] [--ids 1,2,...]
    rebot-edge serve [OPTIONS]

The input is the JSON written by host/app/plan_with_pinocchio.py (format
'rebot-joint-trajectory'). Dry run is the default; nothing moves without
--execute. `dump` is the read-only pose snapshot (parameter 0x7019) that the
planner takes as its `--joints` input; it enables nothing.

`serve` replaces the ssh path: it exposes GET /health, GET /pose,
POST /play?dry=1, POST /play (trajectory JSON in the body) and POST /stop over
plain HTTP. Execution stays off until the server is started with
--allow-execute, and a token is required on anything but loopback.

OPTIONS:
    --channel <IFACE>        SocketCAN interface (default: can0)
    --model <MODEL>          Fallback motor model for MIT scaling (default: rs-00)
    --model-spec <SPEC>      Per-joint models, ID:MODEL,... (default:
                             1:rs-06,2:rs-06,3:rs-06; pass '' for a uniform arm)
    --kp <SPEC>              Position gain: base and/or ID:VALUE (default: 50,2:150,3:150)
    --kd <SPEC>              Damping gain: base and/or ID:VALUE
                             (default: 3,2:10,3:10,4:5,5:4,6:4,7:4)
    --ramp <SECONDS>         Ease-on time to the planned start pose (default: 2.0)
    --speed <FACTOR>         Time scale, 0.5 = twice as slow (default: 1.0)
    --delay <SECONDS>        Hold the start pose before the motion starts (0..300 s)
    --max-follow-error <RAD> Abort when measured arm position lags by more than this
                             (checked every tick with 5-tick debounce, excluding
                             gripper; 0 disables; serve defaults to 0.35 rad)
    --gripper-stall <SECONDS> Detect if motor 7 is >0.15 rad from its command and
                             moving <0.08 rad/s for this long; 0 disables,
                             otherwise 0.1..5.0 s
                             (default: 0; the systemd unit uses 0.3)
    --gripper-stall-mode <M> What to do on a gripper stall: 'latch' (default:
                             clamp closing contact at measured angle and continue
                             playback; abort on opening jam) or 'abort'
    --gripper-max-torque <N> Closed-loop motor-7 closing torque ceiling in Nm
                             (0 disables on CLI; otherwise 0.5..6.0 Nm; serve
                             defaults to 3.5 Nm and clients may only lower it)
    --can-watchdog-ms <MS>   Firmware CAN timeout (0x7028) programmed & read back
                             before enable (default: 500 ms; 0 disables)
    --watchdog-ms <MS>       Host command-completion watchdog (default: 500 ms;
                             0 disables)
    --feedback-timeout <S>   Abort if any motor stops replying for this long
                             during playback (default: 0.5 s; 0 disables)
    --tx-pace-us <US>        Inter-frame CAN TX spacing in microseconds
                             (default: 120 us; 0 disables, max 2000)
    --log <FILE>             Write commanded and measured angles as JSON
    --allow-kp-mismatch      Play a sag-compensated file at a different kp
    --stay-enabled           Leave torque on when the script exits
    --active-report          Enable Type-24 active reporting while playing;
                             reports arrive at the motor's default 10 ms interval
    --track                  Print measured position at 25/50/75/100 %
    --execute                Actually move. Without this the player is read-only
    --check                  Validate and describe the file without touching CAN
    --fast-frames            Accepted for compatibility; Rust frames are always
                             hand-built and need no numpy
    -h, --help               Print this help
    -V, --version            Print the version

EXAMPLES:
    rebot-edge --check testdata/mini_trajectory.json
    rebot-edge seq.json
    sudo ./rebot-edge seq.json --execute --track
    ./rebot-edge dump --ids 1,2,3,4,5,6,7 > current.json
    sudo ./rebot-edge serve --listen 0.0.0.0:8081 --token secret --allow-execute

SERVE OPTIONS:
    --listen <ADDR>          Address to bind (default: 0.0.0.0:8081)
    --token <SECRET>         Shared secret for every request except GET /health
    --token-file <FILE>      Read the secret from a file instead (keeps it out of ps)
    --allow-execute          Let POST /play move the arm (default: dry runs only)
    --allow-no-token         Permit a non-loopback listen without a token
    --ids <SPEC>             Joints for GET /pose (default: 1,2,3,4,5,6,7)
    --channel/--model/--model-spec/--kp/--kd/--ramp/--max-follow-error/
    --gripper-stall/--stay-enabled/--track  Defaults for the player that /play re-executes
";

fn parse_args(argv: Vec<String>) -> Result<Command> {
    if argv.first().map(String::as_str) == Some("dump") {
        return parse_dump_args(argv.into_iter().skip(1).collect());
    }
    if argv.first().map(String::as_str) == Some("serve") {
        return parse_serve_args(argv.into_iter().skip(1).collect());
    }

    let mut args = Args::default();
    let mut trajectory: Option<PathBuf> = None;
    let mut iter = argv.into_iter().peekable();

    while let Some(raw) = iter.next() {
        let (flag, inline) = if raw.starts_with("--") {
            match raw.split_once('=') {
                Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
                None => (raw.clone(), None),
            }
        } else {
            (raw.clone(), None)
        };

        match flag.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--execute" => args.execute = true,
            "--stay-enabled" => args.stay_enabled = true,
            "--active-report" => args.active_report = true,
            "--track" => args.track = true,
            "--no-grasp-check" => args.grasp_check = false,
            "--allow-kp-mismatch" => args.allow_kp_mismatch = true,
            "--check" => args.check = true,
            "--fast-frames" => {}
            "--sdk-path" => bail!(
                "--sdk-path is not supported; the Rust player talks to SocketCAN directly"
            ),
            "--channel" => args.channel = take_value(&mut iter, inline, "--channel")?,
            "--model" => args.model = take_value(&mut iter, inline, "--model")?,
            "--model-spec" => args.model_spec = take_value(&mut iter, inline, "--model-spec")?,
            "--kp" => args.kp_spec = take_value(&mut iter, inline, "--kp")?,
            "--kd" => args.kd_spec = take_value(&mut iter, inline, "--kd")?,
            "--ramp" => {
                args.ramp = parse_number(&take_value(&mut iter, inline, "--ramp")?, "--ramp")?
            }
            "--speed" => {
                args.speed = parse_number(&take_value(&mut iter, inline, "--speed")?, "--speed")?
            }
            "--delay" => {
                args.delay = parse_number(&take_value(&mut iter, inline, "--delay")?, "--delay")?
            }
            "--max-follow-error" => {
                args.max_follow_error = parse_number(
                    &take_value(&mut iter, inline, "--max-follow-error")?,
                    "--max-follow-error",
                )?
            }
            "--gripper-stall" => {
                args.gripper_stall = parse_number(
                    &take_value(&mut iter, inline, "--gripper-stall")?,
                    "--gripper-stall",
                )?
            }
            "--gripper-stall-mode" => {
                args.gripper_stall_mode = parse_gripper_stall_mode(
                    &take_value(&mut iter, inline, "--gripper-stall-mode")?,
                )?
            }
            "--gripper-max-torque" => {
                args.gripper_max_torque = parse_number(
                    &take_value(&mut iter, inline, "--gripper-max-torque")?,
                    "--gripper-max-torque",
                )?
            }
            "--can-watchdog-ms" => {
                args.can_watchdog_ms = parse_u32_bounded(
                    &take_value(&mut iter, inline, "--can-watchdog-ms")?,
                    "--can-watchdog-ms",
                    MAX_CAN_WATCHDOG_MS,
                )?
            }
            "--watchdog-ms" => {
                args.watchdog_ms = parse_u32_bounded(
                    &take_value(&mut iter, inline, "--watchdog-ms")?,
                    "--watchdog-ms",
                    MAX_HOST_WATCHDOG_MS,
                )?
            }
            "--feedback-timeout" => {
                args.feedback_timeout = parse_number(
                    &take_value(&mut iter, inline, "--feedback-timeout")?,
                    "--feedback-timeout",
                )?
            }
            "--tx-pace-us" => {
                args.tx_pace_us = parse_u64_bounded(
                    &take_value(&mut iter, inline, "--tx-pace-us")?,
                    "--tx-pace-us",
                    MAX_TX_PACE_US,
                )?
            }
            "--log" => {
                let value = take_value(&mut iter, inline, "--log")?;
                args.log = if value.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(value))
                };
            }
            "--start-at-ms" => {
                let value = take_value(&mut iter, inline, "--start-at-ms")?;
                args.start_at_ms = if value.is_empty() {
                    None
                } else {
                    Some(
                        value
                            .parse::<u64>()
                            .map_err(|_| Error::new(format!("--start-at-ms: invalid u64 '{value}'")))?,
                    )
                };
            }
            _ => {
                if flag.starts_with('-') && flag != "-" {
                    bail!("unknown option '{flag}' (try --help)");
                }
                if trajectory.is_some() {
                    bail!("unexpected argument '{raw}'");
                }
                trajectory = Some(PathBuf::from(raw));
            }
        }
    }

    let Some(trajectory) = trajectory else {
        bail!("missing trajectory JSON\n\n{USAGE}");
    };
    if args.check && args.execute {
        bail!("--check and --execute are mutually exclusive");
    }
    if !args.ramp.is_finite()
        || !args.speed.is_finite()
        || !args.delay.is_finite()
        || !args.max_follow_error.is_finite()
    {
        bail!("--ramp, --speed, --delay and --max-follow-error must be finite numbers");
    }
    if args.delay < 0.0 || args.delay > MAX_DELAY_S {
        bail!(
            "--delay must be within [0, {MAX_DELAY_S:.0}] s (got {})",
            args.delay
        );
    }
    check_max_follow_error(args.max_follow_error)?;
    check_gripper_stall(args.gripper_stall)?;
    check_gripper_max_torque(args.gripper_max_torque)?;
    check_feedback_timeout(args.feedback_timeout)?;
    args.trajectory = trajectory;
    Ok(Command::Run(Box::new(args)))
}

fn parse_dump_args(argv: Vec<String>) -> Result<Command> {
    let mut channel = "can0".to_string();
    let mut ids_spec = "1,2,3,4,5,6,7".to_string();
    let mut iter = argv.into_iter().peekable();

    while let Some(raw) = iter.next() {
        let (flag, inline) = if raw.starts_with("--") {
            match raw.split_once('=') {
                Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
                None => (raw.clone(), None),
            }
        } else {
            (raw.clone(), None)
        };

        match flag.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--channel" => channel = take_value(&mut iter, inline, "--channel")?,
            "--ids" => ids_spec = take_value(&mut iter, inline, "--ids")?,
            _ => bail!("unknown dump option '{flag}' (try --help)"),
        }
    }

    Ok(Command::Dump(Box::new(DumpArgs { channel, ids_spec })))
}

fn parse_serve_args(argv: Vec<String>) -> Result<Command> {
    let mut serve = ServeArgs::default();
    let mut iter = argv.into_iter().peekable();

    while let Some(raw) = iter.next() {
        let (flag, inline) = if raw.starts_with("--") {
            match raw.split_once('=') {
                Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
                None => (raw.clone(), None),
            }
        } else {
            (raw.clone(), None)
        };

        match flag.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--listen" => serve.listen = take_value(&mut iter, inline, "--listen")?,
            "--token" => serve.token = take_value(&mut iter, inline, "--token")?,
            "--token-file" => serve.token_file = take_value(&mut iter, inline, "--token-file")?,
            "--allow-execute" => serve.allow_execute = true,
            "--allow-no-token" => serve.allow_no_token = true,
            "--channel" => serve.channel = take_value(&mut iter, inline, "--channel")?,
            "--ids" => serve.ids_spec = take_value(&mut iter, inline, "--ids")?,
            "--model" => serve.model = take_value(&mut iter, inline, "--model")?,
            "--model-spec" => serve.model_spec = take_value(&mut iter, inline, "--model-spec")?,
            "--kp" => serve.kp_spec = take_value(&mut iter, inline, "--kp")?,
            "--kd" => serve.kd_spec = take_value(&mut iter, inline, "--kd")?,
            "--ramp" => {
                serve.ramp = parse_number(&take_value(&mut iter, inline, "--ramp")?, "--ramp")?
            }
            "--max-follow-error" => {
                serve.max_follow_error = parse_number(
                    &take_value(&mut iter, inline, "--max-follow-error")?,
                    "--max-follow-error",
                )?
            }
            "--gripper-stall" => {
                serve.gripper_stall = parse_number(
                    &take_value(&mut iter, inline, "--gripper-stall")?,
                    "--gripper-stall",
                )?
            }
            "--gripper-stall-mode" => {
                serve.gripper_stall_mode = parse_gripper_stall_mode(
                    &take_value(&mut iter, inline, "--gripper-stall-mode")?,
                )?
            }
            "--gripper-max-torque" => {
                serve.gripper_max_torque = parse_number(
                    &take_value(&mut iter, inline, "--gripper-max-torque")?,
                    "--gripper-max-torque",
                )?
            }
            "--can-watchdog-ms" => {
                serve.can_watchdog_ms = parse_u32_bounded(
                    &take_value(&mut iter, inline, "--can-watchdog-ms")?,
                    "--can-watchdog-ms",
                    MAX_CAN_WATCHDOG_MS,
                )?
            }
            "--watchdog-ms" => {
                serve.watchdog_ms = parse_u32_bounded(
                    &take_value(&mut iter, inline, "--watchdog-ms")?,
                    "--watchdog-ms",
                    MAX_HOST_WATCHDOG_MS,
                )?
            }
            "--feedback-timeout" => {
                serve.feedback_timeout = parse_number(
                    &take_value(&mut iter, inline, "--feedback-timeout")?,
                    "--feedback-timeout",
                )?
            }
            "--tx-pace-us" => {
                serve.tx_pace_us = parse_u64_bounded(
                    &take_value(&mut iter, inline, "--tx-pace-us")?,
                    "--tx-pace-us",
                    MAX_TX_PACE_US,
                )?
            }
            "--stay-enabled" => serve.stay_enabled = true,
            "--track" => serve.track = true,
            "--no-grasp-check" => serve.grasp_check = false,
            _ => bail!("unknown serve option '{flag}' (try --help)"),
        }
    }
    check_max_follow_error(serve.max_follow_error)?;
    check_gripper_stall(serve.gripper_stall)?;
    check_gripper_max_torque(serve.gripper_max_torque)?;
    check_feedback_timeout(serve.feedback_timeout)?;

    Ok(Command::Serve(Box::new(serve)))
}

fn take_value(
    iter: &mut std::iter::Peekable<std::vec::IntoIter<String>>,
    inline: Option<String>,
    flag: &str,
) -> Result<String> {
    if let Some(value) = inline {
        return Ok(value);
    }
    iter.next()
        .ok_or_else(|| Error::new(format!("{flag} needs a value")))
}

fn parse_number(text: &str, flag: &str) -> Result<f64> {
    let value: f64 = text
        .parse()
        .map_err(|_| Error::new(format!("{flag}: cannot parse '{text}' as a number")))?;
    if !value.is_finite() {
        bail!("{flag}: '{text}' is not a finite number");
    }
    Ok(value)
}

fn parse_u32_bounded(text: &str, flag: &str, max: u32) -> Result<u32> {
    let value: u32 = text
        .parse()
        .map_err(|_| Error::new(format!("{flag}: cannot parse '{text}' as a non-negative integer")))?;
    if value > max {
        bail!("{flag}: {value} is above the {max} limit");
    }
    Ok(value)
}

fn parse_u64_bounded(text: &str, flag: &str, max: u64) -> Result<u64> {
    let value: u64 = text
        .parse()
        .map_err(|_| Error::new(format!("{flag}: cannot parse '{text}' as a non-negative integer")))?;
    if value > max {
        bail!("{flag}: {value} is above the {max} limit");
    }
    Ok(value)
}

fn check_max_follow_error(rad: f64) -> Result<()> {
    if rad == 0.0 {
        return Ok(());
    }
    if !rad.is_finite() || rad < 0.0 || rad > MIT_POSITION_LIMIT {
        bail!(
            "--max-follow-error must be 0 (off) or between 0 and {MIT_POSITION_LIMIT:.2} rad \
             (got {rad})"
        );
    }
    Ok(())
}

fn check_feedback_timeout(seconds: f64) -> Result<()> {
    if seconds == 0.0 {
        return Ok(());
    }
    if !seconds.is_finite() || seconds < 0.0 || seconds > MAX_FEEDBACK_TIMEOUT_S {
        bail!(
            "--feedback-timeout must be 0 (off) or between 0 and {MAX_FEEDBACK_TIMEOUT_S:.1} s \
             (got {seconds})"
        );
    }
    Ok(())
}

fn check_gripper_stall(seconds: f64) -> Result<()> {
    if seconds == 0.0 {
        return Ok(());
    }
    if !(GRIPPER_STALL_MIN_S..=GRIPPER_STALL_MAX_S).contains(&seconds) {
        bail!(
            "--gripper-stall must be 0 (off) or between {GRIPPER_STALL_MIN_S:.1} and \
             {GRIPPER_STALL_MAX_S:.1} s"
        );
    }
    Ok(())
}

fn check_gripper_max_torque(nm: f64) -> Result<()> {
    if nm == 0.0 {
        return Ok(());
    }
    if !nm.is_finite() || !(GRIPPER_MAX_TORQUE_MIN_NM..=GRIPPER_MAX_TORQUE_CEILING_NM).contains(&nm)
    {
        bail!(
            "--gripper-max-torque must be 0 (off) or between {GRIPPER_MAX_TORQUE_MIN_NM:.1} and \
             {GRIPPER_MAX_TORQUE_CEILING_NM:.1} Nm"
        );
    }
    Ok(())
}

/// Resolve per-`/play` `gripper_max_torque` against the server's trusted ceiling.
/// Untrusted HTTP clients may request a tighter limit (down to 0.5 Nm) but may
/// never disable or widen an active server ceiling.
fn resolve_play_gripper_max_torque(server_limit: f64, query_param: Option<&str>) -> Result<f64> {
    let Some(raw) = query_param.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(server_limit);
    };
    let requested = parse_number(raw, "gripper_max_torque")?;
    if !(GRIPPER_MAX_TORQUE_MIN_NM..=GRIPPER_MAX_TORQUE_CEILING_NM).contains(&requested) {
        bail!(
            "gripper_max_torque must be between {GRIPPER_MAX_TORQUE_MIN_NM:.1} and \
             {GRIPPER_MAX_TORQUE_CEILING_NM:.1} Nm (got {requested})"
        );
    }
    if server_limit > 0.0 && requested > server_limit + 1e-9 {
        bail!(
            "gripper_max_torque {requested:.2} Nm exceeds server ceiling {server_limit:.2} Nm"
        );
    }
    Ok(requested)
}

/// Resolve per-`/play` `gripper_stall_mode` against the server's trusted policy.
/// Clients may tighten `latch -> abort`, but may NEVER downgrade `abort -> latch`.
fn resolve_play_gripper_stall_mode(
    server_mode: GripperStallMode,
    query_param: Option<&str>,
) -> Result<GripperStallMode> {
    let Some(raw) = query_param.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(server_mode);
    };
    let requested = parse_gripper_stall_mode(raw)?;
    if server_mode == GripperStallMode::Abort && requested == GripperStallMode::Latch {
        bail!("gripper_stall_mode cannot be downgraded from 'abort' to 'latch'");
    }
    Ok(requested)
}

/// Validate resolved per-joint `kp` and `kd` against each motor model's MIT range.
fn validate_gains_against_models(
    ids: &[u8],
    models: &[Model],
    kp: &[f64],
    kd: &[f64],
) -> Result<()> {
    for (idx, &id) in ids.iter().enumerate() {
        let model = models[idx];
        let k_p = kp[idx];
        let k_d = kd[idx];
        if !k_p.is_finite() || k_p < 0.0 || k_p > model.kp + 1e-9 {
            bail!(
                "--kp: motor {id} gain {k_p} exceeds {} model limit [0, {:.1}]",
                model.name,
                model.kp
            );
        }
        if !k_d.is_finite() || k_d < 0.0 || k_d > model.kd + 1e-9 {
            bail!(
                "--kd: motor {id} gain {k_d} exceeds {} model limit [0, {:.1}]",
                model.name,
                model.kd
            );
        }
    }
    Ok(())
}

/// Resolve per-`/play` `?kp=` / `?kd=` against the server's configured spec and
/// each motor's model ceiling. Untrusted HTTP clients must pass finite strictly
/// positive gains (`> 0.0`) that never exceed the server spec or `model.kp`/`model.kd`.
fn resolve_play_gain_spec(
    server_spec: &str,
    query_param: Option<&str>,
    default_base: f64,
    ceiling: f64,
    ids: &[u8],
    models: &[Model],
    is_kp: bool,
) -> Result<String> {
    let flag = if is_kp { "kp" } else { "kd" };
    let (srv_base, srv_overrides) = parse_gain_spec(server_spec, default_base, ceiling, flag)?;
    let srv_for = |id: u8| -> f64 { *srv_overrides.get(&id).unwrap_or(&srv_base) };

    let Some(raw) = query_param.map(str::trim).filter(|s| !s.is_empty()) else {
        for (idx, &id) in ids.iter().enumerate() {
            let model_lim = if is_kp { models[idx].kp } else { models[idx].kd };
            let val = srv_for(id);
            if !val.is_finite() || val < 0.0 || val > model_lim + 1e-9 {
                bail!(
                    "{flag}: server gain {val} for motor {id} exceeds {} model limit {:.1}",
                    models[idx].name,
                    model_lim
                );
            }
        }
        return Ok(server_spec.to_string());
    };

    let (req_base, req_overrides) = parse_gain_spec(raw, default_base, ceiling, flag)?;
    let abs_min_floor = if is_kp { 1.0_f64 } else { 0.1_f64 };
    for (idx, &id) in ids.iter().enumerate() {
        let model_lim = if is_kp { models[idx].kp } else { models[idx].kd };
        let req_val = *req_overrides.get(&id).unwrap_or(&req_base);
        let srv_val = srv_for(id);
        let min_floor = abs_min_floor.min(srv_val);
        if !req_val.is_finite() || req_val <= 0.0 {
            bail!("{flag}: motor {id} gain {req_val} must be finite and > 0.0");
        }
        if req_val < min_floor - 1e-9 {
            bail!(
                "{flag}: motor {id} gain {req_val:.4} is below minimum holding floor {min_floor:.3}"
            );
        }
        if clamp_u16_unsigned((req_val / model_lim) * 65535.0) == 0 {
            bail!(
                "{flag}: motor {id} gain {req_val:.6} quantizes to 0 on {} (model limit {model_lim:.1})",
                models[idx].name
            );
        }
        if req_val > srv_val + 1e-9 {
            bail!(
                "{flag}: motor {id} gain {req_val:.3} exceeds server ceiling {srv_val:.3}"
            );
        }
        if req_val > model_lim + 1e-9 {
            bail!(
                "{flag}: motor {id} gain {req_val:.3} exceeds {} model ceiling {model_lim:.1}",
                models[idx].name
            );
        }
    }
    for (&id, &req_val) in &req_overrides {
        let srv_val = srv_for(id);
        let min_floor = abs_min_floor.min(srv_val);
        if !req_val.is_finite() || req_val <= 0.0 {
            bail!("{flag}: motor {id} gain {req_val} must be finite and > 0.0");
        }
        if req_val < min_floor - 1e-9 {
            bail!(
                "{flag}: motor {id} gain {req_val:.4} is below minimum holding floor {min_floor:.3}"
            );
        }
        if req_val > srv_val + 1e-9 {
            bail!(
                "{flag}: motor {id} gain {req_val:.3} exceeds server ceiling {srv_val:.3}"
            );
        }
    }
    Ok(raw.to_string())
}

fn parse_gain_spec(
    spec: &str,
    default: f64,
    ceiling: f64,
    flag: &str,
) -> Result<(f64, BTreeMap<u8, f64>)> {
    let mut base = default;
    let mut base_seen = false;
    let mut overrides: BTreeMap<u8, f64> = BTreeMap::new();

    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((key, value)) = part.split_once(':') {
            let motor_id: u8 = key.trim().parse().map_err(|_| {
                Error::new(format!(
                    "--{flag}: cannot parse '{part}' (expected ID:VALUE)"
                ))
            })?;
            if !(1..=7).contains(&motor_id) {
                bail!("--{flag}: motor IDs are 1..7 (got {motor_id})");
            }
            if overrides.contains_key(&motor_id) {
                bail!("--{flag}: duplicate gain override for motor {motor_id}");
            }
            let gain = parse_number(value.trim(), &format!("--{flag}"))?;
            if gain < 0.0 || gain > ceiling {
                bail!(
                    "--{flag}: motor {motor_id} gain {gain} is outside [0, {ceiling:.1}]"
                );
            }
            overrides.insert(motor_id, gain);
        } else {
            if base_seen {
                bail!("--{flag}: duplicate base gain '{part}'");
            }
            let gain = parse_number(part, &format!("--{flag}"))?;
            if gain < 0.0 || gain > ceiling {
                bail!("--{flag}: base gain {gain} is outside [0, {ceiling:.1}]");
            }
            base = gain;
            base_seen = true;
        }
    }
    Ok((base, overrides))
}

fn format_gains(ids: &[u8], gains: &[f64]) -> String {
    ids.iter()
        .zip(gains)
        .map(|(id, gain)| format!("{id}:{gain:.1}"))
        .collect::<Vec<_>>()
        .join(" ")
}

// --------------------------------------------------------------------------- //
// Reporting / logging
// --------------------------------------------------------------------------- //

fn fmt_vec(values: Option<&[f64]>) -> String {
    match values {
        Some(values) if !values.is_empty() => format!(
            "[{}]",
            values
                .iter()
                .map(|value| format!("{value:+.4}"))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        _ => "?".into(),
    }
}

fn banner(
    trajectory: &Trajectory,
    args: &Args,
    models: &[Model],
    kp: &[f64],
    mismatched: &[u8],
) -> Result<()> {
    let speed = args.speed.clamp(0.1, 5.0);
    println!("Planned trajectory");
    println!("  file      : {}", trajectory.path.display());
    println!(
        "  motors    : {}",
        trajectory
            .ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  created   : {}",
        trajectory.raw.created.as_deref().unwrap_or("?")
    );
    println!(
        "  duration  : {:.2} s at {} Hz (x{:.2} speed -> {:.2} s)",
        trajectory.duration_s,
        trajectory.hz,
        speed,
        trajectory.duration_s / speed
    );
    println!(
        "  cartesian : start {} -> end {} (delta {} m)",
        fmt_vec(trajectory.raw.start_tcp.as_deref()),
        fmt_vec(trajectory.raw.end_tcp.as_deref()),
        fmt_vec(trajectory.raw.delta_xyz.as_deref())
    );
    println!(
        "  peak speed: {:.3} rad/s, worst IK residual {:.3} mm",
        trajectory.raw.peak_joint_speed.unwrap_or(0.0),
        1000.0 * trajectory.raw.worst_ik_residual_m.unwrap_or(0.0)
    );
    println!("  kp        : {}", format_gains(&trajectory.ids, kp));
    if trajectory.has_tau {
        println!(
            "  tau       : modelled gravity feedforward, peak {:.2} Nm",
            trajectory.peak_tau
        );
    }
    if trajectory.has_v {
        println!(
            "  velocity  : feedforward on every waypoint, peak {:.2} rad/s",
            trajectory.peak_v
        );
    }
    println!(
        "  models    : {}",
        models
            .iter()
            .zip(&trajectory.ids)
            .map(|(model, id)| format!("{id}:{}", model.name))
            .collect::<Vec<_>>()
            .join(", ")
    );

    let bound = trajectory
        .raw
        .sag_compensation
        .as_ref()
        .or(trajectory.raw.trim.as_ref());
    if let Some(bound) = bound {
        let bound_kp = bound_kp_map(bound);
        let corrected = bound_kp
            .iter()
            .map(|(id, value)| format!("{id}:{value:.1}"))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  corrected : {}{}",
            corrected,
            if mismatched.is_empty() {
                ""
            } else {
                "   <- MISMATCH with --kp"
            }
        );
    }

    if args.active_report {
        let timing = if args.execute {
            "enabled during playback"
        } else {
            "requires --execute"
        };
        println!("  report    : Type-24 active reporting, motor default 10 ms ({timing})");
    }

    let mode = if args.check {
        "check (offline - no CAN access)"
    } else if args.execute {
        "EXECUTE - the arm will move"
    } else {
        "dry run (read-only)"
    };
    println!("  mode      : {mode}");
    Ok(())
}

fn bound_kp_map(bound: &Correction) -> BTreeMap<u8, f64> {
    bound
        .kp
        .iter()
        .filter_map(|(key, value)| key.parse::<u8>().ok().map(|id| (id, *value)))
        .collect()
}

fn find_kp_mismatch(ids: &[u8], kp: &[f64], bound: Option<&Correction>) -> Vec<u8> {
    let Some(bound) = bound else {
        return Vec::new();
    };
    let bound_kp = bound_kp_map(bound);
    ids.iter()
        .copied()
        .enumerate()
        .filter(|(index, id)| {
            bound_kp
                .get(id)
                .is_some_and(|value| (kp[*index] - value).abs() > 0.02 * value.abs())
        })
        .map(|(_, id)| id)
        .collect()
}

#[derive(Serialize)]
struct LogSample {
    t: f64,
    cmd: Vec<f64>,
    meas: Vec<f64>,
    /// Hardware-decoded per-motor velocity (rad/s) from CAN status frames.
    #[serde(skip_serializing_if = "Option::is_none")]
    vel: Option<Vec<f64>>,
    /// Hardware-decoded per-motor torque (Nm) from CAN status frames.
    #[serde(skip_serializing_if = "Option::is_none")]
    tau: Option<Vec<f64>>,
    /// Per-motor CAN status RX timestamp (seconds since playback start `t0`),
    /// allowing downstream smoothness metrics to separate mechanical impacts
    /// from ~6 ms single-core CAN read phase jitter (Issue #16 P2).
    #[serde(skip_serializing_if = "Option::is_none")]
    rx_t: Option<Vec<f64>>,
}

#[derive(Serialize)]
struct LogFile<'a> {
    format: &'a str,
    version: u32,
    created: String,
    trajectory: String,
    ids: &'a [u8],
    kp: BTreeMap<String, f64>,
    kd: BTreeMap<String, f64>,
    control_hz: u32,
    speed: f64,
    samples: &'a [LogSample],
    // v2 additions, flattened so a v1 reader sees the same top-level shape and
    // ignores what it does not know. Each field is present only when it happened.
    #[serde(flatten)]
    notes: &'a LogNotes,
}

/// What went wrong (or how the ticks ran), collected during playback and
/// written after it -- never on the realtime loop.
#[derive(Serialize, Default)]
struct LogNotes {
    #[serde(skip_serializing_if = "Option::is_none")]
    abort: Option<LogAbort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gripper_stall: Option<LogGripperStall>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    gripper_contacts: Vec<LogGripperContact>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    grasp_checks: Vec<LogGraspCheck>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    grasp_slips: Vec<LogGraspSlip>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tick: Option<LogTick>,
    #[serde(skip_serializing_if = "Option::is_none")]
    coalesced_ticks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    follow_error_max: Option<LogFollowError>,
    #[serde(skip_serializing_if = "Option::is_none")]
    started_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encoder_glitches: Option<u64>,
}

#[derive(Serialize)]
struct LogAbort {
    t: f64,
    reason: String,
}

#[derive(Serialize)]
struct LogGripperStall {
    t: f64,
    commanded: f64,
    measured: f64,
}

#[derive(Serialize)]
struct LogGripperContact {
    t: f64,
    commanded: f64,
    measured: f64,
    latched: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    torque_nm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stiffness_nm_per_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    deformation_rad: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct LogGraspCheck {
    marker: usize,
    t: f64,
    commanded: f64,
    measured: f64,
    compliance: f64,
    torque: f64,
    kp: f64,
    latched: bool,
    grasped: bool,
    object_type: String,
    reason: String,
}

#[derive(Debug, Clone, Serialize)]
struct LogGraspSlip {
    marker: usize,
    t: f64,
    commanded: f64,
    measured: f64,
    compliance: f64,
    torque: f64,
}

#[derive(Serialize)]
struct LogTick {
    mean_ms: f64,
    p95_ms: f64,
    max_ms: f64,
}

#[derive(Serialize)]
struct LogFollowError {
    motor: u8,
    rad: f64,
}

/// A fault frame already queued at bring-up aborts the first poll, before any
/// sample is logged. The abort note is still the evidence the caller needs:
/// write the log whenever there is something to record, not only samples.
fn log_has_evidence(samples: &[LogSample], notes: &LogNotes) -> bool {
    !samples.is_empty()
        || notes.abort.is_some()
        || notes.gripper_stall.is_some()
        || !notes.gripper_contacts.is_empty()
        || !notes.grasp_checks.is_empty()
        || !notes.grasp_slips.is_empty()
}

fn write_log(
    path: &Path,
    trajectory: &Trajectory,
    args: &Args,
    kp: &BTreeMap<String, f64>,
    kd: &BTreeMap<String, f64>,
    samples: &[LogSample],
    notes: &LogNotes,
) -> Result<()> {
    let payload = LogFile {
        format: "rebot-trajectory-log",
        version: 2,
        created: utc_timestamp(),
        trajectory: trajectory.path.display().to_string(),
        ids: &trajectory.ids,
        kp: kp.clone(),
        kd: kd.clone(),
        control_hz: trajectory.hz,
        speed: args.speed.clamp(0.1, 5.0),
        samples,
        notes,
    };
    let text = serde_json::to_string(&payload)?;
    fs::write(path, text)
        .map_err(|error| Error::new(format!("cannot write {}: {error}", path.display())))?;
    println!(
        "  log       : {} ({} waypoints)",
        path.display(),
        samples.len()
    );
    Ok(())
}

const MAX_START_AHEAD_MS: u64 = 30_000;
const MAX_START_STALE_MS: u64 = 5_000;

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn validate_start_at_ms(raw: &str) -> std::result::Result<u64, (u16, String)> {
    let target = raw
        .trim()
        .parse::<u64>()
        .map_err(|_| (400, format!("start_at_ms must be a unix epoch millisecond integer, got {raw:?}")))?;
    let now = unix_now_ms();
    if target > now.saturating_add(MAX_START_AHEAD_MS) {
        return Err((
            400,
            format!(
                "start_at_ms {target} is more than {} s in the future (now={now})",
                MAX_START_AHEAD_MS / 1000
            ),
        ));
    }
    if now > target.saturating_add(MAX_START_STALE_MS) {
        return Err((
            409,
            format!(
                "start_at_ms {target} is more than {} s in the past (now={now}); check clock sync",
                MAX_START_STALE_MS / 1000
            ),
        ));
    }
    Ok(target)
}

/// UTC ISO-8601, no chrono dependency. An explicit `Z` is unambiguous and good
/// enough for a run log.
fn utc_timestamp() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs() as i64)
        .unwrap_or(0);
    let days = seconds.div_euclid(86_400);
    let second_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        second_of_day / 3600,
        (second_of_day % 3600) / 60,
        second_of_day % 60
    )
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    // Howard Hinnant's days -> civil date algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}

// --------------------------------------------------------------------------- //
// Playback
// --------------------------------------------------------------------------- //

fn can_is_up(channel: &str) -> bool {
    let path = format!("/sys/class/net/{channel}/operstate");
    match fs::read_to_string(&path) {
        // CAN interfaces (and vcan) often report "unknown" when administratively
        // up because the driver has no carrier state to report; "down" is the
        // state that matters.
        Ok(state) => matches!(state.trim(), "up" | "unknown"),
        Err(_) => false,
    }
}

/// A blocked gripper shows a persistent position error while its measured
/// velocity is near zero. Normal closing lags by up to ~0.4 rad, but the jaw is
/// moving then; this predicate deliberately requires both conditions.
fn gripper_stall_condition(target: f64, measured: f64, velocity: f64) -> bool {
    (target - measured).abs() > GRIPPER_STALL_ERROR
        && velocity.abs() < GRIPPER_STALL_VELOCITY
}

/// Gain-normalized firm-grasp preload for hard/rigid objects in `latch` mode.
/// Keeps holding torque near ~3.5-4.0 Nm across different motor-7 `kp` values
/// (0.08 rad at nominal kp=50) so rigid objects neither crush at high kp nor
/// slip at low kp.
fn gripper_contact_preload(kp: f64) -> f64 {
    if kp.is_finite() && kp > 0.0 {
        (GRIPPER_CONTACT_PRELOAD * (GRIPPER_NOMINAL_KP / kp))
            .clamp(GRIPPER_PRELOAD_MIN_RAD, GRIPPER_PRELOAD_MAX_RAD)
    } else {
        GRIPPER_CONTACT_PRELOAD
    }
}

/// Preload angle that holds steady closing torque near ~85% of `max_torque_nm`
/// under MIT impedance (`tau ~= kp * preload`), strictly bounded so preload
/// never commands more than `max_torque_nm` even at low ceilings or high `kp`.
fn gripper_torque_preload(kp: f64, max_torque_nm: f64) -> f64 {
    if kp.is_finite() && kp > 0.0 && max_torque_nm.is_finite() && max_torque_nm > 0.0 {
        let target_nm = (max_torque_nm * 0.85)
            .max(GRASP_MIN_TORQUE_NM)
            .min(max_torque_nm * 0.95);
        let ceiling_rad = (max_torque_nm / kp).clamp(0.002, GRIPPER_PRELOAD_MAX_RAD);
        let floor_rad = GRIPPER_TORQUE_PRELOAD_MIN_RAD.min(0.85 * ceiling_rad);
        (target_nm / kp).clamp(floor_rad, ceiling_rad)
    } else {
        GRIPPER_CONTACT_PRELOAD
    }
}

fn effective_contact_preload(kp: f64, max_torque_nm: f64) -> f64 {
    let base = gripper_contact_preload(kp);
    if max_torque_nm.is_finite() && max_torque_nm > 0.0 {
        base.min(gripper_torque_preload(kp, max_torque_nm))
    } else {
        base
    }
}

/// Estimate object stiffness (Nm/rad) from first-touch to current jaw state once
/// the jaws have compressed at least `GRIPPER_STIFFNESS_MIN_TRAVEL_RAD`.
fn estimate_object_stiffness(
    touch: Option<(f64, f64)>,
    measured_q: f64,
    closing_torque_nm: f64,
) -> (Option<f64>, Option<f64>) {
    let Some((q_touch, tau_touch)) = touch else {
        return (None, None);
    };
    let deform = (q_touch - measured_q).max(0.0);
    if deform < GRIPPER_STIFFNESS_MIN_TRAVEL_RAD {
        return (None, Some(deform));
    }
    let delta_tau = (closing_torque_nm - tau_touch).max(0.0);
    (Some(delta_tau / deform), Some(deform))
}

/// Compute a single bounded slip-escalation tightening step for a latched grasp,
/// strictly respecting `max_torque_nm`, soft-object crush limits, and the closed stop.
fn next_slip_escalated_latched_q(
    latched_q: f64,
    measured_q: f64,
    kp: f64,
    max_torque_nm: f64,
    is_soft: bool,
) -> f64 {
    let step_nm = if is_soft {
        GRIPPER_SLIP_ESCALATE_SOFT_STEP_NM
    } else {
        GRIPPER_SLIP_ESCALATE_STEP_NM
    };
    let delta_q = (step_nm / kp.max(1.0)).clamp(0.005, 0.04);
    let max_preload = effective_contact_preload(kp, max_torque_nm);
    let floor_q = (measured_q - max_preload).max(GRASP_CLOSED_STOP_FLOOR_RAD);
    (latched_q - delta_q).max(floor_q)
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

/// Evaluate settled motor-7 proprioception for both soft compliant bodies and
/// hard rigid objects (latched or unlatched), while rejecting air grips —
/// including full-close (`-0.015` rad) against the mechanical closed stop.
fn evaluate_grasp_check(
    marker: usize,
    t: f64,
    commanded: f64,
    measured: f64,
    torque: f64,
    kp: f64,
    latched: bool,
    min_meas_rad: f64,
) -> LogGraspCheck {
    let compliance = measured - commanded;
    let kp_eff = if kp.is_finite() && kp > 0.0 {
        kp
    } else {
        GRIPPER_NOMINAL_KP
    };
    let implied_torque = compliance * kp_eff;
    let compliance_ok = implied_torque >= GRASP_MIN_COMPLIANCE_RAD * GRIPPER_NOMINAL_KP;
    let torque_ok =
        (-torque) >= GRASP_MIN_TORQUE_NM && compliance >= GRASP_TORQUE_MIN_DEFLECTION_RAD;

    let (grasped, object_type, reason) = if !latched
        && commanded <= min_meas_rad
        && measured <= min_meas_rad
    {
        // Jaws closed all the way onto their own mechanical stop (~0 rad):
        // positive `meas - cmd` here is hard-stop pushback, not an object.
        (false, "none", "closed_to_stop")
    } else if latched {
        if compliance_ok || torque_ok {
            (true, "hard", "hard_latch")
        } else {
            (false, "none", "slipped_after_latch")
        }
    } else if compliance_ok || torque_ok {
        let obj = if compliance >= 0.075 || implied_torque >= 3.75 {
            "firm"
        } else {
            "soft"
        };
        let why = if compliance_ok { "compliance" } else { "torque" };
        (true, obj, why)
    } else {
        (false, "none", "no_contact")
    };

    LogGraspCheck {
        marker,
        t: round4(t),
        commanded: round4(commanded),
        measured: round4(measured),
        compliance: round4(compliance),
        torque: round4(torque),
        kp: round4(kp_eff),
        latched,
        grasped,
        object_type: object_type.to_string(),
        reason: reason.to_string(),
    }
}

fn read_drift<T: Transport>(arm: &mut Arm<T>, trajectory: &Trajectory) -> Result<f64> {
    let mut worst = 0.0_f64;
    for joint in 0..arm.ids.len() {
        let current = arm
            .bus
            .read_position(arm.ids[joint], Duration::from_millis(500))?;
        arm.start[joint] = current;
        arm.last[joint] = current;
        let drift = trajectory.start[joint] - current;
        worst = worst.max(drift.abs());
        println!(
            "  motor {:<2} now {:+.4}  plan starts {:+.4}  (drift {:+.4})",
            arm.ids[joint], current, trajectory.start[joint], drift
        );
    }
    println!("  worst drift from plan start: {worst:.4} rad");
    if worst > 20.0_f64.to_radians() {
        bail!(
            "the arm is more than 20 deg from the plan's start pose; \
             re-plan from a fresh `rebot-edge dump` instead of ramping across"
        );
    }
    Ok(worst)
}

/// The waypoint indices `--track` reports at 25/50/75/100% of the trajectory.
/// The play loop indexes `0..len-1`, so 100% must be `len-1`: using `len`
/// (the old computation) never matches and silently drops the final sample.
fn track_samples(len: usize) -> BTreeSet<usize> {
    if len == 0 {
        return BTreeSet::new();
    }
    let last = (len - 1) as f64;
    [0.25_f64, 0.5, 0.75, 1.0]
        .iter()
        .map(|fraction| (last * fraction).round() as usize)
        .collect()
}

/// True when waypoint `index` is a pure interior motion sample that may be
/// dropped when the playback loop falls behind schedule, preventing back-to-back
/// CAN burst floods on late ticks without ever skipping the first/last waypoint,
/// `--track` samples, hold windows, or gripper actuations.
fn can_coalesce_waypoint(
    waypoints: &[Waypoint],
    index: usize,
    gripper: Option<usize>,
    sample_at: &BTreeSet<usize>,
) -> bool {
    if index == 0 || index + 1 >= waypoints.len() {
        return false;
    }
    if sample_at.contains(&index) {
        return false;
    }
    let prev = &waypoints[index - 1].q;
    let cur = &waypoints[index].q;
    let next = &waypoints[index + 1].q;
    let is_hold_edge = |a: &[f64], b: &[f64]| -> bool {
        a.iter()
            .zip(b.iter())
            .take(6)
            .all(|(x, y)| (x - y).abs() <= 1e-9)
    };
    if is_hold_edge(prev, cur) || is_hold_edge(cur, next) {
        return false;
    }
    if let Some(g) = gripper {
        if (cur[g] - prev[g]).abs() > 1e-6 || (next[g] - cur[g]).abs() > 1e-6 {
            return false;
        }
    }
    true
}

/// Cap the cumulative joint jump across coalesced overdue ticks so late ticks
/// never collapse a long arc into a single oversized MIT step.
fn coalesce_step_within_cap(ref_q: &[f64], next_q: &[f64]) -> bool {
    ref_q
        .iter()
        .zip(next_q.iter())
        .all(|(a, b)| (a - b).abs() <= MAX_COALESCE_STEP_RAD + 1e-9)
}

struct WatchdogGuard {
    done: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn play<T: Transport>(
    arm: &mut Arm<T>,
    trajectory: &Trajectory,
    args: &Args,
    logged: &mut Vec<LogSample>,
    notes: &mut LogNotes,
) -> Result<i32> {
    play_with_stop(arm, trajectory, args, logged, notes, &INTERRUPTED)
}

fn play_with_stop<T: Transport>(
    arm: &mut Arm<T>,
    trajectory: &Trajectory,
    args: &Args,
    logged: &mut Vec<LogSample>,
    notes: &mut LogNotes,
    stop: &AtomicBool,
) -> Result<i32> {
    let is_stopped = || stop.load(Ordering::SeqCst) || interrupted();
    let speed = args.speed.clamp(0.1, 5.0);
    let sample_at: BTreeSet<usize> = if args.track {
        track_samples(trajectory.raw.waypoints.len())
    } else {
        BTreeSet::new()
    };

    if !arm.is_enabled() {
        if let Err(err) = arm.bring_up_cancellable(stop) {
            if is_stopped() && !arm.is_enabled() && !err.0.contains("torque disable failed") {
                println!("Interrupted during bring-up - motors disabled.");
                return Ok(130);
            }
            return Err(err);
        }
    }
    // The reader thread is only needed for active reporting. Without it the
    // playback loop uses a zero-wait drain of the queued command replies.
    if args.active_report {
        arm.start_telemetry()?;
        if let Err(error) = arm.start_active_reports() {
            arm.hardware_fault = true;
            arm.stop_telemetry();
            return Err(error);
        }
    }

    let gripper = arm.ids.iter().position(|id| *id == GRIPPER_ID);
    let mut last_elapsed = 0.0_f64;
    let result = (|| -> Result<i32> {
        let drift = trajectory
            .start
            .iter()
            .zip(&arm.last)
            .map(|(planned, current)| (planned - current).abs())
            .fold(0.0_f64, f64::max);
        if drift > 1e-4 {
            println!("\nAligning to the planned start pose...");
            let targets = trajectory.start.clone();
            arm.move_leg_with_tau(
                &targets,
                args.ramp.clamp(0.5, 10.0),
                "align",
                args.track,
                true,
                Some(stop),
                None,
                None,
            )?;
            if is_stopped() {
                if let Some(g) = gripper {
                    if arm.last[g].is_finite() {
                        arm.start[g] = arm.last[g];
                    }
                }
                arm.hold_gripper_on_shutdown = true;
                arm.disable_on_shutdown = true;
                println!("Interrupted - ramping home before disabling.");
                return Ok(130);
            }
        }

        if args.delay > 0.0 {
            println!(
                "  waiting {:.0} s while holding the start pose - get your ruler ready",
                args.delay
            );
            let delay_dur = Duration::try_from_secs_f64(args.delay)
                .map_err(|_| Error::new(format!("invalid --delay {}", args.delay)))?;
            let deadline = Instant::now()
                .checked_add(delay_dur)
                .ok_or_else(|| Error::new("--delay deadline overflow"))?;
            let mut announced: i64 = -1;
            while Instant::now() < deadline {
                if is_stopped() {
                    if let Some(g) = gripper {
                        if arm.last[g].is_finite() {
                            arm.start[g] = arm.last[g];
                        }
                    }
                    arm.hold_gripper_on_shutdown = true;
                    arm.disable_on_shutdown = true;
                    println!("Interrupted - ramping home before disabling.");
                    return Ok(130);
                }
                arm.command(&trajectory.start, None, None, true)?;
                let remaining = deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64()
                    .ceil() as i64;
                if remaining != announced && remaining >= 0 {
                    announced = remaining;
                    println!("    starting in {remaining:2} s");
                }
                thread::sleep(arm.period);
            }
            println!("    GO");
        }

        if let Some(target_ms) = args.start_at_ms {
            while unix_now_ms() < target_ms {
                if is_stopped() {
                    if let Some(g) = gripper {
                        if arm.last[g].is_finite() {
                            arm.start[g] = arm.last[g];
                        }
                    }
                    arm.hold_gripper_on_shutdown = true;
                    arm.disable_on_shutdown = true;
                    println!("Interrupted - ramping home before disabling.");
                    return Ok(130);
                }
                // Keep feeding MIT hold frames while waiting so CAN motor watchdogs stay fed.
                arm.command(&trajectory.start, None, None, true)?;
                let rem_ms = target_ms.saturating_sub(unix_now_ms());
                if rem_ms == 0 {
                    break;
                }
                thread::sleep(Duration::from_millis(rem_ms).min(arm.period).min(Duration::from_millis(5)));
            }
        }

        if let (Some(start), Some(end)) = (trajectory.raw.hold_start_s, trajectory.raw.hold_end_s) {
            println!(
                "  far point reached at t=+{start:.1} s, held until t=+{end:.1} s (hold {:.1} s)",
                end - start
            );
        }

        println!("\nPlaying {} waypoints...", trajectory.raw.waypoints.len());
        notes.started_at_ms = Some(unix_now_ms());
        let t0 = Instant::now();
        let total = trajectory.last_t / speed;
        let mut follow_err_ticks = vec![0u32; arm.ids.len()];
        let mut abort_reason: Option<String> = None;
        let mut grasp_missed = false;
        let mut stamps: Vec<Instant> = Vec::with_capacity(trajectory.raw.waypoints.len());
        let mut coalesced_ticks: usize = 0;
        let start_glitches: u64 = arm
            .bus
            .latest_telemetry()
            .map(|snap| snap.glitches.iter().sum())
            .unwrap_or(0);
        let mut held = arm.start.clone();
        let mut held_velocity = vec![0.0_f64; arm.ids.len()];
        let mut held_torque = vec![0.0_f64; arm.ids.len()];
        let mut rx_seq = vec![0u64; arm.ids.len()];
        let mut rx_at = vec![t0; arm.ids.len()];
        let eff_fb_timeout_s = if args.feedback_timeout > 0.0 {
            Some(args.feedback_timeout.max(3.0 * arm.period.as_secs_f64()))
        } else {
            None
        };
        if let Some(open) = trajectory
            .raw
            .gripper
            .as_ref()
            .and_then(|g| g.open)
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 5.0)
        {
            arm.gripper_open_rad = open;
        }
        arm.hold_gripper_on_shutdown = false;
        let mut gripper_stall_since: Option<Instant> = None;
        let mut gripper_torque_ticks: u32 = 0;
        let mut gripper_touch_ticks: u32 = 0;
        let mut gripper_touch: Option<(f64, f64)> = None; // (q_touch, tau_touch_nm)
        let mut latched_gripper: Option<f64> = None;
        let mut latched_contact_q: f64 = 0.0;
        let mut latched_hold_torque_nm: f64 = 0.0;
        let mut latched_soft: bool = false;
        let mut slip_escalations: u32 = 0;
        let mut slip_escalate_ticks: u32 = 0;
        let mut last_escalate_at: Option<Instant> = None;
        // Motor-7 proprioceptive grasp verification state (soft + hard objects).
        let grasp_specs: Vec<GraspCheckSpec> = if args.grasp_check && gripper.is_some() {
            trajectory.raw.grasp_checks.clone()
        } else {
            Vec::new()
        };
        let mut grasp_next_idx: usize = 0;
        let mut grasp_cmd_samples: Vec<f64> = Vec::new();
        let mut grasp_meas_samples: Vec<f64> = Vec::new();
        let mut grasp_tau_samples: Vec<f64> = Vec::new();
        // Active confirmed grasp for post-grasp transit slip monitoring.
        let mut active_grasp: Option<(usize, f64)> = None; // (marker, grasp_cmd)
        let mut slip_since: Option<Instant> = None;
        let mut slip_logged = false;
        let logging = args.log.is_some();

        // Host supervisory watchdog (~5 ms poll): trips if command completion
        // stalls beyond `max(watchdog_ms, 2.5 * period)`.
        let wd_done = Arc::new(AtomicBool::new(false));
        let wd_tripped = Arc::new(AtomicBool::new(false));
        let wd_last_ms = Arc::new(AtomicU64::new(0));
        let eff_wd_ms = if args.watchdog_ms > 0 {
            u64::from(args.watchdog_ms)
                .max((2.5 * arm.period.as_secs_f64() * 1000.0).ceil() as u64)
        } else {
            0
        };
        let wd_handle = if eff_wd_ms > 0 {
            let done = Arc::clone(&wd_done);
            let tripped = Arc::clone(&wd_tripped);
            let last_ms = Arc::clone(&wd_last_ms);
            Some(
                thread::Builder::new()
                    .name("host-watchdog".into())
                    .spawn(move || {
                        while !done.load(Ordering::Acquire) {
                            let now_ms = t0.elapsed().as_millis() as u64;
                            let prev_ms = last_ms.load(Ordering::Acquire);
                            if now_ms.saturating_sub(prev_ms) > eff_wd_ms {
                                tripped.store(true, Ordering::SeqCst);
                                break;
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                    })
                    .map_err(|error| {
                        Error::new(format!("cannot start host watchdog thread: {error}"))
                    })?,
            )
        } else {
            None
        };

        let _wd_guard = WatchdogGuard {
            done: Arc::clone(&wd_done),
            handle: wd_handle,
        };

        if args.gripper_max_torque.is_finite() && args.gripper_max_torque > 0.0 {
            arm.gripper_max_torque = if arm.gripper_max_torque > 0.0 {
                arm.gripper_max_torque.min(args.gripper_max_torque)
            } else {
                args.gripper_max_torque
            };
        }
        let mut keepalive_slice = arm.period.max(Duration::from_millis(5));
        if arm.can_watchdog_ms > 0 {
            let wd_slice = Duration::from_millis(u64::from(arm.can_watchdog_ms / 3).max(10));
            keepalive_slice = keepalive_slice.min(wd_slice);
        }
        if eff_wd_ms > 0 {
            let host_wd_slice = Duration::from_millis((eff_wd_ms / 3).max(10));
            keepalive_slice = keepalive_slice.min(host_wd_slice);
        }
        if let Some(fb_s) = eff_fb_timeout_s {
            if let Ok(fb_slice) = Duration::try_from_secs_f64((fb_s / 3.0).max(0.01)) {
                keepalive_slice = keepalive_slice.min(fb_slice);
            }
        }

        let waypoints = &trajectory.raw.waypoints;
        let mut index = 0usize;
        let mut commands_sent = 0usize;
        while index < waypoints.len() {
            if is_stopped() {
                break;
            }
            if wd_tripped.load(Ordering::SeqCst) {
                abort_reason = Some(format!(
                    "host command-completion watchdog tripped (>{eff_wd_ms} ms stall)"
                ));
                break;
            }

            // Coalesce overdue interior motion ticks so a late tick never
            // blasts back-to-back CAN frames into the MCP2515 TX buffer,
            // while capping the cumulative jump to MAX_COALESCE_STEP_RAD.
            // Never coalesce ticks inside an active motor-7 grasp check window.
            let now_s = t0.elapsed().as_secs_f64();
            let ref_q = arm.last.clone();
            while can_coalesce_waypoint(waypoints, index, gripper, &sample_at)
                && !grasp_specs.get(grasp_next_idx).map_or(false, |gc| {
                    let wt = waypoints[index].t;
                    wt >= gc.t_start - 0.05 && wt <= gc.t_end + 0.05
                })
                && now_s > waypoints[index + 1].t / speed
                && coalesce_step_within_cap(&ref_q, &waypoints[index + 1].q)
            {
                index += 1;
                coalesced_ticks += 1;
            }

            let waypoint = &waypoints[index];
            let mut targets = waypoint.q.clone();
            let elapsed = waypoint.t / speed;
            last_elapsed = elapsed;
            stamps.push(Instant::now());

            // Keep the latest measured pose and RX freshness metadata without
            // ever blocking the tick.
            if arm.telemetry_active {
                if let Some(fault) = arm.bus.reader_fault() {
                    arm.hardware_fault = true;
                    bail!("{fault}");
                }
                if let Some(snap) = arm.bus.latest_telemetry() {
                    for joint in 0..arm.ids.len() {
                        if let Some(state) = snap.states[joint] {
                            held[joint] = state.position;
                            held_velocity[joint] = state.velocity;
                            held_torque[joint] = state.torque;
                        }
                        if snap.rx_seq[joint] > rx_seq[joint] {
                            rx_seq[joint] = snap.rx_seq[joint];
                            if let Some(at) = snap.rx_at[joint] {
                                rx_at[joint] = at;
                            }
                        }
                    }
                }
                // On lock contention (latest_telemetry() == None), leave held/rx_seq/rx_at
                // untouched rather than reading sticky latest_states() and forging fresh rx_at.
            } else {
                let states = match arm.bus.poll_available(&arm.ids, &arm.models) {
                    Ok(states) => states,
                    Err(error) => {
                        arm.hardware_fault = true;
                        return Err(error);
                    }
                };
                let now_rx = Instant::now();
                for (joint, state) in states.iter().enumerate() {
                    if let Some(state) = state {
                        held[joint] = state.position;
                        held_velocity[joint] = state.velocity;
                        held_torque[joint] = state.torque;
                        rx_seq[joint] = rx_seq[joint].saturating_add(1);
                        rx_at[joint] = now_rx;
                    }
                }
            }

            // Per-motor feedback freshness check: catch silent RX loss even
            // when TX writes continue succeeding.
            if let Some(limit_s) = eff_fb_timeout_s {
                if commands_sent > 0 {
                    for joint in 0..arm.ids.len() {
                        let age_s = rx_at[joint].elapsed().as_secs_f64();
                        if age_s > limit_s {
                            arm.hardware_fault = true;
                            abort_reason = Some(format!(
                                "motor {} feedback stale for {:.3} s (rx_seq={}, limit {:.3} s)",
                                arm.ids[joint], age_s, rx_seq[joint], limit_s
                            ));
                            break;
                        }
                    }
                    if abort_reason.is_some() {
                        break;
                    }
                }
            }

            let mut velocities_buf: Option<Vec<f64>> = if (speed - 1.0).abs() > 1e-9 {
                waypoint
                    .v
                    .as_deref()
                    .map(|v| v.iter().map(|&x| x * speed).collect())
            } else {
                None
            };
            if let Some(gripper) = gripper {
                let closing_torque_nm = -held_torque[gripper];
                if let Some(mut latched_q) = latched_gripper {
                    if targets[gripper] > latched_q + GRIPPER_RELEASE_MARGIN {
                        // Trajectory is commanding the jaws to open past the latched
                        // grasp angle: release the latch and reset adaptive state.
                        latched_gripper = None;
                        gripper_stall_since = None;
                        gripper_torque_ticks = 0;
                        gripper_touch_ticks = 0;
                        gripper_touch = None;
                        latched_soft = false;
                        slip_escalations = 0;
                        slip_escalate_ticks = 0;
                        last_escalate_at = None;
                    } else {
                        // 1. Over-torque relief ALWAYS takes precedence over escalation.
                        if args.gripper_max_torque > 0.0
                            && closing_torque_nm.is_finite()
                            && closing_torque_nm > args.gripper_max_torque
                        {
                            slip_escalate_ticks = 0;
                            gripper_torque_ticks = gripper_torque_ticks.saturating_add(1);
                            if gripper_torque_ticks >= GRIPPER_TORQUE_DEBOUNCE_TICKS {
                                let preload = effective_contact_preload(
                                    arm.kp[gripper],
                                    args.gripper_max_torque,
                                );
                                let excess_nm =
                                    (closing_torque_nm - args.gripper_max_torque * 0.85).max(0.05);
                                let relief_step =
                                    (excess_nm / arm.kp[gripper].max(1.0)).clamp(0.004, 0.03);
                                let by_preload = held[gripper] - preload;
                                let by_step = (latched_q + relief_step).min(held[gripper]);
                                let relieved = by_preload.max(by_step).min(held[gripper]);
                                if relieved > latched_q + 1e-4 {
                                    latched_q = relieved;
                                    latched_gripper = Some(latched_q);
                                    latched_contact_q = held[gripper];
                                    last_escalate_at = Some(Instant::now());
                                }
                                gripper_torque_ticks = 0;
                            }
                        } else {
                            gripper_torque_ticks = 0;
                            // 2. Slip-triggered grip escalation (bounded by T0 ceiling,
                            // soft-object step cap, closed-stop floor, and cooldown).
                            let max_steps = if latched_soft {
                                GRIPPER_SLIP_ESCALATE_SOFT_MAX_STEPS
                            } else {
                                GRIPPER_SLIP_ESCALATE_MAX_STEPS
                            };
                            let cooldown_ok = last_escalate_at
                                .map(|ts| ts.elapsed().as_secs_f64() >= GRIPPER_SLIP_ESCALATE_COOLDOWN_S)
                                .unwrap_or(true);
                            let has_headroom = args.gripper_max_torque > 0.0
                                && closing_torque_nm.is_finite()
                                && closing_torque_nm < args.gripper_max_torque * 0.80;
                            let not_on_stop = held[gripper] > GRASP_CLOSED_STOP_FLOOR_RAD + 0.02;
                            if slip_escalations < max_steps && cooldown_ok && has_headroom && not_on_stop {
                                let inward_drift = latched_contact_q - held[gripper];
                                let torque_dip = closing_torque_nm
                                    < (latched_hold_torque_nm * GRIPPER_SLIP_DIP_FRAC)
                                        .max(GRASP_MIN_TORQUE_NM);
                                let slipping = (torque_dip && inward_drift >= 0.005)
                                    || inward_drift >= GRIPPER_SLIP_INWARD_DRIFT_RAD;
                                if slipping {
                                    slip_escalate_ticks = slip_escalate_ticks.saturating_add(1);
                                    if slip_escalate_ticks >= GRIPPER_TORQUE_DEBOUNCE_TICKS {
                                        let next_q = next_slip_escalated_latched_q(
                                            latched_q,
                                            held[gripper],
                                            arm.kp[gripper],
                                            args.gripper_max_torque,
                                            latched_soft,
                                        );
                                        if next_q < latched_q - 1e-4 {
                                            latched_q = next_q;
                                            latched_gripper = Some(latched_q);
                                            latched_contact_q = held[gripper];
                                            slip_escalations = slip_escalations.saturating_add(1);
                                            last_escalate_at = Some(Instant::now());
                                            notes.gripper_contacts.push(LogGripperContact {
                                                t: round4(elapsed),
                                                commanded: round4(targets[gripper]),
                                                measured: round4(held[gripper]),
                                                latched: round4(latched_q),
                                                torque_nm: Some(round4(closing_torque_nm)),
                                                reason: Some("slip_escalate".to_string()),
                                                stiffness_nm_per_rad: None,
                                                deformation_rad: Some(round4(inward_drift.max(0.0))),
                                            });
                                            println!(
                                                "  gripper slip-escalate #{slip_escalations} at t={elapsed:.2}s: \
                                                 drift={inward_drift:+.3} rad, tau={closing_torque_nm:+.2} Nm -> holding {:+.3}",
                                                latched_q
                                            );
                                        }
                                        slip_escalate_ticks = 0;
                                    }
                                } else {
                                    slip_escalate_ticks = 0;
                                }
                            } else {
                                slip_escalate_ticks = 0;
                            }
                        }
                        targets[gripper] = latched_q;
                        if let Some(v_mod) = velocities_buf.as_mut() {
                            if gripper < v_mod.len() {
                                v_mod[gripper] = 0.0;
                            }
                        } else if let Some(v) = waypoint.v.as_deref() {
                            let mut v_mod: Vec<f64> = v.iter().map(|&x| x * speed).collect();
                            if gripper < v_mod.len() {
                                v_mod[gripper] = 0.0;
                            }
                            velocities_buf = Some(v_mod);
                        }
                    }
                }
                if latched_gripper.is_none() && args.gripper_max_torque > 0.0 {
                    let closing_for_torque =
                        targets[gripper] < held[gripper] - GRASP_TORQUE_MIN_DEFLECTION_RAD;
                    if targets[gripper] > held[gripper] + 0.05 || !closing_for_torque {
                        gripper_touch = None;
                        gripper_touch_ticks = 0;
                    }
                    if closing_for_torque && closing_torque_nm.is_finite() {
                        if closing_torque_nm >= GRIPPER_TOUCH_TORQUE_NM {
                            gripper_touch_ticks = gripper_touch_ticks.saturating_add(1);
                            if gripper_touch.is_none()
                                && gripper_touch_ticks >= GRIPPER_TORQUE_DEBOUNCE_TICKS
                            {
                                gripper_touch = Some((held[gripper], closing_torque_nm));
                            }
                        } else {
                            gripper_touch_ticks = 0;
                            if closing_torque_nm < 0.5 * GRIPPER_TOUCH_TORQUE_NM {
                                gripper_touch = None;
                            }
                        }
                        let (stiff_opt, deform_opt) = estimate_object_stiffness(
                            gripper_touch,
                            held[gripper],
                            closing_torque_nm,
                        );
                        let deform = deform_opt.unwrap_or(0.0);
                        let hit_torque_cap = closing_torque_nm >= args.gripper_max_torque;
                        let hit_deform_cap = deform >= GRIPPER_MAX_DEFORMATION_RAD
                            && closing_torque_nm >= GRIPPER_TOUCH_TORQUE_NM;
                        if hit_torque_cap || hit_deform_cap {
                            gripper_torque_ticks = gripper_torque_ticks.saturating_add(1);
                            if gripper_torque_ticks >= GRIPPER_TORQUE_DEBOUNCE_TICKS {
                                let is_soft = hit_deform_cap
                                    || stiff_opt
                                        .map(|k| k < GRIPPER_SOFT_STIFFNESS_NM_PER_RAD)
                                        .unwrap_or(false);
                                let cap_nm = if hit_deform_cap {
                                    (closing_torque_nm * 1.15)
                                        .max(GRASP_MIN_TORQUE_NM + 0.15)
                                        .min(args.gripper_max_torque)
                                } else {
                                    args.gripper_max_torque
                                };
                                let preload = effective_contact_preload(arm.kp[gripper], cap_nm);
                                let latched_q = (held[gripper] - preload).max(targets[gripper]);
                                let reason = if hit_deform_cap && !hit_torque_cap {
                                    "deformation_cap"
                                } else {
                                    "torque_limit"
                                };
                                notes.gripper_contacts.push(LogGripperContact {
                                    t: round4(elapsed),
                                    commanded: round4(targets[gripper]),
                                    measured: round4(held[gripper]),
                                    latched: round4(latched_q),
                                    torque_nm: Some(round4(closing_torque_nm)),
                                    reason: Some(reason.to_string()),
                                    stiffness_nm_per_rad: stiff_opt.map(round4),
                                    deformation_rad: deform_opt.map(round4),
                                });
                                println!(
                                    "  gripper {reason} latched at t={elapsed:.2}s: tau={closing_torque_nm:+.2} Nm \
                                     (limit {:.2} Nm, deform={deform:.3} rad), commanded {:+.3}, measured {:+.3} -> holding {:+.3}",
                                    args.gripper_max_torque,
                                    targets[gripper],
                                    held[gripper],
                                    latched_q
                                );
                                latched_gripper = Some(latched_q);
                                latched_contact_q = held[gripper];
                                latched_hold_torque_nm =
                                    (cap_nm * 0.85).max(GRASP_MIN_TORQUE_NM);
                                latched_soft = is_soft;
                                slip_escalations = 0;
                                slip_escalate_ticks = 0;
                                last_escalate_at = Some(Instant::now());
                                gripper_stall_since = None;
                                gripper_torque_ticks = 0;
                                gripper_touch_ticks = 0;
                                targets[gripper] = latched_q;
                                if let Some(v_mod) = velocities_buf.as_mut() {
                                    if gripper < v_mod.len() {
                                        v_mod[gripper] = 0.0;
                                    }
                                } else if let Some(v) = waypoint.v.as_deref() {
                                    let mut v_mod: Vec<f64> = v.iter().map(|&x| x * speed).collect();
                                    if gripper < v_mod.len() {
                                        v_mod[gripper] = 0.0;
                                    }
                                    velocities_buf = Some(v_mod);
                                }
                            }
                        } else {
                            gripper_torque_ticks = 0;
                        }
                    } else {
                        gripper_torque_ticks = 0;
                    }
                }
                if latched_gripper.is_none()
                    && args.gripper_stall > 0.0
                    && gripper_stall_condition(targets[gripper], held[gripper], held_velocity[gripper])
                {
                    let since = *gripper_stall_since.get_or_insert_with(Instant::now);
                    if since.elapsed().as_secs_f64() >= args.gripper_stall {
                        let closing = targets[gripper] < held[gripper] - GRIPPER_STALL_ERROR;
                        if closing && args.gripper_stall_mode == GripperStallMode::Latch {
                            // Rigid-object contact while closing: latch just inside
                            // the measured opening, capped by gripper_max_torque when active.
                            let preload = effective_contact_preload(
                                arm.kp[gripper],
                                args.gripper_max_torque,
                            );
                            let latched_q = (held[gripper] - preload).max(targets[gripper]);
                            let (stiff_opt, deform_opt) = estimate_object_stiffness(
                                gripper_touch,
                                held[gripper],
                                closing_torque_nm,
                            );
                            notes.gripper_contacts.push(LogGripperContact {
                                t: round4(elapsed),
                                commanded: round4(targets[gripper]),
                                measured: round4(held[gripper]),
                                latched: round4(latched_q),
                                torque_nm: closing_torque_nm.is_finite().then(|| round4(closing_torque_nm)),
                                reason: Some("stall".to_string()),
                                stiffness_nm_per_rad: stiff_opt.map(round4),
                                deformation_rad: deform_opt.map(round4),
                            });
                            println!(
                                "  gripper contact latched at t={elapsed:.2}s: commanded {:+.3}, \
                                 measured {:+.3} -> holding {:+.3}",
                                targets[gripper], held[gripper], latched_q
                            );
                            latched_gripper = Some(latched_q);
                            latched_contact_q = held[gripper];
                            latched_hold_torque_nm = if args.gripper_max_torque > 0.0 {
                                (args.gripper_max_torque * 0.85).max(GRASP_MIN_TORQUE_NM)
                            } else {
                                closing_torque_nm.max(GRASP_MIN_TORQUE_NM)
                            };
                            latched_soft = stiff_opt
                                .map(|k| k < GRIPPER_SOFT_STIFFNESS_NM_PER_RAD)
                                .unwrap_or(false);
                            slip_escalations = 0;
                            slip_escalate_ticks = 0;
                            last_escalate_at = Some(Instant::now());
                            gripper_stall_since = None;
                            gripper_torque_ticks = 0;
                            gripper_touch_ticks = 0;
                            targets[gripper] = latched_q;
                            if let Some(v_mod) = velocities_buf.as_mut() {
                                if gripper < v_mod.len() {
                                    v_mod[gripper] = 0.0;
                                }
                            } else if let Some(v) = waypoint.v.as_deref() {
                                let mut v_mod: Vec<f64> = v.iter().map(|&x| x * speed).collect();
                                if gripper < v_mod.len() {
                                    v_mod[gripper] = 0.0;
                                }
                                velocities_buf = Some(v_mod);
                            }
                        } else {
                            // Do not send another pressing frame. Hold the measured
                            // opening for the return ramp so the jaws stop pressing;
                            // shut_down() then ramps the arm home and drops torque.
                            arm.start[gripper] = held[gripper];
                            arm.last[gripper] = held[gripper];
                            arm.last_vel[gripper] = 0.0;
                            arm.last_tau[gripper] = 0.0;
                            arm.hold_gripper_on_shutdown = true;
                            notes.gripper_stall = Some(LogGripperStall {
                                t: elapsed,
                                commanded: targets[gripper],
                                measured: held[gripper],
                            });
                            abort_reason = Some(format!(
                                "gripper motor {} stalled: commanded {:+.3}, measured {:+.3} \
                                 ({:.3} rad error, {:.3} rad/s); the jaws are blocked",
                                arm.ids[gripper],
                                targets[gripper],
                                held[gripper],
                                targets[gripper] - held[gripper],
                                held_velocity[gripper]
                            ));
                            break;
                        }
                    }
                } else if latched_gripper.is_none() {
                    gripper_stall_since = None;
                }
            }

            let sample = args.track && sample_at.contains(&index);
            let torques_buf: Option<Vec<f64>> = if let (Some(g), Some(_), Some(tau)) =
                (gripper, latched_gripper, waypoint.tau.as_deref())
            {
                if g < tau.len() && tau[g] != 0.0 {
                    let mut t_mod = tau.to_vec();
                    t_mod[g] = 0.0;
                    Some(t_mod)
                } else {
                    None
                }
            } else {
                None
            };
            let torques = torques_buf.as_deref().or(waypoint.tau.as_deref());
            let velocities = velocities_buf.as_deref().or(waypoint.v.as_deref());
            arm.command(&targets, torques, velocities, false)?;
            commands_sent += 1;
            wd_last_ms.store(t0.elapsed().as_millis() as u64, Ordering::Release);

            if logging {
                let rx_t: Vec<f64> = rx_at
                    .iter()
                    .map(|at| {
                        let secs = at.saturating_duration_since(t0).as_secs_f64();
                        (secs * 100_000.0).round() / 100_000.0
                    })
                    .collect();
                let vel: Vec<f64> = held_velocity.iter().map(|&v| round4(v)).collect();
                let tau: Vec<f64> = held_torque.iter().map(|&v| round4(v)).collect();
                logged.push(LogSample {
                    t: round4(elapsed),
                    cmd: targets.clone(),
                    meas: held.clone(),
                    vel: Some(vel),
                    tau: Some(tau),
                    rx_t: Some(rx_t),
                });
            }

            // Motor-7 proprioceptive grasp verification (soft & hard objects)
            // + post-grasp transit slip monitor.
            if let Some(gripper) = gripper {
                if let Some((marker, grasp_cmd)) = active_grasp {
                    if targets[gripper] > grasp_cmd + GRIPPER_RELEASE_MARGIN {
                        // Release leg started: disarm slip monitor.
                        active_grasp = None;
                        slip_since = None;
                        slip_logged = false;
                    } else if !slip_logged {
                        let comp = held[gripper] - targets[gripper];
                        if comp < GRASP_SLIP_COMPLIANCE_RAD
                            && (-held_torque[gripper]) < GRASP_SLIP_TORQUE_NM
                        {
                            let since = *slip_since.get_or_insert_with(Instant::now);
                            if since.elapsed().as_secs_f64() >= GRASP_SLIP_SUSTAIN_S {
                                let slip = LogGraspSlip {
                                    marker,
                                    t: round4(elapsed),
                                    commanded: round4(targets[gripper]),
                                    measured: round4(held[gripper]),
                                    compliance: round4(comp),
                                    torque: round4(held_torque[gripper]),
                                };
                                println!(
                                    "  grasp slip detected at t={elapsed:.2}s (marker {marker}): \
                                     cmd={:+.3} meas={:+.3} comp={:+.4} tau={:+.3} Nm",
                                    slip.commanded, slip.measured, slip.compliance, slip.torque
                                );
                                notes.grasp_slips.push(slip);
                                slip_logged = true;
                            }
                        } else {
                            slip_since = None;
                        }
                    }
                }

                if let Some(spec) = grasp_specs.get(grasp_next_idx).cloned() {
                    let wt = waypoint.t;
                    if wt >= spec.t_start - 1e-6 && wt <= spec.t_end + 1e-6 {
                        grasp_cmd_samples.push(targets[gripper]);
                        grasp_meas_samples.push(held[gripper]);
                        grasp_tau_samples.push(held_torque[gripper]);
                    }
                    if wt >= spec.t_end - 1e-6 || index + 1 == waypoints.len() {
                        if grasp_cmd_samples.is_empty() {
                            grasp_cmd_samples.push(targets[gripper]);
                            grasp_meas_samples.push(held[gripper]);
                            grasp_tau_samples.push(held_torque[gripper]);
                        }
                        let med_cmd = median_f64(&mut grasp_cmd_samples);
                        let med_meas = median_f64(&mut grasp_meas_samples);
                        let med_tau = median_f64(&mut grasp_tau_samples);
                        let min_meas = spec.min_meas_rad.unwrap_or(GRASP_CLOSED_STOP_FLOOR_RAD);
                        let check = evaluate_grasp_check(
                            spec.marker,
                            elapsed,
                            med_cmd,
                            med_meas,
                            med_tau,
                            arm.kp[gripper],
                            latched_gripper.is_some(),
                            min_meas,
                        );
                        grasp_cmd_samples.clear();
                        grasp_meas_samples.clear();
                        grasp_tau_samples.clear();
                        grasp_next_idx += 1;

                        println!(
                            "  grasp check marker {} at t={elapsed:.2}s: grasped={} ({}/{}) \
                             cmd={:+.3} meas={:+.3} comp={:+.4} rad tau={:+.2} Nm latched={}",
                            check.marker,
                            check.grasped,
                            check.object_type,
                            check.reason,
                            check.commanded,
                            check.measured,
                            check.compliance,
                            check.torque,
                            check.latched
                        );
                        let passed = check.grasped;
                        let reason_str = check.reason.clone();
                        let comp = check.compliance;
                        let tau_val = check.torque;
                        let cmd_val = check.commanded;
                        let meas_val = check.measured;
                        notes.grasp_checks.push(check);

                        if passed {
                            active_grasp = Some((spec.marker, cmd_val));
                            slip_since = None;
                            slip_logged = false;
                        } else {
                            latched_gripper = None;
                            grasp_missed = true;
                            abort_reason = Some(format!(
                                "grasp missed at marker {} ({reason_str}): motor 7 cmd={cmd_val:+.3} \
                                 meas={meas_val:+.3} compliance={comp:+.4} rad tau={tau_val:+.2} Nm",
                                spec.marker
                            ));
                            break;
                        }
                    }
                }
            }

            if args.max_follow_error > 0.0 {
                for joint in 0..arm.ids.len() {
                    if arm.ids[joint] == GRIPPER_ID {
                        continue;
                    }
                    let gap = (targets[joint] - held[joint]).abs();
                    // The worst arm gap seen across ticks, abort or not: the log's
                    // follow_error_max is a measurement, not just a fault flag.
                    if notes
                        .follow_error_max
                        .as_ref()
                        .map_or(true, |worst| gap > worst.rad)
                    {
                        notes.follow_error_max = Some(LogFollowError {
                            motor: arm.ids[joint],
                            rad: gap,
                        });
                    }
                    if gap > args.max_follow_error {
                        follow_err_ticks[joint] = follow_err_ticks[joint].saturating_add(1);
                        if follow_err_ticks[joint] >= PLAY_FOLLOW_ERR_DEBOUNCE_TICKS {
                            // Never coast deeper into a detected collision during brake_to_rest,
                            // and pull any overshot non-gripper joint back to its measured pose
                            // so the return ramp backs off the obstacle immediately.
                            arm.last_vel.fill(0.0);
                            for j in 0..arm.ids.len() {
                                if arm.ids[j] != GRIPPER_ID
                                    && held[j].is_finite()
                                    && (arm.last[j] - held[j]).abs() > args.max_follow_error
                                {
                                    let (hw_lo, hw_hi) = b601_trajectory_hardware_limits(arm.ids[j]);
                                    arm.last[j] = held[j].clamp(hw_lo, hw_hi);
                                }
                            }
                            abort_reason = Some(format!(
                                "motor {} is not following: commanded {:+.3}, measured {:+.3} \
                                 ({:.2} rad behind for {} consecutive ticks, limit {:.2} rad)",
                                arm.ids[joint],
                                targets[joint],
                                held[joint],
                                gap,
                                follow_err_ticks[joint],
                                args.max_follow_error
                            ));
                            break;
                        }
                    } else {
                        follow_err_ticks[joint] = 0;
                    }
                }
            }
            if abort_reason.is_some() {
                break;
            }

            if sample {
                for joint in 0..arm.ids.len() {
                    println!(
                        "    t={:5.2}s commanded {:+.4} measured {:+.4}",
                        waypoint.t / speed,
                        targets[joint],
                        held[joint]
                    );
                }
            }

            index += 1;
            if let Ok(wait_dur) = Duration::try_from_secs_f64(elapsed) {
                if let Some(deadline) = t0.checked_add(wait_dur) {
                    loop {
                        if is_stopped() || wd_tripped.load(Ordering::SeqCst) {
                            break;
                        }
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let slice_end = deadline.min(now + keepalive_slice);
                        sleep_until_interruptible(slice_end, || {
                            is_stopped() || wd_tripped.load(Ordering::SeqCst)
                        });
                        if is_stopped() || wd_tripped.load(Ordering::SeqCst) {
                            break;
                        }
                        if Instant::now() + Duration::from_millis(2) < deadline {
                            if arm.telemetry_active {
                                if let Some(fault) = arm.bus.reader_fault() {
                                    arm.hardware_fault = true;
                                    bail!("{fault}");
                                }
                                if let Some(snap) = arm.bus.latest_telemetry() {
                                    for joint in 0..arm.ids.len() {
                                        if let Some(state) = snap.states[joint] {
                                            held[joint] = state.position;
                                            held_velocity[joint] = state.velocity;
                                            held_torque[joint] = state.torque;
                                        }
                                        if snap.rx_seq[joint] > rx_seq[joint] {
                                            rx_seq[joint] = snap.rx_seq[joint];
                                            if let Some(at) = snap.rx_at[joint] {
                                                rx_at[joint] = at;
                                            }
                                        }
                                    }
                                }
                            } else {
                                let states = match arm.bus.poll_available(&arm.ids, &arm.models) {
                                    Ok(states) => states,
                                    Err(error) => {
                                        arm.hardware_fault = true;
                                        return Err(error);
                                    }
                                };
                                let now_rx = Instant::now();
                                for (joint, state) in states.iter().enumerate() {
                                    if let Some(state) = state {
                                        held[joint] = state.position;
                                        held_velocity[joint] = state.velocity;
                                        held_torque[joint] = state.torque;
                                        rx_seq[joint] = rx_seq[joint].saturating_add(1);
                                        rx_at[joint] = now_rx;
                                    }
                                }
                            }
                            if let Some(limit_s) = eff_fb_timeout_s {
                                for joint in 0..arm.ids.len() {
                                    let age_s = rx_at[joint].elapsed().as_secs_f64();
                                    if age_s > limit_s {
                                        arm.hardware_fault = true;
                                        abort_reason = Some(format!(
                                            "motor {} feedback stale for {:.3} s (rx_seq={}, limit {:.3} s)",
                                            arm.ids[joint], age_s, rx_seq[joint], limit_s
                                        ));
                                        break;
                                    }
                                }
                                if abort_reason.is_some() {
                                    break;
                                }
                            }
                            arm.command(&targets, torques, None, false)?;
                            wd_last_ms.store(t0.elapsed().as_millis() as u64, Ordering::Release);
                        }
                    }
                    if abort_reason.is_some() {
                        break;
                    }
                }
            }
        }

        if abort_reason.is_none() && !is_stopped() && wd_tripped.load(Ordering::SeqCst) {
            abort_reason = Some(format!(
                "host command-completion watchdog tripped (>{eff_wd_ms} ms stall)"
            ));
        }

        drop(_wd_guard);
        if coalesced_ticks > 0 {
            notes.coalesced_ticks = Some(coalesced_ticks);
        }
        let total_glitches = arm
            .bus
            .latest_telemetry()
            .map(|snap| snap.glitches.iter().sum::<u64>().saturating_sub(start_glitches))
            .unwrap_or(0);
        if total_glitches > 0 {
            notes.encoder_glitches = Some(total_glitches);
        }

        if let (Some(gripper), Some(latched_q)) = (gripper, latched_gripper) {
            // Still holding a grasped object when playback ended or interrupted:
            // keep the latched opening through the return ramp instead of crushing it.
            arm.start[gripper] = latched_q;
            arm.last[gripper] = latched_q;
            arm.last_vel[gripper] = 0.0;
            arm.last_tau[gripper] = 0.0;
            arm.hold_gripper_on_shutdown = true;
        }

        if is_stopped() {
            // Preserve the current jaw opening without ever reverting to
            // `arm.start[g]` (which may be full-open 4.90 rad); only relax
            // `arm.last[g]` upward to the measured angle if the jaws were pressing.
            if let Some(gripper) = gripper {
                if latched_gripper.is_none() && held[gripper].is_finite() {
                    if held[gripper] > arm.last[gripper] + 0.05 {
                        arm.last[gripper] = held[gripper];
                    }
                    if arm.last[gripper].is_finite() {
                        arm.start[gripper] = arm.last[gripper];
                    }
                }
                arm.last_vel[gripper] = 0.0;
                arm.last_tau[gripper] = 0.0;
                arm.hold_gripper_on_shutdown = true;
            }
            arm.disable_on_shutdown = true;
            if commands_sent > 0 {
                notes.abort = Some(LogAbort {
                    t: last_elapsed,
                    reason: "playback stopped by /stop or signal".to_string(),
                });
            }
            println!("Interrupted - ramping home before disabling.");
            return Ok(130);
        }

        let exit_code = if let Some(reason) = &abort_reason {
            if !grasp_missed {
                if let Some(gripper) = gripper {
                    if latched_gripper.is_none() && held[gripper].is_finite() {
                        if held[gripper] > arm.last[gripper] + 0.05 {
                            arm.last[gripper] = held[gripper];
                        }
                        if arm.last[gripper].is_finite() {
                            arm.start[gripper] = arm.last[gripper];
                        }
                    }
                    arm.last_vel[gripper] = 0.0;
                    arm.last_tau[gripper] = 0.0;
                }
                arm.hold_gripper_on_shutdown = true;
            }
            arm.disable_on_shutdown = true;
            println!("  ABORTED at t={last_elapsed:.2}s: {reason}");
            notes.abort = Some(LogAbort {
                t: last_elapsed,
                reason: reason.clone(),
            });
            if grasp_missed {
                EXIT_GRASP_MISSED
            } else {
                1
            }
        } else {
            println!(
                "  played in {:.2} s (planned {:.2} s)",
                t0.elapsed().as_secs_f64(),
                total
            );
            0
        };

        if stamps.len() > 2 {
            let gaps: Vec<f64> = stamps
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).as_secs_f64() * 1000.0)
                .collect();
            if !gaps.is_empty() {
                let nominal = 1000.0 / f64::from(trajectory.hz);
                let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
                let mut sorted = gaps.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let p95 =
                    sorted[((0.95 * (sorted.len() - 1) as f64) as usize).min(sorted.len() - 1)];
                let max = gaps.iter().copied().fold(0.0_f64, f64::max);
                let late = gaps.iter().filter(|gap| **gap > 1.5 * nominal).count();
                notes.tick = Some(LogTick {
                    mean_ms: mean,
                    p95_ms: p95,
                    max_ms: max,
                });
                println!(
                    "  tick spacing: mean {mean:.1} ms, p95 {p95:.1} ms, max {max:.1} ms \
                     (target {nominal:.1} ms, {late} of {} ticks >1.5x target)",
                    gaps.len()
                );
            }
        }

        println!("\nFinal angles vs plan:");
        let planned = trajectory.raw.waypoints.last().map(|waypoint| &waypoint.q);
        for joint in 0..arm.ids.len() {
            println!(
                "  motor {:<2} planned {:+.4}  last commanded {:+.4}",
                arm.ids[joint],
                planned.map_or(f64::NAN, |values| values[joint]),
                arm.last[joint]
            );
        }

        Ok(exit_code)
    })();

    // Fault frames and bus errors propagate as Err, bypassing the abort_reason
    // machinery inside the loop. Record them in the log too: an abort without a
    // timestamp and reason is exactly the evidence gap that makes a fault
    // undiagnosable after the temp log is gone.
    if let Err(error) = &result {
        arm.disable_on_shutdown = true;
        arm.hold_gripper_on_shutdown = true;
        if notes.abort.is_none() {
            notes.abort = Some(LogAbort {
                t: last_elapsed,
                reason: error.to_string(),
            });
        }
        println!("  ABORTED at t={last_elapsed:.2}s: {error}");
    }

    if args.active_report {
        arm.stop_active_reports();
    }
    arm.stop_telemetry();
    result
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn parse_ids(spec: &str) -> Result<Vec<u8>> {
    let mut ids = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let id: u8 = part
            .parse()
            .map_err(|_| Error::new(format!("--ids: cannot parse '{part}' as a motor ID")))?;
        if !(1..=7).contains(&id) {
            bail!("--ids: motor IDs are 1..7 (got {id})");
        }
        if ids.contains(&id) {
            bail!("--ids: motor ID {id} is listed twice");
        }
        ids.push(id);
    }
    if ids.is_empty() {
        bail!("--ids is empty");
    }
    Ok(ids)
}

/// Read-only pose snapshot: parameter 0x7019 from every requested motor. No
/// enable, no torque, no frames other than the parameter reads.
fn pose_payload(channel: &str, ids_spec: &str) -> Result<serde_json::Value> {
    let ids = parse_ids(ids_spec)?;
    if !can_is_up(channel) {
        bail!(
            "{channel} is not UP. Bring it up first:\n  \
             sudo systemctl start can0-setup.service\n  \
             ip -details link show {channel}"
        );
    }
    let bus = CanBus::open(channel)?;
    let mut q = Vec::with_capacity(ids.len());
    for id in &ids {
        q.push(round6(bus.read_position(*id, Duration::from_millis(500))?));
    }

    Ok(serde_json::json!({
        "ids": ids,
        "q": q,
        "timestamp": utc_timestamp(),
        "channel": channel,
        "note": "read-only snapshot, parameter 0x7019 (mechanical position, rad)",
    }))
}

fn dump_joints(channel: &str, ids_spec: &str) -> Result<i32> {
    println!(
        "{}",
        serde_json::to_string_pretty(&pose_payload(channel, ids_spec)?)?
    );
    Ok(0)
}

// --------------------------------------------------------------------------- //
// HTTP server
// --------------------------------------------------------------------------- //

const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 32 * 1024;
/// The board has half a gigabyte; a handler thread costs a stack, so cap them.
/// Reserve dedicated slots for POST /stop and POST /teleop/stop so connection
/// exhaustion on normal endpoints can never block an emergency stop.
const MAX_CONNECTIONS: usize = 32;
const RESERVED_STOP_CONNECTIONS: usize = 4;
const MAX_NORMAL_CONNECTIONS: usize = MAX_CONNECTIONS - RESERVED_STOP_CONNECTIONS;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(2);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
static LIVE_CONNECTIONS: AtomicUsize = AtomicUsize::new(0);

struct ConnectionGuard;

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        LIVE_CONNECTIONS.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct RequestHead {
    method: String,
    path: String,
    query: BTreeMap<String, String>,
    token: Option<String>,
    content_length: usize,
}

#[derive(Debug)]
struct Request {
    method: String,
    path: String,
    query: BTreeMap<String, String>,
    token: Option<String>,
    body: Vec<u8>,
}

const DEFAULT_TELEOP_HZ: u64 = 50;
const DEFAULT_TELEOP_WATCHDOG_MS: u64 = 250;
const MAX_TELEOP_WATCHDOG_MS: u64 = 500;
const DEFAULT_TELEOP_MAX_STEP_RAD: f64 = 0.08;
const MAX_TELEOP_STEP_RAD: f64 = 0.12;
const MAX_TELEOP_VEL_RAD_S: f64 = 6.0;
const TELEOP_GLITCH_RAD: f64 = 0.25;
const TELEOP_TAU_FF_FRACTION: f64 = 0.5;
const MAX_TELEOP_TAU_STEP_NM: f64 = 2.0;
const TELEOP_MAX_FOLLOW_ERR_RAD: f64 = 0.35;
const TELEOP_FOLLOW_ERR_TICKS: u32 = 10;

fn effective_teleop_step(max_step_rad: f64, hz: u64) -> f64 {
    let hz_clamped = hz.clamp(10, 100) as f64;
    let vel_step = MAX_TELEOP_VEL_RAD_S / hz_clamped;
    max_step_rad
        .abs()
        .clamp(0.005, MAX_TELEOP_STEP_RAD)
        .min(vel_step)
}

/// Per-joint feedforward torque ceiling for teleop: capped by both 50% of the
/// URDF effort limit and the motor model's MIT torque ceiling, and additionally
/// by `gripper_max_torque` on motor 7.
fn teleop_tau_ff_limit(id: u8, model: Model, gripper_max_torque: f64) -> f64 {
    let mut lim = (urdf_effort_limit(id) * TELEOP_TAU_FF_FRACTION).min(model.torque);
    if id == GRIPPER_ID && gripper_max_torque > 0.0 && gripper_max_torque.is_finite() {
        lim = lim.min(gripper_max_torque);
    }
    lim.max(0.0)
}

#[derive(Debug, Clone)]
struct TeleopSlot {
    active: bool,
    stop_requested: bool,
    ids: Vec<u8>,
    models: Vec<Model>,
    gripper_max_torque: f64,
    feedback_timeout_s: f64,
    hz: u64,
    watchdog_ms: u64,
    max_step_rad: f64,
    last_seq: i64,
    last_rx: Instant,
    q_target: Vec<f64>,
    q_cmd: Vec<f64>,
    q_meas: Vec<f64>,
    tau_ff: Vec<f64>,
    tau_ff_target: Vec<f64>,
    watchdog_tripped: bool,
    fault: Option<String>,
}

impl Default for TeleopSlot {
    fn default() -> Self {
        Self {
            active: false,
            stop_requested: false,
            ids: Vec::new(),
            models: Vec::new(),
            gripper_max_torque: DEFAULT_GRIPPER_MAX_TORQUE_NM,
            feedback_timeout_s: DEFAULT_FEEDBACK_TIMEOUT_S,
            hz: DEFAULT_TELEOP_HZ,
            watchdog_ms: DEFAULT_TELEOP_WATCHDOG_MS,
            max_step_rad: DEFAULT_TELEOP_MAX_STEP_RAD,
            last_seq: -1,
            last_rx: Instant::now(),
            q_target: Vec::new(),
            q_cmd: Vec::new(),
            q_meas: Vec::new(),
            tau_ff: Vec::new(),
            tau_ff_target: Vec::new(),
            watchdog_tripped: false,
            fault: None,
        }
    }
}

const TELEOP_IDLE_ABORT_S: u64 = 10;

fn b601_joint_limits(motor_id: u8) -> (f64, f64) {
    match motor_id {
        1 => (-2.80, 2.80),
        2 => (0.00, 3.14),
        3 => (0.00, 3.14),
        4 => (-1.57, 1.57),
        5 => (-1.57, 1.57),
        6 => (-3.14, 3.14),
        7 => (0.00, 4.90),
        _ => (-MIT_POSITION_LIMIT, MIT_POSITION_LIMIT),
    }
}

fn clamp_teleop_vec(q_prev: &[f64], q_target: &[f64], max_step: f64) -> Vec<f64> {
    let limit = max_step.abs().clamp(0.005, MAX_TELEOP_STEP_RAD);
    q_prev
        .iter()
        .zip(q_target.iter())
        .map(|(p, t)| p + (t - p).clamp(-limit, limit))
        .collect()
}

fn resolve_teleop_gains(
    args: &ServeArgs,
    ids: &[u8],
    models: &[Model],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (kp_base, kp_overrides) = parse_gain_spec(&args.kp_spec, 50.0, MAX_KP, "kp")?;
    let (kd_base, kd_overrides) = parse_gain_spec(&args.kd_spec, 3.0, MAX_KD, "kd")?;
    let mut kp = Vec::with_capacity(ids.len());
    let mut kd = Vec::with_capacity(ids.len());
    for (idx, &id) in ids.iter().enumerate() {
        let model = models[idx];
        let raw_kp = *kp_overrides.get(&id).unwrap_or(&kp_base);
        let raw_kd = *kd_overrides.get(&id).unwrap_or(&kd_base);
        kp.push(raw_kp.clamp(0.0, model.kp));
        kd.push(raw_kd.clamp(0.0, model.kd));
    }
    Ok((kp, kd))
}

fn min_teleop_hz_for_can_watchdog(can_watchdog_ms: u32) -> u64 {
    if can_watchdog_ms == 0 {
        return 10;
    }
    let max_period_ms = u64::from(can_watchdog_ms / 3).max(10);
    ((1000 + max_period_ms - 1) / max_period_ms).clamp(10, 100)
}

#[allow(clippy::too_many_arguments)]
fn run_teleop_loop<T: Transport>(
    bus: T,
    ids: Vec<u8>,
    models: Vec<Model>,
    kp: Vec<f64>,
    kd: Vec<f64>,
    can_watchdog_ms: u32,
    tx_pace_us: u64,
    slot: &Arc<Mutex<TeleopSlot>>,
    wake: &Arc<Condvar>,
    cancel: &AtomicBool,
    lifecycle: Option<(&Arc<Mutex<ControlLifecycle>>, &Arc<Condvar>, u64)>,
    ready_tx: Option<mpsc::SyncSender<Result<Vec<f64>>>>,
) -> Result<()> {
    let min_hz = min_teleop_hz_for_can_watchdog(can_watchdog_ms);
    let (hz, watchdog_ms, max_step_rad, gripper_max_torque, feedback_timeout_s) = {
        let s = slot.lock().unwrap_or_else(|e| e.into_inner());
        let hz = s.hz.clamp(min_hz, 100);
        (
            hz,
            s.watchdog_ms.clamp(100, MAX_TELEOP_WATCHDOG_MS),
            effective_teleop_step(s.max_step_rad, hz),
            s.gripper_max_torque,
            s.feedback_timeout_s,
        )
    };
    let tau_limits: Vec<f64> = ids
        .iter()
        .zip(models.iter())
        .map(|(&id, &m)| teleop_tau_ff_limit(id, m, gripper_max_torque))
        .collect();

    let mut arm = Arm::new(bus, ids.clone(), models.clone(), kp, kd, hz as u32)
        .with_runtime_safety(can_watchdog_ms, tx_pace_us)
        .with_gripper_max_torque(gripper_max_torque);
    if let Err(err) = arm.bring_up_cancellable(cancel) {
        let disable_failed = err.0.contains("torque disable failed");
        let cancelled = (cancel.load(Ordering::SeqCst) || interrupted()) && !arm.is_enabled();
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err(Error::new(err.0.clone())));
        }
        if cancelled && !disable_failed {
            return Ok(());
        }
        return Err(err);
    }
    if let Err(err) = arm.start_telemetry() {
        let final_err = match arm.disable_owned() {
            Ok(()) => err,
            Err(disable_err) => Error::new(format!(
                "{}; torque disable failed: {disable_err}",
                err.0
            )),
        };
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err(Error::new(final_err.0.clone())));
        }
        return Err(final_err);
    }

    let q_seed = arm.start.clone();
    let aborted_at_startup = if let Some((lc_mtx, lc_cv, gen)) = lifecycle {
        let mut lc = lc_mtx.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        if lc.stop_requested
            || lc.shutting_down
            || lc.generation != gen
            || s.stop_requested
            || cancel.load(Ordering::SeqCst)
            || interrupted()
        {
            s.active = false;
            true
        } else {
            s.ids = ids.clone();
            s.models = models.clone();
            s.q_cmd = q_seed.clone();
            s.q_target = q_seed.clone();
            s.q_meas = q_seed.clone();
            s.tau_ff = vec![0.0; ids.len()];
            s.tau_ff_target = vec![0.0; ids.len()];
            s.last_seq = -1;
            s.last_rx = Instant::now();
            s.watchdog_tripped = false;
            s.fault = None;
            s.active = true;
            lc.phase = ControlPhase::Active;
            lc_cv.notify_all();
            false
        }
    } else {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.stop_requested || cancel.load(Ordering::SeqCst) || interrupted() {
            s.active = false;
            true
        } else {
            s.ids = ids.clone();
            s.models = models.clone();
            s.q_cmd = q_seed.clone();
            s.q_target = q_seed.clone();
            s.q_meas = q_seed.clone();
            s.tau_ff = vec![0.0; ids.len()];
            s.tau_ff_target = vec![0.0; ids.len()];
            s.last_seq = -1;
            s.last_rx = Instant::now();
            s.watchdog_tripped = false;
            s.fault = None;
            s.active = true;
            false
        }
    };
    if aborted_at_startup {
        arm.stop_telemetry();
        let disable_res = arm.disable_owned();
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err(Error::new("teleop aborted during startup")));
        }
        if let Err(err) = disable_res {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(format!("teleop startup abort disable failed: {}", err.0));
            return Err(err);
        }
        return Ok(());
    }
    if let Some(tx) = ready_tx {
        let _ = tx.try_send(Ok(q_seed.clone()));
    }

    let period = Duration::try_from_secs_f64(1.0 / hz as f64)
        .unwrap_or(Duration::from_millis(20))
        .min(arm.period);
    let idle_abort = Duration::from_millis(watchdog_ms) + Duration::from_secs(TELEOP_IDLE_ABORT_S);
    let eff_fb_timeout_s = if feedback_timeout_s > 0.0 && feedback_timeout_s.is_finite() {
        Some(feedback_timeout_s.max(3.0 * period.as_secs_f64()))
    } else {
        None
    };
    let loop_t0 = Instant::now();
    let mut rx_seq = vec![0u64; ids.len()];
    let mut rx_at = vec![loop_t0; ids.len()];
    let mut commands_sent = 0usize;
    let mut prev_meas = q_seed;
    let mut pending_jump: Vec<Option<f64>> = vec![None; ids.len()];
    let mut follow_err_ticks: Vec<u32> = vec![0; ids.len()];
    let mut had_fault = false;

    loop {
        let tick_start = Instant::now();
        let (q_next, tau_ff) = {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            if !s.active || s.stop_requested || cancel.load(Ordering::SeqCst) || interrupted() {
                break;
            }
            let elapsed = s.last_rx.elapsed();
            if elapsed >= idle_abort {
                s.watchdog_tripped = true;
                s.active = false;
                break;
            }
            let expired = elapsed >= Duration::from_millis(watchdog_ms);
            s.watchdog_tripped = expired;
            let desired = if expired { s.q_cmd.clone() } else { s.q_target.clone() };
            let next = clamp_teleop_vec(&s.q_cmd, &desired, max_step_rad);
            s.q_cmd = next.clone();
            let n = s.tau_ff.len().min(s.tau_ff_target.len()).min(tau_limits.len());
            for i in 0..n {
                let lim = tau_limits[i];
                if !s.tau_ff[i].is_finite() {
                    s.tau_ff[i] = 0.0;
                }
                if !expired {
                    let raw_target = if s.tau_ff_target[i].is_finite() {
                        s.tau_ff_target[i].clamp(-lim, lim)
                    } else {
                        0.0
                    };
                    let delta = (raw_target - s.tau_ff[i])
                        .clamp(-MAX_TELEOP_TAU_STEP_NM, MAX_TELEOP_TAU_STEP_NM);
                    s.tau_ff[i] = (s.tau_ff[i] + delta).clamp(-lim, lim);
                } else {
                    s.tau_ff[i] = s.tau_ff[i].clamp(-lim, lim);
                }
            }
            (next, s.tau_ff.clone())
        };

        if let Err(err) = arm.command(&q_next, Some(&tau_ff), None, false) {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(err.0);
            s.active = false;
            had_fault = true;
            break;
        }
        commands_sent += 1;

        // Read feedback from the background reader thread when active (via
        // latest_telemetry() so per-motor rx_seq/rx_at freshness is tracked)
        // or strict poll_available otherwise, aborting immediately on faults.
        let fb_res = if arm.telemetry_active {
            if let Some(fault) = arm.bus.reader_fault() {
                arm.hardware_fault = true;
                Err(Error::new(fault))
            } else if let Some(snap) = arm.bus.latest_telemetry() {
                for joint in 0..arm.ids.len() {
                    if snap.rx_seq[joint] > rx_seq[joint] {
                        rx_seq[joint] = snap.rx_seq[joint];
                        if let Some(at) = snap.rx_at[joint] {
                            rx_at[joint] = at;
                        }
                    }
                }
                Ok(snap.states)
            } else {
                // On lock contention (latest_telemetry() == None), never fabricate fresh
                // rx_at/rx_seq from sticky cached latest_states().
                Ok(vec![None; arm.ids.len()])
            }
        } else {
            match arm.bus.poll_available(&arm.ids, &arm.models) {
                Ok(states) => {
                    let now_rx = Instant::now();
                    for (joint, st) in states.iter().enumerate() {
                        if st.is_some() {
                            rx_seq[joint] = rx_seq[joint].saturating_add(1);
                            rx_at[joint] = now_rx;
                        }
                    }
                    Ok(states)
                }
                Err(err) => {
                    arm.hardware_fault = true;
                    Err(err)
                }
            }
        };
        match fb_res {
            Ok(states) => {
                // Per-motor RX freshness enforcement: catch silent RX loss even
                // while TX frames keep succeeding.
                if let Some(limit_s) = eff_fb_timeout_s {
                    if commands_sent > 0 {
                        let mut stale_msg: Option<String> = None;
                        for joint in 0..arm.ids.len() {
                            let age_s = rx_at[joint].elapsed().as_secs_f64();
                            if age_s > limit_s {
                                stale_msg = Some(format!(
                                    "motor {} feedback stale for {:.3} s (rx_seq={}, limit {:.3} s)",
                                    arm.ids[joint], age_s, rx_seq[joint], limit_s
                                ));
                                break;
                            }
                        }
                        if let Some(msg) = stale_msg {
                            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                            s.fault = Some(msg);
                            s.active = false;
                            had_fault = true;
                            break;
                        }
                    }
                }

                let mut q_meas = prev_meas.clone();
                for (idx, st) in states.iter().enumerate() {
                    if let Some(st) = st {
                        // Two-sample glitch filter: ignore isolated 1-tick spikes > 0.25 rad
                        // without permanently latching stale feedback if real motion exceeded 0.25 rad.
                        if (st.position - prev_meas[idx]).abs() <= TELEOP_GLITCH_RAD {
                            q_meas[idx] = st.position;
                            pending_jump[idx] = None;
                        } else if let Some(prev_jump) = pending_jump[idx] {
                            if (st.position - prev_jump).abs() <= TELEOP_GLITCH_RAD {
                                q_meas[idx] = st.position;
                                pending_jump[idx] = None;
                            } else {
                                pending_jump[idx] = Some(st.position);
                            }
                        } else {
                            pending_jump[idx] = Some(st.position);
                        }
                    }
                }
                prev_meas = q_meas.clone();
                let mut follow_fault: Option<String> = None;
                for (idx, (&cmd, &meas)) in q_next.iter().zip(q_meas.iter()).enumerate() {
                    let id = arm.ids.get(idx).copied().unwrap_or((idx + 1) as u8);
                    if id == GRIPPER_ID {
                        continue;
                    }
                    let err = (cmd - meas).abs();
                    if err > TELEOP_MAX_FOLLOW_ERR_RAD {
                        follow_err_ticks[idx] = follow_err_ticks[idx].saturating_add(1);
                        if follow_err_ticks[idx] >= TELEOP_FOLLOW_ERR_TICKS {
                            follow_fault = Some(format!(
                                "joint {id} following error {err:.3} rad exceeded {TELEOP_MAX_FOLLOW_ERR_RAD:.2} rad for {} ticks",
                                follow_err_ticks[idx]
                            ));
                            break;
                        }
                    } else {
                        follow_err_ticks[idx] = 0;
                    }
                }
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                s.q_meas = q_meas;
                if let Some(msg) = follow_fault {
                    s.fault = Some(msg);
                    s.active = false;
                    had_fault = true;
                    break;
                }
            }
            Err(err) => {
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                s.fault = Some(err.0);
                s.active = false;
                had_fault = true;
                break;
            }
        }

        if let Some(rem) = period.checked_sub(tick_start.elapsed()) {
            let s = slot.lock().unwrap_or_else(|e| e.into_inner());
            if s.active
                && !s.stop_requested
                && !cancel.load(Ordering::SeqCst)
                && !interrupted()
            {
                let _ = wake.wait_timeout(s, rem);
            }
        }
    }

    let shutdown_res = if had_fault || arm.hardware_fault {
        // Immediate torque cut on motor fault so a faulting actuator is never ramped.
        arm.stop_telemetry();
        arm.disable_owned()
    } else {
        // Gentle return home holding the current gripper jaw angle (matching agent mode
        // so the heavy arm never drops under gravity and grasped objects aren't dropped).
        if let Some(g) = arm.ids.iter().position(|id| *id == GRIPPER_ID) {
            arm.start[g] = arm.last[g];
        }
        arm.hold_gripper_on_shutdown = true;
        arm.disable_on_shutdown = true;
        let res = arm.shut_down(false, false);
        arm.stop_telemetry();
        res
    };
    drop(arm);

    let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
    s.active = false;
    if let Err(err) = shutdown_res {
        let msg = format!("teleop shutdown/disable failed: {}", err.0);
        s.fault = Some(match s.fault.take() {
            Some(prev) => format!("{prev}; {msg}"),
            None => msg.clone(),
        });
        return Err(Error::new(msg));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlPhase {
    Idle,
    Starting,
    Active,
    Stopping,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlKind {
    Play,
    Teleop,
    Pose,
}

struct ControlLifecycle {
    phase: ControlPhase,
    kind: Option<ControlKind>,
    generation: u64,
    stop_requested: bool,
    shutting_down: bool,
    sigterm_sent: bool,
    child_pid: i32,
    // A pidfd pins the child's identity, so /stop can signal it without the
    // PID-reuse race a bare kill(pid) has between exit and reaping. -1 when
    // unavailable (non-Linux or old kernel); stop() then falls back to kill.
    child_pidfd: i32,
    teleop_cancel: Option<Arc<AtomicBool>>,
    teleop_thread: Option<(u64, thread::JoinHandle<()>)>,
    finished_errors: BTreeMap<u64, String>,
}

impl ControlLifecycle {
    fn store_teleop_thread_for(
        &mut self,
        gen: u64,
        handle: thread::JoinHandle<()>,
    ) -> Option<thread::JoinHandle<()>> {
        if self.generation == gen {
            self.teleop_thread = Some((gen, handle));
            None
        } else {
            Some(handle)
        }
    }

    fn take_teleop_thread_for(&mut self, target_gen: u64) -> Option<thread::JoinHandle<()>> {
        if self.teleop_thread.as_ref().map(|(g, _)| *g) == Some(target_gen) {
            self.teleop_thread.take().map(|(_, h)| h)
        } else {
            None
        }
    }

    fn record_stop_error(&mut self, gen: u64, err: String) {
        self.finished_errors.insert(gen, err);
        while self.finished_errors.len() > 64 {
            if let Some(&oldest) = self.finished_errors.keys().next() {
                self.finished_errors.remove(&oldest);
            } else {
                break;
            }
        }
    }
}

impl Default for ControlLifecycle {
    fn default() -> Self {
        Self {
            phase: ControlPhase::Idle,
            kind: None,
            generation: 0,
            stop_requested: false,
            shutting_down: false,
            sigterm_sent: false,
            child_pid: 0,
            child_pidfd: -1,
            teleop_cancel: None,
            teleop_thread: None,
            finished_errors: BTreeMap::new(),
        }
    }
}

/// RAII guard guaranteeing any claimed `ControlLifecycle` generation always
/// returns to `ControlPhase::Idle` and notifies all `/stop` waiters, even on panic.
struct LifecycleGuard {
    lifecycle: Arc<Mutex<ControlLifecycle>>,
    cv: Arc<Condvar>,
    generation: u64,
    finished: bool,
}

impl LifecycleGuard {
    fn new(
        lifecycle: Arc<Mutex<ControlLifecycle>>,
        cv: Arc<Condvar>,
        generation: u64,
    ) -> Self {
        Self {
            lifecycle,
            cv,
            generation,
            finished: false,
        }
    }

    fn finish(mut self, stop_error: Option<String>) {
        self.complete(stop_error);
        self.finished = true;
    }

    fn complete(&mut self, stop_error: Option<String>) {
        let mut lc = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if lc.generation == self.generation {
            #[cfg(target_os = "linux")]
            {
                if lc.child_pidfd >= 0 {
                    unsafe {
                        libc::close(lc.child_pidfd);
                    }
                    lc.child_pidfd = -1;
                }
            }
            lc.child_pid = 0;
            lc.teleop_cancel = None;
            lc.phase = ControlPhase::Idle;
            lc.kind = None;
            lc.stop_requested = false;
            lc.sigterm_sent = false;
            if let Some(err) = stop_error {
                lc.record_stop_error(self.generation, err);
            }
            self.cv.notify_all();
        }
    }
}

impl Drop for LifecycleGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.complete(Some("control worker panicked before clean shutdown".into()));
        }
    }
}

struct ServerState {
    args: ServeArgs,
    started: Instant,
    lifecycle: Arc<Mutex<ControlLifecycle>>,
    lifecycle_cv: Arc<Condvar>,
    teleop: Arc<Mutex<TeleopSlot>>,
    teleop_wake: Arc<Condvar>,
}

fn is_loopback(listen: &str) -> bool {
    let host = listen.rsplit_once(':').map(|(host, _)| host).unwrap_or(listen);
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host == "localhost" || host == "::1" || host.starts_with("127.")
}

fn serve(mut args: ServeArgs) -> Result<i32> {
    if args.token.is_empty() && !args.token_file.is_empty() {
        // Kept out of argv: /proc/<pid>/cmdline is world-readable on the board.
        args.token = fs::read_to_string(&args.token_file)
            .map_err(|error| Error::new(format!("cannot read {}: {error}", args.token_file)))?
            .trim()
            .to_string();
    }
    if args.token.is_empty() && !is_loopback(&args.listen) && !args.allow_no_token {
        bail!(
            "refusing to listen on {} without a token: pass --token <secret>, \
             bind 127.0.0.1, or --allow-no-token if the network is trusted",
            args.listen
        );
    }

    install_signal_handlers()?;

    let listener = TcpListener::bind(&args.listen).map_err(|error| {
        Error::new(format!(
            "cannot bind {}: {error}\n(is another rebot-edge serve running?)",
            args.listen
        ))
    })?;
    let _ = listener.set_nonblocking(true);

    println!("rebot-edge {} http", env!("CARGO_PKG_VERSION"));
    println!("  listen      : http://{}", args.listen);
    println!("  channel     : {}", args.channel);
    println!(
        "  execute     : {}",
        if args.allow_execute {
            "on (POST /play moves the arm)"
        } else {
            "off (dry run only; start with --allow-execute)"
        }
    );
    println!(
        "  auth        : {}",
        if args.token.is_empty() {
            "none".to_string()
        } else {
            "X-Rebot-Token".to_string()
        }
    );
    println!("  GET  /health   GET /pose   POST /play?dry=1   POST /play   POST /stop   POST /teleop/*");

    let state = Arc::new(ServerState {
        args,
        started: Instant::now(),
        lifecycle: Arc::new(Mutex::new(ControlLifecycle::default())),
        lifecycle_cv: Arc::new(Condvar::new()),
        teleop: Arc::new(Mutex::new(TeleopSlot::default())),
        teleop_wake: Arc::new(Condvar::new()),
    });

    let mut pfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    while !interrupted() {
        pfd.revents = 0;
        let rc = unsafe { libc::poll(&mut pfd, 1, 100) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            eprintln!("http: poll failed: {err}");
            break;
        }
        if rc == 0 {
            continue;
        }
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let prev = LIVE_CONNECTIONS.fetch_add(1, Ordering::SeqCst);
                if prev >= MAX_CONNECTIONS {
                    LIVE_CONNECTIONS.fetch_sub(1, Ordering::SeqCst);
                    eprintln!("http: hard connection limit reached, dropping a request");
                    continue;
                }
                let stop_only = prev >= MAX_NORMAL_CONNECTIONS;
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    let _guard = ConnectionGuard;
                    let mut stream = stream;
                    if let Err(error) =
                        handle_connection_with_mode(&mut stream, &state, stop_only, HEADER_READ_TIMEOUT)
                    {
                        eprintln!("http: {error}");
                    }
                });
            }
            Err(err)
                if err.kind() == io::ErrorKind::Interrupted
                    || err.kind() == io::ErrorKind::WouldBlock =>
            {
                continue;
            }
            Err(error) => eprintln!("http: accept failed: {error}"),
        }
    }

    drop(listener);
    println!("rebot-edge serve: signal received, shutting down active control...");
    let (status, payload) = shutdown_server_state(&state);
    if status != 200 {
        eprintln!("rebot-edge serve: graceful shutdown failed ({status}): {payload}");
        return Ok(EXIT_DISABLE_FAILED);
    }
    Ok(0)
}

fn is_stop_route(method: &str, path: &str) -> bool {
    method == "POST" && (path == "/stop" || path == "/teleop/stop")
}

fn handle_connection_with_mode(
    stream: &mut TcpStream,
    state: &ServerState,
    stop_only: bool,
    header_timeout: Duration,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(header_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let mut reader = BufReader::new(stream.try_clone()?);

    let head = match read_request_head(&mut reader, MAX_BODY_BYTES) {
        Ok(head) => head,
        Err(error) => {
            let status = if error.0.starts_with("body too large") {
                413
            } else if error.0.contains("timed out") || error.0.contains("would block") {
                408
            } else {
                400
            };
            return write_json(stream, status, &serde_json::json!({
                "ok": false,
                "error": error.0,
            }));
        }
    };

    if stop_only && !is_stop_route(&head.method, &head.path) {
        return write_json(stream, 503, &serde_json::json!({
            "ok": false,
            "error": "server busy: reserved connection slots are restricted to POST /stop and POST /teleop/stop",
        }));
    }

    let _ = stream.set_read_timeout(Some(BODY_READ_TIMEOUT));
    let request = match read_request_body(&mut reader, head) {
        Ok(request) => request,
        Err(error) => {
            let status = if error.0.contains("timed out") || error.0.contains("would block") {
                408
            } else {
                400
            };
            return write_json(stream, status, &serde_json::json!({
                "ok": false,
                "error": error.0,
            }));
        }
    };

    let (status, payload) = route(state, &request);
    write_json(stream, status, &payload)
}

fn write_json(stream: &mut TcpStream, status: u16, payload: &serde_json::Value) -> Result<()> {
    let body = serde_json::to_string(payload)?;
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         Cache-Control: no-store\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn map_http_read_error(error: io::Error) -> Error {
    match error.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
            Error::new("request read timed out")
        }
        _ => Error::from(error),
    }
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<String> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(map_http_read_error)?;
    if n > max_bytes {
        bail!("headers too large");
    }
    String::from_utf8(buf).map_err(|_| Error::new("non-UTF-8 HTTP header"))
}

fn read_request_head<R: BufRead>(reader: &mut R, limit: usize) -> Result<RequestHead> {
    let line = read_bounded_line(reader, MAX_HEADER_BYTES)?;
    if line.is_empty() {
        bail!("empty request");
    }
    let mut parts = line.trim_end().split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let target = parts.next().unwrap_or_default().to_string();
    if method.is_empty() || target.is_empty() {
        bail!("malformed request line");
    }

    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path.to_string(), parse_query(query)),
        None => (target, BTreeMap::new()),
    };

    let mut content_length = 0usize;
    let mut token: Option<String> = None;
    let mut header_bytes = line.len();
    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        if remaining == 0 {
            bail!("headers too large");
        }
        let header = read_bounded_line(reader, remaining)?;
        if header.is_empty() {
            bail!("headers ended early");
        }
        header_bytes += header.len();
        if header_bytes > MAX_HEADER_BYTES {
            bail!("headers too large");
        }
        let header = header.trim_end();
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            let value = value.trim();
            match name.trim().to_ascii_lowercase().as_str() {
                "content-length" => {
                    content_length = value.parse().map_err(|_| {
                        Error::new(format!("content-length is not a number: {value}"))
                    })?
                }
                "x-rebot-token" => token = Some(value.to_string()),
                "authorization" => {
                    if let Some(rest) = value.strip_prefix("Bearer ") {
                        token = Some(rest.trim().to_string());
                    }
                }
                _ => {}
            }
        }
    }

    if content_length > limit {
        bail!("body too large: {content_length} bytes (limit {limit})");
    }
    Ok(RequestHead {
        method,
        path,
        query,
        token,
        content_length,
    })
}

fn read_request_body<R: BufRead>(reader: &mut R, head: RequestHead) -> Result<Request> {
    let mut body = vec![0u8; head.content_length];
    if head.content_length > 0 {
        reader.read_exact(&mut body).map_err(map_http_read_error)?;
    }

    Ok(Request {
        method: head.method,
        path: head.path,
        query: head.query,
        token: head.token,
        body,
    })
}

#[cfg(test)]
fn read_request<R: BufRead>(reader: &mut R, limit: usize) -> Result<Request> {
    let head = read_request_head(reader, limit)?;
    read_request_body(reader, head)
}

fn parse_query(text: &str) -> BTreeMap<String, String> {
    let mut query = BTreeMap::new();
    for pair in text.split('&') {
        if let Some((key, value)) = pair.split_once('=') {
            query.insert(percent_decode(key), percent_decode(value));
        }
    }
    query
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// `%2C` and `+` are how a host encodes `,` and a space in a query string; the
/// gain specs (`50,2:150,3:150`) travel that way.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'%' if index + 2 < bytes.len() => {
                match (hex_digit(bytes[index + 1]), hex_digit(bytes[index + 2])) {
                    (Some(high), Some(low)) => {
                        out.push(high * 16 + low);
                        index += 3;
                    }
                    _ => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn authorised(state: &ServerState, request: &Request) -> bool {
    if state.args.token.is_empty() {
        return true;
    }
    match &request.token {
        Some(token) => constant_time_eq(token.as_bytes(), state.args.token.as_bytes()),
        None => false,
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut difference = 0u8;
    for (left, right) in a.iter().zip(b.iter()) {
        difference |= left ^ right;
    }
    difference == 0
}

fn route(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    if request.path == "/health" {
        // Health is open (no token), but only on GET: POST /health is a wrong
        // method, not a free 200. Dispatch the method here so the 405 arm below
        // is not dead code.
        if request.method == "GET" {
            return (200, health(state));
        }
        return (405, serde_json::json!({ "ok": false, "error": "wrong method for this path" }));
    }
    if !authorised(state, request) {
        return (401, serde_json::json!({
            "ok": false,
            "error": "missing or wrong X-Rebot-Token",
        }));
    }

    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/pose") => {
            let pose_guard = {
                let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
                if lc.shutting_down || interrupted() {
                    return (503, serde_json::json!({
                        "ok": false,
                        "error": "server is shutting down",
                    }));
                }
                {
                    let s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
                    if s.active {
                        let q: Vec<f64> = s.q_meas.iter().map(|v| round6(*v)).collect();
                        return (200, serde_json::json!({
                            "ids": s.ids,
                            "q": q,
                            "timestamp": utc_timestamp(),
                            "channel": state.args.channel,
                            "note": "live teleop snapshot (cached feedback)",
                        }));
                    }
                }
                if lc.phase != ControlPhase::Idle {
                    return (409, serde_json::json!({
                        "ok": false,
                        "error": "arm bus is busy (playback or teleop transition in progress)",
                    }));
                }
                lc.generation = lc.generation.saturating_add(1);
                let my_gen = lc.generation;
                lc.phase = ControlPhase::Active;
                lc.kind = Some(ControlKind::Pose);
                lc.stop_requested = false;
                LifecycleGuard::new(
                    Arc::clone(&state.lifecycle),
                    Arc::clone(&state.lifecycle_cv),
                    my_gen,
                )
            };
            let ids = request
                .query
                .get("ids")
                .map(String::as_str)
                .unwrap_or(&state.args.ids_spec);
            let resp = match pose_payload(&state.args.channel, ids) {
                Ok(payload) => (200, payload),
                Err(error) => (503, serde_json::json!({ "ok": false, "error": error.0 })),
            };
            pose_guard.finish(None);
            resp
        }
        ("POST", "/play") => handle_play(state, request),
        ("POST", "/stop") => stop(state),
        ("POST", "/teleop/start") => handle_teleop_start(state, request),
        ("POST", "/teleop/setpoint") => handle_teleop_setpoint(state, request),
        ("POST", "/teleop/stop") => handle_teleop_stop(state),
        ("GET", "/play")
        | ("POST", "/pose")
        | ("GET", "/stop")
        | ("GET", "/teleop/start")
        | ("GET", "/teleop/setpoint")
        | ("GET", "/teleop/stop") => {
            (405, serde_json::json!({ "ok": false, "error": "wrong method for this path" }))
        }
        _ => (404, serde_json::json!({ "ok": false, "error": "no such path" })),
    }
}

fn health(state: &ServerState) -> serde_json::Value {
    let (playing, lc_teleop_active) = {
        let lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        (
            lc.phase != ControlPhase::Idle,
            lc.kind == Some(ControlKind::Teleop) && lc.phase == ControlPhase::Active,
        )
    };
    let teleop_active =
        lc_teleop_active || state.teleop.lock().unwrap_or_else(|e| e.into_inner()).active;
    serde_json::json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "channel": state.args.channel,
        "can_up": can_is_up(&state.args.channel),
        "allow_execute": state.args.allow_execute,
        "gripper_stall_s": state.args.gripper_stall,
        "gripper_max_torque_nm": state.args.gripper_max_torque,
        "max_follow_error_rad": state.args.max_follow_error,
        "playing": playing,
        "teleop_active": teleop_active,
        "uptime_s": state.started.elapsed().as_secs(),
    })
}

fn send_sigterm_locked(lc: &ControlLifecycle) -> std::result::Result<bool, String> {
    let pid = lc.child_pid;
    if pid <= 0 {
        return Ok(false);
    }
    #[cfg(target_os = "linux")]
    {
        let fd = lc.child_pidfd;
        if fd >= 0 {
            let rc = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    fd,
                    libc::SIGTERM,
                    std::ptr::null_mut::<libc::siginfo_t>(),
                    0u32,
                )
            };
            if rc == 0 {
                return Ok(true);
            }
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::ESRCH) {
                // The pidfd pins identity: ESRCH means OUR child already exited,
                // not that the pid was reused.
                return Ok(false);
            }
            // Any other error falls through to the pid fallback below.
        }
    }
    let rc = unsafe { libc::kill(pid, libc::SIGTERM) };
    if rc == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::ESRCH) {
        return Ok(false);
    }
    Err(format!("cannot signal {pid}: {error}"))
}

fn handle_teleop_start(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    if !state.args.allow_execute {
        return (403, serde_json::json!({
            "ok": false,
            "error": "execution is disabled: start the server with --allow-execute",
        }));
    }
    let parsed: serde_json::Value = if request.body.is_empty() {
        serde_json::json!({})
    } else {
        match serde_json::from_slice(&request.body) {
            Ok(v) => v,
            Err(err) => {
                return (400, serde_json::json!({ "ok": false, "error": format!("invalid JSON: {err}") }));
            }
        }
    };
    let ids = match parse_ids(&state.args.ids_spec) {
        Ok(ids) => ids,
        Err(err) => return (500, serde_json::json!({ "ok": false, "error": err.0 })),
    };
    let models = match parse_model_spec(&state.args.model_spec, &state.args.model, &ids) {
        Ok(m) => m,
        Err(err) => return (500, serde_json::json!({ "ok": false, "error": err.0 })),
    };
    let min_hz = min_teleop_hz_for_can_watchdog(state.args.can_watchdog_ms);
    let hz = parsed
        .get("hz")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_TELEOP_HZ)
        .clamp(min_hz, 100);
    let watchdog_ms = parsed
        .get("watchdog_ms")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_TELEOP_WATCHDOG_MS)
        .clamp(100, MAX_TELEOP_WATCHDOG_MS);
    let raw_max_step = parsed
        .get("max_step_rad")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .unwrap_or(DEFAULT_TELEOP_MAX_STEP_RAD);
    let max_step_rad = effective_teleop_step(raw_max_step, hz);
    let (kp, kd) = match resolve_teleop_gains(&state.args, &ids, &models) {
        Ok(gains) => gains,
        Err(err) => return (500, serde_json::json!({ "ok": false, "error": err.0 })),
    };
    {
        let lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if lc.shutting_down || interrupted() {
            return (503, serde_json::json!({
                "ok": false,
                "error": "server is shutting down",
            }));
        }
    }
    if !can_is_up(&state.args.channel) {
        return (503, serde_json::json!({
            "ok": false,
            "error": format!("{} is not UP; bring up the CAN interface before starting teleop", state.args.channel),
        }));
    }

    let (my_gen, cancel, prev_thread) = {
        let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if lc.shutting_down || interrupted() {
            return (503, serde_json::json!({
                "ok": false,
                "error": "server is shutting down",
            }));
        }
        if lc.phase != ControlPhase::Idle {
            return (409, serde_json::json!({
                "ok": false,
                "error": "a trajectory or teleop session is already active; POST /stop first",
            }));
        }
        let prev = lc.teleop_thread.take().map(|(_, h)| h);
        lc.generation = lc.generation.saturating_add(1);
        let gen = lc.generation;
        let cancel = Arc::new(AtomicBool::new(false));
        lc.phase = ControlPhase::Starting;
        lc.kind = Some(ControlKind::Teleop);
        lc.stop_requested = false;
        lc.sigterm_sent = false;
        lc.teleop_cancel = Some(Arc::clone(&cancel));
        {
            // Lock order is strictly lifecycle -> teleop, preventing any
            // startup-vs-stop wipeout of stop_requested.
            let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
            *s = TeleopSlot {
                active: false,
                stop_requested: false,
                ids: ids.clone(),
                models: models.clone(),
                gripper_max_torque: state.args.gripper_max_torque,
                feedback_timeout_s: state.args.feedback_timeout,
                hz,
                watchdog_ms,
                max_step_rad,
                q_target: vec![0.0; ids.len()],
                q_cmd: vec![0.0; ids.len()],
                q_meas: vec![0.0; ids.len()],
                tau_ff: vec![0.0; ids.len()],
                tau_ff_target: vec![0.0; ids.len()],
                ..TeleopSlot::default()
            };
        }
        (gen, cancel, prev)
    };
    if let Some(prev) = prev_thread {
        let _ = prev.join();
    }

    // Check if /stop or server shutdown arrived while joining a previous finished handle.
    {
        let lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if lc.stop_requested
            || lc.shutting_down
            || cancel.load(Ordering::SeqCst)
            || interrupted()
        {
            let shutting_down = lc.shutting_down || interrupted();
            drop(lc);
            let guard = LifecycleGuard::new(
                Arc::clone(&state.lifecycle),
                Arc::clone(&state.lifecycle_cv),
                my_gen,
            );
            guard.finish(None);
            return (503, serde_json::json!({
                "ok": false,
                "error": if shutting_down {
                    "server is shutting down"
                } else {
                    "teleop start aborted by stop"
                },
            }));
        }
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<Vec<f64>>>(1);
    let channel = state.args.channel.clone();
    let can_watchdog_ms = state.args.can_watchdog_ms;
    let tx_pace_us = state.args.tx_pace_us;
    let lifecycle = Arc::clone(&state.lifecycle);
    let lifecycle_cv = Arc::clone(&state.lifecycle_cv);
    let wake = Arc::clone(&state.teleop_wake);
    let slot = Arc::clone(&state.teleop);
    let cancel_t = Arc::clone(&cancel);
    let handle = thread::spawn(move || {
        let guard = LifecycleGuard::new(Arc::clone(&lifecycle), Arc::clone(&lifecycle_cv), my_gen);
        let res = CanBus::open(&channel).and_then(|bus| {
            run_teleop_loop(
                bus,
                ids,
                models,
                kp,
                kd,
                can_watchdog_ms,
                tx_pace_us,
                &slot,
                &wake,
                &cancel_t,
                Some((&lifecycle, &lifecycle_cv, my_gen)),
                Some(ready_tx.clone()),
            )
        });
        let stop_error = match res {
            Ok(()) => None,
            Err(err) => {
                let _ = ready_tx.try_send(Err(Error::new(err.0.clone())));
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                if s.fault.is_none() {
                    s.fault = Some(err.0.clone());
                }
                s.active = false;
                Some(err.0)
            }
        };
        guard.finish(stop_error);
    });
    // Register handle BEFORE waiting on bring-up so a concurrent POST /stop
    // always tracks the thread and never returns 200 while motors are still live.
    // Only store it if our generation is still current; otherwise join immediately.
    let orphaned_handle = {
        let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lc.store_teleop_thread_for(my_gen, handle)
    };
    if let Some(h) = orphaned_handle {
        let _ = h.join();
    }

    let ready_res = ready_rx.recv_timeout(Duration::from_secs(10));
    drop(ready_rx);
    match ready_res {
        Ok(Ok(initial_q)) => {
            let aborted = {
                let lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
                lc.stop_requested
                    || lc.shutting_down
                    || lc.generation != my_gen
                    || lc.phase != ControlPhase::Active
            };
            if aborted {
                let h = {
                    let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
                    lc = state
                        .lifecycle_cv
                        .wait_while(lc, |lc| {
                            lc.phase != ControlPhase::Idle && lc.generation == my_gen
                        })
                        .unwrap_or_else(|e| e.into_inner());
                    lc.take_teleop_thread_for(my_gen)
                };
                if let Some(h) = h {
                    let _ = h.join();
                }
                return (503, serde_json::json!({
                    "ok": false,
                    "error": "teleop start aborted by stop",
                }));
            }
            (200, serde_json::json!({
                "ok": true,
                "arm_kind": "b601",
                "hz": hz,
                "watchdog_ms": watchdog_ms,
                "max_step_rad": max_step_rad,
                "initial_q": initial_q,
            }))
        }
        Ok(Err(err)) => {
            let h = {
                let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
                lc = state
                    .lifecycle_cv
                    .wait_while(lc, |lc| {
                        lc.phase != ControlPhase::Idle && lc.generation == my_gen
                    })
                    .unwrap_or_else(|e| e.into_inner());
                lc.take_teleop_thread_for(my_gen)
            };
            if let Some(h) = h {
                let _ = h.join();
            }
            (503, serde_json::json!({
                "ok": false,
                "error": format!("teleop bring-up failed: {}", err.0),
            }))
        }
        Err(_) => {
            // Cancel bring-up and join the teleop thread BEFORE returning 503
            // so no detached thread can finish enabling motors in the background.
            let h = {
                let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
                if lc.generation == my_gen && lc.phase != ControlPhase::Idle {
                    lc.phase = ControlPhase::Stopping;
                    lc.stop_requested = true;
                    cancel.store(true, Ordering::SeqCst);
                    {
                        let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
                        s.active = false;
                        s.stop_requested = true;
                        state.teleop_wake.notify_all();
                    }
                    lc = state
                        .lifecycle_cv
                        .wait_while(lc, |lc| {
                            lc.phase != ControlPhase::Idle && lc.generation == my_gen
                        })
                        .unwrap_or_else(|e| e.into_inner());
                }
                lc.take_teleop_thread_for(my_gen)
            };
            if let Some(h) = h {
                let _ = h.join();
            }
            (503, serde_json::json!({
                "ok": false,
                "error": "teleop bring-up timed out waiting for CAN motors",
            }))
        }
    }
}

fn resolve_slot_models(state: &ServerState, ids: &[u8], slot_models: &[Model]) -> Vec<Model> {
    if slot_models.len() == ids.len() {
        return slot_models.to_vec();
    }
    let filtered_spec: String = state
        .args
        .model_spec
        .split(',')
        .filter(|part| {
            part.trim()
                .split_once(':')
                .and_then(|(k, _)| k.trim().parse::<u8>().ok())
                .map_or(true, |id| ids.contains(&id))
        })
        .collect::<Vec<_>>()
        .join(",");
    let fallback = model_by_name("rs-00").expect("rs-00 model is built-in");
    parse_model_spec(&filtered_spec, &state.args.model, ids)
        .unwrap_or_else(|_| vec![fallback; ids.len()])
}

fn handle_teleop_setpoint(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    if !state.args.allow_execute {
        return (403, serde_json::json!({
            "ok": false,
            "error": "execution is disabled: start the server with --allow-execute",
        }));
    }
    let parsed: serde_json::Value = match serde_json::from_slice(&request.body) {
        Ok(v) => v,
        Err(err) => return (400, serde_json::json!({ "ok": false, "error": format!("invalid JSON: {err}") })),
    };
    let seq = match parsed.get("seq").and_then(|v| v.as_i64()) {
        Some(n) if n >= 0 => n,
        _ => return (400, serde_json::json!({ "ok": false, "error": "setpoint 'seq' must be a non-negative integer" })),
    };
    let q_arr = match parsed.get("q").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => arr,
        _ => return (400, serde_json::json!({ "ok": false, "error": "setpoint 'q' must be a non-empty float array" })),
    };
    let mut q = Vec::with_capacity(q_arr.len());
    for (i, v) in q_arr.iter().enumerate() {
        match v.as_f64() {
            Some(f) if f.is_finite() => q.push(f),
            _ => return (400, serde_json::json!({ "ok": false, "error": format!("non-finite q[{i}]") })),
        }
    }
    let tau_ff: Option<Vec<f64>> = match parsed.get("tau_ff") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_array() {
            Some(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    match item.as_f64() {
                        Some(f) if f.is_finite() => out.push(f),
                        _ => {
                            return (400, serde_json::json!({
                                "ok": false,
                                "error": format!("non-finite tau_ff[{i}]"),
                            }));
                        }
                    }
                }
                Some(out)
            }
            None => {
                return (400, serde_json::json!({
                    "ok": false,
                    "error": "tau_ff must be an array of finite numbers",
                }));
            }
        },
    };

    let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
    if !s.active {
        return (409, serde_json::json!({
            "ok": false,
            "error": s.fault.clone().unwrap_or_else(|| "teleop is not active; POST /teleop/start first".into()),
            "fault": s.fault,
        }));
    }
    if q.len() != s.q_cmd.len() {
        return (400, serde_json::json!({
            "ok": false,
            "error": format!("expected {} joint angles, got {}", s.q_cmd.len(), q.len()),
        }));
    }
    for (i, &val) in q.iter().enumerate() {
        let id = s.ids.get(i).copied().unwrap_or((i + 1) as u8);
        let (lo, hi) = b601_joint_limits(id);
        if val < lo - LIMIT_TOL || val > hi + LIMIT_TOL {
            return (400, serde_json::json!({
                "ok": false,
                "error": format!("joint {id} angle {val:.3} rad outside [{lo:.2}, {hi:.2}]"),
            }));
        }
    }
    if let Some(ref tau) = tau_ff {
        if tau.len() != s.q_cmd.len() {
            return (400, serde_json::json!({
                "ok": false,
                "error": format!("expected {} tau_ff entries, got {}", s.q_cmd.len(), tau.len()),
            }));
        }
        let models = resolve_slot_models(state, &s.ids, &s.models);
        let fallback_model = model_by_name("rs-00").expect("rs-00 model is built-in");
        let gripper_cap = if s.gripper_max_torque > 0.0 {
            s.gripper_max_torque
        } else {
            state.args.gripper_max_torque
        };
        for (i, &val) in tau.iter().enumerate() {
            let id = s.ids.get(i).copied().unwrap_or((i + 1) as u8);
            let model = models.get(i).copied().unwrap_or(fallback_model);
            let lim = teleop_tau_ff_limit(id, model, gripper_cap);
            if val.abs() > lim + 1e-6 {
                return (400, serde_json::json!({
                    "ok": false,
                    "error": format!("joint {id} tau_ff {val:+.3} Nm exceeds ±{lim:.1} Nm gravity-ff limit"),
                }));
            }
        }
    }
    let dropped = seq <= s.last_seq;
    if !dropped {
        s.last_seq = seq;
        s.last_rx = Instant::now();
        s.q_target = q;
        s.tau_ff_target = match tau_ff {
            Some(tau) => tau,
            None => vec![0.0; s.q_cmd.len()],
        };
        s.watchdog_tripped = false;
    }
    (200, serde_json::json!({
        "ok": true,
        "dropped": dropped,
        "seq": seq,
        "q_cmd": s.q_cmd,
        "q_meas": s.q_meas,
        "watchdog_tripped": s.watchdog_tripped,
        "fault": s.fault,
    }))
}

fn handle_teleop_stop(state: &ServerState) -> (u16, serde_json::Value) {
    stop(state)
}

fn handle_play(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    let dry = request
        .query
        .get("dry")
        .map(|value| value == "1" || value == "true")
        .unwrap_or(false);

    if !dry && !state.args.allow_execute {
        return (403, serde_json::json!({
            "ok": false,
            "error": "execution is disabled: start the server with --allow-execute",
        }));
    }

    let text = match std::str::from_utf8(&request.body) {
        Ok(text) => text,
        Err(_) => return (400, serde_json::json!({
            "ok": false,
            "error": "the body must be UTF-8 JSON",
        })),
    };
    if text.trim().is_empty() {
        return (400, serde_json::json!({
            "ok": false,
            "error": "the body must be the trajectory JSON",
        }));
    }
    let trajectory = match parse_trajectory(Path::new("<http>"), text) {
        Ok(trajectory) => trajectory,
        Err(error) => return (400, serde_json::json!({ "ok": false, "error": error.0 })),
    };
    let filtered_spec: String = state
        .args
        .model_spec
        .split(',')
        .filter(|part| {
            part.trim()
                .split_once(':')
                .and_then(|(k, _)| k.trim().parse::<u8>().ok())
                .map_or(true, |id| trajectory.ids.contains(&id))
        })
        .collect::<Vec<_>>()
        .join(",");
    let models = match parse_model_spec(&filtered_spec, &state.args.model, &trajectory.ids) {
        Ok(models) => models,
        Err(error) => return (400, serde_json::json!({ "ok": false, "error": error.0 })),
    };

    // Validate all client-supplied control parameters against server ceilings
    // and motor model limits BEFORE claiming the bus or spawning a child.
    let resolved_kp = match resolve_play_gain_spec(
        &state.args.kp_spec,
        request.query.get("kp").map(String::as_str),
        50.0,
        MAX_KP,
        &trajectory.ids,
        &models,
        true,
    ) {
        Ok(spec) => spec,
        Err(error) => return (400, serde_json::json!({ "ok": false, "error": error.0 })),
    };
    let resolved_kd = match resolve_play_gain_spec(
        &state.args.kd_spec,
        request.query.get("kd").map(String::as_str),
        3.0,
        MAX_KD,
        &trajectory.ids,
        &models,
        false,
    ) {
        Ok(spec) => spec,
        Err(error) => return (400, serde_json::json!({ "ok": false, "error": error.0 })),
    };
    let resolved_stall_mode = match resolve_play_gripper_stall_mode(
        state.args.gripper_stall_mode,
        request.query.get("gripper_stall_mode").map(String::as_str),
    ) {
        Ok(mode) => mode,
        Err(error) => return (400, serde_json::json!({ "ok": false, "error": error.0 })),
    };
    let gripper_max_torque = match resolve_play_gripper_max_torque(
        state.args.gripper_max_torque,
        request.query.get("gripper_max_torque").map(String::as_str),
    ) {
        Ok(limit) => limit,
        Err(error) => return (400, serde_json::json!({ "ok": false, "error": error.0 })),
    };
    if let Err(error) = check_against_models(&trajectory, &models, 1.0, gripper_max_torque) {
        return (400, serde_json::json!({ "ok": false, "error": error.0 }));
    }

    if let Some(raw_start) = request.query.get("start_at_ms") {
        if !raw_start.trim().is_empty() {
            if let Err((code, msg)) = validate_start_at_ms(raw_start) {
                return (code, serde_json::json!({ "ok": false, "error": msg }));
            }
        }
    }

    let (my_gen, prev_thread) = {
        let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if lc.shutting_down || interrupted() {
            return (503, serde_json::json!({
                "ok": false,
                "error": "server is shutting down",
            }));
        }
        if lc.phase != ControlPhase::Idle {
            return (409, serde_json::json!({
                "ok": false,
                "error": "a trajectory or teleop session is already active; POST /stop first",
            }));
        }
        let prev = lc.teleop_thread.take().map(|(_, h)| h);
        lc.generation = lc.generation.saturating_add(1);
        let gen = lc.generation;
        lc.phase = ControlPhase::Starting;
        lc.kind = Some(ControlKind::Play);
        lc.stop_requested = false;
        lc.sigterm_sent = false;
        lc.child_pid = 0;
        lc.child_pidfd = -1;
        (gen, prev)
    };
    let guard = LifecycleGuard::new(
        Arc::clone(&state.lifecycle),
        Arc::clone(&state.lifecycle_cv),
        my_gen,
    );
    if let Some(prev) = prev_thread {
        let _ = prev.join();
    }

    let (resp, stop_error) = run_child(
        state,
        my_gen,
        text,
        dry,
        request,
        &resolved_kp,
        &resolved_kd,
        resolved_stall_mode,
        gripper_max_torque,
    );
    guard.finish(stop_error);
    resp
}

#[allow(clippy::too_many_arguments)]
fn run_child(
    state: &ServerState,
    generation: u64,
    text: &str,
    dry: bool,
    request: &Request,
    resolved_kp: &str,
    resolved_kd: &str,
    resolved_stall_mode: GripperStallMode,
    gripper_max_torque: f64,
) -> ((u16, serde_json::Value), Option<String>) {
    let path = std::env::temp_dir().join(format!(
        "rebot-play-{}-{}.json",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos())
            .unwrap_or(0)
    ));
    if let Err(error) = fs::write(&path, text) {
        return (
            (500, serde_json::json!({ "ok": false, "error": format!("cannot write {}: {error}", path.display()) })),
            None,
        );
    }

    // The structured log becomes the response's `telemetry` (§5.1). The child
    // writes it after playback, off the realtime loop; the parent reads, thins
    // and forwards it. --check never plays, so it gets no log.
    let log_path = std::env::temp_dir().join(format!(
        "rebot-play-log-{}-{}.json",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos())
            .unwrap_or(0)
    ));

    let executable = match std::env::current_exe() {
        Ok(executable) => executable,
        Err(error) => {
            let _ = fs::remove_file(&path);
            return (
                (500, serde_json::json!({ "ok": false, "error": format!("cannot find my own binary: {error}") })),
                None,
            );
        }
    };

    let mut command = Process::new(executable);
    command.arg(&path);
    command.arg(if dry { "--check" } else { "--execute" });
    command.arg(format!("--channel={}", state.args.channel));
    command.arg(format!("--model={}", state.args.model));
    command.arg(format!("--model-spec={}", state.args.model_spec));
    command.arg(format!("--kp={resolved_kp}"));
    command.arg(format!("--kd={resolved_kd}"));
    command.arg(format!("--ramp={}", state.args.ramp));
    if state.args.max_follow_error > 0.0 {
        command.arg(format!("--max-follow-error={}", state.args.max_follow_error));
    }
    command.arg(format!("--can-watchdog-ms={}", state.args.can_watchdog_ms));
    command.arg(format!("--watchdog-ms={}", state.args.watchdog_ms));
    command.arg(format!("--feedback-timeout={}", state.args.feedback_timeout));
    command.arg(format!("--tx-pace-us={}", state.args.tx_pace_us));
    if state.args.gripper_stall > 0.0 {
        command.arg(format!("--gripper-stall={}", state.args.gripper_stall));
        command.arg(format!("--gripper-stall-mode={}", resolved_stall_mode.as_str()));
    }
    if gripper_max_torque > 0.0 {
        command.arg(format!("--gripper-max-torque={gripper_max_torque:.4}"));
    }
    let disable_grasp_check = !state.args.grasp_check
        || matches!(
            request.query.get("grasp_check").map(String::as_str),
            Some("0" | "false" | "off" | "no")
        );
    if disable_grasp_check {
        command.arg("--no-grasp-check");
    }
    if state.args.stay_enabled {
        command.arg("--stay-enabled");
    }
    if state.args.track {
        command.arg("--track");
    }
    if !dry {
        command.arg(format!("--log={}", log_path.display()));
        if let Some(raw_start) = request.query.get("start_at_ms") {
            let trimmed = raw_start.trim();
            if !trimmed.is_empty() {
                command.arg(format!("--start-at-ms={trimmed}"));
            }
        }
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());

    // Abort cleanly before spawning if server shutdown or /stop arrived during Starting.
    {
        let lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if lc.shutting_down || interrupted() {
            let _ = fs::remove_file(&path);
            return (
                (503, serde_json::json!({
                    "ok": false,
                    "error": "server is shutting down; player not spawned",
                })),
                None,
            );
        }
        if lc.stop_requested || lc.generation != generation {
            let _ = fs::remove_file(&path);
            return (
                (200, serde_json::json!({
                    "ok": true,
                    "executed": false,
                    "stopped": true,
                    "output": "",
                    "note": "stopped before player spawned",
                })),
                None,
            );
        }
    }

    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&path);
            return (
                (500, serde_json::json!({ "ok": false, "error": format!("cannot start the player: {error}") })),
                None,
            );
        }
    };
    // Open the pidfd before publishing the pid under the lifecycle lock, so a
    // published child always has its pidfd set (or -1 if the kernel lacks pidfd).
    #[cfg(target_os = "linux")]
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, child.id() as i32, 0u32) } as i32;
    {
        let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(target_os = "linux")]
        {
            lc.child_pidfd = pidfd;
        }
        lc.child_pid = child.id() as i32;
        if lc.stop_requested || lc.shutting_down || interrupted() {
            lc.phase = ControlPhase::Stopping;
            lc.stop_requested = true;
            if !lc.sigterm_sent {
                let _ = send_sigterm_locked(&lc);
                lc.sigterm_sent = true;
            }
        } else {
            lc.phase = ControlPhase::Active;
        }
        state.lifecycle_cv.notify_all();
    }

    let output = child.wait_with_output();
    let was_stopped = {
        // Close the pidfd and clear the pid under the lifecycle lock so stop()
        // never signals a stale pid after reaping.
        let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(target_os = "linux")]
        {
            if lc.child_pidfd >= 0 {
                unsafe {
                    libc::close(lc.child_pidfd);
                }
                lc.child_pidfd = -1;
            }
        }
        lc.child_pid = 0;
        lc.stop_requested
    };
    let _ = fs::remove_file(&path);
    // Read the log even when the player aborted: the abort/stall fields are
    // exactly what the caller needs then. A missing or torn log costs the
    // telemetry, never the playback result.
    let telemetry = if dry { None } else { read_play_log(&log_path) };
    if !dry {
        let _ = fs::remove_file(&log_path);
    }

    let output = match output {
        Ok(output) => output,
        Err(error) => {
            let msg = format!("the player did not finish: {error}");
            return (
                (500, serde_json::json!({ "ok": false, "error": msg })),
                Some(msg),
            );
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    let stop_error = if dry {
        None
    } else {
        match output.status.code() {
            Some(EXIT_DISABLE_FAILED) => Some(if stderr.trim().is_empty() {
                "player failed to disable motor torque".to_string()
            } else {
                format!("player failed to disable motor torque: {}", stderr.trim())
            }),
            None => Some("player terminated abnormally by signal; motor torque state unverified".to_string()),
            _ => None,
        }
    };

    let (status, mut payload) = if was_stopped {
        if let Some(err) = &stop_error {
            (500, serde_json::json!({
                "ok": false,
                "executed": false,
                "stopped": true,
                "error": err,
                "output": stdout,
            }))
        } else {
            (200, serde_json::json!({
                "ok": true,
                "executed": false,
                "stopped": true,
                "output": stdout,
                "note": "SIGTERM sent: the player ramped home and dropped torque",
            }))
        }
    } else if output.status.code() == Some(EXIT_GRASP_MISSED) {
        let reason = telemetry
            .as_ref()
            .and_then(|t| t.get("abort"))
            .and_then(|a| a.get("reason"))
            .and_then(|r| r.as_str())
            .unwrap_or("grasp missed (motor-7 proprioception)")
            .to_string();
        println!("grasp missed (exit {EXIT_GRASP_MISSED}): {reason}");
        (200, serde_json::json!({
            "ok": false,
            "executed": false,
            "stopped": true,
            "grasp_missed": true,
            "error": reason,
            "output": stdout,
        }))
    } else if output.status.success() {
        (200, serde_json::json!({
            "ok": true,
            "executed": !dry,
            "output": stdout,
        }))
    } else {
        let code = output.status.code().unwrap_or(-1);
        // The child's output is piped, so without this the journal has no
        // record of the fault at all. Print it: the abort line, the return
        // ramp and any cleanup warning are the bench's evidence trail.
        println!("player failed (exit {code}); output follows:\n{stdout}{stderr}");
        (500, serde_json::json!({
            "ok": false,
            "exit_code": code,
            "error": if stderr.trim().is_empty() { format!("the player exited with {code}") } else { stderr.trim().to_string() },
            "output": stdout,
        }))
    };
    if let Some(telemetry) = telemetry {
        payload["telemetry"] = telemetry;
    }
    ((status, payload), stop_error)
}

/// Parse the child's `rebot-trajectory-log` and thin its samples for the wire.
/// None on any read/parse failure: telemetry is evidence, not a gate.
fn read_play_log(path: &Path) -> Option<serde_json::Value> {
    let text = fs::read_to_string(path).ok()?;
    let mut payload: serde_json::Value = serde_json::from_str(&text).ok()?;
    if let Some(samples) = payload.get("samples").and_then(|value| value.as_array()) {
        let thinned = downsample_samples(samples, TELEMETRY_MAX_SAMPLES);
        payload["samples"] = serde_json::Value::Array(thinned);
    }
    Some(payload)
}

/// The wire budget for /play telemetry. Hold-window samples are exempt: they
/// are the measurement points the host's oracle averages (§5.1).
const TELEMETRY_MAX_SAMPLES: usize = 2000;

/// Keep every sample inside a hold window (arm command constant across
/// consecutive samples) and thin the rest uniformly to `limit`. First and last
/// survive for context. If the holds alone exceed the budget they still all
/// survive: the budget yields to the evidence. Mirrors oracle.downsample on
/// the host.
fn downsample_samples(samples: &[serde_json::Value], limit: usize) -> Vec<serde_json::Value> {
    let count = samples.len();
    if count <= limit {
        return samples.to_vec();
    }
    let mut keep = vec![false; count];
    let mut start = 0;
    for index in 1..=count {
        let same = index < count
            && same_arm_cmd(samples[index].get("cmd"), samples[index - 1].get("cmd"));
        if same {
            continue;
        }
        if index - start >= 2 {
            for slot in start..index {
                keep[slot] = true;
            }
        }
        start = index;
    }
    keep[0] = true;
    keep[count - 1] = true;
    let kept = keep.iter().filter(|flag| **flag).count();
    if kept < limit {
        let free: Vec<usize> = (0..count).filter(|index| !keep[*index]).collect();
        let budget = limit - kept;
        for step in 0..budget {
            keep[free[step * free.len() / budget]] = true;
        }
    }
    samples
        .iter()
        .enumerate()
        .filter(|(index, _)| keep[*index])
        .map(|(_, sample)| sample.clone())
        .collect()
}

/// A hold is constant in joints 1-6: the gripper (motor 7) actuates right
/// through a marker hold -- the grasp cycle, not motion -- so comparing all
/// seven would find no holds at all in a pick sequence. Short commands
/// (arm-only logs) compare in full. Mirrors oracle._same_cmd on the host.
fn same_arm_cmd(a: Option<&serde_json::Value>, b: Option<&serde_json::Value>) -> bool {
    let (a, b) = match (a.and_then(|v| v.as_array()), b.and_then(|v| v.as_array())) {
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    a.iter().zip(b.iter()).take(6).all(|(x, y)| x == y)
}

fn stop(state: &ServerState) -> (u16, serde_json::Value) {
    stop_inner(state, true)
}

fn shutdown_server_state(state: &ServerState) -> (u16, serde_json::Value) {
    {
        let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lc.shutting_down = true;
        state.lifecycle_cv.notify_all();
    }
    stop_inner(state, false)
}

fn stop_inner(state: &ServerState, check_allow_execute: bool) -> (u16, serde_json::Value) {
    if check_allow_execute && !state.args.allow_execute {
        return (403, serde_json::json!({
            "ok": false,
            "error": "execution is disabled: start the server with --allow-execute",
        }));
    }

    let mut lc = state.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
    if lc.phase == ControlPhase::Idle {
        let was_teleop = {
            let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
            let active = s.active;
            s.active = false;
            s.stop_requested = true;
            state.teleop_wake.notify_all();
            active
        };
        let (leftover_err, leftover) = match lc.teleop_thread.take() {
            Some((gen, h)) => (lc.finished_errors.get(&gen).cloned(), Some(h)),
            None => (None, None),
        };
        drop(lc);
        let (joined, panicked) = if let Some(h) = leftover {
            (true, h.join().is_err())
        } else {
            (false, false)
        };
        if let Some(err) = leftover_err {
            return (500, serde_json::json!({
                "ok": false,
                "stopping": true,
                "error": err,
            }));
        }
        if panicked {
            return (500, serde_json::json!({
                "ok": false,
                "stopping": true,
                "error": "teleop worker panicked before torque disable could be verified",
            }));
        }
        if was_teleop || joined {
            return (200, serde_json::json!({
                "ok": true,
                "stopping": true,
                "note": "teleop stopped",
            }));
        }
        return (200, serde_json::json!({
            "ok": true,
            "stopping": false,
            "note": "nothing is playing",
        }));
    }

    let target_gen = lc.generation;
    let kind = lc.kind;
    let pid = lc.child_pid;
    lc.phase = ControlPhase::Stopping;
    lc.stop_requested = true;

    match kind {
        Some(ControlKind::Teleop) => {
            if let Some(cancel) = lc.teleop_cancel.as_ref() {
                cancel.store(true, Ordering::SeqCst);
            }
            let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
            s.active = false;
            s.stop_requested = true;
            state.teleop_wake.notify_all();
        }
        Some(ControlKind::Play) => {
            if lc.child_pid > 0 && !lc.sigterm_sent {
                match send_sigterm_locked(&lc) {
                    Ok(_) => {
                        lc.sigterm_sent = true;
                    }
                    Err(err) => {
                        return (500, serde_json::json!({
                            "ok": false,
                            "error": err,
                        }));
                    }
                }
            }
        }
        Some(ControlKind::Pose) | None => {}
    }

    // Block EVERY concurrent /stop caller until the stopped generation reaches
    // ControlPhase::Idle (child reaped / teleop disabled and exited).
    lc = state
        .lifecycle_cv
        .wait_while(lc, |lc| {
            lc.phase != ControlPhase::Idle && lc.generation == target_gen
        })
        .unwrap_or_else(|e| e.into_inner());

    let stop_error = lc.finished_errors.get(&target_gen).cloned();
    let thread_to_join = lc.take_teleop_thread_for(target_gen);
    drop(lc);

    if let Some(h) = thread_to_join {
        let _ = h.join();
    }

    if let Some(err) = stop_error {
        return (500, serde_json::json!({
            "ok": false,
            "stopping": true,
            "error": err,
        }));
    }

    match kind {
        Some(ControlKind::Teleop) => (200, serde_json::json!({
            "ok": true,
            "stopping": true,
            "note": "teleop stopped",
        })),
        Some(ControlKind::Play) => {
            if pid > 0 {
                (200, serde_json::json!({ "ok": true, "stopping": true, "pid": pid }))
            } else {
                (200, serde_json::json!({
                    "ok": true,
                    "stopping": true,
                    "note": "playback stopped",
                }))
            }
        }
        Some(ControlKind::Pose) | None => (200, serde_json::json!({
            "ok": true,
            "stopping": false,
            "note": "nothing is playing",
        })),
    }
}

// --------------------------------------------------------------------------- //
// Entry point
// --------------------------------------------------------------------------- //

fn main() {
    let code = match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error}");
            1
        }
    };
    std::process::exit(code);
}

fn run() -> Result<i32> {
    let command = parse_args(std::env::args().skip(1).collect())?;
    let args = match command {
        Command::Help => {
            print!("{USAGE}");
            return Ok(0);
        }
        Command::Version => {
            println!("rebot-edge {}", env!("CARGO_PKG_VERSION"));
            return Ok(0);
        }
        Command::Dump(args) => return dump_joints(&args.channel, &args.ids_spec),
        Command::Serve(args) => return serve(*args),
        Command::Run(args) => *args,
    };

    let trajectory = load_trajectory(&args.trajectory)?;
    let models = parse_model_spec(&args.model_spec, &args.model, &trajectory.ids)?;
    check_against_models(
        &trajectory,
        &models,
        args.speed.clamp(0.1, 5.0),
        args.gripper_max_torque,
    )?;

    let (kp_base, kp_overrides) = parse_gain_spec(&args.kp_spec, 50.0, MAX_KP, "kp")?;
    let (kd_base, kd_overrides) = parse_gain_spec(&args.kd_spec, 3.0, MAX_KD, "kd")?;
    let kp: Vec<f64> = trajectory
        .ids
        .iter()
        .map(|id| *kp_overrides.get(id).unwrap_or(&kp_base))
        .collect();
    let kd: Vec<f64> = trajectory
        .ids
        .iter()
        .map(|id| *kd_overrides.get(id).unwrap_or(&kd_base))
        .collect();
    validate_gains_against_models(&trajectory.ids, &models, &kp, &kd)?;

    let bound = trajectory
        .raw
        .sag_compensation
        .as_ref()
        .or(trajectory.raw.trim.as_ref());
    let mismatched = find_kp_mismatch(&trajectory.ids, &kp, bound);

    banner(&trajectory, &args, &models, &kp, &mismatched)?;

    if !mismatched.is_empty() {
        let detail = mismatched
            .iter()
            .map(|id| {
                let index = trajectory
                    .ids
                    .iter()
                    .position(|candidate| candidate == id)
                    .unwrap();
                let bound_kp = bound_kp_map(bound.unwrap());
                format!(
                    "joint {id}: file {:.1}, playing {:.1}",
                    bound_kp[id], kp[index]
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        if !args.allow_kp_mismatch {
            bail!(
                "this trajectory was corrected for a different kp ({detail}).\n\
                 The offset is tau/kp, so replaying it at another gain either \
                 under- or overshoots; at a softer kp the arm climbs above the \
                 plan. Play it with the same --kp, or pass --allow-kp-mismatch if \
                 you want the difference."
            );
        }
        println!("  warning   : playing a sag-compensated file at a different kp ({detail})");
    }

    if args.check {
        println!("\nCheck complete - the file is valid; no CAN access and no frames sent.");
        return Ok(0);
    }

    if !can_is_up(&args.channel) {
        bail!(
            "{} is not UP. Bring it up first:\n  \
             sudo systemctl start can0-setup.service\n  \
             ip -details link show {}",
            args.channel,
            args.channel
        );
    }

    let bus = CanBus::open(&args.channel)?;
    let mut arm = Arm::new(
        bus,
        trajectory.ids.clone(),
        models,
        kp.clone(),
        kd.clone(),
        trajectory.hz,
    )
    .with_runtime_safety(args.can_watchdog_ms, args.tx_pace_us)
    .with_gripper_max_torque(args.gripper_max_torque);
    let _ = read_drift(&mut arm, &trajectory)?;

    if !args.execute {
        println!("\nDry run complete - no frames sent. Re-run with --execute to move.");
        return Ok(0);
    }

    install_signal_handlers()?;

    let kp_map: BTreeMap<String, f64> = trajectory
        .ids
        .iter()
        .zip(&kp)
        .map(|(id, gain)| (id.to_string(), *gain))
        .collect();
    let kd_map: BTreeMap<String, f64> = trajectory
        .ids
        .iter()
        .zip(&kd)
        .map(|(id, gain)| (id.to_string(), *gain))
        .collect();

    let mut logged: Vec<LogSample> = Vec::new();
    let mut notes = LogNotes::default();
    let outcome = play(&mut arm, &trajectory, &args, &mut logged, &mut notes);

    let stay_enabled = args.stay_enabled && matches!(outcome, Ok(0));
    let shutdown = arm.shut_down(stay_enabled, args.track);
    let expect_stay_enabled = stay_enabled
        && !arm.hardware_fault
        && !arm.disable_on_shutdown
        && !interrupted()
        && shutdown.is_ok();
    let disable_failed = shutdown.is_err()
        || (!expect_stay_enabled && arm.is_enabled())
        || matches!(&outcome, Err(error) if error.0.contains("torque disable failed"));
    if let Err(error) = &shutdown {
        eprintln!("error: cleanup did not finish: {error}");
        println!("  warning: cleanup did not finish: {error}");
    }
    println!("Disconnected.");

    // Write the playback log only AFTER motors have been safely parked/disabled
    // so slow SD/disk I/O never stalls the process while torque is energized and
    // risks tripping the 500 ms CAN watchdog.
    if let Some(path) = &args.log {
        if log_has_evidence(&logged, &notes) {
            if let Err(error) = write_log(path, &trajectory, &args, &kp_map, &kd_map, &logged,
                                          &notes) {
                println!("  warning: cannot write the log: {error}");
            }
        }
    }

    // A failed cleanup owns the exit status when playback itself succeeded:
    // systemd/scripting must not see success with torque possibly still on,
    // and EXIT_DISABLE_FAILED lets `serve` return HTTP 500 from POST /stop.
    if disable_failed {
        if let Err(error) = &outcome {
            eprintln!("error: {error}");
        }
        return Ok(EXIT_DISABLE_FAILED);
    }
    outcome
}

// --------------------------------------------------------------------------- //
// Tests
// --------------------------------------------------------------------------- //

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn model(name: &str) -> Model {
        model_by_name(name).unwrap()
    }

    #[test]
    fn mit_frames_match_python_reference() {
        // Golden vectors for the RobStride MIT-mode packing formulas.
        let cases: [(&str, u8, f64, f64, f64, f64, f64, u32, [u8; 8]); 5] = [
            (
                "rs-00",
                4,
                0.25,
                50.0,
                3.0,
                0.0,
                2.5,
                0x0192_D104,
                [0x82, 0x8a, 0x7f, 0xff, 0x19, 0x99, 0x99, 0x99],
            ),
            (
                "rs-06",
                2,
                -0.5,
                150.0,
                10.0,
                0.0,
                -3.0,
                0x0179_9802,
                [0x7a, 0xe7, 0x7f, 0xff, 0x07, 0xae, 0x19, 0x99],
            ),
            (
                "rs-00",
                7,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0x017F_FF07,
                [0x7f, 0xff, 0x7f, 0xff, 0x00, 0x00, 0x00, 0x00],
            ),
            (
                "rs-00",
                1,
                20.0,
                1e9,
                1e9,
                0.0,
                1e9,
                0x01FF_FE01,
                [0xff, 0xfe, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff],
            ),
            (
                "rs-06",
                3,
                -13.0,
                -5.0,
                -5.0,
                0.0,
                -100.0,
                0x0100_0003,
                [0x00, 0x00, 0x7f, 0xff, 0x00, 0x00, 0x00, 0x00],
            ),
        ];

        for (name, id, position, kp, kd, velocity, torque, expected_id, expected_data) in cases {
            let (frame_id, data) = mit_frame(model(name), id, position, kp, kd, velocity, torque);
            assert_eq!(frame_id, expected_id, "id for {name} {id}");
            assert_eq!(data, expected_data, "data for {name} {id}");
        }
    }

    #[test]
    fn ext_id_layout_matches_the_sdk() {
        assert_eq!(ext_id(COMM_OPERATION_CONTROL, 0x7FFF, 7), 0x017F_FF07);
        assert_eq!(ext_id(COMM_ENABLE, 0xFF, 4), 0x0300_FF04);
    }

    #[test]
    fn status_decoding_matches_the_python_player() {
        let data = [0x40, 0x00, 0x3f, 0xff, 0xff, 0x00, 0x00, 0xfa];
        let state = decode_status(model("rs-00"), &data).unwrap();
        assert!((state.position - -6.282_993_553_729_249).abs() < 1e-12);
        assert!((state.velocity - -25.000_762_962_736_9).abs() < 1e-12);
        assert!((state.torque - 16.868_221_076_082_644).abs() < 1e-12);
        assert!((state.temperature - 25.0).abs() < 1e-12);
    }

    #[test]
    fn gain_spec_parses_base_and_overrides() {
        let (base, overrides) = parse_gain_spec("50,2:150,3:150", 50.0, 150.0, "kp").unwrap();
        assert_eq!(base, 50.0);
        assert_eq!(overrides[&2], 150.0);
        assert_eq!(overrides[&3], 150.0);

        let (base, overrides) = parse_gain_spec("20", 50.0, 150.0, "kp").unwrap();
        assert_eq!(base, 20.0);
        assert!(overrides.is_empty());

        let (base, _) = parse_gain_spec("", 50.0, 150.0, "kp").unwrap();
        assert_eq!(base, 50.0);

        // Invalid, negative, over-ceiling, or duplicate gains are rejected
        // upfront rather than silently clamped or overwritten.
        assert!(parse_gain_spec("1e9", 50.0, 150.0, "kp").is_err());
        assert!(parse_gain_spec("-1", 50.0, 150.0, "kp").is_err());
        assert!(parse_gain_spec("50,2:200", 50.0, 150.0, "kp").is_err());
        assert!(parse_gain_spec("50,2:-5", 50.0, 150.0, "kp").is_err());
        assert!(parse_gain_spec("50,2:100,2:120", 50.0, 150.0, "kp").is_err());
        assert!(parse_gain_spec("50,60", 50.0, 150.0, "kp").is_err());
    }

    #[test]
    fn model_spec_defaults_and_overrides() {
        let ids = [1u8, 2, 3, 4];
        let models = parse_model_spec(DEFAULT_MODEL_SPEC, "rs-00", &ids).unwrap();
        assert_eq!(models[0].name, "rs-06");
        assert_eq!(models[2].name, "rs-06");
        assert_eq!(models[3].name, "rs-00");

        let models = parse_model_spec("", "rs-00", &ids).unwrap();
        assert!(models.iter().all(|model| model.name == "rs-00"));

        assert!(parse_model_spec("1:rs-99", "rs-00", &ids).is_err());
        assert!(parse_model_spec("9:rs-06", "rs-00", &ids).is_err());
    }

    #[test]
    fn fixture_trajectory_loads() {
        let text = include_str!("../testdata/mini_trajectory.json");
        let trajectory = parse_trajectory(Path::new("mini_trajectory.json"), text).unwrap();
        assert_eq!(trajectory.ids, vec![1, 2]);
        assert_eq!(trajectory.hz, 10);
        assert!(trajectory.has_tau);
        assert!((trajectory.peak_tau - 0.5).abs() < 1e-12);
        assert!(trajectory.has_v);
        assert!((trajectory.peak_v - 0.5).abs() < 1e-12);
        assert_eq!(trajectory.raw.waypoints.len(), 4);
        assert!((trajectory.start[0] - 0.0).abs() < 1e-12);
        assert!((trajectory.last_t - 0.3).abs() < 1e-12);
    }

    fn parse_inline(json: &str) -> Result<Trajectory> {
        parse_trajectory(Path::new("inline.json"), json)
    }

    #[test]
    fn control_hz_accepts_high_rate_trajectories() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 100,
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.01, "q": [0.001]},
                {"t": 0.02, "q": [0.002]}
            ]
        }"#;
        assert_eq!(parse_inline(json).unwrap().hz, 100);

        // Above the ceiling the file is clamped, not rejected.
        let fast = json.replace("\"control_hz\": 100", "\"control_hz\": 300");
        assert_eq!(parse_inline(&fast).unwrap().hz, MAX_HZ as u32);
    }

    #[test]
    fn rejects_wrong_format() {
        let error = parse_inline(r#"{"format":"something-else","ids":[1],"waypoints":[]}"#)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("not a rebot-joint-trajectory file"),
            "{error}"
        );
    }

    #[test]
    fn rejects_non_monotonic_times() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [
                {"t": 0.1, "q": [0.0]},
                {"t": 0.0, "q": [0.01]}
            ]
        }"#;
        assert!(parse_inline(json)
            .unwrap_err()
            .to_string()
            .contains("not monotonic"));
    }

    #[test]
    fn rejects_short_q_vectors() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1, 2], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.1, "q": [0.0, 0.0]}
            ]
        }"#;
        assert!(parse_inline(json)
            .unwrap_err()
            .to_string()
            .contains("1 values for 2 motors"));
    }

    #[test]
    fn rejects_tau_present_on_only_some_waypoints() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0], "tau": [0.0]},
                {"t": 0.1, "q": [0.01]}
            ]
        }"#;
        assert!(parse_inline(json)
            .unwrap_err()
            .to_string()
            .contains("some waypoints"));
    }

    #[test]
    fn rejects_a_limit_violation() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "limits": [[-1.0, 1.0]],
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.1, "q": [1.5]}
            ]
        }"#;
        assert!(parse_inline(json)
            .unwrap_err()
            .to_string()
            .contains("leaves its limit"));
    }

    #[test]
    fn rejects_omitted_or_widened_limits_beyond_hardware_bounds() {
        // Omitting `limits` must still enforce b601_joint_limits (motor 1: [-2.80, 2.80]).
        let omitted = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [2.7]},
                {"t": 0.1, "q": [3.2]}
            ]
        }"#;
        assert!(parse_inline(omitted)
            .unwrap_err()
            .to_string()
            .contains("leaves its hardware limit"));

        // Widening `limits` must not bypass b601_joint_limits.
        let widened = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "limits": [[-10.0, 10.0]],
            "waypoints": [
                {"t": 0.0, "q": [2.7]},
                {"t": 0.1, "q": [3.2]}
            ]
        }"#;
        assert!(parse_inline(widened)
            .unwrap_err()
            .to_string()
            .contains("leaves its hardware limit"));

        // Negative angle on motor 2 (hardware lower bound 0.00) is rejected.
        let neg_j2 = r#"{
            "format": "rebot-joint-trajectory", "ids": [2], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.1, "q": [-0.3]}
            ]
        }"#;
        assert!(parse_inline(neg_j2)
            .unwrap_err()
            .to_string()
            .contains("leaves its hardware limit"));

        // Gripper motor 7 tolerates small closed-stop zero drift [-0.10, 5.00]
        // matching plan_to_target, but still rejects out-of-envelope values.
        let ok_gripper = r#"{
            "format": "rebot-joint-trajectory", "ids": [7], "control_hz": 30,
            "limits": [[-0.1, 5.0]],
            "waypoints": [
                {"t": 0.0, "q": [-0.05]},
                {"t": 0.1, "q": [0.20]}
            ]
        }"#;
        assert!(parse_inline(ok_gripper).is_ok());
        let bad_gripper = r#"{
            "format": "rebot-joint-trajectory", "ids": [7], "control_hz": 30,
            "limits": [[-1.0, 8.0]],
            "waypoints": [
                {"t": 0.0, "q": [4.9]},
                {"t": 0.1, "q": [5.3]}
            ]
        }"#;
        assert!(parse_inline(bad_gripper)
            .unwrap_err()
            .to_string()
            .contains("leaves its hardware limit"));
    }

    #[test]
    fn rejects_a_step_above_the_sanity_limit() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.1, "q": [0.6]}
            ]
        }"#;
        assert!(parse_inline(json)
            .unwrap_err()
            .to_string()
            .contains("sanity limit"));
    }

    #[test]
    fn rejects_angles_outside_the_mit_range() {
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [12.7]},
                {"t": 0.1, "q": [12.8]}
            ]
        }"#;
        assert!(parse_inline(json)
            .unwrap_err()
            .to_string()
            .contains("outside the MIT frame"));
    }

    #[test]
    fn cli_parses_the_python_flags() {
        let command = parse_args(
            [
                "traj.json",
                "--channel",
                "can1",
                "--kp=50,2:150",
                "--speed",
                "0.5",
                "--execute",
                "--fast-frames",
                "--log",
                "run.json",
            ]
            .iter()
            .map(|value| value.to_string())
            .collect(),
        )
        .unwrap();
        let Command::Run(args) = command else {
            panic!("expected Run");
        };
        assert_eq!(args.channel, "can1");
        assert_eq!(args.kp_spec, "50,2:150");
        assert!((args.speed - 0.5).abs() < 1e-12);
        assert!(args.execute);
        assert_eq!(args.log.as_deref(), Some(Path::new("run.json")));
    }

    fn wire_sample(t: f64, cmd: f64) -> serde_json::Value {
        serde_json::json!({"t": t, "cmd": [cmd], "meas": [cmd - 0.01]})
    }

    #[test]
    fn downsample_keeps_every_hold_window_sample() {
        // 5000 samples, two holds: [1000, 1100) and [3000, 3050).
        let mut samples = Vec::new();
        for index in 0..5000 {
            let cmd = if (1000..1100).contains(&index) {
                0.5
            } else if (3000..3050).contains(&index) {
                -0.25
            } else {
                index as f64 * 0.001
            };
            samples.push(wire_sample(index as f64 * 0.02, cmd));
        }
        let thinned = downsample_samples(&samples, 2000);
        assert!(thinned.len() <= 2000, "{} samples", thinned.len());
        let times: Vec<f64> = thinned
            .iter()
            .map(|sample| sample["t"].as_f64().unwrap())
            .collect();
        for index in (1000..1100).chain(3000..3050) {
            let t = index as f64 * 0.02;
            assert!(times.contains(&t), "hold sample {index} was dropped");
        }
        assert_eq!(times.first(), Some(&0.0));
        assert_eq!(times.last(), Some(&(4999.0 * 0.02)));
        assert!(times.windows(2).all(|pair| pair[0] < pair[1]), "order");
    }

    #[test]
    fn downsample_leaves_a_small_log_alone() {
        let samples: Vec<_> = (0..10).map(|i| wire_sample(i as f64, 0.0)).collect();
        assert_eq!(downsample_samples(&samples, 2000), samples);
    }

    #[test]
    fn downsample_holds_win_over_the_budget() {
        // One hold longer than the whole budget: every sample still survives.
        let samples: Vec<_> = (0..3000).map(|i| wire_sample(i as f64, 0.7)).collect();
        let thinned = downsample_samples(&samples, 2000);
        assert_eq!(thinned.len(), 3000);
    }

    #[test]
    fn downsample_keeps_holds_through_a_gripper_ramp() {
        // A marker hold: joints 1-6 constant while motor 7 (the gripper) ramps
        // through the grasp cycle. The hold samples must survive the budget.
        let mut samples = Vec::new();
        for index in 0..5000 {
            let mut cmd = vec![serde_json::json!(index as f64 * 0.001); 7];
            if (1000..1100).contains(&index) {
                for slot in cmd.iter_mut().take(6) {
                    *slot = serde_json::json!(0.5);
                }
                cmd[6] = serde_json::json!(2.0 + 0.01 * (index - 1000) as f64);
            }
            samples.push(serde_json::json!({
                "t": index as f64 * 0.02, "cmd": cmd, "meas": cmd,
            }));
        }
        let thinned = downsample_samples(&samples, 2000);
        assert!(thinned.len() <= 2000, "{} samples", thinned.len());
        let times: Vec<f64> = thinned
            .iter()
            .map(|sample| sample["t"].as_f64().unwrap())
            .collect();
        for index in 1000..1100 {
            let t = index as f64 * 0.02;
            assert!(times.contains(&t), "hold sample {index} was dropped");
        }
    }

    #[test]
    fn write_log_is_version_2_with_optional_fault_fields() {
        let trajectory = parse_inline(
            r#"{
                "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
                "waypoints": [
                    {"t": 0.0, "q": [0.0]},
                    {"t": 0.1, "q": [0.1]}
                ]
            }"#,
        )
        .unwrap();
        let args = Args::default();
        let samples = vec![LogSample {
            t: 0.0,
            cmd: vec![0.0],
            meas: vec![0.0],
            vel: None,
            tau: None,
            rx_t: None,
        }];
        let notes = LogNotes {
            abort: Some(LogAbort { t: 0.1, reason: "motor 1 is not following".into() }),
            gripper_stall: Some(LogGripperStall { t: 0.1, commanded: 0.5, measured: 0.1 }),
            gripper_contacts: Vec::new(),
            grasp_checks: Vec::new(),
            grasp_slips: Vec::new(),
            tick: Some(LogTick { mean_ms: 33.3, p95_ms: 35.0, max_ms: 40.0 }),
            coalesced_ticks: None,
            follow_error_max: Some(LogFollowError { motor: 1, rad: 0.42 }),
            started_at_ms: None,
            encoder_glitches: None,
        };
        let path = std::env::temp_dir().join(format!("rebot-log-test-{}.json", std::process::id()));
        write_log(&path, &trajectory, &args, &BTreeMap::new(), &BTreeMap::new(),
                  &samples, &notes)
            .unwrap();
        let payload: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(payload["format"], "rebot-trajectory-log");
        assert_eq!(payload["version"], 2);
        assert_eq!(payload["abort"]["reason"], "motor 1 is not following");
        assert_eq!(payload["gripper_stall"]["commanded"], 0.5);
        assert_eq!(payload["tick"]["p95_ms"], 35.0);
        assert_eq!(payload["follow_error_max"]["motor"], 1);
        assert_eq!(payload["samples"].as_array().unwrap().len(), 1);
        // A clean run writes none of the optional fields: a v1 reader sees v1.
        let clean = LogNotes::default();
        let text = serde_json::to_string(&LogFile {
            format: "rebot-trajectory-log",
            version: 2,
            created: utc_timestamp(),
            trajectory: "inline.json".into(),
            ids: &trajectory.ids,
            kp: BTreeMap::new(),
            kd: BTreeMap::new(),
            control_hz: trajectory.hz,
            speed: 1.0,
            samples: &samples,
            notes: &clean,
        })
        .unwrap();
        assert!(!text.contains("abort"));
        assert!(!text.contains("gripper_stall"));
        assert!(!text.contains("tick"));
        assert!(!text.contains("follow_error_max"));
    }

    #[test]
    fn dump_subcommand_parses_channel_and_ids() {
        let command = parse_args(
            ["dump", "--channel", "can1", "--ids", "1,2,7"]
                .iter()
                .map(|value| value.to_string())
                .collect(),
        )
        .unwrap();
        let Command::Dump(args) = command else {
            panic!("expected Dump");
        };
        assert_eq!(args.channel, "can1");
        assert_eq!(args.ids_spec, "1,2,7");

        let default = parse_args(["dump"].iter().map(|value| value.to_string()).collect()).unwrap();
        let Command::Dump(args) = default else {
            panic!("expected Dump");
        };
        assert_eq!(args.channel, "can0");
        assert_eq!(args.ids_spec, "1,2,3,4,5,6,7");
    }

    #[test]
    fn dump_ids_are_validated() {
        assert_eq!(parse_ids("1,2,7").unwrap(), vec![1, 2, 7]);
        assert!(parse_ids("0").is_err());
        assert!(parse_ids("8").is_err());
        assert!(parse_ids("1,1").is_err());
        assert!(parse_ids("").is_err());
    }

    #[test]
    fn check_and_execute_conflict() {
        let error = parse_args(
            ["traj.json", "--check", "--execute"]
                .iter()
                .map(|value| value.to_string())
                .collect(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("mutually exclusive"));
    }

    #[test]
    fn missing_trajectory_is_an_error() {
        let error = parse_args(Vec::new()).unwrap_err().to_string();
        assert!(error.contains("missing trajectory JSON"));
    }

    #[test]
    fn utc_timestamp_has_the_expected_shape() {
        let stamp = utc_timestamp();
        assert_eq!(stamp.len(), 20, "{stamp}");
        assert!(stamp.ends_with('Z'));
        assert_eq!(&stamp[4..5], "-");
        assert_eq!(&stamp[10..11], "T");
    }

    #[test]
    fn civil_from_days_epoch() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_000), (2022, 1, 8));
    }

    #[test]
    fn read_replies_match_both_id_layouts() {
        // Echoing firmware: target in the low byte.
        let echoed = Frame {
            id: (COMM_READ_PARAMETER << 24) | ((HOST_ID as u32) << 8) | 3,
            data: [0; 8],
            len: 8,
        };
        // Receive layout: host in the low byte, motor id in the next byte.
        let response = Frame {
            id: (COMM_READ_PARAMETER << 24) | (3 << 8) | (HOST_ID as u32),
            data: [0; 8],
            len: 8,
        };
        assert!(echoed.is_from(3));
        assert!(response.is_from(3));
        assert!(!response.is_from(4));
    }

    #[test]
    fn extended_frames_set_the_eff_flag() {
        // Real reply observed from motor 1 on the arm:
        //   0x910001FF, type 17, extra 0x0001, host 0xFF, value in data[4..8].
        let reply = Frame {
            id: CAN_EFF_FLAG | (COMM_READ_PARAMETER << 24) | (1 << 8) | (HOST_ID as u32),
            data: [0x19, 0x70, 0x00, 0x00, 0xe4, 0x44, 0x46, 0x3b],
            len: 8,
        };
        assert_eq!(reply.id, 0x9100_01FF);
        assert_eq!(reply.comm(), COMM_READ_PARAMETER);
        assert_eq!(reply.status_device(), 1);
        assert!(reply.is_from(1));

        // The flag must be present on the frame handed to the kernel.
        assert_eq!(CAN_EFF_FLAG | 0x1100_FF01, 0x9100_FF01);
    }

    #[test]
    fn telemetry_publishes_latest_states_and_faults() {
        let telemetry = Telemetry::new(vec![1], vec![model("rs-00")]);
        let frame = Frame {
            id: (COMM_OPERATION_STATUS << 24) | (1 << 8) | (HOST_ID as u32),
            data: [0x40, 0x00, 0x3f, 0xff, 0xff, 0x00, 0x00, 0xfa],
            len: 8,
        };
        telemetry.handle(frame);

        let states = telemetry.latest().unwrap();
        let state = states[0].unwrap();
        assert!((state.position - -6.282_993_553_729_249).abs() < 1e-12);
        assert!((state.temperature - 25.0).abs() < 1e-12);

        assert!(telemetry.fault().is_none());
        telemetry.set_fault("boom".into());
        assert_eq!(telemetry.fault().as_deref(), Some("boom"));
        // The shutdown ramp clears the latch; a fresh fault re-latches it.
        telemetry.clear_fault();
        assert!(telemetry.fault().is_none());
        telemetry.set_fault("again".into());
        assert_eq!(telemetry.fault().as_deref(), Some("again"));
    }

    #[test]
    fn active_report_frame_matches_the_manual() {
        let (id, data) = active_report_frame(1, true);
        assert_eq!(id, (COMM_ACTIVE_REPORT << 24) | ((HOST_ID as u32) << 8) | 1);
        assert_eq!(data, [1, 2, 3, 4, 5, 6, 1, 0]);

        let (_, disabled) = active_report_frame(1, false);
        assert_eq!(disabled, [1, 2, 3, 4, 5, 6, 0, 0]);
    }

    #[test]
    fn telemetry_filters_single_tick_encoder_glitch() {
        let telemetry = Telemetry::new(vec![1], vec![model("rs-00")]);
        // First valid status frame near 0 rad (0x8000 = mid-scale = 0.0 rad).
        let frame_ok = Frame {
            id: (COMM_OPERATION_STATUS << 24) | (1 << 8) | (HOST_ID as u32),
            data: [0x80, 0x00, 0x7f, 0xff, 0x7f, 0xff, 0x00, 0xfa],
            len: 8,
        };
        telemetry.handle(frame_ok);
        let first_pos = telemetry.latest().unwrap()[0].unwrap().position;

        // Immediate corrupted frame jumping by ~6.28 rad (> 0.25 rad within 50 ms).
        let frame_glitch = Frame {
            id: (COMM_OPERATION_STATUS << 24) | (1 << 8) | (HOST_ID as u32),
            data: [0x40, 0x00, 0x7f, 0xff, 0x7f, 0xff, 0x00, 0xfa],
            len: 8,
        };
        telemetry.handle(frame_glitch);

        let snap = telemetry.latest_snapshot().unwrap();
        assert_eq!(snap.glitches[0], 1);
        assert!((snap.states[0].unwrap().position - first_pos).abs() < 1e-12);
    }

    #[test]
    fn telemetry_accepts_type_24_reports() {
        let telemetry = Telemetry::new(vec![1], vec![model("rs-00")]);
        let frame = Frame {
            id: (COMM_ACTIVE_REPORT << 24) | (1 << 8) | (HOST_ID as u32),
            data: [0x80, 0x09, 0x7f, 0xff, 0x7f, 0xff, 0x01, 0x54],
            len: 8,
        };
        telemetry.handle(frame);

        let state = telemetry.latest().unwrap()[0].unwrap();
        assert!((state.torque - 0.0).abs() < 1e-9);
        assert!((state.temperature - 34.0).abs() < 1e-9);
    }

    // -- in-memory bus, so the control loop is tested without hardware -------- //

    #[derive(Debug, Clone, Copy)]
    struct MockFrame {
        device: u8,
        position: f64,
        torque: f64,
        velocity: f64,
    }

    struct MockBus {
        positions: RefCell<BTreeMap<u8, f64>>,
        enabled: RefCell<BTreeSet<u8>>,
        frames: RefCell<Vec<MockFrame>>,
        blocked: RefCell<Option<(u8, f64)>>,
        blocked_above: RefCell<Option<(u8, f64)>>,
        /// Latch a fault once this many operation frames have been sent,
        /// mimicking the reader thread's fault latch.
        fault_after: RefCell<Option<(u8, usize)>>,
        latched_fault: RefCell<Option<String>>,
        reader_mode: bool,
        /// A fault frame sitting in the receive queue, mimicking the
        /// synchronous bus path (no reader thread).
        queued_fault: RefCell<Option<String>>,
        /// Queue a fault frame right after this motor is enabled: a motor
        /// that reports a fault as it comes up, mid bring-up.
        fault_after_enable: RefCell<Option<(u8, String)>>,
        /// Refuse torque-disable frames globally: a bus that cannot drop torque.
        disable_fails: RefCell<bool>,
        /// Refuse torque-disable frames for specific motor IDs only.
        disable_fail_ids: RefCell<BTreeSet<u8>>,
        /// Count of drain() invocations (to verify telemetry_active guard).
        drain_calls: RefCell<usize>,
        /// External sink recording COMM_DISABLE motor IDs (observable after Arm Drop).
        disabled_sink: RefCell<Option<Arc<Mutex<Vec<u8>>>>>,
        /// Optional cancellation trigger fired immediately after enabling a given motor ID.
        cancel_after_enable: RefCell<Option<(u8, Arc<AtomicBool>)>>,
        /// Optional observed frames sink (observable even when MockBus is moved into a thread).
        frames_sink: RefCell<Option<Arc<Mutex<Vec<MockFrame>>>>>,
        /// Simulated background reader telemetry ids & freshness tracking.
        reader_ids: RefCell<Vec<u8>>,
        telemetry_rx_seq: RefCell<BTreeMap<u8, u64>>,
        telemetry_rx_at: RefCell<BTreeMap<u8, Instant>>,
        /// Motors already enabled by another controller before startup (mode=2).
        pre_enabled: RefCell<BTreeSet<u8>>,
        /// Active Type-2 hardware fault bits before startup.
        pre_fault_bits: RefCell<BTreeMap<u8, u8>>,
        /// Stored u32 parameters (e.g. PARAM_CAN_TIMEOUT = 0x7028).
        params_u32: RefCell<BTreeMap<(u8, u16), u32>>,
        /// Override readback of PARAM_CAN_TIMEOUT for a specific motor.
        watchdog_readback_override: RefCell<Option<(u8, u32)>>,
        /// Record every motor ID that received COMM_DISABLE (for ownership checks).
        disabled_ids: RefCell<Vec<u8>>,
        /// Stop replying with status frames for `id` after `frames` MIT commands.
        silent_after: RefCell<Option<(u8, usize)>>,
        /// Artificial sleep per MIT send (for host watchdog / late-tick tests).
        send_delay: RefCell<Option<Duration>>,
        /// Timestamps of transmitted MIT frames (for TX pacing verification).
        send_times: RefCell<Vec<Instant>>,
        /// Optional simulated MIT spring torque when a motor is blocked at contact:
        /// `(motor_id, kp_nm_per_rad)` computes `torque = kp * (cmd_pos - actual_pos)`.
        contact_torque_kp: RefCell<Option<(u8, f64)>>,
        /// Optional scripted torque overrides popped per MIT send for a motor.
        torque_script: RefCell<Vec<(u8, f64)>>,
        /// Optional compliant/soft object model: `(motor_id, touch_at_rad, k_obj_nm_per_rad, kp_motor)`.
        /// Equilibrium under MIT spring: `actual = (kp*cmd + k_obj*touch_at) / (kp + k_obj)`.
        soft_object: RefCell<Option<(u8, f64, f64, f64)>>,
        /// Optional simulated slip during carry: `(motor_id, after_motor_frames, new_blocked_at)`.
        slip_after: RefCell<Option<(u8, usize, f64)>>,
        motor_send_counts: RefCell<BTreeMap<u8, usize>>,
        measured_torques: RefCell<BTreeMap<u8, f64>>,
    }

    impl MockBus {
        fn new(positions: &[(u8, f64)]) -> Self {
            Self {
                positions: RefCell::new(positions.iter().copied().collect()),
                enabled: RefCell::new(BTreeSet::new()),
                frames: RefCell::new(Vec::new()),
                blocked: RefCell::new(None),
                blocked_above: RefCell::new(None),
                fault_after: RefCell::new(None),
                latched_fault: RefCell::new(None),
                reader_mode: false,
                queued_fault: RefCell::new(None),
                fault_after_enable: RefCell::new(None),
                disable_fails: RefCell::new(false),
                disable_fail_ids: RefCell::new(BTreeSet::new()),
                drain_calls: RefCell::new(0),
                disabled_sink: RefCell::new(None),
                cancel_after_enable: RefCell::new(None),
                frames_sink: RefCell::new(None),
                reader_ids: RefCell::new(Vec::new()),
                telemetry_rx_seq: RefCell::new(BTreeMap::new()),
                telemetry_rx_at: RefCell::new(BTreeMap::new()),
                pre_enabled: RefCell::new(BTreeSet::new()),
                pre_fault_bits: RefCell::new(BTreeMap::new()),
                params_u32: RefCell::new(BTreeMap::new()),
                watchdog_readback_override: RefCell::new(None),
                disabled_ids: RefCell::new(Vec::new()),
                silent_after: RefCell::new(None),
                send_delay: RefCell::new(None),
                send_times: RefCell::new(Vec::new()),
                contact_torque_kp: RefCell::new(None),
                torque_script: RefCell::new(Vec::new()),
                soft_object: RefCell::new(None),
                slip_after: RefCell::new(None),
                motor_send_counts: RefCell::new(BTreeMap::new()),
                measured_torques: RefCell::new(BTreeMap::new()),
            }
        }

        fn with_contact_torque(self, id: u8, kp: f64) -> Self {
            *self.contact_torque_kp.borrow_mut() = Some((id, kp));
            self
        }

        fn with_torque_script(self, script: Vec<(u8, f64)>) -> Self {
            *self.torque_script.borrow_mut() = script;
            self
        }

        fn with_soft_object(self, id: u8, touch_at: f64, k_obj: f64, kp_motor: f64) -> Self {
            *self.soft_object.borrow_mut() = Some((id, touch_at, k_obj, kp_motor));
            self
        }

        fn with_slip_after(self, id: u8, after_motor_frames: usize, new_blocked_at: f64) -> Self {
            *self.slip_after.borrow_mut() = Some((id, after_motor_frames, new_blocked_at));
            self
        }

        fn blocked(self, id: u8, at: f64) -> Self {
            *self.blocked.borrow_mut() = Some((id, at));
            self
        }

        fn blocked_above(self, id: u8, at: f64) -> Self {
            *self.blocked_above.borrow_mut() = Some((id, at));
            self
        }

        fn faults_after(mut self, id: u8, frames: usize) -> Self {
            *self.fault_after.borrow_mut() = Some((id, frames));
            self.reader_mode = true;
            self
        }

        fn with_reader_mode(mut self) -> Self {
            self.reader_mode = true;
            self
        }

        #[allow(dead_code)]
        fn queued_fault(self, message: &str) -> Self {
            *self.queued_fault.borrow_mut() = Some(message.to_string());
            self
        }

        fn faults_after_enable(self, id: u8, message: &str) -> Self {
            *self.fault_after_enable.borrow_mut() = Some((id, message.to_string()));
            self
        }

        fn with_disable_failure(self) -> Self {
            *self.disable_fails.borrow_mut() = true;
            self
        }

        fn with_disable_failure_for(self, id: u8) -> Self {
            self.disable_fail_ids.borrow_mut().insert(id);
            self
        }

        fn with_disabled_sink(self, sink: Arc<Mutex<Vec<u8>>>) -> Self {
            *self.disabled_sink.borrow_mut() = Some(sink);
            self
        }

        fn with_cancel_after_enable(self, id: u8, cancel: Arc<AtomicBool>) -> Self {
            *self.cancel_after_enable.borrow_mut() = Some((id, cancel));
            self
        }

        fn with_frames_sink(self, sink: Arc<Mutex<Vec<MockFrame>>>) -> Self {
            *self.frames_sink.borrow_mut() = Some(sink);
            self
        }

        fn already_enabled(self, id: u8) -> Self {
            self.pre_enabled.borrow_mut().insert(id);
            self.enabled.borrow_mut().insert(id);
            self
        }

        fn with_pre_fault(self, id: u8, bits: u8) -> Self {
            self.pre_fault_bits.borrow_mut().insert(id, bits);
            self
        }

        fn with_watchdog_mismatch(self, id: u8, bogus: u32) -> Self {
            *self.watchdog_readback_override.borrow_mut() = Some((id, bogus));
            self
        }

        fn silent_after(self, id: u8, frames: usize) -> Self {
            *self.silent_after.borrow_mut() = Some((id, frames));
            self
        }

        fn with_send_delay(self, delay: Duration) -> Self {
            *self.send_delay.borrow_mut() = Some(delay);
            self
        }

        fn state(&self, id: u8) -> State {
            let mode = if self.enabled.borrow().contains(&id)
                || self.pre_enabled.borrow().contains(&id)
            {
                2
            } else {
                0
            };
            let fault_bits = self.pre_fault_bits.borrow().get(&id).copied().unwrap_or(0);
            let torque = self.measured_torques.borrow().get(&id).copied().unwrap_or(0.0);
            State {
                position: *self.positions.borrow().get(&id).unwrap_or(&0.0),
                velocity: 0.0,
                torque,
                temperature: 25.0,
                mode,
                fault_bits,
            }
        }
    }

    impl Transport for MockBus {
        fn send(&self, id: u32, data: &[u8]) -> Result<()> {
            let communication_type = (id >> 24) & 0x1F;
            let device = (id & 0xFF) as u8;
            match communication_type {
                COMM_ENABLE => {
                    self.enabled.borrow_mut().insert(device);
                    let trigger = self.fault_after_enable.borrow().clone();
                    if let Some((fault_id, message)) = trigger {
                        if device == fault_id {
                            *self.queued_fault.borrow_mut() = Some(message);
                            *self.fault_after_enable.borrow_mut() = None;
                        }
                    }
                    if let Some((cancel_id, cancel_flag)) = self.cancel_after_enable.borrow().as_ref() {
                        if device == *cancel_id {
                            cancel_flag.store(true, Ordering::SeqCst);
                        }
                    }
                }
                COMM_DISABLE => {
                    self.disabled_ids.borrow_mut().push(device);
                    if let Some(sink) = self.disabled_sink.borrow().as_ref() {
                        sink.lock().unwrap_or_else(|e| e.into_inner()).push(device);
                    }
                    if *self.disable_fails.borrow()
                        || self.disable_fail_ids.borrow().contains(&device)
                    {
                        bail!("the bus refused the disable frame for motor {device}");
                    }
                    self.enabled.borrow_mut().remove(&device);
                }
                COMM_OPERATION_CONTROL if data.len() == 8 => {
                    if let Some(delay) = *self.send_delay.borrow() {
                        thread::sleep(delay);
                    }
                    self.send_times.borrow_mut().push(Instant::now());
                    let position_u16 = u16::from_be_bytes([data[0], data[1]]);
                    let velocity_u16 = u16::from_be_bytes([data[2], data[3]]);
                    let torque_u16 = ((id >> 8) & 0xFFFF) as u16;
                    let mut position =
                        (f64::from(position_u16) / 0x7FFF as f64 - 1.0) * MIT_POSITION_LIMIT;
                    // Every test arm uses rs-00 models: +-50 rad/s velocity range.
                    let velocity = (f64::from(velocity_u16) / 0x7FFF as f64 - 1.0) * 50.0;
                    let torque = (f64::from(torque_u16) / 0x7FFF as f64 - 1.0) * 17.0;
                    let cmd_position = position;
                    let motor_count = {
                        let mut counts = self.motor_send_counts.borrow_mut();
                        let e = counts.entry(device).or_insert(0);
                        *e += 1;
                        *e
                    };
                    if let Some((slip_id, after_n, new_blocked_at)) = *self.slip_after.borrow() {
                        if device == slip_id && motor_count >= after_n {
                            *self.blocked.borrow_mut() = Some((slip_id, new_blocked_at));
                        }
                    }
                    if let Some((soft_id, touch_at, k_obj, kp_motor)) = *self.soft_object.borrow() {
                        if device == soft_id && cmd_position < touch_at {
                            // Two springs in series: motor (kp_motor) vs soft object (k_obj).
                            position = (kp_motor * cmd_position + k_obj * touch_at) / (kp_motor + k_obj);
                            let sim_tq = -k_obj * (touch_at - position);
                            self.measured_torques.borrow_mut().insert(device, sim_tq);
                        } else if device == soft_id {
                            self.measured_torques.borrow_mut().insert(device, 0.0);
                        }
                    }
                    if let Some((blocked_id, blocked_at)) = *self.blocked.borrow() {
                        if device == blocked_id && position < blocked_at {
                            position = blocked_at;
                        }
                    }
                    if let Some((blocked_id, blocked_at)) = *self.blocked_above.borrow() {
                        if device == blocked_id && position > blocked_at {
                            position = blocked_at;
                        }
                    }
                    if let Some((tq_id, kp_sim)) = *self.contact_torque_kp.borrow() {
                        if device == tq_id {
                            // Spring reaction torque: negative when cmd < actual (closing into object).
                            let sim_tq = kp_sim * (cmd_position - position);
                            self.measured_torques.borrow_mut().insert(device, sim_tq);
                        }
                    }
                    let scripted = {
                        let mut sc = self.torque_script.borrow_mut();
                        if let Some(pos) = sc.iter().position(|(sid, _)| *sid == device) {
                            Some(sc.remove(pos).1)
                        } else {
                            None
                        }
                    };
                    if let Some(sim_tq) = scripted {
                        self.measured_torques.borrow_mut().insert(device, sim_tq);
                    }
                    let mock_frame = MockFrame {
                        device,
                        position,
                        torque,
                        velocity,
                    };
                    self.frames.borrow_mut().push(mock_frame.clone());
                    if let Some(sink) = self.frames_sink.borrow().as_ref() {
                        sink.lock().unwrap_or_else(|e| e.into_inner()).push(mock_frame);
                    }
                    self.positions.borrow_mut().insert(device, position);
                    let total_sent = self.frames.borrow().len();
                    let is_silent = self
                        .silent_after
                        .borrow()
                        .map_or(false, |(sid, after)| sid == device && total_sent >= after);
                    if !is_silent {
                        let mut seqs = self.telemetry_rx_seq.borrow_mut();
                        let e = seqs.entry(device).or_insert(0);
                        *e = e.saturating_add(1);
                        self.telemetry_rx_at.borrow_mut().insert(device, Instant::now());
                    }
                    let fault_trigger = *self.fault_after.borrow();
                    if let Some((fault_id, at)) = fault_trigger {
                        if total_sent >= at {
                            *self.latched_fault.borrow_mut() = Some(format!(
                                "motor id {fault_id} reported a fault frame: 1040000000000000"
                            ));
                            *self.fault_after.borrow_mut() = None;
                        }
                    }
                }
                _ => {}
            }
            Ok(())
        }

        fn drain(&self, _budget: usize) -> Result<()> {
            *self.drain_calls.borrow_mut() += 1;
            // The synchronous bus reads the queue here; a fault frame in it
            // is an error, exactly as the bench's motor-4 fault surfaced.
            if let Some(fault) = self.queued_fault.borrow().clone() {
                bail!("{fault}");
            }
            Ok(())
        }

        fn read_position(&self, id: u8, _timeout: Duration) -> Result<f64> {
            Ok(*self.positions.borrow().get(&id).unwrap_or(&0.0))
        }

        fn read_u32_param(&self, id: u8, index: u16, _timeout: Duration) -> Result<u32> {
            if index == PARAM_CAN_TIMEOUT {
                if let Some((bad_id, bogus)) = *self.watchdog_readback_override.borrow() {
                    if bad_id == id {
                        return Ok(bogus);
                    }
                }
            }
            Ok(*self.params_u32.borrow().get(&(id, index)).unwrap_or(&0))
        }

        fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
            self.params_u32.borrow_mut().insert((id, index), value);
            Ok(())
        }

        fn read_status(&self, _model: Model, id: u8, _timeout: Duration) -> Result<Option<State>> {
            Ok(self.positions.borrow().contains_key(&id).then(|| self.state(id)))
        }

        fn poll_states(
            &self,
            ids: &[u8],
            _models: &[Model],
            _timeout: Duration,
        ) -> Result<Vec<Option<State>>> {
            if let Some(fault) = self.queued_fault.borrow().clone() {
                bail!("{fault}");
            }
            let sent = self.frames.borrow().len();
            let silent = *self.silent_after.borrow();
            Ok(ids
                .iter()
                .map(|id| {
                    if let Some((sid, after)) = silent {
                        if *id == sid && sent >= after {
                            return None;
                        }
                    }
                    Some(self.state(*id))
                })
                .collect())
        }

        fn start_reader(&mut self, ids: &[u8], _models: &[Model]) -> Result<bool> {
            *self.reader_ids.borrow_mut() = ids.to_vec();
            Ok(self.reader_mode)
        }

        fn latest_telemetry(&self) -> Option<TelemetrySnapshot> {
            if !self.reader_mode {
                return None;
            }
            let ids = self.reader_ids.borrow();
            if ids.is_empty() {
                return None;
            }
            let seqs = self.telemetry_rx_seq.borrow();
            let ats = self.telemetry_rx_at.borrow();
            let states = ids.iter().map(|id| Some(self.state(*id))).collect();
            let rx_seq = ids.iter().map(|id| *seqs.get(id).unwrap_or(&0)).collect();
            let rx_at = ids.iter().map(|id| ats.get(id).copied()).collect();
            let glitches = vec![0; ids.len()];
            Some(TelemetrySnapshot {
                states,
                rx_seq,
                rx_at,
                glitches,
            })
        }

        fn reader_fault(&self) -> Option<String> {
            self.latched_fault.borrow().clone()
        }
    }

    #[test]
    fn bring_up_reads_the_enable_status_position() {
        let mock = MockBus::new(&[(1, 0.25), (2, -0.5)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );

        arm.bring_up().unwrap();

        assert!(arm.is_enabled());
        assert!((arm.start[0] - 0.25).abs() < 1e-12);
        assert!((arm.start[1] + 0.5).abs() < 1e-12);
        assert!((arm.last[0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn bring_up_fault_disables_every_motor() {
        // A fault frame arriving mid bring-up (the bench's motor-4 case) must
        // not leave the already-enabled joints holding torque, and must disable
        // ONLY the motors this process actually enabled (motors 1 & 2, not 3).
        let mock = MockBus::new(&[(1, 0.1), (2, 0.2), (3, 0.3)])
            .faults_after_enable(2, "motor id 2 reported a fault frame: 1040000000000000");
        let mut arm = Arm::new(
            mock,
            vec![1, 2, 3],
            vec![model("rs-00"), model("rs-00"), model("rs-00")],
            vec![50.0, 50.0, 50.0],
            vec![3.0, 3.0, 3.0],
            30,
        );

        assert!(arm.bring_up().is_err(), "the fault frame must abort bring-up");
        assert!(!arm.is_enabled());
        assert!(
            arm.bus.enabled.borrow().is_empty(),
            "torque must be off on every motor, including the ones already enabled"
        );
        assert_eq!(
            *arm.bus.disabled_ids.borrow(),
            vec![1, 2],
            "partial bring-up must disable only motors enabled by this process"
        );
    }

    #[test]
    fn shutdown_disable_failure_is_an_error_not_a_warning() {
        // A failed torque-disable must reach the caller: run() turns it into a
        // non-zero exit, so systemd/scripting cannot see success with torque
        // possibly still on.
        let mock = MockBus::new(&[(1, 0.1), (2, 0.2)]).with_disable_failure();
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );
        arm.bring_up().unwrap();

        let result = arm.shut_down(false, false);

        assert!(result.is_err(), "a failed torque-disable must not report success");
        assert!(
            arm.is_enabled(),
            "failed motor IDs remain tracked in enabled_motors for retry/Drop"
        );
    }

    #[test]
    fn playback_streams_the_fixture_over_the_mock_bus() {
        let trajectory = parse_trajectory(
            Path::new("mini_trajectory.json"),
            include_str!("../testdata/mini_trajectory.json"),
        )
        .unwrap();
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 150.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );

        let mut args = Args::default();
        args.execute = true;
        args.log = Some(PathBuf::from("unused.json")); // enables per-waypoint logging
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();

        assert_eq!(code, 0);
        assert_eq!(trajectory.hz, 10,
                   "fixture control_hz matches its 0.1 s waypoint spacing");
        assert_eq!(logged.len(), 4);
        assert!(notes.abort.is_none());
        assert!(notes.tick.is_some(), "tick spacing is recorded for the log");
        let frames = arm.bus.frames.borrow();
        let last_joint_1 = frames.iter().rev().find(|frame| frame.device == 1).unwrap();
        let last_joint_2 = frames.iter().rev().find(|frame| frame.device == 2).unwrap();
        assert!((last_joint_1.position - 0.15).abs() < 1e-3);
        assert!((last_joint_2.position - 0.25).abs() < 1e-3);
        assert!((last_joint_1.torque - 0.3).abs() < 1e-3);
        assert!((last_joint_2.torque - 0.2).abs() < 1e-3);
        // The fixture's velocity feedforward reaches the MIT frame's v field.
        assert!((last_joint_1.velocity - 0.5).abs() < 2e-3);
        assert!((last_joint_2.velocity - 0.5).abs() < 2e-3);
    }

    #[test]
    fn playback_without_velocity_streams_zero() {
        // An older file without 'v' still plays, with the kd term damping
        // toward zero exactly as before.
        let json = r#"{
            "format": "rebot-joint-trajectory", "ids": [1, 2], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.1]},
                {"t": 0.033333, "q": [0.02, 0.12]},
                {"t": 0.066667, "q": [0.04, 0.14]}
            ]
        }"#;
        let trajectory = parse_inline(json).unwrap();
        assert!(!trajectory.has_v);
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();

        assert_eq!(code, 0);
        let frames = arm.bus.frames.borrow();
        assert!(!frames.is_empty());
        assert!(frames.iter().all(|frame| frame.velocity.abs() < 1e-9));
    }

    #[test]
    fn rejects_bad_velocity_feedforward() {
        let base = r#"{
            "format": "rebot-joint-trajectory", "ids": [1, 2], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0], "v": [0.0, 0.0]},
                {"t": 0.1, "q": [0.01, 0.01], "v": [0.1, 0.1]},
                {"t": 0.2, "q": [0.02, 0.02], "v": [0.1, 0.1]}
            ]
        }"#;
        assert!(parse_inline(base).unwrap().has_v);

        let partial = base.replace(
            r#"{"t": 0.2, "q": [0.02, 0.02], "v": [0.1, 0.1]}"#,
            r#"{"t": 0.2, "q": [0.02, 0.02]}"#,
        );
        assert!(parse_inline(&partial)
            .unwrap_err()
            .to_string()
            .contains("'v' is present on some"));

        let short = base.replace(r#""v": [0.0, 0.0]}"#, r#""v": [0.0]}"#);
        assert!(parse_inline(&short)
            .unwrap_err()
            .to_string()
            .contains("1 v values for 2 motors"));

        // A velocity that outruns the step gate is corrupt: 0.5 rad per
        // waypoint at 30 Hz permits at most ~15 rad/s, not 20.
        let runaway = base.replace(r#""v": [0.1, 0.1]}"#, r#""v": [20.0, 0.1]}"#);
        assert!(parse_inline(&runaway)
            .unwrap_err()
            .to_string()
            .contains("the step gate permits"));

        // The boundary itself is legal: 0.5 rad per tick at 30 Hz, v = 15.
        let boundary = r#"{
            "format": "rebot-joint-trajectory", "ids": [1, 2], "control_hz": 30,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0], "v": [15.0, 0.0]},
                {"t": 0.033333, "q": [0.5, 0.0], "v": [15.0, 0.0]},
                {"t": 0.066667, "q": [1.0, 0.0], "v": [15.0, 0.0]}
            ]
        }"#;
        assert!(parse_inline(boundary).unwrap().has_v);
    }

    #[test]
    fn move_leg_commands_the_trapezoid_velocity() {
        // The internally generated legs (align, /move, return home) carry the
        // analytic trapezoid velocity: zero at the ends, linear ramps, then a
        // flat cruise at delta / (T - ramp).
        let mock = MockBus::new(&[(1, 0.0), (2, 0.0)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            100,
        );
        arm.bring_up().unwrap();
        arm.bus.frames.borrow_mut().clear();

        arm.move_leg(&[0.2, 0.4], 1.0, "test", false, false).unwrap();

        let frames = arm.bus.frames.borrow();
        let joint2: Vec<&MockFrame> = frames.iter().filter(|frame| frame.device == 2).collect();
        assert_eq!(joint2.len(), 101, "one frame per tick, steps 0..=100");
        assert!(joint2[0].velocity.abs() < 2e-3, "the leg starts at rest");
        assert!(joint2[100].velocity.abs() < 2e-3, "the leg ends at rest");
        let cruise = 0.4 / (1.0 - MOVE_RAMP_S);
        assert!(
            (joint2[50].velocity - cruise).abs() < 2e-3,
            "cruise velocity {} should be {cruise}",
            joint2[50].velocity
        );
        // The cruise is flat, and ramp samples follow the quintic smootherstep velocity.
        assert!((joint2[40].velocity - joint2[60].velocity).abs() < 2e-3);
        let expect_ramp = 0.4 * ease_velocity(0.05, 1.0, MOVE_RAMP_S);
        assert!(
            (joint2[5].velocity - expect_ramp).abs() < 2e-3,
            "ramp sample {} should be {}",
            joint2[5].velocity,
            expect_ramp
        );
        let expect_mid = 0.4 * ease_velocity(0.5 * MOVE_RAMP_S, 1.0, MOVE_RAMP_S);
        assert!(
            (joint2[(50.0 * MOVE_RAMP_S).round() as usize].velocity - expect_mid).abs() < 3e-2,
            "mid-ramp sample should track quintic smootherstep"
        );
        assert!(joint2.iter().all(|frame| frame.velocity > -2e-3));
    }

    #[test]
    fn trapezoid_profile_is_continuous_and_consistent() {
        for duration in [0.2_f64, 0.6, 1.0, 24.7] {
            // Endpoints and monotonicity.
            assert!(ease_fraction(0.0, duration, MOVE_RAMP_S).abs() < 1e-12);
            assert!((ease_fraction(1.0, duration, MOVE_RAMP_S) - 1.0).abs() < 1e-12);
            let mut previous = 0.0;
            for step in 0..=1000 {
                let u = f64::from(step) / 1000.0;
                let value = ease_fraction(u, duration, MOVE_RAMP_S);
                assert!(value >= previous - 1e-12, "non-monotonic at u={u}");
                previous = value;
            }
            // The analytic velocity matches a finite difference of the fraction
            // (exact within each phase; the ramp/cruise acceleration corners are
            // discontinuous by design, so skip their neighbourhoods).
            let r = (MOVE_RAMP_S / duration).clamp(1e-9, 0.5);
            for step in 1..1000 {
                let u = f64::from(step) / 1000.0;
                if (u - r).abs() < 1e-3 || (u - (1.0 - r)).abs() < 1e-3 {
                    continue;
                }
                let h = 1e-4;
                let numeric = (ease_fraction(u + h, duration, MOVE_RAMP_S)
                    - ease_fraction(u - h, duration, MOVE_RAMP_S))
                    / (2.0 * h * duration);
                let analytic = ease_velocity(u, duration, MOVE_RAMP_S);
                assert!(
                    (numeric - analytic).abs() < 1e-3,
                    "duration {duration}, u {u}: numeric {numeric} vs analytic {analytic}"
                );
            }
            // Cruise speed never exceeds the cosine-calibrated policy peak for
            // legs of at least ~0.8 s (the sweep's shortest real leg is 3 s).
            if duration >= 0.8 {
                let cruise = ease_velocity(0.5, duration, MOVE_RAMP_S);
                assert!(cruise <= (std::f64::consts::PI / 2.0) / duration + 1e-9);
            }
        }
    }

    #[test]
    fn playback_aborts_and_holds_the_opening_on_a_blocked_gripper() {
        // Motor 7 is commanded from open (4.90) to half-close (2.4425), but the
        // mock jaw stops at 4.00 rad: a rigid body in the way. The guard must
        // fire, leave the measured opening in place for the return ramp, and
        // report a non-zero exit code instead of pressing to the target.
        let mut waypoints = Vec::new();
        for step in 0..31 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 2.4425) * (f64::from(step) / 30.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("stall.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)]).blocked(7, 4.00);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_stall = 0.3;
        args.gripper_stall_mode = GripperStallMode::Abort;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();

        assert_eq!(code, 1, "the blocked gripper should abort playback in abort mode");
        assert!((arm.start[1] - 4.00).abs() < 1e-3, "home should hold the blocked opening");
        assert!((arm.last[1] - 4.00).abs() < 1e-3, "the last gripper command should be the measured opening");
        assert!((arm.start[0] - 0.0).abs() < 1e-9);
        let stall = notes.gripper_stall.expect("the stall is recorded for the log");
        assert!((stall.measured - 4.00).abs() < 1e-3);
        assert!(stall.commanded < 4.00);
        let abort = notes.abort.expect("the abort is recorded for the log");
        assert!(abort.reason.contains("stalled"));
    }

    #[test]
    fn blocked_closing_gripper_latches_and_releases_on_open() {
        // In latch mode (default), closing onto a rigid object at 4.00 rad latches
        // the jaw setpoint at 4.00 - GRIPPER_CONTACT_PRELOAD, completes the lift/carry
        // cleanly (exit 0, no abort/stall), and unlatches when commanded back open to 4.90.
        let mut waypoints = Vec::new();
        // 0..30: close 4.90 -> 2.40 (1.0 s)
        for step in 0..=30 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 2.40) * (f64::from(step) / 30.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        // 31..40: hold closed while arm moves 0.0 -> 0.3 rad
        for step in 1..=10 {
            let t = (30.0 + f64::from(step)) / 30.0;
            let j1 = 0.3 * (f64::from(step) / 10.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[{j1:.5},2.40000]}}"));
        }
        // 41..50: open back to 4.90 rad (release object)
        for step in 1..=10 {
            let t = (40.0 + f64::from(step)) / 30.0;
            let q = 2.40 + (4.90 - 2.40) * (f64::from(step) / 10.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.30000,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("latch.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)]).blocked(7, 4.00);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_stall = 0.2;
        args.gripper_stall_mode = GripperStallMode::Latch;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();

        assert_eq!(code, 0, "closing contact in latch mode should complete playback");
        assert!(notes.abort.is_none(), "latch mode must not abort on closing contact");
        assert!(notes.gripper_stall.is_none(), "latch mode records contact, not stall");
        assert_eq!(notes.gripper_contacts.len(), 1);
        let contact = &notes.gripper_contacts[0];
        assert!((contact.measured - 4.00).abs() < 1e-3);
        assert!((contact.latched - (4.00 - GRIPPER_CONTACT_PRELOAD)).abs() < 1e-3);
        // Carry phase reached arm j1=0.30 and final open phase released past latch to 4.90.
        assert!((arm.last[0] - 0.30).abs() < 1e-3);
        assert!((arm.last[1] - 4.90).abs() < 1e-3);
    }

    #[test]
    fn blocked_opening_gripper_still_aborts_in_latch_mode() {
        // Even in latch mode, stalling while OPENING (target > measured) is a jam
        // and must abort safely.
        let mut waypoints = Vec::new();
        for step in 0..31 {
            let t = f64::from(step) / 30.0;
            let q = 2.00 + (4.90 - 2.00) * (f64::from(step) / 30.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("open_jam.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 2.00)]).blocked_above(7, 2.50);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_stall = 0.2;
        args.gripper_stall_mode = GripperStallMode::Latch;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();

        assert_eq!(code, 1, "opening jam must still abort in latch mode");
        assert!(notes.gripper_stall.is_some());
        assert!(notes.gripper_contacts.is_empty());
    }

    #[test]
    fn gripper_max_torque_latches_on_closing_contact_and_releases_on_open() {
        // Closing onto a rigid cap at 4.00 rad with kp=50 and max_torque=1.5 Nm
        // latches immediately from motor-7 torque feedback (~1.28 Nm steady hold,
        // ~0.0255 rad preload) instead of squeezing to ~4 Nm, and unlatches on open.
        let mut waypoints = Vec::new();
        for step in 0..=30 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 2.40) * (f64::from(step) / 30.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        for step in 1..=10 {
            let t = (30.0 + f64::from(step)) / 30.0;
            let j1 = 0.25 * (f64::from(step) / 10.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[{j1:.5},2.40000]}}"));
        }
        for step in 1..=10 {
            let t = (40.0 + f64::from(step)) / 30.0;
            let q = 2.40 + (4.90 - 2.40) * (f64::from(step) / 10.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.25000,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("torque_latch.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)])
            .blocked(7, 4.00)
            .with_contact_torque(7, 50.0);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_max_torque = 1.5;
        args.gripper_stall = 0.0; // prove torque cutoff works independently of stall timer
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();

        assert_eq!(code, 0, "torque-limited grasp should complete cleanly");
        assert!(notes.abort.is_none());
        assert_eq!(notes.gripper_contacts.len(), 1);
        let contact = &notes.gripper_contacts[0];
        assert_eq!(contact.reason.as_deref(), Some("torque_limit"));
        assert!(contact.torque_nm.unwrap() >= 1.5);
        let expected_preload = gripper_torque_preload(50.0, 1.5);
        assert!(expected_preload < GRIPPER_CONTACT_PRELOAD);
        assert!((contact.latched - (4.00 - expected_preload)).abs() < 1e-3);
        // Carry finished and final release unlatched back to 4.90.
        assert!((arm.last[0] - 0.25).abs() < 1e-3);
        assert!((arm.last[1] - 4.90).abs() < 1e-3);
    }

    #[test]
    fn gripper_max_torque_ignores_single_tick_spike_and_relieves_overtorque() {
        // 1. A single-tick closing torque spike must NOT prematurely latch in air.
        let mut waypoints = Vec::new();
        for step in 0..=15 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 3.00) * (f64::from(step) / 15.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("spike.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)])
            .with_torque_script(vec![(7, 0.0), (7, 0.0), (7, -2.5), (7, 0.0)]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_max_torque = 1.5;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        assert!(notes.gripper_contacts.is_empty(), "single-tick spike must not latch");
        assert!((arm.last[1] - 3.00).abs() < 1e-3);

        // 2. While latched, sustained over-torque relieves latched_q upward monotonically.
        let mut hold_wps = Vec::new();
        for step in 0..=25 {
            let t = f64::from(step) / 30.0;
            let q = if step < 10 {
                4.90 - (4.90 - 2.40) * (f64::from(step) / 10.0)
            } else {
                2.40
            };
            hold_wps.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text2 = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            hold_wps.join(",")
        );
        let traj2 = parse_trajectory(Path::new("relief.json"), &text2).unwrap();
        let mock2 = MockBus::new(&[(1, 0.0), (7, 4.90)])
            .blocked(7, 4.00)
            .with_contact_torque(7, 80.0);
        let mut arm2 = Arm::new(
            mock2,
            traj2.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 25.0],
            vec![3.0, 4.0],
            traj2.hz,
        );
        let mut args2 = Args::default();
        args2.execute = true;
        args2.gripper_max_torque = 1.5;
        args2.log = Some(PathBuf::from("relief_log.json"));
        let mut logged2 = Vec::new();
        let mut notes2 = LogNotes::default();
        let code2 = play(&mut arm2, &traj2, &args2, &mut logged2, &mut notes2).unwrap();
        assert_eq!(code2, 0);
        assert_eq!(notes2.gripper_contacts.len(), 1);
        let init_latched = notes2.gripper_contacts[0].latched;
        assert!(
            arm2.last[1] > init_latched + 0.02,
            "sustained over-torque must relieve latched_q upward past initial latch {init_latched:.4}, got {:.4}",
            arm2.last[1]
        );
        let final_torque_nm = -logged2.last().unwrap().tau.as_ref().unwrap()[1];
        assert!(
            final_torque_nm <= args2.gripper_max_torque + 1e-6,
            "final closing torque {final_torque_nm:.3} Nm must be relieved <= {:.2} Nm",
            args2.gripper_max_torque
        );
    }

    #[test]
    fn gripper_max_torque_low_ceiling_and_free_air_touch_spike_invariants() {
        // P0-1: preload must never command > max_torque_nm even at low 0.5 Nm ceiling / high kp.
        for &kp in &[25.0_f64, 50.0, 80.0, 120.0] {
            let pre = gripper_torque_preload(kp, 0.50);
            assert!(
                pre * kp <= 0.50 + 1e-9,
                "kp={kp}: preload={pre:.5} rad commands {:.3} Nm > 0.50 Nm ceiling",
                pre * kp
            );
        }

        // P0-2: a single-tick 0.60 Nm free-air torque spike followed by free-air closing
        // must NOT pin gripper_touch and falsely trigger deformation_cap on a rigid object.
        let mut waypoints = Vec::new();
        for step in 0..=35 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 2.40) * (f64::from(step) / 35.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("rigid_after_spike.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)])
            .blocked(7, 3.80)
            .with_contact_torque(7, 50.0)
            .with_torque_script(vec![(7, 0.0), (7, -0.65), (7, 0.0), (7, 0.0)]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_max_torque = 2.2;
        args.gripper_stall = 0.0;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        assert_eq!(notes.gripper_contacts.len(), 1);
        assert_eq!(
            notes.gripper_contacts[0].reason.as_deref(),
            Some("torque_limit"),
            "single-tick free-air spike must not trigger false deformation_cap on rigid object"
        );
    }

    #[test]
    fn gripper_max_torque_http_ingress_enforces_non_widenable_ceiling() {
        // Default passthrough
        assert_eq!(resolve_play_gripper_max_torque(3.5, None).unwrap(), 3.5);
        assert_eq!(resolve_play_gripper_max_torque(3.5, Some("")).unwrap(), 3.5);
        // Tighter client limit allowed
        assert_eq!(resolve_play_gripper_max_torque(3.5, Some("1.5")).unwrap(), 1.5);
        assert_eq!(resolve_play_gripper_max_torque(3.5, Some("3.5")).unwrap(), 3.5);
        // Widening or disabling an active server ceiling MUST fail closed
        assert!(resolve_play_gripper_max_torque(3.5, Some("3.6")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("6.0")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("0")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("-1.0")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("0.2")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("NaN")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("inf")).is_err());
        assert!(resolve_play_gripper_max_torque(3.5, Some("abc")).is_err());
        // Hard ceiling (6.0 Nm) holds even when server_limit == 0
        assert_eq!(resolve_play_gripper_max_torque(0.0, Some("6.0")).unwrap(), 6.0);
        assert!(resolve_play_gripper_max_torque(0.0, Some("6.1")).is_err());
    }

    #[test]
    fn adaptive_soft_object_caps_deformation_before_crush() {
        // Simulate a soft/hollow cup (touch at 4.00 rad, k_obj = 6.0 Nm/rad) under a
        // high 3.5 Nm torque ceiling. Without deformation capping, closing to 2.40 rad
        // would crush it ~1.4 rad inward; adaptive capping latches near ~3.84 rad
        // (<= ~0.16 rad deformation) with reason="deformation_cap" and estimates k_obj.
        let mut waypoints = Vec::new();
        for step in 0..=45 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 2.40) * (f64::from(step) / 45.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("soft_cup.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)])
            .with_soft_object(7, 4.00, 6.0, 50.0);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_max_torque = 3.5;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        assert!(!notes.gripper_contacts.is_empty(), "soft object must trigger adaptive latch");
        let first = &notes.gripper_contacts[0];
        assert_eq!(first.reason.as_deref(), Some("deformation_cap"));
        assert!(first.deformation_rad.unwrap() >= GRIPPER_MAX_DEFORMATION_RAD);
        let k_est = first.stiffness_nm_per_rad.expect("stiffness must be estimated");
        assert!(k_est < GRIPPER_SOFT_STIFFNESS_NM_PER_RAD, "k_est={k_est}");
        // Jaw stopped well above crush depth (never drove near 2.40 rad).
        assert!(arm.last[1] > 3.55, "soft object must not be crushed (last={})", arm.last[1]);
    }

    #[test]
    fn adaptive_slip_escalation_tightens_within_ceiling_and_unlatches_on_open() {
        // Object initially contacts at 4.00 rad and latches at 2.0 Nm ceiling.
        // Mid-carry, the object slips inward to 3.93 rad; slip escalation steps
        // latched_q tighter to regain hold (within 2.0 Nm ceiling), then unlatches on open.
        let mut waypoints = Vec::new();
        for step in 0..=20 {
            let t = f64::from(step) / 30.0;
            let q = 4.90 - (4.90 - 2.40) * (f64::from(step) / 20.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        for step in 1..=35 {
            let t = (20.0 + f64::from(step)) / 30.0;
            let j1 = 0.20 * (f64::from(step) / 35.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[{j1:.5},2.40000]}}"));
        }
        for step in 1..=10 {
            let t = (55.0 + f64::from(step)) / 30.0;
            let q = 2.40 + (4.90 - 2.40) * (f64::from(step) / 10.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.20000,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("slip_escalate.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)])
            .blocked(7, 4.00)
            .with_contact_torque(7, 40.0)
            .with_slip_after(7, 32, 3.93);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 40.0],
            vec![3.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.gripper_max_torque = 2.0;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        let escalations: Vec<_> = notes
            .gripper_contacts
            .iter()
            .filter(|c| c.reason.as_deref() == Some("slip_escalate"))
            .collect();
        assert!(!escalations.is_empty(), "inward slip drift should trigger slip escalation");
        assert!(escalations.len() <= GRIPPER_SLIP_ESCALATE_MAX_STEPS as usize);
        // Tightened relative to initial latch, yet unlatched cleanly on final open.
        let initial_latched = notes.gripper_contacts[0].latched;
        assert!(escalations[0].latched < initial_latched);
        assert!((arm.last[1] - 4.90).abs() < 1e-3);

        // Helper invariant: next_slip_escalated_latched_q never commands below closed-stop floor.
        let floored = next_slip_escalated_latched_q(0.05, 0.05, 50.0, 3.5, false);
        assert!(floored >= GRASP_CLOSED_STOP_FLOOR_RAD);
    }

    #[test]
    fn gripper_stall_mode_flag_is_validated() {
        assert_eq!(parse_gripper_stall_mode("latch").unwrap(), GripperStallMode::Latch);
        assert_eq!(parse_gripper_stall_mode("ABORT").unwrap(), GripperStallMode::Abort);
        assert!(parse_gripper_stall_mode("ignore").is_err());
    }

    #[test]
    fn fault_abort_is_recorded_in_the_log() {
        // A fault frame propagates as Err out of the play loop, bypassing the
        // abort_reason machinery. The log must still carry the abort timestamp
        // and reason -- on the bench this was the evidence that got discarded.
        let mut waypoints = Vec::new();
        for step in 0..31 {
            let t = f64::from(step) / 30.0;
            let q = 0.1 + 0.4 * (f64::from(step) / 30.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,2],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("fault.json"), &text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]).faults_after(2, 10);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.active_report = true;
        // serve always sets a log path for /play; sample logging is gated on it.
        args.log = Some(PathBuf::from("fault-log.json"));
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let outcome = play(&mut arm, &trajectory, &args, &mut logged, &mut notes);

        let error = outcome.expect_err("the fault frame must abort playback");
        assert!(error.to_string().contains("fault frame"), "{error}");
        let abort = notes.abort.expect("the fault abort is recorded for the log");
        assert!(abort.t > 0.0, "the abort carries the playback timestamp");
        assert!(abort.reason.contains("fault frame"));
        assert!(!logged.is_empty(), "the samples up to the fault survive");
    }

    #[test]
    fn fault_before_the_first_sample_still_leaves_evidence() {
        // The bench's second fault: motor 4's fault frame was already queued at
        // bring-up, so the first command aborted before any sample was logged.
        // The log must still be written -- the abort note alone is the evidence.
        let mut waypoints = Vec::new();
        for step in 0..31 {
            let t = f64::from(step) / 30.0;
            let q = 0.1 + 0.4 * (f64::from(step) / 30.0);
            waypoints.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,2],\"control_hz\":30,\
             \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let trajectory = parse_trajectory(Path::new("fault0.json"), &text).unwrap();
        // bring_up sends 2 initial hold frames (1 per motor); trigger on frame 3
        // (the post-bring-up command) so the fault latches right before play().
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]).faults_after(2, 3);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        // Latch the fault before playback, exactly like a fault frame queued
        // during bring-up: the first play-loop command then refuses to send.
        arm.bring_up().unwrap();
        arm.telemetry_active = true;
        arm.command(&[0.0, 0.1], None, None, false).unwrap();
        assert!(arm.bus.reader_fault().is_some());

        let mut args = Args::default();
        args.execute = true;
        args.active_report = true;
        args.log = Some(PathBuf::from("fault0-log.json"));
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let outcome = play(&mut arm, &trajectory, &args, &mut logged, &mut notes);

        let error = outcome.expect_err("the latched fault must abort playback");
        assert!(error.to_string().contains("fault frame"), "{error}");
        assert!(logged.is_empty(), "the fault hit before the first sample");
        let abort = notes.abort.as_ref().expect("the abort is recorded even with no samples");
        assert!(abort.reason.contains("fault frame"));
        assert!(
            log_has_evidence(&logged, &notes),
            "an abort with zero samples is still worth writing"
        );
    }

    #[test]
    fn log_write_gate_needs_samples_or_a_note() {
        let notes = LogNotes::default();
        assert!(!log_has_evidence(&[], &notes), "nothing to record");
        let sample = LogSample {
            t: 0.0,
            cmd: vec![0.0],
            meas: vec![0.0],
            vel: None,
            tau: None,
            rx_t: None,
        };
        assert!(log_has_evidence(&[sample], &notes), "samples are evidence");
        let mut aborted = LogNotes::default();
        aborted.abort = Some(LogAbort { t: 0.0, reason: "fault frame".into() });
        assert!(log_has_evidence(&[], &aborted), "an abort alone is evidence");
    }

    #[test]
    fn shutdown_cuts_torque_immediately_on_latched_hardware_fault() {
        // P0-1 safety invariant: with a hardware motor fault latched, shut_down
        // must cut torque immediately without ramping, without opening the gripper,
        // and without honoring stay_enabled=true.
        // bring_up sends 2 initial hold frames; trigger on frame 4 (the explicit command).
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]).faults_after(2, 4);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );
        arm.bring_up().unwrap();
        arm.telemetry_active = true;
        arm.command(&[0.3, 0.4], None, None, false).unwrap();
        assert!(arm.bus.reader_fault().is_some(), "the fault is latched");
        assert!(
            arm.command(&[0.35, 0.45], None, None, false).is_err(),
            "the interlock refuses playback commands after a fault"
        );
        let frames_before_shutdown = arm.bus.frames.borrow().len();

        // Even with stay_enabled=true, hardware fault forces immediate torque cut.
        arm.shut_down(true, false).unwrap();

        assert_eq!(
            arm.bus.frames.borrow().len(),
            frames_before_shutdown,
            "must NOT send any ramp/hold MIT frames on a hardware fault"
        );
        assert!((arm.last[0] - 0.3).abs() < 1e-6, "joint 1 did not ramp");
        assert!((arm.last[1] - 0.4).abs() < 1e-6, "joint 2 did not ramp");
        assert!(!arm.is_enabled());
        assert!(arm.bus.enabled.borrow().is_empty(), "torque dropped immediately");
    }

    #[test]
    fn shutdown_cuts_torque_immediately_on_queued_fault_frames() {
        // Synchronous bus path: a queued COMM_FAULT_REPORT frame must latch
        // hardware_fault and cut torque immediately without ramping home.
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );
        arm.bring_up().unwrap();
        *arm.bus.queued_fault.borrow_mut() =
            Some("motor id 2 reported a fault frame: 1040000000000000".into());
        arm.command(&[0.3, 0.4], None, None, false).unwrap();
        assert!(
            arm.bus.poll_available(&arm.ids, &arm.models).is_err(),
            "the strict poll aborts on a fault frame"
        );
        let frames_before_shutdown = arm.bus.frames.borrow().len();

        arm.shut_down(true, false).unwrap();

        assert_eq!(
            arm.bus.frames.borrow().len(),
            frames_before_shutdown,
            "must NOT ramp a faulting motor on queued fault frames"
        );
        assert!((arm.last[0] - 0.3).abs() < 1e-6);
        assert!((arm.last[1] - 0.4).abs() < 1e-6);
        assert!(!arm.is_enabled());
        assert!(arm.bus.enabled.borrow().is_empty(), "torque dropped immediately");
    }

    // -- HTTP server ------------------------------------------------------- //

    fn serve_state(allow_execute: bool, token: &str) -> ServerState {
        ServerState {
            args: ServeArgs {
                allow_execute,
                token: token.to_string(),
                ..ServeArgs::default()
            },
            started: Instant::now(),
            lifecycle: Arc::new(Mutex::new(ControlLifecycle::default())),
            lifecycle_cv: Arc::new(Condvar::new()),
            teleop: Arc::new(Mutex::new(TeleopSlot::default())),
            teleop_wake: Arc::new(Condvar::new()),
        }
    }

    fn http_request(method: &str, path: &str, token: Option<&str>, body: &str) -> Request {
        Request {
            method: method.to_string(),
            path: path.to_string(),
            query: BTreeMap::new(),
            token: token.map(str::to_string),
            body: body.as_bytes().to_vec(),
        }
    }

    #[test]
    fn http_request_line_and_body_are_parsed() {
        let raw = "POST /play?dry=1&kp=50 HTTP/1.1\r\n\
                   Host: pi\r\n\
                   X-Rebot-Token: secret\r\n\
                   Content-Length: 7\r\n\
                   \r\n\
                   {\"a\":1}";
        let mut reader = std::io::Cursor::new(raw.as_bytes());
        let request = read_request(&mut reader, MAX_BODY_BYTES).unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/play");
        assert_eq!(request.query.get("dry").map(String::as_str), Some("1"));
        assert_eq!(request.query.get("kp").map(String::as_str), Some("50"));
        assert_eq!(request.token.as_deref(), Some("secret"));
        assert_eq!(request.body, b"{\"a\":1}");
    }

    #[test]
    fn http_bearer_token_and_bad_length_are_handled() {
        let raw = "GET /pose HTTP/1.1\r\nAuthorization: Bearer abc\r\n\r\n";
        let mut reader = std::io::Cursor::new(raw.as_bytes());
        let request = read_request(&mut reader, MAX_BODY_BYTES).unwrap();
        assert_eq!(request.token.as_deref(), Some("abc"));

        let raw = "POST /play HTTP/1.1\r\nContent-Length: nope\r\n\r\n";
        let mut reader = std::io::Cursor::new(raw.as_bytes());
        assert!(read_request(&mut reader, MAX_BODY_BYTES).is_err());

        let raw = "POST /play HTTP/1.1\r\nContent-Length: 999999\r\n\r\n";
        let mut reader = std::io::Cursor::new(raw.as_bytes());
        let error = read_request(&mut reader, 1024).unwrap_err();
        assert!(error.0.contains("body too large"));
    }

    #[test]
    fn http_requires_the_token_except_for_health() {
        let state = serve_state(false, "secret");
        let (status, _) = route(&state, &http_request("GET", "/health", None, ""));
        assert_eq!(status, 200);

        let (status, _) = route(&state, &http_request("GET", "/pose", None, ""));
        assert_eq!(status, 401);

        let (status, _) = route(&state, &http_request("GET", "/pose", Some("wrong"), ""));
        assert_eq!(status, 401);
    }

    #[test]
    fn http_routes_are_checked() {
        let state = serve_state(false, "secret");
        let (status, _) = route(&state, &http_request("GET", "/nope", Some("secret"), ""));
        assert_eq!(status, 404);

        let (status, _) = route(&state, &http_request("GET", "/play", Some("secret"), ""));
        assert_eq!(status, 405);
    }

    #[test]
    fn http_play_is_gated_and_validated_before_it_spawns() {
        let locked = serve_state(false, "secret");
        let (status, payload) = route(&locked, &http_request("POST", "/play", Some("secret"), "{}"));
        assert_eq!(status, 403);
        assert!(payload["error"].as_str().unwrap().contains("--allow-execute"));

        // Enabled, but the body is not a trajectory: rejected before any spawn,
        // which is why this test can run without CAN or a child process.
        let open = serve_state(true, "secret");
        let (status, payload) = route(&open, &http_request("POST", "/play", Some("secret"), "{\"format\":\"x\"}"));
        assert_eq!(status, 400);
        assert!(payload["error"].as_str().unwrap().contains("rebot-joint-trajectory"));

        let (status, _) = route(&open, &http_request("POST", "/play", Some("secret"), ""));
        assert_eq!(status, 400);
    }

    #[test]
    fn http_token_compare_is_length_aware() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
    }

    #[test]
    fn track_samples_fire_on_the_last_waypoint() {
        let small = track_samples(4);
        assert!(small.contains(&3), "100% must land on the last index: {small:?}");
        assert!(small.iter().all(|&index| index < 4));
        let big = track_samples(600);
        assert!(big.contains(&599), "100% of 600 waypoints is index 599: {big:?}");
        assert!(big.iter().all(|&index| index < 600));
        assert_eq!(track_samples(1), BTreeSet::from([0]));
        assert!(track_samples(0).is_empty());
    }

    #[test]
    fn clamp_u16_nan_is_neutral_not_the_extreme() {
        // u16 0 decodes to -max (-4pi / -Tmax): NaN must fail toward neutral.
        assert_eq!(clamp_u16(f64::NAN), 0x7FFF);
        assert_eq!(clamp_u16(f64::INFINITY), 0x7FFF);
        assert_eq!(clamp_u16(f64::NEG_INFINITY), 0x7FFF);
        assert_eq!(clamp_u16(-1.0), 0);
        assert_eq!(clamp_u16(70000.0), 0xFFFF);
        assert_eq!(clamp_u16(123.4), 123);
    }

    #[test]
    fn post_health_is_405_get_health_is_open() {
        let state = serve_state(false, "secret");
        let (status, _) = route(&state, &http_request("POST", "/health", Some("secret"), ""));
        assert_eq!(status, 405, "POST /health is a wrong method, not a free 200");
        let (status, _) = route(&state, &http_request("GET", "/health", None, ""));
        assert_eq!(status, 200);
    }

    #[test]
    fn stop_on_an_idle_server_reports_nothing_playing() {
        let state = serve_state(true, "secret");
        let (status, body) = route(&state, &http_request("POST", "/stop", Some("secret"), ""));
        assert_eq!(status, 200);
        assert_eq!(body["stopping"], false);
    }

    #[test]
    fn recv_bails_on_a_hung_up_socket_instead_of_spinning() {
        let mut fds = [0i32; 2];
        let rc = unsafe {
            libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        unsafe { libc::close(fds[1]); } // peer gone: POLLHUP on fds[0]
        let bus = CanBus {
            fd: fds[0],
            channel: "test".to_string(),
            reader: None,
            active_reports: Vec::new(),
        };
        let result = bus.recv(Duration::from_millis(200));
        // bus drops here, closing fds[0]; a hung-up bus must error immediately,
        // not busy-spin to the deadline and return Ok(None).
        assert!(result.is_err(), "a hung-up bus must error, not spin");
    }

    #[test]
    fn http_refuses_a_second_play_and_stop_is_gated() {
        let state = serve_state(true, "secret");
        {
            let mut lc = state.lifecycle.lock().unwrap();
            lc.phase = ControlPhase::Active;
            lc.kind = Some(ControlKind::Play);
            lc.generation = 1;
        }
        let payload = "{\"format\":\"rebot-joint-trajectory\",\"ids\":[1],\"control_hz\":30,\
                       \"waypoints\":[{\"t\":0.0,\"q\":[0.0]},{\"t\":0.1,\"q\":[0.1]}]}";
        let (status, body) = route(&state, &http_request("POST", "/play", Some("secret"), payload));
        assert_eq!(status, 409);
        assert!(body["error"].as_str().unwrap().contains("/stop"));

        let locked = serve_state(false, "secret");
        let (status, _) = route(&locked, &http_request("POST", "/stop", Some("secret"), ""));
        assert_eq!(status, 403);

        let idle = serve_state(true, "secret");
        let (status, body) = route(&idle, &http_request("POST", "/stop", Some("secret"), ""));
        assert_eq!(status, 200);
        assert_eq!(body["stopping"], false);
    }

    #[test]
    fn http_query_is_percent_decoded() {
        assert_eq!(percent_decode("50%2C2%3A150"), "50,2:150");
        assert_eq!(percent_decode("a+b"), "a b");
        assert_eq!(percent_decode("plain"), "plain");
        assert_eq!(percent_decode("100%"), "100%");
    }

    #[test]
    fn http_loopback_detection() {
        assert!(is_loopback("127.0.0.1:8081"));
        assert!(is_loopback("localhost:8081"));
        assert!(is_loopback("[::1]:8081"));
        assert!(!is_loopback("0.0.0.0:8081"));
        assert!(!is_loopback("192.168.1.23:8081"));
    }

    #[test]
    fn gripper_stall_requires_error_and_low_velocity() {
        // Normal closing can lag, but the jaw is moving.
        assert!(!gripper_stall_condition(2.44, 2.20, 1.5));
        // A blocked jaw is far from the command and not moving.
        assert!(gripper_stall_condition(2.44, 2.00, 0.0));
        assert!(gripper_stall_condition(4.90, 4.30, -0.01));
        // A small contact gap is not a stall.
        assert!(!gripper_stall_condition(2.44, 2.35, 0.0));
    }

    #[test]
    fn gripper_stall_flag_is_validated() {
        assert!(check_gripper_stall(0.0).is_ok());
        assert!(check_gripper_stall(0.3).is_ok());
        assert!(check_gripper_stall(0.01).is_err());
        assert!(check_gripper_stall(6.0).is_err());
    }

    #[test]
    fn shutdown_ramp_is_three_times_the_normal_return_speed() {
        let from = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.90];
        let to = [0.0_f64; 7];
        let normal = ramp_duration(&from, &to);
        let shutdown = shutdown_ramp_duration(&from, &to);
        assert!(
            (normal - 3.0 * shutdown).abs() < 1e-6,
            "normal {normal} vs shutdown {shutdown}"
        );
        assert!(shutdown < normal);
    }

    #[test]
    fn the_return_ramp_follows_distance_not_a_constant() {
        // A short way back still gets the floor, so it has a beginning and an end.
        let short = ramp_duration(&[0.0, 0.0], &[0.2, 0.0]);
        assert!((short - RETURN_MIN_S).abs() < 1e-9, "short ramp {short}");

        // A long one takes longer, and lands exactly on the speed cap.
        let long = ramp_duration(&[0.0, 0.0], &[2.0, 0.0]);
        assert!(long > short, "long {long} vs short {short}");
        let peak = 0.5 * std::f64::consts::PI * 2.0 / long;
        assert!(
            (peak - RETURN_PEAK_SPEED).abs() < 1e-6,
            "peak {peak} should be {RETURN_PEAK_SPEED}"
        );

        // A constant 1.5 s -- the old behaviour -- would be far above the cap.
        let old_peak = 0.5 * std::f64::consts::PI * 2.0 / 1.5;
        assert!(old_peak > 4.0 * RETURN_PEAK_SPEED);
    }

    // -- P0 / P1 safety, watchdogs, freshness, pacing, coalescing ---------- //

    #[test]
    fn bring_up_refuses_already_enabled_motor_without_disabling_it() {
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]).already_enabled(2);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );

        let err = arm.bring_up().unwrap_err().to_string();
        assert!(err.contains("not disabled before startup"), "{err}");
        assert!(!arm.is_enabled());
        // We never enabled any motor, so we must not touch motor 2 either.
        assert!(arm.bus.disabled_ids.borrow().is_empty());
        assert!(arm.bus.enabled.borrow().contains(&2));
    }

    #[test]
    fn bring_up_refuses_pre_enable_fault_bits_without_auto_clearing() {
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]).with_pre_fault(2, 1 << 2); // overtemp
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );

        let err = arm.bring_up().unwrap_err().to_string();
        assert!(err.contains("active fault before startup"), "{err}");
        assert!(err.contains("overtemperature"), "{err}");
        assert!(!arm.is_enabled());
        assert!(arm.bus.disabled_ids.borrow().is_empty());
    }

    #[test]
    fn bring_up_programs_and_verifies_can_watchdog() {
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        )
        .with_runtime_safety(250, 0);

        arm.bring_up().unwrap();
        let expected_ticks = 250 * CAN_TIMEOUT_TICKS_PER_MS;
        assert_eq!(
            arm.bus.params_u32.borrow().get(&(1, PARAM_CAN_TIMEOUT)),
            Some(&expected_ticks)
        );
        assert_eq!(
            arm.bus.params_u32.borrow().get(&(2, PARAM_CAN_TIMEOUT)),
            Some(&expected_ticks)
        );
        arm.shut_down(false, false).unwrap();
        // Clean disable clears the RAM CAN watchdog back to 0.
        assert_eq!(
            arm.bus.params_u32.borrow().get(&(1, PARAM_CAN_TIMEOUT)),
            Some(&0)
        );

        // A readback mismatch must refuse startup before any motor is enabled.
        let bad = MockBus::new(&[(1, 0.0), (2, 0.1)]).with_watchdog_mismatch(2, 999);
        let mut arm2 = Arm::new(
            bad,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        )
        .with_runtime_safety(250, 0);
        let err = arm2.bring_up().unwrap_err().to_string();
        assert!(err.contains("watchdog readback mismatch"), "{err}");
        assert!(!arm2.is_enabled());
        assert!(arm2.bus.enabled.borrow().is_empty());
    }

    #[test]
    fn atomic_command_batch_sends_zero_frames_on_invalid_joint() {
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );
        arm.bring_up().unwrap();
        let before = arm.bus.frames.borrow().len();

        // Joint 1 is valid, joint 2 has NaN target -> ZERO frames sent.
        assert!(arm.command(&[0.1, f64::NAN], None, None, false).is_err());
        assert_eq!(arm.bus.frames.borrow().len(), before);

        // Joint 1 is valid, joint 2 exceeds effort limit -> ZERO frames sent.
        assert!(arm.command(&[0.1, 0.1], Some(&[1.0, 50.0]), None, false).is_err());
        assert_eq!(arm.bus.frames.borrow().len(), before);
    }

    #[test]
    fn check_against_models_rejects_urdf_effort_and_velocity_overruns() {
        // Motor 2 is RS-06 (60 Nm motor max) but URDF effort limit is 36 Nm;
        // Motor 4 is RS-00 (17 Nm motor max) but URDF effort limit is 14 Nm.
        let over_urdf_effort = r#"{
            "format": "rebot-joint-trajectory", "ids": [2, 4], "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0], "tau": [1.0, 1.0]},
                {"t": 0.02, "q": [0.01, 0.01], "tau": [1.0, 15.0]}
            ]
        }"#;
        let traj = parse_inline(over_urdf_effort).unwrap();
        let models = vec![model("rs-06"), model("rs-00")];
        let err = check_against_models(&traj, &models, 1.0, 0.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("feedforward torque"), "{err}");
        assert!(err.contains("14.0 Nm"), "{err}");

        let over_rs06_vel = r#"{
            "format": "rebot-joint-trajectory", "ids": [2, 4], "control_hz": 100,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0], "v": [0.0, 0.0]},
                {"t": 0.01, "q": [0.25, 0.01], "v": [25.0, 1.0]}
            ]
        }"#;
        let traj_v = parse_inline(over_rs06_vel).unwrap();
        let err_v = check_against_models(&traj_v, &models, 1.0, 0.0)
            .unwrap_err()
            .to_string();
        assert!(err_v.contains("velocity"), "{err_v}");
        assert!(err_v.contains("20.0 rad/s"), "{err_v}");
    }

    #[test]
    fn parse_model_spec_rejects_duplicate_motor_ids() {
        let ids = [1u8, 2, 3, 4];
        let err = parse_model_spec("1:rs-06,1:rs-00", "rs-00", &ids)
            .unwrap_err()
            .to_string();
        assert!(err.contains("duplicate motor ID 1"), "{err}");
    }

    #[test]
    fn playback_aborts_on_stale_rx_feedback() {
        let mut wps = Vec::new();
        for i in 0..30 {
            let t = i as f64 / 50.0;
            let q = 0.005 * i as f64;
            wps.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,2],\"control_hz\":50,\
             \"waypoints\":[{}]}}",
            wps.join(",")
        );
        let trajectory = parse_inline(&text).unwrap();
        // Motor 2 stops sending status frames right after bring-up.
        let mock = MockBus::new(&[(1, 0.0), (2, 0.0)]).silent_after(2, 2);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.feedback_timeout = 0.08;
        args.tx_pace_us = 0;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 1);
        let abort = notes.abort.as_ref().expect("stale feedback must record abort");
        assert!(abort.reason.contains("motor 2 feedback stale"), "{}", abort.reason);
    }

    #[test]
    fn playback_aborts_on_host_watchdog_stall() {
        let mut wps = Vec::new();
        for i in 0..10 {
            let t = i as f64 / 50.0;
            let q = 0.005 * i as f64;
            wps.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{q:.5}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,2],\"control_hz\":50,\
             \"waypoints\":[{}]}}",
            wps.join(",")
        );
        let trajectory = parse_inline(&text).unwrap();
        // Each motor send stalls 60 ms -> 120 ms per tick > 60 ms host watchdog.
        let mock = MockBus::new(&[(1, 0.0), (2, 0.0)]).with_send_delay(Duration::from_millis(60));
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.watchdog_ms = 60;
        args.feedback_timeout = 0.0;
        args.tx_pace_us = 0;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 1);
        let abort = notes.abort.as_ref().expect("watchdog stall must record abort");
        assert!(abort.reason.contains("host command-completion watchdog"), "{}", abort.reason);
    }

    #[test]
    fn playback_coalesces_late_interior_ticks_without_dropping_ends_or_holds() {
        // 10 motion waypoints spaced 10 ms apart (100 Hz) + 3 hold waypoints at the end.
        let mut wps = Vec::new();
        for i in 0..10 {
            let t = i as f64 * 0.01;
            let q = 0.01 * i as f64;
            wps.push(format!("{{\"t\":{t:.4},\"q\":[{q:.4}]}}"));
        }
        for i in 10..13 {
            let t = i as f64 * 0.01;
            wps.push(format!("{{\"t\":{t:.4},\"q\":[0.0900]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1],\"control_hz\":100,\
             \"waypoints\":[{}]}}",
            wps.join(",")
        );
        let trajectory = parse_inline(&text).unwrap();
        // 35 ms per send at 100 Hz forces interior motion ticks to fall behind.
        let mock = MockBus::new(&[(1, 0.0)]).with_send_delay(Duration::from_millis(35));
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.watchdog_ms = 0;
        args.feedback_timeout = 0.0;
        args.tx_pace_us = 0;
        args.log = Some(PathBuf::from("coalesce.json"));
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        assert!(
            notes.coalesced_ticks.unwrap_or(0) > 0,
            "late interior ticks should be coalesced"
        );
        // First and final waypoints and hold samples are preserved.
        assert!((logged.first().unwrap().cmd[0] - 0.0).abs() < 1e-6);
        assert!((logged.last().unwrap().cmd[0] - 0.09).abs() < 1e-6);
        let hold_count = logged.iter().filter(|s| (s.cmd[0] - 0.09).abs() < 1e-6).count();
        assert!(hold_count >= 3, "hold samples must not be dropped (got {hold_count})");
    }

    #[test]
    fn tx_pacing_spaces_consecutive_motor_frames() {
        let mock = MockBus::new(&[(1, 0.0), (2, 0.0), (3, 0.0)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2, 3],
            vec![model("rs-00"), model("rs-00"), model("rs-00")],
            vec![50.0, 50.0, 50.0],
            vec![3.0, 3.0, 3.0],
            30,
        )
        .with_runtime_safety(0, 1_000); // 1 ms pacing for unambiguous test measurement
        arm.bring_up().unwrap();
        arm.bus.send_times.borrow_mut().clear();

        arm.command(&[0.1, 0.1, 0.1], None, None, false).unwrap();
        let times = arm.bus.send_times.borrow();
        assert_eq!(times.len(), 3);
        let span = times[2].duration_since(times[0]);
        assert!(
            span >= Duration::from_micros(1_800),
            "expected >= 1.8 ms across 2 pacing gaps, got {span:?}"
        );
    }

    #[test]
    fn signal_interrupt_exits_130_and_shuts_down_cleanly() {
        let trajectory = parse_trajectory(
            Path::new("mini_trajectory.json"),
            include_str!("../testdata/mini_trajectory.json"),
        )
        .unwrap();
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.tx_pace_us = 0;
        let stop = AtomicBool::new(true); // simulate SIGINT/SIGTERM received
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play_with_stop(&mut arm, &trajectory, &args, &mut logged, &mut notes, &stop)
            .unwrap();
        assert_eq!(code, 130);
        assert!(logged.is_empty());
        arm.shut_down(false, false).unwrap();
        assert!(!arm.is_enabled());
        assert!(arm.bus.enabled.borrow().is_empty());
    }

    #[test]
    fn telemetry_records_rx_seq_timestamp_and_rejects_status_fault_bits() {
        let telemetry = Telemetry::new(vec![1, 2], vec![model("rs-00"), model("rs-00")]);
        let ok_frame = Frame {
            id: (COMM_OPERATION_STATUS << 24) | (2 << 22) | (1 << 8) | u32::from(HOST_ID),
            data: [0x7f, 0xff, 0x7f, 0xff, 0x7f, 0xff, 0x00, 0xfa],
            len: 8,
        };
        telemetry.handle(ok_frame);
        let snap = telemetry.latest_snapshot().unwrap();
        assert_eq!(snap.rx_seq[0], 1);
        assert_eq!(snap.rx_seq[1], 0);
        assert!(snap.rx_at[0].is_some());
        assert!(snap.rx_at[1].is_none());
        assert_eq!(snap.states[0].unwrap().mode, 2);
        assert!(telemetry.fault().is_none());

        // Type-2 frame with overcurrent bit (bit 17 -> fault_bits bit 1) must latch fault.
        let fault_frame = Frame {
            id: (COMM_OPERATION_STATUS << 24) | (1 << 17) | (2 << 8) | u32::from(HOST_ID),
            data: [0x7f, 0xff, 0x7f, 0xff, 0x7f, 0xff, 0x00, 0xfa],
            len: 8,
        };
        telemetry.handle(fault_frame);
        let fault = telemetry.fault().expect("status fault bits must latch fault");
        assert!(fault.contains("overcurrent"), "{fault}");
    }

    #[test]
    fn playback_logs_per_motor_rx_timestamps_and_velocity() {
        let trajectory = parse_trajectory(
            Path::new("mini_trajectory.json"),
            include_str!("../testdata/mini_trajectory.json"),
        )
        .unwrap();
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.tx_pace_us = 0;
        args.log = Some(PathBuf::from("memory.json"));
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        assert_eq!(logged.len(), trajectory.raw.waypoints.len());
        for sample in &logged {
            let rx_t = sample.rx_t.as_ref().expect("rx_t logged per sample");
            let vel = sample.vel.as_ref().expect("vel logged per sample");
            assert_eq!(rx_t.len(), trajectory.ids.len());
            assert_eq!(vel.len(), trajectory.ids.len());
            assert!(rx_t.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
        // Monotonic non-decreasing rx_t per motor across ticks.
        for pair in logged.windows(2) {
            let a = pair[0].rx_t.as_ref().unwrap();
            let b = pair[1].rx_t.as_ref().unwrap();
            for j in 0..a.len() {
                assert!(b[j] + 1e-6 >= a[j], "rx_t regressed on motor {j}: {} -> {}", a[j], b[j]);
            }
        }
        // Backward-compatibility: None fields are omitted from JSON.
        let legacy = LogSample {
            t: 0.0,
            cmd: vec![0.0],
            meas: vec![0.0],
            vel: None,
            tau: None,
            rx_t: None,
        };
        let encoded = serde_json::to_string(&legacy).unwrap();
        assert!(!encoded.contains("rx_t") && !encoded.contains("vel") && !encoded.contains("tau"), "{encoded}");
    }

    #[test]
    fn mid_playback_stop_records_abort_and_preserves_jaw_opening() {
        let mut wps = Vec::new();
        for k in 0..25 {
            let t = f64::from(k) * 0.02;
            let q7 = (f64::from(k) * 0.21).min(0.84);
            wps.push(format!(
                r#"{{"t": {t:.2}, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {q7:.2}]}}"#
            ));
        }
        let json_traj = format!(
            r#"{{
            "format": "rebot-joint-trajectory",
            "version": 1,
            "control_hz": 50,
            "ids": [1, 2, 3, 4, 5, 6, 7],
            "waypoints": [{}]
        }}"#,
            wps.join(",")
        );
        let trajectory = parse_trajectory(Path::new("stop_test.json"), &json_traj).unwrap();
        let mock = MockBus::new(&[
            (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0),
        ]);
        let mut arm = Arm::new(
            mock,
            trajectory.ids.clone(),
            vec![
                model("rs-06"), model("rs-06"), model("rs-06"),
                model("rs-00"), model("rs-00"), model("rs-00"), model("rs-00"),
            ],
            vec![50.0, 150.0, 150.0, 50.0, 50.0, 50.0, 50.0],
            vec![3.0, 10.0, 10.0, 5.0, 4.0, 4.0, 4.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.tx_pace_us = 0;
        args.log = Some(PathBuf::from("memory.json"));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_trigger = Arc::clone(&stop);
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(160));
            stop_trigger.store(true, Ordering::SeqCst);
        });
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play_with_stop(&mut arm, &trajectory, &args, &mut logged, &mut notes, &stop)
            .unwrap();
        let _ = trigger.join();
        assert_eq!(code, 130);
        assert!(notes.abort.is_some(), "mid-playback stop must record notes.abort");
        assert!(
            arm.start[6] > 0.5,
            "mid-playback stop must preserve held jaw opening instead of crushing to 0.0, got {}",
            arm.start[6]
        );
        arm.shut_down(false, false).unwrap();
    }

    #[test]
    fn evaluate_grasp_check_handles_soft_hard_air_and_closed_stop() {
        // 1. Soft plush body: settled compliance +0.027 rad at kp=50 -> pass as soft.
        let soft = evaluate_grasp_check(1, 13.2, 0.809, 0.836, -1.35, 50.0, false, 0.04);
        assert!(soft.grasped);
        assert_eq!(soft.object_type, "soft");
        assert_eq!(soft.reason, "compliance");

        // 2. Hard rigid object via stall latch -> pass as hard.
        let hard = evaluate_grasp_check(1, 13.2, 1.92, 2.00, -4.0, 50.0, true, 0.04);
        assert!(hard.grasped);
        assert_eq!(hard.object_type, "hard");
        assert_eq!(hard.reason, "hard_latch");

        // 3. Hard object that latched then slipped out -> fail as slipped_after_latch.
        let slipped = evaluate_grasp_check(1, 13.2, 1.92, 1.922, -0.05, 50.0, true, 0.04);
        assert!(!slipped.grasped);
        assert_eq!(slipped.reason, "slipped_after_latch");

        // 4. Missed grasp gripping empty air at 0.809 rad -> fail as no_contact.
        let air = evaluate_grasp_check(1, 13.2, 0.809, 0.812, -0.05, 50.0, false, 0.04);
        assert!(!air.grasped);
        assert_eq!(air.reason, "no_contact");

        // 5. Full-close (-0.015) on empty air hits mechanical stop (~0.000 rad):
        //    meas - cmd = +0.015 rad, MUST be rejected as closed_to_stop!
        let stop = evaluate_grasp_check(1, 13.2, -0.015, 0.000, -0.75, 50.0, false, 0.04);
        assert!(!stop.grasped);
        assert_eq!(stop.reason, "closed_to_stop");

        // 6. Gain-normalized preload & torque check across kp=25 and kp=100.
        assert!((gripper_contact_preload(50.0) - 0.08).abs() < 1e-9);
        assert!((gripper_contact_preload(100.0) - 0.04).abs() < 1e-9);
        assert!((gripper_contact_preload(25.0) - 0.14).abs() < 1e-9);
        let low_kp_soft = evaluate_grasp_check(1, 13.2, 0.809, 0.831, -0.55, 25.0, false, 0.04);
        assert!(low_kp_soft.grasped);
        let high_kp_hard = evaluate_grasp_check(1, 13.2, 0.809, 0.815, -0.60, 100.0, false, 0.04);
        assert!(high_kp_hard.grasped);
    }

    #[test]
    fn motor7_proprioception_aborts_air_and_passes_soft_and_hard_grasps() {
        // Shared pick-and-place trajectory with a grasp_check window at [0.40, 0.55].
        let mut waypoints = Vec::new();
        for step in 0..=10 {
            let t = f64::from(step) * 0.02;
            let q7 = 2.50 - (2.50 - 0.809) * (f64::from(step) / 10.0);
            waypoints.push(format!("{{\"t\":{t:.3},\"q\":[0.0,{q7:.4}]}}"));
        }
        // Hold + lift + transit to place (0.22..1.00)
        for step in 11..=50 {
            let t = f64::from(step) * 0.02;
            let j1 = 0.4 * ((f64::from(step) - 10.0) / 40.0);
            waypoints.push(format!("{{\"t\":{t:.3},\"q\":[{j1:.4},0.8090]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":50,\
              \"grasp_checks\":[{{\"marker\":1,\"t_start\":0.40,\"t_end\":0.56,\"target_q\":0.809}}],\
              \"waypoints\":[{}]}}",
            waypoints.join(",")
        );
        let traj = parse_trajectory(Path::new("grasp_prop.json"), &text).unwrap();

        // Case A: Air grip -> aborts immediately at t=0.56 with EXIT_GRASP_MISSED (3).
        {
            let mock = MockBus::new(&[(1, 0.0), (7, 2.50)]);
            let mut arm = Arm::new(
                mock, traj.ids.clone(),
                vec![model("rs-00"), model("rs-00")],
                vec![50.0, 50.0], vec![3.0, 4.0], traj.hz,
            );
            let mut args = Args::default();
            args.execute = true;
            args.tx_pace_us = 0;
            args.gripper_stall = 0.2;
            args.log = Some(PathBuf::from("air.json"));
            let mut logged = Vec::new();
            let mut notes = LogNotes::default();
            let code = play(&mut arm, &traj, &args, &mut logged, &mut notes).unwrap();
            assert_eq!(code, EXIT_GRASP_MISSED, "empty air must exit with EXIT_GRASP_MISSED");
            assert!(notes.abort.is_some());
            assert_eq!(notes.grasp_checks.len(), 1);
            assert!(!notes.grasp_checks[0].grasped);
            assert_eq!(notes.grasp_checks[0].reason, "no_contact");
            // Aborted before completing place transit (j1 < 0.35).
            assert!(arm.last[0] < 0.30, "should abort before transit, got j1={}", arm.last[0]);
            assert!(logged.iter().all(|s| s.tau.is_some()), "LogSample.tau should be populated");
        }

        // Case B: Soft plush body holding +0.028 rad compliance -> passes and finishes transit.
        {
            let mock = MockBus::new(&[(1, 0.0), (7, 2.50)]).blocked(7, 0.837);
            let mut arm = Arm::new(
                mock, traj.ids.clone(),
                vec![model("rs-00"), model("rs-00")],
                vec![50.0, 50.0], vec![3.0, 4.0], traj.hz,
            );
            let mut args = Args::default();
            args.execute = true;
            args.tx_pace_us = 0;
            args.gripper_stall = 0.2;
            let mut logged = Vec::new();
            let mut notes = LogNotes::default();
            let code = play(&mut arm, &traj, &args, &mut logged, &mut notes).unwrap();
            assert_eq!(code, 0, "soft plush compliance grasp must complete playback");
            assert!(notes.abort.is_none());
            assert_eq!(notes.grasp_checks.len(), 1);
            assert!(notes.grasp_checks[0].grasped);
            assert_eq!(notes.grasp_checks[0].object_type, "soft");
            assert!((arm.last[0] - 0.40).abs() < 1e-2);
        }

        // Case C: Hard rigid object blocked at 1.60 rad -> latches and passes as hard_latch.
        {
            let mock = MockBus::new(&[(1, 0.0), (7, 2.50)]).blocked(7, 1.60);
            let mut arm = Arm::new(
                mock, traj.ids.clone(),
                vec![model("rs-00"), model("rs-00")],
                vec![50.0, 50.0], vec![3.0, 4.0], traj.hz,
            );
            let mut args = Args::default();
            args.execute = true;
            args.tx_pace_us = 0;
            args.gripper_stall = 0.15;
            args.gripper_stall_mode = GripperStallMode::Latch;
            let mut logged = Vec::new();
            let mut notes = LogNotes::default();
            let code = play(&mut arm, &traj, &args, &mut logged, &mut notes).unwrap();
            assert_eq!(code, 0, "hard rigid object latch grasp must complete playback");
            assert!(notes.abort.is_none());
            assert_eq!(notes.gripper_contacts.len(), 1);
            assert_eq!(notes.grasp_checks.len(), 1);
            assert!(notes.grasp_checks[0].grasped);
            assert_eq!(notes.grasp_checks[0].object_type, "hard");
            assert_eq!(notes.grasp_checks[0].reason, "hard_latch");
            assert!((arm.last[0] - 0.40).abs() < 1e-2);
        }
    }

    #[test]
    fn shutdown_ramps_tau_ff_and_velocity_smoothly_without_step_shock() {
        // Reproduces the extended-arm abort handoff (ec2b30 / 6ef68e):
        // j2 carrying -11.4 Nm gravity feedforward and j4 moving at -0.80 rad/s.
        // shut_down() must neither drop tau_ff -> 0 on tick 0 nor slam j4 vel -> 0,
        // and must pass through the lifted unpark stage before lowering onto zero.
        let mock = MockBus::new(&[
            (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0),
        ]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![
                model("rs-06"), model("rs-06"), model("rs-06"),
                model("rs-00"), model("rs-00"), model("rs-00"), model("rs-00"),
            ],
            vec![50.0, 150.0, 150.0, 50.0, 50.0, 50.0, 50.0],
            vec![3.0, 10.0, 10.0, 5.0, 4.0, 4.0, 4.0],
            50,
        );
        arm.bring_up().unwrap();
        // Simulate last active playback command at extended reach with gravity tau_ff + velocity.
        arm.command(
            &[-0.4, 2.3, 1.2, 1.1, 0.0, 0.0, 2.0],
            Some(&[0.0, -11.4, 5.8, 2.0, 0.0, 0.0, 0.0]),
            Some(&[0.0, -0.15, 0.0, -0.80, 0.0, 0.0, 0.0]),
            false,
        )
        .unwrap();
        arm.bus.frames.borrow_mut().clear();

        arm.shut_down(false, false).unwrap();

        let frames = arm.bus.frames.borrow();
        let j2: Vec<&MockFrame> = frames.iter().filter(|f| f.device == 2).collect();
        let j4: Vec<&MockFrame> = frames.iter().filter(|f| f.device == 4).collect();
        assert!(j2.len() > 50, "expected full two-stage shutdown ramp, got {}", j2.len());
        // MockBus decodes MIT frames using rs-00 scaling (17 Nm vs rs-06 60 Nm).
        let rs06_to_mock = model("rs-00").torque / model("rs-06").torque;
        let expected_j2_tau = -11.4 * rs06_to_mock;
        // Tick 0 of shutdown must preserve j2 gravity feedforward (no 11.4 Nm drop shock).
        assert!(
            (j2[0].torque - expected_j2_tau).abs() < 0.10,
            "first shutdown tick dropped j2 tau_ff from {expected_j2_tau:.3} to {}",
            j2[0].torque
        );
        // Tick 0 of shutdown must brake j4 smoothly instead of stepping -0.80 -> 0.
        assert!(
            j4[0].velocity < -0.65,
            "first shutdown tick slammed j4 velocity to {}",
            j4[0].velocity
        );
        // No single-tick torque jump > 0.6 Nm (in rs-06 Nm) on j2 across the entire shutdown.
        let max_dtau_nm = j2
            .windows(2)
            .map(|w| (w[1].torque - w[0].torque).abs() / rs06_to_mock)
            .fold(0.0_f64, f64::max);
        assert!(
            max_dtau_nm < 0.6,
            "j2 shutdown tau_ff jump {max_dtau_nm:.3} Nm exceeds 0.6 Nm smooth limit"
        );
        // Final commanded torque and position arrive cleanly at home [0..0].
        let last_j2 = j2.last().unwrap();
        assert!(last_j2.position.abs() < 1e-2, "j2 did not reach home: {}", last_j2.position);
        assert!(last_j2.torque.abs() < 0.05, "j2 tau_ff not faded to 0: {}", last_j2.torque);
        // Verify two-stage unpark passed near 25 deg (~0.436 rad) with j4 already near 0.
        let passed_unpark = j2.iter().zip(j4.iter()).any(|(f2, f4)| {
            (f2.position - 25.0_f64.to_radians()).abs() < 0.03 && f4.position.abs() < 0.05
        });
        assert!(passed_unpark, "shutdown did not clear j4 via lifted unpark stage before park");
        // After reaching home, gripper motor 7 opened to full open so next run starts open.
        assert!(
            (arm.last[6] - GRIPPER_OPEN_RAD).abs() < 1e-2,
            "gripper did not open after ramp home: {}",
            arm.last[6]
        );
    }

    #[test]
    fn shutdown_opens_gripper_only_after_arm_reaches_home() {
        // Arm starts parked with jaws closed (0.0), moves to extended pose with jaws at 0.50.
        // shut_down() must bring j1..j6 home FIRST while holding j7 at 0.50, and only
        // open j7 -> GRIPPER_OPEN_RAD after j1..j6 are parked at 0.0.
        let mock = MockBus::new(&[
            (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0),
        ]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![
                model("rs-06"), model("rs-06"), model("rs-06"),
                model("rs-00"), model("rs-00"), model("rs-00"), model("rs-00"),
            ],
            vec![50.0, 150.0, 150.0, 50.0, 50.0, 50.0, 50.0],
            vec![3.0, 10.0, 10.0, 5.0, 4.0, 4.0, 4.0],
            50,
        );
        arm.bring_up().unwrap();
        arm.command(&[0.2, 1.2, 0.8, 0.4, 0.0, 0.0, 0.50], None, None, false)
            .unwrap();
        arm.bus.frames.borrow_mut().clear();

        arm.shut_down(false, false).unwrap();

        let frames = arm.bus.frames.borrow();
        let j2: Vec<&MockFrame> = frames.iter().filter(|f| f.device == 2).collect();
        let j7: Vec<&MockFrame> = frames.iter().filter(|f| f.device == 7).collect();
        assert_eq!(j2.len(), j7.len());
        // At the first tick where j7 moves above 0.55 rad, j2 must already be at home (< 0.02 rad).
        let open_start_idx = j7
            .iter()
            .position(|f| f.position > 0.55)
            .expect("gripper should open after ramp home");
        assert!(
            j2[open_start_idx].position.abs() < 0.02,
            "j2 should already be home before gripper opens, got j2={}",
            j2[open_start_idx].position
        );
        // Final gripper command is full open (4.90 rad).
        let last_j7 = j7.last().unwrap();
        assert!(
            (last_j7.position - GRIPPER_OPEN_RAD).abs() < 1e-2,
            "expected gripper open at {GRIPPER_OPEN_RAD}, got {}",
            last_j7.position
        );
    }

    #[test]
    fn shutdown_keeps_already_open_gripper_open_without_closing() {
        // Arm started closed (start[6] = 0.0), trajectory released object and finished
        // with jaws open (last[6] = 4.90). shut_down() must NEVER close j7 on the way home.
        let mock = MockBus::new(&[
            (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0), (7, 0.0),
        ]);
        let mut arm = Arm::new(
            mock,
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![
                model("rs-06"), model("rs-06"), model("rs-06"),
                model("rs-00"), model("rs-00"), model("rs-00"), model("rs-00"),
            ],
            vec![50.0, 150.0, 150.0, 50.0, 50.0, 50.0, 50.0],
            vec![3.0, 10.0, 10.0, 5.0, 4.0, 4.0, 4.0],
            50,
        );
        arm.bring_up().unwrap();
        arm.command(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, GRIPPER_OPEN_RAD], None, None, false)
            .unwrap();
        arm.bus.frames.borrow_mut().clear();

        arm.shut_down(false, false).unwrap();

        let frames = arm.bus.frames.borrow();
        let j7: Vec<&MockFrame> = frames.iter().filter(|f| f.device == 7).collect();
        assert!(!j7.is_empty());
        let min_j7 = j7.iter().map(|f| f.position).fold(f64::INFINITY, f64::min);
        assert!(
            min_j7 > GRIPPER_OPEN_RAD - 0.05,
            "shutdown closed an already-open gripper down to {min_j7:.3}"
        );
        assert!((arm.last[6] - GRIPPER_OPEN_RAD).abs() < 1e-2);
    }

    #[test]
    fn shutdown_holds_gripper_when_hold_flag_is_set() {
        // When hold_gripper_on_shutdown is set (e.g., stall, /stop, or latched grasp),
        // shut_down() must NOT open motor 7 to full open.
        let mock = MockBus::new(&[(1, 0.0), (7, 2.0)]);
        let mut arm = Arm::new(
            mock,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm.bring_up().unwrap();
        arm.command(&[0.3, 2.0], None, None, false).unwrap();
        arm.hold_gripper_on_shutdown = true;
        arm.shut_down(false, false).unwrap();

        assert!((arm.last[0] - 0.0).abs() < 1e-2, "arm joint 1 returned home");
        assert!(
            (arm.last[1] - 2.0).abs() < 1e-2,
            "held gripper must stay at 2.0 rad instead of opening, got {}",
            arm.last[1]
        );
    }

    #[test]
    fn play_http_validates_start_at_ms_query_param() {
        let open = serve_state(true, "secret");
        let payload = "{\"format\":\"rebot-joint-trajectory\",\"ids\":[1],\"control_hz\":50,\
                       \"waypoints\":[{\"t\":0.0,\"q\":[0.0]},{\"t\":0.02,\"q\":[0.02]}]}";

        let mut req_bad = http_request("POST", "/play", Some("secret"), payload);
        req_bad.query.insert("start_at_ms".into(), "nope".into());
        let (status, _) = route(&open, &req_bad);
        assert_eq!(status, 400);

        let mut req_far = http_request("POST", "/play", Some("secret"), payload);
        req_far.query.insert("start_at_ms".into(), (unix_now_ms() + 60_000).to_string());
        let (status, _) = route(&open, &req_far);
        assert_eq!(status, 400);

        let mut req_stale = http_request("POST", "/play", Some("secret"), payload);
        req_stale.query.insert("start_at_ms".into(), unix_now_ms().saturating_sub(10_000).to_string());
        let (status, _) = route(&open, &req_stale);
        assert_eq!(status, 409);
    }

    #[test]
    fn play_waits_for_start_at_ms_while_holding_start_pose() {
        let mock = MockBus::new(&[(1, 0.0)]);
        let mut arm = Arm::new(
            mock,
            vec![1],
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            50,
        );
        let raw = "{\"format\":\"rebot-joint-trajectory\",\"ids\":[1],\"control_hz\":50,\
                   \"waypoints\":[{\"t\":0.0,\"q\":[0.0]},{\"t\":0.02,\"q\":[0.02]}]}";
        let traj = parse_trajectory(Path::new("<test>"), raw).unwrap();
        let target_ms = unix_now_ms() + 60;
        let mut args = Args::default();
        args.execute = true;
        args.tx_pace_us = 0;
        args.start_at_ms = Some(target_ms);
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &traj, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        let started_at = notes.started_at_ms.expect("started_at_ms should be recorded");
        assert!(
            started_at >= target_ms,
            "started_at_ms {started_at} preceded target_ms {target_ms}"
        );
    }

    #[test]
    fn teleop_loop_brings_up_clamps_steps_and_disables_on_stop() {
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 200,
            max_step_rad: 0.05,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);

        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(1, 0.25), (2, 1.0)]);
            let cancel = AtomicBool::new(false);
            run_teleop_loop(
                mock,
                vec![1, 2],
                vec![model("rs-00"), model("rs-00")],
                vec![50.0, 50.0],
                vec![3.0, 3.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel,
                None,
                Some(ready_tx),
            )
            .unwrap();
        });

        let initial_q = ready_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("ready channel")
            .expect("bring_up must succeed");
        assert!((initial_q[0] - 0.25).abs() < 1e-6);
        assert!((initial_q[1] - 1.0).abs() < 1e-6);

        // Push a large step and verify per-tick slew clamping
        {
            let mut s = slot.lock().unwrap();
            assert!(s.active);
            s.last_seq = 1;
            s.last_rx = Instant::now();
            s.q_target = vec![1.25, 1.0];
        }
        thread::sleep(Duration::from_millis(35));
        {
            let s = slot.lock().unwrap();
            assert!(s.q_cmd[0] > 0.25, "motor 1 should have stepped toward target");
            assert!(s.q_cmd[0] < 1.0, "slew clamp must prevent instant jump");
        }

        // Stop cleanly via TeleopSlot + condvar (gentle return home)
        {
            let mut s = slot.lock().unwrap();
            s.active = false;
            s.stop_requested = true;
            wake.notify_all();
        }
        handle.join().unwrap();
        let s = slot.lock().unwrap();
        assert!(!s.active);
        assert!(s.fault.is_none());
    }

    #[test]
    fn teleop_loop_aborts_immediately_on_motor_fault_frame() {
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 500,
            max_step_rad: 0.05,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);

        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(1, 0.0)]).faults_after(1, 2);
            let cancel = AtomicBool::new(false);
            let _ = run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel,
                None,
                Some(ready_tx),
            );
        });

        ready_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("ready channel")
            .expect("bring_up must succeed");
        handle.join().unwrap();

        let s = slot.lock().unwrap();
        assert!(!s.active, "teleop must stop on motor fault");
        assert!(
            s.fault
                .as_deref()
                .unwrap_or("")
                .contains("reported a fault frame"),
            "expected motor fault message, got {:?}",
            s.fault
        );
    }

    #[test]
    fn teleop_http_routes_validate_methods_pose_and_tau_ff() {
        let locked = serve_state(false, "sec");
        let (st, _) = route(&locked, &http_request("POST", "/teleop/start", Some("sec"), "{}"));
        assert_eq!(st, 403);

        let state = serve_state(true, "sec");
        for path in ["/teleop/start", "/teleop/setpoint", "/teleop/stop"] {
            let (st, _) = route(&state, &http_request("GET", path, Some("sec"), ""));
            assert_eq!(st, 405, "GET {path} must be 405");
        }
        let h = health(&state);
        assert_eq!(h["teleop_active"], false);

        // Simulate active teleop slot to test setpoint validation and cached GET /pose
        {
            let mut s = state.teleop.lock().unwrap();
            s.active = true;
            s.ids = vec![1, 2];
            s.q_cmd = vec![0.1, 0.2];
            s.q_target = vec![0.1, 0.2];
            s.q_meas = vec![0.11, 0.22];
            s.tau_ff = vec![0.0, 0.0];
            s.tau_ff_target = vec![0.0, 0.0];
        }
        let (st_pose, pose) = route(&state, &http_request("GET", "/pose", Some("sec"), ""));
        assert_eq!(st_pose, 200);
        assert_eq!(pose["ids"], serde_json::json!([1, 2]));
        assert_eq!(pose["q"], serde_json::json!([0.11, 0.22]));

        // Wrong-length tau_ff must be 400
        let (st_bad_tau, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":1,"q":[0.1,0.2],"tau_ff":[0.5]}"#),
        );
        assert_eq!(st_bad_tau, 400);

        // Out-of-range joint angle (joint 2 limit is [0.0, 3.14]) and excessive tau_ff (> 36 Nm) must be 400
        let (st_bad_q, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":2,"q":[0.1,-1.0]}"#),
        );
        assert_eq!(st_bad_q, 400);
        let (st_high_tau, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":3,"q":[0.1,0.2],"tau_ff":[99.0,0.0]}"#),
        );
        assert_eq!(st_high_tau, 400);

        // Valid setpoint + stale drop
        let (st_ok, body_ok) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":5,"q":[0.15,0.25],"tau_ff":[0.1,-0.2]}"#),
        );
        assert_eq!(st_ok, 200);
        assert_eq!(body_ok["dropped"], false);
        let (st_stale, body_stale) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":5,"q":[0.3,0.3]}"#),
        );
        assert_eq!(st_stale, 200);
        assert_eq!(body_stale["dropped"], true);

        // Missing or negative seq must be rejected with 400 (no silent default to 0)
        for bad_body in [
            r#"{"q":[0.15,0.25]}"#,
            r#"{"seq":-1,"q":[0.15,0.25]}"#,
            r#"{"seq":"10","q":[0.15,0.25]}"#,
        ] {
            let (st_bad_seq, _) = route(
                &state,
                &http_request("POST", "/teleop/setpoint", Some("sec"), bad_body),
            );
            assert_eq!(st_bad_seq, 400, "expected 400 for {bad_body}");
        }
    }

    #[test]
    fn teleop_safety_kernel_enforces_ceilings_and_slew_invariants() {
        // Oversized max_step passed to clamp_teleop_vec is unconditionally capped at MAX_TELEOP_STEP_RAD.
        let prev = vec![0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0];
        let target = vec![2.5, 3.0, 3.0, -1.5, 1.5, -3.0, 4.5];
        let next = clamp_teleop_vec(&prev, &target, 10.0);
        for (p, n) in prev.iter().zip(next.iter()) {
            assert!(
                (n - p).abs() <= MAX_TELEOP_STEP_RAD + 1e-12,
                "slew step violated ceiling: delta={}",
                (n - p).abs()
            );
        }

        // Watchdog & step ceilings are also enforced inside run_teleop_loop even if slot had larger values.
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 9999,
            max_step_rad: 9.9,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(1, 0.0)]);
            let cancel = AtomicBool::new(false);
            run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel,
                None,
                Some(ready_tx),
            )
            .unwrap();
        });
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        {
            let mut s = slot.lock().unwrap();
            s.last_seq = 1;
            s.last_rx = Instant::now();
            s.q_target = vec![2.5];
        }
        // After 1 tick (~20ms), q_cmd must never have jumped more than MAX_TELEOP_STEP_RAD per tick.
        thread::sleep(Duration::from_millis(25));
        {
            let s = slot.lock().unwrap();
            assert!(s.q_cmd[0] <= 2.0 * MAX_TELEOP_STEP_RAD + 1e-6, "q_cmd jumped too far: {}", s.q_cmd[0]);
        }
        // Watchdog must trip well before 9999ms because watchdog_ms is capped at MAX_TELEOP_WATCHDOG_MS (500ms).
        thread::sleep(Duration::from_millis(MAX_TELEOP_WATCHDOG_MS + 100));
        {
            let s = slot.lock().unwrap();
            assert!(s.watchdog_tripped, "watchdog must trip within MAX_TELEOP_WATCHDOG_MS");
        }
        {
            let mut s = slot.lock().unwrap();
            s.active = false;
            s.stop_requested = true;
            wake.notify_all();
        }
        handle.join().unwrap();
    }

    #[test]
    fn teleop_safety_kernel_caps_velocity_across_hz_resets_omitted_tau_and_aborts_on_following_error() {
        // High hz (100 Hz) must still respect MAX_TELEOP_VEL_RAD_S (6.0 rad/s -> <= 0.06 rad/tick).
        let step_100 = effective_teleop_step(MAX_TELEOP_STEP_RAD, 100);
        assert!(
            step_100 * 100.0 <= MAX_TELEOP_VEL_RAD_S + 1e-9,
            "100 Hz velocity exceeded ceiling: {}",
            step_100 * 100.0
        );

        // tau_ff > 50% URDF effort limit rejected, and omitting tau_ff resets tau_ff_target to 0.
        let state = serve_state(true, "sec");
        {
            let mut s = state.teleop.lock().unwrap();
            s.active = true;
            s.ids = vec![1];
            s.q_cmd = vec![0.0];
            s.q_target = vec![0.0];
            s.q_meas = vec![0.0];
            s.tau_ff = vec![0.0];
            s.tau_ff_target = vec![0.0];
        }
        let over_env = urdf_effort_limit(1) * TELEOP_TAU_FF_FRACTION + 1.0;
        let (st_over, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), &format!(r#"{{"seq":1,"q":[0.0],"tau_ff":[{over_env}]}}"#)),
        );
        assert_eq!(st_over, 400);
        let (st_set, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":2,"q":[0.0],"tau_ff":[1.5]}"#),
        );
        assert_eq!(st_set, 200);
        assert!((state.teleop.lock().unwrap().tau_ff_target[0] - 1.5).abs() < 1e-9);
        let (st_omit, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":3,"q":[0.0]}"#),
        );
        assert_eq!(st_omit, 200);
        assert_eq!(state.teleop.lock().unwrap().tau_ff_target[0], 0.0);

        // Blocked arm joint triggers following-error fault abort.
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 100,
            watchdog_ms: 500,
            max_step_rad: MAX_TELEOP_STEP_RAD,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(1, 0.0)]).blocked_above(1, 0.05);
            let cancel = AtomicBool::new(false);
            let _ = run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel,
                None,
                Some(ready_tx),
            );
        });
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        {
            let mut s = slot.lock().unwrap();
            s.last_seq = 1;
            s.last_rx = Instant::now();
            s.q_target = vec![1.5];
        }
        handle.join().unwrap();
        let s = slot.lock().unwrap();
        assert!(!s.active);
        assert!(
            s.fault.as_deref().unwrap_or("").contains("following error"),
            "expected following error fault, got {:?}",
            s.fault
        );

        // Single-writer bus safety: GET /pose must return 409 while lifecycle is active and teleop is not active.
        let busy_state = serve_state(true, "sec");
        {
            let mut lc = busy_state.lifecycle.lock().unwrap();
            lc.phase = ControlPhase::Active;
            lc.kind = Some(ControlKind::Play);
            lc.generation = 1;
        }
        let (st_busy_pose, _) = route(&busy_state, &http_request("GET", "/pose", Some("sec"), ""));
        assert_eq!(st_busy_pose, 409);

        // Oversized unterminated request line must fail cleanly without reading past MAX_HEADER_BYTES.
        let huge = vec![b'A'; MAX_HEADER_BYTES + 128];
        let mut reader = BufReader::new(std::io::Cursor::new(huge));
        assert!(read_request(&mut reader, MAX_BODY_BYTES).is_err());
    }

    // -- Safety Audit Regression Suite (P0-1..P0-8, P1-1..P1-7) ----------- //

    #[test]
    fn p0_1_hardware_fault_cuts_torque_without_ramping_and_software_stop_holds_gripper_and_disables() {
        // 1. Hardware fault persists across stop_telemetry(), never ramps, never opens gripper,
        //    and ignores stay_enabled=true.
        let mock = MockBus::new(&[(1, 0.0), (7, 2.0)]).faults_after(1, 4);
        let mut arm = Arm::new(
            mock,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            30,
        );
        arm.bring_up().unwrap();
        arm.start_telemetry().unwrap();
        arm.command(&[0.5, 2.0], None, None, false).unwrap();
        assert!(arm.bus.reader_fault().is_some());
        // Simulating end of play_with_stop(): stop_telemetry() must latch hardware_fault.
        arm.stop_telemetry();
        assert!(arm.hardware_fault, "stop_telemetry must latch reader_fault into hardware_fault");
        let frames_before = arm.bus.frames.borrow().len();

        arm.shut_down(true, false).unwrap();
        assert_eq!(
            arm.bus.frames.borrow().len(),
            frames_before,
            "hardware fault must not send ramp or gripper-open frames"
        );
        assert!(!arm.is_enabled(), "stay_enabled must be ignored on hardware fault");
        assert!(arm.bus.enabled.borrow().is_empty());

        // 2. Software E-Stop / non-hardware abort gently returns home, holds gripper
        //    (does not open to 4.90), and forces stay_enabled=false.
        let mock2 = MockBus::new(&[(1, 0.0), (7, 2.0)]);
        let mut arm2 = Arm::new(
            mock2,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm2.bring_up().unwrap();
        arm2.command(&[0.4, 2.0], None, None, false).unwrap();
        arm2.shut_down_inner(true, false, true).unwrap();
        assert!(!arm2.is_enabled(), "software E-Stop must force stay_enabled=false");
        assert!(arm2.bus.enabled.borrow().is_empty());
        assert!((arm2.last[0] - 0.0).abs() < 1e-2, "arm joint must ramp home on software E-Stop");
        let max_gripper_cmd = arm2
            .bus
            .frames
            .borrow()
            .iter()
            .filter(|f| f.device == 7)
            .map(|f| f.position)
            .fold(0.0_f64, f64::max);
        assert!(
            max_gripper_cmd < 2.2,
            "software E-Stop must hold gripper (~2.0) instead of opening to 4.90 (got {max_gripper_cmd})"
        );
    }

    #[test]
    fn p0_2_control_lifecycle_stop_blocks_concurrent_waiters_and_returns_500_on_disable_failure() {
        // 1. Concurrent /stop callers both block until teleop finishes and lifecycle is Idle.
        let state = Arc::new(serve_state(true, "sec"));
        let (my_gen, cancel) = {
            let mut lc = state.lifecycle.lock().unwrap();
            lc.generation = 1;
            lc.phase = ControlPhase::Starting;
            lc.kind = Some(ControlKind::Teleop);
            let c = Arc::new(AtomicBool::new(false));
            lc.teleop_cancel = Some(Arc::clone(&c));
            (1u64, c)
        };
        {
            let mut s = state.teleop.lock().unwrap();
            s.hz = 50;
            s.watchdog_ms = 500;
            s.max_step_rad = 0.05;
        }
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let state_w = Arc::clone(&state);
        let cancel_w = Arc::clone(&cancel);
        let worker = thread::spawn(move || {
            let guard = LifecycleGuard::new(
                Arc::clone(&state_w.lifecycle),
                Arc::clone(&state_w.lifecycle_cv),
                my_gen,
            );
            let mock = MockBus::new(&[(1, 0.0)]).with_send_delay(Duration::from_millis(5));
            let res = run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &state_w.teleop,
                &state_w.teleop_wake,
                &cancel_w,
                Some((&state_w.lifecycle, &state_w.lifecycle_cv, my_gen)),
                Some(ready_tx),
            );
            guard.finish(res.err().map(|e| e.0));
        });
        state.lifecycle.lock().unwrap().teleop_thread = Some((my_gen, worker));
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        assert_eq!(state.lifecycle.lock().unwrap().phase, ControlPhase::Active);

        let s1 = Arc::clone(&state);
        let s2 = Arc::clone(&state);
        let h1 = thread::spawn(move || {
            let resp = route(&s1, &http_request("POST", "/stop", Some("sec"), ""));
            let phase_after = s1.lifecycle.lock().unwrap().phase;
            (resp, phase_after)
        });
        let h2 = thread::spawn(move || {
            let resp = route(&s2, &http_request("POST", "/stop", Some("sec"), ""));
            let phase_after = s2.lifecycle.lock().unwrap().phase;
            (resp, phase_after)
        });
        let ((st1, body1), ph1) = h1.join().unwrap();
        let ((st2, body2), ph2) = h2.join().unwrap();
        assert_eq!(st1, 200, "first /stop should succeed: {body1}");
        assert_eq!(st2, 200, "second concurrent /stop should succeed: {body2}");
        assert_eq!(ph1, ControlPhase::Idle, "first /stop must wait until Idle");
        assert_eq!(ph2, ControlPhase::Idle, "second /stop must wait until Idle");

        // 2. Torque-disable failure propagates to POST /stop as HTTP 500.
        let state_fail = Arc::new(serve_state(true, "sec"));
        let cancel_f = Arc::new(AtomicBool::new(false));
        {
            let mut lc = state_fail.lifecycle.lock().unwrap();
            lc.generation = 1;
            lc.phase = ControlPhase::Starting;
            lc.kind = Some(ControlKind::Teleop);
            lc.teleop_cancel = Some(Arc::clone(&cancel_f));
        }
        let (rtx, rrx) = mpsc::sync_channel(1);
        let sf_w = Arc::clone(&state_fail);
        let cf_w = Arc::clone(&cancel_f);
        let worker_f = thread::spawn(move || {
            let guard = LifecycleGuard::new(
                Arc::clone(&sf_w.lifecycle),
                Arc::clone(&sf_w.lifecycle_cv),
                1,
            );
            let mock = MockBus::new(&[(1, 0.0)]).with_disable_failure();
            let res = run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &sf_w.teleop,
                &sf_w.teleop_wake,
                &cf_w,
                Some((&sf_w.lifecycle, &sf_w.lifecycle_cv, 1)),
                Some(rtx),
            );
            guard.finish(res.err().map(|e| e.0));
        });
        state_fail.lifecycle.lock().unwrap().teleop_thread = Some((1, worker_f));
        rrx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();

        let (st_fail, body_fail) = route(&state_fail, &http_request("POST", "/stop", Some("sec"), ""));
        assert_eq!(st_fail, 500, "POST /stop must return 500 on torque-drop failure: {body_fail}");
        assert_eq!(body_fail["ok"], false);
        assert_eq!(state_fail.lifecycle.lock().unwrap().phase, ControlPhase::Idle);
    }

    #[test]
    fn p0_3_strict_dt_implied_velocity_without_v_and_capped_coalescing() {
        // 1. Duplicate and sub-0.1ms timestamps must be rejected.
        let dup_t = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [{"t": 0.0, "q": [0.0]}, {"t": 0.0, "q": [0.01]}]
        }"#;
        assert!(parse_inline(dup_t).unwrap_err().to_string().contains("strictly increasing"));
        let tiny_dt = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [{"t": 0.0, "q": [0.0]}, {"t": 0.00005, "q": [0.0001]}]
        }"#;
        assert!(parse_inline(tiny_dt).unwrap_err().to_string().contains("strictly increasing"));

        // 2. Omitted `v` still enforces |dq|/dt <= urdf_velocity_limit * 1.05.
        //    Motor 1 URDF velocity limit = 50.0 rad/s -> 0.40 rad in 0.005 s = 80.0 rad/s (rejected),
        //    even though 0.40 < MAX_JOINT_STEP (0.50).
        let fast_no_v = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 200,
            "waypoints": [{"t": 0.0, "q": [0.0]}, {"t": 0.005, "q": [0.40]}]
        }"#;
        assert!(
            parse_inline(fast_no_v)
                .unwrap_err()
                .to_string()
                .contains("implies velocity"),
            "finite-difference velocity limit must apply even when `v` is omitted"
        );

        // 3. Coalescing late interior ticks caps the cumulative step to MAX_COALESCE_STEP_RAD.
        let mut wps = Vec::new();
        for i in 0..=20 {
            let t = i as f64 * 0.01;
            let q = i as f64 * 0.05; // 1.0 rad total, 5 rad/s <= 10 rad/s URDF limit
            wps.push(format!("{{\"t\":{t:.4},\"q\":[{q:.4}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1],\"control_hz\":100,\
             \"waypoints\":[{}]}}",
            wps.join(",")
        );
        let trajectory = parse_inline(&text).unwrap();
        let mock = MockBus::new(&[(1, 0.0)]).with_send_delay(Duration::from_millis(60));
        let mut arm = Arm::new(
            mock,
            vec![1],
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            trajectory.hz,
        );
        let mut args = Args::default();
        args.execute = true;
        args.watchdog_ms = 0;
        args.feedback_timeout = 0.0;
        args.tx_pace_us = 0;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();

        let code = play(&mut arm, &trajectory, &args, &mut logged, &mut notes).unwrap();
        assert_eq!(code, 0);
        assert!(notes.coalesced_ticks.unwrap_or(0) > 0, "should coalesce overdue ticks");
        let frames = arm.bus.frames.borrow();
        let m1: Vec<f64> = frames.iter().filter(|f| f.device == 1).map(|f| f.position).collect();
        for pair in m1.windows(2) {
            let jump = (pair[1] - pair[0]).abs();
            assert!(
                jump <= MAX_COALESCE_STEP_RAD + 0.01,
                "coalesced jump {jump:.3} rad exceeded MAX_COALESCE_STEP_RAD ({MAX_COALESCE_STEP_RAD})"
            );
        }
    }

    #[test]
    fn p0_4_time_bounds_arm_drop_disables_and_raii_lifecycle_guard_recovers_on_panic() {
        // 1. Waypoint time bounds [0, 3600] and CLI --delay bounds [0, 300].
        let neg_t = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [{"t": -0.1, "q": [0.0]}, {"t": 0.1, "q": [0.01]}]
        }"#;
        assert!(parse_inline(neg_t).is_err());
        let huge_t = r#"{
            "format": "rebot-joint-trajectory", "ids": [1], "control_hz": 30,
            "waypoints": [{"t": 0.0, "q": [0.0]}, {"t": 3601.0, "q": [0.01]}]
        }"#;
        assert!(parse_inline(huge_t).is_err());
        assert!(parse_args(vec!["--delay".into(), "-1".into(), "t.json".into()]).is_err());
        assert!(parse_args(vec!["--delay".into(), "301".into(), "t.json".into()]).is_err());
        assert!(parse_args(vec!["--delay".into(), "nan".into(), "t.json".into()]).is_err());

        // 2. Drop for Arm<T> best-effort disables enabled motors even without shut_down().
        let disabled_sink = Arc::new(Mutex::new(Vec::new()));
        {
            let mock = MockBus::new(&[(1, 0.0), (2, 0.1)])
                .with_disabled_sink(Arc::clone(&disabled_sink));
            let mut arm = Arm::new(
                mock,
                vec![1, 2],
                vec![model("rs-00"), model("rs-00")],
                vec![50.0, 50.0],
                vec![3.0, 3.0],
                30,
            );
            arm.bring_up().unwrap();
            assert!(arm.is_enabled());
            // arm drops here without calling shut_down()
        }
        let disabled = disabled_sink.lock().unwrap().clone();
        assert_eq!(disabled, vec![1, 2], "Drop for Arm must disable all owned motors");

        // 3. RAII LifecycleGuard restores Idle on worker panic and poison-safe locks recover.
        let state = Arc::new(serve_state(true, "sec"));
        {
            let mut lc = state.lifecycle.lock().unwrap();
            lc.generation = 1;
            lc.phase = ControlPhase::Active;
            lc.kind = Some(ControlKind::Play);
        }
        let s_panic = Arc::clone(&state);
        let panicker = thread::spawn(move || {
            let _guard = LifecycleGuard::new(
                Arc::clone(&s_panic.lifecycle),
                Arc::clone(&s_panic.lifecycle_cv),
                1,
            );
            let _poison_lock = s_panic.teleop.lock().unwrap();
            panic!("simulated worker panic");
        });
        assert!(panicker.join().is_err());
        assert_eq!(
            state.lifecycle.lock().unwrap().phase,
            ControlPhase::Idle,
            "LifecycleGuard Drop must restore Idle on panic"
        );
        assert!(
            state.teleop.lock().is_err(),
            "teleop mutex is intentionally poisoned"
        );
        // health() and stop() must recover cleanly via unwrap_or_else(|e| e.into_inner()).
        let h = health(&state);
        assert_eq!(h["ok"], true);
        assert_eq!(h["playing"], false);
    }

    #[test]
    fn p0_5_command_and_brake_to_rest_enforce_hardware_limits() {
        let mock = MockBus::new(&[(2, 3.10), (7, 4.50)]);
        let mut arm = Arm::new(
            mock,
            vec![2, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm.bring_up().unwrap();

        // Arm::command() rejects targets outside B601 hardware limits ([0, 3.14] for j2, [0, 4.90] for j7).
        assert!(arm.command(&[-0.5, 4.5], None, None, false).is_err());
        assert!(arm.command(&[3.5, 4.5], None, None, false).is_err());
        assert!(arm.command(&[3.10, 5.2], None, None, false).is_err());

        // Arm::brake_to_rest() with high outward velocity near the upper hard stop must clamp
        // to b601_trajectory_hardware_limits (3.14 for j2, 5.00 for j7) instead of coasting past.
        arm.last = vec![3.10, 4.95];
        arm.last_vel = vec![5.0, 5.0];
        arm.bus.frames.borrow_mut().clear();
        arm.brake_to_rest(0.25).unwrap();
        let frames = arm.bus.frames.borrow();
        assert!(!frames.is_empty());
        for f in frames.iter() {
            if f.device == 2 {
                assert!(f.position <= 3.14 + 0.005, "j2 brake coasted past 3.14: {}", f.position);
            } else if f.device == 7 {
                assert!(f.position <= 5.00 + 0.005, "j7 brake coasted past 5.00: {}", f.position);
            }
        }
    }

    #[test]
    fn p0_6_disable_owned_retains_failed_watchdog_guards_drain_and_teleop_propagates_errors() {
        // 1. Partial disable failure: motor 1 succeeds (watchdog cleared to 0, removed from enabled),
        //    motor 2 fails (stays in enabled_motors, watchdog NOT cleared to 0).
        let mock = MockBus::new(&[(1, 0.0), (2, 0.1)]).with_disable_failure_for(2);
        let mut arm = Arm::new(
            mock,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        )
        .with_runtime_safety(500, 0);
        arm.bring_up().unwrap();
        let expected_ticks = 500 * CAN_TIMEOUT_TICKS_PER_MS;
        assert_eq!(arm.bus.params_u32.borrow().get(&(1, PARAM_CAN_TIMEOUT)), Some(&expected_ticks));
        assert_eq!(arm.bus.params_u32.borrow().get(&(2, PARAM_CAN_TIMEOUT)), Some(&expected_ticks));

        // While telemetry_active is true, disable_owned() must NOT call drain(64).
        arm.telemetry_active = true;
        let drains_before = *arm.bus.drain_calls.borrow();
        let res = arm.disable_owned();
        assert!(res.is_err());
        assert_eq!(
            *arm.bus.drain_calls.borrow(),
            drains_before,
            "disable_owned must not call drain() while telemetry_active is true"
        );
        assert!(!arm.enabled_motors.contains(&1), "succeeded motor 1 removed");
        assert!(arm.enabled_motors.contains(&2), "failed motor 2 retained");
        assert_eq!(
            arm.bus.params_u32.borrow().get(&(1, PARAM_CAN_TIMEOUT)),
            Some(&0),
            "succeeded motor 1 watchdog cleared to 0"
        );
        assert_eq!(
            arm.bus.params_u32.borrow().get(&(2, PARAM_CAN_TIMEOUT)),
            Some(&expected_ticks),
            "failed motor 2 must retain its firmware CAN watchdog"
        );
        arm.telemetry_active = false;
        // Clear failure so Arm::drop doesn't fail silently on cleanup.
        arm.bus.disable_fail_ids.borrow_mut().clear();

        // 2. run_teleop_loop propagates shutdown/disable error to s.fault and returns Err.
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 500,
            max_step_rad: 0.05,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let (rtx, rrx) = mpsc::sync_channel(1);
        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let cancel_t = Arc::clone(&cancel);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(1, 0.0)]).with_disable_failure();
            run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel_t,
                None,
                Some(rtx),
            )
        });
        rrx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        cancel.store(true, Ordering::SeqCst);
        wake.notify_all();
        let loop_res = handle.join().unwrap();
        assert!(loop_res.is_err(), "run_teleop_loop must propagate disable failure");
        let s = slot.lock().unwrap();
        assert!(
            s.fault.as_deref().unwrap_or("").contains("disable failed"),
            "s.fault must record disable error, got {:?}",
            s.fault
        );
    }

    #[test]
    fn p0_7_play_gain_bounds_stall_mode_no_downgrade_and_model_gain_validation() {
        let mut state = serve_state(true, "sec");
        state.args.gripper_stall_mode = GripperStallMode::Abort;
        let payload = "{\"format\":\"rebot-joint-trajectory\",\"ids\":[1,4],\"control_hz\":30,\
                       \"waypoints\":[{\"t\":0.0,\"q\":[0.0,0.0]},{\"t\":0.1,\"q\":[0.05,0.05]}]}";

        // Zero, negative, non-finite, above-server, and above-model kp/kd must be rejected with 400.
        for (k, v) in [
            ("kp", "0"),
            ("kp", "-10"),
            ("kp", "NaN"),
            ("kp", "100"),      // exceeds server base kp=50 for motor 1 & 4
            ("kd", "0"),
            ("kd", "-1"),
            ("kd", "inf"),
            ("kd", "4:6"),      // exceeds server kd=5 AND rs-00 model.kd=5
            ("gripper_stall_mode", "latch"), // forbidden downgrade from Abort -> Latch
            ("gripper_stall_mode", "bogus"),
        ] {
            let mut req = http_request("POST", "/play", Some("sec"), payload);
            req.query.insert(k.to_string(), v.to_string());
            let (st, body) = route(&state, &req);
            assert_eq!(st, 400, "expected 400 for ?{k}={v}, got {st}: {body}");
        }

        // Valid tighter gains and stall-mode tightening (Latch -> Abort) succeed.
        let ids = [1u8, 4u8];
        let models = [model("rs-06"), model("rs-00")];
        assert!(resolve_play_gain_spec("50,2:150,3:150", Some("30"), 50.0, MAX_KP, &ids, &models, true).is_ok());
        assert!(resolve_play_gain_spec("3,2:10,3:10,4:5", Some("2,4:4"), 3.0, MAX_KD, &ids, &models, false).is_ok());
        assert_eq!(
            resolve_play_gripper_stall_mode(GripperStallMode::Latch, Some("abort")).unwrap(),
            GripperStallMode::Abort
        );
        assert_eq!(
            resolve_play_gripper_stall_mode(GripperStallMode::Abort, Some("abort")).unwrap(),
            GripperStallMode::Abort
        );

        // CLI validate_gains_against_models rejects kd > rs-00 model.kd (5.0) and kp > rs-00 model.kp (500.0).
        assert!(validate_gains_against_models(&[4], &[model("rs-00")], &[50.0], &[8.0]).is_err());
        assert!(validate_gains_against_models(&[4], &[model("rs-00")], &[600.0], &[3.0]).is_err());
        assert!(validate_gains_against_models(&[2], &[model("rs-06")], &[150.0], &[10.0]).is_ok());
    }

    #[test]
    fn p0_8_clamp_u16_unsigned_and_mit_frame_fail_closed_on_non_finite_gains() {
        assert_eq!(clamp_u16_unsigned(f64::NAN), 0);
        assert_eq!(clamp_u16_unsigned(f64::INFINITY), 0);
        assert_eq!(clamp_u16_unsigned(f64::NEG_INFINITY), 0);
        assert_eq!(clamp_u16_unsigned(-10.0), 0);
        assert_eq!(clamp_u16_unsigned(0.0), 0);
        assert_eq!(clamp_u16_unsigned(70_000.0), 0xFFFF);

        let (_id, data) = mit_frame(model("rs-06"), 1, 0.0, f64::NAN, f64::INFINITY, 0.0, 0.0);
        let kp_u16 = u16::from_be_bytes([data[4], data[5]]);
        let kd_u16 = u16::from_be_bytes([data[6], data[7]]);
        assert_eq!(kp_u16, 0, "NaN kp must encode to 0 gain, not mid-scale");
        assert_eq!(kd_u16, 0, "Inf kd must encode to 0 gain, not mid-scale");
    }

    #[test]
    fn p1_1_shutdown_server_state_gracefully_stops_active_teleop() {
        let state = Arc::new(serve_state(true, "sec"));
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut lc = state.lifecycle.lock().unwrap();
            lc.generation = 1;
            lc.phase = ControlPhase::Starting;
            lc.kind = Some(ControlKind::Teleop);
            lc.teleop_cancel = Some(Arc::clone(&cancel));
        }
        let (rtx, rrx) = mpsc::sync_channel(1);
        let s_w = Arc::clone(&state);
        let c_w = Arc::clone(&cancel);
        let worker = thread::spawn(move || {
            let guard = LifecycleGuard::new(
                Arc::clone(&s_w.lifecycle),
                Arc::clone(&s_w.lifecycle_cv),
                1,
            );
            let mock = MockBus::new(&[(1, 0.0)]);
            let res = run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &s_w.teleop,
                &s_w.teleop_wake,
                &c_w,
                Some((&s_w.lifecycle, &s_w.lifecycle_cv, 1)),
                Some(rtx),
            );
            guard.finish(res.err().map(|e| e.0));
        });
        state.lifecycle.lock().unwrap().teleop_thread = Some((1, worker));
        rrx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();

        let (status, body) = shutdown_server_state(&state);
        assert_eq!(status, 200, "graceful server shutdown must succeed: {body}");
        assert_eq!(state.lifecycle.lock().unwrap().phase, ControlPhase::Idle);
        assert!(!state.teleop.lock().unwrap().active);
    }

    #[test]
    fn p1_2_teleop_loop_aborts_on_stale_rx_via_latest_telemetry() {
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 500,
            max_step_rad: 0.05,
            feedback_timeout_s: 0.08,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let (rtx, rrx) = mpsc::sync_channel(1);
        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let cancel_t = Arc::clone(&cancel);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(1, 0.0), (2, 0.0)])
                .with_reader_mode()
                .silent_after(2, 4);
            let _ = run_teleop_loop(
                mock,
                vec![1, 2],
                vec![model("rs-00"), model("rs-00")],
                vec![50.0, 50.0],
                vec![3.0, 3.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel_t,
                None,
                Some(rtx),
            );
        });
        rrx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        handle.join().unwrap();

        let s = slot.lock().unwrap();
        assert!(!s.active, "teleop must stop on stale RX feedback");
        assert!(
            s.fault.as_deref().unwrap_or("").contains("motor 2 feedback stale"),
            "expected motor 2 RX freshness fault, got {:?}",
            s.fault
        );
    }

    #[test]
    fn p1_3_serve_default_max_follow_error_and_every_tick_debounced_check_excludes_gripper() {
        assert!((ServeArgs::default().max_follow_error - DEFAULT_MAX_FOLLOW_ERROR_RAD).abs() < 1e-9);
        assert!(parse_serve_args(vec!["--max-follow-error".into(), "-0.1".into()]).is_err());
        match parse_serve_args(vec!["--max-follow-error".into(), "0.4".into()]).unwrap() {
            Command::Serve(sa) => assert!((sa.max_follow_error - 0.4).abs() < 1e-9),
            other => panic!("expected Serve, got {other:?}"),
        }

        // 1. Blocked gripper (> 1 rad error) must NOT trigger arm max_follow_error.
        let mut wps = Vec::new();
        for step in 0..=15 {
            let t = step as f64 / 50.0;
            let g = 4.90 - 2.0 * (step as f64 / 15.0);
            wps.push(format!("{{\"t\":{t:.4},\"q\":[0.0,{g:.4}]}}"));
        }
        let text = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1,7],\"control_hz\":50,\"waypoints\":[{}]}}",
            wps.join(",")
        );
        let traj = parse_inline(&text).unwrap();
        let mock = MockBus::new(&[(1, 0.0), (7, 4.90)]).blocked(7, 4.50);
        let mut arm = Arm::new(
            mock,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        let mut args = Args::default();
        args.execute = true;
        args.max_follow_error = 0.20;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        assert_eq!(play(&mut arm, &traj, &args, &mut logged, &mut notes).unwrap(), 0);

        // 2. Blocked arm joint triggers debounced abort within < 0.4s (well under 1s).
        let mut wps_arm = Vec::new();
        for step in 0..=20 {
            let t = step as f64 / 50.0; // 0.40s total
            let q = 0.60 * (step as f64 / 20.0);
            wps_arm.push(format!("{{\"t\":{t:.4},\"q\":[{q:.4}]}}"));
        }
        let text_arm = format!(
            "{{\"format\":\"{TRAJECTORY_FORMAT}\",\"ids\":[1],\"control_hz\":50,\"waypoints\":[{}]}}",
            wps_arm.join(",")
        );
        let traj_arm = parse_inline(&text_arm).unwrap();
        let mock_arm = MockBus::new(&[(1, 0.0)]).blocked_above(1, 0.05);
        let mut arm2 = Arm::new(
            mock_arm,
            vec![1],
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            50,
        );
        let mut notes2 = LogNotes::default();
        let code = play(&mut arm2, &traj_arm, &args, &mut logged, &mut notes2).unwrap();
        assert_eq!(code, 1, "blocked arm joint must abort on debounced follow error");
        let reason = notes2.abort.as_ref().map(|a| a.reason.as_str()).unwrap_or("");
        assert!(
            reason.contains("is not following") && reason.contains("consecutive ticks"),
            "unexpected abort reason: {reason}"
        );
    }

    #[test]
    fn p1_4_teleop_tau_ff_capped_by_model_and_gripper_limit_at_ingress_and_rt_loop() {
        // Model cap tighter than 50% URDF (j1 with rs-00: urdf*0.5=36, model.torque=17 -> 17).
        assert!((teleop_tau_ff_limit(1, model("rs-00"), 3.5) - 17.0).abs() < 1e-9);
        // Gripper cap tighter than both URDF and model (j7: 3.5 Nm).
        assert!((teleop_tau_ff_limit(7, model("rs-00"), 3.5) - 3.5).abs() < 1e-9);

        // Ingress rejects tau_ff > gripper_max_torque on motor 7 and > model.torque on rs-00 j1.
        let state = serve_state(true, "sec");
        {
            let mut s = state.teleop.lock().unwrap();
            s.active = true;
            s.ids = vec![1, 7];
            s.models = vec![model("rs-00"), model("rs-00")];
            s.gripper_max_torque = 3.5;
            s.q_cmd = vec![0.0, 2.0];
            s.q_target = vec![0.0, 2.0];
            s.q_meas = vec![0.0, 2.0];
            s.tau_ff = vec![0.0, 0.0];
            s.tau_ff_target = vec![0.0, 0.0];
        }
        let (st_j1, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":1,"q":[0.0,2.0],"tau_ff":[20.0,0.0]}"#),
        );
        assert_eq!(st_j1, 400, "rs-00 j1 tau_ff=20 must be rejected by model.torque=17");
        let (st_j7, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":2,"q":[0.0,2.0],"tau_ff":[0.0,4.0]}"#),
        );
        assert_eq!(st_j7, 400, "motor 7 tau_ff=4.0 must be rejected by gripper_max_torque=3.5");
        let (st_ok, _) = route(
            &state,
            &http_request("POST", "/teleop/setpoint", Some("sec"), r#"{"seq":3,"q":[0.0,2.0],"tau_ff":[10.0,3.0]}"#),
        );
        assert_eq!(st_ok, 200);

        // RT loop defense-in-depth clamps injected oversized tau_ff_target to gripper_max_torque.
        let frames_sink = Arc::new(Mutex::new(Vec::new()));
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 500,
            max_step_rad: 0.05,
            gripper_max_torque: 2.0,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let (rtx, rrx) = mpsc::sync_channel(1);
        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let cancel_t = Arc::clone(&cancel);
        let sink_t = Arc::clone(&frames_sink);
        let handle = thread::spawn(move || {
            let mock = MockBus::new(&[(7, 2.0)]).with_frames_sink(sink_t);
            run_teleop_loop(
                mock,
                vec![7],
                vec![model("rs-00")],
                vec![50.0],
                vec![4.0],
                0,
                0,
                &slot_t,
                &wake_t,
                &cancel_t,
                None,
                Some(rtx),
            )
            .unwrap();
        });
        rrx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        {
            let mut s = slot.lock().unwrap();
            s.last_seq = 1;
            s.last_rx = Instant::now();
            s.tau_ff_target = vec![12.0]; // bypass ingress directly
        }
        thread::sleep(Duration::from_millis(80));
        cancel.store(true, Ordering::SeqCst);
        wake.notify_all();
        handle.join().unwrap();

        let frames = frames_sink.lock().unwrap();
        assert!(!frames.is_empty());
        for f in frames.iter().filter(|f| f.device == 7) {
            assert!(
                f.torque.abs() <= 2.05,
                "RT loop must clamp motor 7 tau_ff to gripper_max_torque=2.0 Nm (got {})",
                f.torque
            );
        }
    }

    #[test]
    fn p1_5_estop_during_align_delay_and_start_at_ms_holds_gripper() {
        let traj = parse_inline(
            r#"{
                "format": "rebot-joint-trajectory", "ids": [1, 7], "control_hz": 50,
                "waypoints": [{"t": 0.0, "q": [0.5, 2.0]}, {"t": 0.1, "q": [0.6, 2.0]}]
            }"#,
        )
        .unwrap();

        // 1. E-Stop during align
        let stop_align = Arc::new(AtomicBool::new(false));
        let stop_t = Arc::clone(&stop_align);
        let mock1 = MockBus::new(&[(1, 0.0), (7, 2.0)]);
        let mut arm1 = Arm::new(
            mock1,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm1.bring_up().unwrap();
        let trigger1 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            stop_t.store(true, Ordering::SeqCst);
        });
        let mut args1 = Args::default();
        args1.execute = true;
        args1.ramp = 0.5;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        let code1 = play_with_stop(&mut arm1, &traj, &args1, &mut logged, &mut notes, &stop_align).unwrap();
        trigger1.join().unwrap();
        assert_eq!(code1, 130);
        assert!(arm1.hold_gripper_on_shutdown, "E-Stop during align must hold gripper");
        assert!(arm1.disable_on_shutdown, "E-Stop during align must force torque disable");

        // 2. E-Stop during delay
        let stop_delay = Arc::new(AtomicBool::new(false));
        let stop_d = Arc::clone(&stop_delay);
        let mock2 = MockBus::new(&[(1, 0.5), (7, 2.0)]);
        let mut arm2 = Arm::new(
            mock2,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm2.bring_up().unwrap();
        let trigger2 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            stop_d.store(true, Ordering::SeqCst);
        });
        let mut args2 = Args::default();
        args2.execute = true;
        args2.delay = 2.0;
        let code2 = play_with_stop(&mut arm2, &traj, &args2, &mut logged, &mut notes, &stop_delay).unwrap();
        trigger2.join().unwrap();
        assert_eq!(code2, 130);
        assert!(arm2.hold_gripper_on_shutdown, "E-Stop during delay must hold gripper");
        assert!(arm2.disable_on_shutdown);

        // 3. E-Stop during start_at_ms
        let stop_start = Arc::new(AtomicBool::new(false));
        let stop_s = Arc::clone(&stop_start);
        let mock3 = MockBus::new(&[(1, 0.5), (7, 2.0)]);
        let mut arm3 = Arm::new(
            mock3,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm3.bring_up().unwrap();
        let trigger3 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            stop_s.store(true, Ordering::SeqCst);
        });
        let mut args3 = Args::default();
        args3.execute = true;
        args3.start_at_ms = Some(unix_now_ms() + 2_000);
        let code3 = play_with_stop(&mut arm3, &traj, &args3, &mut logged, &mut notes, &stop_start).unwrap();
        trigger3.join().unwrap();
        assert_eq!(code3, 130);
        assert!(arm3.hold_gripper_on_shutdown, "E-Stop during start_at_ms must hold gripper");
        assert!(arm3.disable_on_shutdown);
    }

    #[test]
    fn p1_6_reserved_stop_slots_and_short_header_timeout() {
        let state = Arc::new(serve_state(true, "sec"));
        let send_over_loopback = |raw: &str, stop_only: bool, timeout: Duration| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let st = Arc::clone(&state);
            let srv = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _ = handle_connection_with_mode(&mut stream, &st, stop_only, timeout);
            });
            let mut client = TcpStream::connect(addr).unwrap();
            if !raw.is_empty() {
                client.write_all(raw.as_bytes()).unwrap();
                client.flush().unwrap();
            }
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            srv.join().unwrap();
            resp
        };

        // Reserved stop-only slot rejects GET /health and POST /play with 503...
        let r_health = send_over_loopback(
            "GET /health HTTP/1.1\r\nHost: x\r\n\r\n",
            true,
            HEADER_READ_TIMEOUT,
        );
        assert!(r_health.starts_with("HTTP/1.1 503"), "expected 503 on stop-only slot: {r_health}");
        let r_play = send_over_loopback(
            "POST /play HTTP/1.1\r\nX-Rebot-Token: sec\r\nContent-Length: 2\r\n\r\n{}",
            true,
            HEADER_READ_TIMEOUT,
        );
        assert!(r_play.starts_with("HTTP/1.1 503"), "expected 503 on stop-only slot: {r_play}");

        // ...while allowing POST /stop and POST /teleop/stop through!
        let r_stop = send_over_loopback(
            "POST /stop HTTP/1.1\r\nX-Rebot-Token: sec\r\nContent-Length: 0\r\n\r\n",
            true,
            HEADER_READ_TIMEOUT,
        );
        assert!(r_stop.starts_with("HTTP/1.1 200"), "POST /stop must pass on reserved slot: {r_stop}");
        let r_tstop = send_over_loopback(
            "POST /teleop/stop HTTP/1.1\r\nX-Rebot-Token: sec\r\nContent-Length: 0\r\n\r\n",
            true,
            HEADER_READ_TIMEOUT,
        );
        assert!(
            r_tstop.starts_with("HTTP/1.1 200"),
            "POST /teleop/stop must pass on reserved slot: {r_tstop}"
        );

        // Slow-loris header client times out with 408 instead of hogging a slot indefinitely.
        let t0 = Instant::now();
        let r_slow = send_over_loopback("GET /he", false, Duration::from_millis(80));
        assert!(
            r_slow.starts_with("HTTP/1.1 408"),
            "stalled header must return 408, got: {r_slow}"
        );
        assert!(t0.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn p1_7_bring_up_cancellation_and_decode_position_reply_validation() {
        // 1. Pre-cancelled bring-up enables zero motors.
        let cancel_pre = AtomicBool::new(true);
        let mock1 = MockBus::new(&[(1, 0.0), (2, 0.1)]);
        let mut arm1 = Arm::new(
            mock1,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );
        assert!(arm1.bring_up_cancellable(&cancel_pre).is_err());
        assert!(!arm1.is_enabled());
        assert!(arm1.bus.enabled.borrow().is_empty());

        // 2. Mid-bring-up cancellation after motor 1 enables disables motor 1 and never enables motor 2.
        let cancel_mid = Arc::new(AtomicBool::new(false));
        let mock2 = MockBus::new(&[(1, 0.0), (2, 0.1)])
            .with_cancel_after_enable(1, Arc::clone(&cancel_mid));
        let mut arm2 = Arm::new(
            mock2,
            vec![1, 2],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            30,
        );
        assert!(arm2.bring_up_cancellable(&cancel_mid).is_err());
        assert!(!arm2.is_enabled());
        assert!(arm2.bus.enabled.borrow().is_empty(), "motor 1 must be disabled on cancel");
        assert_eq!(*arm2.bus.disabled_ids.borrow(), vec![1], "only motor 1 was enabled and disabled");

        // 3. decode_position_reply verifies frame.len >= 8 and PARAM_MECHANICAL_POSITION (0x7019).
        let pos_id = ext_id(COMM_READ_PARAMETER, 1, HOST_ID);
        let mut valid_data = [0u8; 8];
        valid_data[0..2].copy_from_slice(&PARAM_MECHANICAL_POSITION.to_le_bytes());
        valid_data[4..8].copy_from_slice(&1.25_f32.to_le_bytes());
        let valid_frame = Frame { id: pos_id, len: 8, data: valid_data };
        assert!((decode_position_reply(1, valid_frame).unwrap().unwrap() - 1.25).abs() < 1e-6);

        // Truncated frame (len < 8) ignored.
        let short_frame = Frame { id: pos_id, len: 4, data: valid_data };
        assert!(decode_position_reply(1, short_frame).unwrap().is_none());

        // Wrong parameter index (e.g. PARAM_CAN_TIMEOUT = 0x7028) ignored.
        let mut wrong_idx = valid_data;
        wrong_idx[0..2].copy_from_slice(&PARAM_CAN_TIMEOUT.to_le_bytes());
        let wrong_frame = Frame { id: pos_id, len: 8, data: wrong_idx };
        assert!(decode_position_reply(1, wrong_frame).unwrap().is_none());

        // Non-finite f32 rejected as Err.
        let mut nan_data = valid_data;
        nan_data[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        let nan_frame = Frame { id: pos_id, len: 8, data: nan_data };
        assert!(decode_position_reply(1, nan_frame).is_err());

        // Fault report rejected as Err.
        let fault_frame = Frame {
            id: ext_id(COMM_FAULT_REPORT, 1, HOST_ID),
            len: 8,
            data: [0; 8],
        };
        assert!(decode_position_reply(1, fault_frame).is_err());

        // Status frame with non-zero fault bits rejected as Err.
        let status_fault_id = ext_id(COMM_OPERATION_STATUS, (0x01u16 << 8) | 1u16, HOST_ID);
        let status_fault_frame = Frame {
            id: status_fault_id,
            len: 8,
            data: [0; 8],
        };
        assert!(decode_position_reply(1, status_fault_frame).is_err());
    }

    #[test]
    fn r2_p0_p1_b601_edge_safety_invariants() {
        // 1. shutdown_server_state latches shutting_down=true so subsequent claims return 503.
        let state = Arc::new(serve_state(true, "sec"));
        let (st_sd, _) = shutdown_server_state(&state);
        assert_eq!(st_sd, 200);
        assert!(state.lifecycle.lock().unwrap().shutting_down);
        let play_body = r#"{"format":"rebot-joint-trajectory","ids":[1],"control_hz":50,"waypoints":[{"t":0.0,"q":[0.0]},{"t":0.02,"q":[0.01]}]}"#;
        let (st_play, _) = route(&state, &http_request("POST", "/play", Some("sec"), play_body));
        assert_eq!(st_play, 503, "POST /play must return 503 during shutdown");
        let (st_teleop, _) = route(
            &state,
            &http_request("POST", "/teleop/start", Some("sec"), r#"{"ids":[1]}"#),
        );
        assert_eq!(st_teleop, 503, "POST /teleop/start must return 503 during shutdown");
        let (st_pose, _) = route(&state, &http_request("GET", "/pose", Some("sec"), ""));
        assert_eq!(st_pose, 503, "GET /pose must return 503 during shutdown");

        // 2. Concurrent /stop callers on a failing disable BOTH receive HTTP 500, and
        //    generation-tagged teleop_thread rejects stale generation stores/takes.
        let state_fail = Arc::new(serve_state(true, "sec"));
        let cancel_f = Arc::new(AtomicBool::new(false));
        {
            let mut lc = state_fail.lifecycle.lock().unwrap();
            lc.generation = 7;
            lc.phase = ControlPhase::Starting;
            lc.kind = Some(ControlKind::Teleop);
            lc.teleop_cancel = Some(Arc::clone(&cancel_f));
        }
        let (rtx, rrx) = mpsc::sync_channel(1);
        let sf_w = Arc::clone(&state_fail);
        let cf_w = Arc::clone(&cancel_f);
        let worker_f = thread::spawn(move || {
            let guard = LifecycleGuard::new(
                Arc::clone(&sf_w.lifecycle),
                Arc::clone(&sf_w.lifecycle_cv),
                7,
            );
            let mock = MockBus::new(&[(1, 0.0)])
                .with_send_delay(Duration::from_millis(5))
                .with_disable_failure();
            let res = run_teleop_loop(
                mock,
                vec![1],
                vec![model("rs-00")],
                vec![50.0],
                vec![3.0],
                0,
                0,
                &sf_w.teleop,
                &sf_w.teleop_wake,
                &cf_w,
                Some((&sf_w.lifecycle, &sf_w.lifecycle_cv, 7)),
                Some(rtx),
            );
            guard.finish(res.err().map(|e| e.0));
        });
        assert!(state_fail
            .lifecycle
            .lock()
            .unwrap()
            .store_teleop_thread_for(7, worker_f)
            .is_none());
        rrx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        // Wrong generation cannot steal the handle.
        assert!(state_fail.lifecycle.lock().unwrap().take_teleop_thread_for(6).is_none());

        let s1 = Arc::clone(&state_fail);
        let s2 = Arc::clone(&state_fail);
        let h1 = thread::spawn(move || route(&s1, &http_request("POST", "/stop", Some("sec"), "")));
        let h2 = thread::spawn(move || route(&s2, &http_request("POST", "/stop", Some("sec"), "")));
        let (st1, _) = h1.join().unwrap();
        let (st2, _) = h2.join().unwrap();
        assert_eq!(st1, 500, "first concurrent /stop must report disable failure");
        assert_eq!(st2, 500, "second concurrent /stop must also report disable failure");

        // 3. MAX_WAYPOINT_DT_S rejects initial t > 0.25s and consecutive dt > 0.25s.
        let big_init = r#"{"format":"rebot-joint-trajectory","ids":[1],"control_hz":50,"waypoints":[{"t":0.5,"q":[0.0]},{"t":0.52,"q":[0.01]}]}"#;
        assert!(parse_inline(big_init).is_err(), "initial t > MAX_WAYPOINT_DT_S must be rejected");
        let big_gap = r#"{"format":"rebot-joint-trajectory","ids":[1],"control_hz":50,"waypoints":[{"t":0.0,"q":[0.0]},{"t":0.5,"q":[0.01]}]}"#;
        assert!(parse_inline(big_gap).is_err(), "gap dt > MAX_WAYPOINT_DT_S must be rejected");

        // 4. Arm::shut_down holds last[g] (closed around object) instead of reopening to start[g]=4.90.
        let mock_grip = MockBus::new(&[(1, 0.0), (7, GRIPPER_OPEN_RAD)]);
        let mut arm_grip = Arm::new(
            mock_grip,
            vec![1, 7],
            vec![model("rs-00"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 4.0],
            50,
        );
        arm_grip.bring_up().unwrap();
        arm_grip.command(&[0.2, 1.2], None, None, false).unwrap();
        arm_grip.hold_gripper_on_shutdown = true;
        arm_grip.shut_down(false, false).unwrap();
        assert!(
            (arm_grip.last[1] - 1.2).abs() < 0.05,
            "held gripper must stay at 1.2 rad instead of reopening to start[g]={GRIPPER_OPEN_RAD}, got {}",
            arm_grip.last[1]
        );
    }

    #[test]
    fn r3_p0_b601_stale_feedback_contention_and_idle_stop_error() {
        // 1. Telemetry lock contention (latest_telemetry() == None) must NOT fall back to
        // sticky latest_states() and fabricate fresh rx_at/rx_seq for a silent motor.
        struct ContendedBus {
            inner: MockBus,
            ids: Vec<u8>,
        }
        impl Transport for ContendedBus {
            fn send(&self, id: u32, data: &[u8]) -> Result<()> {
                self.inner.send(id, data)
            }
            fn drain(&self, budget: usize) -> Result<()> {
                self.inner.drain(budget)
            }
            fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
                self.inner.read_position(id, timeout)
            }
            fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
                self.inner.read_u32_param(id, index, timeout)
            }
            fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
                self.inner.write_u32_param(id, index, value)
            }
            fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
                self.inner.read_status(model, id, timeout)
            }
            fn poll_states(
                &self,
                ids: &[u8],
                models: &[Model],
                timeout: Duration,
            ) -> Result<Vec<Option<State>>> {
                self.inner.poll_states(ids, models, timeout)
            }
            fn start_reader(&mut self, ids: &[u8], models: &[Model]) -> Result<bool> {
                self.ids = ids.to_vec();
                let _ = self.inner.start_reader(ids, models)?;
                Ok(true)
            }
            fn stop_reader(&mut self) {
                self.inner.stop_reader();
            }
            fn latest_states(&self) -> Option<Vec<Option<State>>> {
                Some(self.ids.iter().map(|id| Some(self.inner.state(*id))).collect())
            }
            fn latest_telemetry(&self) -> Option<TelemetrySnapshot> {
                None
            }
            fn reader_fault(&self) -> Option<String> {
                self.inner.reader_fault()
            }
            fn set_active_report(&mut self, id: u8, enabled: bool) -> Result<()> {
                self.inner.set_active_report(id, enabled)
            }
        }

        // 1a. play_with_stop must abort on stale feedback even when latest_states() is sticky Some(...)
        let bus_play = ContendedBus {
            inner: MockBus::new(&[(1, 0.0)]),
            ids: vec![1],
        };
        let mut arm = Arm::new(
            bus_play,
            vec![1],
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            50,
        );
        arm.bring_up().unwrap();
        arm.telemetry_active = true;
        let wps_json: Vec<String> = (0..25)
            .map(|i| format!(r#"{{"t":{:.3},"q":[0.0]}}"#, i as f64 * 0.05))
            .collect();
        let traj_json = format!(
            r#"{{"format":"rebot-joint-trajectory","ids":[1],"control_hz":20,"waypoints":[{}]}}"#,
            wps_json.join(",")
        );
        let traj = parse_inline(&traj_json).unwrap();
        let mut args = Args::default();
        args.execute = true;
        args.feedback_timeout = 0.08;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        let stop_flag = AtomicBool::new(false);
        let code = play_with_stop(&mut arm, &traj, &args, &mut logged, &mut notes, &stop_flag)
            .unwrap();
        assert_eq!(code, 1, "play_with_stop must return exit code 1 on stale feedback");
        let abort_reason = notes
            .abort
            .as_ref()
            .map(|a| a.reason.as_str())
            .unwrap_or("");
        assert!(
            abort_reason.contains("feedback stale"),
            "play_with_stop must abort on stale feedback when latest_telemetry() is None, got: {abort_reason:?}"
        );
        assert!(arm.hardware_fault, "stale feedback must latch arm.hardware_fault");

        // 1b. run_teleop_loop must abort on stale feedback even when latest_states() is sticky Some(...)
        let bus_teleop = ContendedBus {
            inner: MockBus::new(&[(1, 0.0)]),
            ids: vec![1],
        };
        let slot = Arc::new(Mutex::new(TeleopSlot {
            hz: 50,
            watchdog_ms: 500,
            max_step_rad: 0.05,
            feedback_timeout_s: 0.08,
            ..TeleopSlot::default()
        }));
        let wake = Arc::new(Condvar::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let _ = run_teleop_loop(
            bus_teleop,
            vec![1],
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            0,
            0,
            &slot,
            &wake,
            &cancel,
            None,
            None,
        );
        let s_teleop = slot.lock().unwrap();
        assert!(!s_teleop.active, "teleop must stop on stale feedback");
        assert!(
            s_teleop.fault.as_deref().unwrap_or("").contains("feedback stale"),
            "run_teleop_loop must abort on stale feedback when latest_telemetry() is None, got: {:?}",
            s_teleop.fault
        );

        // 2. stop_inner / shutdown_server_state Idle path must surface finished_errors for an
        // unjoined teleop_thread generation instead of masking disable failure with HTTP 200.
        for use_shutdown in [false, true] {
            let state = serve_state(true, "sec");
            let done_handle = thread::spawn(|| {});
            {
                let mut lc = state.lifecycle.lock().unwrap();
                lc.phase = ControlPhase::Idle;
                lc.generation = 42;
                lc.finished_errors
                    .insert(42, "motor 1 failed to disable torque".into());
                lc.teleop_thread = Some((42, done_handle));
            }
            let (status, body) = if use_shutdown {
                shutdown_server_state(&state)
            } else {
                route(&state, &http_request("POST", "/stop", Some("sec"), ""))
            };
            assert_eq!(
                status, 500,
                "Idle-phase stop (use_shutdown={use_shutdown}) must surface leftover teleop disable error as 500, got {status}: {body}"
            );
            assert_eq!(body["ok"], false);
            assert!(
                body["error"]
                    .as_str()
                    .unwrap_or("")
                    .contains("failed to disable torque"),
                "expected disable error in body, got: {body}"
            );
        }
    }

    #[test]
    fn r4_p0_b601_sub_lsb_gain_disable_fault_latch_and_speed_vel_limit() {
        // 1. Sub-LSB positive ?kp=/?kd= gains quantizing to 0x0000 (or below floor) must be rejected.
        let ids = [1u8, 4u8];
        let models = [model("rs-06"), model("rs-00")];
        assert!(
            resolve_play_gain_spec("50", Some("0.005"), 50.0, MAX_KP, &ids, &models, true).is_err(),
            "sub-LSB kp=0.005 must be rejected"
        );
        assert!(
            resolve_play_gain_spec("3", Some("0.00005"), 3.0, MAX_KD, &ids, &models, false).is_err(),
            "sub-LSB kd=0.00005 must be rejected"
        );
        // Even if server spec itself were tiny, sub-LSB quantization to 0 must still fail closed.
        assert!(
            resolve_play_gain_spec("0.05", Some("0.05"), 50.0, MAX_KP, &ids, &models, true).is_err(),
            "kp=0.05 quantizes to 0 on rs-06 and must be rejected"
        );
        let state = serve_state(true, "sec");
        let valid_traj = r#"{"format":"rebot-joint-trajectory","ids":[1,4],"control_hz":50,"waypoints":[{"t":0.0,"q":[0.0,0.0]},{"t":0.5,"q":[0.05,0.05]}]}"#;
        let mut play_req = http_request("POST", "/play", Some("sec"), valid_traj);
        play_req.query.insert("kp".into(), "0.005".into());
        play_req.query.insert("kd".into(), "0.00005".into());
        let (st_kp, _) = route(&state, &play_req);
        assert_eq!(st_kp, 400, "HTTP /play with sub-LSB kp/kd must return 400");

        // 2. Arm::disable_owned failure must latch hardware_fault=true so shut_down sends zero MIT ramp frames.
        struct FailOneDisableBus {
            inner: MockBus,
            fail_disable_once: std::cell::Cell<bool>,
            mit_after_fail: std::cell::Cell<usize>,
            disable_retries: std::cell::Cell<usize>,
            tracking_shutdown: std::cell::Cell<bool>,
        }
        impl Transport for FailOneDisableBus {
            fn send(&self, id: u32, data: &[u8]) -> Result<()> {
                let comm = (id >> 24) & 0x1f;
                let target = (id & 0xff) as u8;
                if comm == COMM_DISABLE && target == 3 {
                    if self.fail_disable_once.get() {
                        self.fail_disable_once.set(false);
                        bail!("simulated ENOBUFS on disable motor 3");
                    }
                    if self.tracking_shutdown.get() {
                        self.disable_retries.set(self.disable_retries.get() + 1);
                    }
                }
                if comm == COMM_OPERATION_CONTROL && self.tracking_shutdown.get() {
                    self.mit_after_fail.set(self.mit_after_fail.get() + 1);
                }
                self.inner.send(id, data)
            }
            fn drain(&self, budget: usize) -> Result<()> {
                self.inner.drain(budget)
            }
            fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
                self.inner.read_position(id, timeout)
            }
            fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
                self.inner.read_u32_param(id, index, timeout)
            }
            fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
                self.inner.write_u32_param(id, index, value)
            }
            fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
                self.inner.read_status(model, id, timeout)
            }
            fn poll_states(
                &self,
                ids: &[u8],
                models: &[Model],
                timeout: Duration,
            ) -> Result<Vec<Option<State>>> {
                self.inner.poll_states(ids, models, timeout)
            }
        }

        let bus = FailOneDisableBus {
            inner: MockBus::new(&[(1, 0.0), (3, 0.0)]),
            fail_disable_once: std::cell::Cell::new(true),
            mit_after_fail: std::cell::Cell::new(0),
            disable_retries: std::cell::Cell::new(0),
            tracking_shutdown: std::cell::Cell::new(false),
        };
        let mut arm = Arm::new(
            bus,
            vec![1, 3],
            vec![model("rs-06"), model("rs-06")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            50,
        );
        arm.bring_up().unwrap();
        assert!(arm.disable_owned().is_err(), "first disable_owned must fail on motor 3");
        assert!(
            arm.hardware_fault,
            "disable_owned failure must latch arm.hardware_fault = true"
        );
        assert!(arm.is_enabled(), "motor 3 must remain tracked in enabled_motors");
        arm.bus.tracking_shutdown.set(true);
        arm.shut_down(false, false).unwrap();
        assert_eq!(
            arm.bus.mit_after_fail.get(),
            0,
            "shut_down must send ZERO MIT ramp frames after disable_owned failure"
        );
        assert!(
            arm.bus.disable_retries.get() >= 1,
            "shut_down must immediately retry COMM_DISABLE on remaining motor 3"
        );

        // 3. check_against_models must reject --speed > 1.0 velocity overruns (implied dq/dt and explicit v).
        // 0.36 rad / 0.02 s = 18.0 rad/s (<= 20 rad/s RS-06 limit at 1.0x, but 90.0 rad/s at 5.0x!).
        let fast_implied = r#"{
            "format": "rebot-joint-trajectory", "ids": [2, 4], "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0]},
                {"t": 0.02, "q": [0.36, 0.02]}
            ]
        }"#;
        let traj_imp = parse_inline(fast_implied).unwrap();
        let m2 = vec![model("rs-06"), model("rs-00")];
        assert!(check_against_models(&traj_imp, &m2, 1.0, 0.0).is_ok());
        assert!(
            check_against_models(&traj_imp, &m2, 5.0, 0.0).is_err(),
            "5.0x speed must reject implied 90 rad/s > 20 rad/s RS-06 limit"
        );

        let fast_explicit_v = r#"{
            "format": "rebot-joint-trajectory", "ids": [2, 4], "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0], "v": [0.0, 0.0]},
                {"t": 0.1, "q": [0.1, 0.02], "v": [8.0, 1.0]}
            ]
        }"#;
        let traj_v = parse_inline(fast_explicit_v).unwrap();
        assert!(check_against_models(&traj_v, &m2, 1.0, 0.0).is_ok());
        assert!(
            check_against_models(&traj_v, &m2, 3.0, 0.0).is_err(),
            "3.0x speed must reject scaled explicit v=24 rad/s > 20 rad/s RS-06 limit"
        );
    }

    #[test]
    fn r5_p0_b601_brake_coast_bound_and_zero_vel_on_stall_and_follow_error() {
        // 1. Arm::brake_to_rest(0.25) at valid high velocity (v=20 rad/s on RS-06) must never
        //    coast more than MAX_BRAKE_COAST_RAD (0.15 rad) past q0.
        let mut arm_fast = Arm::new(
            MockBus::new(&[(2, 0.5)]),
            vec![2],
            vec![model("rs-06")],
            vec![50.0],
            vec![3.0],
            50,
        );
        arm_fast.bring_up().unwrap();
        arm_fast.command(&[0.5], Some(&[0.0]), Some(&[20.0]), false).unwrap();
        arm_fast.brake_to_rest(0.25).unwrap();
        assert!(
            (arm_fast.last[0] - 0.5).abs() <= 0.15 + 1e-6,
            "brake_to_rest at 20 rad/s must cap coast excursion to <= 0.15 rad, got {}",
            arm_fast.last[0] - 0.5
        );

        // 2. shut_down_inner with hold_gripper_on_shutdown=true and stale closing last_vel=-2.0
        //    must zero gripper vel/tau and never drive gripper below held position.
        let mut arm_grip = Arm::new(
            MockBus::new(&[(1, 0.0), (GRIPPER_ID, 2.0)]),
            vec![1, GRIPPER_ID],
            vec![model("rs-06"), model("rs-00")],
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            50,
        );
        arm_grip.bring_up().unwrap();
        arm_grip
            .command(&[0.1, 2.0], Some(&[0.0, -1.0]), Some(&[1.0, -2.0]), false)
            .unwrap();
        arm_grip.hold_gripper_on_shutdown = true;
        let frames_before = arm_grip.bus.frames.borrow().len();
        arm_grip.shut_down_inner(false, false, false).unwrap();
        // Verify every MIT frame sent to motor 7 during shut_down stayed >= 1.99 rad with vel == 0.
        let grip_frames: Vec<MockFrame> = arm_grip.bus.frames.borrow()[frames_before..]
            .iter()
            .copied()
            .filter(|f| f.device == GRIPPER_ID)
            .collect();
        assert!(
            grip_frames.iter().all(|f| f.position >= 1.99 && f.velocity.abs() < 1e-3),
            "held gripper must never coast deeper into closed jam during shut_down, saw: {grip_frames:?}"
        );

        // 3. max_follow_error collision abort in play_with_stop with v=+4.0 rad/s must zero
        //    arm.last_vel and pull overshot arm.last[0] back to measured held[0].
        struct StuckBus {
            inner: MockBus,
            stuck_q: f64,
        }
        impl Transport for StuckBus {
            fn send(&self, id: u32, data: &[u8]) -> Result<()> {
                self.inner.send(id, data)
            }
            fn drain(&self, budget: usize) -> Result<()> {
                self.inner.drain(budget)
            }
            fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
                if id == 2 {
                    Ok(self.stuck_q)
                } else {
                    self.inner.read_position(id, timeout)
                }
            }
            fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
                self.inner.read_u32_param(id, index, timeout)
            }
            fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
                self.inner.write_u32_param(id, index, value)
            }
            fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
                let mut st = self.inner.read_status(model, id, timeout)?;
                if id == 2 {
                    if let Some(ref mut s) = st {
                        s.position = self.stuck_q;
                    }
                }
                Ok(st)
            }
            fn poll_states(
                &self,
                ids: &[u8],
                models: &[Model],
                timeout: Duration,
            ) -> Result<Vec<Option<State>>> {
                let mut out = self.inner.poll_states(ids, models, timeout)?;
                for (i, &id) in ids.iter().enumerate() {
                    if id == 2 {
                        if let Some(ref mut s) = out[i] {
                            s.position = self.stuck_q;
                        }
                    }
                }
                Ok(out)
            }
        }
        let mut wps = Vec::new();
        for i in 0..20 {
            let t = i as f64 * 0.02;
            let q = 0.5 + (i as f64 * 0.06).min(0.60);
            wps.push(format!(r#"{{"t":{t:.3},"q":[{q:.4}],"v":[4.0]}}"#));
        }
        let traj_json = format!(
            r#"{{"format":"rebot-joint-trajectory","ids":[2],"control_hz":50,"waypoints":[{}]}}"#,
            wps.join(",")
        );
        let traj = parse_inline(&traj_json).unwrap();
        let mut arm_col = Arm::new(
            StuckBus {
                inner: MockBus::new(&[(2, 0.5)]),
                stuck_q: 0.5,
            },
            vec![2],
            vec![model("rs-06")],
            vec![50.0],
            vec![3.0],
            50,
        );
        arm_col.bring_up().unwrap();
        let mut args = Args::default();
        args.execute = true;
        args.max_follow_error = 0.25;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        let stop_flag = AtomicBool::new(false);
        let code = play_with_stop(&mut arm_col, &traj, &args, &mut logged, &mut notes, &stop_flag)
            .unwrap();
        assert_eq!(code, 1, "max_follow_error must abort with exit code 1");
        assert!(
            arm_col.last_vel.iter().all(|&v| v == 0.0),
            "collision abort must zero arm.last_vel, got {:?}",
            arm_col.last_vel
        );
        assert!(
            (arm_col.last[0] - 0.5).abs() < 1e-6,
            "collision abort must pull overshot arm.last[0] back to measured 0.5 rad, got {}",
            arm_col.last[0]
        );
    }

    #[test]
    fn r6_p0_b601_gripper_tau_max_torque_and_slow_speed_keepalive() {
        // 1. check_against_models & Arm::command must enforce gripper_max_torque on motor 7 tau.
        let crush_json = r#"{
            "format": "rebot-joint-trajectory", "ids": [2, 7], "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 2.0], "tau": [0.0, -3.0]},
                {"t": 0.02, "q": [0.0, 1.9], "tau": [0.0, -10.0]}
            ]
        }"#;
        let crush_traj = parse_inline(crush_json).unwrap();
        let models = vec![model("rs-06"), model("rs-00")];
        let err = check_against_models(&crush_traj, &models, 1.0, 3.5)
            .unwrap_err()
            .to_string();
        assert!(err.contains("feedforward torque"), "{err}");
        assert!(err.contains("3.5 Nm"), "{err}");

        let mild_json = r#"{
            "format": "rebot-joint-trajectory", "ids": [2, 7], "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 2.0], "tau": [0.0, -1.0]},
                {"t": 0.02, "q": [0.0, 1.9], "tau": [0.0, -2.0]}
            ]
        }"#;
        let mild_traj = parse_inline(mild_json).unwrap();
        assert!(check_against_models(&mild_traj, &models, 1.0, 3.5).is_ok());
        assert!(check_against_models(&mild_traj, &models, 1.0, 0.5).is_err());

        let mut arm_cap = Arm::new(
            MockBus::new(&[(2, 0.0), (GRIPPER_ID, 2.0)]),
            vec![2, GRIPPER_ID],
            models.clone(),
            vec![50.0, 50.0],
            vec![3.0, 3.0],
            50,
        )
        .with_gripper_max_torque(3.5);
        arm_cap.bring_up().unwrap();
        let before = arm_cap.bus.frames.borrow().len();
        assert!(arm_cap.command(&[0.0, 2.0], Some(&[0.0, -4.0]), None, false).is_err());
        assert_eq!(
            arm_cap.bus.frames.borrow().len(),
            before,
            "Arm::command must reject motor-7 tau > gripper_max_torque atomically with 0 frames sent"
        );
        assert!(arm_cap.command(&[0.0, 2.0], Some(&[0.0, -3.0]), None, false).is_ok());

        // 2. When gripper latches on stall/contact in play_with_stop, subsequent ticks must
        //    zero motor-7 feedforward tau so latched grasp never receives crush torque.
        let mock_latch = MockBus::new(&[(GRIPPER_ID, 2.0)]);
        *mock_latch.blocked.borrow_mut() = Some((GRIPPER_ID, 2.0));
        let mut arm_latch = Arm::new(
            mock_latch,
            vec![GRIPPER_ID],
            vec![model("rs-00")],
            vec![50.0],
            vec![3.0],
            50,
        )
        .with_gripper_max_torque(3.5);
        arm_latch.bring_up().unwrap();
        let mut latch_wps = Vec::new();
        for i in 0..25 {
            let t = i as f64 * 0.02;
            let q = (2.0 - i as f64 * 0.08).max(0.5);
            latch_wps.push(format!(r#"{{"t":{t:.3},"q":[{q:.4}],"tau":[-2.0]}}"#));
        }
        let latch_json = format!(
            r#"{{"format":"rebot-joint-trajectory","ids":[7],"control_hz":50,"waypoints":[{}]}}"#,
            latch_wps.join(",")
        );
        let latch_traj = parse_inline(&latch_json).unwrap();
        let mut latch_args = Args::default();
        latch_args.execute = true;
        latch_args.gripper_stall = 0.06;
        latch_args.gripper_stall_mode = GripperStallMode::Latch;
        latch_args.gripper_max_torque = 3.5;
        let mut logged = Vec::new();
        let mut notes = LogNotes::default();
        let stop_flag = AtomicBool::new(false);
        let code = play_with_stop(
            &mut arm_latch,
            &latch_traj,
            &latch_args,
            &mut logged,
            &mut notes,
            &stop_flag,
        )
        .unwrap();
        assert_eq!(code, 0, "latched gripper stall should complete cleanly");
        assert!(
            !notes.gripper_contacts.is_empty(),
            "expected gripper stall latch contact event"
        );
        let frames = arm_latch.bus.frames.borrow();
        let last_frame = frames.last().expect("expected gripper frames");
        assert!(
            last_frame.torque.abs() < 0.02,
            "latched gripper must zero motor-7 feedforward tau, got {:.3} Nm",
            last_frame.torque
        );

        // 3. Slow --speed 0.1 playback + tight can_watchdog_ms=120 must cap Arm::period and
        //    send keepalive frames during the 0.5 s inter-waypoint sleep without starving the watchdog.
        struct TimedBus {
            inner: MockBus,
            mit_times: RefCell<Vec<Instant>>,
        }
        impl Transport for TimedBus {
            fn send(&self, id: u32, data: &[u8]) -> Result<()> {
                if (id >> 24) == COMM_OPERATION_CONTROL {
                    self.mit_times.borrow_mut().push(Instant::now());
                }
                self.inner.send(id, data)
            }
            fn drain(&self, budget: usize) -> Result<()> {
                self.inner.drain(budget)
            }
            fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
                self.inner.read_position(id, timeout)
            }
            fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
                self.inner.read_u32_param(id, index, timeout)
            }
            fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
                self.inner.write_u32_param(id, index, value)
            }
            fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
                self.inner.read_status(model, id, timeout)
            }
            fn poll_states(
                &self,
                ids: &[u8],
                models: &[Model],
                timeout: Duration,
            ) -> Result<Vec<Option<State>>> {
                self.inner.poll_states(ids, models, timeout)
            }
        }
        let slow_json = r#"{
            "format": "rebot-joint-trajectory", "ids": [2], "control_hz": 10,
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.04, "q": [0.02]},
                {"t": 0.08, "q": [0.04]}
            ]
        }"#;
        let slow_traj = parse_inline(slow_json).unwrap();
        let mut arm_slow = Arm::new(
            TimedBus {
                inner: MockBus::new(&[(2, 0.0)]),
                mit_times: RefCell::new(Vec::new()),
            },
            vec![2],
            vec![model("rs-06")],
            vec![50.0],
            vec![3.0],
            10, // 100 ms raw period -> must be capped to <= 40 ms by can_watchdog_ms=120
        )
        .with_runtime_safety(120, 0);
        assert!(
            arm_slow.period <= Duration::from_millis(40),
            "with_runtime_safety(120, 0) must cap arm.period <= 40 ms, got {:?}",
            arm_slow.period
        );
        arm_slow.bring_up().unwrap();
        arm_slow.bus.mit_times.borrow_mut().clear();
        let mut slow_args = Args::default();
        slow_args.execute = true;
        slow_args.speed = 0.1; // 0.04 s / 0.1 = 400 ms per waypoint wait (> 120 ms watchdog!)
        slow_args.can_watchdog_ms = 120;
        slow_args.watchdog_ms = 200;
        let mut slow_logged = Vec::new();
        let mut slow_notes = LogNotes::default();
        let slow_code = play_with_stop(
            &mut arm_slow,
            &slow_traj,
            &slow_args,
            &mut slow_logged,
            &mut slow_notes,
            &stop_flag,
        )
        .unwrap();
        assert_eq!(slow_code, 0, "slow playback with keepalive must complete cleanly");
        let times = arm_slow.bus.mit_times.borrow();
        assert!(
            times.len() >= 10,
            "expected keepalive MIT frames during 800 ms slow playback, got only {}",
            times.len()
        );
        let max_gap = times
            .windows(2)
            .map(|w| w[1].saturating_duration_since(w[0]))
            .max()
            .unwrap_or(Duration::ZERO);
        assert!(
            max_gap < Duration::from_millis(110),
            "inter-frame CAN gap during slow playback must stay below 120 ms watchdog, got {:?}",
            max_gap
        );
    }

    #[test]
    fn r7_p0_b601_teleop_watchdog_hz_floor_and_final_wait_wd_abort() {
        // 1. min_teleop_hz_for_can_watchdog floors client hz against tight firmware CAN watchdogs,
        //    and run_teleop_loop enforces it even when slot.hz == 10.
        assert_eq!(min_teleop_hz_for_can_watchdog(0), 10);
        assert_eq!(min_teleop_hz_for_can_watchdog(500), 10);
        assert_eq!(min_teleop_hz_for_can_watchdog(120), 25);
        assert_eq!(min_teleop_hz_for_can_watchdog(100), 31);

        struct TeleopTimedBus {
            inner: MockBus,
            mit_times: Arc<Mutex<Vec<Instant>>>,
        }
        impl Transport for TeleopTimedBus {
            fn send(&self, id: u32, data: &[u8]) -> Result<()> {
                if (id >> 24) == COMM_OPERATION_CONTROL {
                    self.mit_times.lock().unwrap().push(Instant::now());
                }
                self.inner.send(id, data)
            }
            fn drain(&self, budget: usize) -> Result<()> {
                self.inner.drain(budget)
            }
            fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
                self.inner.read_position(id, timeout)
            }
            fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
                self.inner.read_u32_param(id, index, timeout)
            }
            fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
                self.inner.write_u32_param(id, index, value)
            }
            fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
                self.inner.read_status(model, id, timeout)
            }
            fn poll_states(
                &self,
                ids: &[u8],
                models: &[Model],
                timeout: Duration,
            ) -> Result<Vec<Option<State>>> {
                self.inner.poll_states(ids, models, timeout)
            }
        }

        let mit_times = Arc::new(Mutex::new(Vec::new()));
        let mut init_slot = TeleopSlot::default();
        init_slot.hz = 10;
        init_slot.watchdog_ms = 500;
        init_slot.max_step_rad = 0.05;
        init_slot.gripper_max_torque = 3.5;
        init_slot.feedback_timeout_s = 0.5;
        let slot = Arc::new(Mutex::new(init_slot));
        let wake = Arc::new(Condvar::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let slot_t = Arc::clone(&slot);
        let wake_t = Arc::clone(&wake);
        let cancel_t = Arc::clone(&cancel);
        let times_t = Arc::clone(&mit_times);
        let handle = thread::spawn(move || {
            let bus = TeleopTimedBus {
                inner: MockBus::new(&[(2, 0.0)]),
                mit_times: times_t,
            };
            run_teleop_loop(
                bus,
                vec![2],
                vec![model("rs-06")],
                vec![50.0],
                vec![3.0],
                120, // tight CAN watchdog -> must floor hz to 25 Hz (40 ms period)
                0,
                &slot_t,
                &wake_t,
                &cancel_t,
                None,
                Some(ready_tx),
            )
        });
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        mit_times.lock().unwrap().clear();
        thread::sleep(Duration::from_millis(260));
        cancel.store(true, Ordering::SeqCst);
        wake.notify_all();
        handle.join().unwrap().unwrap();
        let times = mit_times.lock().unwrap();
        assert!(
            times.len() >= 5,
            "teleop with can_watchdog_ms=120 & client hz=10 must floor to >=25 Hz, got only {} frames",
            times.len()
        );
        let max_gap = times
            .windows(2)
            .map(|w| w[1].saturating_duration_since(w[0]))
            .max()
            .unwrap_or(Duration::ZERO);
        assert!(
            max_gap < Duration::from_millis(100),
            "teleop inter-frame CAN gap must stay below 120 ms watchdog, got {:?}",
            max_gap
        );

        // 2. Host watchdog tripping during the FINAL waypoint wait in play_with_stop must
        //    still abort with exit code 1, notes.abort.is_some(), disable_on_shutdown=true,
        //    and hold_gripper_on_shutdown=true.
        struct SlowFinalKeepaliveBus {
            inner: MockBus,
            mit_count: std::cell::Cell<usize>,
        }
        impl Transport for SlowFinalKeepaliveBus {
            fn send(&self, id: u32, data: &[u8]) -> Result<()> {
                if (id >> 24) == COMM_OPERATION_CONTROL {
                    let n = self.mit_count.get() + 1;
                    self.mit_count.set(n);
                    if n == 3 {
                        // Stall during the final waypoint's keepalive frame so host-watchdog trips!
                        thread::sleep(Duration::from_millis(140));
                    }
                }
                self.inner.send(id, data)
            }
            fn drain(&self, budget: usize) -> Result<()> {
                self.inner.drain(budget)
            }
            fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
                self.inner.read_position(id, timeout)
            }
            fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
                self.inner.read_u32_param(id, index, timeout)
            }
            fn write_u32_param(&self, id: u8, index: u16, value: u32) -> Result<()> {
                self.inner.write_u32_param(id, index, value)
            }
            fn read_status(&self, model: Model, id: u8, timeout: Duration) -> Result<Option<State>> {
                self.inner.read_status(model, id, timeout)
            }
            fn poll_states(
                &self,
                ids: &[u8],
                models: &[Model],
                timeout: Duration,
            ) -> Result<Vec<Option<State>>> {
                self.inner.poll_states(ids, models, timeout)
            }
        }
        let final_wait_json = r#"{
            "format": "rebot-joint-trajectory", "ids": [2], "control_hz": 50,
            "waypoints": [
                {"t": 0.0, "q": [0.0]},
                {"t": 0.02, "q": [0.01]}
            ]
        }"#;
        let final_traj = parse_inline(final_wait_json).unwrap();
        let mut arm_wd = Arm::new(
            SlowFinalKeepaliveBus {
                inner: MockBus::new(&[(2, 0.0)]),
                mit_count: std::cell::Cell::new(0),
            },
            vec![2],
            vec![model("rs-06")],
            vec![50.0],
            vec![3.0],
            50,
        );
        arm_wd.bring_up().unwrap();
        arm_wd.bus.mit_count.set(0);
        let mut wd_args = Args::default();
        wd_args.execute = true;
        wd_args.speed = 0.1; // final waypoint wait = 200 ms, eff_wd_ms = max(60, 50) = 60 ms
        wd_args.watchdog_ms = 60;
        let mut wd_logged = Vec::new();
        let mut wd_notes = LogNotes::default();
        let stop_flag = AtomicBool::new(false);
        let wd_code = play_with_stop(
            &mut arm_wd,
            &final_traj,
            &wd_args,
            &mut wd_logged,
            &mut wd_notes,
            &stop_flag,
        )
        .unwrap();
        assert_eq!(wd_code, 1, "final-wait watchdog trip must abort with exit code 1");
        let abort_reason = wd_notes.abort.as_ref().map(|a| a.reason.as_str());
        assert!(
            abort_reason.map_or(false, |s| s.contains("watchdog tripped")),
            "expected watchdog abort note, got {:?}",
            abort_reason
        );
        assert!(arm_wd.disable_on_shutdown, "watchdog abort must set disable_on_shutdown");
        assert!(arm_wd.hold_gripper_on_shutdown, "watchdog abort must set hold_gripper_on_shutdown");
    }
}
