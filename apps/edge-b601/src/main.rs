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
use std::os::unix::io::RawFd;
use std::path::{Path, PathBuf};
use std::process::{Command as Process, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

// --------------------------------------------------------------------------- //
// Constants
// --------------------------------------------------------------------------- //

const TRAJECTORY_FORMAT: &str = "rebot-joint-trajectory";
const MAX_JOINT_STEP: f64 = 0.5; // rad between consecutive waypoints, sanity only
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

    let times: Vec<f64> = raw.waypoints.iter().map(|waypoint| waypoint.t).collect();
    if times.windows(2).any(|pair| pair[1] < pair[0]) {
        bail!("{}: waypoint times are not monotonic", path.display());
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
    if !duration_s.is_finite() {
        bail!("{}: 'duration_s' is not a finite number", path.display());
    }

    for (ci, gc) in raw.grasp_checks.iter().enumerate() {
        if !gc.t_start.is_finite() || !gc.t_end.is_finite() || gc.t_end <= gc.t_start {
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

    for pair in raw.waypoints.windows(2) {
        let step = pair[0]
            .q
            .iter()
            .zip(&pair[1].q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if step > MAX_JOINT_STEP {
            bail!("waypoints jump {step:.3} rad, above the {MAX_JOINT_STEP:.2} sanity limit");
        }
    }

    Ok(())
}

/// Refuse any feedforward torque or velocity that exceeds the tighter of the
/// URDF joint limit and the configured motor model's MIT range — instead of
/// letting `mit_frame()` silently clip it on the wire.
fn check_against_models(trajectory: &Trajectory, models: &[Model]) -> Result<()> {
    debug_assert_eq!(trajectory.ids.len(), models.len());
    for (index, waypoint) in trajectory.raw.waypoints.iter().enumerate() {
        if let Some(tau) = &waypoint.tau {
            for (joint, value) in tau.iter().enumerate() {
                let id = trajectory.ids[joint];
                let limit = urdf_effort_limit(id).min(models[joint].torque);
                if value.abs() > limit + 1e-6 {
                    bail!(
                        "{}: joint {} at waypoint {} commands feedforward torque {:+.3} Nm, \
                         above the {:.1} Nm limit (URDF {:.1} Nm / {} {:.1} Nm)",
                        trajectory.path.display(),
                        id,
                        index,
                        value,
                        limit,
                        urdf_effort_limit(id),
                        models[joint].name,
                        models[joint].torque
                    );
                }
            }
        }
        if let Some(v) = &waypoint.v {
            for (joint, value) in v.iter().enumerate() {
                let id = trajectory.ids[joint];
                let limit = urdf_velocity_limit(id).min(models[joint].velocity);
                if value.abs() > limit + 1e-6 {
                    bail!(
                        "{}: joint {} at waypoint {} commands velocity {:+.3} rad/s, \
                         above the {:.1} rad/s limit (URDF {:.1} rad/s / {} {:.1} rad/s)",
                        trajectory.path.display(),
                        id,
                        index,
                        value,
                        limit,
                        urdf_velocity_limit(id),
                        models[joint].name,
                        models[joint].velocity
                    );
                }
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
    let position = position.clamp(-model.position, model.position);
    let velocity = velocity.clamp(-model.velocity, model.velocity);
    let kp = kp.clamp(0.0, model.kp);
    let kd = kd.clamp(0.0, model.kd);
    let torque = torque.clamp(-model.torque, model.torque);

    let position_u16 = clamp_u16(((position / model.position) + 1.0) * 0x7FFF as f64);
    let velocity_u16 = clamp_u16(((velocity / model.velocity) + 1.0) * 0x7FFF as f64);
    let kp_u16 = clamp_u16((kp / model.kp) * 0xFFFF as f64);
    let kd_u16 = clamp_u16((kd / model.kd) * 0xFFFF as f64);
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
        let deadline = Instant::now() + timeout;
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
        }
        Ok(())
    }

    fn read_position(&self, id: u8, timeout: Duration) -> Result<f64> {
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&PARAM_MECHANICAL_POSITION.to_le_bytes());
        self.send(ext_id(COMM_READ_PARAMETER, HOST_ID as u16, id), &payload)?;

        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                bail!("no reply to the 0x7019 read from motor {id}");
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
            if frame.comm() != COMM_READ_PARAMETER {
                continue;
            }
            // The response may echo the request (motor id in the low byte) or use
            // the receive layout (host in the low byte, motor in the next one).
            if !frame.is_from(id) {
                continue;
            }
            let bytes = [frame.data[4], frame.data[5], frame.data[6], frame.data[7]];
            let value = f32::from_le_bytes(bytes) as f64;
            if !value.is_finite() {
                bail!("motor {id} returned a non-finite position");
            }
            return Ok(value);
        }
    }

    fn read_u32_param(&self, id: u8, index: u16, timeout: Duration) -> Result<u32> {
        let mut payload = [0u8; 8];
        payload[0..2].copy_from_slice(&index.to_le_bytes());
        self.send(ext_id(COMM_READ_PARAMETER, HOST_ID as u16, id), &payload)?;

        let deadline = Instant::now() + timeout;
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
        let deadline = Instant::now() + timeout;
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
        let deadline = Instant::now() + timeout;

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
    /// value. No `poll(2)` wait is involved.
    fn poll_available(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        self.poll_available_inner(ids, models, false)
    }

    /// Same drain, but a fault frame is reported and skipped instead of
    /// aborting. Only the shutdown ramp uses this: a faulted motor may keep
    /// emitting fault frames, and bailing on each one would strand the arm
    /// wherever the playback stopped (§ module doc: every exit ramps home).
    fn poll_available_tolerant(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        self.poll_available_inner(ids, models, true)
    }

    fn poll_available_inner(
        &self,
        ids: &[u8],
        models: &[Model],
        tolerate_faults: bool,
    ) -> Result<Vec<Option<State>>> {
        let mut found: Vec<Option<State>> = vec![None; ids.len()];
        for _ in 0..1024 {
            let Some(frame) = self.recv_nowait()? else {
                break;
            };
            if frame.comm() == COMM_FAULT_REPORT {
                if !tolerate_faults {
                    bail!(
                        "motor id {} reported a fault frame: {}",
                        frame.status_device(),
                        hex(&frame.data)
                    );
                }
                println!(
                    "  fault frame during the return ramp: motor id {} {} (skipped)",
                    frame.status_device(),
                    hex(&frame.data)
                );
                continue;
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
                if !tolerate_faults {
                    bail!(
                        "motor id {device} reported status fault bits: {}",
                        format_fault_bits(state.fault_bits)
                    );
                }
                println!(
                    "  status fault bits during the return ramp: motor id {device} {} (skipped)",
                    format_fault_bits(state.fault_bits)
                );
                continue;
            }
            found[index] = Some(state);
        }
        Ok(found)
    }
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

    fn clear_reader_fault(&self) {
        if let Some(reader) = &self.reader {
            reader.telemetry.clear_fault();
        }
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
                if let Ok(mut snap) = self.snapshot.lock() {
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
        if let Ok(mut fault) = self.fault.lock() {
            if fault.is_none() {
                *fault = Some(message);
            }
        }
        self.fault_flag.store(true, Ordering::SeqCst);
    }

    fn fault(&self) -> Option<String> {
        if !self.fault_flag.load(Ordering::SeqCst) {
            return None;
        }
        self.fault.lock().ok().and_then(|fault| fault.clone())
    }

    /// Drop the latched fault. Only the shutdown ramp may call this: the
    /// interlock exists to stop trajectory playback, not to strand the arm
    /// mid-workspace. A fresh fault frame re-latches immediately.
    fn clear_fault(&self) {
        if let Ok(mut fault) = self.fault.lock() {
            *fault = None;
        }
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

    /// Shutdown-ramp variant: fault frames are skipped, not fatal. Test doubles
    /// without fault frames can keep the strict path.
    fn poll_available_tolerant(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        self.poll_available(ids, models)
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

    fn clear_reader_fault(&self) {}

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

    fn poll_available_tolerant(&self, ids: &[u8], models: &[Model]) -> Result<Vec<Option<State>>> {
        CanBus::poll_available_tolerant(self, ids, models)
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

    fn clear_reader_fault(&self) {
        CanBus::clear_reader_fault(self)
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
    /// Firmware CAN watchdog timeout (0x7028) in ms; 0 disables programming it.
    can_watchdog_ms: u32,
    /// Inter-frame spacing between consecutive motor TX writes in a tick.
    tx_pace: Duration,
    /// Target open angle (rad) for motor 7 after ramping home.
    gripper_open_rad: f64,
    /// When true (stall, stop, latched object), hold motor 7 instead of opening on shutdown.
    hold_gripper_on_shutdown: bool,
}

impl<T: Transport> Arm<T> {
    fn new(bus: T, ids: Vec<u8>, models: Vec<Model>, kp: Vec<f64>, kd: Vec<f64>, hz: u32) -> Self {
        let count = ids.len();
        Self {
            bus,
            ids,
            models,
            kp,
            kd,
            period: Duration::from_secs_f64(1.0 / f64::from(hz)),
            start: vec![f64::NAN; count],
            last: vec![f64::NAN; count],
            last_tau: vec![0.0; count],
            last_vel: vec![0.0; count],
            enabled_motors: BTreeSet::new(),
            telemetry_active: false,
            can_watchdog_ms: DEFAULT_CAN_WATCHDOG_MS,
            tx_pace: Duration::ZERO,
            gripper_open_rad: GRIPPER_OPEN_RAD,
            hold_gripper_on_shutdown: false,
        }
    }

    fn with_runtime_safety(mut self, can_watchdog_ms: u32, tx_pace_us: u64) -> Self {
        self.can_watchdog_ms = can_watchdog_ms;
        self.tx_pace = Duration::from_micros(tx_pace_us);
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
    /// partial bring-up. Clears ownership even on bus failure and returns the
    /// first error while still attempting every owned motor.
    fn disable_owned(&mut self) -> Result<()> {
        let owned: Vec<u8> = self.enabled_motors.iter().copied().collect();
        self.enabled_motors.clear();
        let mut first_error = None;
        for id in &owned {
            if let Err(error) = self.disable(*id) {
                first_error.get_or_insert(error);
            }
        }
        if self.can_watchdog_ms > 0 {
            // Clear the RAM CAN timeout on clean exit so offline reads / tools
            // do not see a leftover watchdog timer.
            for id in &owned {
                let _ = self.bus.write_u32_param(*id, PARAM_CAN_TIMEOUT, 0);
            }
        }
        if !owned.is_empty() {
            if let Err(error) = self.bus.drain(64) {
                first_error.get_or_insert(error);
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn bring_up(&mut self) -> Result<()> {
        // 1. Pre-enable safety check: set MIT mode and read back every motor's
        //    Type-2 status before enabling ANY motor. Refuse already-enabled or
        //    faulted motors instead of hijacking them or auto-clearing faults.
        for joint in 0..self.ids.len() {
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

        // 3. Enable each motor one by one, recording ownership immediately so a
        //    partial bring-up failure disables only the motors this process enabled.
        for joint in 0..self.ids.len() {
            let id = self.ids[joint];
            if let Err(error) = self.enable(id) {
                let _ = self.disable_owned();
                return Err(error);
            }
            self.enabled_motors.insert(id);
            let state =
                match self
                    .bus
                    .read_status(self.models[joint], id, Duration::from_millis(500))
                {
                    Ok(Some(state)) => state,
                    Ok(None) => {
                        let _ = self.disable_owned();
                        bail!("no status frame from motor {id} after enable");
                    }
                    Err(error) => {
                        let _ = self.disable_owned();
                        return Err(error);
                    }
                };
            if state.fault_bits != 0 {
                let _ = self.disable_owned();
                bail!(
                    "motor {id} reported fault bits right after enable: {}",
                    format_fault_bits(state.fault_bits)
                );
            }
            self.start[joint] = state.position;
            self.last[joint] = state.position;
            println!(
                "  motor {:<2} start={:+.4} rad (vel={:+.3}, tq={:+.2}, {:.1} C)",
                id, state.position, state.velocity, state.torque, state.temperature
            );
            if let Err(error) = self.bus.drain(64) {
                let _ = self.disable_owned();
                return Err(error);
            }
        }

        // 4. Emit an immediate zero-velocity hold batch matching the observed
        //    pose so there is no unguarded gap after arming the CAN watchdog.
        let initial_hold = self.start.clone();
        if let Err(error) = self.command(&initial_hold, None, None, false) {
            let _ = self.disable_owned();
            return Err(error);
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
            let vel_limit = urdf_velocity_limit(id).min(model.velocity);
            if !velocity.is_finite() || velocity.abs() > vel_limit + 1e-6 {
                bail!(
                    "motor {id} velocity {velocity} is non-finite or above {vel_limit:.1} rad/s"
                );
            }
            let tau_limit = urdf_effort_limit(id).min(model.torque);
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
            self.bus.send(frame_id, &data)?;
            self.last[joint] = targets[joint];
            self.last_vel[joint] = velocities.map_or(0.0, |values| values[joint]);
            self.last_tau[joint] = torques.map_or(0.0, |values| values[joint]);
        }
        // The reader owns the receive queue while it is active; draining here
        // would steal its status frames.
        if drain && !self.telemetry_active {
            self.bus.drain(64)?;
        }
        Ok(())
    }

    /// Cosine-eased leg from where we last commanded to `targets`.
    ///
    /// The start point is the last commanded position, not the pose captured at
    /// bring-up: a leg that returns to that pose must ramp into it, not step.
    fn move_leg(
        &mut self,
        targets: &[f64],
        duration: f64,
        label: &str,
        track: bool,
        honor_interrupt: bool,
        tolerate_faults: bool,
    ) -> Result<()> {
        self.move_leg_with_tau(
            targets,
            duration,
            label,
            track,
            honor_interrupt,
            tolerate_faults,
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
        tolerate_faults: bool,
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
            if honor_interrupt && interrupted() {
                break;
            }
            if !self.telemetry_active {
                let states = if tolerate_faults {
                    self.bus.poll_available_tolerant(&self.ids, &self.models)?
                } else {
                    self.bus.poll_available(&self.ids, &self.models)?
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

            sleep_until(t0 + self.period.mul_f64(f64::from(step + 1)));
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
    fn brake_to_rest(&mut self, seconds: f64, tolerate_faults: bool) -> Result<()> {
        let v0 = self.last_vel.clone();
        let max_v = v0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_v.is_finite() || max_v <= 0.05 {
            return Ok(());
        }
        let dt = self.period.as_secs_f64();
        let steps = (seconds / dt).round().max(1.0) as u32;
        let hold_tau = self.last_tau.clone();
        let mut q = self.last.clone();
        let t0 = Instant::now();
        for step in 1..=steps {
            if !self.telemetry_active {
                let _ = if tolerate_faults {
                    self.bus.poll_available_tolerant(&self.ids, &self.models)?
                } else {
                    self.bus.poll_available(&self.ids, &self.models)?
                };
            }
            let u = f64::from(step) / f64::from(steps);
            let scale = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
            let mut vel = Vec::with_capacity(v0.len());
            for j in 0..q.len() {
                let vj = v0[j] * scale;
                q[j] = (q[j] + vj * dt).clamp(-MIT_POSITION_LIMIT, MIT_POSITION_LIMIT);
                vel.push(vj);
            }
            self.command(&q, Some(&hold_tau), Some(&vel), false)?;
            sleep_until(t0 + self.period.mul_f64(f64::from(step)));
        }
        Ok(())
    }

    fn shut_down(&mut self, stay_enabled: bool, track: bool) -> Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        // A fault abort leaves the reader's fault latched, and command() refuses
        // to send while it is set. The return ramp is the documented exception
        // (module doc: every exit ramps home), so drop the latch for the ramp
        // only. A fresh fault frame re-latches and stops the ramp; the disable
        // below still runs either way.
        let had_fault = if let Some(fault) = self.bus.reader_fault() {
            println!("  fault latched during playback: {fault}");
            println!("  clearing the latch for the return ramp");
            self.bus.clear_reader_fault();
            true
        } else {
            false
        };
        println!("  returning to the start pose...");
        // Arm joints return to the pose measured before playback. For motor 7
        // (the gripper), on a normal exit (no stall, stop, latched object, or
        // fault) we preserve any wider opening during the return ramp so an
        // already-open jaw is never closed on the way home, and after the arm
        // reaches home we smoothly open motor 7 to full open so the next run
        // starts ready in the open position. On a gripper stall, `/stop`,
        // latched grasp, or fault, `hold_gripper_on_shutdown` / `had_fault`
        // keeps `start[gripper]` untouched instead of opening or pressing.
        let mut home = self.start.clone();
        let gripper_idx = self.ids.iter().position(|id| *id == GRIPPER_ID);
        let open_after_home =
            gripper_idx.is_some() && !self.hold_gripper_on_shutdown && !had_fault;
        if let Some(g) = gripper_idx {
            if open_after_home && self.last[g].is_finite() {
                home[g] = self.last[g].max(home[g]).min(self.gripper_open_rad);
            }
        }

        // 1. Brake any in-flight motion smoothly while holding `last_tau` so an
        //    abort mid-leg never slams `v_cmd -> 0` or drops `tau_ff -> 0` in one
        //    tick (which causes a planetary gear click under load).
        // 2. When returning an extended 6-DOF arm to park, fold via the lifted
        //    25-deg unpark staging pose first so j4 clears j2's casing before
        //    gently lowering onto the mechanical zero stops, tapering `tau_ff -> 0`.
        // 3. Once home, open the gripper to full open if not already open.
        let ramp = self.brake_to_rest(0.25, true).and_then(|_| {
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
                    true,
                    if has_tau { Some(&start_tau) } else { None },
                    if has_tau { Some(&stage_tau) } else { None },
                )?;
                self.move_leg_with_tau(
                    &home,
                    1.5,
                    "home",
                    track,
                    false,
                    true,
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
                    true,
                    if has_tau { Some(&start_tau) } else { None },
                    if has_tau { Some(&zero_tau) } else { None },
                )?;
                self.hold(&home, 0.5, false)?;
            }

            if open_after_home {
                if let Some(g) = gripper_idx {
                    if home[g] < self.gripper_open_rad - 0.02 {
                        println!("  opening gripper to full open ({:.2} rad)...", self.gripper_open_rad);
                        let mut open_pose = home.clone();
                        open_pose[g] = self.gripper_open_rad;
                        let open_s = gripper_open_duration(home[g], self.gripper_open_rad);
                        self.move_leg_with_tau(
                            &open_pose,
                            open_s,
                            "open",
                            track,
                            false,
                            true,
                            if has_tau { Some(&zero_tau) } else { None },
                            if has_tau { Some(&zero_tau) } else { None },
                        )?;
                        self.hold(&open_pose, 0.3, false)?;
                    }
                }
            }
            Ok(())
        });

        if stay_enabled {
            println!("  --stay-enabled: leaving torque ON (motors keep holding).");
            return ramp;
        }

        println!("  disabling torque (gravity-loaded joints may sag)");
        let disable_result = self.disable_owned();
        ramp?;
        disable_result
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

fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

extern "C" fn on_signal(_signal: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() -> Result<()> {
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_signal as libc::sighandler_t;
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
    --delay <SECONDS>        Hold the start pose before the motion starts
    --max-follow-error <RAD> Abort when measured position lags by more than this
                             (checked once a second of trajectory time; 0 disables)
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
    --channel/--model/--model-spec/--kp/--kd/--ramp/--gripper-stall/
    --stay-enabled/--track  Defaults for the player that /play re-executes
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
    if !args.ramp.is_finite() || !args.speed.is_finite() || !args.delay.is_finite() {
        bail!("--ramp, --speed and --delay must be finite numbers");
    }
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
        arm.bring_up()?;
    }
    // The reader thread is only needed for active reporting. Without it the
    // playback loop uses a zero-wait drain of the queued command replies.
    if args.active_report {
        arm.start_telemetry()?;
        if let Err(error) = arm.start_active_reports() {
            arm.stop_telemetry();
            return Err(error);
        }
    }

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
            arm.move_leg(
                &targets,
                args.ramp.clamp(0.5, 10.0),
                "align",
                args.track,
                true,
                false,
            )?;
            if is_stopped() {
                println!("Interrupted - ramping home before disabling.");
                return Ok(130);
            }
        }

        if args.delay > 0.0 {
            println!(
                "  waiting {:.0} s while holding the start pose - get your ruler ready",
                args.delay
            );
            let deadline = Instant::now() + Duration::from_secs_f64(args.delay);
            let mut announced: i64 = -1;
            while Instant::now() < deadline {
                if is_stopped() {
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
        let mut next_follow_check = 0.5_f64;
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
        let gripper = arm.ids.iter().position(|id| *id == GRIPPER_ID);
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
            // blasts back-to-back CAN frames into the MCP2515 TX buffer.
            // Never coalesce ticks inside an active motor-7 grasp check window.
            let now_s = t0.elapsed().as_secs_f64();
            while can_coalesce_waypoint(waypoints, index, gripper, &sample_at)
                && !grasp_specs.get(grasp_next_idx).map_or(false, |gc| {
                    let wt = waypoints[index].t;
                    wt >= gc.t_start - 0.05 && wt <= gc.t_end + 0.05
                })
                && now_s > waypoints[index + 1].t / speed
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
                } else if let Some(states) = arm.bus.latest_states() {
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
            } else {
                let states = arm.bus.poll_available(&arm.ids, &arm.models)?;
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

            let mut velocities_buf: Option<Vec<f64>> = None;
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
                        if let Some(v) = waypoint.v.as_deref() {
                            let mut v_mod = v.to_vec();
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
                                if let Some(v) = waypoint.v.as_deref() {
                                    let mut v_mod = v.to_vec();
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
                            if let Some(v) = waypoint.v.as_deref() {
                                let mut v_mod = v.to_vec();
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
            let check_due = args.max_follow_error > 0.0 && elapsed >= next_follow_check;
            let torques = waypoint.tau.as_deref();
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

            if check_due {
                next_follow_check = elapsed + 1.0;
                for joint in 0..arm.ids.len() {
                    let gap = (targets[joint] - held[joint]).abs();
                    // The worst gap seen at any check, abort or not: the log's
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
                        abort_reason = Some(format!(
                            "motor {} is not following: commanded {:+.3}, measured {:+.3} ({:.2} rad behind)",
                            arm.ids[joint], targets[joint], held[joint], gap
                        ));
                        break;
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
            sleep_until(t0 + Duration::from_secs_f64(elapsed));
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
            arm.hold_gripper_on_shutdown = true;
        }

        if is_stopped() {
            // Preserve the current jaw opening if wider than the parked closed
            // stop so an abort return ramp never crushes a held object tighter
            // before torque drops at park.
            if let Some(gripper) = gripper {
                if held[gripper] > arm.start[gripper] + 0.05 {
                    arm.start[gripper] = held[gripper];
                }
                arm.hold_gripper_on_shutdown = true;
            }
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
                arm.hold_gripper_on_shutdown = true;
            }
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
const MAX_CONNECTIONS: usize = 32;
static LIVE_CONNECTIONS: AtomicUsize = AtomicUsize::new(0);

struct ConnectionGuard;

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        LIVE_CONNECTIONS.fetch_sub(1, Ordering::SeqCst);
    }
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

#[derive(Debug, Clone)]
struct TeleopSlot {
    active: bool,
    stop_requested: bool,
    ids: Vec<u8>,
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
    ready_tx: Option<mpsc::SyncSender<Result<Vec<f64>>>>,
) -> Result<()> {
    let (hz, watchdog_ms, max_step_rad) = {
        let s = slot.lock().unwrap_or_else(|e| e.into_inner());
        let hz = s.hz.clamp(10, 100);
        (
            hz,
            s.watchdog_ms.clamp(100, MAX_TELEOP_WATCHDOG_MS),
            effective_teleop_step(s.max_step_rad, hz),
        )
    };

    let mut arm = Arm::new(bus, ids.clone(), models, kp, kd, hz as u32)
        .with_runtime_safety(can_watchdog_ms, tx_pace_us);
    if let Err(err) = arm.bring_up() {
        if let Some(tx) = ready_tx {
            let _ = tx.send(Err(Error::new(err.0.clone())));
        }
        return Err(err);
    }
    if let Err(err) = arm.start_telemetry() {
        let _ = arm.disable_owned();
        if let Some(tx) = ready_tx {
            let _ = tx.send(Err(Error::new(err.0.clone())));
        }
        return Err(err);
    }

    let q_seed = arm.start.clone();
    {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.stop_requested {
            drop(s);
            arm.stop_telemetry();
            let _ = arm.disable_owned();
            if let Some(tx) = ready_tx {
                let _ = tx.send(Err(Error::new("teleop aborted during startup")));
            }
            return Ok(());
        }
        s.ids = ids.clone();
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
    }
    if let Some(tx) = ready_tx {
        let _ = tx.send(Ok(q_seed.clone()));
    }

    let period = Duration::from_secs_f64(1.0 / hz as f64);
    let idle_abort = Duration::from_millis(watchdog_ms) + Duration::from_secs(TELEOP_IDLE_ABORT_S);
    let mut prev_meas = q_seed;
    let mut pending_jump: Vec<Option<f64>> = vec![None; ids.len()];
    let mut follow_err_ticks: Vec<u32> = vec![0; ids.len()];
    let mut had_fault = false;

    loop {
        let tick_start = Instant::now();
        let (q_next, tau_ff) = {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            if !s.active || s.stop_requested {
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
            if !expired {
                for i in 0..s.tau_ff.len().min(s.tau_ff_target.len()) {
                    let delta = (s.tau_ff_target[i] - s.tau_ff[i])
                        .clamp(-MAX_TELEOP_TAU_STEP_NM, MAX_TELEOP_TAU_STEP_NM);
                    s.tau_ff[i] += delta;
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

        // Read feedback from the background reader thread when active (or
        // strict poll_available otherwise) so fault frames abort immediately.
        let fb_res = if arm.telemetry_active {
            if let Some(fault) = arm.bus.reader_fault() {
                Err(Error::new(fault))
            } else {
                Ok(arm.bus.latest_states().unwrap_or_else(|| vec![None; arm.ids.len()]))
            }
        } else {
            arm.bus.poll_available(&arm.ids, &arm.models)
        };
        match fb_res {
            Ok(states) => {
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
            if s.active && !s.stop_requested {
                let _ = wake.wait_timeout(s, rem);
            }
        }
    }

    if had_fault {
        // Immediate torque cut on motor fault so a faulting actuator is never ramped.
        arm.stop_telemetry();
        let _ = arm.disable_owned();
    } else {
        // Gentle return home holding the current gripper jaw angle (matching agent mode
        // so the heavy arm never drops under gravity and grasped objects aren't dropped).
        if let Some(g) = arm.ids.iter().position(|id| *id == GRIPPER_ID) {
            arm.start[g] = arm.last[g];
        }
        arm.hold_gripper_on_shutdown = true;
        let _ = arm.shut_down(false, false);
        arm.stop_telemetry();
    }
    let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
    s.active = false;
    Ok(())
}

struct ServerState {
    args: ServeArgs,
    started: Instant,
    playing: Arc<AtomicBool>,
    stopping: AtomicBool,
    child: AtomicI32,
    // A pidfd pins the child's identity, so /stop can signal it without the
    // PID-reuse race a bare kill(pid) has between exit and store(0). -1 when
    // unavailable (non-Linux or old kernel); stop() then falls back to kill.
    // pidfd_lock serializes using the fd against closing it after the wait.
    child_pidfd: AtomicI32,
    pidfd_lock: Mutex<()>,
    teleop: Arc<Mutex<TeleopSlot>>,
    teleop_wake: Arc<Condvar>,
    teleop_thread: Mutex<Option<thread::JoinHandle<()>>>,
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

    let listener = TcpListener::bind(&args.listen).map_err(|error| {
        Error::new(format!(
            "cannot bind {}: {error}\n(is another rebot-edge serve running?)",
            args.listen
        ))
    })?;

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
        playing: Arc::new(AtomicBool::new(false)),
        stopping: AtomicBool::new(false),
        child: AtomicI32::new(0),
        child_pidfd: AtomicI32::new(-1),
        pidfd_lock: Mutex::new(()),
        teleop: Arc::new(Mutex::new(TeleopSlot::default())),
        teleop_wake: Arc::new(Condvar::new()),
        teleop_thread: Mutex::new(None),
    });

    for connection in listener.incoming() {
        match connection {
            Ok(stream) => {
                if LIVE_CONNECTIONS.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    LIVE_CONNECTIONS.fetch_sub(1, Ordering::SeqCst);
                    eprintln!("http: connection limit reached, dropping a request");
                    continue;
                }
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    let _guard = ConnectionGuard;
                    let mut stream = stream;
                    if let Err(error) = handle_connection(&mut stream, &state) {
                        eprintln!("http: {error}");
                    }
                });
            }
            Err(error) => eprintln!("http: accept failed: {error}"),
        }
    }
    Ok(0)
}

fn handle_connection(stream: &mut TcpStream, state: &ServerState) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let mut reader = BufReader::new(stream.try_clone()?);

    let request = match read_request(&mut reader, MAX_BODY_BYTES) {
        Ok(request) => request,
        Err(error) => {
            let status = if error.0.starts_with("body too large") {
                413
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

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<String> {
    let mut buf = Vec::new();
    let n = reader.by_ref().take((max_bytes + 1) as u64).read_until(b'\n', &mut buf)?;
    if n > max_bytes {
        bail!("headers too large");
    }
    String::from_utf8(buf).map_err(|_| Error::new("non-UTF-8 HTTP header"))
}

fn read_request<R: BufRead>(reader: &mut R, limit: usize) -> Result<Request> {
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
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Request {
        method,
        path,
        query,
        token,
        body,
    })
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
            if state
                .playing
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                return (409, serde_json::json!({
                    "ok": false,
                    "error": "arm bus is busy (playback or teleop transition in progress)",
                }));
            }
            struct PlayingGuard<'a>(&'a AtomicBool);
            impl Drop for PlayingGuard<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::SeqCst);
                }
            }
            let _bus_guard = PlayingGuard(&state.playing);
            let ids = request
                .query
                .get("ids")
                .map(String::as_str)
                .unwrap_or(&state.args.ids_spec);
            match pose_payload(&state.args.channel, ids) {
                Ok(payload) => (200, payload),
                Err(error) => (503, serde_json::json!({ "ok": false, "error": error.0 })),
            }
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
    serde_json::json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "channel": state.args.channel,
        "can_up": can_is_up(&state.args.channel),
        "allow_execute": state.args.allow_execute,
        "gripper_stall_s": state.args.gripper_stall,
        "gripper_max_torque_nm": state.args.gripper_max_torque,
        "playing": state.playing.load(Ordering::SeqCst),
        "teleop_active": state.teleop.lock().unwrap_or_else(|e| e.into_inner()).active,
        "uptime_s": state.started.elapsed().as_secs(),
    })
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
    let hz = parsed.get("hz").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_TELEOP_HZ).clamp(10, 100);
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
    if !can_is_up(&state.args.channel) {
        return (503, serde_json::json!({
            "ok": false,
            "error": format!("{} is not UP; bring up the CAN interface before starting teleop", state.args.channel),
        }));
    }

    if state.playing.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return (409, serde_json::json!({
            "ok": false,
            "error": "a trajectory or teleop session is already active; POST /stop first",
        }));
    }
    if let Some(prev) = state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = prev.join();
    }
    {
        let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
        *s = TeleopSlot {
            active: false,
            stop_requested: false,
            ids: ids.clone(),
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

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<Vec<f64>>>(1);
    let channel = state.args.channel.clone();
    let can_watchdog_ms = state.args.can_watchdog_ms;
    let tx_pace_us = state.args.tx_pace_us;
    let playing = Arc::clone(&state.playing);
    let wake = Arc::clone(&state.teleop_wake);
    let slot = Arc::clone(&state.teleop);
    let handle = thread::spawn(move || {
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
                Some(ready_tx.clone()),
            )
        });
        if let Err(err) = res {
            let _ = ready_tx.send(Err(Error::new(err.0.clone())));
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(err.0);
            s.active = false;
        }
        playing.store(false, Ordering::SeqCst);
    });
    // Register handle BEFORE waiting on bring-up so a concurrent POST /stop
    // always joins the thread and never returns 200 while motors are still live.
    *state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);

    match ready_rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(initial_q)) => {
            let aborted = state.teleop.lock().unwrap_or_else(|e| e.into_inner()).stop_requested;
            if aborted {
                if let Some(h) = state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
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
            if let Some(h) = state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = h.join();
            }
            (503, serde_json::json!({
                "ok": false,
                "error": format!("teleop bring-up failed: {}", err.0),
            }))
        }
        Err(_) => {
            {
                let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
                s.active = false;
                s.stop_requested = true;
                state.teleop_wake.notify_all();
            }
            (503, serde_json::json!({
                "ok": false,
                "error": "teleop bring-up timed out waiting for CAN motors",
            }))
        }
    }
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
        for (i, &val) in tau.iter().enumerate() {
            let id = s.ids.get(i).copied().unwrap_or((i + 1) as u8);
            let lim = urdf_effort_limit(id) * TELEOP_TAU_FF_FRACTION;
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
    if let Err(error) = check_against_models(&trajectory, &models) {
        return (400, serde_json::json!({ "ok": false, "error": error.0 }));
    }

    if let Some(raw_start) = request.query.get("start_at_ms") {
        if !raw_start.trim().is_empty() {
            if let Err((code, msg)) = validate_start_at_ms(raw_start) {
                return (code, serde_json::json!({ "ok": false, "error": msg }));
            }
        }
    }

    if state
        .playing
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return (409, serde_json::json!({
            "ok": false,
            "error": "a trajectory is already playing; POST /stop first",
        }));
    }
    if let Some(prev) = state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = prev.join();
    }
    state.stopping.store(false, Ordering::SeqCst);

    let result = run_child(state, text, dry, request);
    state.playing.store(false, Ordering::SeqCst);
    result
}

fn run_child(
    state: &ServerState,
    text: &str,
    dry: bool,
    request: &Request,
) -> (u16, serde_json::Value) {
    let path = std::env::temp_dir().join(format!(
        "rebot-play-{}-{}.json",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos())
            .unwrap_or(0)
    ));
    if let Err(error) = fs::write(&path, text) {
        return (500, serde_json::json!({ "ok": false, "error": format!("cannot write {}: {error}", path.display()) }));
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
            return (500, serde_json::json!({ "ok": false, "error": format!("cannot find my own binary: {error}") }));
        }
    };

    let gripper_max_torque = match resolve_play_gripper_max_torque(
        state.args.gripper_max_torque,
        request.query.get("gripper_max_torque").map(String::as_str),
    ) {
        Ok(limit) => limit,
        Err(error) => {
            let _ = fs::remove_file(&path);
            return (400, serde_json::json!({ "ok": false, "error": error.to_string() }));
        }
    };

    let mut command = Process::new(executable);
    command.arg(&path);
    command.arg(if dry { "--check" } else { "--execute" });
    command.arg(format!("--channel={}", state.args.channel));
    command.arg(format!("--model={}", state.args.model));
    command.arg(format!("--model-spec={}", state.args.model_spec));
    command.arg(format!(
        "--kp={}",
        request.query.get("kp").unwrap_or(&state.args.kp_spec)
    ));
    command.arg(format!(
        "--kd={}",
        request.query.get("kd").unwrap_or(&state.args.kd_spec)
    ));
    command.arg(format!("--ramp={}", state.args.ramp));
    command.arg(format!("--can-watchdog-ms={}", state.args.can_watchdog_ms));
    command.arg(format!("--watchdog-ms={}", state.args.watchdog_ms));
    command.arg(format!("--feedback-timeout={}", state.args.feedback_timeout));
    command.arg(format!("--tx-pace-us={}", state.args.tx_pace_us));
    if state.args.gripper_stall > 0.0 {
        command.arg(format!("--gripper-stall={}", state.args.gripper_stall));
        let mode = request
            .query
            .get("gripper_stall_mode")
            .map(String::as_str)
            .unwrap_or(state.args.gripper_stall_mode.as_str());
        command.arg(format!("--gripper-stall-mode={mode}"));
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

    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&path);
            return (500, serde_json::json!({ "ok": false, "error": format!("cannot start the player: {error}") }));
        }
    };
    // Open the pidfd before publishing the pid, under the same lock stop()
    // takes, so a published child always has its pidfd set (or -1 if the
    // kernel lacks pidfd). pidfd_send_signal then cannot hit a reused PID.
    #[cfg(target_os = "linux")]
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, child.id() as i32, 0u32) } as i32;
    {
        let _guard = state.pidfd_lock.lock().unwrap();
        #[cfg(target_os = "linux")]
        state.child_pidfd.store(pidfd, Ordering::SeqCst);
        state.child.store(child.id() as i32, Ordering::SeqCst);
    }

    let output = child.wait_with_output();
    {
        // Close the pidfd and clear the pid atomically wrt stop(): under this
        // lock, pidfd == -1 implies child == 0, so stop() never falls back to
        // kill() on a stale pid once the child has been reaped.
        let _guard = state.pidfd_lock.lock().unwrap();
        #[cfg(target_os = "linux")]
        {
            let fd = state.child_pidfd.swap(-1, Ordering::SeqCst);
            if fd >= 0 {
                unsafe { libc::close(fd); }
            }
        }
        state.child.store(0, Ordering::SeqCst);
    }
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
            return (500, serde_json::json!({ "ok": false, "error": format!("the player did not finish: {error}") }))
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    let (status, mut payload) = if state.stopping.load(Ordering::SeqCst) {
        state.stopping.store(false, Ordering::SeqCst);
        (200, serde_json::json!({
            "ok": true,
            "executed": false,
            "stopped": true,
            "output": stdout,
            "note": "SIGTERM sent: the player ramps home and drops torque",
        }))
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
    (status, payload)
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
    if !state.args.allow_execute {
        return (403, serde_json::json!({
            "ok": false,
            "error": "execution is disabled: start the server with --allow-execute",
        }));
    }
    // Hold the pidfd lock across the whole decision so the child cannot be
    // reaped (pidfd closed, pid cleared) between reading the pid and signaling.
    let was_teleop = {
        let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
        let active = s.active;
        s.active = false;
        s.stop_requested = true;
        state.teleop_wake.notify_all();
        active
    };
    let joined_teleop = {
        let handle = state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
            true
        } else {
            false
        }
    };
    let _guard = state.pidfd_lock.lock().unwrap();
    let pid = state.child.load(Ordering::SeqCst);
    if pid <= 0 {
        if was_teleop || joined_teleop {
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
    state.stopping.store(true, Ordering::SeqCst);
    #[cfg(target_os = "linux")]
    {
        let fd = state.child_pidfd.load(Ordering::SeqCst);
        if fd >= 0 {
            let rc = unsafe {
                libc::syscall(libc::SYS_pidfd_send_signal, fd, libc::SIGTERM,
                              std::ptr::null_mut::<libc::siginfo_t>(), 0u32)
            };
            if rc == 0 {
                return (200, serde_json::json!({ "ok": true, "stopping": true, "pid": pid }));
            }
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::ESRCH) {
                // The pidfd pins identity: ESRCH means OUR child already exited,
                // not that the pid was reused. There is nothing to signal.
                state.stopping.store(false, Ordering::SeqCst);
                return (200, serde_json::json!({
                    "ok": true, "stopping": false, "note": "the player already exited",
                }));
            }
            // Any other error falls through to the pid fallback below.
        }
    }
    // Fallback (non-Linux, or a kernel without pidfd): kill(pid) carries the
    // legacy PID-reuse window; the pidfd path above is the race-free one.
    let signal = unsafe { libc::kill(pid, libc::SIGTERM) };
    if signal != 0 {
        let error = io::Error::last_os_error();
        state.stopping.store(false, Ordering::SeqCst);
        return (500, serde_json::json!({
            "ok": false,
            "error": format!("cannot signal {pid}: {error}"),
        }));
    }
    (200, serde_json::json!({ "ok": true, "stopping": true, "pid": pid }))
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
    check_against_models(&trajectory, &models)?;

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
    .with_runtime_safety(args.can_watchdog_ms, args.tx_pace_us);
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

    if let Some(path) = &args.log {
        if log_has_evidence(&logged, &notes) {
            if let Err(error) = write_log(path, &trajectory, &args, &kp_map, &kd_map, &logged,
                                          &notes) {
                println!("  warning: cannot write the log: {error}");
            }
        }
    }

    let shutdown = arm.shut_down(args.stay_enabled, args.track);
    if let Err(error) = &shutdown {
        println!("  warning: cleanup did not finish: {error}");
    }
    println!("Disconnected.");

    // A failed cleanup owns the exit status when playback itself succeeded:
    // systemd/scripting must not see success with torque possibly still on.
    outcome.and_then(|code| shutdown.map(|_| code))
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
        /// Refuse torque-disable frames: a bus that cannot drop torque.
        disable_fails: RefCell<bool>,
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
                }
                COMM_DISABLE => {
                    self.disabled_ids.borrow_mut().push(device);
                    if *self.disable_fails.borrow() {
                        bail!("the bus refused the disable frame");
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
                    self.frames.borrow_mut().push(MockFrame {
                        device,
                        position,
                        torque,
                        velocity,
                    });
                    self.positions.borrow_mut().insert(device, position);
                    let fault_trigger = *self.fault_after.borrow();
                    if let Some((fault_id, at)) = fault_trigger {
                        if self.frames.borrow().len() >= at {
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

        fn poll_available_tolerant(
            &self,
            ids: &[u8],
            _models: &[Model],
        ) -> Result<Vec<Option<State>>> {
            // The ramp skips the queued fault frame; consume it so the
            // following ticks see a clean queue.
            *self.queued_fault.borrow_mut() = None;
            Ok(ids.iter().map(|id| Some(self.state(*id))).collect())
        }

        fn start_reader(&mut self, _ids: &[u8], _models: &[Model]) -> Result<bool> {
            Ok(self.reader_mode)
        }

        fn reader_fault(&self) -> Option<String> {
            self.latched_fault.borrow().clone()
        }

        fn clear_reader_fault(&self) {
            *self.latched_fault.borrow_mut() = None;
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
        assert!(!arm.is_enabled(), "the enabled flag clears even when the bus refuses");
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

        arm.move_leg(&[0.2, 0.4], 1.0, "test", false, false, false).unwrap();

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
    fn shutdown_ramp_home_survives_a_latched_fault() {
        // With the reader's fault latched, command() refuses to send. The
        // shutdown ramp is the documented exception: it clears the latch,
        // returns to the start pose, and only then drops torque.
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
            "the interlock still refuses playback commands after a fault"
        );

        arm.shut_down(false, false).unwrap();

        assert!((arm.last[0] - 0.0).abs() < 1e-3, "joint 1 ramped home");
        assert!((arm.last[1] - 0.1).abs() < 1e-3, "joint 2 ramped home");
        assert!(!arm.is_enabled());
        assert!(arm.bus.enabled.borrow().is_empty(), "torque dropped after the ramp");
    }

    #[test]
    fn shutdown_ramp_tolerates_queued_fault_frames() {
        // The synchronous bus path (the bench's mode): a faulted motor keeps
        // emitting fault frames, and the strict poll bails on each one. The
        // return ramp must skip them instead of stranding the arm at the abort
        // pose.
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
        // The fault arrives during playback, not bring-up: a fault frame in
        // the queue at bring-up is a different case (bring_up must disable).
        *arm.bus.queued_fault.borrow_mut() =
            Some("motor id 2 reported a fault frame: 1040000000000000".into());
        arm.command(&[0.3, 0.4], None, None, false).unwrap();
        assert!(
            arm.bus.poll_available(&arm.ids, &arm.models).is_err(),
            "the strict poll still aborts on a fault frame"
        );
        // Re-queue the fault for the ramp itself.
        *arm.bus.queued_fault.borrow_mut() =
            Some("motor id 2 reported a fault frame: 1040000000000000".into());

        arm.shut_down(false, false).unwrap();

        assert!((arm.last[0] - 0.0).abs() < 1e-3, "joint 1 ramped home");
        assert!((arm.last[1] - 0.1).abs() < 1e-3, "joint 2 ramped home");
        assert!(!arm.is_enabled());
        assert!(arm.bus.enabled.borrow().is_empty(), "torque dropped after the ramp");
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
            playing: Arc::new(AtomicBool::new(false)),
            stopping: AtomicBool::new(false),
            child: AtomicI32::new(0),
            child_pidfd: AtomicI32::new(-1),
            pidfd_lock: Mutex::new(()),
            teleop: Arc::new(Mutex::new(TeleopSlot::default())),
            teleop_wake: Arc::new(Condvar::new()),
            teleop_thread: Mutex::new(None),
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
        state.playing.store(true, Ordering::SeqCst);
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
        let err = check_against_models(&traj, &models).unwrap_err().to_string();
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
        let err_v = check_against_models(&traj_v, &models).unwrap_err().to_string();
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

        // Single-writer bus safety: GET /pose must return 409 while playing=true and teleop is not active.
        let busy_state = serve_state(true, "sec");
        busy_state.playing.store(true, Ordering::SeqCst);
        let (st_busy_pose, _) = route(&busy_state, &http_request("GET", "/pose", Some("sec"), ""));
        assert_eq!(st_busy_pose, 409);

        // Oversized unterminated request line must fail cleanly without reading past MAX_HEADER_BYTES.
        let huge = vec![b'A'; MAX_HEADER_BYTES + 128];
        let mut reader = BufReader::new(std::io::Cursor::new(huge));
        assert!(read_request(&mut reader, MAX_BODY_BYTES).is_err());
    }
}
