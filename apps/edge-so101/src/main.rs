//! so101-edge - SO-101 edge player and HTTP service backed by `hebbian-so101`.
//!
//! Speaks the same HTTP wire contract as `rebot-edge` (`GET /health`, `GET /pose`,
//! `POST /play`, `POST /stop`) so the host planner (`planner_server.py`) can coordinate
//! a B601-RS and an SO-101 as heterogeneous peers in one unified stack.
//!
//! Safety model:
//! * dry run (`--check`) is the default; nothing moves without `--execute` / `--allow-execute`
//! * trajectory limits and per-waypoint steps are re-checked before enabling torque
//! * `hebbian-so101` preflight verifies calibration, position mode, gains, voltage, and alarms
//! * closing gripper stalls are latched (contact outcome) instead of tripping a fatal fault
//! * `POST /stop` halts playback promptly and releases torque cleanly (or holds if `--stay-enabled`)

mod calibrate;
mod http;
mod mock_bus;
mod trajectory;

use std::collections::BTreeMap;
use std::io::BufReader;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail, ensure};
use hebbian_so101::calibration::load_calibration_path;
use hebbian_so101::config::{
    FeetechConfig, FeetechGripper, FeetechMotor, Gains, MotorCalibration,
};
use hebbian_so101::driver::{SerialBus, ServoBus, Servos};
use hebbian_so101::servo_registers::{RETURN_DELAY_TIME, position_gains};
use hebbian_so101::settings::{FeetechSettings, Sign};
use hebbian_so101::setup::So101Joint;

use crate::http::{
    HEADER_READ_TIMEOUT, MAX_BODY_BYTES, Request, RequestHead, constant_time_eq,
    read_request_body, read_request_head_from_stream, write_json_response,
};
use crate::mock_bus::MockServoBus;
use crate::trajectory::{
    MAX_JOINT_STEP_RAD, MAX_PLAY_VEL_RAD_S, Trajectory, load_trajectory, parse_trajectory,
    validate_trajectory_speed,
};

const DEFAULT_PORT: &str = "/dev/so101-arm";
const DEFAULT_LISTEN: &str = "0.0.0.0:8082";
const DEFAULT_GRIPPER_FORCE: f64 = 0.15;
const DEFAULT_MIN_VOLTAGE_V: f64 = 4.5;
const DEFAULT_MAX_VOLTAGE_V: f64 = 6.5;

fn parse_voltage_preset(raw: &str) -> anyhow::Result<(f64, f64)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "5v" | "5" => Ok((4.5, 6.5)),
        "7.4v" | "7.4" => Ok((6.0, 8.5)),
        "12v" | "12" => Ok((10.0, 13.0)),
        other => bail!("unknown --voltage preset '{other}' (expected 5v, 7.4v, or 12v)"),
    }
}
const GRIPPER_STALL_ERROR_RAD: f64 = 0.08;
const GRIPPER_STALL_MIN_S: f64 = 0.15;
const GRIPPER_STALL_MAX_S: f64 = 10.0;
const GRIPPER_STALL_PROGRESS_RAD: f64 = 0.025;
const MAX_START_AHEAD_MS: u64 = 30_000;
const MAX_START_STALE_MS: u64 = 5_000;
/// Maximum allowed discrepancy (rad) between measured joint angle and waypoint 0 before motion.
const MAX_START_POSE_ERR_RAD: f64 = 0.35;
const MIN_PLAY_SPEED: f64 = 0.1;
const MAX_PLAY_SPEED_HW: f64 = 2.0;
const MAX_PLAY_SPEED_MOCK: f64 = 5.0;
const MAX_SMALL_BODY_BYTES: usize = 64 * 1024;
const MAX_STOP_BODY_BYTES: usize = 4 * 1024;

/// Async-signal-safe termination flag set by `SIGINT` / `SIGTERM` handlers.
static SHUTDOWN_SIGNALED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_termination_signal(_sig: std::ffi::c_int) {
    SHUTDOWN_SIGNALED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() -> anyhow::Result<()> {
    unsafe extern "C" {
        fn signal(signum: std::ffi::c_int, handler: extern "C" fn(std::ffi::c_int)) -> usize;
    }
    const SIGINT: std::ffi::c_int = 2;
    const SIGTERM: std::ffi::c_int = 15;
    const SIG_ERR: usize = usize::MAX;
    for (sig, name) in [(SIGINT, "SIGINT"), (SIGTERM, "SIGTERM")] {
        let prev = unsafe { signal(sig, handle_termination_signal) };
        if prev == SIG_ERR {
            bail!("failed to install {name} signal handler");
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn install_signal_handlers() -> anyhow::Result<()> {
    Ok(())
}

/// Motion-progress-aware closing-stall latch for the SO-101 gripper (motor 6).
/// Resets the stall dwell timer while the jaw is still actively closing so slow
/// moves never false-latch mid-open; releases once commanded open past `latched + 0.04`.
#[derive(Debug, Default)]
struct GripperStallTracker {
    anchor: Option<(Instant, f64)>,
    stalled_ticks: u32,
    latched_angle: Option<f64>,
}

impl GripperStallTracker {
    fn effective_command(&mut self, raw_grip: f64) -> f64 {
        if let Some(latched) = self.latched_angle
            && raw_grip > latched + 0.04
        {
            self.latched_angle = None;
            self.anchor = None;
            self.stalled_ticks = 0;
        }
        self.latched_angle.unwrap_or(raw_grip)
    }

    fn observe_feedback(
        &mut self,
        raw_grip: f64,
        meas_g: f64,
        stall_s: f64,
        now: Instant,
        fast_test_mode: bool,
    ) -> Option<f64> {
        if !stall_s.is_finite() || stall_s <= 0.0 || self.latched_angle.is_some() {
            return None;
        }
        if meas_g - raw_grip > GRIPPER_STALL_ERROR_RAD {
            match self.anchor {
                None => {
                    self.anchor = Some((now, meas_g));
                    self.stalled_ticks = 1;
                }
                Some((since, anchor_g)) => {
                    if meas_g < anchor_g - GRIPPER_STALL_PROGRESS_RAD {
                        // Jaw is still actively closing — reset stall timer.
                        self.anchor = Some((now, meas_g));
                        self.stalled_ticks = 1;
                    } else {
                        self.stalled_ticks = self.stalled_ticks.saturating_add(1);
                        let dwell = Duration::try_from_secs_f64(
                            stall_s.clamp(GRIPPER_STALL_MIN_S, GRIPPER_STALL_MAX_S),
                        )
                        .unwrap_or(Duration::from_millis(250));
                        if (fast_test_mode && self.stalled_ticks >= 2)
                            || now.saturating_duration_since(since) >= dwell
                        {
                            self.latched_angle = Some(meas_g);
                            return Some(meas_g);
                        }
                    }
                }
            }
        } else {
            self.anchor = None;
            self.stalled_ticks = 0;
        }
        None
    }
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn validate_start_at_ms(raw: &str) -> Result<u64, (u16, String)> {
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

#[derive(Debug, Clone)]
struct HardwareArgs {
    port: String,
    calibration: Option<PathBuf>,
    mock: bool,
    gripper_force: f64,
    stay_enabled: bool,
    gripper_stall_s: f64,
    min_voltage: f64,
    max_voltage: f64,
}

impl Default for HardwareArgs {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT.to_owned(),
            calibration: None,
            mock: false,
            gripper_force: DEFAULT_GRIPPER_FORCE,
            stay_enabled: false,
            gripper_stall_s: 0.25,
            min_voltage: DEFAULT_MIN_VOLTAGE_V,
            max_voltage: DEFAULT_MAX_VOLTAGE_V,
        }
    }
}

#[derive(Debug, Clone)]
struct ServeArgs {
    listen: String,
    token: String,
    allow_execute: bool,
    allow_no_token: bool,
    hw: HardwareArgs,
}

fn default_feetech_settings(port: &str, min_voltage: f64, max_voltage: f64) -> FeetechSettings {
    let mut ports = BTreeMap::new();
    ports.insert("arm".to_owned(), port.to_owned());
    let mut calibration_ids = BTreeMap::new();
    calibration_ids.insert("arm".to_owned(), "arm".to_owned());
    FeetechSettings {
        ports,
        calibration_ids,
        motor_ids: vec![1, 2, 3, 4, 5],
        passive_motor_ids: vec![],
        gripper_motor_id: Some(6),
        gripper_sign: Sign::Positive,
        gripper_offset_radians: 0.0,
        max_temperature_celsius: 65.0,
        min_voltage_volts: min_voltage,
        max_voltage_volts: max_voltage,
        joint_signs: vec![Sign::Positive; 5],
        joint_offsets_radians: vec![0.0; 5],
    }
}

/// Compute the gripper `offset_radians` that anchors calibrated `range_min` (physically closed)
/// at `0.0 rad`, matching the SO-101 URDF / `so101_ik` / Web Serial leader convention
/// (`closed = 0.0 rad`, `open = 1.5..1.745 rad`) regardless of whether calibration centered the
/// gripper midpoint (`range_min ~ 1361`) or the closed stop (`range_min ~ 2047`) at 2047 ticks.
fn gripper_offset_from_calibration(cal: &MotorCalibration) -> f64 {
    const ENCODER_MIDPOINT: f64 = 2047.0;
    const STS3215_STEPS: f64 = 4096.0;
    -((cal.range_min as f64) - ENCODER_MIDPOINT) * std::f64::consts::TAU / STS3215_STEPS
}

fn validate_hardware_args(hw: &HardwareArgs) -> anyhow::Result<()> {
    if !hw.min_voltage.is_finite()
        || !hw.max_voltage.is_finite()
        || hw.min_voltage <= 0.0
        || hw.min_voltage >= hw.max_voltage
    {
        bail!(
            "invalid voltage limits: min_voltage ({}) must be finite, > 0, and < max_voltage ({})",
            hw.min_voltage,
            hw.max_voltage
        );
    }
    if !hw.gripper_stall_s.is_finite() || !(0.0..=GRIPPER_STALL_MAX_S).contains(&hw.gripper_stall_s)
    {
        bail!(
            "invalid --gripper-stall ({}): must be finite in [0.0, {GRIPPER_STALL_MAX_S:.1}] s",
            hw.gripper_stall_s
        );
    }
    if !hw.gripper_force.is_finite() || !(0.05..=1.0).contains(&hw.gripper_force) {
        bail!(
            "invalid --gripper-force ({}): must be finite in [0.05, 1.0]",
            hw.gripper_force
        );
    }
    Ok(())
}

/// Build a validated `FeetechConfig` either from a real LeRobot calibration JSON
/// or from a neutral zero-centered mock calibration for offline validation.
fn build_feetech_config(hw: &HardwareArgs) -> anyhow::Result<FeetechConfig> {
    validate_hardware_args(hw)?;
    let settings = default_feetech_settings(&hw.port, hw.min_voltage, hw.max_voltage);
    let sign_i32 = |s: Sign| -> i32 {
        match s {
            Sign::Positive => 1,
            Sign::Negative => -1,
        }
    };
    let make_motor = |joint: So101Joint, id: u8, sign: i32, cal: MotorCalibration| -> FeetechMotor {
        let g = position_gains(joint);
        FeetechMotor {
            id,
            sign,
            offset_radians: 0.0,
            calibration: cal,
            expected_gains: Gains {
                p: i64::from(g.proportional),
                i: i64::from(g.integral),
                d: i64::from(g.derivative),
            },
        }
    };

    let by_id = if let Some(ref cal_path) = hw.calibration {
        let loaded = load_calibration_path(&settings, cal_path)?;
        loaded
            .into_iter()
            .map(|(id, entry)| {
                (
                    id,
                    MotorCalibration {
                        homing_offset: entry.homing_offset,
                        range_min: entry.range_min,
                        range_max: entry.range_max,
                    },
                )
            })
            .collect::<BTreeMap<u8, MotorCalibration>>()
    } else if hw.mock {
        (1u8..=6u8)
            .map(|id| {
                (
                    id,
                    MotorCalibration {
                        homing_offset: 0,
                        range_min: 100,
                        range_max: 3995,
                    },
                )
            })
            .collect()
    } else {
        bail!(
            "real hardware requires --calibration <lerobot-calibration.json> (or pass --mock for offline testing)"
        );
    };

    let joints = So101Joint::ALL[..5]
        .iter()
        .enumerate()
        .map(|(idx, &joint)| {
            let id = (idx + 1) as u8;
            let cal = by_id
                .get(&id)
                .cloned()
                .with_context(|| format!("missing calibration for motor {id}"))?;
            let sign = sign_i32(settings.joint_signs[idx]);
            Ok(make_motor(joint, id, sign, cal))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let gripper_cal = by_id
        .get(&6)
        .cloned()
        .context("missing calibration for gripper motor 6")?;
    let mut gripper_motor = make_motor(
        So101Joint::Gripper,
        6,
        sign_i32(settings.gripper_sign),
        gripper_cal.clone(),
    );
    if hw.calibration.is_some() {
        gripper_motor.offset_radians = gripper_offset_from_calibration(&gripper_cal);
    }
    let gripper = Some(FeetechGripper {
        motor: gripper_motor,
        force_fraction: hw.gripper_force.clamp(0.05, 1.0),
    });

    let cfg = FeetechConfig {
        port: hw.port.clone(),
        joints,
        gripper,
        passive_motor_ids: vec![],
        expected_return_delay_time: Some(i64::from(RETURN_DELAY_TIME)),
        max_temperature_celsius: 65.0,
        min_voltage_volts: hw.min_voltage,
        max_voltage_volts: hw.max_voltage,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// RAII guard that guarantees `servos.release()` is attempted on every exit path,
/// including partial `servos.enable()` failures, early `?` returns, and panics/unwinds.
/// Always arm BEFORE calling `servos.enable()`.
struct TorqueGuard<'a, B: ServoBus> {
    servos: &'a mut Servos<B>,
    armed: bool,
    error_sink: Option<Arc<Mutex<Option<String>>>>,
}

impl<'a, B: ServoBus> TorqueGuard<'a, B> {
    fn new_armed(
        servos: &'a mut Servos<B>,
        error_sink: Option<Arc<Mutex<Option<String>>>>,
    ) -> Self {
        Self {
            servos,
            armed: true,
            error_sink,
        }
    }

    fn servos(&mut self) -> &mut Servos<B> {
        self.servos
    }

    /// Disarm ONLY after verified clean completion under `--stay-enabled`.
    fn disarm_stay_enabled(&mut self) {
        self.armed = false;
    }

    /// Explicitly release torque, disarming the drop guard and propagating any error.
    fn release_now(mut self) -> anyhow::Result<()> {
        self.armed = false;
        let res = self.servos.release();
        if let Err(ref err) = res {
            let msg = format!("{err:#}");
            eprintln!("CRITICAL: SO-101 torque release FAILED: {msg}");
            if let Some(ref sink) = self.error_sink {
                *sink.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
            }
        }
        res.context("SO-101 torque release failed")
    }
}

impl<B: ServoBus> Drop for TorqueGuard<'_, B> {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            if let Err(err) = self.servos.release() {
                let msg = format!("{err:#}");
                eprintln!("CRITICAL: SO-101 TorqueGuard Drop release FAILED: {msg}");
                if let Some(ref sink) = self.error_sink {
                    *sink.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct PlayOutcome {
    executed: bool,
    stopped: bool,
    torque_released: bool,
    torque_release_error: Option<String>,
    output: String,
    telemetry: serde_json::Value,
    abort_reason: Option<String>,
}

fn dump_pose_from_servos<B: ServoBus>(servos: &mut Servos<B>) -> anyhow::Result<serde_json::Value> {
    let fb = servos.read_feedback()?;
    let mut ids = vec![1u8, 2, 3, 4, 5];
    let mut q = fb.positions.clone();
    if let Some(grip) = fb.gripper_angle {
        ids.push(6);
        q.push(grip);
    }
    Ok(serde_json::json!({
        "ok": true,
        "arm_kind": "so101",
        "ids": ids,
        "q": q,
        "v": fb.velocities,
        "load_pct": fb.efforts,
        "temp_c": fb.temperatures_celsius,
        "voltage_v": fb.voltages_volts,
        "fault": fb.fault,
    }))
}

fn validate_play_speed(speed_scale: f64, mock: bool) -> anyhow::Result<f64> {
    let max_speed = if mock {
        MAX_PLAY_SPEED_MOCK
    } else {
        MAX_PLAY_SPEED_HW
    };
    ensure!(
        speed_scale.is_finite() && speed_scale >= MIN_PLAY_SPEED,
        "invalid playback speed {speed_scale} (must be finite in [{MIN_PLAY_SPEED}, {max_speed}])"
    );
    if !mock && speed_scale > MAX_PLAY_SPEED_HW {
        bail!("speed above {MAX_PLAY_SPEED_HW:.1} is only permitted in --mock mode");
    }
    ensure!(
        speed_scale <= max_speed,
        "invalid playback speed {speed_scale} (must be finite in [{MIN_PLAY_SPEED}, {max_speed}])"
    );
    Ok(speed_scale)
}

fn clamp_play_step(q_prev: &[f64], q_target: &[f64], max_delta: f64) -> anyhow::Result<Vec<f64>> {
    ensure!(
        q_prev.len() == q_target.len(),
        "slew clamp length mismatch ({} vs {})",
        q_prev.len(),
        q_target.len()
    );
    ensure!(
        max_delta.is_finite() && max_delta >= 0.0,
        "non-finite max_delta {max_delta}"
    );
    let mut out = Vec::with_capacity(q_target.len());
    for (j, (&prev, &target)) in q_prev.iter().zip(q_target).enumerate() {
        ensure!(
            prev.is_finite() && target.is_finite(),
            "non-finite joint {j} value during playback slew clamp"
        );
        let delta = (target - prev).clamp(-max_delta, max_delta);
        out.push(prev + delta);
    }
    Ok(out)
}

fn play_trajectory_on_servos<B: ServoBus>(
    servos: &mut Servos<B>,
    traj: &Trajectory,
    hw: &HardwareArgs,
    stop_flag: &AtomicBool,
    speed_scale: f64,
    pace_realtime: bool,
    start_at_ms: Option<u64>,
) -> anyhow::Result<PlayOutcome> {
    play_trajectory_on_servos_inner(
        servos,
        traj,
        hw,
        stop_flag,
        speed_scale,
        pace_realtime,
        start_at_ms,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn play_trajectory_on_servos_inner<B: ServoBus>(
    servos: &mut Servos<B>,
    traj: &Trajectory,
    hw: &HardwareArgs,
    stop_flag: &AtomicBool,
    speed_scale: f64,
    pace_realtime: bool,
    start_at_ms: Option<u64>,
    release_error_sink: Option<Arc<Mutex<Option<String>>>>,
    before_enable_hook: Option<&dyn Fn() -> bool>,
) -> anyhow::Result<PlayOutcome> {
    validate_hardware_args(hw)?;
    let speed = validate_play_speed(speed_scale, hw.mock)?;
    validate_trajectory_speed(traj, speed)?;
    let has_gripper = traj.ids.len() == 6;

    servos.preflight().context("SO-101 preflight failed")?;

    // P1-2: Convert `start_at_ms` into a monotonic `Instant` deadline and wait BEFORE
    // energizing torque so NTP clock steps cannot hang playback and E-Stop aborts with torque off.
    let mut stopped = stop_flag.load(Ordering::SeqCst);
    let wait_started = Instant::now();
    if !stopped && let Some(target_ms) = start_at_ms {
        let now_ms = unix_now_ms();
        if target_ms > now_ms {
            let wait_ms = target_ms
                .saturating_sub(now_ms)
                .saturating_add(1)
                .min(MAX_START_AHEAD_MS);
            let deadline = Instant::now() + Duration::from_millis(wait_ms);
            while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
                if stop_flag.load(Ordering::SeqCst) {
                    stopped = true;
                    break;
                }
                thread::sleep(rem.min(Duration::from_millis(2)));
            }
        }
    }
    let start_wait_ms = wait_started.elapsed().as_millis() as u64;

    if stopped || stop_flag.load(Ordering::SeqCst) {
        let mut torque_released = !hw.stay_enabled;
        let mut torque_release_error: Option<String> = None;
        if hw.stay_enabled {
            match TorqueGuard::new_armed(servos, release_error_sink.clone()).release_now() {
                Ok(()) => torque_released = true,
                Err(err) => {
                    torque_released = false;
                    torque_release_error = Some(format!("{err:#}"));
                }
            }
        }
        let started_at_ms = unix_now_ms();
        let telemetry = serde_json::json!({
            "version": 1,
            "arm_kind": "so101",
            "ids": traj.ids,
            "hz": traj.hz,
            "ticks": 0,
            "elapsed_s": 0.0,
            "started_at_ms": started_at_ms,
            "start_wait_ms": start_wait_ms,
            "max_error_rad": 0.0,
            "abort": torque_release_error.as_ref().map(|r| serde_json::json!({ "reason": r })),
            "stopped": true,
            "torque_released": torque_released,
            "gripper_contacts": [],
            "samples": [],
        });
        return Ok(PlayOutcome {
            executed: false,
            stopped: true,
            torque_released,
            abort_reason: torque_release_error.clone(),
            torque_release_error,
            output: "so101-edge stopped before enabling torque".to_owned(),
            telemetry,
        });
    }

    // P0-4: Read measured pose BEFORE enabling torque / commanding waypoint 0 and abort
    // (releasing torque) if the arm is farther than MAX_START_POSE_ERR_RAD from waypoints[0].
    let initial_fb = servos
        .read_feedback()
        .context("SO-101 initial feedback failed before playback")?;
    let mut q_meas_init = Vec::with_capacity(traj.ids.len());
    ensure!(
        initial_fb.positions.len() >= 5,
        "SO-101 initial feedback returned {} arm positions (expected 5)",
        initial_fb.positions.len()
    );
    q_meas_init.extend_from_slice(&initial_fb.positions[..5]);
    if has_gripper {
        let g = initial_fb
            .gripper_angle
            .context("SO-101 initial feedback missing gripper angle for 6-DOF trajectory")?;
        q_meas_init.push(g);
    }

    let mut pre_enable_abort: Option<String> = initial_fb
        .fault
        .clone()
        .map(|f| format!("servo fault before playback start: {f}"));
    if pre_enable_abort.is_none() {
        let wp0 = &traj.raw.waypoints[0];
        for (j, (&target, &meas)) in wp0.q.iter().zip(&q_meas_init).enumerate() {
            let err = (target - meas).abs();
            if !err.is_finite() || err > MAX_START_POSE_ERR_RAD {
                pre_enable_abort = Some(format!(
                    "start pose mismatch on motor {}: waypoint[0]={target:.3} rad vs measured={meas:.3} rad (|err|={err:.3} > {MAX_START_POSE_ERR_RAD:.2} rad)",
                    traj.ids[j]
                ));
                break;
            }
        }
    }

    if let Some(mut reason) = pre_enable_abort {
        let mut torque_released = true;
        let mut torque_release_error: Option<String> = None;
        if let Err(rel_err) =
            TorqueGuard::new_armed(servos, release_error_sink.clone()).release_now()
        {
            torque_released = false;
            let rel_msg = format!("{rel_err:#}");
            reason = format!("{reason}; AND torque release FAILED: {rel_msg}");
            torque_release_error = Some(rel_msg);
        }
        let started_at_ms = unix_now_ms();
        let telemetry = serde_json::json!({
            "version": 1,
            "arm_kind": "so101",
            "ids": traj.ids,
            "hz": traj.hz,
            "ticks": 0,
            "elapsed_s": 0.0,
            "started_at_ms": started_at_ms,
            "start_wait_ms": start_wait_ms,
            "max_error_rad": 0.0,
            "abort": { "reason": reason },
            "stopped": false,
            "torque_released": torque_released,
            "gripper_contacts": [],
            "samples": [],
        });
        return Ok(PlayOutcome {
            executed: false,
            stopped: false,
            torque_released,
            torque_release_error,
            output: format!("aborted before start: {reason}"),
            telemetry,
            abort_reason: Some(reason),
        });
    }

    // P0-1 / P0-3: Check stop immediately BEFORE enabling torque (and atomically advance
    // session lifecycle Starting -> Active if a hook is provided).
    let hook_ok = before_enable_hook.map(|f| f()).unwrap_or(true);
    if !hook_ok || stop_flag.load(Ordering::SeqCst) {
        let mut torque_released = !hw.stay_enabled;
        let mut torque_release_error: Option<String> = None;
        if hw.stay_enabled {
            match TorqueGuard::new_armed(servos, release_error_sink.clone()).release_now() {
                Ok(()) => torque_released = true,
                Err(err) => {
                    torque_released = false;
                    torque_release_error = Some(format!("{err:#}"));
                }
            }
        }
        let started_at_ms = unix_now_ms();
        let telemetry = serde_json::json!({
            "version": 1,
            "arm_kind": "so101",
            "ids": traj.ids,
            "hz": traj.hz,
            "ticks": 0,
            "elapsed_s": 0.0,
            "started_at_ms": started_at_ms,
            "start_wait_ms": start_wait_ms,
            "max_error_rad": 0.0,
            "abort": torque_release_error.as_ref().map(|r| serde_json::json!({ "reason": r })),
            "stopped": true,
            "torque_released": torque_released,
            "gripper_contacts": [],
            "samples": [],
        });
        return Ok(PlayOutcome {
            executed: false,
            stopped: true,
            torque_released,
            abort_reason: torque_release_error.clone(),
            torque_release_error,
            output: "so101-edge stopped immediately before enabling torque".to_owned(),
            telemetry,
        });
    }

    // P0-6 / P0-7: Arm TorqueGuard BEFORE servos.enable() so partial enable failures
    // (or panics/unwinds) always release torque on every motor.
    let mut torque_guard = TorqueGuard::new_armed(servos, release_error_sink);
    if let Err(enable_err) = torque_guard.servos().enable().context("SO-101 enable failed") {
        return match torque_guard.release_now() {
            Ok(()) => Err(enable_err),
            Err(rel_err) => Err(anyhow::anyhow!(
                "{enable_err:#}; AND torque release after partial enable FAILED: {rel_err:#}"
            )),
        };
    }

    let started_at_ms = unix_now_ms();
    let started = Instant::now();
    let t0 = traj.raw.waypoints[0].t;
    let mut abort_reason: Option<String> = None;
    let mut samples: Vec<serde_json::Value> = Vec::new();
    let mut gripper_contacts: Vec<serde_json::Value> = Vec::new();
    let mut gripper_stall = GripperStallTracker::default();
    let mut prev_gripper_cmd: Option<f64> = None;
    let mut q_cmd_prev = q_meas_init;
    let mut follow_err_ticks = [0u32; 6];
    let mut max_err_rad: f64 = 0.0;
    let mut ticks: usize = 0;
    let mut prev_cmd_at: Option<Instant> = None;

    let sample_stride = (traj.raw.waypoints.len() / 120).max(1);

    for (idx, wp) in traj.raw.waypoints.iter().enumerate() {
        if stop_flag.load(Ordering::SeqCst) {
            stopped = true;
            break;
        }
        let eff_dt = if idx == 0 {
            0.0
        } else {
            ((wp.t - traj.raw.waypoints[idx - 1].t) / speed).max(1e-6)
        };
        if pace_realtime && idx > 0 {
            let target_elapsed = Duration::try_from_secs_f64(((wp.t - t0) / speed).max(0.0))
                .with_context(|| format!("invalid target duration at waypoint {idx}"))?;
            let step_dur = Duration::try_from_secs_f64(eff_dt)
                .with_context(|| format!("invalid step duration at waypoint {idx}"))?;
            let wall_deadline = started + target_elapsed;
            // Prevent catch-up velocity surges after serial retries or OS scheduling stalls
            // by enforcing a minimum per-step spacing >= eff_dt from the previous command.
            let deadline = match prev_cmd_at {
                Some(prev) => wall_deadline.max(prev + step_dur),
                None => wall_deadline,
            };
            while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
                if stop_flag.load(Ordering::SeqCst) {
                    stopped = true;
                    break;
                }
                thread::sleep(rem.min(Duration::from_millis(5)));
            }
            if stopped {
                break;
            }
        }

        // P0-4: Per-tick slew-rate clamp before commanding servos.
        let max_delta = if idx == 0 {
            MAX_START_POSE_ERR_RAD
        } else {
            (MAX_PLAY_VEL_RAD_S * eff_dt + 1e-6).min(MAX_JOINT_STEP_RAD)
        };
        let cmd_q = match clamp_play_step(&q_cmd_prev, &wp.q, max_delta) {
            Ok(q) => q,
            Err(err) => {
                abort_reason = Some(format!("invalid command at waypoint {idx}: {err:#}"));
                break;
            }
        };
        q_cmd_prev = cmd_q.clone();

        prev_cmd_at = Some(Instant::now());
        if let Err(err) = torque_guard.servos().command(&cmd_q[..5]) {
            abort_reason = Some(format!("command failed at waypoint {idx}: {err:#}"));
            break;
        }

        let mut effective_grip_cmd: Option<f64> = None;
        if has_gripper {
            let raw_grip = cmd_q[5];
            // Release latch once trajectory commands opening again (increasing angle).
            let effective_grip = gripper_stall.effective_command(raw_grip);
            if let Err(err) = torque_guard.servos().command_gripper(effective_grip) {
                abort_reason = Some(format!("gripper command failed at waypoint {idx}: {err:#}"));
                break;
            }
            prev_gripper_cmd = Some(raw_grip);
            effective_grip_cmd = Some(effective_grip);
        }

        let fb = match torque_guard.servos().read_feedback() {
            Ok(fb) => fb,
            Err(err) => {
                abort_reason = Some(format!("feedback failed at waypoint {idx}: {err:#}"));
                break;
            }
        };
        if let Some(ref fault) = fb.fault {
            let mut q_meas = fb.positions.clone();
            if let Some(g) = fb.gripper_angle {
                q_meas.push(g);
            }
            samples.push(serde_json::json!({
                "t": wp.t,
                "q_cmd": cmd_q,
                "q_meas": q_meas,
                "load_pct": fb.efforts,
                "voltage_v": fb.voltages_volts,
                "temp_c": fb.temperatures_celsius,
                "fault": fault,
            }));
            abort_reason = Some(format!("servo fault at waypoint {idx}: {fault}"));
            break;
        }

        // Closing-stall contact latch for motor 6 (closing decreases gripper angle toward 0).
        if has_gripper
            && let (Some(cmd_g), Some(meas_g)) = (prev_gripper_cmd, fb.gripper_angle)
            && let Some(latched_g) = gripper_stall.observe_feedback(
                cmd_g,
                meas_g,
                hw.gripper_stall_s,
                Instant::now(),
                !pace_realtime,
            )
        {
            gripper_contacts.push(serde_json::json!({
                "waypoint": idx,
                "t": wp.t,
                "cmd_rad": cmd_g,
                "meas_rad": latched_g,
                "outcome": "stopped_short",
            }));
        }

        // P0-4: Track arm following error and abort on persistent tracking loss.
        let mut follow_fault: Option<String> = None;
        for (i, (&cmd, &meas)) in cmd_q[..5].iter().zip(&fb.positions).enumerate() {
            let err = (cmd - meas).abs();
            max_err_rad = max_err_rad.max(err);
            if err > TELEOP_MAX_FOLLOW_ERR_RAD {
                follow_err_ticks[i] = follow_err_ticks[i].saturating_add(1);
                if follow_err_ticks[i] >= TELEOP_FOLLOW_ERR_TICKS {
                    follow_fault = Some(format!(
                        "joint {} following error {err:.3} rad exceeded {TELEOP_MAX_FOLLOW_ERR_RAD:.2} rad for {} ticks at waypoint {idx}",
                        i + 1,
                        follow_err_ticks[i]
                    ));
                    break;
                }
            } else {
                follow_err_ticks[i] = 0;
            }
        }
        // Check unlatched, non-closing-contact gripper following error (motor 6).
        if follow_fault.is_none()
            && has_gripper
            && gripper_stall.latched_angle.is_none()
            && gripper_stall.anchor.is_none()
            && let (Some(eff_g), Some(meas_g)) = (effective_grip_cmd, fb.gripper_angle)
        {
            let err = (eff_g - meas_g).abs();
            if err > TELEOP_MAX_FOLLOW_ERR_RAD {
                follow_err_ticks[5] = follow_err_ticks[5].saturating_add(1);
                if follow_err_ticks[5] >= TELEOP_FOLLOW_ERR_TICKS {
                    follow_fault = Some(format!(
                        "joint 6 (gripper) following error {err:.3} rad exceeded {TELEOP_MAX_FOLLOW_ERR_RAD:.2} rad for {} ticks at waypoint {idx}",
                        follow_err_ticks[5]
                    ));
                }
            } else {
                follow_err_ticks[5] = 0;
            }
        } else {
            follow_err_ticks[5] = 0;
        }

        if let Some(reason) = follow_fault {
            abort_reason = Some(reason);
            break;
        }

        ticks += 1;
        if idx == 0 || idx + 1 == traj.raw.waypoints.len() || idx % sample_stride == 0 {
            let mut q_meas = fb.positions.clone();
            if let Some(g) = fb.gripper_angle {
                q_meas.push(g);
            }
            samples.push(serde_json::json!({
                "t": wp.t,
                "q_cmd": cmd_q,
                "q_meas": q_meas,
                "load_pct": fb.efforts,
                "voltage_v": fb.voltages_volts,
                "temp_c": fb.temperatures_celsius,
            }));
        }
    }

    // P0-2 / P0-7 / R2-P1: Re-sample stop_flag after the final waypoint's bus I/O so
    // a signal arriving during the last command still forces torque release under `--stay-enabled`.
    if !stopped && stop_flag.load(Ordering::SeqCst) {
        stopped = true;
    }
    // `--stay-enabled` ONLY keeps torque on after a clean, un-stopped,
    // un-aborted completion. Every stop or abort MUST release torque and propagate failure.
    let mut torque_released = false;
    let mut torque_release_error: Option<String> = None;
    if hw.stay_enabled && !stopped && abort_reason.is_none() {
        torque_guard.disarm_stay_enabled();
    } else {
        match torque_guard.release_now() {
            Ok(()) => torque_released = true,
            Err(err) => {
                let msg = format!("{err:#}");
                torque_release_error = Some(msg.clone());
                abort_reason = Some(match abort_reason {
                    Some(prev) => format!("{prev}; AND torque release FAILED: {msg}"),
                    None => format!("torque release FAILED: {msg}"),
                });
            }
        }
    }

    let elapsed_s = started.elapsed().as_secs_f64();
    let telemetry = serde_json::json!({
        "version": 1,
        "arm_kind": "so101",
        "ids": traj.ids,
        "hz": traj.hz,
        "ticks": ticks,
        "elapsed_s": elapsed_s,
        "started_at_ms": started_at_ms,
        "start_wait_ms": start_wait_ms,
        "max_error_rad": max_err_rad,
        "abort": abort_reason.as_ref().map(|r| serde_json::json!({ "reason": r })),
        "stopped": stopped,
        "torque_released": torque_released,
        "gripper_contacts": gripper_contacts,
        "samples": samples,
    });

    if let Some(reason) = abort_reason {
        return Ok(PlayOutcome {
            executed: false,
            stopped,
            torque_released,
            torque_release_error,
            output: format!("aborted after {ticks} ticks ({elapsed_s:.2} s): {reason}"),
            telemetry,
            abort_reason: Some(reason),
        });
    }

    let output = format!(
        "so101-edge played {} waypoints ({} ticks, {:.2} s, max_err {:.4} rad, contacts={})",
        traj.raw.waypoints.len(),
        ticks,
        elapsed_s,
        max_err_rad,
        gripper_contacts.len()
    );
    Ok(PlayOutcome {
        executed: !stopped,
        stopped,
        torque_released,
        torque_release_error,
        output,
        telemetry,
        abort_reason: None,
    })
}

const DEFAULT_TELEOP_HZ: u64 = 50;
const DEFAULT_TELEOP_WATCHDOG_MS: u64 = 250;
const MAX_TELEOP_WATCHDOG_MS: u64 = 500;
const DEFAULT_TELEOP_MAX_STEP_RAD: f64 = 0.08;
const MAX_TELEOP_STEP_RAD: f64 = 0.12;
const MAX_TELEOP_VEL_RAD_S: f64 = 6.0;
const TELEOP_IDLE_ABORT_S: u64 = 10;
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
const SO101_TELEOP_LIMITS: [(f64, f64); 6] = [
    (-1.93, 1.93),
    (-1.76, 1.76),
    (-1.70, 1.70),
    (-1.67, 1.67),
    (-2.76, 2.86),
    (-0.19, 1.76),
];

#[derive(Debug, Clone)]
struct TeleopSlot {
    active: bool,
    stop_requested: bool,
    hz: u64,
    watchdog_ms: u64,
    max_step_rad: f64,
    last_seq: i64,
    last_rx: Instant,
    q_target: [f64; 6],
    q_cmd: [f64; 6],
    q_meas: [f64; 6],
    watchdog_tripped: bool,
    fault: Option<String>,
    #[cfg(test)]
    tick_count: u64,
}

impl Default for TeleopSlot {
    fn default() -> Self {
        Self {
            active: false,
            stop_requested: false,
            hz: DEFAULT_TELEOP_HZ,
            watchdog_ms: DEFAULT_TELEOP_WATCHDOG_MS,
            max_step_rad: DEFAULT_TELEOP_MAX_STEP_RAD,
            last_seq: -1,
            last_rx: Instant::now(),
            q_target: [0.0; 6],
            q_cmd: [0.0; 6],
            q_meas: [0.0; 6],
            watchdog_tripped: false,
            fault: None,
            #[cfg(test)]
            tick_count: 0,
        }
    }
}

fn clamp_teleop_step(q_prev: &[f64; 6], q_target: &[f64; 6], max_step: f64) -> [f64; 6] {
    let limit = max_step.abs().clamp(0.005, MAX_TELEOP_STEP_RAD);
    let mut out = [0.0; 6];
    for i in 0..6 {
        let delta = (q_target[i] - q_prev[i]).clamp(-limit, limit);
        out[i] = q_prev[i] + delta;
    }
    out
}

fn teleop_loop_on_servos<B: ServoBus>(
    servos: &mut Servos<B>,
    hw: &HardwareArgs,
    slot: &Arc<Mutex<TeleopSlot>>,
    stop_flag: &AtomicBool,
    wake: &Arc<Condvar>,
    ready_tx: Option<mpsc::SyncSender<Result<[f64; 6], String>>>,
    release_error_sink: Option<Arc<Mutex<Option<String>>>>,
    before_enable_hook: Option<&dyn Fn() -> bool>,
) -> anyhow::Result<()> {
    validate_hardware_args(hw)?;

    if let Err(err) = servos.preflight().context("SO-101 teleop preflight failed") {
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err(format!("{err:#}")));
        }
        return Err(err);
    }

    // P0-1 / P0-3: Check stop immediately BEFORE enabling torque so a concurrent
    // POST /stop during preflight prevents servos.enable() from ever energizing motors.
    let pre_stopped = stop_flag.load(Ordering::SeqCst)
        || slot.lock().unwrap_or_else(|e| e.into_inner()).stop_requested
        || !before_enable_hook.map(|f| f()).unwrap_or(true);
    if pre_stopped {
        if hw.stay_enabled {
            TorqueGuard::new_armed(servos, release_error_sink).release_now()?;
        }
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err("SO-101 teleop aborted before enable".into()));
        }
        return Ok(());
    }

    // P0-6 / P0-7: Arm TorqueGuard BEFORE servos.enable() so partial enable failures
    // or panics/unwinds always de-energize every motor and report release failures.
    let mut torque_guard = TorqueGuard::new_armed(servos, release_error_sink);
    if let Err(enable_err) = torque_guard
        .servos()
        .enable()
        .context("SO-101 teleop enable failed")
    {
        let final_err = match torque_guard.release_now() {
            Ok(()) => enable_err,
            Err(rel_err) => anyhow::anyhow!(
                "{enable_err:#}; AND torque release after partial enable FAILED: {rel_err:#}"
            ),
        };
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err(format!("{final_err:#}")));
        }
        return Err(final_err);
    }

    let initial_fb = match torque_guard
        .servos()
        .read_feedback()
        .context("SO-101 initial feedback failed")
    {
        Ok(fb) => fb,
        Err(err) => {
            let final_err = match torque_guard.release_now() {
                Ok(()) => err,
                Err(rel_err) => {
                    anyhow::anyhow!("{err:#}; AND torque release FAILED: {rel_err:#}")
                }
            };
            if let Some(tx) = ready_tx {
                let _ = tx.try_send(Err(format!("{final_err:#}")));
            }
            return Err(final_err);
        }
    };
    let mut init_err: Option<anyhow::Error> = initial_fb
        .fault
        .clone()
        .map(|f| anyhow::anyhow!("SO-101 servo fault immediately after enable: {f}"));
    if init_err.is_none() && initial_fb.positions.len() < 5 {
        init_err = Some(anyhow::anyhow!(
            "SO-101 initial teleop feedback returned {} arm positions (expected 5)",
            initial_fb.positions.len()
        ));
    }
    let mut q_seed = [0.0; 6];
    if init_err.is_none() {
        for (i, v) in initial_fb.positions.iter().take(5).enumerate() {
            q_seed[i] = *v;
        }
        if let Some(g) = initial_fb.gripper_angle {
            q_seed[5] = g;
        }
        for (i, &v) in q_seed.iter().enumerate() {
            let (lo, hi) = SO101_TELEOP_LIMITS[i];
            if !v.is_finite() || v < lo || v > hi {
                init_err = Some(anyhow::anyhow!(
                    "SO-101 initial teleop pose motor {} ({v:.4} rad) outside safe teleop limits [{lo:.3}, {hi:.3}]",
                    i + 1
                ));
                break;
            }
        }
    }
    if let Some(err) = init_err {
        let final_err = match torque_guard.release_now() {
            Ok(()) => err,
            Err(rel_err) => {
                anyhow::anyhow!("{err:#}; AND torque release FAILED: {rel_err:#}")
            }
        };
        if let Some(tx) = ready_tx {
            let _ = tx.try_send(Err(format!("{final_err:#}")));
        }
        return Err(final_err);
    }
    let (hz, watchdog_ms, max_step_rad) = {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.stop_requested || stop_flag.load(Ordering::SeqCst) {
            s.active = false;
            drop(s);
            let rel_res = torque_guard.release_now();
            if let Some(tx) = ready_tx {
                let _ = tx.try_send(Err("SO-101 teleop aborted during startup".into()));
            }
            return rel_res;
        }
        s.q_cmd = q_seed;
        s.q_target = q_seed;
        s.q_meas = q_seed;
        s.last_seq = -1;
        s.last_rx = Instant::now();
        s.watchdog_tripped = false;
        s.fault = None;
        s.active = true;
        let hz = s.hz.clamp(10, 100);
        (
            hz,
            s.watchdog_ms.clamp(100, MAX_TELEOP_WATCHDOG_MS),
            effective_teleop_step(s.max_step_rad, hz),
        )
    };
    if let Some(tx) = ready_tx {
        let _ = tx.try_send(Ok(q_seed));
    }

    let period = Duration::try_from_secs_f64(1.0 / hz as f64).unwrap_or(Duration::from_millis(20));
    let idle_abort = Duration::from_millis(watchdog_ms) + Duration::from_secs(TELEOP_IDLE_ABORT_S);
    let mut gripper_stall = GripperStallTracker::default();
    let mut follow_err_ticks = [0u32; 5];

    while !stop_flag.load(Ordering::SeqCst) {
        let tick_start = Instant::now();
        let (q_next, raw_grip) = {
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
            let desired = if expired { s.q_cmd } else { s.q_target };

            // P1-4: Defense-in-depth RT check on q_target/desired finiteness & SO101_TELEOP_LIMITS.
            let mut bad_target: Option<String> = None;
            for i in 0..6 {
                let (lo, hi) = SO101_TELEOP_LIMITS[i];
                if !desired[i].is_finite() || desired[i] < lo || desired[i] > hi {
                    bad_target = Some(format!(
                        "teleop RT loop rejected invalid joint {} target {} (allowed [{lo:.2}, {hi:.2}])",
                        i + 1,
                        desired[i]
                    ));
                    break;
                }
            }
            if let Some(reason) = bad_target {
                s.fault = Some(reason);
                s.active = false;
                break;
            }

            let next = clamp_teleop_step(&s.q_cmd, &desired, max_step_rad);
            if next.iter().enumerate().any(|(i, &v)| {
                let (lo, hi) = SO101_TELEOP_LIMITS[i];
                !v.is_finite() || v < lo || v > hi
            }) {
                s.fault = Some("teleop RT loop computed out-of-bounds command".to_owned());
                s.active = false;
                break;
            }
            s.q_cmd = next;
            #[cfg(test)]
            {
                s.tick_count = s.tick_count.saturating_add(1);
            }
            (next, next[5])
        };

        if let Err(err) = torque_guard.servos().command(&q_next[..5]) {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(format!("teleop command failed: {err:#}"));
            s.active = false;
            break;
        }
        let effective_grip = gripper_stall.effective_command(raw_grip);
        if let Err(err) = torque_guard.servos().command_gripper(effective_grip) {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(format!("teleop gripper command failed: {err:#}"));
            s.active = false;
            break;
        }

        match torque_guard.servos().read_feedback() {
            Ok(fb) => {
                let mut q_meas = [0.0; 6];
                for (i, v) in fb.positions.iter().take(5).enumerate() {
                    q_meas[i] = *v;
                }
                if let Some(g) = fb.gripper_angle {
                    q_meas[5] = g;
                    let _ = gripper_stall.observe_feedback(
                        raw_grip,
                        g,
                        hw.gripper_stall_s,
                        Instant::now(),
                        false,
                    );
                }
                let mut follow_fault: Option<String> = None;
                for i in 0..5 {
                    let err = (q_next[i] - q_meas[i]).abs();
                    if err > TELEOP_MAX_FOLLOW_ERR_RAD {
                        follow_err_ticks[i] = follow_err_ticks[i].saturating_add(1);
                        if follow_err_ticks[i] >= TELEOP_FOLLOW_ERR_TICKS {
                            follow_fault = Some(format!(
                                "joint {} following error {err:.3} rad exceeded {TELEOP_MAX_FOLLOW_ERR_RAD:.2} rad for {} ticks",
                                i + 1,
                                follow_err_ticks[i]
                            ));
                            break;
                        }
                    } else {
                        follow_err_ticks[i] = 0;
                    }
                }
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                s.q_meas = q_meas;
                if let Some(fault) = fb.fault.or(follow_fault) {
                    // P1-4: Clear `s.active` immediately when latching `s.fault` before release.
                    s.fault = Some(fault);
                    s.active = false;
                    break;
                }
            }
            Err(err) => {
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                s.fault = Some(format!("teleop feedback failed: {err:#}"));
                s.active = false;
                break;
            }
        }

        // P1-4: Guard `wait_timeout` in a `while` loop against spurious Condvar wakeups.
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        while s.active && !s.stop_requested && !stop_flag.load(Ordering::SeqCst) {
            let Some(rem) = period.checked_sub(tick_start.elapsed()) else {
                break;
            };
            let (guard, timeout_res) = wake
                .wait_timeout(s, rem)
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
            if timeout_res.timed_out() {
                break;
            }
        }
    }

    // Clear `active` before releasing torque so callers immediately observe inactive state.
    {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        s.active = false;
    }
    // Always release torque on teleop exit (stop/E-Stop, fault, or idle timeout),
    // even when --stay-enabled is configured for agent-mode playback, and propagate failures.
    torque_guard.release_now()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionKind {
    Play,
    Teleop,
    Pose,
    IdleRelease,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionPhase {
    Idle,
    Starting(SessionKind),
    Active(SessionKind),
    Stopping(SessionKind),
}

impl SessionPhase {
    fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Starting(_) => "starting",
            Self::Active(_) => "active",
            Self::Stopping(_) => "stopping",
        }
    }
}

struct SessionLifecycle {
    phase: SessionPhase,
    generation: u64,
    active_stop_flag: Option<Arc<AtomicBool>>,
    stop_requested_gen: Option<u64>,
    torque_may_be_enabled: bool,
    torque_release_failed: Option<String>,
    last_torque_confirmed_off_gen: Option<u64>,
    teleop_thread: Option<thread::JoinHandle<()>>,
    shutting_down: bool,
}

impl Default for SessionLifecycle {
    fn default() -> Self {
        Self {
            phase: SessionPhase::Idle,
            generation: 0,
            active_stop_flag: None,
            stop_requested_gen: None,
            torque_may_be_enabled: false,
            torque_release_failed: None,
            last_torque_confirmed_off_gen: None,
            teleop_thread: None,
            shutting_down: false,
        }
    }
}

struct SessionManager {
    state: Mutex<SessionLifecycle>,
    cv: Condvar,
}

impl SessionManager {
    fn new() -> Self {
        Self {
            state: Mutex::new(SessionLifecycle::default()),
            cv: Condvar::new(),
        }
    }

    fn begin_shutdown(&self) {
        let mut lc = self.state.lock().unwrap_or_else(|e| e.into_inner());
        lc.shutting_down = true;
    }

    fn try_start(
        self: &Arc<Self>,
        kind: SessionKind,
        allow_when_release_failed: bool,
        teleop_slot: Option<Arc<Mutex<TeleopSlot>>>,
    ) -> Result<(SessionGuard, Option<thread::JoinHandle<()>>), (u16, String)> {
        let mut lc = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if lc.shutting_down && kind != SessionKind::IdleRelease {
            return Err((503, "server is shutting down".to_owned()));
        }
        if lc.phase != SessionPhase::Idle {
            let msg = match kind {
                SessionKind::Pose => "arm bus is busy (playback or teleop transition in progress)",
                SessionKind::Play => "a trajectory or teleop session is already active; POST /stop first",
                SessionKind::Teleop => "a trajectory or teleop session is already active; POST /stop first",
                SessionKind::IdleRelease => "session is busy",
            };
            return Err((409, msg.to_owned()));
        }
        if !allow_when_release_failed && let Some(ref err) = lc.torque_release_failed {
            return Err((
                503,
                format!(
                    "torque release previously failed ({err}); POST /stop to verify torque off before starting motion"
                ),
            ));
        }
        lc.generation = lc.generation.wrapping_add(1);
        let session_gen = lc.generation;
        let stop_flag = Arc::new(AtomicBool::new(false));
        lc.phase = match kind {
            SessionKind::Pose | SessionKind::IdleRelease => SessionPhase::Active(kind),
            SessionKind::Play | SessionKind::Teleop => SessionPhase::Starting(kind),
        };
        lc.active_stop_flag = Some(Arc::clone(&stop_flag));
        lc.stop_requested_gen = None;
        let stale_thread = lc.teleop_thread.take();
        Ok((
            SessionGuard {
                manager: Arc::clone(self),
                generation: session_gen,
                kind,
                stop_flag,
                release_error_sink: Arc::new(Mutex::new(None)),
                teleop_slot,
                keep_torque_enabled: false,
                torque_confirmed_released: false,
                explicit_release_error: None,
                finished: false,
            },
            stale_thread,
        ))
    }

    #[cfg(test)]
    fn is_busy(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).phase != SessionPhase::Idle
    }
}

/// RAII session guard ensuring panics or early exits never wedge `SessionLifecycle`
/// and always propagate `TorqueGuard` release errors before waking `POST /stop` waiters.
struct SessionGuard {
    manager: Arc<SessionManager>,
    generation: u64,
    kind: SessionKind,
    stop_flag: Arc<AtomicBool>,
    release_error_sink: Arc<Mutex<Option<String>>>,
    teleop_slot: Option<Arc<Mutex<TeleopSlot>>>,
    keep_torque_enabled: bool,
    torque_confirmed_released: bool,
    explicit_release_error: Option<String>,
    finished: bool,
}

impl SessionGuard {
    fn generation(&self) -> u64 {
        self.generation
    }

    fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop_flag)
    }

    fn release_error_sink(&self) -> Arc<Mutex<Option<String>>> {
        Arc::clone(&self.release_error_sink)
    }

    /// Atomically advance `Starting(kind) -> Active(kind)` unless stop was requested
    /// for this generation. Returns `false` if stop was requested.
    fn mark_active(&self) -> bool {
        let mut lc = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        if lc.generation != self.generation
            || lc.stop_requested_gen == Some(self.generation)
            || self.stop_flag.load(Ordering::SeqCst)
            || matches!(lc.phase, SessionPhase::Stopping(_))
        {
            return false;
        }
        lc.phase = SessionPhase::Active(self.kind);
        true
    }

    fn set_keep_torque_enabled(&mut self, keep: bool) {
        self.keep_torque_enabled = keep;
    }

    fn record_release_outcome(&mut self, res: Result<(), String>) {
        match res {
            Ok(()) => {
                self.torque_confirmed_released = true;
                self.explicit_release_error = None;
            }
            Err(err) => {
                self.torque_confirmed_released = false;
                self.explicit_release_error = Some(err);
            }
        }
    }

    fn finish(mut self) {
        self.finish_inner();
    }

    fn finish_inner(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;

        // Clear teleop active flag first (outside lifecycle lock to avoid nested locks).
        if let Some(ref slot) = self.teleop_slot {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.active = false;
        }

        let sink_err = self
            .release_error_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let release_err = self.explicit_release_error.take().or(sink_err);

        let mut lc = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = release_err {
            lc.torque_release_failed = Some(err);
            lc.torque_may_be_enabled = true;
            lc.last_torque_confirmed_off_gen = None;
        } else if self.keep_torque_enabled {
            lc.torque_may_be_enabled = true;
            lc.last_torque_confirmed_off_gen = None;
        } else if self.torque_confirmed_released {
            lc.torque_may_be_enabled = false;
            lc.torque_release_failed = None;
            lc.last_torque_confirmed_off_gen = Some(self.generation);
        }
        if lc.generation == self.generation {
            lc.phase = SessionPhase::Idle;
            lc.active_stop_flag = None;
            lc.stop_requested_gen = None;
        }
        self.manager.cv.notify_all();
    }
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        self.finish_inner();
    }
}

const MAX_NORMAL_CONNECTIONS: usize = 28;
const RESERVED_STOP_CONNECTIONS: usize = 4;
const MAX_TOTAL_CONNECTIONS: usize = MAX_NORMAL_CONNECTIONS + RESERVED_STOP_CONNECTIONS;

struct ConnectionPool {
    normal_cap: usize,
    total_cap: usize,
    normal_active: AtomicUsize,
    total_active: AtomicUsize,
}

impl ConnectionPool {
    fn new(normal_cap: usize, reserved_stop: usize) -> Self {
        Self {
            normal_cap,
            total_cap: normal_cap + reserved_stop,
            normal_active: AtomicUsize::new(0),
            total_active: AtomicUsize::new(0),
        }
    }

    fn try_acquire_total(self: &Arc<Self>) -> Option<TotalConnGuard> {
        let mut cur = self.total_active.load(Ordering::SeqCst);
        loop {
            if cur >= self.total_cap {
                return None;
            }
            match self.total_active.compare_exchange(
                cur,
                cur + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return Some(TotalConnGuard { pool: Arc::clone(self) }),
                Err(actual) => cur = actual,
            }
        }
    }

    fn try_acquire_normal(self: &Arc<Self>) -> Option<NormalConnGuard> {
        let mut cur = self.normal_active.load(Ordering::SeqCst);
        loop {
            if cur >= self.normal_cap {
                return None;
            }
            match self.normal_active.compare_exchange(
                cur,
                cur + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return Some(NormalConnGuard { pool: Arc::clone(self) }),
                Err(actual) => cur = actual,
            }
        }
    }

    fn normal_slots_full(&self) -> bool {
        self.normal_active.load(Ordering::SeqCst) >= self.normal_cap
    }
}

struct TotalConnGuard {
    pool: Arc<ConnectionPool>,
}

impl Drop for TotalConnGuard {
    fn drop(&mut self) {
        self.pool.total_active.fetch_sub(1, Ordering::SeqCst);
    }
}

struct NormalConnGuard {
    pool: Arc<ConnectionPool>,
}

impl Drop for NormalConnGuard {
    fn drop(&mut self) {
        self.pool.normal_active.fetch_sub(1, Ordering::SeqCst);
    }
}

enum Backend {
    Mock(Arc<Mutex<Servos<MockServoBus>>>),
    Hardware(FeetechConfig),
}

struct ServerState {
    args: ServeArgs,
    started: Instant,
    sessions: Arc<SessionManager>,
    teleop: Arc<Mutex<TeleopSlot>>,
    teleop_wake: Arc<Condvar>,
    connections: Arc<ConnectionPool>,
    backend: Backend,
}

impl ServerState {
    fn new(args: ServeArgs) -> anyhow::Result<Self> {
        let cfg = build_feetech_config(&args.hw)?;
        let backend = if args.hw.mock {
            let initial_q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.8];
            let bus = MockServoBus::from_config(&cfg, &initial_q);
            let servos = Servos::new(bus, cfg)?;
            Backend::Mock(Arc::new(Mutex::new(servos)))
        } else {
            Backend::Hardware(cfg)
        };
        Ok(Self {
            args,
            started: Instant::now(),
            sessions: Arc::new(SessionManager::new()),
            teleop: Arc::new(Mutex::new(TeleopSlot::default())),
            teleop_wake: Arc::new(Condvar::new()),
            connections: Arc::new(ConnectionPool::new(
                MAX_NORMAL_CONNECTIONS,
                RESERVED_STOP_CONNECTIONS,
            )),
            backend,
        })
    }

    #[cfg(test)]
    fn new_with_mock_bus(args: ServeArgs, bus: MockServoBus) -> anyhow::Result<Self> {
        let cfg = build_feetech_config(&args.hw)?;
        let servos = Servos::new(bus, cfg)?;
        Ok(Self {
            args,
            started: Instant::now(),
            sessions: Arc::new(SessionManager::new()),
            teleop: Arc::new(Mutex::new(TeleopSlot::default())),
            teleop_wake: Arc::new(Condvar::new()),
            connections: Arc::new(ConnectionPool::new(
                MAX_NORMAL_CONNECTIONS,
                RESERVED_STOP_CONNECTIONS,
            )),
            backend: Backend::Mock(Arc::new(Mutex::new(servos))),
        })
    }
}

fn authorised_headers(state: &ServerState, headers: &BTreeMap<String, String>) -> bool {
    if state.args.token.is_empty() {
        return true;
    }
    let provided = headers
        .get("x-rebot-token")
        .map(String::as_str)
        .unwrap_or("");
    constant_time_eq(provided.as_bytes(), state.args.token.as_bytes())
}

fn authorised(state: &ServerState, request: &Request) -> bool {
    authorised_headers(state, &request.head.headers)
}

fn health(state: &ServerState) -> serde_json::Value {
    let (playing, phase_str, torque_may_be_enabled, torque_release_error) = {
        let lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            lc.phase != SessionPhase::Idle,
            lc.phase.as_str(),
            lc.torque_may_be_enabled,
            lc.torque_release_failed.clone(),
        )
    };
    let teleop_active = state.teleop.lock().unwrap_or_else(|e| e.into_inner()).active;
    let torque_release_failed = torque_release_error.is_some();
    serde_json::json!({
        "ok": !torque_release_failed,
        "version": env!("CARGO_PKG_VERSION"),
        "arm_kind": "so101",
        "port": state.args.hw.port,
        "mock": state.args.hw.mock,
        "can_up": state.args.hw.mock || Path::new(&state.args.hw.port).exists(),
        "allow_execute": state.args.allow_execute,
        "stay_enabled": state.args.hw.stay_enabled,
        "gripper_force": state.args.hw.gripper_force,
        "gripper_stall_s": state.args.hw.gripper_stall_s,
        "min_voltage_v": state.args.hw.min_voltage,
        "max_voltage_v": state.args.hw.max_voltage,
        "playing": playing,
        "session_phase": phase_str,
        "teleop_active": teleop_active,
        "torque_may_be_enabled": torque_may_be_enabled,
        "torque_release_failed": torque_release_failed,
        "torque_release_error": torque_release_error,
        "uptime_s": state.started.elapsed().as_secs(),
    })
}

fn handle_pose(state: &ServerState) -> (u16, serde_json::Value) {
    {
        let s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
        if s.active {
            return (
                200,
                serde_json::json!({
                    "ok": true,
                    "arm_kind": "so101",
                    "ids": [1, 2, 3, 4, 5, 6],
                    "q": s.q_meas,
                    "note": "live teleop snapshot (cached feedback)",
                }),
            );
        }
    }
    let (session_guard, stale_thread) = match state.sessions.try_start(SessionKind::Pose, true, None)
    {
        Ok(pair) => pair,
        Err((code, msg)) => {
            return (code, serde_json::json!({ "ok": false, "error": msg }));
        }
    };
    if let Some(prev) = stale_thread {
        let _ = prev.join();
    }
    let res = match &state.backend {
        Backend::Mock(lock) => {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            dump_pose_from_servos(&mut *guard)
        }
        Backend::Hardware(cfg) => {
            Servos::<SerialBus>::open(cfg.clone()).and_then(|mut s| dump_pose_from_servos(&mut s))
        }
    };
    session_guard.finish();
    match res {
        Ok(payload) => (200, payload),
        Err(err) => (
            503,
            serde_json::json!({ "ok": false, "error": format!("{err:#}") }),
        ),
    }
}

fn handle_play(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    let dry = request
        .head
        .query
        .get("dry")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
    if !dry && !state.args.allow_execute {
        return (
            403,
            serde_json::json!({
                "ok": false,
                "error": "execution is disabled: start so101-edge serve with --allow-execute",
            }),
        );
    }
    let text = match std::str::from_utf8(&request.body) {
        Ok(t) if !t.trim().is_empty() => t,
        _ => {
            return (
                400,
                serde_json::json!({ "ok": false, "error": "the body must be UTF-8 trajectory JSON" }),
            );
        }
    };
    let traj = match parse_trajectory(text) {
        Ok(t) => t,
        Err(err) => {
            return (
                400,
                serde_json::json!({ "ok": false, "error": format!("{err:#}") }),
            );
        }
    };
    let start_at_ms = match request.head.query.get("start_at_ms") {
        Some(raw) if !raw.trim().is_empty() => match validate_start_at_ms(raw) {
            Ok(ms) => Some(ms),
            Err((code, msg)) => {
                return (code, serde_json::json!({ "ok": false, "error": msg }));
            }
        },
        _ => None,
    };

    let speed: f64 = match request.head.query.get("speed") {
        Some(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f64>() {
            Ok(v) => match validate_play_speed(v, state.args.hw.mock) {
                Ok(ok_v) => ok_v,
                Err(err) => {
                    return (
                        400,
                        serde_json::json!({ "ok": false, "error": format!("{err:#}") }),
                    );
                }
            },
            Err(_) => {
                return (
                    400,
                    serde_json::json!({
                        "ok": false,
                        "error": "invalid 'speed' parameter (must be a finite number in [0.1, 2.0])",
                    }),
                );
            }
        },
        _ => 1.0,
    };
    if let Err(err) = validate_trajectory_speed(&traj, speed) {
        return (
            400,
            serde_json::json!({ "ok": false, "error": format!("{err:#}") }),
        );
    }
    let fast_requested = request
        .head
        .query
        .get("fast")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
    if fast_requested && !state.args.hw.mock {
        return (
            400,
            serde_json::json!({
                "ok": false,
                "error": "fast=1 unpaced playback is only permitted in --mock mode",
            }),
        );
    }

    if dry {
        return (
            200,
            serde_json::json!({
                "ok": true,
                "executed": false,
                "start_at_ms": start_at_ms,
                "output": format!("dry-run ok: {} waypoints ({:.2} s at {} Hz)", traj.raw.waypoints.len(), traj.duration_s, traj.hz),
            }),
        );
    }

    let (mut session_guard, stale_thread) =
        match state.sessions.try_start(SessionKind::Play, false, None) {
            Ok(pair) => pair,
            Err((code, msg)) => {
                return (code, serde_json::json!({ "ok": false, "error": msg }));
            }
        };
    if let Some(prev) = stale_thread {
        let _ = prev.join();
    }

    let stop_flag = session_guard.stop_flag();
    let release_sink = session_guard.release_error_sink();
    let pace_realtime = !fast_requested;
    let mark_active = || session_guard.mark_active();

    let outcome = match &state.backend {
        Backend::Mock(lock) => {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            play_trajectory_on_servos_inner(
                &mut *guard,
                &traj,
                &state.args.hw,
                &stop_flag,
                speed,
                pace_realtime,
                start_at_ms,
                Some(release_sink),
                Some(&mark_active),
            )
        }
        Backend::Hardware(cfg) => Servos::<SerialBus>::open(cfg.clone()).and_then(|mut s| {
            play_trajectory_on_servos_inner(
                &mut s,
                &traj,
                &state.args.hw,
                &stop_flag,
                speed,
                pace_realtime,
                start_at_ms,
                Some(release_sink),
                Some(&mark_active),
            )
        }),
    };

    match &outcome {
        Ok(res) => {
            if let Some(ref rel_err) = res.torque_release_error {
                session_guard.record_release_outcome(Err(rel_err.clone()));
            } else if res.torque_released {
                session_guard.record_release_outcome(Ok(()));
            } else if state.args.hw.stay_enabled
                && res.executed
                && !res.stopped
                && res.abort_reason.is_none()
            {
                session_guard.set_keep_torque_enabled(true);
            }
        }
        Err(_) => {
            // If TorqueGuard failed to release during partial enable, `release_error_sink`
            // already holds the error and `session_guard.finish()` will latch it.
        }
    }
    session_guard.finish();

    match outcome {
        Ok(res) if res.abort_reason.is_none() && res.torque_release_error.is_none() => (
            200,
            serde_json::json!({
                "ok": true,
                "executed": res.executed,
                "stopped": res.stopped,
                "torque_released": res.torque_released,
                "output": res.output,
                "telemetry": res.telemetry,
            }),
        ),
        Ok(res) => {
            let reason = res
                .abort_reason
                .or(res.torque_release_error)
                .unwrap_or_else(|| "playback aborted".to_owned());
            eprintln!("POST /play aborted: {reason}");
            (
                500,
                serde_json::json!({
                    "ok": false,
                    "executed": false,
                    "stopped": res.stopped,
                    "torque_released": res.torque_released,
                    "error": reason,
                    "output": res.output,
                    "telemetry": res.telemetry,
                }),
            )
        }
        Err(err) => {
            eprintln!("POST /play error: {err:#}");
            (
                500,
                serde_json::json!({
                    "ok": false,
                    "executed": false,
                    "error": format!("{err:#}"),
                }),
            )
        }
    }
}

fn release_idle_bus_torque(state: &ServerState) -> Result<(), String> {
    let res = match &state.backend {
        Backend::Mock(lock) => {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.release()
        }
        Backend::Hardware(cfg) => {
            Servos::<SerialBus>::open(cfg.clone()).and_then(|mut s| s.release())
        }
    };
    res.map_err(|err| {
        let msg = format!("{err:#}");
        eprintln!("CRITICAL: SO-101 idle torque release FAILED: {msg}");
        msg
    })
}

/// Core stop routine shared by `POST /stop`, `POST /teleop/stop`, and `SIGINT`/`SIGTERM` shutdown.
/// Blocks on `SessionManager::cv` until any active session reaches `Idle` (after `servos.release()`
/// completes) and, if torque may still be enabled (e.g. `--stay-enabled` or prior release failure),
/// acquires the bus and explicitly calls `servos.release()`.
fn perform_stop(state: &ServerState, allow_without_execute_flag: bool) -> (u16, serde_json::Value) {
    if !allow_without_execute_flag && !state.args.allow_execute {
        return (
            403,
            serde_json::json!({
                "ok": false,
                "error": "execution is disabled: start so101-edge serve with --allow-execute",
            }),
        );
    }

    let mut was_active = false;
    loop {
        let active_target = {
            let mut lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
            if lc.phase != SessionPhase::Idle {
                let session_gen = lc.generation;
                let flag = lc.active_stop_flag.clone();
                let kind = match lc.phase {
                    SessionPhase::Starting(k)
                    | SessionPhase::Active(k)
                    | SessionPhase::Stopping(k) => k,
                    SessionPhase::Idle => unreachable!(),
                };
                lc.stop_requested_gen = Some(session_gen);
                lc.phase = SessionPhase::Stopping(kind);
                Some((session_gen, kind, flag))
            } else {
                None
            }
        };

        if let Some((session_gen, kind, flag)) = active_target {
            was_active = true;
            if let Some(f) = flag {
                f.store(true, Ordering::SeqCst);
            }
            {
                let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
                s.active = false;
                s.stop_requested = true;
            }
            state.teleop_wake.notify_all();

            // Block on Condvar until generation `session_gen` completes `servos.release()` and reaches `Idle`.
            let join_handle = {
                let lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
                let mut lc = state
                    .sessions
                    .cv
                    .wait_while(lc, |s| s.phase != SessionPhase::Idle && s.generation == session_gen)
                    .unwrap_or_else(|e| e.into_inner());
                if lc.phase == SessionPhase::Idle {
                    lc.teleop_thread.take()
                } else {
                    None
                }
            };
            if let Some(h) = join_handle {
                let _ = h.join();
            }

            // Re-check lifecycle state after the stopped session reached Idle.
            let (release_failed, still_may_be_enabled, still_busy, torque_confirmed_off) = {
                let lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
                (
                    lc.torque_release_failed.clone(),
                    lc.torque_may_be_enabled,
                    lc.phase != SessionPhase::Idle,
                    lc.last_torque_confirmed_off_gen == Some(session_gen),
                )
            };
            // Read-only `Pose` never attempts `servos.release()`; when `torque_release_failed`
            // was latched earlier, fall through to `IdleRelease` to actively de-energize the bus.
            if kind != SessionKind::Pose
                && let Some(err) = release_failed
            {
                return (
                    500,
                    serde_json::json!({
                        "ok": false,
                        "stopping": true,
                        "torque_released": false,
                        "error": format!("stop completed but torque release FAILED: {err}"),
                    }),
                );
            }
            if still_busy {
                // Another session started concurrently; keep stopping until Idle.
                continue;
            }
            if torque_confirmed_off
                && !state.args.hw.stay_enabled
                && !still_may_be_enabled
                && release_failed.is_none()
            {
                return (
                    200,
                    serde_json::json!({
                        "ok": true,
                        "stopping": true,
                        "torque_released": true,
                    }),
                );
            }
            // Fall through to idle release if the stopped generation did not explicitly
            // confirm torque_enable == 0 (e.g. --stay-enabled, Pose, failed open/preflight,
            // or a latched fault needing active recovery).
        }

        // Now `Idle` — check whether torque might be enabled (or needs recovery release).
        // When `allow_execute` is enabled, unconditionally command & verify torque off on
        // the bus even if in-memory `torque_may_be_enabled` is false (e.g. post-SIGKILL restart
        // while servos still hold torque_enable=1 in RAM).
        let need_idle_release = {
            let lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
            if lc.phase != SessionPhase::Idle {
                continue;
            }
            state.args.allow_execute
                || state.args.hw.stay_enabled
                || lc.torque_may_be_enabled
                || lc.torque_release_failed.is_some()
        };

        if !need_idle_release {
            let stale = {
                let mut lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
                lc.teleop_thread.take()
            };
            if let Some(h) = stale {
                let _ = h.join();
            }
            return (
                200,
                serde_json::json!({
                    "ok": true,
                    "stopping": was_active,
                }),
            );
        }

        // Acquire exclusive IdleRelease session so concurrent stops/plays cannot race on the bus.
        let (mut session_guard, stale_thread) =
            match state.sessions.try_start(SessionKind::IdleRelease, true, None) {
                Ok(pair) => pair,
                Err(_) => {
                    // Another thread took the bus (e.g. concurrent POST /stop); loop and wait.
                    continue;
                }
            };
        if let Some(h) = stale_thread {
            let _ = h.join();
        }
        let rel_res = release_idle_bus_torque(state);
        session_guard.record_release_outcome(rel_res.clone());
        session_guard.finish();

        return match rel_res {
            Ok(()) => (
                200,
                serde_json::json!({
                    "ok": true,
                    "stopping": was_active,
                    "torque_released": true,
                }),
            ),
            Err(err) => (
                500,
                serde_json::json!({
                    "ok": false,
                    "stopping": was_active,
                    "torque_released": false,
                    "error": format!("idle torque release FAILED: {err}"),
                }),
            ),
        };
    }
}

fn handle_stop(state: &ServerState) -> (u16, serde_json::Value) {
    perform_stop(state, false)
}

fn handle_teleop_start(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    if !state.args.allow_execute {
        return (
            403,
            serde_json::json!({
                "ok": false,
                "error": "execution is disabled: start so101-edge serve with --allow-execute",
            }),
        );
    }
    let parsed: serde_json::Value = if request.body.is_empty() {
        serde_json::json!({})
    } else {
        match serde_json::from_slice(&request.body) {
            Ok(v) => v,
            Err(err) => {
                return (
                    400,
                    serde_json::json!({ "ok": false, "error": format!("invalid JSON: {err}") }),
                );
            }
        }
    };
    let hz = parsed
        .get("hz")
        .and_then(|v| v.as_u64())
        .unwrap_or(DEFAULT_TELEOP_HZ)
        .clamp(10, 100);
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

    let (session_guard, stale_thread) = match state.sessions.try_start(
        SessionKind::Teleop,
        false,
        Some(Arc::clone(&state.teleop)),
    ) {
        Ok(pair) => pair,
        Err((code, msg)) => {
            return (code, serde_json::json!({ "ok": false, "error": msg }));
        }
    };
    if let Some(prev) = stale_thread {
        let _ = prev.join();
    }

    let session_gen = session_guard.generation();
    let stop_flag = session_guard.stop_flag();
    let release_sink = session_guard.release_error_sink();
    {
        let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
        *s = TeleopSlot {
            active: false,
            stop_requested: stop_flag.load(Ordering::SeqCst),
            hz,
            watchdog_ms,
            max_step_rad,
            ..TeleopSlot::default()
        };
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<[f64; 6], String>>(1);
    let wake = Arc::clone(&state.teleop_wake);
    let slot = Arc::clone(&state.teleop);
    let hw = state.args.hw.clone();
    let handle = match &state.backend {
        Backend::Mock(lock) => {
            let lock = Arc::clone(lock);
            thread::spawn(move || {
                // Declared FIRST so `session_guard` drops LAST — after `guard` (bus lock)
                // and `TorqueGuard` complete `servos.release()`, even on panic!
                let mut session_guard = session_guard;
                let res = {
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    let mark_active = || session_guard.mark_active();
                    teleop_loop_on_servos(
                        &mut *guard,
                        &hw,
                        &slot,
                        &stop_flag,
                        &wake,
                        Some(ready_tx.clone()),
                        Some(release_sink),
                        Some(&mark_active),
                    )
                };
                match res {
                    Ok(()) => {
                        session_guard.record_release_outcome(Ok(()));
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        let _ = ready_tx.try_send(Err(msg.clone()));
                        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                        s.fault = Some(msg);
                        s.active = false;
                    }
                }
                session_guard.finish();
            })
        }
        Backend::Hardware(cfg) => {
            let cfg = cfg.clone();
            thread::spawn(move || {
                let mut session_guard = session_guard;
                let res = Servos::<SerialBus>::open(cfg).and_then(|mut s| {
                    let mark_active = || session_guard.mark_active();
                    teleop_loop_on_servos(
                        &mut s,
                        &hw,
                        &slot,
                        &stop_flag,
                        &wake,
                        Some(ready_tx.clone()),
                        Some(release_sink),
                        Some(&mark_active),
                    )
                });
                match res {
                    Ok(()) => {
                        session_guard.record_release_outcome(Ok(()));
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        let _ = ready_tx.try_send(Err(msg.clone()));
                        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                        s.fault = Some(msg);
                        s.active = false;
                    }
                }
                session_guard.finish();
            })
        }
    };
    // Register handle inside lifecycle BEFORE waiting on bring-up so a concurrent POST /stop
    // always waits for `Idle` and joins the thread.
    {
        let mut lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
        if lc.generation == session_gen {
            lc.teleop_thread = Some(handle);
        } else {
            // Thread already finished and exited before we stored its handle; join immediately.
            drop(lc);
            let _ = handle.join();
        }
    }

    let wait_gen_idle_and_join = || {
        let h = {
            let lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut lc = state
                .sessions
                .cv
                .wait_while(lc, |s| s.phase != SessionPhase::Idle && s.generation == session_gen)
                .unwrap_or_else(|e| e.into_inner());
            if lc.phase == SessionPhase::Idle {
                lc.teleop_thread.take()
            } else {
                None
            }
        };
        if let Some(handle) = h {
            let _ = handle.join();
        }
    };

    let ready_res = ready_rx.recv_timeout(Duration::from_secs(10));
    // Drop receiver before any wait_gen_idle_and_join so worker sends can never block.
    drop(ready_rx);
    match ready_res {
        Ok(Ok(initial_q)) => {
            let aborted = {
                let lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
                lc.generation != session_gen
                    || lc.stop_requested_gen == Some(session_gen)
                    || matches!(lc.phase, SessionPhase::Stopping(_) | SessionPhase::Idle)
            };
            if aborted {
                wait_gen_idle_and_join();
                return (
                    503,
                    serde_json::json!({
                        "ok": false,
                        "error": "SO-101 teleop start aborted by stop",
                    }),
                );
            }
            (
                200,
                serde_json::json!({
                    "ok": true,
                    "arm_kind": "so101",
                    "hz": hz,
                    "watchdog_ms": watchdog_ms,
                    "max_step_rad": max_step_rad,
                    "initial_q": initial_q,
                }),
            )
        }
        Ok(Err(msg)) => {
            wait_gen_idle_and_join();
            (
                503,
                serde_json::json!({
                    "ok": false,
                    "error": msg,
                }),
            )
        }
        Err(_) => {
            // Startup timed out or worker panicked: only transition to Stopping if the
            // session has NOT already reached Idle, avoiding a permanent Condvar deadlock.
            let flag = {
                let mut lc = state.sessions.state.lock().unwrap_or_else(|e| e.into_inner());
                if lc.generation == session_gen && lc.phase != SessionPhase::Idle {
                    lc.stop_requested_gen = Some(session_gen);
                    lc.phase = SessionPhase::Stopping(SessionKind::Teleop);
                    lc.active_stop_flag.clone()
                } else {
                    None
                }
            };
            if let Some(f) = flag {
                f.store(true, Ordering::SeqCst);
            }
            {
                let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
                s.active = false;
                s.stop_requested = true;
            }
            state.teleop_wake.notify_all();
            wait_gen_idle_and_join();
            (
                503,
                serde_json::json!({
                    "ok": false,
                    "error": "SO-101 teleop startup timed out",
                }),
            )
        }
    }
}

fn handle_teleop_setpoint(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    if !state.args.allow_execute {
        return (
            403,
            serde_json::json!({
                "ok": false,
                "error": "execution is disabled: start so101-edge serve with --allow-execute",
            }),
        );
    }
    let parsed: serde_json::Value = match serde_json::from_slice(&request.body) {
        Ok(v) => v,
        Err(err) => {
            return (
                400,
                serde_json::json!({ "ok": false, "error": format!("invalid JSON: {err}") }),
            );
        }
    };
    let seq = match parsed.get("seq").and_then(|v| v.as_i64()) {
        Some(n) if n >= 0 => n,
        _ => {
            return (
                400,
                serde_json::json!({ "ok": false, "error": "setpoint 'seq' must be a non-negative integer" }),
            );
        }
    };
    let q_arr = match parsed.get("q").and_then(|v| v.as_array()) {
        Some(arr) if arr.len() == 6 => arr,
        _ => {
            return (
                400,
                serde_json::json!({ "ok": false, "error": "setpoint 'q' must be a 6-element float array" }),
            );
        }
    };
    let mut q = [0.0; 6];
    for (i, v) in q_arr.iter().enumerate() {
        match v.as_f64() {
            Some(f) if f.is_finite() => {
                let (lo, hi) = SO101_TELEOP_LIMITS[i];
                if f < lo || f > hi {
                    return (
                        400,
                        serde_json::json!({
                            "ok": false,
                            "error": format!("joint {} angle {f:.3} rad outside [{lo:.2}, {hi:.2}]", i + 1),
                        }),
                    );
                }
                q[i] = f;
            }
            _ => {
                return (
                    400,
                    serde_json::json!({ "ok": false, "error": format!("non-finite q[{i}]") }),
                );
            }
        }
    }

    let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
    if !s.active {
        return (
            409,
            serde_json::json!({
                "ok": false,
                "error": s.fault.clone().unwrap_or_else(|| "teleop is not active; POST /teleop/start first".into()),
                "fault": s.fault,
            }),
        );
    }
    let dropped = seq <= s.last_seq;
    if !dropped {
        s.last_seq = seq;
        s.last_rx = Instant::now();
        s.q_target = q;
        s.watchdog_tripped = false;
    }
    (
        200,
        serde_json::json!({
            "ok": true,
            "dropped": dropped,
            "seq": seq,
            "q_cmd": s.q_cmd,
            "q_meas": s.q_meas,
            "watchdog_tripped": s.watchdog_tripped,
            "fault": s.fault,
        }),
    )
}

fn handle_teleop_stop(state: &ServerState) -> (u16, serde_json::Value) {
    handle_stop(state)
}

fn route(state: &ServerState, request: &Request) -> (u16, serde_json::Value) {
    if request.head.path == "/health" {
        return if request.head.method == "GET" {
            (200, health(state))
        } else {
            (
                405,
                serde_json::json!({ "ok": false, "error": "wrong method for this path" }),
            )
        };
    }
    if !authorised(state, request) {
        return (
            401,
            serde_json::json!({ "ok": false, "error": "missing or wrong X-Rebot-Token" }),
        );
    }
    match (request.head.method.as_str(), request.head.path.as_str()) {
        ("GET", "/pose") => handle_pose(state),
        ("POST", "/play") => handle_play(state, request),
        ("POST", "/stop") => handle_stop(state),
        ("POST", "/teleop/start") => handle_teleop_start(state, request),
        ("POST", "/teleop/setpoint") => handle_teleop_setpoint(state, request),
        ("POST", "/teleop/stop") => handle_teleop_stop(state),
        ("GET", "/play")
        | ("POST", "/pose")
        | ("GET", "/stop")
        | ("GET", "/teleop/start")
        | ("GET", "/teleop/setpoint")
        | ("GET", "/teleop/stop") => (
            405,
            serde_json::json!({ "ok": false, "error": "wrong method for this path" }),
        ),
        _ => (
            404,
            serde_json::json!({ "ok": false, "error": "no such path" }),
        ),
    }
}

fn is_stop_head(head: &RequestHead) -> bool {
    head.method == "POST" && (head.path == "/stop" || head.path == "/teleop/stop")
}

/// Pre-body validation for two-phase HTTP handling: returns either an immediate
/// `(status, payload)` error/health response (without reading any body) or the
/// per-route `max_body` cap for phase 2 body reading.
fn precheck_request_head(
    state: &ServerState,
    head: &RequestHead,
) -> Result<usize, (u16, serde_json::Value)> {
    if head.path == "/health" {
        return if head.method == "GET" {
            Err((200, health(state)))
        } else {
            Err((
                405,
                serde_json::json!({ "ok": false, "error": "wrong method for this path" }),
            ))
        };
    }
    if !authorised_headers(state, &head.headers) {
        return Err((
            401,
            serde_json::json!({ "ok": false, "error": "missing or wrong X-Rebot-Token" }),
        ));
    }
    match (head.method.as_str(), head.path.as_str()) {
        ("GET", "/pose") => Ok(MAX_STOP_BODY_BYTES),
        ("POST", "/play") => Ok(MAX_BODY_BYTES),
        ("POST", "/stop") | ("POST", "/teleop/stop") => Ok(MAX_STOP_BODY_BYTES),
        ("POST", "/teleop/start") | ("POST", "/teleop/setpoint") => Ok(MAX_SMALL_BODY_BYTES),
        ("GET", "/play")
        | ("POST", "/pose")
        | ("GET", "/stop")
        | ("GET", "/teleop/start")
        | ("GET", "/teleop/setpoint")
        | ("GET", "/teleop/stop") => Err((
            405,
            serde_json::json!({ "ok": false, "error": "wrong method for this path" }),
        )),
        _ => Err((404, serde_json::json!({ "ok": false, "error": "no such path" }))),
    }
}

/// P1-1: Two-phase HTTP connection handler (header -> stop-slot reservation -> auth/route -> body).
fn handle_stream(mut stream: TcpStream, state: &ServerState) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let header_timeout = if state.connections.normal_slots_full() {
        Duration::from_millis(500)
    } else {
        HEADER_READ_TIMEOUT
    };
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(c) => c,
        Err(_) => return,
    });
    let head = match read_request_head_from_stream(&mut reader, header_timeout) {
        Ok(h) => h,
        Err((code, msg)) => {
            let _ = write_json_response(
                &mut stream,
                code,
                &serde_json::json!({ "ok": false, "error": msg }),
            );
            return;
        }
    };

    // Reserve overflow connection slots exclusively for `POST /stop` and `POST /teleop/stop`.
    let _normal_guard = if !is_stop_head(&head) {
        match state.connections.try_acquire_normal() {
            Some(g) => Some(g),
            None => {
                let _ = write_json_response(
                    &mut stream,
                    503,
                    &serde_json::json!({
                        "ok": false,
                        "error": "server busy; reserved connection slots are for emergency stop only",
                    }),
                );
                return;
            }
        }
    } else {
        None
    };

    let max_body = match precheck_request_head(state, &head) {
        Ok(limit) => limit,
        Err((status, payload)) => {
            let _ = write_json_response(&mut stream, status, &payload);
            return;
        }
    };

    let _ = reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_secs(10)));
    let body = match read_request_body(&mut reader, head.content_length, max_body) {
        Ok(b) => b,
        Err((code, msg)) => {
            let _ = write_json_response(
                &mut stream,
                code,
                &serde_json::json!({ "ok": false, "error": msg }),
            );
            return;
        }
    };
    let req = Request::from_head_and_body(head, body);
    let (status, payload) = route(state, &req);
    let _ = write_json_response(&mut stream, status, &payload);
}

fn is_loopback_listen(listen: &str) -> bool {
    let trimmed = listen.trim();
    if let Ok(addr) = trimmed.parse::<SocketAddr>() {
        return addr.ip().is_loopback();
    }
    let host = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split_once(']').map(|(h, _)| h).unwrap_or(trimmed)
    } else if let Some((h, _port)) = trimmed.rsplit_once(':') {
        h
    } else {
        trimmed
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn validate_serve_args(args: &ServeArgs) -> anyhow::Result<()> {
    validate_hardware_args(&args.hw)?;
    if args.token.is_empty() && !args.allow_no_token {
        bail!("refusing to serve without --token (or pass --allow-no-token for local/mock use)");
    }
    if args.token.is_empty() && args.allow_execute && !is_loopback_listen(&args.listen) {
        bail!(
            "refusing --allow-no-token with --allow-execute on non-loopback address '{}' (bind to 127.0.0.1/localhost or set --token)",
            args.listen
        );
    }
    Ok(())
}

fn run_serve(args: ServeArgs) -> anyhow::Result<()> {
    validate_serve_args(&args)?;
    SHUTDOWN_SIGNALED.store(false, Ordering::SeqCst);
    install_signal_handlers()?;

    let state = Arc::new(ServerState::new(args.clone())?);
    let listener = TcpListener::bind(&args.listen)
        .with_context(|| format!("cannot bind {}", args.listen))?;
    listener
        .set_nonblocking(true)
        .context("cannot configure non-blocking accept on HTTP listener")?;
    eprintln!(
        "so101-edge listening on {} (mock={}, allow_execute={})",
        args.listen, args.hw.mock, args.allow_execute
    );
    loop {
        if SHUTDOWN_SIGNALED.load(Ordering::SeqCst) {
            eprintln!("so101-edge: shutdown signal received; closing listener, rejecting new sessions, and releasing torque...");
            drop(listener);
            state.sessions.begin_shutdown();
            let (status, payload) = perform_stop(&state, true);
            if status != 200 {
                bail!(
                    "shutdown torque release failed: {}",
                    payload["error"].as_str().unwrap_or("unknown error")
                );
            }
            eprintln!("so101-edge: torque released cleanly; exiting.");
            return Ok(());
        }
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                let Some(total_guard) = state.connections.try_acquire_total() else {
                    eprintln!("http: total connection limit ({MAX_TOTAL_CONNECTIONS}) reached, rejecting request");
                    let _ = stream.set_nonblocking(false);
                    let _ = write_json_response(
                        &mut stream,
                        503,
                        &serde_json::json!({ "ok": false, "error": "connection limit reached" }),
                    );
                    continue;
                };
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    let _total_guard = total_guard;
                    handle_stream(stream, &state);
                });
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                eprintln!("accept error: {err}");
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

fn parse_common_hw(args: &[String]) -> anyhow::Result<HardwareArgs> {
    let mut hw = HardwareArgs::default();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if let Some(v) = a.strip_prefix("--port=") {
            hw.port = v.to_owned();
        } else if a == "--port" && i + 1 < args.len() {
            i += 1;
            hw.port = args[i].clone();
        } else if let Some(v) = a.strip_prefix("--calibration=") {
            hw.calibration = Some(PathBuf::from(v));
        } else if a == "--calibration" && i + 1 < args.len() {
            i += 1;
            hw.calibration = Some(PathBuf::from(&args[i]));
        } else if a == "--mock" {
            hw.mock = true;
        } else if a == "--stay-enabled" {
            hw.stay_enabled = true;
        } else if let Some(v) = a.strip_prefix("--gripper-force=") {
            hw.gripper_force = v.parse().context("invalid --gripper-force")?;
        } else if a == "--gripper-force" && i + 1 < args.len() {
            i += 1;
            hw.gripper_force = args[i].parse().context("invalid --gripper-force")?;
        } else if let Some(v) = a.strip_prefix("--gripper-stall=") {
            hw.gripper_stall_s = v.parse().context("invalid --gripper-stall")?;
        } else if a == "--gripper-stall" && i + 1 < args.len() {
            i += 1;
            hw.gripper_stall_s = args[i].parse().context("invalid --gripper-stall")?;
        } else if let Some(v) = a.strip_prefix("--voltage=") {
            let (lo, hi) = parse_voltage_preset(v)?;
            hw.min_voltage = lo;
            hw.max_voltage = hi;
        } else if a == "--voltage" && i + 1 < args.len() {
            i += 1;
            let (lo, hi) = parse_voltage_preset(&args[i])?;
            hw.min_voltage = lo;
            hw.max_voltage = hi;
        } else if let Some(v) = a.strip_prefix("--min-voltage=") {
            hw.min_voltage = v.parse().context("invalid --min-voltage")?;
        } else if a == "--min-voltage" && i + 1 < args.len() {
            i += 1;
            hw.min_voltage = args[i].parse().context("invalid --min-voltage")?;
        } else if let Some(v) = a.strip_prefix("--max-voltage=") {
            hw.max_voltage = v.parse().context("invalid --max-voltage")?;
        } else if a == "--max-voltage" && i + 1 < args.len() {
            i += 1;
            hw.max_voltage = args[i].parse().context("invalid --max-voltage")?;
        }
        i += 1;
    }
    validate_hardware_args(&hw)?;
    Ok(hw)
}

fn main() -> anyhow::Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() || argv[0] == "-h" || argv[0] == "--help" {
        println!(
            "so101-edge {}\n\
             Usage:\n  \
               so101-edge serve     [--listen 0.0.0.0:8082] [--port /dev/so101-arm] [--calibration FILE] [--voltage 5v|7.4v|12v] [--min-voltage V] [--max-voltage V] [--mock] [--token TOK | --allow-no-token] [--allow-execute]\n  \
               so101-edge dump      [--port /dev/so101-arm] [--calibration FILE] [--voltage 5v|7.4v|12v] [--min-voltage V] [--max-voltage V] [--mock]\n  \
               so101-edge play      <trajectory.json> [--check | --execute] [--port ...] [--calibration ...] [--voltage 5v|7.4v|12v] [--min-voltage V] [--max-voltage V] [--mock]\n  \
               so101-edge calibrate [--port /dev/so101-arm] [--out /etc/so101/calibration.json] [--voltage 5v|7.4v|12v] [--min-voltage V] [--max-voltage V] [--dry-run] [--yes]",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }

    match argv[0].as_str() {
        "serve" => {
            let rest = &argv[1..];
            let hw = parse_common_hw(rest)?;
            let mut listen = DEFAULT_LISTEN.to_owned();
            let mut token = std::env::var("SO101_EDGE_TOKEN").unwrap_or_default();
            let mut allow_execute = false;
            let mut allow_no_token = false;
            let mut i = 0;
            while i < rest.len() {
                let a = &rest[i];
                if let Some(v) = a.strip_prefix("--listen=") {
                    listen = v.to_owned();
                } else if a == "--listen" && i + 1 < rest.len() {
                    i += 1;
                    listen = rest[i].clone();
                } else if let Some(v) = a.strip_prefix("--token=") {
                    token = v.to_owned();
                } else if a == "--token" && i + 1 < rest.len() {
                    i += 1;
                    token = rest[i].clone();
                } else if a == "--allow-execute" {
                    allow_execute = true;
                } else if a == "--allow-no-token" {
                    allow_no_token = true;
                }
                i += 1;
            }
            run_serve(ServeArgs {
                listen,
                token,
                allow_execute,
                allow_no_token,
                hw,
            })
        }
        "dump" => {
            let hw = parse_common_hw(&argv[1..])?;
            let cfg = build_feetech_config(&hw)?;
            let payload = if hw.mock {
                let mut servos =
                    Servos::new(MockServoBus::from_config(&cfg, &[0.0; 6]), cfg)?;
                dump_pose_from_servos(&mut servos)?
            } else {
                let mut servos = Servos::<SerialBus>::open(cfg)?;
                dump_pose_from_servos(&mut servos)?
            };
            println!("{}", serde_json::to_string_pretty(&payload)?);
            Ok(())
        }
        "play" => {
            if argv.len() < 2 {
                bail!("usage: so101-edge play <trajectory.json> [--check|--execute] ...");
            }
            let traj = load_trajectory(Path::new(&argv[1]))?;
            let rest = &argv[2..];
            let hw = parse_common_hw(rest)?;
            let execute = rest.iter().any(|a| a == "--execute");
            if !execute {
                println!(
                    "dry-run ok: {} waypoints ({:.2} s at {} Hz, ids {:?})",
                    traj.raw.waypoints.len(),
                    traj.duration_s,
                    traj.hz,
                    traj.ids
                );
                return Ok(());
            }
            let cfg = build_feetech_config(&hw)?;
            SHUTDOWN_SIGNALED.store(false, Ordering::SeqCst);
            install_signal_handlers()?;
            let outcome = if hw.mock {
                let mut servos =
                    Servos::new(MockServoBus::from_config(&cfg, &traj.raw.waypoints[0].q), cfg)?;
                play_trajectory_on_servos(
                    &mut servos,
                    &traj,
                    &hw,
                    &SHUTDOWN_SIGNALED,
                    1.0,
                    false,
                    None,
                )?
            } else {
                let mut servos = Servos::<SerialBus>::open(cfg)?;
                play_trajectory_on_servos(
                    &mut servos,
                    &traj,
                    &hw,
                    &SHUTDOWN_SIGNALED,
                    1.0,
                    true,
                    None,
                )?
            };
            if let Some(rel_err) = outcome.torque_release_error {
                bail!("torque release FAILED: {rel_err}");
            }
            if let Some(reason) = outcome.abort_reason {
                bail!("{reason}");
            }
            if outcome.stopped {
                eprintln!("so101-edge play stopped by signal; torque released.");
            }
            println!("{}", outcome.output);
            Ok(())
        }
        "calibrate" => {
            let rest = &argv[1..];
            let mut hw = parse_common_hw(rest)?;
            let mut out = PathBuf::from("/etc/so101/calibration.json");
            let mut dry_run = false;
            let mut yes = false;
            let mut i = 0;
            while i < rest.len() {
                let a = &rest[i];
                if let Some(v) = a.strip_prefix("--out=") {
                    out = PathBuf::from(v);
                } else if a == "--out" && i + 1 < rest.len() {
                    i += 1;
                    out = PathBuf::from(&rest[i]);
                } else if a == "--dry-run" {
                    dry_run = true;
                } else if a == "--yes" || a == "-y" {
                    yes = true;
                }
                i += 1;
            }
            let cal_args = calibrate::CalibrateArgs {
                port: hw.port.clone(),
                out: out.clone(),
                dry_run,
                yes,
                min_voltage: hw.min_voltage,
                max_voltage: hw.max_voltage,
            };
            calibrate::run_calibrate(&cal_args)?;
            if !dry_run {
                hw.calibration = Some(out);
                let cfg = build_feetech_config(&hw)?;
                let mut servos = Servos::<SerialBus>::open(cfg)?;
                servos
                    .preflight()
                    .context("post-calibration preflight verification failed")?;
                println!("Post-calibration preflight PASSED (all 6 servos ready).");
            }
            Ok(())
        }
        "calibrate-gripper" => {
            let rest = &argv[1..];
            let mut hw = parse_common_hw(rest)?;
            let mut cal_path = hw
                .calibration
                .clone()
                .unwrap_or_else(|| PathBuf::from("/etc/so101/calibration.json"));
            let mut closed_rad: Option<f64> = None;
            let mut open_rad: Option<f64> = None;
            let mut dry_run = false;
            let mut i = 0;
            while i < rest.len() {
                let a = &rest[i];
                if let Some(v) = a.strip_prefix("--out=") {
                    cal_path = PathBuf::from(v);
                } else if a == "--out" && i + 1 < rest.len() {
                    i += 1;
                    cal_path = PathBuf::from(&rest[i]);
                } else if let Some(v) = a.strip_prefix("--closed-rad=") {
                    closed_rad = Some(v.parse().context("invalid --closed-rad")?);
                } else if a == "--closed-rad" && i + 1 < rest.len() {
                    i += 1;
                    closed_rad = Some(rest[i].parse().context("invalid --closed-rad")?);
                } else if let Some(v) = a.strip_prefix("--open-rad=") {
                    open_rad = Some(v.parse().context("invalid --open-rad")?);
                } else if a == "--open-rad" && i + 1 < rest.len() {
                    i += 1;
                    open_rad = Some(rest[i].parse().context("invalid --open-rad")?);
                } else if a == "--dry-run" {
                    dry_run = true;
                }
                i += 1;
            }
            let c_rad = closed_rad.context("--closed-rad is required for calibrate-gripper")?;
            let o_rad = open_rad.context("--open-rad is required for calibrate-gripper")?;
            calibrate::run_calibrate_gripper_from_radians(
                &hw.port,
                &cal_path,
                c_rad,
                o_rad,
                hw.min_voltage,
                hw.max_voltage,
                dry_run,
            )?;
            if !dry_run {
                hw.calibration = Some(cal_path);
                let cfg = build_feetech_config(&hw)?;
                let mut servos = Servos::<SerialBus>::open(cfg)?;
                servos
                    .preflight()
                    .context("post-calibration preflight verification failed")?;
                println!("Post-calibration preflight PASSED (all 6 servos ready).");
            }
            Ok(())
        }
        "sync-calibration" => {
            let rest = &argv[1..];
            let mut hw = parse_common_hw(rest)?;
            let mut cal_path = hw
                .calibration
                .clone()
                .unwrap_or_else(|| PathBuf::from("/etc/so101/calibration.json"));
            let mut dry_run = false;
            let mut i = 0;
            while i < rest.len() {
                let a = &rest[i];
                if let Some(v) = a.strip_prefix("--out=") {
                    cal_path = PathBuf::from(v);
                } else if a == "--out" && i + 1 < rest.len() {
                    i += 1;
                    cal_path = PathBuf::from(&rest[i]);
                } else if a == "--dry-run" {
                    dry_run = true;
                }
                i += 1;
            }
            let hw_validate = hw.clone();
            calibrate::run_sync_calibration_from_eeprom(&hw.port, &cal_path, dry_run, |staged| {
                let mut check_hw = hw_validate.clone();
                check_hw.mock = false;
                check_hw.calibration = Some(staged.to_path_buf());
                build_feetech_config(&check_hw).map(|_| ())
            })?;
            if !dry_run {
                hw.calibration = Some(cal_path);
                let cfg = build_feetech_config(&hw)?;
                let mut servos = Servos::<SerialBus>::open(cfg)?;
                servos
                    .preflight()
                    .context("post-sync preflight verification failed")?;
                println!("Post-sync preflight PASSED (all 6 servos ready).");
            }
            Ok(())
        }
        other => bail!("unknown subcommand '{other}' (expected serve, dump, play, calibrate, calibrate-gripper, or sync-calibration)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::read_request;

    fn mock_state(allow_execute: bool, token: &str) -> ServerState {
        ServerState::new(ServeArgs {
            listen: "127.0.0.1:0".into(),
            token: token.into(),
            allow_execute,
            allow_no_token: token.is_empty(),
            hw: HardwareArgs {
                mock: true,
                ..HardwareArgs::default()
            },
        })
        .expect("mock server state")
    }

    fn req(method: &str, path: &str, token: Option<&str>, body: &str) -> Request {
        let (p, q) = path.split_once('?').unwrap_or((path, ""));
        let mut query = BTreeMap::new();
        for pair in q.split('&').filter(|s| !s.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            query.insert(k.to_owned(), v.to_owned());
        }
        let mut headers = BTreeMap::new();
        if let Some(t) = token {
            headers.insert("x-rebot-token".into(), t.into());
        }
        Request::from_head_and_body(
            RequestHead {
                method: method.into(),
                path: p.into(),
                query,
                headers,
                content_length: body.len(),
            },
            body.as_bytes().to_vec(),
        )
    }

    fn sample_traj_json() -> String {
        serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.00, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.8] },
                { "t": 0.06, "q": [0.1, -0.1, 0.1, 0.05, 0.0, 0.6] },
                { "t": 0.12, "q": [0.2, -0.2, 0.2, 0.10, 0.0, 0.4] },
                { "t": 0.20, "q": [0.2, -0.2, 0.2, 0.10, 0.0, 0.1] }
            ]
        })
        .to_string()
    }

    #[test]
    fn health_is_open_and_pose_requires_token() {
        let state = mock_state(false, "secret");
        let (st, body) = route(&state, &req("GET", "/health", None, ""));
        assert_eq!(st, 200);
        assert_eq!(body["arm_kind"], "so101");
        assert_eq!(body["mock"], true);

        let (st, _) = route(&state, &req("POST", "/health", Some("secret"), ""));
        assert_eq!(st, 405);

        let (st, _) = route(&state, &req("GET", "/pose", None, ""));
        assert_eq!(st, 401);

        let (st, body) = route(&state, &req("GET", "/pose", Some("secret"), ""));
        assert_eq!(st, 200);
        assert_eq!(body["ids"], serde_json::json!([1, 2, 3, 4, 5, 6]));
        assert_eq!(body["q"].as_array().unwrap().len(), 6);
    }

    #[test]
    fn play_respects_allow_execute_and_runs_mock_servos_end_to_end() {
        let locked = mock_state(false, "tok");
        let body = sample_traj_json();
        let (st, _) = route(&locked, &req("POST", "/play", Some("tok"), &body));
        assert_eq!(st, 403);

        // Dry run succeeds even when execute is locked.
        let (st, res) = route(&locked, &req("POST", "/play?dry=1", Some("tok"), &body));
        assert_eq!(st, 200);
        assert_eq!(res["executed"], false);

        // Enabled server plays on real hebbian-so101 Servos<MockServoBus> and updates pose.
        let open = mock_state(true, "tok");
        let (st, res) = route(&open, &req("POST", "/play?fast=1", Some("tok"), &body));
        assert_eq!(st, 200, "unexpected response: {res}");
        assert_eq!(res["ok"], true);
        assert_eq!(res["executed"], true);
        assert_eq!(res["telemetry"]["ticks"], 4);

        let (st, pose) = route(&open, &req("GET", "/pose", Some("tok"), ""));
        assert_eq!(st, 200);
        let q: Vec<f64> = pose["q"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert!((q[0] - 0.2).abs() < 0.01, "expected motor 1 near 0.2, got {q:?}");
        assert!((q[5] - 0.1).abs() < 0.01, "expected gripper near 0.1, got {q:?}");
    }

    #[test]
    fn gripper_closing_stall_latches_contact_without_aborting() {
        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        // Block gripper motor 6 at ~0.5 rad (object in jaws).
        let block_steps =
            hebbian_so101::driver::radians_to_steps(0.5, &cfg.gripper.as_ref().unwrap().motor);
        bus.block_motor_below(6, block_steps);
        let mut servos = Servos::new(bus, cfg).unwrap();

        let traj = parse_trajectory(&sample_traj_json()).unwrap();
        let stop = AtomicBool::new(false);
        let outcome =
            play_trajectory_on_servos(&mut servos, &traj, &hw, &stop, 1.0, false, None).unwrap();
        assert!(outcome.executed);
        let contacts = outcome.telemetry["gripper_contacts"].as_array().unwrap();
        assert!(!contacts.is_empty(), "expected latched gripper contact");
        assert_eq!(contacts[0]["outcome"], "stopped_short");
    }

    #[test]
    fn gripper_stall_tracker_ignores_active_closing_and_latches_only_when_stopped() {
        let mut tracker = GripperStallTracker::default();
        let t0 = Instant::now();
        // Slowly closing from 1.4 down to 0.5 rad over 450 ms (> 250 ms dwell) must NOT latch.
        for step in 0u32..10u32 {
            let meas_g = 1.4 - 0.1 * f64::from(step);
            let t = t0 + Duration::from_millis(u64::from(step) * 50);
            let latched = tracker.observe_feedback(0.0, meas_g, 0.25, t, false);
            assert_eq!(latched, None, "active closing must not latch at meas_g={meas_g}");
            assert!((tracker.effective_command(0.0) - 0.0).abs() < 1e-9);
        }
        // Holding stationary at 0.5 rad for 260 ms must latch contact.
        let t_stop = t0 + Duration::from_millis(500);
        assert_eq!(tracker.observe_feedback(0.0, 0.5, 0.25, t_stop, false), None);
        let latched = tracker.observe_feedback(
            0.0,
            0.5,
            0.25,
            t_stop + Duration::from_millis(260),
            false,
        );
        assert_eq!(latched, Some(0.5));
        assert!((tracker.effective_command(0.0) - 0.5).abs() < 1e-9);
        // Commanding open past latched + 0.04 rad unlatches cleanly.
        assert!((tracker.effective_command(0.56) - 0.56).abs() < 1e-9);
    }

    #[test]
    fn servo_alarm_aborts_playback_and_releases_torque() {
        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        bus.inject_alarm(2, 0x04); // over-temperature alarm bit
        let mut servos = Servos::new(bus, cfg).unwrap();

        let traj = parse_trajectory(&sample_traj_json()).unwrap();
        let stop = AtomicBool::new(false);
        let err = play_trajectory_on_servos(&mut servos, &traj, &hw, &stop, 1.0, false, None)
            .expect_err("alarm should fail preflight or playback");
        assert!(
            format!("{err:#}").to_lowercase().contains("alarm")
                || format!("{err:#}").to_lowercase().contains("preflight"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn play_honors_start_at_ms_and_rejects_out_of_bounds_timestamps() {
        let open = mock_state(true, "tok");
        let body = sample_traj_json();

        // Non-numeric -> 400
        let (st, _) = route(&open, &req("POST", "/play?start_at_ms=soon", Some("tok"), &body));
        assert_eq!(st, 400);

        // > 30 s in the future -> 400
        let too_far = unix_now_ms() + 60_000;
        let (st, _) = route(
            &open,
            &req("POST", &format!("/play?start_at_ms={too_far}"), Some("tok"), &body),
        );
        assert_eq!(st, 400);

        // > 5 s in the past -> 409
        let stale = unix_now_ms().saturating_sub(10_000);
        let (st, _) = route(
            &open,
            &req("POST", &format!("/play?start_at_ms={stale}"), Some("tok"), &body),
        );
        assert_eq!(st, 409);

        // Valid near-future timestamp: waits until target_ms and records started_at_ms
        let target_ms = unix_now_ms() + 60;
        let (st, res) = route(
            &open,
            &req(
                "POST",
                &format!("/play?fast=1&start_at_ms={target_ms}"),
                Some("tok"),
                &body,
            ),
        );
        assert_eq!(st, 200, "unexpected response: {res}");
        let started_at = res["telemetry"]["started_at_ms"].as_u64().unwrap();
        assert!(
            started_at >= target_ms,
            "started_at_ms {started_at} preceded target_ms {target_ms}"
        );
    }

    #[test]
    fn trajectory_rejects_limit_and_step_violations() {
        let bad_step = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5] },
                { "t": 0.02, "q": [1.2, 0.0, 0.0, 0.0, 0.0, 0.5] }
            ]
        })
        .to_string();
        assert!(parse_trajectory(&bad_step).is_err());

        let bad_limit = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.0, "q": [3.0, 0.0, 0.0, 0.0, 0.0, 0.5] },
                { "t": 0.02, "q": [3.0, 0.0, 0.0, 0.0, 0.0, 0.5] }
            ]
        })
        .to_string();
        assert!(parse_trajectory(&bad_limit).is_err());

        // Client-supplied limits must never widen beyond the bounded hardware envelope.
        let widened_limit = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "limits": [[-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0]],
            "waypoints": [
                { "t": 0.0, "q": [3.0, 0.0, 0.0, 0.0, 0.0, 0.5] },
                { "t": 0.02, "q": [3.0, 0.0, 0.0, 0.0, 0.0, 0.5] }
            ]
        })
        .to_string();
        assert!(parse_trajectory(&widened_limit).is_err());

        // Bounded park-sag (-1.807 on motor 2) and custom FinRay (1.99 on motor 6) are accepted
        // when explicitly declared in `limits`, while exceeding the bounded margin still fails.
        let parked_ok = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "limits": [[-1.92, 1.92], [-1.807, 1.75], [-1.69, 1.69], [-1.66, 1.66], [-2.75, 2.85], [-0.18, 1.99]],
            "waypoints": [
                { "t": 0.0, "q": [0.0, -1.807, 1.67, 1.35, -1.56, 1.99] },
                { "t": 0.10, "q": [0.0, -1.75, 1.67, 1.35, -1.56, 1.50] }
            ]
        })
        .to_string();
        assert!(parse_trajectory(&parked_ok).is_ok());

        let unknown_id = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 7],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5] },
                { "t": 0.02, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5] }
            ]
        })
        .to_string();
        assert!(parse_trajectory(&unknown_id).is_err());
    }

    #[test]
    fn stop_on_idle_reports_false_and_rejects_when_locked() {
        let locked = mock_state(false, "secret");
        let (st, _) = route(&locked, &req("POST", "/stop", Some("secret"), ""));
        assert_eq!(st, 403);

        let open = mock_state(true, "secret");
        let (st, body) = route(&open, &req("POST", "/stop", Some("secret"), ""));
        assert_eq!(st, 200);
        assert_eq!(body["stopping"], false);
    }

    #[test]
    fn voltage_flags_parse_5v_variant_and_reject_invalid_bounds() {
        let defaults = HardwareArgs::default();
        assert!((defaults.min_voltage - 4.5).abs() < 1e-9);
        assert!((defaults.max_voltage - 6.5).abs() < 1e-9);

        let preset_12v: Vec<String> = vec!["--mock", "--voltage", "12v"]
            .into_iter()
            .map(String::from)
            .collect();
        let hw12 = parse_common_hw(&preset_12v).expect("parse --voltage 12v");
        assert!((hw12.min_voltage - 10.0).abs() < 1e-9);
        assert!((hw12.max_voltage - 13.0).abs() < 1e-9);
        let cfg12 = build_feetech_config(&hw12).expect("valid 12V config");
        assert!((cfg12.min_voltage_volts - 10.0).abs() < 1e-9);
        assert!((cfg12.max_voltage_volts - 13.0).abs() < 1e-9);

        let preset_74: Vec<String> = vec!["--mock", "--voltage=7.4V", "--min-voltage", "6.2"]
            .into_iter()
            .map(String::from)
            .collect();
        let hw74 = parse_common_hw(&preset_74).expect("parse --voltage=7.4V with override");
        assert!((hw74.min_voltage - 6.2).abs() < 1e-9);
        assert!((hw74.max_voltage - 8.5).abs() < 1e-9);

        let unknown: Vec<String> = vec!["--voltage", "24v"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(parse_common_hw(&unknown).is_err());

        let bad = HardwareArgs {
            mock: true,
            min_voltage: 7.0,
            max_voltage: 6.0,
            ..HardwareArgs::default()
        };
        assert!(build_feetech_config(&bad).is_err());
    }

    #[test]
    fn calibrate_math_eeprom_write_and_preflight_roundtrip() {
        use hebbian_so101::commissioning::{ARM_IDS, EncoderSweep, MOTOR_NAMES};

        // Simulate a wrapped joint sweep around 0/4095 (ref=50, sweeps 3900..50..600).
        let mut s0 = EncoderSweep::start(50).unwrap();
        for pos in [4050, 3900, 4050, 50, 300, 600] {
            s0.record(pos).unwrap();
        }
        let r0 = calibrate::compute_joint_calibration(1, MOTOR_NAMES[0], 50, s0, 0).unwrap();
        assert!(r0.centered_on_reference);
        assert_eq!(r0.range_min, 1801);
        assert_eq!(r0.range_max, 2597);
        // Verify rehomed(50) == 2047: (50 + 0 - homing_offset) mod 4096 == 2047
        assert_eq!((50 - r0.homing_offset).rem_euclid(4096), 2047);

        // Build all 6 joint calibrations and verify EEPROM write/readback + JSON + preflight.
        let mut results = Vec::with_capacity(6);
        results.push(r0);
        for idx in 1..6 {
            let mut sw = EncoderSweep::start(2047).unwrap();
            for pos in [1500, 2047, 2600] {
                sw.record(pos).unwrap();
            }
            results.push(
                calibrate::compute_joint_calibration(ARM_IDS[idx], MOTOR_NAMES[idx], 2047, sw, 0)
                    .unwrap(),
            );
        }
        let results_arr: [calibrate::JointCalibrationResult; 6] = results.try_into().unwrap();

        let hw_init = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg_init = build_feetech_config(&hw_init).unwrap();
        let mut bus = MockServoBus::from_config(&cfg_init, &[0.0; 6]);
        calibrate::write_and_verify_eeprom(&mut bus, &results_arr).unwrap();

        let tmp = std::env::temp_dir().join(format!("so101-cal-test-{}.json", std::process::id()));
        calibrate::save_calibration_json(&tmp, &results_arr).unwrap();
        let hw_cal = HardwareArgs {
            mock: false,
            calibration: Some(tmp.clone()),
            ..HardwareArgs::default()
        };
        let cfg_cal = build_feetech_config(&hw_cal).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let mut servos = Servos::new(bus, cfg_cal).unwrap();
        servos
            .preflight()
            .expect("preflight must pass after calibrate EEPROM + JSON commit");
    }

    #[test]
    fn gripper_calibration_anchors_closed_at_zero_rad() {
        let cal_json = serde_json::json!({
            "shoulder_pan":  { "id": 1, "drive_mode": 0, "homing_offset": 2039, "range_min": 788,  "range_max": 3306 },
            "shoulder_lift": { "id": 2, "drive_mode": 0, "homing_offset": 1817, "range_min": 866,  "range_max": 3228 },
            "elbow_flex":    { "id": 3, "drive_mode": 0, "homing_offset": 1859, "range_min": 952,  "range_max": 3143 },
            "wrist_flex":    { "id": 4, "drive_mode": 0, "homing_offset": -1203, "range_min": 882, "range_max": 3213 },
            "wrist_roll":    { "id": 5, "drive_mode": 0, "homing_offset": 679,  "range_min": 133,  "range_max": 3962 },
            "gripper":       { "id": 6, "drive_mode": 0, "homing_offset": 1674, "range_min": 1361, "range_max": 2734 }
        });
        let tmp = std::env::temp_dir().join(format!("so101-grip-cal-{}.json", std::process::id()));
        std::fs::write(&tmp, serde_json::to_string(&cal_json).unwrap()).unwrap();
        let hw = HardwareArgs {
            mock: false,
            calibration: Some(tmp.clone()),
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).expect("build_feetech_config with real calibration");
        let _ = std::fs::remove_file(&tmp);

        let grip_offset = cfg.gripper.as_ref().unwrap().motor.offset_radians;
        assert!((grip_offset - 1.05231).abs() < 1e-4, "unexpected grip_offset: {grip_offset}");

        let bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let mut servos = Servos::new(bus, cfg).unwrap();
        let fb0 = servos.read_feedback().unwrap();
        assert!(
            fb0.gripper_angle.unwrap().abs() < 0.005,
            "closed gripper must read ~0.0 rad, got {:?}",
            fb0.gripper_angle
        );

        servos.enable().unwrap();
        servos.command_gripper(0.0).unwrap();
        servos.command_gripper(1.5).unwrap();
        let fb_open = servos.read_feedback().unwrap();
        assert!(
            (fb_open.gripper_angle.unwrap() - 1.5).abs() < 0.005,
            "open gripper must read ~1.5 rad, got {:?}",
            fb_open.gripper_angle
        );

        let closed_near_mid = MotorCalibration {
            homing_offset: 0,
            range_min: 2035,
            range_max: 3507,
        };
        let off_mid = gripper_offset_from_calibration(&closed_near_mid);
        assert!((off_mid - 0.01841).abs() < 1e-4, "unexpected closed-near-mid offset: {off_mid}");
    }

    #[test]
    fn gripper_only_eeprom_write_and_readback_preserves_other_joints() {
        use hebbian_so101::commissioning::SetupBus;

        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0; 6]);
        SetupBus::write(&mut bus, 1, "homing_offset", 123).unwrap();
        SetupBus::write(&mut bus, 1, "min_position_limit", 777).unwrap();
        SetupBus::write(&mut bus, 1, "max_position_limit", 3333).unwrap();
        SetupBus::write(&mut bus, 1, "lock", 1).unwrap();
        SetupBus::write(&mut bus, 6, "lock", 1).unwrap();

        calibrate::write_and_verify_gripper_eeprom(&mut bus, 976, 1386, 2685)
            .expect("gripper-only EEPROM write");
        assert_eq!(SetupBus::read(&mut bus, &[6], "homing_offset").unwrap(), [976]);
        assert_eq!(SetupBus::read(&mut bus, &[6], "min_position_limit").unwrap(), [1386]);
        assert_eq!(SetupBus::read(&mut bus, &[6], "max_position_limit").unwrap(), [2685]);
        assert_eq!(SetupBus::read(&mut bus, &[6], "lock").unwrap(), [1]);
        // Motor 1 must remain completely untouched.
        assert_eq!(SetupBus::read(&mut bus, &[1], "homing_offset").unwrap(), [123]);
        assert_eq!(SetupBus::read(&mut bus, &[1], "min_position_limit").unwrap(), [777]);
        assert_eq!(SetupBus::read(&mut bus, &[1], "max_position_limit").unwrap(), [3333]);
    }

    #[test]
    fn sync_calibration_reads_all_six_eeprom_entries() {
        use hebbian_so101::commissioning::SetupBus;

        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0; 6]);
        SetupBus::write(&mut bus, 1, "homing_offset", 2039).unwrap();
        SetupBus::write(&mut bus, 1, "min_position_limit", 788).unwrap();
        SetupBus::write(&mut bus, 1, "max_position_limit", 3306).unwrap();
        SetupBus::write(&mut bus, 6, "homing_offset", 1674).unwrap();
        SetupBus::write(&mut bus, 6, "min_position_limit", 1386).unwrap();
        SetupBus::write(&mut bus, 6, "max_position_limit", 2685).unwrap();

        let map = calibrate::read_calibration_from_eeprom(&mut bus, None).unwrap();
        assert_eq!(map.len(), 6);
        assert_eq!(map["shoulder_pan"].homing_offset, 2039);
        assert_eq!(map["shoulder_pan"].range_min, 788);
        assert_eq!(map["shoulder_pan"].range_max, 3306);
        assert_eq!(map["gripper"].homing_offset, 1674);
        assert_eq!(map["gripper"].range_min, 1386);
        assert_eq!(map["gripper"].range_max, 2685);
    }

    #[test]
    fn teleop_start_setpoint_and_stop_work_on_mock() {
        let state = mock_state(true, "secret");
        for path in ["/teleop/start", "/teleop/setpoint", "/teleop/stop"] {
            let (st_m, _) = route(&state, &req("GET", path, Some("secret"), ""));
            assert_eq!(st_m, 405);
        }

        let (st, body) = route(
            &state,
            &req("POST", "/teleop/start", Some("secret"), r#"{"hz":50,"watchdog_ms":250,"max_step_rad":0.05}"#),
        );
        assert_eq!(st, 200);
        assert_eq!(body["ok"], true);
        assert_eq!(body["initial_q"].as_array().unwrap().len(), 6);

        // GET /pose while teleop is active must not deadlock on MockServoBus mutex
        let (st_pose, pose) = route(&state, &req("GET", "/pose", Some("secret"), ""));
        assert_eq!(st_pose, 200);
        assert_eq!(pose["q"].as_array().unwrap().len(), 6);

        let (st2, body2) = route(
            &state,
            &req("POST", "/teleop/setpoint", Some("secret"), r#"{"seq":1,"q":[0.1,0.0,0.0,0.0,0.0,0.6]}"#),
        );
        assert_eq!(st2, 200);
        assert_eq!(body2["dropped"], false);

        // Out-of-range joint angle must be rejected with 400
        let (st_oob, _) = route(
            &state,
            &req("POST", "/teleop/setpoint", Some("secret"), r#"{"seq":2,"q":[9.9,0.0,0.0,0.0,0.0,0.6]}"#),
        );
        assert_eq!(st_oob, 400);

        // Stale seq must be dropped cleanly
        let (st3, body3) = route(
            &state,
            &req("POST", "/teleop/setpoint", Some("secret"), r#"{"seq":1,"q":[0.2,0.0,0.0,0.0,0.0,0.6]}"#),
        );
        assert_eq!(st3, 200);
        assert_eq!(body3["dropped"], true);

        let (st4, body4) = route(&state, &req("POST", "/teleop/stop", Some("secret"), "{}"));
        assert_eq!(st4, 200);
        assert_eq!(body4["ok"], true);
        assert_eq!(body4["stopping"], true);

        // Stop joins the teleop thread, so an immediate restart must succeed (not 409)
        let (st5, body5) = route(
            &state,
            &req("POST", "/teleop/start", Some("secret"), r#"{"hz":50}"#),
        );
        assert_eq!(st5, 200);
        assert_eq!(body5["ok"], true);
        let (st6, _) = route(&state, &req("POST", "/teleop/stop", Some("secret"), "{}"));
        assert_eq!(st6, 200);
    }

    #[test]
    fn clamp_teleop_step_limits_per_tick_delta() {
        let prev = [0.0; 6];
        let target = [1.0, -1.0, 0.02, 0.0, 0.0, 0.5];
        let next = clamp_teleop_step(&prev, &target, 0.05);
        assert!((next[0] - 0.05).abs() < 1e-9);
        assert!((next[1] + 0.05).abs() < 1e-9);
        assert!((next[2] - 0.02).abs() < 1e-9);

        // Oversized max_step is unconditionally capped at MAX_TELEOP_STEP_RAD.
        let capped = clamp_teleop_step(&prev, &target, 10.0);
        assert!((capped[0] - MAX_TELEOP_STEP_RAD).abs() < 1e-9);
        assert!((capped[1] + MAX_TELEOP_STEP_RAD).abs() < 1e-9);
    }

    #[test]
    fn teleop_safety_kernel_caps_start_params_and_requires_explicit_seq() {
        let state = mock_state(true, "secret");
        // Attempt to widen watchdog_ms to 9000 and max_step_rad to 5.0 -> clamped to safety ceilings.
        let (st, body) = route(
            &state,
            &req("POST", "/teleop/start", Some("secret"), r#"{"hz":50,"watchdog_ms":9000,"max_step_rad":5.0}"#),
        );
        assert_eq!(st, 200);
        assert_eq!(body["watchdog_ms"].as_u64(), Some(MAX_TELEOP_WATCHDOG_MS));
        assert!((body["max_step_rad"].as_f64().unwrap() - MAX_TELEOP_STEP_RAD).abs() < 1e-9);

        // Missing or negative seq must be rejected with 400.
        for bad in [
            r#"{"q":[0.0,0.0,0.0,0.0,0.0,0.6]}"#,
            r#"{"seq":-1,"q":[0.0,0.0,0.0,0.0,0.0,0.6]}"#,
            r#"{"seq":"1","q":[0.0,0.0,0.0,0.0,0.0,0.6]}"#,
        ] {
            let (st_bad, _) = route(&state, &req("POST", "/teleop/setpoint", Some("secret"), bad));
            assert_eq!(st_bad, 400, "expected 400 for {bad}");
        }

        let (st_stop, _) = route(&state, &req("POST", "/teleop/stop", Some("secret"), "{}"));
        assert_eq!(st_stop, 200);
        assert!(!state.sessions.is_busy());

        // Raising hz to 100 must tighten per-tick step so rad/s stays <= MAX_TELEOP_VEL_RAD_S.
        let (st_100, body_100) = route(
            &state,
            &req("POST", "/teleop/start", Some("secret"), r#"{"hz":100,"max_step_rad":0.12}"#),
        );
        assert_eq!(st_100, 200);
        let step_100 = body_100["max_step_rad"].as_f64().unwrap();
        assert!(step_100 * 100.0 <= MAX_TELEOP_VEL_RAD_S + 1e-9);
        let (st_stop2, _) = route(&state, &req("POST", "/teleop/stop", Some("secret"), "{}"));
        assert_eq!(st_stop2, 200);

        // Single-writer bus safety: GET /pose must return 409 while a Play session is active.
        let (busy_guard, _) = state
            .sessions
            .try_start(SessionKind::Play, false, None)
            .expect("acquire play session");
        let (st_busy_pose, _) = route(&state, &req("GET", "/pose", Some("secret"), ""));
        assert_eq!(st_busy_pose, 409);
        busy_guard.finish();
    }

    #[test]
    fn shoulder_pan_sign_matches_urdf_convention() {
        let cfg = build_feetech_config(&HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        })
        .expect("mock config");
        let signs: Vec<i32> = cfg.joints.iter().map(|m| m.sign).collect();
        assert_eq!(signs, vec![1, 1, 1, 1, 1]);
        assert_eq!(cfg.gripper.as_ref().unwrap().motor.sign, 1);
    }

    #[test]
    fn http_header_limits_and_play_speed_fast_guards() {
        // Oversized unterminated request line must fail cleanly without OOM.
        let huge = vec![b'A'; http::MAX_HEADER_BYTES + 128];
        let mut reader = BufReader::new(std::io::Cursor::new(huge));
        assert!(read_request(&mut reader, MAX_BODY_BYTES).is_err());

        // Too many headers must fail cleanly.
        let mut raw = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..=http::MAX_HEADERS {
            raw.push_str(&format!("X-H-{i}: v\r\n"));
        }
        raw.push_str("\r\n");
        let mut reader2 = BufReader::new(std::io::Cursor::new(raw.into_bytes()));
        assert!(read_request(&mut reader2, MAX_BODY_BYTES).is_err());

        // Non-finite speed and fast=1 on non-mock hardware must return 400 and leave lifecycle idle.
        let state = mock_state(true, "secret");
        let body = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 20,
            "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5]},
                {"t": 0.5, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5]}
            ]
        })
        .to_string();
        let (st_nan, _) = route(&state, &req("POST", "/play?speed=NaN", Some("secret"), &body));
        assert_eq!(st_nan, 400);
        assert!(!state.sessions.is_busy());

        let mut hw_state = mock_state(true, "secret");
        hw_state.args.hw.mock = false;
        let (st_fast, _) = route(&hw_state, &req("POST", "/play?fast=1", Some("secret"), &body));
        assert_eq!(st_fast, 400);
        assert!(!hw_state.sessions.is_busy());
        let (st_speed, _) = route(&hw_state, &req("POST", "/play?speed=3.5", Some("secret"), &body));
        assert_eq!(st_speed, 400);
        assert!(!hw_state.sessions.is_busy());
    }

    fn mock_state_with_hw(
        allow_execute: bool,
        token: &str,
        hw: HardwareArgs,
        bus: MockServoBus,
    ) -> ServerState {
        ServerState::new_with_mock_bus(
            ServeArgs {
                listen: "127.0.0.1:0".into(),
                token: token.into(),
                allow_execute,
                allow_no_token: token.is_empty(),
                hw,
            },
            bus,
        )
        .expect("mock server state with custom bus")
    }

    fn mock_torque_states(state: &ServerState) -> Vec<(u8, bool)> {
        match &state.backend {
            Backend::Mock(lock) => lock.lock().unwrap_or_else(|e| e.into_inner()).bus().torque_states(),
            Backend::Hardware(_) => panic!("expected mock backend"),
        }
    }

    fn mock_counts(state: &ServerState) -> (usize, usize, usize) {
        match &state.backend {
            Backend::Mock(lock) => {
                let g = lock.lock().unwrap_or_else(|e| e.into_inner());
                (g.bus().enable_count, g.bus().release_count, g.bus().write_count)
            }
            Backend::Hardware(_) => panic!("expected mock backend"),
        }
    }

    fn long_traj_json(steps: usize, dt: f64, joint0_step: f64) -> String {
        let mut wps = Vec::with_capacity(steps);
        for i in 0..steps {
            let t = i as f64 * dt;
            let q0 = (i as f64 * joint0_step).clamp(-1.5, 1.5);
            wps.push(serde_json::json!({
                "t": t,
                "q": [q0, 0.0, 0.0, 0.0, 0.0, 0.8],
            }));
        }
        serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": wps,
        })
        .to_string()
    }

    #[test]
    fn p0_1_p0_3_stop_during_play_blocks_until_idle_and_torque_off() {
        let state = Arc::new(mock_state(true, "tok"));
        let body = long_traj_json(30, 0.02, 0.01); // 0.58 s paced trajectory

        let st_play = Arc::clone(&state);
        let play_body = body.clone();
        let play_handle = thread::spawn(move || {
            route(&st_play, &req("POST", "/play", Some("tok"), &play_body))
        });

        // Wait until playback reaches Active phase.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let h = health(&state);
            if h["session_phase"] == "active" {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(health(&state)["session_phase"], "active");

        // Fire two concurrent POST /stop calls: BOTH must block until Idle & torque off.
        let st_s1 = Arc::clone(&state);
        let st_s2 = Arc::clone(&state);
        let s1 = thread::spawn(move || route(&st_s1, &req("POST", "/stop", Some("tok"), "")));
        let s2 = thread::spawn(move || route(&st_s2, &req("POST", "/stop", Some("tok"), "")));

        let (code1, body1) = s1.join().unwrap();
        assert_eq!(code1, 200, "stop 1 failed: {body1}");
        assert!(!state.sessions.is_busy(), "must be Idle when stop 1 returns");
        assert!(
            mock_torque_states(&state).iter().all(|(_, on)| !*on),
            "all motors must be torque-off when stop 1 returns"
        );

        let (code2, body2) = s2.join().unwrap();
        assert_eq!(code2, 200, "stop 2 failed: {body2}");
        assert!(!state.sessions.is_busy());
        assert!(mock_torque_states(&state).iter().all(|(_, on)| !*on));

        let (play_code, play_res) = play_handle.join().unwrap();
        assert_eq!(play_code, 200, "unexpected play response: {play_res}");
        assert_eq!(play_res["stopped"], true);
        assert_eq!(play_res["executed"], false);
        assert_eq!(play_res["torque_released"], true);
    }

    #[test]
    fn p0_1_p0_3_stop_during_teleop_preflight_prevents_enable_and_blocks_until_idle() {
        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        // Delay each register read during preflight so POST /stop arrives while Starting.
        bus.read_delay = Some(Duration::from_millis(12));
        let state = Arc::new(mock_state_with_hw(true, "tok", hw, bus));

        let st_start = Arc::clone(&state);
        let start_handle = thread::spawn(move || {
            route(
                &st_start,
                &req("POST", "/teleop/start", Some("tok"), r#"{"hz":50}"#),
            )
        });

        // Wait until lifecycle enters Starting(Teleop).
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if health(&state)["session_phase"] == "starting" {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(health(&state)["session_phase"], "starting");

        let (stop_code, stop_body) = route(&state, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(stop_code, 200, "stop failed: {stop_body}");
        assert!(!state.sessions.is_busy());
        assert!(mock_torque_states(&state).iter().all(|(_, on)| !*on));

        let (start_code, _) = start_handle.join().unwrap();
        assert_eq!(start_code, 503, "aborted teleop start must return 503");
        let (enables, _, _) = mock_counts(&state);
        assert_eq!(enables, 0, "servos.enable() must NOT be called after stop during preflight");
    }

    #[test]
    fn p0_2_stay_enabled_releases_torque_on_stop_abort_and_idle_stop() {
        // 1. Clean play under --stay-enabled keeps torque ON; idle POST /stop releases it.
        let hw = HardwareArgs {
            mock: true,
            stay_enabled: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        let state = mock_state_with_hw(true, "tok", hw.clone(), bus);

        let (st, res) = route(
            &state,
            &req("POST", "/play?fast=1", Some("tok"), &sample_traj_json()),
        );
        assert_eq!(st, 200, "unexpected play response: {res}");
        assert_eq!(res["torque_released"], false);
        assert!(
            mock_torque_states(&state).iter().all(|(_, on)| *on),
            "clean stay-enabled completion should hold torque"
        );
        assert_eq!(health(&state)["torque_may_be_enabled"], true);

        let (st_stop, body_stop) = route(&state, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(st_stop, 200, "idle stay-enabled stop failed: {body_stop}");
        assert_eq!(body_stop["torque_released"], true);
        assert!(
            mock_torque_states(&state).iter().all(|(_, on)| !*on),
            "idle POST /stop must release torque under --stay-enabled"
        );
        assert_eq!(health(&state)["torque_may_be_enabled"], false);

        // 2. Mid-playback alarm abort under --stay-enabled MUST release torque.
        let mut alarm_bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        alarm_bus.set_mid_playback_alarm(2, 3, 0x04);
        let alarm_state = mock_state_with_hw(true, "tok", hw.clone(), alarm_bus);
        let (st_ab, body_ab) = route(
            &alarm_state,
            &req("POST", "/play?fast=1", Some("tok"), &sample_traj_json()),
        );
        assert_eq!(st_ab, 500, "mid-playback alarm must abort with 500: {body_ab}");
        assert_eq!(body_ab["torque_released"], true);
        assert!(
            mock_torque_states(&alarm_state).iter().all(|(_, on)| !*on),
            "alarm abort must release torque even with --stay-enabled"
        );

        // 3. Mid-playback POST /stop under --stay-enabled MUST release torque.
        let stop_bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        let stop_state = Arc::new(mock_state_with_hw(true, "tok", hw, stop_bus));
        let st_p = Arc::clone(&stop_state);
        let traj_body = long_traj_json(30, 0.02, 0.01);
        let play_h = thread::spawn(move || route(&st_p, &req("POST", "/play", Some("tok"), &traj_body)));
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && health(&stop_state)["session_phase"] != "active" {
            thread::sleep(Duration::from_millis(5));
        }
        let (code_s, _) = route(&stop_state, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(code_s, 200);
        let (code_p, res_p) = play_h.join().unwrap();
        assert_eq!(code_p, 200);
        assert_eq!(res_p["stopped"], true);
        assert_eq!(res_p["torque_released"], true);
        assert!(
            mock_torque_states(&stop_state).iter().all(|(_, on)| !*on),
            "stopped playback must release torque even with --stay-enabled"
        );
    }

    #[test]
    fn p0_4_start_pose_mismatch_aborts_and_releases_torque() {
        let hw = HardwareArgs {
            mock: true,
            stay_enabled: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        let mut servos = Servos::new(bus, cfg.clone()).unwrap();

        let far_traj_json = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.0, "q": [0.8, 0.0, 0.0, 0.0, 0.0, 0.8] },
                { "t": 0.2, "q": [0.9, 0.0, 0.0, 0.0, 0.0, 0.8] }
            ]
        })
        .to_string();
        let far_traj = parse_trajectory(&far_traj_json).unwrap();
        let stop = AtomicBool::new(false);
        let outcome =
            play_trajectory_on_servos(&mut servos, &far_traj, &hw, &stop, 1.0, false, None)
                .unwrap();
        assert!(!outcome.executed);
        assert!(outcome.torque_released);
        assert_eq!(servos.bus().enable_count, 0, "must not enable torque on bad start pose");
        assert!(servos.bus().release_count >= 1, "must explicitly release torque on abort");
        assert!(
            outcome
                .abort_reason
                .as_deref()
                .unwrap_or("")
                .contains("start pose mismatch"),
            "expected start pose mismatch abort, got {:?}",
            outcome.abort_reason
        );
        assert!(
            servos.bus().torque_states().iter().all(|(_, on)| !*on),
            "start pose abort must leave all motors torque-off"
        );

        // Also verify HTTP POST /play returns 500 on start pose mismatch.
        let state = mock_state(true, "tok");
        let (st, body) = route(&state, &req("POST", "/play?fast=1", Some("tok"), &far_traj_json));
        assert_eq!(st, 500, "expected 500 on start pose mismatch, got {body}");
        assert!(body["error"].as_str().unwrap_or("").contains("start pose mismatch"));
    }

    #[test]
    fn p0_4_speed_velocity_slew_clamp_and_following_error_abort() {
        assert!(validate_play_speed(2.1, false).is_err());
        assert!(validate_play_speed(2.0, false).is_ok());
        assert!(validate_play_speed(5.0, true).is_ok());
        assert!(validate_play_speed(5.1, true).is_err());

        // Speed scaling that pushes velocity past MAX_PLAY_VEL_RAD_S (6.0 rad/s) must be rejected.
        let state = mock_state(true, "tok");
        let fast_at_2x = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.8] },
                { "t": 0.1, "q": [0.4, 0.0, 0.0, 0.0, 0.0, 0.8] }
            ]
        })
        .to_string();
        let (st_2x, _) = route(&state, &req("POST", "/play?fast=1&speed=2.0", Some("tok"), &fast_at_2x));
        assert_eq!(st_2x, 400, "4 rad/s at speed=2.0 = 8 rad/s > 6.0 must return 400");

        // Direct slew clamp verification.
        let clamped = clamp_play_step(&[0.0; 6], &[1.0, -1.0, 0.05, 0.0, 0.0, 0.8], 0.12).unwrap();
        assert!((clamped[0] - 0.12).abs() < 1e-9);
        assert!((clamped[1] + 0.12).abs() < 1e-9);
        assert!((clamped[2] - 0.05).abs() < 1e-9);
        assert!(clamp_play_step(&[0.0; 6], &[f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0], 0.12).is_err());

        // Persistent arm following error must abort playback and release torque.
        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        bus.freeze_motor(2, true);
        let mut servos = Servos::new(bus, cfg).unwrap();

        let mut wps = Vec::new();
        for i in 0..25 {
            let q1 = (i as f64 * 0.05).min(1.0);
            wps.push(serde_json::json!({
                "t": i as f64 * 0.02,
                "q": [0.0, q1, 0.0, 0.0, 0.0, 0.8],
            }));
        }
        let traj = parse_trajectory(
            &serde_json::json!({
                "format": "rebot-joint-trajectory",
                "ids": [1, 2, 3, 4, 5, 6],
                "control_hz": 50,
                "waypoints": wps,
            })
            .to_string(),
        )
        .unwrap();
        let stop = AtomicBool::new(false);
        let outcome =
            play_trajectory_on_servos(&mut servos, &traj, &hw, &stop, 1.0, false, None).unwrap();
        assert!(!outcome.executed);
        assert!(outcome.torque_released);
        assert!(
            outcome
                .abort_reason
                .as_deref()
                .unwrap_or("")
                .contains("following error"),
            "expected following error abort, got {:?}",
            outcome.abort_reason
        );
        assert!(servos.bus().torque_states().iter().all(|(_, on)| !*on));
    }

    #[test]
    fn p0_5_trajectory_enforces_canonical_ids_dt_velocity_and_time_bounds() {
        // Reordered / non-canonical ids must be rejected.
        for bad_ids in [vec![5, 4, 3, 2, 1], vec![1, 2, 3, 4, 6], vec![1, 2, 3, 4, 6, 5]] {
            let raw = serde_json::json!({
                "format": "rebot-joint-trajectory",
                "ids": bad_ids,
                "control_hz": 50,
                "waypoints": [
                    { "t": 0.0, "q": vec![0.0; bad_ids.len()] },
                    { "t": 0.1, "q": vec![0.0; bad_ids.len()] }
                ]
            })
            .to_string();
            assert!(parse_trajectory(&raw).is_err(), "must reject non-canonical ids {bad_ids:?}");
        }

        // Duplicate / sub-1e-4 dt must be rejected.
        for bad_t1 in [0.0, 5e-5] {
            let raw = serde_json::json!({
                "format": "rebot-joint-trajectory",
                "ids": [1, 2, 3, 4, 5],
                "control_hz": 50,
                "waypoints": [
                    { "t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0] },
                    { "t": bad_t1, "q": [0.0, 0.0, 0.0, 0.0, 0.0] }
                ]
            })
            .to_string();
            assert!(parse_trajectory(&raw).is_err(), "must reject dt={bad_t1}");
        }

        // Exceeding MAX_PLAY_VEL_RAD_S (6.0 rad/s) must be rejected.
        let too_fast = serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0] },
                { "t": 0.02, "q": [0.25, 0.0, 0.0, 0.0, 0.0] }
            ]
        })
        .to_string();
        assert!(parse_trajectory(&too_fast).is_err());

        // Timestamp > 3600 s or < 0 s must be rejected.
        for bad_t in [-0.1, 3600.1] {
            let raw = serde_json::json!({
                "format": "rebot-joint-trajectory",
                "ids": [1, 2, 3, 4, 5],
                "control_hz": 50,
                "waypoints": [
                    { "t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0] },
                    { "t": bad_t, "q": [0.0, 0.0, 0.0, 0.0, 0.0] }
                ]
            })
            .to_string();
            assert!(parse_trajectory(&raw).is_err(), "must reject timestamp {bad_t}");
        }
    }

    #[test]
    fn p0_6_raii_guards_recover_from_panic_and_validate_gripper_stall() {
        let state = mock_state(true, "tok");
        let (session_guard, _) = state
            .sessions
            .try_start(SessionKind::Play, false, None)
            .unwrap();
        assert!(state.sessions.is_busy());

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _session_guard = session_guard;
            let Backend::Mock(ref lock) = state.backend else {
                unreachable!();
            };
            let mut servos = lock.lock().unwrap();
            let mut tg = TorqueGuard::new_armed(&mut *servos, None);
            tg.servos().enable().unwrap();
            assert!(tg.servos().bus().torque_states().iter().all(|(_, on)| *on));
            panic!("simulated runtime panic while torque is enabled");
        }));
        assert!(panicked.is_err());
        // Both guards must have unwound cleanly: torque OFF and lifecycle Idle!
        assert!(!state.sessions.is_busy(), "SessionGuard must reset lifecycle to Idle on panic");
        assert!(
            mock_torque_states(&state).iter().all(|(_, on)| !*on),
            "TorqueGuard must release torque on panic unwind"
        );

        // Validate hw.gripper_stall_s finite in [0.0, 10.0].
        for bad in ["-0.1", "10.5", "NaN", "inf"] {
            let argv = vec!["--mock".into(), "--gripper-stall".into(), bad.into()];
            assert!(parse_common_hw(&argv).is_err(), "must reject --gripper-stall {bad}");
        }
        assert!(parse_common_hw(&["--mock".into(), "--gripper-stall=0.0".into()]).is_ok());
        assert!(parse_common_hw(&["--mock".into(), "--gripper-stall=10.0".into()]).is_ok());

        // Signal handler installation succeeds on Unix.
        install_signal_handlers().expect("install SIGINT/SIGTERM handlers");
    }

    #[test]
    fn p0_7_partial_enable_rollback_and_release_failure_500_latch() {
        // 1. Partial enable failure (motor 3 fails after motors 1 & 2 energize) rolls back via TorqueGuard.
        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        bus.set_fail_enable_at(Some(3));
        let mut servos = Servos::new(bus, cfg.clone()).unwrap();
        let traj = parse_trajectory(&sample_traj_json()).unwrap();
        let stop = AtomicBool::new(false);
        let err = play_trajectory_on_servos(&mut servos, &traj, &hw, &stop, 1.0, false, None)
            .expect_err("partial enable must return error");
        assert!(format!("{err:#}").contains("enable"));
        assert!(
            servos.bus().torque_states().iter().all(|(_, on)| !*on),
            "TorqueGuard must release partially enabled motors 1 & 2"
        );
        assert!(servos.bus().release_count >= 1);

        // 2. Torque release failure on POST /play returns 500, latches GET /health, blocks new /play,
        //    and returns 500 from POST /stop.
        let mut bad_rel_bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        bad_rel_bus.set_fail_release(true);
        let state = mock_state_with_hw(true, "tok", hw.clone(), bad_rel_bus);

        let (st_play, body_play) = route(
            &state,
            &req("POST", "/play?fast=1", Some("tok"), &sample_traj_json()),
        );
        assert_eq!(st_play, 500, "torque release failure must return 500: {body_play}");
        assert_eq!(body_play["torque_released"], false);

        let (st_h, body_h) = route(&state, &req("GET", "/health", None, ""));
        assert_eq!(st_h, 200);
        assert_eq!(body_h["ok"], false);
        assert_eq!(body_h["torque_release_failed"], true);
        assert!(body_h["torque_release_error"].as_str().is_some());

        // New play blocked with 503 while torque_release_failed is latched.
        let (st_blocked, _) = route(
            &state,
            &req("POST", "/play?fast=1", Some("tok"), &sample_traj_json()),
        );
        assert_eq!(st_blocked, 503);

        // POST /stop also fails with 500 because bus still fails release.
        let (st_stop, body_stop) = route(&state, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(st_stop, 500, "POST /stop must return 500 on release failure: {body_stop}");
        assert_eq!(body_stop["torque_released"], false);

        // 3. Teleop + POST /stop with fail_release returns 500 and latches health.
        let mut teleop_bad_bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]);
        teleop_bad_bus.set_fail_release(true);
        let t_state = mock_state_with_hw(true, "tok", hw, teleop_bad_bus);
        let (st_ts, _) = route(&t_state, &req("POST", "/teleop/start", Some("tok"), r#"{"hz":50}"#));
        assert_eq!(st_ts, 200);
        let (st_tstop, body_tstop) = route(&t_state, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(st_tstop, 500, "teleop stop release failure must return 500: {body_tstop}");
        assert_eq!(health(&t_state)["torque_release_failed"], true);
    }

    #[test]
    fn p0_8_calibrate_safety_invariants() {
        use hebbian_so101::calibration::LerobotMotorCalibration;
        use hebbian_so101::commissioning::{EncoderSweep, MOTOR_NAMES, SetupBus};

        // 1. Arm joint 1..5 whose reference cannot anchor at 2047 without spilling [0, 4095] must fail.
        let mut wide = EncoderSweep::start(1000).unwrap();
        wide.record(2000).unwrap();
        wide.record(3000).unwrap();
        wide.record(3500).unwrap();
        // base_shift = 2047 - 1000 = +1047 -> rmax = 4547 >= 4096 -> must bail on arm joint 1.
        assert!(
            calibrate::compute_joint_calibration(1, MOTOR_NAMES[0], 1000, wide, 0).is_err(),
            "arm joint must refuse non-zero model_offset_radians fallback"
        );

        // 2. Exact ref_homing == -2048 edge case nudges by ±1 tick and stays centered_on_reference.
        let mut edge_sweep = EncoderSweep::start(4095).unwrap();
        edge_sweep.record(3500).unwrap();
        edge_sweep.record(4095).unwrap();
        let edge_res =
            calibrate::compute_joint_calibration(1, MOTOR_NAMES[0], 4095, edge_sweep, 0).unwrap();
        assert!(edge_res.centered_on_reference);
        assert!((-2047..=2047).contains(&edge_res.homing_offset));

        // 3. EncoderSweep::record error (ambiguous 2048-tick half-turn jump) surfaces immediately.
        let mut sweeps = [
            EncoderSweep::start(1000).unwrap(),
            EncoderSweep::start(2047).unwrap(),
            EncoderSweep::start(2047).unwrap(),
            EncoderSweep::start(2047).unwrap(),
            EncoderSweep::start(2047).unwrap(),
            EncoderSweep::start(2047).unwrap(),
        ];
        assert!(
            calibrate::record_sweep_sample(&mut sweeps, &[3048, 2047, 2047, 2047, 2047, 2047])
                .is_err(),
            "ambiguous half-turn jump must surface error"
        );

        // 4. Out-of-range voltage bails.
        assert!(calibrate::check_bus_voltages(&[50, 50, 50, 50, 50, 40], 4.5, 6.5).is_err());
        assert!(calibrate::check_bus_voltages(&[50, 50, 50, 50, 50, 70], 4.5, 6.5).is_err());
        assert!(calibrate::check_bus_voltages(&[50, 50, 50, 50, 50, 55], 4.5, 6.5).is_ok());

        // 5. calibrate_gripper_from_radians_on_bus verifies homing_offset match and bus voltage.
        let hw = HardwareArgs {
            mock: true,
            ..HardwareArgs::default()
        };
        let cfg = build_feetech_config(&hw).unwrap();
        let mut bus = MockServoBus::from_config(&cfg, &[0.0; 6]);
        SetupBus::write(&mut bus, 6, "homing_offset", 500).unwrap();
        let mismatched = LerobotMotorCalibration {
            id: 6,
            drive_mode: 0,
            homing_offset: 123,
            range_min: 1400,
            range_max: 2700,
        };
        assert!(
            calibrate::calibrate_gripper_from_radians_on_bus(&mut bus, &mismatched, 0.0, 1.4, 4.5, 6.5)
                .is_err(),
            "mismatched gripper homing_offset must fail"
        );
        let matched = LerobotMotorCalibration {
            homing_offset: 500,
            ..mismatched
        };
        bus.set_voltage_tenths(6, 35); // 3.5V under-voltage
        assert!(
            calibrate::calibrate_gripper_from_radians_on_bus(&mut bus, &matched, 0.0, 1.4, 4.5, 6.5)
                .is_err(),
            "out-of-range motor 6 voltage must fail"
        );
        bus.set_voltage_tenths(6, 55);
        assert!(
            calibrate::calibrate_gripper_from_radians_on_bus(&mut bus, &matched, 0.0, 1.4, 4.5, 6.5)
                .is_ok()
        );

        // 6. sync_calibration_on_bus validates before overwriting calibration.json.
        let tmp = std::env::temp_dir().join(format!("so101-sync-val-{}.json", std::process::id()));
        let sentinel = "{\"sentinel\": true}\n";
        std::fs::write(&tmp, sentinel).unwrap();
        // Force validator failure; existing file must stay untouched (note: parse existing fails unless valid map).
        let valid_existing = serde_json::json!({
            "shoulder_pan":  { "id": 1, "drive_mode": 0, "homing_offset": 0, "range_min": 100, "range_max": 3995 },
            "shoulder_lift": { "id": 2, "drive_mode": 0, "homing_offset": 0, "range_min": 100, "range_max": 3995 },
            "elbow_flex":    { "id": 3, "drive_mode": 0, "homing_offset": 0, "range_min": 100, "range_max": 3995 },
            "wrist_flex":    { "id": 4, "drive_mode": 0, "homing_offset": 0, "range_min": 100, "range_max": 3995 },
            "wrist_roll":    { "id": 5, "drive_mode": 0, "homing_offset": 0, "range_min": 100, "range_max": 3995 },
            "gripper":       { "id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 100, "range_max": 3995 }
        })
        .to_string();
        std::fs::write(&tmp, &valid_existing).unwrap();
        let sync_res = calibrate::sync_calibration_on_bus(&mut bus, &tmp, false, |_staged| {
            bail!("simulated config validation failure")
        });
        assert!(sync_res.is_err());
        assert_eq!(
            std::fs::read_to_string(&tmp).unwrap(),
            valid_existing,
            "failed sync validation must not overwrite calibration.json"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn p1_1_http_two_phase_auth_chunked_rejection_loopback_and_stop_slots() {
        use std::io::{Read, Write};

        // 1. Refuse --allow-no-token + --allow-execute on non-loopback listen address.
        let non_loopback = ServeArgs {
            listen: "0.0.0.0:8082".into(),
            token: String::new(),
            allow_execute: true,
            allow_no_token: true,
            hw: HardwareArgs {
                mock: true,
                ..HardwareArgs::default()
            },
        };
        assert!(validate_serve_args(&non_loopback).is_err());

        let loopback = ServeArgs {
            listen: "127.0.0.1:8082".into(),
            ..non_loopback.clone()
        };
        assert!(validate_serve_args(&loopback).is_ok());
        assert!(is_loopback_listen("[::1]:8082"));
        assert!(is_loopback_listen("localhost:8082"));
        assert!(!is_loopback_listen("192.168.1.20:8082"));

        // 2. Live TCP two-phase handler tests (chunked 501, duplicate Content-Length 400,
        //    unauthorized huge body immediate 401, reserved stop slots when normal slots full).
        let state = Arc::new(mock_state(true, "secret"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let send_raw = |raw: &str| -> String {
            let st = Arc::clone(&state);
            let l = listener.try_clone().unwrap();
            let srv = thread::spawn(move || {
                let (stream, _) = l.accept().unwrap();
                handle_stream(stream, &st);
            });
            let mut client = TcpStream::connect(addr).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            client.write_all(raw.as_bytes()).unwrap();
            client.flush().unwrap();
            let mut resp = String::new();
            let _ = client.read_to_string(&mut resp);
            srv.join().unwrap();
            resp
        };

        // Transfer-Encoding: chunked -> 501
        let r_chunked = send_raw(
            "POST /play HTTP/1.1\r\nHost: localhost\r\nX-Rebot-Token: secret\r\nTransfer-Encoding: chunked\r\n\r\n",
        );
        assert!(r_chunked.starts_with("HTTP/1.1 501 "), "expected 501, got {r_chunked}");

        // Conflicting duplicate Content-Length -> 400
        let r_dup = send_raw(
            "POST /play HTTP/1.1\r\nHost: localhost\r\nX-Rebot-Token: secret\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\n",
        );
        assert!(r_dup.starts_with("HTTP/1.1 400 "), "expected 400, got {r_dup}");

        // Unauthorized request advertising huge body returns 401 immediately without waiting for body!
        let t0 = Instant::now();
        let r_unauth = send_raw(
            "POST /play HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50000000\r\n\r\n",
        );
        assert!(r_unauth.starts_with("HTTP/1.1 401 "), "expected 401, got {r_unauth}");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "unauth check must reject before reading body"
        );

        // Saturate all normal connection slots -> GET /pose returns 503, POST /stop STILL gets 200!
        let mut held = Vec::new();
        while let Some(g) = state.connections.try_acquire_normal() {
            held.push(g);
        }
        assert_eq!(held.len(), MAX_NORMAL_CONNECTIONS);

        let r_pose = send_raw("GET /pose HTTP/1.1\r\nHost: localhost\r\nX-Rebot-Token: secret\r\n\r\n");
        assert!(r_pose.starts_with("HTTP/1.1 503 "), "normal request must get 503 when saturated: {r_pose}");

        let r_stop = send_raw("POST /stop HTTP/1.1\r\nHost: localhost\r\nX-Rebot-Token: secret\r\nContent-Length: 0\r\n\r\n");
        assert!(r_stop.starts_with("HTTP/1.1 200 "), "POST /stop must bypass normal cap via reserved slots: {r_stop}");

        let r_tstop = send_raw("POST /teleop/stop HTTP/1.1\r\nHost: localhost\r\nX-Rebot-Token: secret\r\nContent-Length: 2\r\n\r\n{}");
        assert!(r_tstop.starts_with("HTTP/1.1 200 "), "POST /teleop/stop must bypass normal cap: {r_tstop}");
        drop(held);
    }

    #[test]
    fn p1_2_stop_during_start_at_ms_wait_aborts_without_enabling_torque() {
        let state = Arc::new(mock_state(true, "tok"));
        let target_ms = unix_now_ms() + 400;
        let path = format!("/play?fast=1&start_at_ms={target_ms}");
        let body = sample_traj_json();

        let st_p = Arc::clone(&state);
        let play_h = thread::spawn(move || route(&st_p, &req("POST", &path, Some("tok"), &body)));

        // Wait until the play request is in the start_at_ms wait (Starting phase).
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline && !state.sessions.is_busy() {
            thread::sleep(Duration::from_millis(5));
        }
        thread::sleep(Duration::from_millis(30));

        let (st_stop, _) = route(&state, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(st_stop, 200);

        let (st_play, res_play) = play_h.join().unwrap();
        assert_eq!(st_play, 200, "unexpected play response: {res_play}");
        assert_eq!(res_play["stopped"], true);
        assert_eq!(res_play["executed"], false);
        assert_eq!(res_play["telemetry"]["ticks"], 0);
        let (enables, _, _) = mock_counts(&state);
        assert_eq!(enables, 0, "stopping during start_at_ms wait must never enable torque");
    }

    #[test]
    fn p1_4_teleop_rt_rechecks_limits_clears_active_on_fault_and_guards_spurious_wakeups() {
        // 1. Spurious Condvar wakeups must NOT accelerate the teleop RT loop beyond its configured period.
        let state = mock_state(true, "tok");
        let (st, _) = route(
            &state,
            &req("POST", "/teleop/start", Some("tok"), r#"{"hz":20,"watchdog_ms":250}"#),
        );
        assert_eq!(st, 200);
        let ticks_before = state.teleop.lock().unwrap().tick_count;
        for _ in 0..20 {
            state.teleop_wake.notify_all();
            thread::sleep(Duration::from_millis(1));
        }
        let ticks_after = state.teleop.lock().unwrap().tick_count;
        // At 20 Hz (50 ms/tick), ~20 ms elapsed should execute at most 1-2 ticks,
        // NOT 20 ticks from spurious wakeups!
        assert!(
            ticks_after.saturating_sub(ticks_before) <= 3,
            "spurious wakeups accelerated teleop loop: {} ticks in ~20 ms",
            ticks_after.saturating_sub(ticks_before)
        );

        // 2. Corrupting q_target directly with NaN/OOB must be caught by RT loop, immediately
        //    clearing s.active = false, latching s.fault, and releasing torque.
        {
            let mut s = state.teleop.lock().unwrap();
            s.q_target[0] = f64::NAN;
            s.last_rx = Instant::now();
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && state.sessions.is_busy() {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!state.sessions.is_busy(), "RT invalid target must terminate teleop session");
        {
            let s = state.teleop.lock().unwrap();
            assert!(!s.active, "s.active must be cleared on RT fault");
            assert!(
                s.fault.as_deref().unwrap_or("").contains("rejected invalid"),
                "expected RT target validation fault, got {:?}",
                s.fault
            );
        }
        assert!(
            mock_torque_states(&state).iter().all(|(_, on)| !*on),
            "RT fault must release torque"
        );
    }

    #[test]
    fn r2_p0_p1_shutdown_latch_pose_overlap_and_final_waypoint_stay_enabled_stop() {
        // 1. begin_shutdown() must reject new Play/Teleop/Pose starts with 503 while allowing IdleRelease.
        let state = mock_state(true, "tok");
        state.sessions.begin_shutdown();
        let valid_traj = r#"{"format":"rebot-joint-trajectory","ids":[1,2,3,4,5,6],"control_hz":50,"waypoints":[{"t":0.0,"q":[0,0,0,0,0,0]},{"t":0.1,"q":[0.02,0,0,0,0,0]}]}"#;
        let (st_play, _) = route(&state, &req("POST", "/play", Some("tok"), valid_traj));
        assert_eq!(st_play, 503);
        let (st_teleop, _) = route(&state, &req("POST", "/teleop/start", Some("tok"), "{}"));
        assert_eq!(st_teleop, 503);
        let (st_pose, _) = route(&state, &req("GET", "/pose", Some("tok"), ""));
        assert_eq!(st_pose, 503);
        let (st_stop, _) = perform_stop(&state, true);
        assert_eq!(st_stop, 200, "IdleRelease must still succeed after begin_shutdown");

        // 2. POST /stop overlapping read-only GET /pose while torque_release_failed is latched
        //    must fall through to IdleRelease and actually release torque + clear the latch.
        let state2 = Arc::new(mock_state(true, "tok"));
        {
            let mut lc = state2.sessions.state.lock().unwrap();
            lc.torque_release_failed = Some("transient serial glitch".into());
            lc.torque_may_be_enabled = true;
        }
        let (pose_guard, _) = state2
            .sessions
            .try_start(SessionKind::Pose, true, None)
            .expect("Pose allowed when torque_release_failed");
        let state2_bg = Arc::clone(&state2);
        let stop_h = thread::spawn(move || perform_stop(&state2_bg, false));
        thread::sleep(Duration::from_millis(20));
        pose_guard.finish();
        let (st_rec, res_rec) = stop_h.join().unwrap();
        assert_eq!(
            st_rec, 200,
            "stop overlapping Pose must fall through to IdleRelease: {res_rec}"
        );
        assert_eq!(res_rec["torque_released"], true);
        let lc_after = state2.sessions.state.lock().unwrap();
        assert!(lc_after.torque_release_failed.is_none());
        assert!(!lc_after.torque_may_be_enabled);
        drop(lc_after);

        // 3. Signal arriving before final disarm under --stay-enabled must release torque.
        let state3 = mock_state(true, "tok");
        let mut hw = state3.args.hw.clone();
        hw.stay_enabled = true;
        let stop_flag = Arc::new(AtomicBool::new(true));
        let traj = trajectory::parse_trajectory(
            r#"{
              "format": "rebot-joint-trajectory",
              "ids": [1, 2, 3, 4, 5, 6],
              "control_hz": 50,
              "waypoints": [
                {"t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                {"t": 0.04, "q": [0.02, 0.0, 0.0, 0.0, 0.0, 0.0]}
              ]
            }"#,
        )
        .unwrap();
        let Backend::Mock(ref mock_servos) = state3.backend else {
            panic!("expected mock backend");
        };
        let out = {
            let mut servos = mock_servos.lock().unwrap();
            play_trajectory_on_servos_inner(
                &mut servos,
                &traj,
                &hw,
                &stop_flag,
                1.0,
                false,
                None,
                None,
                None,
            )
            .unwrap()
        };
        assert!(out.stopped);
        assert!(out.torque_released);
        assert!(mock_torque_states(&state3).iter().all(|(_, on)| !*on));
    }

    #[test]
    fn r3_p0_so101_stop_idle_release_teleop_init_fault_and_paced_no_surge() {
        let mut hw = HardwareArgs::default();
        hw.mock = true;
        let cfg = build_feetech_config(&hw).unwrap();

        // 1a. POST /stop when Idle with torque_may_be_enabled=false (e.g. post-SIGKILL restart
        //     while hardware servos still have torque_enable=1) must actively disable all servos.
        let mut bus1 = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        bus1.force_torque_enabled(true);
        let state1 = mock_state_with_hw(true, "tok", hw.clone(), bus1);
        assert!(mock_torque_states(&state1).iter().all(|(_, on)| *on));
        let (st1, body1) = route(&state1, &req("POST", "/stop", Some("tok"), ""));
        assert_eq!(st1, 200, "POST /stop idle release must succeed: {body1}");
        assert_eq!(body1["torque_released"], true);
        assert!(
            mock_torque_states(&state1).iter().all(|(_, on)| !*on),
            "POST /stop must de-energize servos left on from before restart"
        );

        // 1b. POST /stop overlapping GET /pose before any play must still fall through to
        //     IdleRelease and de-energize servos.
        let mut bus1b = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        bus1b.force_torque_enabled(true);
        let state1b = Arc::new(mock_state_with_hw(true, "tok", hw.clone(), bus1b));
        let (pose_guard, _) = state1b
            .sessions
            .try_start(SessionKind::Pose, true, None)
            .expect("Pose session starts");
        let state1b_bg = Arc::clone(&state1b);
        let h_stop = thread::spawn(move || perform_stop(&state1b_bg, false));
        thread::sleep(Duration::from_millis(20));
        pose_guard.finish();
        let (st1b, body1b) = h_stop.join().unwrap();
        assert_eq!(st1b, 200, "POST /stop overlapping Pose must succeed: {body1b}");
        assert_eq!(body1b["torque_released"], true);
        assert!(
            mock_torque_states(&state1b).iter().all(|(_, on)| !*on),
            "POST /stop overlapping Pose must actively release torque"
        );

        // 2. Post-enable servo alarm in initial_fb.fault must abort POST /teleop/start with
        //    503 and release torque immediately (never returning 200 OK).
        let mut bus2 = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        bus2.alarm_after_enable = Some((1, 0x04));
        let state2 = mock_state_with_hw(true, "tok", hw.clone(), bus2);
        let (st2, body2) = route(
            &state2,
            &req("POST", "/teleop/start", Some("tok"), r#"{"hz":50,"watchdog_ms":500}"#),
        );
        assert_eq!(
            st2, 503,
            "POST /teleop/start must fail closed with 503 on post-enable initial_fb.fault: {body2}"
        );
        assert!(
            mock_torque_states(&state2).iter().all(|(_, on)| !*on),
            "failed teleop start must release torque"
        );

        // 3. Paced playback after a mid-trajectory serial stall must NOT burst fallen-behind
        //    waypoints back-to-back faster than eff_dt (no catch-up velocity surge).
        let mut bus3 = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        bus3.one_shot_stall = Some(Duration::from_millis(120));
        let mut servos3 = Servos::new(bus3, cfg).unwrap();
        let stop_flag3 = Arc::new(AtomicBool::new(false));
        let traj3 = trajectory::parse_trajectory(
            r#"{
              "format": "rebot-joint-trajectory",
              "ids": [1, 2, 3, 4, 5, 6],
              "control_hz": 25,
              "waypoints": [
                {"t": 0.00, "q": [0.00, 0.0, 0.0, 0.0, 0.0, 0.0]},
                {"t": 0.04, "q": [0.04, 0.0, 0.0, 0.0, 0.0, 0.0]},
                {"t": 0.08, "q": [0.08, 0.0, 0.0, 0.0, 0.0, 0.0]},
                {"t": 0.12, "q": [0.12, 0.0, 0.0, 0.0, 0.0, 0.0]},
                {"t": 0.16, "q": [0.16, 0.0, 0.0, 0.0, 0.0, 0.0]}
              ]
            }"#,
        )
        .unwrap();
        let out = play_trajectory_on_servos_inner(
            &mut servos3,
            &traj3,
            &hw,
            &stop_flag3,
            1.0,
            true,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(out.executed && !out.stopped && out.torque_released);
        let write_times = &servos3.bus().goal_write_times;
        assert_eq!(write_times.len(), 5);
        for i in 1..write_times.len() {
            let gap = write_times[i].saturating_duration_since(write_times[i - 1]);
            assert!(
                gap >= Duration::from_millis(32),
                "waypoint {i} compressed to {gap:?} (< 32ms for eff_dt=40ms) after serial stall"
            );
        }
    }

    #[test]
    fn r4_p0_so101_stop_overlapping_failed_play_and_teleop_startup() {
        let mut hw = HardwareArgs::default();
        hw.mock = true;
        let cfg = build_feetech_config(&hw).unwrap();

        for kind in [SessionKind::Play, SessionKind::Teleop] {
            let mut bus = MockServoBus::from_config(&cfg, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            bus.force_torque_enabled(true);
            let state = Arc::new(mock_state_with_hw(true, "tok", hw.clone(), bus));
            assert!(mock_torque_states(&state).iter().all(|(_, on)| *on));

            // Simulate Play/Teleop in Starting phase (e.g. open/preflight failing before TorqueGuard)
            let (guard, _) = state
                .sessions
                .try_start(kind, true, None)
                .expect("session starts");
            let state_bg = Arc::clone(&state);
            let h_stop = thread::spawn(move || perform_stop(&state_bg, false));
            thread::sleep(Duration::from_millis(20));
            // Finish without confirming torque release (simulating failed open/preflight or unwind).
            guard.finish();
            let (st, body) = h_stop.join().unwrap();
            assert_eq!(
                st, 200,
                "POST /stop overlapping failed {kind:?} startup must succeed via IdleRelease: {body}"
            );
            assert_eq!(body["torque_released"], true);
            assert!(
                mock_torque_states(&state).iter().all(|(_, on)| !*on),
                "POST /stop overlapping failed {kind:?} startup must actively de-energize all servos"
            );
        }
    }
}
