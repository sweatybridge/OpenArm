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
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use hebbian_so101::calibration::load_calibration_path;
use hebbian_so101::config::{
    FeetechConfig, FeetechGripper, FeetechMotor, Gains, MotorCalibration,
};
use hebbian_so101::driver::{SerialBus, ServoBus, Servos};
use hebbian_so101::servo_registers::{RETURN_DELAY_TIME, position_gains};
use hebbian_so101::settings::{FeetechSettings, Sign};
use hebbian_so101::setup::So101Joint;

use crate::http::{MAX_BODY_BYTES, Request, constant_time_eq, read_request, write_json_response};
use crate::mock_bus::MockServoBus;
use crate::trajectory::{Trajectory, load_trajectory, parse_trajectory};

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
const GRIPPER_STALL_PROGRESS_RAD: f64 = 0.025;
const MAX_START_AHEAD_MS: u64 = 30_000;
const MAX_START_STALE_MS: u64 = 5_000;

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
        if stall_s <= 0.0 || self.latched_angle.is_some() {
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
                        let dwell = Duration::from_secs_f64(stall_s.max(GRIPPER_STALL_MIN_S));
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

/// Build a validated `FeetechConfig` either from a real LeRobot calibration JSON
/// or from a neutral zero-centered mock calibration for offline validation.
fn build_feetech_config(hw: &HardwareArgs) -> anyhow::Result<FeetechConfig> {
    if !hw.min_voltage.is_finite()
        || !hw.max_voltage.is_finite()
        || hw.min_voltage <= 0.0
        || hw.min_voltage >= hw.max_voltage
    {
        bail!(
            "invalid voltage limits: min_voltage ({}) must be > 0 and < max_voltage ({})",
            hw.min_voltage,
            hw.max_voltage
        );
    }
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

#[derive(Debug, Clone)]
struct PlayOutcome {
    executed: bool,
    stopped: bool,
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

fn play_trajectory_on_servos<B: ServoBus>(
    servos: &mut Servos<B>,
    traj: &Trajectory,
    hw: &HardwareArgs,
    stop_flag: &AtomicBool,
    speed_scale: f64,
    pace_realtime: bool,
    start_at_ms: Option<u64>,
) -> anyhow::Result<PlayOutcome> {
    let has_gripper = traj.ids.len() == 6;
    servos.preflight().context("SO-101 preflight failed")?;
    servos.enable().context("SO-101 enable failed")?;

    let mut stopped = false;
    let wait_started = Instant::now();
    if let Some(target_ms) = start_at_ms {
        while unix_now_ms() < target_ms {
            if stop_flag.load(Ordering::SeqCst) {
                stopped = true;
                break;
            }
            let rem_ms = target_ms.saturating_sub(unix_now_ms());
            thread::sleep(Duration::from_millis(rem_ms.min(2).max(1)));
        }
    }
    let start_wait_ms = wait_started.elapsed().as_millis() as u64;
    let started_at_ms = unix_now_ms();
    let started = Instant::now();
    let t0 = traj.raw.waypoints[0].t;
    let speed = if speed_scale.is_finite() {
        speed_scale.clamp(0.1, 5.0)
    } else {
        1.0
    };
    let mut abort_reason: Option<String> = None;
    let mut samples: Vec<serde_json::Value> = Vec::new();
    let mut gripper_contacts: Vec<serde_json::Value> = Vec::new();
    let mut gripper_stall = GripperStallTracker::default();
    let mut prev_gripper_cmd: Option<f64> = None;
    let mut max_err_rad: f64 = 0.0;
    let mut ticks: usize = 0;

    let sample_stride = (traj.raw.waypoints.len() / 120).max(1);

    for (idx, wp) in traj.raw.waypoints.iter().enumerate() {
        if stop_flag.load(Ordering::SeqCst) {
            stopped = true;
            break;
        }
        if pace_realtime && idx > 0 {
            let target_elapsed = Duration::from_secs_f64(((wp.t - t0) / speed).max(0.0));
            while let Some(rem) = target_elapsed.checked_sub(started.elapsed()) {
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

        if let Err(err) = servos.command(&wp.q[..5]) {
            abort_reason = Some(format!("command failed at waypoint {idx}: {err:#}"));
            break;
        }

        if has_gripper {
            let raw_grip = wp.q[5];
            // Release latch once trajectory commands opening again (increasing angle).
            let effective_grip = gripper_stall.effective_command(raw_grip);
            if let Err(err) = servos.command_gripper(effective_grip) {
                abort_reason = Some(format!("gripper command failed at waypoint {idx}: {err:#}"));
                break;
            }
            prev_gripper_cmd = Some(raw_grip);
        }

        let fb = match servos.read_feedback() {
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
                "q_cmd": wp.q,
                "q_meas": q_meas,
                "load_pct": fb.efforts,
                "voltage_v": fb.voltages_volts,
                "temp_c": fb.temperatures_celsius,
                "fault": fault,
            }));
            abort_reason = Some(format!("servo fault at waypoint {idx}: {fault}"));
            break;
        }

        // Track arm following error.
        for (cmd, meas) in wp.q[..5].iter().zip(&fb.positions) {
            max_err_rad = max_err_rad.max((cmd - meas).abs());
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

        ticks += 1;
        if idx == 0 || idx + 1 == traj.raw.waypoints.len() || idx % sample_stride == 0 {
            let mut q_meas = fb.positions.clone();
            if let Some(g) = fb.gripper_angle {
                q_meas.push(g);
            }
            samples.push(serde_json::json!({
                "t": wp.t,
                "q_cmd": wp.q,
                "q_meas": q_meas,
                "load_pct": fb.efforts,
                "voltage_v": fb.voltages_volts,
                "temp_c": fb.temperatures_celsius,
            }));
        }
    }

    if !hw.stay_enabled {
        let _ = servos.release();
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
        "gripper_contacts": gripper_contacts,
        "samples": samples,
    });

    if let Some(reason) = abort_reason {
        return Ok(PlayOutcome {
            executed: false,
            stopped,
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
) -> anyhow::Result<()> {
    if let Err(err) = servos.preflight().context("SO-101 teleop preflight failed") {
        if let Some(tx) = ready_tx {
            let _ = tx.send(Err(format!("{err:#}")));
        }
        return Err(err);
    }
    if let Err(err) = servos.enable().context("SO-101 teleop enable failed") {
        if let Some(tx) = ready_tx {
            let _ = tx.send(Err(format!("{err:#}")));
        }
        return Err(err);
    }

    let initial_fb = match servos.read_feedback().context("SO-101 initial feedback failed") {
        Ok(fb) => fb,
        Err(err) => {
            let _ = servos.release();
            if let Some(tx) = ready_tx {
                let _ = tx.send(Err(format!("{err:#}")));
            }
            return Err(err);
        }
    };
    let mut q_seed = [0.0; 6];
    for (i, v) in initial_fb.positions.iter().take(5).enumerate() {
        q_seed[i] = *v;
    }
    if let Some(g) = initial_fb.gripper_angle {
        q_seed[5] = g;
    }
    let (hz, watchdog_ms, max_step_rad) = {
        let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.stop_requested || stop_flag.load(Ordering::SeqCst) {
            drop(s);
            let _ = servos.release();
            if let Some(tx) = ready_tx {
                let _ = tx.send(Err("SO-101 teleop aborted during startup".into()));
            }
            return Ok(());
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
        let _ = tx.send(Ok(q_seed));
    }

    let period = Duration::from_secs_f64(1.0 / hz as f64);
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
            let next = clamp_teleop_step(&s.q_cmd, &desired, max_step_rad);
            s.q_cmd = next;
            (next, next[5])
        };

        if let Err(err) = servos.command(&q_next[..5]) {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(format!("teleop command failed: {err:#}"));
            break;
        }
        let effective_grip = gripper_stall.effective_command(raw_grip);
        if let Err(err) = servos.command_gripper(effective_grip) {
            let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
            s.fault = Some(format!("teleop gripper command failed: {err:#}"));
            break;
        }

        match servos.read_feedback() {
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
                    s.fault = Some(fault);
                    break;
                }
            }
            Err(err) => {
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                s.fault = Some(format!("teleop feedback failed: {err:#}"));
                break;
            }
        }

        if let Some(rem) = period.checked_sub(tick_start.elapsed()) {
            let s = slot.lock().unwrap_or_else(|e| e.into_inner());
            if s.active && !s.stop_requested && !stop_flag.load(Ordering::SeqCst) {
                let _ = wake.wait_timeout(s, rem);
            }
        }
    }

    // Always release torque on teleop exit (stop/E-Stop, fault, or idle timeout),
    // even when --stay-enabled is configured for agent-mode playback.
    let _ = servos.release();
    let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
    s.active = false;
    Ok(())
}

enum Backend {
    Mock(Arc<Mutex<Servos<MockServoBus>>>),
    Hardware(FeetechConfig),
}

struct ServerState {
    args: ServeArgs,
    started: Instant,
    playing: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    teleop: Arc<Mutex<TeleopSlot>>,
    teleop_wake: Arc<Condvar>,
    teleop_thread: Mutex<Option<thread::JoinHandle<()>>>,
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
            playing: Arc::new(AtomicBool::new(false)),
            stop_flag: Arc::new(AtomicBool::new(false)),
            teleop: Arc::new(Mutex::new(TeleopSlot::default())),
            teleop_wake: Arc::new(Condvar::new()),
            teleop_thread: Mutex::new(None),
            backend,
        })
    }
}

fn authorised(state: &ServerState, request: &Request) -> bool {
    if state.args.token.is_empty() {
        return true;
    }
    let provided = request
        .headers
        .get("x-rebot-token")
        .map(String::as_str)
        .unwrap_or("");
    constant_time_eq(provided.as_bytes(), state.args.token.as_bytes())
}

fn health(state: &ServerState) -> serde_json::Value {
    serde_json::json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "arm_kind": "so101",
        "port": state.args.hw.port,
        "mock": state.args.hw.mock,
        "can_up": state.args.hw.mock || Path::new(&state.args.hw.port).exists(),
        "allow_execute": state.args.allow_execute,
        "gripper_force": state.args.hw.gripper_force,
        "gripper_stall_s": state.args.hw.gripper_stall_s,
        "min_voltage_v": state.args.hw.min_voltage,
        "max_voltage_v": state.args.hw.max_voltage,
        "playing": state.playing.load(Ordering::SeqCst),
        "teleop_active": state.teleop.lock().unwrap_or_else(|e| e.into_inner()).active,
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
    if state
        .playing
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return (
            409,
            serde_json::json!({
                "ok": false,
                "error": "arm bus is busy (playback or teleop transition in progress)",
            }),
        );
    }
    struct PlayingGuard<'a>(&'a AtomicBool);
    impl Drop for PlayingGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }
    let _bus_guard = PlayingGuard(&state.playing);
    let res = match &state.backend {
        Backend::Mock(lock) => {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            dump_pose_from_servos(&mut *guard)
        }
        Backend::Hardware(cfg) => {
            Servos::<SerialBus>::open(cfg.clone()).and_then(|mut s| dump_pose_from_servos(&mut s))
        }
    };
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
    let start_at_ms = match request.query.get("start_at_ms") {
        Some(raw) if !raw.trim().is_empty() => match validate_start_at_ms(raw) {
            Ok(ms) => Some(ms),
            Err((code, msg)) => {
                return (code, serde_json::json!({ "ok": false, "error": msg }));
            }
        },
        _ => None,
    };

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

    if state
        .playing
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return (
            409,
            serde_json::json!({
                "ok": false,
                "error": "a trajectory is already playing; POST /stop first",
            }),
        );
    }
    if let Some(prev) = state
        .teleop_thread
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        let _ = prev.join();
    }
    state.stop_flag.store(false, Ordering::SeqCst);

    let speed: f64 = match request.query.get("speed") {
        Some(raw) if !raw.trim().is_empty() => match raw.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && (0.1..=5.0).contains(&v) => {
                if !state.args.hw.mock && v > 2.0 {
                    state.playing.store(false, Ordering::SeqCst);
                    return (
                        400,
                        serde_json::json!({
                            "ok": false,
                            "error": "speed above 2.0 is only permitted in --mock mode",
                        }),
                    );
                }
                v
            }
            _ => {
                state.playing.store(false, Ordering::SeqCst);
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
    let fast_requested = request
        .query
        .get("fast")
        .map(|v| v == "1" || v == "true")
        .unwrap_or(false);
    if fast_requested && !state.args.hw.mock {
        state.playing.store(false, Ordering::SeqCst);
        return (
            400,
            serde_json::json!({
                "ok": false,
                "error": "fast=1 unpaced playback is only permitted in --mock mode",
            }),
        );
    }
    let pace_realtime = !fast_requested;

    let outcome = match &state.backend {
        Backend::Mock(lock) => {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            play_trajectory_on_servos(
                &mut *guard,
                &traj,
                &state.args.hw,
                &state.stop_flag,
                speed,
                pace_realtime,
                start_at_ms,
            )
        }
        Backend::Hardware(cfg) => Servos::<SerialBus>::open(cfg.clone()).and_then(|mut s| {
            play_trajectory_on_servos(
                &mut s,
                &traj,
                &state.args.hw,
                &state.stop_flag,
                speed,
                pace_realtime,
                start_at_ms,
            )
        }),
    };
    state.playing.store(false, Ordering::SeqCst);

    match outcome {
        Ok(res) if res.abort_reason.is_none() => (
            200,
            serde_json::json!({
                "ok": true,
                "executed": res.executed,
                "stopped": res.stopped,
                "output": res.output,
                "telemetry": res.telemetry,
            }),
        ),
        Ok(res) => {
            let reason = res.abort_reason.unwrap_or_else(|| "playback aborted".to_owned());
            eprintln!("POST /play aborted: {reason}");
            (
                500,
                serde_json::json!({
                    "ok": false,
                    "executed": false,
                    "stopped": res.stopped,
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

fn handle_stop(state: &ServerState) -> (u16, serde_json::Value) {
    if !state.args.allow_execute {
        return (
            403,
            serde_json::json!({
                "ok": false,
                "error": "execution is disabled: start so101-edge serve with --allow-execute",
            }),
        );
    }
    let was_playing = state.playing.load(Ordering::SeqCst);
    {
        let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
        s.active = false;
        s.stop_requested = true;
        state.teleop_wake.notify_all();
    }
    state.stop_flag.store(true, Ordering::SeqCst);
    let joined_teleop = {
        let handle = state
            .teleop_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(h) = handle {
            let _ = h.join();
            true
        } else {
            false
        }
    };
    (
        200,
        serde_json::json!({
            "ok": true,
            "stopping": was_playing || joined_teleop,
        }),
    )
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

    if state
        .playing
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return (
            409,
            serde_json::json!({
                "ok": false,
                "error": "a trajectory or teleop session is already active; POST /stop first",
            }),
        );
    }
    if let Some(prev) = state
        .teleop_thread
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        let _ = prev.join();
    }
    state.stop_flag.store(false, Ordering::SeqCst);
    {
        let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
        *s = TeleopSlot {
            active: false,
            stop_requested: false,
            hz,
            watchdog_ms,
            max_step_rad,
            ..TeleopSlot::default()
        };
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<[f64; 6], String>>(1);
    let playing = Arc::clone(&state.playing);
    let stop_flag = Arc::clone(&state.stop_flag);
    let wake = Arc::clone(&state.teleop_wake);
    let slot = Arc::clone(&state.teleop);
    let hw = state.args.hw.clone();
    let handle = match &state.backend {
        Backend::Mock(lock) => {
            let lock = Arc::clone(lock);
            thread::spawn(move || {
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                if let Err(err) = teleop_loop_on_servos(
                    &mut *guard,
                    &hw,
                    &slot,
                    &stop_flag,
                    &wake,
                    Some(ready_tx.clone()),
                ) {
                    let msg = format!("{err:#}");
                    let _ = ready_tx.send(Err(msg.clone()));
                    let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                    s.fault = Some(msg);
                    s.active = false;
                }
                playing.store(false, Ordering::SeqCst);
            })
        }
        Backend::Hardware(cfg) => {
            let cfg = cfg.clone();
            thread::spawn(move || {
                let res = Servos::<SerialBus>::open(cfg).and_then(|mut s| {
                    teleop_loop_on_servos(&mut s, &hw, &slot, &stop_flag, &wake, Some(ready_tx.clone()))
                });
                if let Err(err) = res {
                    let msg = format!("{err:#}");
                    let _ = ready_tx.send(Err(msg.clone()));
                    let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                    s.fault = Some(msg);
                    s.active = false;
                }
                playing.store(false, Ordering::SeqCst);
            })
        }
    };
    // Register handle BEFORE waiting on bring-up so a concurrent POST /stop
    // always joins the thread and never returns 200 while servos are still live.
    *state.teleop_thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);

    match ready_rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(initial_q)) => {
            let aborted = state.teleop.lock().unwrap_or_else(|e| e.into_inner()).stop_requested
                || state.stop_flag.load(Ordering::SeqCst);
            if aborted {
                if let Some(h) = state
                    .teleop_thread
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                {
                    let _ = h.join();
                }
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
            if let Some(h) = state
                .teleop_thread
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = h.join();
            }
            (
                503,
                serde_json::json!({
                    "ok": false,
                    "error": msg,
                }),
            )
        }
        Err(_) => {
            {
                let mut s = state.teleop.lock().unwrap_or_else(|e| e.into_inner());
                s.active = false;
                s.stop_requested = true;
                state.teleop_wake.notify_all();
            }
            state.stop_flag.store(true, Ordering::SeqCst);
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
    if request.path == "/health" {
        return if request.method == "GET" {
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
    match (request.method.as_str(), request.path.as_str()) {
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

const MAX_CONNECTIONS: usize = 32;
static LIVE_CONNECTIONS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct ConnectionGuard;
impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        LIVE_CONNECTIONS.fetch_sub(1, Ordering::SeqCst);
    }
}

fn run_serve(args: ServeArgs) -> anyhow::Result<()> {
    if args.token.is_empty() && !args.allow_no_token {
        bail!("refusing to serve without --token (or pass --allow-no-token for local/mock use)");
    }
    let state = Arc::new(ServerState::new(args.clone())?);
    let listener = TcpListener::bind(&args.listen)
        .with_context(|| format!("cannot bind {}", args.listen))?;
    eprintln!(
        "so101-edge listening on {} (mock={}, allow_execute={})",
        args.listen, args.hw.mock, args.allow_execute
    );
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(err) => {
                eprintln!("accept error: {err}");
                continue;
            }
        };
        if LIVE_CONNECTIONS.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
            LIVE_CONNECTIONS.fetch_sub(1, Ordering::SeqCst);
            eprintln!("http: connection limit reached, dropping request");
            continue;
        }
        let state = Arc::clone(&state);
        thread::spawn(move || {
            let _guard = ConnectionGuard;
            let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
            let mut reader = BufReader::new(match stream.try_clone() {
                Ok(c) => c,
                Err(_) => return,
            });
            let (status, payload) = match read_request(&mut reader, MAX_BODY_BYTES) {
                Ok(req) => route(&state, &req),
                Err(err) => {
                    let msg = format!("{err:#}");
                    let code = if msg.starts_with("body too large") { 413 } else { 400 };
                    (code, serde_json::json!({ "ok": false, "error": msg }))
                }
            };
            let _ = write_json_response(&mut stream, status, &payload);
        });
    }
    Ok(())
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
            let stop = AtomicBool::new(false);
            let outcome = if hw.mock {
                let mut servos =
                    Servos::new(MockServoBus::from_config(&cfg, &traj.raw.waypoints[0].q), cfg)?;
                play_trajectory_on_servos(&mut servos, &traj, &hw, &stop, 1.0, false, None)?
            } else {
                let mut servos = Servos::<SerialBus>::open(cfg)?;
                play_trajectory_on_servos(&mut servos, &traj, &hw, &stop, 1.0, true, None)?
            };
            if let Some(reason) = outcome.abort_reason {
                bail!("{reason}");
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
            calibrate::run_sync_calibration_from_eeprom(&hw.port, &cal_path, dry_run)?;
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
        Request {
            method: method.into(),
            path: p.into(),
            query,
            headers,
            body: body.as_bytes().to_vec(),
        }
    }

    fn sample_traj_json() -> String {
        serde_json::json!({
            "format": "rebot-joint-trajectory",
            "ids": [1, 2, 3, 4, 5, 6],
            "control_hz": 50,
            "waypoints": [
                { "t": 0.00, "q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.8] },
                { "t": 0.02, "q": [0.1, -0.1, 0.1, 0.05, 0.0, 0.6] },
                { "t": 0.04, "q": [0.2, -0.2, 0.2, 0.10, 0.0, 0.4] },
                { "t": 0.06, "q": [0.2, -0.2, 0.2, 0.10, 0.0, 0.1] }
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
                { "t": 0.02, "q": [0.0, -1.75, 1.67, 1.35, -1.56, 1.50] }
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
        assert!(!state.playing.load(Ordering::SeqCst));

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

        // Single-writer bus safety: GET /pose must return 409 while playing=true and teleop is not active.
        state.playing.store(true, Ordering::SeqCst);
        let (st_busy_pose, _) = route(&state, &req("GET", "/pose", Some("secret"), ""));
        assert_eq!(st_busy_pose, 409);
        state.playing.store(false, Ordering::SeqCst);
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

        // Non-finite speed and fast=1 on non-mock hardware must return 400 and release playing lock.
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
        assert!(!state.playing.load(Ordering::SeqCst));

        let mut hw_state = mock_state(true, "secret");
        hw_state.args.hw.mock = false;
        let (st_fast, _) = route(&hw_state, &req("POST", "/play?fast=1", Some("secret"), &body));
        assert_eq!(st_fast, 400);
        assert!(!hw_state.playing.load(Ordering::SeqCst));
        let (st_speed, _) = route(&hw_state, &req("POST", "/play?speed=3.5", Some("secret"), &body));
        assert_eq!(st_speed, 400);
        assert!(!hw_state.playing.load(Ordering::SeqCst));
    }
}
