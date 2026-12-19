//! Interactive torque-off calibration and servo register commissioning for SO-101.
//!
//! Guides the operator through:
//!   1. Ensuring torque is OFF on all 6 servos (IDs 1..6)
//!   2. Capturing the neutral midpoint/zero pose (`2047` ticks = `0.0 rad`)
//!   3. Sweeping each joint by hand across its full safe physical range (wrap-safe via
//!      `hebbian_so101::commissioning::EncoderSweep`)
//!   4. Writing `homing_offset`, `min_position_limit`, `max_position_limit`, and
//!      `hebbian_so101::servo_registers` (PID gains, return delay, acceleration,
//!      gripper torque/current ceilings) into servo EEPROM with full readback verification
//!   5. Atomically saving the LeRobot-format calibration JSON (default `/etc/so101/calibration.json`)

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use hebbian_so101::calibration::{LerobotMotorCalibration, STS3215_RESOLUTION};
use hebbian_so101::commissioning::{ARM_IDS, EncoderSweep, MOTOR_NAMES, SetupBus};
use hebbian_so101::driver::SerialBus;
use hebbian_so101::servo_registers::{
    GRIPPER_MAX_TORQUE_LIMIT, GRIPPER_PROTECTION_CURRENT, MAXIMUM_ACCELERATION, RETURN_DELAY_TIME,
    position_gains,
};
use hebbian_so101::settings::Sign;
use hebbian_so101::setup::So101Joint;

const HALF_REVOLUTION: i64 = STS3215_RESOLUTION / 2;
const ENCODER_MIDPOINT: i64 = HALF_REVOLUTION - 1; // 2047
const MIN_SWEEP_STEPS: i64 = 100; // ~8.8 deg minimum travel to guard against missed joints

#[derive(Debug, Clone)]
pub struct CalibrateArgs {
    pub port: String,
    pub out: PathBuf,
    pub dry_run: bool,
    pub yes: bool,
    pub min_voltage: f64,
    pub max_voltage: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JointCalibrationResult {
    pub id: u8,
    pub name: &'static str,
    pub homing_offset: i64,
    pub range_min: i64,
    pub range_max: i64,
    pub centered_on_reference: bool,
}

/// Compute `(homing_offset, range_min, range_max)` from a captured reference pose
/// and unwrapped sweep bounds.
///
/// Prefers anchoring the reference pose at `2047` (`0.0 rad`) so the URDF zero pose
/// matches the operator's physical reference pose. If the swept travel would spill
/// outside `[0, 4095]` when anchored at `reference`, falls back to centering the
/// swept interval via `EncoderSweep::estimate`.
pub fn compute_joint_calibration(
    id: u8,
    name: &'static str,
    reference: i64,
    sweep: EncoderSweep,
    prior_homing: i64,
) -> Result<JointCalibrationResult> {
    ensure!(
        sweep.maximum - sweep.minimum >= MIN_SWEEP_STEPS,
        "motor {id} ({name}) moved only {} ticks (< {MIN_SWEEP_STEPS}); sweep the joint across its full range",
        sweep.maximum - sweep.minimum
    );

    let shift = ENCODER_MIDPOINT - reference;
    let ref_min = sweep.minimum + shift;
    let ref_max = sweep.maximum + shift;
    let ref_homing = (prior_homing - shift + HALF_REVOLUTION).rem_euclid(STS3215_RESOLUTION)
        - HALF_REVOLUTION;

    if ref_min >= 0 && ref_max < STS3215_RESOLUTION && (-ENCODER_MIDPOINT..=ENCODER_MIDPOINT).contains(&ref_homing) {
        return Ok(JointCalibrationResult {
            id,
            name,
            homing_offset: ref_homing,
            range_min: ref_min,
            range_max: ref_max,
            centered_on_reference: true,
        });
    }

    let est = sweep.estimate(prior_homing, Sign::Positive, 0.0)?;
    Ok(JointCalibrationResult {
        id,
        name,
        homing_offset: est.homing_offset,
        range_min: est.range_min,
        range_max: est.range_max,
        centered_on_reference: false,
    })
}

pub fn calibration_map(results: &[JointCalibrationResult]) -> BTreeMap<String, LerobotMotorCalibration> {
    results
        .iter()
        .map(|r| {
            (
                r.name.to_owned(),
                LerobotMotorCalibration {
                    id: r.id,
                    drive_mode: 0,
                    homing_offset: r.homing_offset,
                    range_min: r.range_min,
                    range_max: r.range_max,
                },
            )
        })
        .collect()
}

fn read_six(bus: &mut impl SetupBus, register: &str) -> Result<[i64; 6]> {
    let vals = bus.read(&ARM_IDS, register)?;
    vals.try_into()
        .map_err(|v: Vec<i64>| anyhow::anyhow!("expected 6 replies for {register}, got {}", v.len()))
}

fn ensure_torque_disabled(bus: &mut impl SetupBus) -> Result<()> {
    let torque = read_six(bus, "torque_enable")?;
    for (idx, &val) in torque.iter().enumerate() {
        if val != 0 {
            bus.write(ARM_IDS[idx], "torque_enable", 0)?;
        }
    }
    let check = read_six(bus, "torque_enable")?;
    ensure!(
        check == [0; 6],
        "failed to disable torque on all 6 servos: {check:?}"
    );
    Ok(())
}

/// Write calibration + `hebbian-so101` commissioning registers to servo EEPROM
/// and verify every register via readback, always restoring EEPROM lock afterwards.
pub fn write_and_verify_eeprom(
    bus: &mut impl SetupBus,
    results: &[JointCalibrationResult; 6],
) -> Result<()> {
    ensure_torque_disabled(bus)?;
    let prev_lock = read_six(bus, "lock")?;

    // Unlock EEPROM on all 6 servos.
    for (idx, &id) in ARM_IDS.iter().enumerate() {
        if prev_lock[idx] != 0 {
            bus.write(id, "lock", 0)?;
        }
    }
    ensure!(read_six(bus, "lock")? == [0; 6], "EEPROM did not unlock on all servos");

    let write_res = (|| -> Result<()> {
        let mut expected_homing = [0i64; 6];
        let mut expected_min = [0i64; 6];
        let mut expected_max = [0i64; 6];
        let mut expected_p = [0i64; 6];
        let mut expected_i = [0i64; 6];
        let mut expected_d = [0i64; 6];

        for (idx, r) in results.iter().enumerate() {
            let id = r.id;
            let gains = position_gains(So101Joint::ALL[idx]);
            expected_homing[idx] = r.homing_offset;
            expected_min[idx] = r.range_min;
            expected_max[idx] = r.range_max;
            expected_p[idx] = i64::from(gains.proportional);
            expected_i[idx] = i64::from(gains.integral);
            expected_d[idx] = i64::from(gains.derivative);

            bus.write(id, "operating_mode", 0)?;
            bus.write(id, "return_delay_time", i64::from(RETURN_DELAY_TIME))?;
            bus.write(id, "maximum_acceleration", i64::from(MAXIMUM_ACCELERATION))?;
            bus.write(id, "p_coefficient", expected_p[idx])?;
            bus.write(id, "i_coefficient", expected_i[idx])?;
            bus.write(id, "d_coefficient", expected_d[idx])?;
            bus.write(id, "homing_offset", r.homing_offset)?;
            bus.write(id, "min_position_limit", r.range_min)?;
            bus.write(id, "max_position_limit", r.range_max)?;
            if idx == 5 {
                bus.write(id, "max_torque_limit", i64::from(GRIPPER_MAX_TORQUE_LIMIT))?;
                bus.write(id, "protection_current", i64::from(GRIPPER_PROTECTION_CURRENT))?;
            }
        }

        // Verify readback of every critical register.
        let checks: [(&str, [i64; 6]); 9] = [
            ("operating_mode", [0; 6]),
            ("return_delay_time", [i64::from(RETURN_DELAY_TIME); 6]),
            ("maximum_acceleration", [i64::from(MAXIMUM_ACCELERATION); 6]),
            ("p_coefficient", expected_p),
            ("i_coefficient", expected_i),
            ("d_coefficient", expected_d),
            ("homing_offset", expected_homing),
            ("min_position_limit", expected_min),
            ("max_position_limit", expected_max),
        ];
        for (reg, want) in checks {
            let got = read_six(bus, reg)?;
            ensure!(
                got == want,
                "EEPROM readback mismatch for {reg}: wrote {want:?}, read {got:?}"
            );
        }
        let grip_torque = bus.read(&[6], "max_torque_limit")?;
        ensure!(
            grip_torque == [i64::from(GRIPPER_MAX_TORQUE_LIMIT)],
            "EEPROM readback mismatch for gripper max_torque_limit: {grip_torque:?}"
        );
        let grip_curr = bus.read(&[6], "protection_current")?;
        ensure!(
            grip_curr == [i64::from(GRIPPER_PROTECTION_CURRENT)],
            "EEPROM readback mismatch for gripper protection_current: {grip_curr:?}"
        );
        Ok(())
    })();

    // Always re-lock EEPROM.
    let mut lock_err: Option<anyhow::Error> = None;
    for &id in &ARM_IDS {
        if let Err(err) = bus.write(id, "lock", 1) {
            if lock_err.is_none() {
                lock_err = Some(err);
            }
        }
    }
    if let Err(err) = write_res {
        return Err(err);
    }
    if let Some(err) = lock_err {
        return Err(err).context("calibration succeeded but restoring EEPROM lock failed");
    }
    ensure!(read_six(bus, "lock")? == [1; 6], "EEPROM did not re-lock on all servos");
    Ok(())
}

pub fn save_calibration_json(path: &Path, results: &[JointCalibrationResult]) -> Result<()> {
    let map = calibration_map(results);
    let body = serde_json::to_string_pretty(&map)? + "\n";
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create directory {}", parent.display()))?;
        }
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, body.as_bytes())
        .with_context(|| format!("cannot write temporary calibration file {}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .with_context(|| format!("cannot move {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

fn wait_enter(prompt: &str) -> Result<()> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    Ok(())
}

pub fn run_calibrate(args: &CalibrateArgs) -> Result<()> {
    println!("SO-101 interactive calibration (torque OFF)");
    println!("  port: {}", args.port);
    println!("  out:  {}", args.out.display());
    if args.dry_run {
        println!("  mode: DRY RUN (no EEPROM or file writes)");
    }

    let mut bus = SerialBus::open(&args.port, &ARM_IDS)
        .with_context(|| format!("cannot open SO-101 serial bus at {}", args.port))?;
    ensure_torque_disabled(&mut bus)?;

    let prior_homing = read_six(&mut bus, "homing_offset")?;
    let voltages = read_six(&mut bus, "present_voltage")?;
    let volts_v: Vec<f64> = voltages.iter().map(|v| (*v as f64) / 10.0).collect();
    println!("Detected all 6 servos (torque OFF). Bus voltages (V): {volts_v:?}");
    if volts_v
        .iter()
        .any(|v| !(*v >= args.min_voltage && *v <= args.max_voltage))
    {
        println!(
            "WARNING: voltage outside configured {:.1}..{:.1} V window (check --voltage 5v|7.4v|12v).",
            args.min_voltage, args.max_voltage
        );
    }

    println!();
    println!("Step 1/2 — Reference (zero) pose:");
    println!("  Hold the SO-101 in its neutral midpoint pose (all joints centered, gripper half-open).");
    wait_enter("  Press Enter to capture reference pose...")?;

    let ref_pos = read_six(&mut bus, "present_position")?;
    println!("Captured reference positions (ticks): {ref_pos:?}");

    let mut sweeps: [EncoderSweep; 6] = [
        EncoderSweep::start(ref_pos[0])?,
        EncoderSweep::start(ref_pos[1])?,
        EncoderSweep::start(ref_pos[2])?,
        EncoderSweep::start(ref_pos[3])?,
        EncoderSweep::start(ref_pos[4])?,
        EncoderSweep::start(ref_pos[5])?,
    ];

    println!();
    println!("Step 2/2 — Full range-of-motion sweep:");
    println!("  Slowly move EVERY joint (IDs 1..6, including gripper) through its full safe physical range.");
    println!("  Press Enter when finished...");

    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let stdin_thread = thread::spawn(move || {
        let mut line = String::new();
        let _ = io::stdin().lock().read_line(&mut line);
        done_bg.store(true, Ordering::SeqCst);
    });

    let mut tick_count: u64 = 0;
    while !done.load(Ordering::SeqCst) {
        if let Ok(pos) = read_six(&mut bus, "present_position") {
            for i in 0..6 {
                let _ = sweeps[i].record(pos[i]);
            }
            if tick_count % 5 == 0 {
                let spans: Vec<String> = (0..6)
                    .map(|i| {
                        let deg = (sweeps[i].maximum - sweeps[i].minimum) as f64 * 360.0
                            / (STS3215_RESOLUTION as f64);
                        format!("J{}:{:3.0}°", i + 1, deg)
                    })
                    .collect();
                print!("\r  Swept travel: {}   ", spans.join("  "));
                let _ = io::stdout().flush();
            }
            tick_count += 1;
        }
        thread::sleep(Duration::from_millis(40));
    }
    let _ = stdin_thread.join();
    println!();

    let mut results_vec = Vec::with_capacity(6);
    for i in 0..6 {
        results_vec.push(compute_joint_calibration(
            ARM_IDS[i],
            MOTOR_NAMES[i],
            ref_pos[i],
            sweeps[i],
            prior_homing[i],
        )?);
    }
    let results: [JointCalibrationResult; 6] = results_vec
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected 6 calibration results"))?;

    println!();
    println!("Computed calibration & commissioning registers:");
    println!("  ID  Joint           Homing    Range         PID       Note");
    for (idx, r) in results.iter().enumerate() {
        let g = position_gains(So101Joint::ALL[idx]);
        let note = if r.centered_on_reference {
            "zero=ref(2047)"
        } else {
            "centered-on-sweep"
        };
        println!(
            "  {:>2}  {:<14}  {:+6}  [{:4}..{:4}]  ({:>2},{:>2},{:>2})  {}",
            r.id, r.name, r.homing_offset, r.range_min, r.range_max, g.proportional, g.integral, g.derivative, note
        );
    }

    if args.dry_run {
        println!("\nDry run complete — no EEPROM or file writes performed.");
        return Ok(());
    }

    if !args.yes {
        print!(
            "\nWrite calibration + PID/gripper registers to servo EEPROM and save {}? [y/N]: ",
            args.out.display()
        );
        io::stdout().flush()?;
        let mut ans = String::new();
        io::stdin().lock().read_line(&mut ans)?;
        if !matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            bail!("calibration cancelled by operator (nothing written)");
        }
    }

    write_and_verify_eeprom(&mut bus, &results)?;
    save_calibration_json(&args.out, &results)?;
    drop(bus);

    println!("EEPROM verified and saved calibration to {}.", args.out.display());
    Ok(())
}
