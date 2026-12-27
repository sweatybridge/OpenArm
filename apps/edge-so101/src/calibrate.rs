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
/// Anchors the reference pose at `2047` (`0.0 rad`) so the URDF zero pose matches
/// the operator's physical reference pose. If `ref_homing == -2048`, nudges the
/// shift by ±1 tick (~0.088 deg) when the shifted travel fits in `[0, 4095]`.
/// For arm joints (`1..=5`), refuses (`bail!`) if the swept interval spills outside
/// `[0, 4095]` rather than silently discarding `EncoderSweep::estimate`'s
/// `model_offset_radians`. Motor 6 (gripper) anchors zero at `range_min` dynamically
/// and may still center on sweep.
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

    let base_shift = ENCODER_MIDPOINT - reference;
    let try_shift = |shift: i64| -> Option<JointCalibrationResult> {
        let rmin = sweep.minimum + shift;
        let rmax = sweep.maximum + shift;
        let homing = (prior_homing - shift + HALF_REVOLUTION).rem_euclid(STS3215_RESOLUTION)
            - HALF_REVOLUTION;
        if rmin >= 0
            && rmax < STS3215_RESOLUTION
            && (-ENCODER_MIDPOINT..=ENCODER_MIDPOINT).contains(&homing)
        {
            Some(JointCalibrationResult {
                id,
                name,
                homing_offset: homing,
                range_min: rmin,
                range_max: rmax,
                centered_on_reference: true,
            })
        } else {
            None
        }
    };

    if let Some(res) = try_shift(base_shift) {
        return Ok(res);
    }

    let base_homing = (prior_homing - base_shift + HALF_REVOLUTION).rem_euclid(STS3215_RESOLUTION)
        - HALF_REVOLUTION;
    if base_homing == -HALF_REVOLUTION {
        if let Some(res) = try_shift(base_shift + 1).or_else(|| try_shift(base_shift - 1)) {
            return Ok(res);
        }
    }

    if (1..=5).contains(&id) {
        let ref_min = sweep.minimum + base_shift;
        let ref_max = sweep.maximum + base_shift;
        bail!(
            "motor {id} ({name}) reference pose ({reference}) cannot be anchored at {ENCODER_MIDPOINT} \
             without spilling outside [0, 4095] (shifted range [{ref_min}..{ref_max}], homing {base_homing}); \
             refusing to silently discard non-zero model_offset_radians — re-center the joint/horn and recalibrate"
        );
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

/// Validate bus voltages (in tenths of a volt from STS3215 `present_voltage`) against `[min_v, max_v]`.
pub fn check_bus_voltages(voltages_tenths: &[i64], min_v: f64, max_v: f64) -> Result<Vec<f64>> {
    ensure!(
        min_v.is_finite() && max_v.is_finite() && min_v > 0.0 && min_v < max_v,
        "invalid voltage window [{min_v}, {max_v}] V"
    );
    let volts_v: Vec<f64> = voltages_tenths.iter().map(|v| (*v as f64) / 10.0).collect();
    if volts_v.iter().any(|v| !(*v >= min_v && *v <= max_v)) {
        bail!(
            "bus voltage outside configured {min_v:.1}..{max_v:.1} V window: {volts_v:?} \
             (refusing EEPROM operations; check power supply or --voltage 5v|7.4v|12v)"
        );
    }
    Ok(volts_v)
}

/// Record a 6-motor encoder sample into `sweeps`, surfacing any `EncoderSweep::record` error
/// (e.g. ambiguous half-turn jump or > 1 revolution travel) immediately.
pub fn record_sweep_sample(sweeps: &mut [EncoderSweep; 6], pos: &[i64; 6]) -> Result<()> {
    for i in 0..6 {
        sweeps[i].record(pos[i]).with_context(|| {
            format!(
                "encoder sweep failed on motor {} ({}) at position {}",
                ARM_IDS[i], MOTOR_NAMES[i], pos[i]
            )
        })?;
    }
    Ok(())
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
    save_calibration_map(path, &map)
}

pub fn save_calibration_map(
    path: &Path,
    map: &BTreeMap<String, LerobotMotorCalibration>,
) -> Result<()> {
    let body = serde_json::to_string_pretty(map)? + "\n";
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

/// Update ONLY motor 6 (gripper) EEPROM limits + commissioning registers and verify readback,
/// preserving motors 1..5 completely untouched.
pub fn write_and_verify_gripper_eeprom(
    bus: &mut impl SetupBus,
    homing_offset: i64,
    range_min: i64,
    range_max: i64,
) -> Result<()> {
    const ID: u8 = 6;
    let torque = bus.read(&[ID], "torque_enable")?;
    if torque != [0] {
        bus.write(ID, "torque_enable", 0)?;
    }
    ensure!(
        bus.read(&[ID], "torque_enable")? == [0],
        "failed to disable torque on gripper motor 6"
    );

    let prev_lock = bus.read(&[ID], "lock")?;
    if prev_lock != [0] {
        bus.write(ID, "lock", 0)?;
    }
    ensure!(
        bus.read(&[ID], "lock")? == [0],
        "EEPROM did not unlock on gripper motor 6"
    );

    let gains = position_gains(So101Joint::Gripper);
    let write_res = (|| -> Result<()> {
        bus.write(ID, "operating_mode", 0)?;
        bus.write(ID, "return_delay_time", i64::from(RETURN_DELAY_TIME))?;
        bus.write(ID, "maximum_acceleration", i64::from(MAXIMUM_ACCELERATION))?;
        bus.write(ID, "p_coefficient", i64::from(gains.proportional))?;
        bus.write(ID, "i_coefficient", i64::from(gains.integral))?;
        bus.write(ID, "d_coefficient", i64::from(gains.derivative))?;
        bus.write(ID, "homing_offset", homing_offset)?;
        bus.write(ID, "min_position_limit", range_min)?;
        bus.write(ID, "max_position_limit", range_max)?;
        bus.write(ID, "max_torque_limit", i64::from(GRIPPER_MAX_TORQUE_LIMIT))?;
        bus.write(ID, "protection_current", i64::from(GRIPPER_PROTECTION_CURRENT))?;

        let checks: [(&str, i64); 11] = [
            ("operating_mode", 0),
            ("return_delay_time", i64::from(RETURN_DELAY_TIME)),
            ("maximum_acceleration", i64::from(MAXIMUM_ACCELERATION)),
            ("p_coefficient", i64::from(gains.proportional)),
            ("i_coefficient", i64::from(gains.integral)),
            ("d_coefficient", i64::from(gains.derivative)),
            ("homing_offset", homing_offset),
            ("min_position_limit", range_min),
            ("max_position_limit", range_max),
            ("max_torque_limit", i64::from(GRIPPER_MAX_TORQUE_LIMIT)),
            ("protection_current", i64::from(GRIPPER_PROTECTION_CURRENT)),
        ];
        for (reg, want) in checks {
            let got = bus.read(&[ID], reg)?;
            ensure!(
                got == [want],
                "EEPROM readback mismatch for gripper {reg}: wrote {want}, read {got:?}"
            );
        }
        Ok(())
    })();

    let lock_res = bus.write(ID, "lock", 1);
    if let Err(err) = write_res {
        return Err(err);
    }
    lock_res.context("gripper calibration succeeded but restoring EEPROM lock failed")?;
    ensure!(
        bus.read(&[ID], "lock")? == [1],
        "EEPROM did not re-lock on gripper motor 6"
    );
    Ok(())
}

/// Pure/bus-generic gripper recalibration helper: verifies `old_grip.homing_offset == eeprom_homing`
/// BEFORE computing ticks, validates motor 6 bus voltage, and computes updated gripper bounds.
pub fn calibrate_gripper_from_radians_on_bus(
    bus: &mut impl SetupBus,
    old_grip: &LerobotMotorCalibration,
    closed_rad: f64,
    open_rad: f64,
    min_voltage: f64,
    max_voltage: f64,
) -> Result<LerobotMotorCalibration> {
    ensure!(
        closed_rad.is_finite() && open_rad.is_finite(),
        "closed_rad and open_rad must be finite"
    );
    ensure!(
        open_rad > closed_rad + 0.15,
        "open_rad ({open_rad:.4}) must be greater than closed_rad ({closed_rad:.4}) by at least 0.15 rad"
    );

    let eeprom_homing = bus.read(&[6], "homing_offset")?[0];
    ensure!(
        old_grip.homing_offset == eeprom_homing,
        "gripper homing_offset mismatch: calibration.json has {} but motor 6 EEPROM has {}; run sync-calibration first",
        old_grip.homing_offset,
        eeprom_homing
    );
    let voltages = bus.read(&[6], "present_voltage")?;
    let _ = check_bus_voltages(&voltages, min_voltage, max_voltage)?;

    let old_offset_rad =
        -((old_grip.range_min as f64) - ENCODER_MIDPOINT as f64) * std::f64::consts::TAU
            / (STS3215_RESOLUTION as f64);
    let closed_tick = (ENCODER_MIDPOINT as f64
        + (closed_rad - old_offset_rad) * (STS3215_RESOLUTION as f64) / std::f64::consts::TAU)
        .round() as i64;
    let open_tick = (ENCODER_MIDPOINT as f64
        + (open_rad - old_offset_rad) * (STS3215_RESOLUTION as f64) / std::f64::consts::TAU)
        .round() as i64;
    ensure!(
        open_tick - closed_tick >= MIN_SWEEP_STEPS,
        "gripper stroke too narrow ({closed_tick}..{open_tick} ticks)"
    );
    ensure!(
        (0..STS3215_RESOLUTION).contains(&closed_tick)
            && (0..STS3215_RESOLUTION).contains(&open_tick),
        "computed gripper ticks ({closed_tick}..{open_tick}) fall outside [0, 4095]"
    );

    Ok(LerobotMotorCalibration {
        id: 6,
        drive_mode: old_grip.drive_mode,
        homing_offset: eeprom_homing,
        range_min: closed_tick,
        range_max: open_tick,
    })
}

/// Re-calibrate ONLY motor 6 (gripper) from measured `(closed_rad, open_rad)` reported
/// under the existing `calibration.json`, leaving joints 1..5 untouched in both EEPROM and JSON.
pub fn run_calibrate_gripper_from_radians(
    port: &str,
    cal_path: &Path,
    closed_rad: f64,
    open_rad: f64,
    min_voltage: f64,
    max_voltage: f64,
    dry_run: bool,
) -> Result<LerobotMotorCalibration> {
    let text = std::fs::read_to_string(cal_path)
        .with_context(|| format!("cannot read existing calibration {}", cal_path.display()))?;
    let mut map: BTreeMap<String, LerobotMotorCalibration> =
        serde_json::from_str(&text).context("cannot parse existing calibration JSON")?;
    let old_grip = map
        .get("gripper")
        .cloned()
        .context("existing calibration JSON has no 'gripper' entry")?;

    let mut bus = SerialBus::open(port, &[6])
        .with_context(|| format!("cannot open SO-101 serial bus at {port}"))?;
    let updated = calibrate_gripper_from_radians_on_bus(
        &mut bus,
        &old_grip,
        closed_rad,
        open_rad,
        min_voltage,
        max_voltage,
    )?;
    let eeprom_min = bus.read(&[6], "min_position_limit")?[0];
    let eeprom_max = bus.read(&[6], "max_position_limit")?[0];
    let live_pos = bus.read(&[6], "present_position")?[0];
    println!(
        "Gripper motor 6 live: pos={live_pos} eeprom=(homing={}, min={eeprom_min}, max={eeprom_max})",
        updated.homing_offset
    );
    println!(
        "New gripper bounds:   homing={} range_min={} range_max={} (stroke {:.1} deg)",
        updated.homing_offset,
        updated.range_min,
        updated.range_max,
        ((updated.range_max - updated.range_min) as f64) * 360.0 / (STS3215_RESOLUTION as f64)
    );

    if dry_run {
        println!("DRY RUN: no EEPROM or file writes performed.");
        return Ok(updated);
    }

    write_and_verify_gripper_eeprom(&mut bus, updated.homing_offset, updated.range_min, updated.range_max)?;
    let bak = cal_path.with_extension("json.bak");
    std::fs::copy(cal_path, &bak)
        .with_context(|| format!("cannot back up {} to {}", cal_path.display(), bak.display()))?;
    map.insert("gripper".to_owned(), updated.clone());
    save_calibration_map(cal_path, &map)?;
    println!(
        "Updated ONLY motor 6 in EEPROM and {} (backup at {}).",
        cal_path.display(),
        bak.display()
    );
    Ok(updated)
}

/// Read all 6 servos' live EEPROM (`homing_offset`, `min_position_limit`, `max_position_limit`)
/// without writing any servo registers, and build a validated `LerobotMotorCalibration` map.
pub fn read_calibration_from_eeprom(
    bus: &mut impl SetupBus,
    existing: Option<&BTreeMap<String, LerobotMotorCalibration>>,
) -> Result<BTreeMap<String, LerobotMotorCalibration>> {
    let homing = read_six(bus, "homing_offset")?;
    let rmin = read_six(bus, "min_position_limit")?;
    let rmax = read_six(bus, "max_position_limit")?;
    let mut out = BTreeMap::new();
    for (idx, &name) in MOTOR_NAMES.iter().enumerate() {
        ensure!(
            (0..STS3215_RESOLUTION).contains(&rmin[idx])
                && (0..STS3215_RESOLUTION).contains(&rmax[idx])
                && rmin[idx] < rmax[idx],
            "motor {} ({name}) EEPROM has invalid position range {}..{} (must satisfy 0 <= min < max < {})",
            ARM_IDS[idx],
            rmin[idx],
            rmax[idx],
            STS3215_RESOLUTION
        );
        ensure!(
            (-ENCODER_MIDPOINT..=ENCODER_MIDPOINT).contains(&homing[idx]),
            "motor {} ({name}) EEPROM has out-of-range homing_offset {} (must be in {}..={})",
            ARM_IDS[idx],
            homing[idx],
            -ENCODER_MIDPOINT,
            ENCODER_MIDPOINT
        );
        let drive_mode = existing
            .and_then(|m| m.get(name))
            .map(|c| c.drive_mode)
            .unwrap_or(0);
        out.insert(
            name.to_owned(),
            LerobotMotorCalibration {
                id: ARM_IDS[idx],
                drive_mode,
                homing_offset: homing[idx],
                range_min: rmin[idx],
                range_max: rmax[idx],
            },
        );
    }
    Ok(out)
}

/// Bus-generic sync helper: reads live EEPROM, validates ranges + homing offsets, writes to a
/// staging file, runs `validate_file` (e.g. `build_feetech_config`) BEFORE touching `cal_path`,
/// and only then backs up and atomically replaces `cal_path`.
pub fn sync_calibration_on_bus<B, F>(
    bus: &mut B,
    cal_path: &Path,
    dry_run: bool,
    validate_file: F,
) -> Result<BTreeMap<String, LerobotMotorCalibration>>
where
    B: SetupBus,
    F: FnOnce(&Path) -> Result<()>,
{
    let existing: Option<BTreeMap<String, LerobotMotorCalibration>> = if cal_path.exists() {
        let text = std::fs::read_to_string(cal_path)
            .with_context(|| format!("cannot read existing calibration {}", cal_path.display()))?;
        Some(serde_json::from_str(&text).context("cannot parse existing calibration JSON")?)
    } else {
        None
    };

    let live_pos = read_six(bus, "present_position")?;
    let synced = read_calibration_from_eeprom(bus, existing.as_ref())?;

    // Validate the serialized calibration via `build_feetech_config` on a temporary file
    // BEFORE backing up or overwriting `cal_path`.
    let stage_path = std::env::temp_dir().join(format!(
        "so101-sync-validate-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let stage_body = serde_json::to_string_pretty(&synced)? + "\n";
    std::fs::write(&stage_path, stage_body.as_bytes()).with_context(|| {
        format!(
            "cannot write temporary validation file {}",
            stage_path.display()
        )
    })?;
    let val_res = validate_file(&stage_path);
    let _ = std::fs::remove_file(&stage_path);
    val_res.context("synced EEPROM calibration failed config validation; refusing to overwrite calibration.json")?;

    println!("Live EEPROM -> calibration JSON sync (read-only on servos):");
    for (idx, &name) in MOTOR_NAMES.iter().enumerate() {
        let new = &synced[name];
        let old_str = existing
            .as_ref()
            .and_then(|m| m.get(name))
            .map(|c| format!("homing={:5} range={}..{}", c.homing_offset, c.range_min, c.range_max))
            .unwrap_or_else(|| "none".to_owned());
        println!(
            "  id={} {:<14} pos={:4} | old: {} | eeprom: homing={:5} range={}..{}",
            new.id, name, live_pos[idx], old_str, new.homing_offset, new.range_min, new.range_max
        );
    }

    if dry_run {
        println!("DRY RUN: no file writes performed.");
        return Ok(synced);
    }

    if cal_path.exists() {
        let bak = cal_path.with_extension("json.bak");
        std::fs::copy(cal_path, &bak).with_context(|| {
            format!("cannot back up {} to {}", cal_path.display(), bak.display())
        })?;
    }
    save_calibration_map(cal_path, &synced)?;
    println!("Saved synced calibration to {}.", cal_path.display());
    Ok(synced)
}

/// Sync a calibration JSON file from the 6 servos' live EEPROM registers (zero EEPROM writes).
pub fn run_sync_calibration_from_eeprom<F>(
    port: &str,
    cal_path: &Path,
    dry_run: bool,
    validate_file: F,
) -> Result<BTreeMap<String, LerobotMotorCalibration>>
where
    F: FnOnce(&Path) -> Result<()>,
{
    let mut bus = SerialBus::open(port, &ARM_IDS)
        .with_context(|| format!("cannot open SO-101 serial bus at {port}"))?;
    sync_calibration_on_bus(&mut bus, cal_path, dry_run, validate_file)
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
    let volts_v = check_bus_voltages(&voltages, args.min_voltage, args.max_voltage)?;
    println!("Detected all 6 servos (torque OFF). Bus voltages (V): {volts_v:?}");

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
    let mut consecutive_read_errs: u32 = 0;
    let mut sweep_err: Option<anyhow::Error> = None;
    while !done.load(Ordering::SeqCst) {
        match read_six(&mut bus, "present_position") {
            Ok(pos) => {
                consecutive_read_errs = 0;
                if let Err(err) = record_sweep_sample(&mut sweeps, &pos) {
                    sweep_err = Some(err);
                    break;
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
            Err(err) => {
                consecutive_read_errs += 1;
                if consecutive_read_errs >= 10 {
                    sweep_err = Some(err.context("lost bus communication during calibration sweep"));
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(40));
    }
    println!();
    if let Some(err) = sweep_err {
        return Err(err);
    }
    let _ = stdin_thread.join();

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

    // Re-check bus voltage immediately before unlocking/writing EEPROM to prevent brownout corruption.
    let pre_write_voltages = read_six(&mut bus, "present_voltage")?;
    let _ = check_bus_voltages(&pre_write_voltages, args.min_voltage, args.max_voltage)?;

    write_and_verify_eeprom(&mut bus, &results)?;
    save_calibration_json(&args.out, &results)?;
    drop(bus);

    println!("EEPROM verified and saved calibration to {}.", args.out.display());
    Ok(())
}
