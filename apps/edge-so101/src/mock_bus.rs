//! In-memory Feetech STS3215 mock bus implementing `hebbian_so101::driver::ServoBus`.
//!
//! Emulates the full STS3215 register set verified by `Servos::preflight`, `Servos::enable`,
//! `Servos::command`, `Servos::command_gripper`, `Servos::read_feedback`, and `Servos::release`
//! so offline bench validation exercises the real `hebbian-so101` driver state machine.

use std::collections::BTreeMap;

use anyhow::{Context, bail};
use hebbian_so101::calibration::STS3215_RESOLUTION;
use hebbian_so101::commissioning::SetupBus;
use hebbian_so101::config::{FeetechConfig, FeetechMotor};
use hebbian_so101::driver::{ServoBus, StateBlock, radians_to_steps};
use hebbian_so101::telemetry::Reconnection;

#[derive(Debug, Clone)]
struct MockMotor {
    homing_offset: i64,
    min_position_limit: i64,
    max_position_limit: i64,
    operating_mode: i64,
    return_delay_time: i64,
    p_coefficient: i64,
    i_coefficient: i64,
    d_coefficient: i64,
    maximum_acceleration: i64,
    max_torque_limit: i64,
    protection_current: i64,
    lock: i64,
    torque_enable: i64,
    torque_limit: i64,
    present_position: i64,
    goal_position: i64,
    present_load: i64,
    present_voltage: i64,
    present_temperature: i64,
    status: i64,
    /// Optional simulated mechanical stop (e.g., object caught in gripper jaws):
    /// position cannot move below `blocked_below` when closing.
    blocked_below: Option<i64>,
    /// Optional simulated stall/obstruction: motor does not move when commanded.
    frozen: bool,
}

impl MockMotor {
    fn from_motor(
        motor: &FeetechMotor,
        initial_rad: f64,
        return_delay: i64,
        nominal_voltage_tenths: i64,
    ) -> Self {
        let initial_steps = radians_to_steps(initial_rad, motor).clamp(0, STS3215_RESOLUTION - 1);
        Self {
            homing_offset: motor.calibration.homing_offset,
            min_position_limit: motor.calibration.range_min,
            max_position_limit: motor.calibration.range_max,
            operating_mode: 0, // STS3215 position mode
            return_delay_time: return_delay,
            p_coefficient: motor.expected_gains.p,
            i_coefficient: motor.expected_gains.i,
            d_coefficient: motor.expected_gains.d,
            maximum_acceleration: 254,
            max_torque_limit: 1000,
            protection_current: 500,
            lock: 1,
            torque_enable: 0,
            torque_limit: 1000,
            present_position: initial_steps,
            goal_position: initial_steps,
            present_load: 0,
            present_voltage: nominal_voltage_tenths,
            present_temperature: 32,
            status: 0,
            blocked_below: None,
            frozen: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MockServoBus {
    motors: BTreeMap<u8, MockMotor>,
    /// Fraction of gap closed per goal write (`1.0` = instant ideal tracking).
    pub tracking_alpha: f64,
    pub write_count: usize,
    pub enable_count: usize,
    pub release_count: usize,
    /// Optional fault injection: fail `set_torque(..., true)` at the given motor ID
    /// (after energizing any earlier IDs in the batch, simulating partial enable failure).
    pub fail_enable_at: Option<u8>,
    /// Optional fault injection: fail `set_torque(..., false)` (simulating torque-release failure).
    pub fail_release: bool,
    /// Optional fault injection: set `status` alarm bits on `motor_id` once `write_count >= after_writes`.
    pub mid_playback_alarm: Option<(usize, u8, i64)>,
    /// Optional fault injection: set `status` alarm bits on `motor_id` immediately upon `set_torque(true)`.
    pub alarm_after_enable: Option<(u8, i64)>,
    /// Optional artificial delay during `read` calls (for concurrency / E-Stop race tests).
    pub read_delay: Option<std::time::Duration>,
    /// Optional one-shot artificial delay on the next `read_state_block` once `write_count >= 1`.
    pub one_shot_stall: Option<std::time::Duration>,
    /// Timestamps of 5-DOF arm `goal_position` writes (for pacing verification).
    pub goal_write_times: Vec<std::time::Instant>,
}

impl MockServoBus {
    pub fn from_config(config: &FeetechConfig, initial_q: &[f64]) -> Self {
        let mut motors = BTreeMap::new();
        let delay = config.expected_return_delay_time.unwrap_or(0);
        let nominal_voltage_tenths =
            (((config.min_voltage_volts + config.max_voltage_volts) * 0.5) * 10.0).round() as i64;
        for (idx, motor) in config.joints.iter().enumerate() {
            let q = initial_q.get(idx).copied().unwrap_or(0.0);
            motors.insert(
                motor.id,
                MockMotor::from_motor(motor, q, delay, nominal_voltage_tenths),
            );
        }
        if let Some(ref gripper) = config.gripper {
            let q = initial_q
                .get(config.joints.len())
                .copied()
                .unwrap_or(0.0);
            motors.insert(
                gripper.motor.id,
                MockMotor::from_motor(&gripper.motor, q, delay, nominal_voltage_tenths),
            );
        }
        Self {
            motors,
            tracking_alpha: 1.0,
            write_count: 0,
            enable_count: 0,
            release_count: 0,
            fail_enable_at: None,
            fail_release: false,
            mid_playback_alarm: None,
            alarm_after_enable: None,
            read_delay: None,
            one_shot_stall: None,
            goal_write_times: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn block_motor_below(&mut self, motor_id: u8, min_steps: i64) {
        if let Some(m) = self.motors.get_mut(&motor_id) {
            m.blocked_below = Some(min_steps);
        }
    }

    #[cfg(test)]
    pub fn freeze_motor(&mut self, motor_id: u8, frozen: bool) {
        if let Some(m) = self.motors.get_mut(&motor_id) {
            m.frozen = frozen;
        }
    }

    #[cfg(test)]
    pub fn inject_alarm(&mut self, motor_id: u8, status_bits: i64) {
        if let Some(m) = self.motors.get_mut(&motor_id) {
            m.status = status_bits;
        }
    }

    #[cfg(test)]
    pub fn set_mid_playback_alarm(&mut self, after_writes: usize, motor_id: u8, status_bits: i64) {
        self.mid_playback_alarm = Some((after_writes, motor_id, status_bits));
    }

    #[cfg(test)]
    pub fn set_fail_enable_at(&mut self, motor_id: Option<u8>) {
        self.fail_enable_at = motor_id;
    }

    #[cfg(test)]
    pub fn set_fail_release(&mut self, fail: bool) {
        self.fail_release = fail;
    }

    #[cfg(test)]
    pub fn set_voltage_tenths(&mut self, motor_id: u8, tenths: i64) {
        if let Some(m) = self.motors.get_mut(&motor_id) {
            m.present_voltage = tenths;
        }
    }

    #[cfg(test)]
    pub fn torque_states(&self) -> Vec<(u8, bool)> {
        self.motors
            .iter()
            .map(|(&id, m)| (id, m.torque_enable != 0))
            .collect()
    }

    #[cfg(test)]
    pub fn force_torque_enabled(&mut self, on: bool) {
        let v = if on { 1 } else { 0 };
        for m in self.motors.values_mut() {
            m.torque_enable = v;
        }
    }

    fn motor(&self, id: u8) -> anyhow::Result<&MockMotor> {
        self.motors
            .get(&id)
            .with_context(|| format!("mock bus has no motor {id}"))
    }

    fn motor_mut(&mut self, id: u8) -> anyhow::Result<&mut MockMotor> {
        self.motors
            .get_mut(&id)
            .with_context(|| format!("mock bus has no motor {id}"))
    }
}

impl ServoBus for MockServoBus {
    fn read_state_block(&mut self, ids: &[u8]) -> anyhow::Result<Vec<StateBlock>> {
        if self.write_count >= 1
            && let Some(delay) = self.one_shot_stall.take()
        {
            std::thread::sleep(delay);
        }
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let m = self.motor(id)?;
            out.push(StateBlock {
                position: m.present_position,
                load: m.present_load,
                voltage: m.present_voltage,
                temperature: m.present_temperature,
                status: m.status,
                packet_status: 0,
            });
        }
        Ok(out)
    }

    fn read(&mut self, ids: &[u8], register: &str) -> anyhow::Result<Vec<i64>> {
        if let Some(delay) = self.read_delay {
            std::thread::sleep(delay);
        }
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let m = self.motor(id)?;
            let val = match register {
                "homing_offset" => m.homing_offset,
                "min_position_limit" => m.min_position_limit,
                "max_position_limit" => m.max_position_limit,
                "operating_mode" => m.operating_mode,
                "return_delay_time" => m.return_delay_time,
                "p_coefficient" => m.p_coefficient,
                "i_coefficient" => m.i_coefficient,
                "d_coefficient" => m.d_coefficient,
                "maximum_acceleration" => m.maximum_acceleration,
                "max_torque_limit" => m.max_torque_limit,
                "protection_current" => m.protection_current,
                "lock" => m.lock,
                "torque_enable" => m.torque_enable,
                "torque_limit" => m.torque_limit,
                "present_position" => m.present_position,
                "goal_position" => m.goal_position,
                "present_voltage" => m.present_voltage,
                "present_temperature" => m.present_temperature,
                "present_load" => m.present_load,
                other => bail!("mock bus unsupported read register: {other}"),
            };
            out.push(val);
        }
        Ok(out)
    }

    fn write(&mut self, ids: &[u8], register: &str, values: &[i64]) -> anyhow::Result<()> {
        if ids.len() != values.len() {
            bail!(
                "mock bus write length mismatch: {} ids vs {} values",
                ids.len(),
                values.len()
            );
        }
        if register == "goal_position" && ids.len() == 5 {
            self.goal_write_times.push(std::time::Instant::now());
        }
        let alpha = self.tracking_alpha.clamp(0.05, 1.0);
        for (&id, &val) in ids.iter().zip(values) {
            let m = self.motor_mut(id)?;
            match register {
                "goal_position" => {
                    m.goal_position = val.clamp(0, STS3215_RESOLUTION - 1);
                    if m.torque_enable != 0 {
                        if !m.frozen {
                            let target = if let Some(min_pos) = m.blocked_below {
                                m.goal_position.max(min_pos)
                            } else {
                                m.goal_position
                            };
                            let delta = (target - m.present_position) as f64;
                            m.present_position =
                                (m.present_position as f64 + alpha * delta).round() as i64;
                        }
                        let err = m.goal_position - m.present_position;
                        // Rough STS3215 load model (~0.1% units proportional to remaining lead).
                        m.present_load = (err * 3).clamp(-800, 800);
                    }
                }
                "torque_limit" => {
                    m.torque_limit = val;
                }
                "torque_enable" => {
                    m.torque_enable = if val != 0 { 1 } else { 0 };
                    if m.torque_enable == 0 {
                        m.present_load = 0;
                    }
                }
                other => bail!("mock bus unsupported write register: {other}"),
            }
        }
        self.write_count += 1;
        if let Some((after_writes, motor_id, status_bits)) = self.mid_playback_alarm
            && self.write_count >= after_writes
            && let Some(m) = self.motors.get_mut(&motor_id)
        {
            m.status = status_bits;
        }
        Ok(())
    }

    fn set_torque(&mut self, ids: &[u8], enabled: bool) -> anyhow::Result<()> {
        if enabled {
            self.enable_count += 1;
        } else {
            self.release_count += 1;
        }
        if !enabled && self.fail_release {
            bail!("mock bus injected torque-release failure");
        }
        let v = if enabled { 1 } else { 0 };
        for &id in ids {
            if enabled && self.fail_enable_at == Some(id) {
                bail!("mock bus injected partial torque-enable failure at motor {id}");
            }
            let m = self.motor_mut(id)?;
            m.torque_enable = v;
            if !enabled {
                m.present_load = 0;
            }
        }
        if enabled
            && let Some((motor_id, status_bits)) = self.alarm_after_enable
            && let Some(m) = self.motors.get_mut(&motor_id)
        {
            m.status = status_bits;
        }
        Ok(())
    }

    fn reconnect(&mut self) -> Reconnection {
        Reconnection::Restored
    }
}

impl SetupBus for MockServoBus {
    fn read(&mut self, ids: &[u8], register: &str) -> anyhow::Result<Vec<i64>> {
        ServoBus::read(self, ids, register)
    }

    fn write(&mut self, id: u8, register: &str, value: i64) -> anyhow::Result<()> {
        let m = self.motor_mut(id)?;
        match register {
            "lock" => m.lock = value,
            "torque_enable" => m.torque_enable = if value != 0 { 1 } else { 0 },
            "operating_mode" => m.operating_mode = value,
            "return_delay_time" => m.return_delay_time = value,
            "maximum_acceleration" => m.maximum_acceleration = value,
            "p_coefficient" => m.p_coefficient = value,
            "i_coefficient" => m.i_coefficient = value,
            "d_coefficient" => m.d_coefficient = value,
            "homing_offset" => m.homing_offset = value,
            "min_position_limit" => m.min_position_limit = value,
            "max_position_limit" => m.max_position_limit = value,
            "max_torque_limit" => m.max_torque_limit = value,
            "protection_current" => m.protection_current = value,
            other => bail!("mock setup bus unsupported write register: {other}"),
        }
        Ok(())
    }
}
