//! Trajectory JSON parsing and safety validation matching the `rebot-joint-trajectory` wire contract.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, bail, ensure};
use serde::Deserialize;

pub const TRAJECTORY_FORMAT: &str = "rebot-joint-trajectory";
/// Maximum per-step joint change (rad) accepted on a single waypoint transition.
pub const MAX_JOINT_STEP_RAD: f64 = 0.6;
/// Stock SO-101 joint limits in radians (from URDF): 5 arm joints + motor 6 gripper.
pub const DEFAULT_SO101_LIMITS: [(f64, f64); 6] = [
    (-1.92, 1.92),  // motor 1: shoulder_pan
    (-1.75, 1.75),  // motor 2: shoulder_lift
    (-1.69, 1.69),  // motor 3: elbow_flex
    (-1.66, 1.66),  // motor 4: wrist_flex
    (-2.75, 2.85),  // motor 5: wrist_roll
    (-0.18, 1.75),  // motor 6: gripper
];
/// Bounded T0 ceiling for caller-requested limit widening beyond stock URDF stops:
/// covers unpowered arm park sag (e.g. shoulder_lift resting at -1.807 rad) and
/// wider custom grippers (e.g. FinRay opening to 1.99 rad) while still refusing
/// arbitrary client-supplied widening (e.g. [-10, 10]).
pub const MAX_PARK_SAG_MARGIN_RAD: f64 = 0.15;
pub const MAX_GRIPPER_MARGIN_RAD: f64 = 0.30;

#[derive(Debug, Clone, Deserialize)]
pub struct Waypoint {
    pub t: f64,
    pub q: Vec<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub v: Option<Vec<f64>>,
    #[serde(default)]
    #[allow(dead_code)]
    pub tau: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrajectoryFile {
    pub format: Option<String>,
    pub ids: Vec<u8>,
    #[serde(default = "default_hz")]
    pub control_hz: u32,
    #[serde(default)]
    pub limits: Option<Vec<[f64; 2]>>,
    pub waypoints: Vec<Waypoint>,
    #[serde(default)]
    #[allow(dead_code)]
    pub hold_windows: Option<Vec<serde_json::Value>>,
}

fn default_hz() -> u32 {
    50
}

#[derive(Debug, Clone)]
pub struct Trajectory {
    pub raw: TrajectoryFile,
    pub ids: Vec<u8>,
    pub hz: u32,
    pub duration_s: f64,
}

pub fn load_trajectory(path: &Path) -> anyhow::Result<Trajectory> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read {}", path.display()))?;
    parse_trajectory(&text)
}

pub fn parse_trajectory(text: &str) -> anyhow::Result<Trajectory> {
    let raw: TrajectoryFile =
        serde_json::from_str(text).context("cannot parse trajectory JSON")?;
    match raw.format.as_deref() {
        Some(TRAJECTORY_FORMAT) => {}
        other => bail!(
            "not a {TRAJECTORY_FORMAT} file (found {})",
            other.unwrap_or("no 'format'")
        ),
    }
    ensure!(
        raw.ids.len() == 5 || raw.ids.len() == 6,
        "SO-101 expects 5 arm joints (or 5 arm + 1 gripper = 6 ids), got {:?}",
        raw.ids
    );
    let uniq: BTreeSet<u8> = raw.ids.iter().copied().collect();
    ensure!(uniq.len() == raw.ids.len(), "duplicate motor ids in trajectory");
    for &id in &raw.ids {
        ensure!(
            (1..=6).contains(&id),
            "SO-101 motor id {} outside 1..=6",
            id
        );
    }
    ensure!(
        (1..=200).contains(&raw.control_hz),
        "control_hz {} outside 1..=200",
        raw.control_hz
    );
    ensure!(
        raw.waypoints.len() >= 2,
        "trajectory needs at least two waypoints"
    );

    // Always enforce SO-101 hardware limits indexed by motor ID; client-supplied
    // `limits` may tighten freely or widen only within the bounded park-sag /
    // custom-gripper hardware margin, never arbitrarily.
    let mut limits: Vec<(f64, f64)> = Vec::with_capacity(raw.ids.len());
    for (j, &id) in raw.ids.iter().enumerate() {
        let (hw_lo, hw_hi) = DEFAULT_SO101_LIMITS[(id - 1) as usize];
        let margin = if id == 6 {
            MAX_GRIPPER_MARGIN_RAD
        } else {
            MAX_PARK_SAG_MARGIN_RAD
        };
        let (ceil_lo, ceil_hi) = (hw_lo - margin, hw_hi + margin);
        let (lo, hi) = if let Some(ref lim) = raw.limits {
            if lim.len() == raw.ids.len() {
                let (req_lo, req_hi) = (lim[j][0], lim[j][1]);
                ensure!(
                    req_lo.is_finite() && req_hi.is_finite() && req_lo <= req_hi,
                    "limits[{j}] is not a valid [lower, upper] pair"
                );
                let eff_lo = req_lo.max(ceil_lo);
                let eff_hi = req_hi.min(ceil_hi);
                ensure!(
                    eff_lo <= eff_hi,
                    "limits[{j}] [{req_lo:.3}, {req_hi:.3}] does not overlap hardware limits [{ceil_lo:.3}, {ceil_hi:.3}]"
                );
                (eff_lo, eff_hi)
            } else {
                (hw_lo, hw_hi)
            }
        } else {
            (hw_lo, hw_hi)
        };
        limits.push((lo, hi));
    }

    let mut prev_t = -1.0_f64;
    for (idx, wp) in raw.waypoints.iter().enumerate() {
        ensure!(
            wp.t.is_finite() && wp.t >= 0.0,
            "waypoint {idx} has invalid timestamp {}",
            wp.t
        );
        if idx > 0 {
            ensure!(
                wp.t >= prev_t,
                "waypoint {idx} timestamp {} precedes previous {prev_t}",
                wp.t
            );
        }
        prev_t = wp.t;
        ensure!(
            wp.q.len() == raw.ids.len(),
            "waypoint {idx} has {} angles, expected {}",
            wp.q.len(),
            raw.ids.len()
        );
        for (j, &angle) in wp.q.iter().enumerate() {
            ensure!(
                angle.is_finite(),
                "waypoint {idx} joint {} is not finite",
                raw.ids[j]
            );
            let (lo, hi) = limits[j];
            // Small tolerance for floating-point rounding on limits.
            let tol = 0.035;
            ensure!(
                angle >= lo - tol && angle <= hi + tol,
                "waypoint {idx} motor {} angle {angle:.4} rad outside [{lo:.3}, {hi:.3}]",
                raw.ids[j]
            );
            if idx > 0 {
                let step = (angle - raw.waypoints[idx - 1].q[j]).abs();
                ensure!(
                    step <= MAX_JOINT_STEP_RAD,
                    "waypoint {idx} motor {} step {step:.4} rad exceeds {MAX_JOINT_STEP_RAD}",
                    raw.ids[j]
                );
            }
        }
    }

    let first_t = raw.waypoints.first().map(|w| w.t).unwrap_or(0.0);
    let last_t = raw.waypoints.last().map(|w| w.t).unwrap_or(0.0);
    let ids = raw.ids.clone();
    let hz = raw.control_hz;
    Ok(Trajectory {
        raw,
        ids,
        hz,
        duration_s: (last_t - first_t).max(0.0),
    })
}
