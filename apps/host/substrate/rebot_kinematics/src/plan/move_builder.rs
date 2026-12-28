//! `/move` joint trajectory builders (`rebot_move_build`, `rebot_joint_move`, `rebot_sag_rad`).

use pgrx::prelude::*;
use serde_json::{json, Value};

use crate::config::{json_finite, Config};

use super::clik::PlanCtx;
use super::sag::{aim_with_ctx, gravity_sag, kp_vector, sag_correction, unpark_pose_impl};
use super::traj::{
    build_payload, ease_fraction, gripper_seconds, limits7, max_diff, opt_f, opt_s, read_posture,
    seconds_for, Wp,
};
use super::{validate_duration, validate_hz, KP_DEFAULT, MAX_WAYPOINTS};

// ── /move trajectory builders ────────────────────────────────────────────── //

fn parse_limits(v: &Value, cfg: &Config) -> [[f64; 2]; 7] {
    let mut l = limits7(cfg);
    if let Some(arr) = v.as_array() {
        if arr.len() != 7 {
            panic!("limits must have 7 entries, got {}", arr.len());
        }
        for j in 0..7 {
            let pair = arr[j]
                .as_array()
                .unwrap_or_else(|| panic!("limits[{j}] must be [lo, hi]"));
            if pair.len() != 2 {
                panic!("limits[{j}] must be [lo, hi]");
            }
            l[j] = [
                json_finite(&pair[0], "limits.lo"),
                json_finite(&pair[1], "limits.hi"),
            ];
        }
    }
    l
}

fn q7(v: &Value) -> [f64; 7] {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("expected 7 joint angles"));
    if a.len() != 7 {
        panic!("expected 7 joint angles, got {}", a.len());
    }
    let mut q = [0.0; 7];
    for j in 0..7 {
        q[j] = json_finite(&a[j], "q7");
    }
    q
}

fn wp7(t: f64, q: [f64; 7]) -> Wp {
    Wp {
        t,
        q,
        tau: [0.0; 7],
    }
}

fn joint_move_impl(
    qf: [f64; 7],
    qt: [f64; 7],
    seconds: f64,
    cfg: &Config,
    hz: f64,
    hold_s: f64,
    limits: &[[f64; 2]; 7],
    label: &str,
) -> (Value, Value) {
    let hz = validate_hz(hz);
    let seconds = validate_duration(seconds, "seconds");
    let hold_s = validate_duration(hold_s, "hold_s");
    if !qf.iter().chain(qt.iter()).all(|v| v.is_finite()) {
        panic!("joint angles must be finite");
    }
    let travel = max_diff(&qf, &qt);
    let seconds = if travel < 1e-6 {
        seconds.max(0.2)
    } else {
        seconds
    };
    let period = 1.0 / hz;
    let count = (seconds.max(0.2) * hz).round_ties_even().max(2.0) as usize;
    let hold = (hold_s * hz).round_ties_even().max(1.0) as usize;
    if 1 + count + hold > MAX_WAYPOINTS {
        panic!("joint move exceeds {MAX_WAYPOINTS} waypoints");
    }
    let mut wps = Vec::with_capacity(1 + count + hold);
    wps.push(wp7(0.0, qf));
    let mut t = 0.0;
    for index in 1..=count {
        t += period;
        let frac = ease_fraction(index as f64 / count as f64, count as f64 / hz, cfg);
        let mut q = [0.0; 7];
        for j in 0..7 {
            q[j] = qf[j] + (qt[j] - qf[j]) * frac;
        }
        wps.push(wp7(t, q));
    }
    for _ in 0..hold {
        t += period;
        wps.push(wp7(t, qt));
    }
    let steps = if label.is_empty() {
        format!("joint move {:.2} rad over {:.1} s", travel, seconds)
    } else {
        label.to_string()
    };
    build_payload(&wps, hz, limits, &steps, json!({}), None, None, false, cfg)
}

fn joint_sequence_impl(
    points: &[[f64; 7]],
    durations: &[f64],
    cfg: &Config,
    hz: f64,
    hold_s: f64,
    limits: &[[f64; 2]; 7],
    label: &str,
) -> (Value, Value) {
    let hz = validate_hz(hz);
    let hold_s = validate_duration(hold_s, "hold_s");
    if points.len() < 2 {
        panic!("a sequence needs at least two poses");
    }
    if durations.len() != points.len() - 1 {
        panic!(
            "{} durations for {} legs",
            durations.len(),
            points.len() - 1
        );
    }
    let period = 1.0 / hz;
    let hold = (hold_s.max(0.0) * hz).round_ties_even().max(1.0) as usize;
    let mut wps = vec![wp7(0.0, points[0])];
    let mut t = 0.0;
    for index in 1..points.len() {
        let (start, end) = (points[index - 1], points[index]);
        let dur = validate_duration(durations[index - 1], "leg duration");
        if dur <= 0.0 {
            panic!("leg duration must be > 0, got {dur}");
        }
        let count = (dur.max(0.2) * hz).round_ties_even().max(2.0) as usize;
        if wps.len() + count + hold > MAX_WAYPOINTS {
            panic!("joint sequence exceeds {MAX_WAYPOINTS} waypoints");
        }
        for step in 1..=count {
            t += period;
            let frac = ease_fraction(step as f64 / count as f64, count as f64 / hz, cfg);
            let mut q = [0.0; 7];
            for j in 0..7 {
                q[j] = start[j] + (end[j] - start[j]) * frac;
            }
            wps.push(wp7(t, q));
        }
        for _ in 0..hold {
            t += period;
            wps.push(wp7(t, end));
        }
    }
    let steps = if label.is_empty() {
        format!("{} poses, one pass", points.len())
    } else {
        label.to_string()
    };
    build_payload(&wps, hz, limits, &steps, json!({}), None, None, false, cfg)
}

/// Gravity sag per joint (`sweep.gravity_sag`): `clip(tau_g / kp, ±sag_limit_rad)`.
#[pg_extern(immutable, parallel_safe)]
fn rebot_sag_rad(urdf: &str, q6: Vec<f64>, kp_spec: &str, config: pgrx::JsonB) -> Vec<f64> {
    let cfg = Config::from_json(&config.0);
    let ctx = PlanCtx::new(urdf, cfg.clone());
    let kp = kp_vector(kp_spec);
    let tau = ctx.gravity(&q6);
    gravity_sag(&tau, &kp, &cfg).to_vec()
}

/// A joint-space move with a hold (`traj.joint_move`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_joint_move(
    q_from: Vec<f64>,
    q_to: Vec<f64>,
    seconds: f64,
    config: pgrx::JsonB,
    hz: default!(Option<f64>, "NULL"),
    hold_s: default!(f64, 0.4),
    limits: default!(pgrx::JsonB, "null"),
    label: default!(&str, "''"),
) -> pgrx::JsonB {
    let cfg = Config::from_json(&config.0);
    if q_from.len() != 7 || q_to.len() != 7 {
        panic!("a joint move needs 7 angles at both ends");
    }
    let mut qf = [0.0; 7];
    let mut qt = [0.0; 7];
    qf.copy_from_slice(&q_from);
    qt.copy_from_slice(&q_to);
    let lim = parse_limits(&limits.0, &cfg);
    let (payload, _) = joint_move_impl(
        qf,
        qt,
        seconds,
        &cfg,
        hz.unwrap_or(cfg.default_hz),
        hold_s,
        &lim,
        label,
    );
    pgrx::JsonB(payload)
}

/// One trajectory walking through poses in order, holding at each (`traj.joint_sequence`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_joint_sequence(
    poses: pgrx::JsonB,
    seconds: pgrx::JsonB,
    config: pgrx::JsonB,
    hz: default!(Option<f64>, "NULL"),
    hold_s: default!(f64, 0.4),
    limits: default!(pgrx::JsonB, "null"),
    label: default!(&str, "''"),
) -> pgrx::JsonB {
    let cfg = Config::from_json(&config.0);
    let parr = poses
        .0
        .as_array()
        .unwrap_or_else(|| panic!("poses must be an array"));
    let points: Vec<[f64; 7]> = parr.iter().map(q7).collect();
    if points.len() < 2 {
        panic!("a sequence needs at least two poses");
    }
    let durations: Vec<f64> = match seconds.0.as_array() {
        Some(a) => a.iter().map(|v| json_finite(v, "seconds")).collect(),
        None => {
            let s = json_finite(&seconds.0, "seconds");
            vec![s; points.len() - 1]
        }
    };
    let lim = parse_limits(&limits.0, &cfg);
    let (payload, _) = joint_sequence_impl(
        &points,
        &durations,
        &cfg,
        hz.unwrap_or(cfg.default_hz),
        hold_s,
        &lim,
        label,
    );
    pgrx::JsonB(payload)
}

/// The `/move` compute core (`planner_server.move_one` trajectory build).
#[pg_extern(immutable, parallel_safe)]
fn rebot_move_build(
    urdf: &str,
    pose: pgrx::JsonB,
    targets: pgrx::JsonB,
    options: pgrx::JsonB,
    snap: pgrx::JsonB,
    config: pgrx::JsonB,
) -> pgrx::JsonB {
    let cfg = Config::from_json(&config.0);
    let pose = pose.0;
    let options = options.0;
    let snap = snap.0;
    let ctx = PlanCtx::new(urdf, cfg.clone());
    // Do NOT pre-clamp: check encoder excursion against the 20 mrad sag gate first!
    let (mut q_from, gripper_default) = read_posture(&pose, &cfg, false);
    let tarr = targets
        .0
        .as_array()
        .unwrap_or_else(|| panic!("targets must be an array of [6]"));
    if tarr.is_empty() {
        panic!("'targets' must be a non-empty list");
    }
    let mut targets6: Vec<[f64; 6]> = Vec::with_capacity(tarr.len());
    for item in tarr {
        let a = item
            .as_array()
            .unwrap_or_else(|| panic!("each target must be six joint angles"));
        if a.len() != 6 {
            panic!("every target must be six joint angles");
        }
        let mut q = [0.0; 6];
        for j in 0..6 {
            q[j] = json_finite(&a[j], "target");
            if q[j] < cfg.limits[j][0] || q[j] > cfg.limits[j][1] {
                panic!("a target is outside the joint limits: [{:.3}]", q[j]);
            }
        }
        targets6.push(q);
    }
    let gripper = match options.get("gripper") {
        Some(v) if !v.is_null() => json_finite(v, "option 'gripper'"),
        _ => gripper_default,
    };
    let kp_spec = opt_s(&options, "kp_spec", KP_DEFAULT).to_string();
    let kp = kp_vector(&kp_spec);
    let hold = opt_f(&options, "hold", 0.0).clamp(0.0, 30.0);

    // Clamp only a small start-pose sag (<= 20 mrad); a larger excursion is a fault.
    let excursion = (0..6)
        .map(|j| (cfg.limits[j][0] - q_from[j]).max(q_from[j] - cfg.limits[j][1]))
        .fold(0.0_f64, f64::max);
    if excursion > 0.02 {
        panic!(
            "start pose is {:.1} mrad outside joint limits (above 20 mrad sag clamp): inspect encoders before moving",
            1000.0 * excursion
        );
    }
    if excursion > 0.0 {
        for j in 0..6 {
            q_from[j] = q_from[j].clamp(cfg.limits[j][0], cfg.limits[j][1]);
        }
    }

    let lift6 = unpark_pose_impl(&q_from, &cfg);
    let unparked = (0..6).any(|j| (lift6[j] - q_from[j]).abs() > 1e-9);
    if unparked {
        targets6.insert(0, lift6);
    }

    let mut chain: Vec<[f64; 6]> = vec![q_from];
    chain.extend(targets6.iter().copied());
    for index in 0..chain.len() - 1 {
        if !ctx.path_safe(&chain[index], &chain[index + 1]) {
            panic!(
                "leg {} of the move dips within a link radius of the worktop; move the arm clear first",
                index + 1
            );
        }
    }

    let mut commands: Vec<[f64; 6]> = Vec::with_capacity(targets6.len());
    let mut applied: Vec<f64> = Vec::with_capacity(targets6.len());
    for target in &targets6 {
        let tau = ctx.gravity(target);
        let extra = sag_correction(target, &tau, &snap, &kp_spec, &cfg);
        let cmd = aim_with_ctx(&ctx, target, &kp, &extra, 1.0, None);
        let mut clipped = [0.0; 6];
        for j in 0..6 {
            clipped[j] = cmd[j].clamp(cfg.limits[j][0], cfg.limits[j][1]);
        }
        let max_off = (0..6)
            .map(|j| (clipped[j] - target[j]).abs())
            .fold(0.0_f64, f64::max);
        applied.push((1000.0 * max_off * 10.0).round_ties_even() / 10.0);
        commands.push(clipped);
    }

    let mut cmd_chain: Vec<[f64; 6]> = vec![q_from];
    cmd_chain.extend(commands.iter().copied());
    for index in 0..cmd_chain.len() - 1 {
        if !ctx.path_safe(&cmd_chain[index], &cmd_chain[index + 1]) {
            panic!(
                "sag-compensated leg {} of the move violates worktop or self-collision clearance; move the arm clear first",
                index + 1
            );
        }
    }
    let mut wanted: Vec<f64> = (0..cmd_chain.len() - 1)
        .map(|i| seconds_for(&cmd_chain[i], &cmd_chain[i + 1], &cfg))
        .collect();
    if let Some(first) = wanted.first_mut() {
        *first = first.max(gripper_seconds(gripper - gripper_default, &cfg));
    }
    let given = options.get("seconds");
    let seconds: Vec<f64> = match given.and_then(|v| v.as_array()) {
        Some(arr) => {
            let mut g: Vec<f64> = arr.iter().map(|v| json_finite(v, "seconds")).collect();
            if unparked {
                g.insert(0, wanted[0]);
            }
            if g.len() != wanted.len() {
                panic!(
                    "'seconds' must be one per leg ({} got {})",
                    wanted.len(),
                    g.len()
                );
            }
            (0..wanted.len()).map(|i| wanted[i].max(g[i])).collect()
        }
        None => match given.and_then(|v| v.as_f64()) {
            Some(s) => {
                if !s.is_finite() {
                    panic!("seconds must be finite");
                }
                wanted.iter().map(|w| w.max(s)).collect()
            }
            None => wanted.clone(),
        },
    };
    let seconds: Vec<f64> = seconds
        .iter()
        .map(|s| s.clamp(cfg.min_seconds, cfg.max_seconds))
        .collect();

    let mut points: Vec<[f64; 7]> = Vec::with_capacity(cmd_chain.len());
    for pose6 in &cmd_chain {
        let mut p = [0.0; 7];
        p[..6].copy_from_slice(pose6);
        p[6] = gripper;
        points.push(p);
    }
    // Start from the arm's actual current gripper angle so motor 7 ramps smoothly
    // on both single-target moves and multi-pose sequences (no t=0 jump).
    points[0][6] = gripper_default;
    let q_from7 = points[0];

    let lim = limits7(&cfg);
    let (payload, stats) = if targets6.len() == 1 {
        let label = format!(
            "calibration move to [{}]",
            targets6[0]
                .iter()
                .map(|v| format!("{v:+.2}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        joint_move_impl(
            q_from7,
            points[points.len() - 1],
            seconds[0],
            &cfg,
            cfg.default_hz,
            hold,
            &lim,
            &label,
        )
    } else {
        let label = format!("{} poses, one pass", targets6.len());
        joint_sequence_impl(&points, &seconds, &cfg, cfg.default_hz, hold, &lim, &label)
    };
    let total_s: f64 = seconds.iter().sum();
    let summary = json!({
        "poses": targets6.len(),
        "seconds": (total_s * 100.0).round_ties_even() / 100.0,
        "leg_seconds": seconds,
        "hold": hold,
        "sag_mrad": applied,
        "unparked": unparked,
        "waypoints": stats["waypoints"],
        "duration_s": stats["duration_s"],
    });
    pgrx::JsonB(json!({ "payload": payload, "summary": summary }))
}
