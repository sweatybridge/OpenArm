//! Trapezoid easing, via-chain fillets, payload assembly & validation.

use serde_json::{json, Value};

use crate::config::{json_finite, Config};

use super::{validate_hz, MAX_WAYPOINTS, MIT_POSITION_LIMIT};

// ── timing / sag (ports of traj.ease_fraction, sweep.*) ──────────────────── //

pub(super) fn ramp_ratio(duration: f64, ramp: f64) -> f64 {
    (ramp / duration.max(1e-9)).clamp(1e-9, 0.5)
}

pub(super) fn ease_fraction(u: f64, duration: f64, cfg: &Config) -> f64 {
    let r = ramp_ratio(duration, cfg.ramp_s);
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

pub(super) fn seconds_for_travel(travel: f64, cfg: &Config) -> f64 {
    let peak_time = travel / cfg.peak_speed + cfg.ramp_s;
    let cruise_cap = travel / cfg.min_cruise_speed + cfg.ramp_s;
    cfg.min_seconds
        .max(cfg.max_seconds.min(peak_time).min(cruise_cap))
}

pub(super) fn seconds_for(a: &[f64], b: &[f64], cfg: &Config) -> f64 {
    let travel = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (y - x).abs())
        .fold(0.0_f64, f64::max);
    seconds_for_travel(travel, cfg)
}

pub(super) fn gripper_seconds(travel: f64, cfg: &Config) -> f64 {
    if !travel.is_finite() {
        return 0.0;
    }
    (std::f64::consts::PI / 2.0) * travel.abs() / cfg.gripper_peak_speed
}

// ── via pass-through chains ──────────────────────────────────────────────── //

pub(super) fn chain_path(poses: &[[f64; 6]], radius: f64, cfg: &Config) -> (Vec<[f64; 6]>, Vec<f64>) {
    let line_samples = cfg.chain_line_samples;
    let fillet_samples = cfg.chain_fillet_samples;
    if poses.len() < 2 {
        panic!("a chain needs at least two poses, got {}", poses.len());
    }
    if !poses.iter().all(|p| p.iter().all(|v| v.is_finite())) {
        panic!("chain poses must be finite");
    }
    let norm = |v: &[f64; 6]| -> f64 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt()
    };
    let sub = |a: &[f64; 6], b: &[f64; 6]| -> [f64; 6] {
        let mut d = [0.0; 6];
        for j in 0..6 {
            d[j] = a[j] - b[j];
        }
        d
    };
    let lengths: Vec<f64> = (0..poses.len() - 1)
        .map(|i| norm(&sub(&poses[i + 1], &poses[i])))
        .collect();
    let mut samples: Vec<[f64; 6]> = vec![poses[0]];
    let mut cursor = poses[0];
    for index in 1..poses.len() - 1 {
        let knot = poses[index];
        let span_in = lengths[index - 1];
        let span_out = lengths[index];
        let r = radius.min(span_in / 2.0).min(span_out / 2.0);
        if r > 1e-9 && span_in > 1e-12 && span_out > 1e-12 {
            let mut u_in = [0.0; 6];
            let mut u_out = [0.0; 6];
            let mut p0 = [0.0; 6];
            let mut p1 = [0.0; 6];
            let mut p2 = [0.0; 6];
            let mut p3 = [0.0; 6];
            let mut p4 = [0.0; 6];
            let mut p5 = [0.0; 6];
            for j in 0..6 {
                u_in[j] = (knot[j] - poses[index - 1][j]) / span_in;
                u_out[j] = (poses[index + 1][j] - knot[j]) / span_out;
                p0[j] = knot[j] - u_in[j] * r;
                p1[j] = knot[j] - u_in[j] * (0.65 * r);
                p2[j] = knot[j] - u_in[j] * (0.30 * r);
                p3[j] = knot[j] + u_out[j] * (0.30 * r);
                p4[j] = knot[j] + u_out[j] * (0.65 * r);
                p5[j] = knot[j] + u_out[j] * r;
            }
            for step in 1..=line_samples {
                let f = step as f64 / line_samples as f64;
                let mut s = [0.0; 6];
                for j in 0..6 {
                    s[j] = cursor[j] + (p0[j] - cursor[j]) * f;
                }
                samples.push(s);
            }
            for step in 1..=fillet_samples {
                let t = step as f64 / fillet_samples as f64;
                let o = 1.0 - t;
                let o2 = o * o;
                let o3 = o2 * o;
                let o4 = o3 * o;
                let o5 = o4 * o;
                let t2 = t * t;
                let t3 = t2 * t;
                let t4 = t3 * t;
                let t5 = t4 * t;
                let mut s = [0.0; 6];
                for j in 0..6 {
                    s[j] = o5 * p0[j]
                        + 5.0 * o4 * t * p1[j]
                        + 10.0 * o3 * t2 * p2[j]
                        + 10.0 * o2 * t3 * p3[j]
                        + 5.0 * o * t4 * p4[j]
                        + t5 * p5[j];
                }
                samples.push(s);
            }
            cursor = p5;
        } else {
            for step in 1..=line_samples {
                let f = step as f64 / line_samples as f64;
                let mut s = [0.0; 6];
                for j in 0..6 {
                    s[j] = cursor[j] + (knot[j] - cursor[j]) * f;
                }
                samples.push(s);
            }
            cursor = knot;
        }
    }
    for step in 1..=line_samples {
        let f = step as f64 / line_samples as f64;
        let mut s = [0.0; 6];
        for j in 0..6 {
            s[j] = cursor[j] + (poses[poses.len() - 1][j] - cursor[j]) * f;
        }
        samples.push(s);
    }
    let mut arc: Vec<f64> = Vec::with_capacity(samples.len());
    arc.push(0.0);
    let mut acc = 0.0;
    for i in 1..samples.len() {
        acc += norm(&sub(&samples[i], &samples[i - 1]));
        arc.push(acc);
    }
    (samples, arc)
}

pub(super) fn chain_travel(samples: &[[f64; 6]]) -> f64 {
    let mut sums = [0.0_f64; 6];
    for w in samples.windows(2) {
        for j in 0..6 {
            sums[j] += (w[1][j] - w[0][j]).abs();
        }
    }
    sums.iter().cloned().fold(0.0_f64, f64::max)
}

pub(super) fn chain_series(
    samples: &[[f64; 6]],
    arc: &[f64],
    seconds: f64,
    hz: f64,
    cfg: &Config,
) -> Vec<[f64; 6]> {
    let total = *arc.last().unwrap();
    let count = (seconds.max(0.2) * hz).round_ties_even().max(2.0) as usize;
    if count > MAX_WAYPOINTS {
        panic!("chain produces too many waypoints ({count})");
    }
    let duration = count as f64 / hz;
    let mut out: Vec<[f64; 6]> = Vec::with_capacity(count);
    for index in 1..=count {
        let target = ease_fraction(index as f64 / count as f64, duration, cfg) * total;
        let slot = (arc.partition_point(|&a| a <= target) as isize - 1)
            .clamp(0, arc.len() as isize - 2) as usize;
        let span = arc[slot + 1] - arc[slot];
        let weight = if span <= 1e-12 {
            0.0
        } else {
            (target - arc[slot]) / span
        };
        let mut s = [0.0; 6];
        for j in 0..6 {
            s[j] = samples[slot][j] + (samples[slot + 1][j] - samples[slot][j]) * weight;
        }
        out.push(s);
    }
    let last = *samples.last().unwrap();
    *out.last_mut().unwrap() = last;
    out
}

// ── trajectory assembly & validation ─────────────────────────────────────── //

#[derive(Clone)]
pub(super) struct Wp {
    pub(super) t: f64,
    pub(super) q: [f64; 7],
    pub(super) tau: [f64; 7],
}

pub(super) fn round6(v: f64) -> f64 {
    (v * 1e6).round_ties_even() / 1e6
}

pub(super) fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

pub(super) fn validate_payload(p: &Value, cfg: &Config) -> Value {
    if p.get("format").and_then(|v| v.as_str()) != Some("rebot-joint-trajectory") {
        panic!("trajectory format must be 'rebot-joint-trajectory'");
    }
    let hz = p
        .get("control_hz")
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| panic!("trajectory missing control_hz"));
    validate_hz(hz);
    let ids = p
        .get("ids")
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("trajectory missing ids"));
    if ids.len() != 7 {
        panic!("trajectory ids must have 7 entries, got {}", ids.len());
    }
    let wps = p["waypoints"]
        .as_array()
        .unwrap_or_else(|| panic!("no waypoints"));
    if wps.len() < 2 {
        panic!("need at least two waypoints, got {}", wps.len());
    }
    let lim = p
        .get("limits")
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("trajectory missing limits"));
    if lim.len() != 7 {
        panic!("trajectory limits must have 7 entries, got {}", lim.len());
    }
    let mut lim_pairs = [[0.0; 2]; 7];
    for j in 0..7 {
        let pair = lim[j]
            .as_array()
            .unwrap_or_else(|| panic!("trajectory limits[{j}] must be [lo, hi]"));
        if pair.len() != 2 {
            panic!("trajectory limits[{j}] must be [lo, hi]");
        }
        let lo = json_finite(&pair[0], "limits.lo");
        let hi = json_finite(&pair[1], "limits.hi");
        if lo > hi {
            panic!("trajectory limits[{j}] has lo ({lo}) > hi ({hi})");
        }
        lim_pairs[j] = [lo, hi];
    }

    let max_v_ceiling = cfg.max_joint_step * hz.clamp(5.0, 200.0) * 1.001 + 1e-6;
    let first_has_tau = wps[0].get("tau").and_then(|v| v.as_array()).is_some();
    let first_has_v = wps[0].get("v").and_then(|v| v.as_array()).is_some();
    let mut times: Vec<f64> = Vec::with_capacity(wps.len());
    let mut prev_q = [0.0; 7];
    let mut peak_tau = 0.0_f64;
    let mut peak_v = 0.0_f64;
    let mut max_step = 0.0_f64;

    for (i, wp) in wps.iter().enumerate() {
        let qa = wp["q"]
            .as_array()
            .unwrap_or_else(|| panic!("waypoint {i} missing q"));
        if qa.len() != 7 {
            panic!("waypoint {i} has {} values for 7 motors", qa.len());
        }
        let mut q = [0.0; 7];
        for j in 0..7 {
            q[j] = json_finite(&qa[j], "waypoint q");
        }
        let t = json_finite(&wp["t"], "waypoint t");
        times.push(t);

        let tau_opt = wp.get("tau").and_then(|v| v.as_array());
        if tau_opt.is_some() != first_has_tau {
            panic!("waypoint {i}: tau must be present on all waypoints or none");
        }
        const EFFORT_LIMITS: [f64; 7] = [36.0, 36.0, 36.0, 14.0, 14.0, 14.0, 17.0];
        const VELOCITY_LIMITS: [f64; 7] = [20.0, 20.0, 20.0, 40.0, 40.0, 40.0, 50.0];

        if let Some(tau) = tau_opt {
            if tau.len() != 7 {
                panic!("waypoint {i}: tau must have 7 values, got {}", tau.len());
            }
            for (j, v) in tau.iter().enumerate() {
                let tj = json_finite(v, "waypoint tau").abs();
                if tj > EFFORT_LIMITS[j] + 1e-6 {
                    panic!(
                        "joint {} feedforward torque {tj:.3} Nm at waypoint {i} exceeds URDF/motor limit {:.1} Nm",
                        j + 1,
                        EFFORT_LIMITS[j]
                    );
                }
                peak_tau = peak_tau.max(tj);
            }
        }

        let v_opt = wp.get("v").and_then(|v| v.as_array());
        if v_opt.is_some() != first_has_v {
            panic!("waypoint {i}: v must be present on all waypoints or none");
        }
        if let Some(vel) = v_opt {
            if vel.len() != 7 {
                panic!("waypoint {i}: v must have 7 values, got {}", vel.len());
            }
            for (j, v) in vel.iter().enumerate() {
                let vj = json_finite(v, "waypoint v").abs();
                let limit = max_v_ceiling.min(VELOCITY_LIMITS[j]);
                if vj > limit + 1e-6 {
                    panic!(
                        "joint {} velocity {vj:.3} rad/s at waypoint {i} exceeds limit {limit:.2}",
                        j + 1
                    );
                }
                peak_v = peak_v.max(vj);
            }
        }

        for j in 0..7 {
            let [lo, hi] = lim_pairs[j];
            if q[j] < lo - cfg.limit_tol || q[j] > hi + cfg.limit_tol {
                panic!(
                    "joint {} leaves its limit [{lo:.3}, {hi:.3}]: {:.3}",
                    j + 1,
                    q[j]
                );
            }
        }
        for j in 0..7 {
            if q[j].abs() > MIT_POSITION_LIMIT + cfg.limit_tol {
                panic!("joint {} at waypoint {i} outside the MIT range", j + 1);
            }
        }
        if i == 0 && times[0] < 0.0 {
            panic!("waypoint 0 time must be >= 0, got {}", times[0]);
        }
        if i > 0 {
            let step = max_diff(&q, &prev_q);
            if step > cfg.max_joint_step {
                panic!(
                    "waypoints {}->{i} jump {step:.3} rad, above the {:.2} sanity limit",
                    i - 1,
                    cfg.max_joint_step
                );
            }
            max_step = max_step.max(step);
            if times[i] <= times[i - 1] {
                panic!("waypoint times must be strictly increasing");
            }
        }
        prev_q = q;
    }
    json!({
        "waypoints": wps.len(),
        "duration_s": times[times.len() - 1] - times[0],
        "peak_tau": peak_tau,
        "peak_v": peak_v,
        "max_step_rad": max_step,
    })
}

pub(super) fn build_payload(
    waypoints: &[Wp],
    hz: f64,
    limits: &[[f64; 2]; 7],
    steps: &str,
    extra: Value,
    hold_start: Option<f64>,
    hold_end: Option<f64>,
    with_tau: bool,
    cfg: &Config,
) -> (Value, Value) {
    let hz = validate_hz(hz);
    let n = waypoints.len();
    let times: Vec<f64> = waypoints.iter().map(|w| round6(w.t)).collect();
    let mut entries: Vec<Value> = Vec::with_capacity(n);
    for (i, wp) in waypoints.iter().enumerate() {
        let mut e = json!({ "t": times[i], "q": wp.q.to_vec() });
        if with_tau {
            e["tau"] = json!(wp.tau.to_vec());
        }
        if n >= 2 {
            let (ai, bi) = if i == 0 {
                (1, 0)
            } else if i == n - 1 {
                (n - 1, n - 2)
            } else {
                (i + 1, i - 1)
            };
            let dt = times[ai] - times[bi];
            let at_rest = (i > 0 && max_diff(&wp.q, &waypoints[i - 1].q) <= 1e-9)
                || (i + 1 < n && max_diff(&wp.q, &waypoints[i + 1].q) <= 1e-9);
            let v: Vec<f64> = if dt <= 1e-9 || at_rest {
                vec![0.0; 7]
            } else {
                (0..7)
                    .map(|j| round6((waypoints[ai].q[j] - waypoints[bi].q[j]) / dt))
                    .collect()
            };
            e["v"] = json!(v);
        }
        entries.push(e);
    }
    let duration = if n > 0 { times[n - 1] } else { 0.0 };
    let mut payload = json!({
        "format": "rebot-joint-trajectory",
        "version": 1,
        "control_hz": hz,
        "ids": [1, 2, 3, 4, 5, 6, 7],
        "limits": limits.iter().map(|l| json!([l[0], l[1]])).collect::<Vec<_>>(),
        "steps": steps,
        "duration_s": duration,
        "waypoints": entries,
    });
    if let (Some(hs), Some(he)) = (hold_start, hold_end) {
        payload["hold_start_s"] = json!(round6(hs));
        payload["hold_end_s"] = json!(round6(he));
    }
    if let Value::Object(map) = extra {
        for (k, v) in map {
            if !v.is_null() {
                payload[k] = v;
            }
        }
    }
    let stats = validate_payload(&payload, cfg);
    (payload, stats)
}

// ── shared helpers ───────────────────────────────────────────────────────── //

pub(super) fn opt_f(options: &Value, key: &str, default: f64) -> f64 {
    match options.get(key) {
        None | Some(Value::Null) => default,
        Some(v) => json_finite(v, &format!("option '{key}'")),
    }
}

pub(super) fn opt_nonneg_f(obj: &Value, key: &str, fallback: f64) -> f64 {
    let val = match obj.get(key) {
        None | Some(Value::Null) => fallback,
        Some(v) => json_finite(v, key),
    };
    if val < 0.0 {
        panic!("'{key}' must be >= 0, got {val}");
    }
    val
}

pub(super) fn opt_b(options: &Value, key: &str, default: bool) -> bool {
    options
        .get(key)
        .and_then(|v| v.as_bool())
        .unwrap_or(default)
}

pub(super) fn opt_s<'a>(options: &'a Value, key: &str, default: &'a str) -> &'a str {
    options
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
}

pub(super) fn read_posture(dump: &Value, cfg: &Config, clamp_limits: bool) -> ([f64; 6], f64) {
    let ids = dump["ids"]
        .as_array()
        .unwrap_or_else(|| panic!("dump needs ids"));
    if ids.len() < 6 {
        panic!("dump ids must have at least 6 entries, got {}", ids.len());
    }
    let ids6: Vec<i64> = ids
        .iter()
        .take(6)
        .map(|v| v.as_i64().unwrap_or_else(|| panic!("dump ids must be integers")))
        .collect();
    if ids6 != vec![1, 2, 3, 4, 5, 6] {
        panic!("expected motor ids 1..6 first, got {ids6:?}");
    }
    let qdump = dump["q"]
        .as_array()
        .unwrap_or_else(|| panic!("dump needs q"));
    if qdump.len() < 6 {
        panic!("dump q must have at least 6 angles, got {}", qdump.len());
    }
    let mut q = [0.0; 6];
    for j in 0..6 {
        let val = json_finite(&qdump[j], "dump q");
        q[j] = if clamp_limits {
            val.clamp(cfg.limits[j][0], cfg.limits[j][1])
        } else {
            val
        };
    }
    let gripper = match qdump.get(6) {
        Some(v) if !v.is_null() => json_finite(v, "dump q[6]"),
        _ => cfg.motor7_closed,
    };
    (q, gripper)
}

pub(super) fn limits7(cfg: &Config) -> [[f64; 2]; 7] {
    let mut l = [[0.0; 2]; 7];
    for j in 0..6 {
        l[j] = [cfg.limits[j][0], cfg.limits[j][1]];
    }
    l[6] = [-0.1, 5.0];
    l
}
