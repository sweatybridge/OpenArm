//! Gravity sag compensation, KP parsing, park taper & unpark pose helpers.

use serde_json::{json, Value};

use crate::config::Config;

use super::clik::PlanCtx;
use super::traj::Wp;
use super::KP_DEFAULT;

pub(super) fn kp_vector(spec: &str) -> [f64; 6] {
    let trimmed = spec.trim();
    let effective = if trimmed.is_empty() || trimmed == "default" {
        KP_DEFAULT
    } else {
        trimmed
    };
    let mut base = 50.0;
    let mut overrides = [None::<f64>; 6];
    for part in effective.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((k, v)) = part.split_once(':') {
            let idx = k
                .trim()
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("bad kp motor id in '{part}'"));
            let val = v
                .trim()
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("bad kp value in '{part}'"));
            if !val.is_finite() || val <= 0.0 {
                panic!("kp must be finite and > 0, got {val} in '{part}'");
            }
            if (1..=6).contains(&idx) {
                overrides[idx - 1] = Some(val);
            }
        } else {
            let b = part
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("bad kp spec token '{part}'"));
            if !b.is_finite() || b <= 0.0 {
                panic!("base kp must be finite and > 0, got {b}");
            }
            base = b;
        }
    }
    let mut out = [base; 6];
    for i in 0..6 {
        if let Some(v) = overrides[i] {
            out[i] = v;
        }
    }
    out
}

pub(super) fn gravity_sag(tau: &[f64], kp: &[f64; 6], cfg: &Config) -> [f64; 6] {
    let mut s = [0.0; 6];
    for j in 0..6 {
        s[j] = (tau[j] / kp[j]).clamp(-cfg.sag_limit_rad, cfg.sag_limit_rad);
    }
    s
}

pub(super) const SAG_ENVELOPE_TAPER_RAD: f64 = 0.25;
pub(super) const SAG_TAU_TAPER_NM: f64 = 1.0;

pub(super) fn try_kp_vector(spec: &str) -> Option<[f64; 6]> {
    let trimmed = spec.trim();
    let effective = if trimmed.is_empty() || trimmed == "default" {
        KP_DEFAULT
    } else {
        trimmed
    };
    let mut base = 50.0;
    let mut overrides = [None::<f64>; 6];
    for part in effective.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((k, v)) = part.split_once(':') {
            let idx = k.trim().parse::<usize>().ok()?;
            let val = v.trim().parse::<f64>().ok()?;
            if !val.is_finite() || val <= 0.0 {
                return None;
            }
            if (1..=6).contains(&idx) {
                overrides[idx - 1] = Some(val);
            }
        } else {
            let b = part.parse::<f64>().ok()?;
            if !b.is_finite() || b <= 0.0 {
                return None;
            }
            base = b;
        }
    }
    let mut out = [base; 6];
    for i in 0..6 {
        if let Some(v) = overrides[i] {
            out[i] = v;
        }
    }
    Some(out)
}

pub(super) fn kp_keys_match(a: &str, b: &str) -> bool {
    let sa = a.trim();
    let sb = b.trim();
    if sa == sb {
        return true;
    }
    match (try_kp_vector(sa), try_kp_vector(sb)) {
        (Some(va), Some(vb)) => (0..6).all(|j| (va[j] - vb[j]).abs() <= 1e-6),
        _ => false,
    }
}

pub(super) fn smoothstep_taper(value: f64, lo: f64, hi: f64, taper: f64) -> f64 {
    let dist = if value < lo {
        lo - value
    } else if value > hi {
        value - hi
    } else {
        0.0
    };
    if dist <= 0.0 {
        return 1.0;
    }
    if dist >= taper || taper <= 0.0 {
        return 0.0;
    }
    let u = dist / taper;
    1.0 - (3.0 * u * u - 2.0 * u * u * u)
}

pub(super) const SOFT_CLAMP_MARGIN_RAD: f64 = 0.12;
pub(super) const PARK_J2_LO_RAD: f64 = 0.02;
pub(super) const PARK_J2_HI_RAD: f64 = 0.10;
pub(super) const PARK_J3_LO_RAD: f64 = 0.05;
pub(super) const PARK_J3_HI_RAD: f64 = 0.14;

/// C2 quintic smootherstep from 0 at the mechanical park fold to 1 once unparked.
pub(super) fn park_sag_taper(q: &[f64]) -> f64 {
    if q.len() < 3 {
        return 1.0;
    }
    let u2 = ((q[1] - PARK_J2_LO_RAD) / (PARK_J2_HI_RAD - PARK_J2_LO_RAD)).clamp(0.0, 1.0);
    let u3 = ((q[2] - PARK_J3_LO_RAD) / (PARK_J3_HI_RAD - PARK_J3_LO_RAD)).clamp(0.0, 1.0);
    let s2 = u2 * u2 * u2 * (10.0 - 15.0 * u2 + 6.0 * u2 * u2);
    let s3 = u3 * u3 * u3 * (10.0 - 15.0 * u3 + 6.0 * u3 * u3);
    1.0 - (1.0 - s2) * (1.0 - s3)
}

pub(super) const INNER_HORIZONTAL_WARN_RADIUS_M: f64 = 0.43;
pub(super) const INNER_HORIZONTAL_WARN_PITCH_DEG: f64 = 25.0;

pub(super) fn inner_horizontal_pitch_warning(
    label: &str,
    radius_m: f64,
    entry: &str,
    pitch_deg: f64,
) -> Option<String> {
    if entry == "front"
        && radius_m < INNER_HORIZONTAL_WARN_RADIUS_M
        && pitch_deg >= INNER_HORIZONTAL_WARN_PITCH_DEG
    {
        Some(format!(
            "{label}: horizontal entry at r={radius_m:.2} m fell back to {pitch_deg:.0} deg pitch (inner workspace < {INNER_HORIZONTAL_WARN_RADIUS_M:.2} m); prefer entry=\"vertical\" (top-down) for level grasps at inner radii"
        ))
    } else {
        None
    }
}

pub(super) fn soft_clamp_sag(q: &[f64], cmd: &[f64; 6], limits: &[[f64; 2]; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for j in 0..6 {
        let lo = limits[j][0];
        let hi = limits[j][1];
        let qj = q[j].clamp(lo, hi);
        let delta = cmd[j] - qj;
        let ad = delta.abs();
        let delta_eff = if ad <= 1e-12 {
            0.0
        } else {
            let headroom = if delta > 0.0 {
                (hi - qj).max(0.0)
            } else {
                (qj - lo).max(0.0)
            };
            let margin = SOFT_CLAMP_MARGIN_RAD.max(3.0 * ad);
            if headroom >= margin {
                delta
            } else if headroom <= 0.0 {
                0.0
            } else {
                let t = headroom / margin;
                let omt = 1.0 - t;
                delta * (1.0 - omt * omt * omt)
            }
        };
        out[j] = (qj + delta_eff).clamp(lo, hi);
    }
    out
}

pub(super) fn sag_correction_weights(
    q: &[f64],
    tau: &[f64],
    snap: &Value,
    kp_key: &str,
    cfg: &Config,
    with_tau: bool,
) -> ([f64; 6], [f64; 6]) {
    let mut extra = [0.0; 6];
    let mut weights = [0.0; 6];
    let map = match snap.get("sag_map") {
        Some(m) if m.is_object() => m,
        _ => return (extra, weights),
    };
    let zk = snap
        .get("zeros_key")
        .and_then(|v| v.as_str())
        .unwrap_or("none");
    let map_kp = map.get("kp_key").and_then(|v| v.as_str()).unwrap_or("");
    if !kp_keys_match(map_kp, kp_key) {
        return (extra, weights);
    }
    if map
        .get("zeros_key")
        .and_then(|v| v.as_str())
        .unwrap_or("none")
        != zk
    {
        return (extra, weights);
    }
    // Key on MIT gravity feedforward (`with_tau`) and dynamics provenance
    // (`dynamics_key`, Issue #16 P0) so pre-tau_ff / legacy-URDF maps never
    // double-compensate active trajectories.
    match map.get("with_tau").and_then(|v| v.as_bool()) {
        None => {
            if with_tau {
                return (extra, weights);
            }
        }
        Some(mt) => {
            if mt != with_tau {
                return (extra, weights);
            }
        }
    }
    let expected_dyn = cfg.dynamics_key();
    let map_dyn = map
        .get("dynamics_key")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if map_dyn != expected_dyn {
        return (extra, weights);
    }
    let env = map.get("envelope").cloned().unwrap_or(json!({}));
    let tau_min = env.get("tau_min").and_then(|v| v.as_array());
    let tau_max = env.get("tau_max").and_then(|v| v.as_array());
    let use_tau = tau_min.map(|a| a.len() >= 6).unwrap_or(false)
        && tau_max.map(|a| a.len() >= 6).unwrap_or(false);
    let q_min = env.get("q_min").and_then(|v| v.as_array());
    let q_max = env.get("q_max").and_then(|v| v.as_array());
    let per = match map.get("per_motor") {
        Some(p) => p,
        None => return (extra, weights),
    };
    for j in 0..6 {
        let w = if use_tau {
            let lo = tau_min
                .and_then(|a| a.get(j))
                .and_then(|v| v.as_f64())
                .unwrap_or(f64::NEG_INFINITY);
            let hi = tau_max
                .and_then(|a| a.get(j))
                .and_then(|v| v.as_f64())
                .unwrap_or(f64::INFINITY);
            let taper = SAG_TAU_TAPER_NM.max(0.25 * (hi - lo).max(0.0));
            smoothstep_taper(tau[j], lo, hi, taper)
        } else {
            let lo = q_min
                .and_then(|a| a.get(j))
                .and_then(|v| v.as_f64())
                .unwrap_or(f64::NEG_INFINITY);
            let hi = q_max
                .and_then(|a| a.get(j))
                .and_then(|v| v.as_f64())
                .unwrap_or(f64::INFINITY);
            smoothstep_taper(q[j], lo, hi, SAG_ENVELOPE_TAPER_RAD)
        };
        weights[j] = w;
        if w > 0.0 {
            if let Some(m) = per.get(&(j + 1).to_string()) {
                let a = m.get("a").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let b = m.get("b").and_then(|v| v.as_f64()).unwrap_or(0.0);
                extra[j] =
                    ((a * tau[j] + b) * w).clamp(-cfg.sag_limit_rad, cfg.sag_limit_rad);
            }
        }
    }
    (extra, weights)
}

pub(super) fn sag_correction(q: &[f64], tau: &[f64], snap: &Value, kp_key: &str, cfg: &Config) -> [f64; 6] {
    sag_correction_weights(q, tau, snap, kp_key, cfg, false).0
}

pub(super) fn unpark_pose_impl(q: &[f64; 6], cfg: &Config) -> [f64; 6] {
    let mut out = *q;
    if out[2] >= 0.05 {
        return out;
    }
    out[2] = (out[2] + 8.0_f64.to_radians()).min(cfg.limits[2][1]);
    out
}

// ── sag compensation ─────────────────────────────────────────────────────── //

pub(super) fn aim_with_ctx(
    ctx: &PlanCtx,
    target: &[f64],
    kp: &[f64; 6],
    extra: &[f64; 6],
    base_scale: f64,
    _blend_weights: Option<&[f64; 6]>,
) -> [f64; 6] {
    let sag_at = |q: &[f64]| -> [f64; 6] {
        let tau = ctx.gravity(q);
        let g = gravity_sag(&tau, kp, &ctx.cfg);
        let mut t = [0.0; 6];
        for j in 0..6 {
            t[j] = (base_scale * g[j] + extra[j])
                .clamp(-ctx.cfg.sag_limit_rad, ctx.cfg.sag_limit_rad);
        }
        t
    };
    let mut command = [0.0; 6];
    let s0 = sag_at(target);
    for j in 0..6 {
        command[j] = target[j] + s0[j];
    }
    for _ in 0..2 {
        let s = sag_at(&command);
        for j in 0..6 {
            command[j] = target[j] + s[j];
        }
    }
    command
}

pub(super) fn compensate(
    ctx: &PlanCtx,
    waypoints: &[Wp],
    snap: &Value,
    kp_spec: &str,
    kp: &[f64; 6],
    vertical_entry: bool,
) -> Vec<Wp> {
    let base_scale = if vertical_entry {
        ctx.cfg.vertical_sag_scale
    } else {
        ctx.cfg.tau_sag_scale
    };
    let extra_scale = if vertical_entry {
        ctx.cfg.vertical_sag_scale / ctx.cfg.tau_sag_scale.max(1e-6)
    } else {
        1.0
    };
    let mut out = Vec::with_capacity(waypoints.len());
    for wp in waypoints {
        let q6 = &wp.q[..6];
        let tau = ctx.gravity(q6);
        let (raw_extra, _weights) = sag_correction_weights(q6, &tau, snap, kp_spec, &ctx.cfg, true);
        let mut extra = [0.0; 6];
        for j in 0..6 {
            extra[j] = raw_extra[j] * extra_scale;
        }
        let aimed = aim_with_ctx(ctx, q6, kp, &extra, base_scale, None);
        let park_w = park_sag_taper(q6);
        let mut tapered = [0.0; 6];
        for j in 0..6 {
            tapered[j] = q6[j] + (aimed[j] - q6[j]) * park_w;
        }
        let clamped = soft_clamp_sag(q6, &tapered, &ctx.cfg.limits);
        let mut q = [0.0; 7];
        q[..6].copy_from_slice(&clamped);
        q[6] = wp.q[6];
        let g = ctx.gravity_urdf(&q[..6]);
        let mut tau7 = [0.0; 7];
        tau7[..6].copy_from_slice(&g);
        out.push(Wp {
            t: wp.t,
            q,
            tau: tau7,
        });
    }
    out
}
