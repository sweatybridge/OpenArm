//! Pure-Rust proprioceptive probe window extraction and fail-closed telemetry
//! classifiers (`rebot_summarize_grasp_telemetry`, `rebot_detect_probe_plan`,
//! `rebot_evaluate_probe`).
//!
//! Parity port of `apps/host/app/probe_telemetry.py`, `apps/host/app/uncap_probe.py`,
//! and `planner_server.summarize_grasp_telemetry`, executing directly inside
//! Postgres on `evidence.plan` + `evidence.telemetry` JSONB documents.

use serde_json::{json, Value};

use crate::model::ArmModel;

fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (v * f).round() / f
}

fn finite_num(v: Option<&Value>) -> Option<f64> {
    let val = v?;
    if val.is_boolean() {
        return None;
    }
    let f = val.as_f64()?;
    if f.is_finite() {
        Some(f)
    } else {
        None
    }
}

fn finite_vec(v: Option<&Value>, n: usize) -> Option<Vec<f64>> {
    let arr = v?.as_array()?;
    if arr.len() < n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for item in arr.iter().take(n) {
        let f = finite_num(Some(item))?;
        out.push(f);
    }
    Some(out)
}

fn is_bad_vec(v: Option<&Value>, min_len: usize) -> bool {
    match v {
        Some(val) if val.is_array() => {
            let arr = val.as_array().unwrap();
            if arr.len() < min_len {
                return false;
            }
            finite_vec(Some(val), min_len).is_none()
        }
        _ => false,
    }
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        0.5 * (s[m - 1] + s[m])
    }
}

fn median_cols<const N: usize>(rows: &[[f64; N]]) -> [f64; N] {
    let mut out = [0.0; N];
    if rows.is_empty() {
        return out;
    }
    let mut col = Vec::with_capacity(rows.len());
    for j in 0..N {
        col.clear();
        for r in rows {
            col.push(r[j]);
        }
        out[j] = median(&col);
    }
    out
}

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f64>() / vals.len() as f64
}

fn max_f64(vals: &[f64]) -> f64 {
    vals.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

#[derive(Clone, Copy)]
pub struct ProbeThresholds {
    // twist_detachment (uncap_probe)
    pub lift_arm_tau_err_nm: f64,
    pub lift_follow_err_rad: f64,
    pub so101_load_delta_pct: f64,
    pub cap_hold_min_torque_nm: f64,
    pub cap_hold_min_jaw_rad: f64,
    pub free_spin_tq6_nm: f64,
    // twist_resistance
    pub twist_jam_torque_nm: f64,
    pub twist_jam_follow_rad: f64,
    // grasp_lift
    pub grasp_light_tau_nm: f64,
    pub grasp_heavy_tau_nm: f64,
    pub grasp_stuck_follow_rad: f64,
    pub grasp_so101_delta_pct: f64,
    pub grasp_hold_min_torque_nm: f64,
    pub grasp_hold_min_jaw_rad: f64,
    // press_contact
    pub press_contact_tau_nm: f64,
    pub press_click_drop_nm: f64,
    pub press_excessive_tau_nm: f64,
    pub press_excessive_follow_rad: f64,
    // slide_friction
    pub slide_high_friction_tau_nm: f64,
    pub slide_snag_tau_nm: f64,
    pub slide_snag_follow_rad: f64,
}

impl Default for ProbeThresholds {
    fn default() -> Self {
        Self {
            lift_arm_tau_err_nm: 1.20,
            lift_follow_err_rad: 0.06,
            so101_load_delta_pct: 8.0,
            cap_hold_min_torque_nm: 0.45,
            cap_hold_min_jaw_rad: 0.15,
            free_spin_tq6_nm: 0.12,
            twist_jam_torque_nm: 1.80,
            twist_jam_follow_rad: 0.08,
            grasp_light_tau_nm: 0.50,
            grasp_heavy_tau_nm: 1.20,
            grasp_stuck_follow_rad: 0.06,
            grasp_so101_delta_pct: 8.0,
            grasp_hold_min_torque_nm: 0.45,
            grasp_hold_min_jaw_rad: 0.15,
            press_contact_tau_nm: 0.35,
            press_click_drop_nm: 0.25,
            press_excessive_tau_nm: 2.20,
            press_excessive_follow_rad: 0.06,
            slide_high_friction_tau_nm: 0.90,
            slide_snag_tau_nm: 1.80,
            slide_snag_follow_rad: 0.06,
        }
    }
}

impl ProbeThresholds {
    pub fn from_json(raw: Option<&Value>) -> Self {
        let mut t = Self::default();
        let Some(obj) = raw.and_then(|v| v.as_object()) else {
            return t;
        };
        let get_bounded = |key: &str, lo: f64, hi: f64, cur: f64| -> f64 {
            match finite_num(obj.get(key)) {
                Some(v) if (lo..=hi).contains(&v) => v,
                _ => cur,
            }
        };
        t.lift_arm_tau_err_nm = get_bounded("lift_arm_tau_err_nm", 0.05, 10.0, t.lift_arm_tau_err_nm);
        t.lift_follow_err_rad = get_bounded("lift_follow_err_rad", 0.005, 0.50, t.lift_follow_err_rad);
        t.so101_load_delta_pct = get_bounded("so101_load_delta_pct", 0.5, 80.0, t.so101_load_delta_pct);
        t.cap_hold_min_torque_nm = get_bounded("cap_hold_min_torque_nm", 0.05, 5.0, t.cap_hold_min_torque_nm);
        t.cap_hold_min_jaw_rad = get_bounded("cap_hold_min_jaw_rad", 0.02, 3.0, t.cap_hold_min_jaw_rad);
        t.free_spin_tq6_nm = get_bounded("free_spin_tq6_nm", 0.01, 2.0, t.free_spin_tq6_nm);
        t.twist_jam_torque_nm = get_bounded("twist_jam_torque_nm", 0.1, 10.0, t.twist_jam_torque_nm);
        t.twist_jam_follow_rad = get_bounded("twist_jam_follow_rad", 0.005, 0.50, t.twist_jam_follow_rad);
        t.grasp_light_tau_nm = get_bounded("grasp_light_tau_nm", 0.05, 5.0, t.grasp_light_tau_nm);
        t.grasp_heavy_tau_nm = get_bounded("grasp_heavy_tau_nm", 0.10, 10.0, t.grasp_heavy_tau_nm);
        t.grasp_stuck_follow_rad = get_bounded("grasp_stuck_follow_rad", 0.005, 0.50, t.grasp_stuck_follow_rad);
        t.grasp_so101_delta_pct = get_bounded("grasp_so101_delta_pct", 0.5, 80.0, t.grasp_so101_delta_pct);
        t.press_contact_tau_nm = get_bounded("press_contact_tau_nm", 0.05, 5.0, t.press_contact_tau_nm);
        t.press_click_drop_nm = get_bounded("press_click_drop_nm", 0.05, 5.0, t.press_click_drop_nm);
        t.press_excessive_tau_nm = get_bounded("press_excessive_tau_nm", 0.2, 10.0, t.press_excessive_tau_nm);
        t.press_excessive_follow_rad = get_bounded("press_excessive_follow_rad", 0.005, 0.50, t.press_excessive_follow_rad);
        t.slide_high_friction_tau_nm = get_bounded("slide_high_friction_tau_nm", 0.1, 10.0, t.slide_high_friction_tau_nm);
        t.slide_snag_tau_nm = get_bounded("slide_snag_tau_nm", 0.2, 15.0, t.slide_snag_tau_nm);
        t.slide_snag_follow_rad = get_bounded("slide_snag_follow_rad", 0.005, 0.50, t.slide_snag_follow_rad);
        t
    }
}

/// Exact port of `planner_server.summarize_grasp_telemetry`.
pub fn summarize_grasp_telemetry(telemetry: &Value) -> Value {
    let Some(obj) = telemetry.as_object() else {
        return Value::Null;
    };
    let contacts: Vec<&serde_json::Map<String, Value>> = obj
        .get("gripper_contacts")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object()).collect())
        .unwrap_or_default();
    let slips: Vec<&serde_json::Map<String, Value>> = obj
        .get("grasp_slips")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object()).collect())
        .unwrap_or_default();
    let samples: Vec<&serde_json::Map<String, Value>> = obj
        .get("samples")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object()).collect())
        .unwrap_or_default();
    if contacts.is_empty() && slips.is_empty() && samples.is_empty() {
        return Value::Null;
    }

    let mut latched_reason: Option<String> = None;
    let mut stiffness: Option<f64> = None;
    let mut max_deform: Option<f64> = None;
    let mut slip_escalations: i64 = 0;

    for c in &contacts {
        if let Some(r) = c.get("reason").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            latched_reason = Some(r.to_string());
            if r == "slip_escalate" {
                slip_escalations += 1;
            }
        }
        if let Some(st) = finite_num(c.get("stiffness_nm_per_rad")) {
            stiffness = Some(round_n(st, 2));
        }
        if let Some(d) = finite_num(c.get("deformation_rad")) {
            max_deform = Some(round_n(max_deform.map_or(d, |cur| cur.max(d)), 4));
        }
    }

    let mut peak_j7 = 0.0_f64;
    let mut peak_tq6 = 0.0_f64;
    for s in &samples {
        if let Some(tau) = s.get("tau").and_then(|v| v.as_array()) {
            if let Some(t5) = finite_num(tau.get(5)) {
                peak_tq6 = peak_tq6.max(t5.abs());
            }
            if let Some(t6) = finite_num(tau.get(6)) {
                peak_j7 = peak_j7.max((-t6).max(0.0));
            }
        }
    }

    let suggested_profile = if latched_reason.as_deref() == Some("deformation_cap")
        || stiffness.map_or(false, |st| st < 12.0)
    {
        "gentle"
    } else if slip_escalations >= 2 || !slips.is_empty() {
        "firm"
    } else {
        "standard"
    };

    json!({
        "contacts_count": contacts.len(),
        "latched_reason": latched_reason,
        "stiffness_nm_per_rad": stiffness,
        "deformation_rad": max_deform,
        "slip_escalations": slip_escalations,
        "grasp_slips": slips.len(),
        "peak_j7_torque_nm": round_n(peak_j7, 3),
        "peak_tq6_nm": round_n(peak_tq6, 3),
        "suggested_profile": suggested_profile,
    })
}

struct WaypointSet {
    ts: Vec<f64>,
    qs: Vec<[f64; 7]>,
    taus: Vec<Option<[f64; 7]>>,
}

fn extract_waypoints(trajectory: &Value) -> Option<WaypointSet> {
    let wps = trajectory.get("waypoints")?.as_array()?;
    if wps.len() < 4 {
        return None;
    }
    let mut ts = Vec::with_capacity(wps.len());
    let mut qs = Vec::with_capacity(wps.len());
    let mut taus = Vec::with_capacity(wps.len());
    for wp in wps {
        let t = finite_num(wp.get("t"))?;
        let qv = finite_vec(wp.get("q"), 7)?;
        ts.push(t);
        qs.push([qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6]]);
        let tv = finite_vec(wp.get("tau"), 7)
            .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5], v[6]]);
        taus.push(tv);
    }
    Some(WaypointSet { ts, qs, taus })
}

fn extract_targets(trajectory: &Value) -> Vec<&serde_json::Map<String, Value>> {
    trajectory
        .get("capture")
        .and_then(|c| c.get("targets"))
        .and_then(|t| t.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_object()).collect())
        .unwrap_or_default()
}

fn flange_xyz(arm: &ArmModel, qs: &[[f64; 7]]) -> Vec<[f64; 3]> {
    qs.iter()
        .map(|q| {
            let v = arm.fk_pose(&q[..6]).translation.vector;
            [v.x, v.y, v.z]
        })
        .collect()
}

fn interp_cmd_tau(ws: &WaypointSet, t_s: f64) -> Option<[f64; 7]> {
    if ws.ts.is_empty() || ws.taus[0].is_none() || !t_s.is_finite() {
        return None;
    }
    if t_s <= ws.ts[0] {
        return ws.taus[0];
    }
    let last = ws.ts.len() - 1;
    if t_s >= ws.ts[last] {
        return ws.taus[last];
    }
    let (mut lo, mut hi) = (0usize, last);
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if ws.ts[mid] <= t_s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t0 = ws.ts[lo];
    let t1 = ws.ts[hi];
    let alpha = if t1 <= t0 { 0.0 } else { (t_s - t0) / (t1 - t0) };
    let a = ws.taus[lo]?;
    let b = ws.taus[hi]?;
    let mut out = [0.0; 7];
    for i in 0..7 {
        out[i] = a[i] + alpha * (b[i] - a[i]);
    }
    Some(out)
}

fn closed_runs(qs: &[[f64; 7]]) -> Option<(f64, f64, Vec<(usize, usize)>)> {
    let mut q7_min = f64::INFINITY;
    let mut q7_max = f64::NEG_INFINITY;
    for q in qs {
        q7_min = q7_min.min(q[6]);
        q7_max = q7_max.max(q[6]);
    }
    if (q7_max - q7_min) < 0.15 {
        return None;
    }
    let thresh = q7_min + 0.08;
    let mut runs = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (i, q) in qs.iter().enumerate() {
        if q[6] <= thresh {
            if cur_start.is_none() {
                cur_start = Some(i);
            }
        } else if let Some(s) = cur_start.take() {
            runs.push((s, i - 1));
        }
    }
    if let Some(s) = cur_start {
        runs.push((s, qs.len() - 1));
    }
    let total_closed: usize = runs.iter().map(|(a, b)| b - a + 1).sum();
    if total_closed < 4 {
        return None;
    }
    Some((q7_min, q7_max, runs))
}

fn detect_twist_probe_windows(arm: &ArmModel, ws: &WaypointSet) -> Option<Value> {
    if ws.ts.len() < 5 {
        return None;
    }
    let (q7_min, _q7_max, runs) = closed_runs(&ws.qs)?;
    let (c0, c1) = runs
        .into_iter()
        .max_by(|(a0, a1), (b0, b1)| (ws.ts[*a1] - ws.ts[*a0]).total_cmp(&(ws.ts[*b1] - ws.ts[*b0])))?;
    if c1 <= c0 {
        return None;
    }
    let mut first_mv: Option<usize> = None;
    let mut last_mv: Option<usize> = None;
    for i in c0..c1 {
        if (ws.qs[i + 1][5] - ws.qs[i][5]).abs() > 1e-3 {
            if first_mv.is_none() {
                first_mv = Some(i);
            }
            last_mv = Some(i);
        }
    }
    let tw0 = first_mv?;
    let tw1 = last_mv? + 1;

    // Must reopen after closed-jaw probe lift.
    if c1 >= ws.qs.len() - 1 {
        return None;
    }
    let reopened = ws.qs[(c1 + 1)..].iter().any(|q| q[6] > q7_min + 0.15);
    if !reopened {
        return None;
    }

    let z_tw_end = arm.fk_pose(&ws.qs[tw1][..6]).translation.vector.z;
    let mut dz_after = Vec::with_capacity(c1 - tw1 + 1);
    let mut peak_dz = f64::NEG_INFINITY;
    for i in tw1..=c1 {
        let dz = arm.fk_pose(&ws.qs[i][..6]).translation.vector.z - z_tw_end;
        peak_dz = peak_dz.max(dz);
        dz_after.push(dz);
    }
    if !(0.003..=0.045).contains(&peak_dz) {
        return None;
    }
    let lift_thr = (0.25 * peak_dz).max(0.002);
    let lifted_rel = dz_after.iter().position(|&d| d >= lift_thr)?;
    let pr0 = tw1 + lifted_rel;
    let pr1 = c1;
    let hl0 = dz_after
        .iter()
        .position(|&d| d >= 0.90 * peak_dz)
        .map(|r| tw1 + r)
        .unwrap_or(pr0);
    let hl1 = c1;

    Some(json!({
        "closed": [round_n(ws.ts[c0], 3), round_n(ws.ts[c1], 3)],
        "pre_twist": [round_n(ws.ts[c0], 3), round_n(ws.ts[c0.max(tw0)], 3)],
        "twist": [round_n(ws.ts[tw0], 3), round_n(ws.ts[tw1], 3)],
        "probe_lift": [round_n(ws.ts[pr0], 3), round_n(ws.ts[pr1], 3)],
        "probe_hold": [round_n(ws.ts[hl0], 3), round_n(ws.ts[hl1], 3)],
        "probe_lift_mm": round_n(peak_dz * 1000.0, 2),
    }))
}

fn detect_twist_resistance_windows(ws: &WaypointSet, targets: &[&serde_json::Map<String, Value>]) -> Option<Value> {
    if !targets.is_empty() && !targets.iter().any(|t| t.get("action").and_then(|v| v.as_str()) == Some("twist")) {
        return None;
    }
    let (_q7_min, _q7_max, runs) = closed_runs(&ws.qs)?;
    let (c0, c1) = runs
        .into_iter()
        .max_by(|(a0, a1), (b0, b1)| (ws.ts[*a1] - ws.ts[*a0]).total_cmp(&(ws.ts[*b1] - ws.ts[*b0])))?;
    if c1 <= c0 {
        return None;
    }
    let mut first_mv: Option<usize> = None;
    let mut last_mv: Option<usize> = None;
    for i in c0..c1 {
        if (ws.qs[i + 1][5] - ws.qs[i][5]).abs() > 1e-3 {
            if first_mv.is_none() {
                first_mv = Some(i);
            }
            last_mv = Some(i);
        }
    }
    let tw0 = first_mv?;
    let tw1 = last_mv? + 1;
    let twist_deg = round_n((ws.qs[tw1][5] - ws.qs[tw0][5]).abs().to_degrees(), 1);
    if twist_deg < 4.0 {
        return None;
    }
    Some(json!({
        "closed": [round_n(ws.ts[c0], 3), round_n(ws.ts[c1], 3)],
        "pre_twist": [round_n(ws.ts[c0], 3), round_n(ws.ts[c0.max(tw0)], 3)],
        "twist": [round_n(ws.ts[tw0], 3), round_n(ws.ts[tw1], 3)],
        "twist_deg": twist_deg,
    }))
}

fn argmin_time(ts: &[f64], target_t: f64) -> usize {
    let mut best_i = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &t) in ts.iter().enumerate() {
        let d = (t - target_t).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

fn detect_press_windows(arm: &ArmModel, ws: &WaypointSet, targets: &[&serde_json::Map<String, Value>]) -> Option<Value> {
    let press_t = targets
        .iter()
        .copied()
        .find(|t| t.get("action").and_then(|v| v.as_str()) == Some("press"))?;
    let hold_t0 = finite_num(press_t.get("hold_t_start"))?;
    let hold_t1 = finite_num(press_t.get("hold_t_end"))?;
    if hold_t1 <= hold_t0 {
        return None;
    }
    let pts = flange_xyz(arm, &ws.qs);
    let idx_h0 = argmin_time(&ws.ts, hold_t0);
    let idx_h1 = argmin_time(&ws.ts, hold_t1);
    if idx_h0 < 2 {
        return None;
    }
    let z_bottom = pts[idx_h0][2];
    let mut desc_start = idx_h0;
    for i in (0..idx_h0).rev() {
        if pts[i][2] >= pts[desc_start][2] - 1e-4 {
            desc_start = i;
        } else if (pts[desc_start][2] - z_bottom) >= 0.005 {
            break;
        }
    }
    let drop_mm = (pts[desc_start][2] - z_bottom) * 1000.0;
    if drop_mm < 3.0 {
        return None;
    }
    let pre_start = desc_start.saturating_sub(3);
    Some(json!({
        "pre_press": [round_n(ws.ts[pre_start], 3), round_n(ws.ts[desc_start], 3)],
        "press_descent": [round_n(ws.ts[desc_start], 3), round_n(ws.ts[idx_h0], 3)],
        "press_hold": [round_n(ws.ts[idx_h0], 3), round_n(ws.ts[idx_h1], 3)],
        "press_drop_mm": round_n(drop_mm, 1),
    }))
}

fn detect_slide_windows(arm: &ArmModel, ws: &WaypointSet, targets: &[&serde_json::Map<String, Value>]) -> Option<Value> {
    let slide_idx = targets
        .iter()
        .position(|t| t.get("action").and_then(|v| v.as_str()) == Some("slide_to"))?;
    let target = targets[slide_idx];
    let t_end = finite_num(target.get("hold_t_start"))?;
    let prev_t = if slide_idx > 0 { Some(targets[slide_idx - 1]) } else { None };
    let prev_end = prev_t
        .and_then(|p| finite_num(p.get("hold_t_end")))
        .unwrap_or(ws.ts[0]);
    let prev_start = prev_t
        .and_then(|p| finite_num(p.get("hold_t_start")))
        .unwrap_or(prev_end);

    let idx0 = argmin_time(&ws.ts, prev_end);
    let idx1 = argmin_time(&ws.ts, t_end);
    if idx1 <= idx0 + 1 {
        return None;
    }
    let pts = flange_xyz(arm, &ws.qs[idx0..=idx1]);
    let mut first_mv: Option<usize> = None;
    let mut last_mv: Option<usize> = None;
    let mut dist_m = 0.0_f64;
    for i in 0..(pts.len() - 1) {
        let dx = pts[i + 1][0] - pts[i][0];
        let dy = pts[i + 1][1] - pts[i][1];
        let dxy = dx.hypot(dy);
        if dxy > 1e-4 {
            if first_mv.is_none() {
                first_mv = Some(i);
            }
            last_mv = Some(i);
            dist_m += dxy;
        }
    }
    let s0 = idx0 + first_mv?;
    let s1 = idx0 + last_mv? + 1;
    let dist_mm = dist_m * 1000.0;
    if dist_mm < 5.0 {
        return None;
    }
    let pre_win = if prev_t.is_some() && prev_end > prev_start {
        [round_n(prev_start, 3), round_n(prev_end, 3)]
    } else {
        let pre0 = idx0.saturating_sub(3);
        [round_n(ws.ts[pre0], 3), round_n(ws.ts[idx0], 3)]
    };
    Some(json!({
        "pre_slide": pre_win,
        "slide": [round_n(ws.ts[s0], 3), round_n(ws.ts[s1], 3)],
        "slide_distance_mm": round_n(dist_mm, 1),
    }))
}

fn detect_grasp_lift_windows(arm: &ArmModel, ws: &WaypointSet, targets: &[&serde_json::Map<String, Value>]) -> Option<Value> {
    if !targets.is_empty() && !targets.iter().any(|t| t.get("action").and_then(|v| v.as_str()) == Some("grasp")) {
        return None;
    }
    let (_q7_min, _q7_max, runs) = closed_runs(&ws.qs)?;
    let pts = flange_xyz(arm, &ws.qs);
    for (c0, c1) in runs {
        if c1.saturating_sub(c0) < 3 {
            continue;
        }
        let z0 = pts[c0][2];
        let mut peak_dz = f64::NEG_INFINITY;
        for i in c0..=c1 {
            peak_dz = peak_dz.max(pts[i][2] - z0);
        }
        if peak_dz < 0.008 {
            continue;
        }
        let lift_thr = (0.20 * peak_dz).max(0.003);
        let li0 = (c0..=c1).find(|&i| (pts[i][2] - z0) >= lift_thr)?;
        let peak_i = (c0..=c1)
            .find(|&i| (pts[i][2] - z0) >= 0.85 * peak_dz)
            .unwrap_or(c1);
        let mut hold_end = peak_i;
        while hold_end < c1
            && (ws.ts[hold_end] - ws.ts[peak_i]) <= 0.60
            && (pts[hold_end][2] - z0) >= 0.75 * peak_dz
        {
            hold_end += 1;
        }
        return Some(json!({
            "pre_lift": [round_n(ws.ts[c0], 3), round_n(ws.ts[c0.max(li0)], 3)],
            "lift": [round_n(ws.ts[li0], 3), round_n(ws.ts[li0.max(peak_i)], 3)],
            "lift_hold": [round_n(ws.ts[peak_i], 3), round_n(ws.ts[peak_i.max(hold_end)], 3)],
            "lift_mm": round_n(peak_dz * 1000.0, 1),
        }));
    }
    None
}

pub fn detect_probe_plan(urdf: &str, trajectory: &Value) -> Value {
    let Some(ws) = extract_waypoints(trajectory) else {
        return Value::Null;
    };
    let arm = ArmModel::new(urdf);
    let targets = extract_targets(trajectory);

    if let Some(w) = detect_twist_probe_windows(&arm, &ws) {
        return json!({"probe_kind": "twist_detachment", "windows": w, "monitor_partner": true});
    }
    if let Some(w) = detect_press_windows(&arm, &ws, &targets) {
        return json!({"probe_kind": "press_contact", "windows": w, "monitor_partner": false});
    }
    if let Some(w) = detect_slide_windows(&arm, &ws, &targets) {
        return json!({"probe_kind": "slide_friction", "windows": w, "monitor_partner": false});
    }
    if let Some(w) = detect_twist_resistance_windows(&ws, &targets) {
        return json!({"probe_kind": "twist_resistance", "windows": w, "monitor_partner": false});
    }
    if let Some(w) = detect_grasp_lift_windows(&arm, &ws, &targets) {
        return json!({"probe_kind": "grasp_lift", "windows": w, "monitor_partner": true});
    }
    Value::Null
}

fn win_bounds(windows: &Value, key: &str) -> (f64, f64) {
    let arr = windows.get(key).and_then(|v| v.as_array());
    match arr {
        Some(a) if a.len() >= 2 => (
            finite_num(a.first()).unwrap_or(0.0),
            finite_num(a.get(1)).unwrap_or(0.0),
        ),
        _ => (0.0, 0.0),
    }
}

fn window_samples<'a>(
    samples: &'a [&'a serde_json::Map<String, Value>],
    t0: f64,
    t1: f64,
    exclude_end: bool,
) -> Vec<&'a serde_json::Map<String, Value>> {
    let mut out = Vec::new();
    for &s in samples {
        let Some(ft) = finite_num(s.get("t")) else {
            continue;
        };
        if exclude_end && t1 > t0 {
            if ft >= t0 && ft < t1 {
                out.push(s);
            }
        } else if ft >= t0 && ft <= t1 {
            out.push(s);
        }
    }
    out
}

fn compute_baseline(ws: &WaypointSet, base_s: &[&serde_json::Map<String, Value>]) -> ([f64; 6], [f64; 6]) {
    let mut tau_rows: Vec<[f64; 6]> = Vec::new();
    let mut ferr_rows: Vec<[f64; 6]> = Vec::new();
    for &s in base_s {
        let cmd = finite_vec(s.get("cmd"), 6);
        let meas = finite_vec(s.get("meas"), 6);
        let tau = finite_vec(s.get("tau"), 6);
        if let (Some(c), Some(m)) = (&cmd, &meas) {
            let mut row = [0.0; 6];
            for j in 0..6 {
                row[j] = (m[j] - c[j]).abs();
            }
            ferr_rows.push(row);
        }
        if let Some(tvec) = tau {
            let t_s = finite_num(s.get("t")).unwrap_or(0.0);
            let tref = interp_cmd_tau(ws, t_s).unwrap_or([0.0; 7]);
            let mut row = [0.0; 6];
            for j in 0..6 {
                row[j] = (tvec[j] - tref[j]).abs();
            }
            tau_rows.push(row);
        }
    }
    (median_cols(&tau_rows), median_cols(&ferr_rows))
}

fn delta_series(
    ws: &WaypointSet,
    samples: &[&serde_json::Map<String, Value>],
    joints: &[usize],
    ferr_joints: &[usize],
    base_tau: &[f64; 6],
    base_ferr: &[f64; 6],
) -> (Vec<f64>, Vec<f64>, bool) {
    let mut tau_d = Vec::new();
    let mut ferr_d = Vec::new();
    let mut had_nonfinite = false;
    for &s in samples {
        let raw_cmd = s.get("cmd");
        let raw_meas = s.get("meas");
        let raw_tau = s.get("tau");
        let cmd = finite_vec(raw_cmd, 6);
        let meas = finite_vec(raw_meas, 6);
        let tau = finite_vec(raw_tau, 6);
        if (raw_cmd.map_or(false, |v| v.is_array()) && cmd.is_none())
            || (raw_meas.map_or(false, |v| v.is_array()) && meas.is_none())
            || (raw_tau.map_or(false, |v| v.is_array()) && tau.is_none())
        {
            had_nonfinite = true;
        }
        if let (Some(c), Some(m)) = (cmd, meas) {
            let mut mx = 0.0_f64;
            for &j in ferr_joints {
                mx = mx.max(((m[j] - c[j]).abs() - base_ferr[j]).max(0.0));
            }
            ferr_d.push(mx);
        }
        if let Some(tvec) = tau {
            let t_s = finite_num(s.get("t")).unwrap_or(0.0);
            let tref = interp_cmd_tau(ws, t_s).unwrap_or([0.0; 7]);
            let mut mx = 0.0_f64;
            for &j in joints {
                mx = mx.max(((tvec[j] - tref[j]).abs() - base_tau[j]).max(0.0));
            }
            tau_d.push(mx);
        }
    }
    (tau_d, ferr_d, had_nonfinite)
}

fn had_slip_in_window(telemetry: &Value, t0: f64, t1: f64) -> bool {
    let Some(slips) = telemetry.get("grasp_slips").and_then(|v| v.as_array()) else {
        return false;
    };
    for ev in slips {
        if let Some(ft) = finite_num(ev.get("t")) {
            if ft >= t0 && ft <= t1 {
                return true;
            }
        }
    }
    false
}

fn so101_delta_in_window(
    telemetry: &Value,
    so101_baseline: Option<&[f64]>,
    so101_samples: Option<&Value>,
    t0: f64,
    t1: f64,
) -> Option<f64> {
    let base = so101_baseline?;
    if base.is_empty() || !base.iter().all(|v| v.is_finite()) {
        return None;
    }
    let snaps = so101_samples?.as_array()?;
    if snaps.is_empty() {
        return None;
    }
    let started_at_ms = finite_num(telemetry.get("started_at_ms"));
    let mut deltas = Vec::new();
    for snap in snaps {
        let Some(loads_arr) = snap.get("load_pct").and_then(|v| v.as_array()) else {
            continue;
        };
        if loads_arr.len() != base.len() {
            continue;
        }
        let Some(cur) = finite_vec(snap.get("load_pct"), base.len()) else {
            continue;
        };
        // Prefer local workstation monotonic snap["t"] over wall_ms - started_at_ms to avoid Pi<->host clock skew.
        let t_snap = finite_num(snap.get("t")).or_else(|| {
            match (started_at_ms, finite_num(snap.get("wall_ms"))) {
                (Some(s_ms), Some(w_ms)) => Some((w_ms - s_ms) * 0.001),
                _ => None,
            }
        });
        if let Some(ts) = t_snap {
            if ts < t0 - 0.35 || ts > t1 + 0.35 {
                continue;
            }
        }
        let mut mx = 0.0_f64;
        for i in 0..base.len() {
            mx = mx.max((cur[i].abs() - base[i].abs()).max(0.0));
        }
        deltas.push(mx);
    }
    if deltas.is_empty() {
        None
    } else {
        Some(round_n(max_f64(&deltas), 2))
    }
}

pub fn evaluate_trajectory_probe(
    urdf: &str,
    trajectory: &Value,
    telemetry: &Value,
    so101_baseline: Option<&[f64]>,
    so101_samples: Option<&Value>,
    thresholds_json: Option<&Value>,
) -> Value {
    let plan = detect_probe_plan(urdf, trajectory);
    if plan.is_null() {
        return Value::Null;
    }
    let kind = plan["probe_kind"].as_str().unwrap_or("");
    let windows = &plan["windows"];
    let thresh = ProbeThresholds::from_json(thresholds_json);
    let Some(ws) = extract_waypoints(trajectory) else {
        return Value::Null;
    };
    let samples: Vec<&serde_json::Map<String, Value>> = telemetry
        .get("samples")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object()).collect())
        .unwrap_or_default();

    match kind {
        "twist_detachment" => {
            if samples.is_empty() {
                return json!({
                    "probe_kind": "twist_detachment",
                    "detached": false,
                    "verdict": "inconclusive_no_telemetry",
                    "reason": "edge returned no telemetry samples",
                    "windows": windows,
                });
            }
            let (pre0, pre1) = win_bounds(windows, "pre_twist");
            let (tw0, tw1) = win_bounds(windows, "twist");
            let (pr0, pr1) = win_bounds(windows, "probe_lift");
            let (hl0, hl1) = win_bounds(windows, "probe_hold");

            let pre_s = window_samples(&samples, pre0, pre1, false);
            let tw_s = window_samples(&samples, tw0, tw1, false);
            let lift_s = window_samples(&samples, pr0, pr1, false);
            let hold_s_raw = window_samples(&samples, hl0, hl1, false);
            let hold_s = if hold_s_raw.is_empty() { &lift_s } else { &hold_s_raw };

            let mut tw_tq6 = Vec::new();
            for &s in &tw_s {
                if let Some(tv) = finite_vec(s.get("tau"), 6) {
                    tw_tq6.push(tv[5].abs());
                }
            }
            let twist_tq6_peak = if tw_tq6.is_empty() { None } else { Some(round_n(max_f64(&tw_tq6), 3)) };
            let twist_tq6_mean = if tw_tq6.is_empty() { None } else { Some(round_n(mean(&tw_tq6), 3)) };
            let free_spin = twist_tq6_mean.map_or(false, |m| m <= thresh.free_spin_tq6_nm);

            let (base_tau, base_ferr) = compute_baseline(&ws, &pre_s);
            let (lift_tau_d, lift_ferr_d, mut had_nonfinite) = delta_series(
                &ws,
                &lift_s,
                &[1, 2, 3, 4],
                &[0, 1, 2, 3, 4, 5],
                &base_tau,
                &base_ferr,
            );

            let mut j7_meas = Vec::new();
            let mut j7_tq = Vec::new();
            for &s in hold_s {
                if is_bad_vec(s.get("meas"), 7) || is_bad_vec(s.get("tau"), 7) {
                    had_nonfinite = true;
                }
                if let Some(mv) = finite_vec(s.get("meas"), 7) {
                    j7_meas.push(mv[6]);
                }
                if let Some(tv) = finite_vec(s.get("tau"), 7) {
                    j7_tq.push((-tv[6]).max(0.0));
                }
            }

            let lift_arm_tau_err = if lift_tau_d.is_empty() { None } else { Some(round_n(max_f64(&lift_tau_d), 3)) };
            let lift_follow_err = if lift_ferr_d.is_empty() { None } else { Some(round_n(max_f64(&lift_ferr_d), 4)) };
            let j7_hold_meas = if j7_meas.is_empty() { None } else { Some(round_n(median(&j7_meas), 3)) };
            let j7_hold_tq = if j7_tq.is_empty() { None } else { Some(round_n(median(&j7_tq), 3)) };

            if had_nonfinite
                || lift_s.is_empty()
                || lift_arm_tau_err.is_none()
                || lift_follow_err.is_none()
                || j7_hold_meas.is_none()
                || j7_hold_tq.is_none()
            {
                return json!({
                    "probe_kind": "twist_detachment",
                    "detached": false,
                    "verdict": if had_nonfinite { "inconclusive_nonfinite_telemetry" } else { "inconclusive_missing_probe_samples" },
                    "reason": if had_nonfinite {
                        "non-finite values in probe-lift telemetry".to_string()
                    } else {
                        format!(
                            "missing probe-lift telemetry (lift_samples={}, tau_samples={}, j7_meas={:?}, j7_tq={:?})",
                            lift_s.len(), lift_tau_d.len(), j7_hold_meas, j7_hold_tq
                        )
                    },
                    "twist_tq6_peak_nm": twist_tq6_peak,
                    "twist_tq6_mean_nm": twist_tq6_mean,
                    "free_spin_tq6": free_spin,
                    "lift_arm_tau_err_nm": lift_arm_tau_err,
                    "lift_follow_err_rad": lift_follow_err,
                    "so101_load_delta_pct": Value::Null,
                    "j7_hold_meas_rad": j7_hold_meas,
                    "j7_hold_torque_nm": j7_hold_tq,
                    "cap_held_in_lift": false,
                    "windows": windows,
                });
            }

            let l_tau = lift_arm_tau_err.unwrap();
            let l_ferr = lift_follow_err.unwrap();
            let m_j7 = j7_hold_meas.unwrap();
            let t_j7 = j7_hold_tq.unwrap();
            let had_slip = had_slip_in_window(telemetry, pr0, pr1);
            let cap_held = m_j7 >= thresh.cap_hold_min_jaw_rad
                && t_j7 >= thresh.cap_hold_min_torque_nm
                && !had_slip;
            let so101_delta = so101_delta_in_window(telemetry, so101_baseline, so101_samples, pr0, pr1);

            let resisted_b601 = l_tau > thresh.lift_arm_tau_err_nm || l_ferr > thresh.lift_follow_err_rad;
            let resisted_so101 = so101_delta.map_or(false, |d| d > thresh.so101_load_delta_pct);

            let mut reasons = Vec::new();
            if l_tau > thresh.lift_arm_tau_err_nm {
                reasons.push(format!("b601 lift tau delta {l_tau:.2} > {:.2} Nm", thresh.lift_arm_tau_err_nm));
            }
            if l_ferr > thresh.lift_follow_err_rad {
                reasons.push(format!("b601 lift follow error {l_ferr:.3} > {:.3} rad", thresh.lift_follow_err_rad));
            }
            if let Some(sd) = so101_delta {
                if resisted_so101 {
                    reasons.push(format!("so101 load delta {sd:.1}% > {:.1}%", thresh.so101_load_delta_pct));
                }
            }

            let (detached, verdict, reason) = if resisted_b601 || resisted_so101 {
                (false, "still_threaded_resistance", reasons.join("; "))
            } else if !cap_held {
                (
                    false,
                    "still_threaded_jaw_slip",
                    format!("cap did not stay held during probe lift (j7_meas={m_j7} rad, j7_tq={t_j7} Nm, slip={had_slip})"),
                )
            } else {
                let lift_mm = finite_num(windows.get("probe_lift_mm")).unwrap_or(0.0);
                let mut r = format!("clean {lift_mm:.1} mm lift with cap held (tau_delta={l_tau:.2} Nm, follow_delta={l_ferr:.3} rad");
                if let Some(sd) = so101_delta {
                    r.push_str(&format!(", so101_delta={sd:.1}%"));
                }
                r.push(')');
                (true, "detached", r)
            };

            let closure_hint: Option<&str> = if detached && free_spin {
                Some("snap_or_loose")
            } else if verdict == "still_threaded_resistance" {
                if twist_tq6_peak.map_or(false, |p| p >= thresh.twist_jam_torque_nm) {
                    Some("keyed_or_jammed")
                } else {
                    Some("screw")
                }
            } else if detached {
                Some("screw_detached")
            } else {
                None
            };

            let mut out = json!({
                "probe_kind": "twist_detachment",
                "detached": detached,
                "verdict": verdict,
                "reason": reason,
                "twist_tq6_peak_nm": twist_tq6_peak,
                "twist_tq6_mean_nm": twist_tq6_mean,
                "free_spin_tq6": free_spin,
                "lift_arm_tau_err_nm": l_tau,
                "lift_follow_err_rad": l_ferr,
                "so101_load_delta_pct": so101_delta,
                "j7_hold_meas_rad": m_j7,
                "j7_hold_torque_nm": t_j7,
                "cap_held_in_lift": cap_held,
                "windows": windows,
            });
            if let Some(hint) = closure_hint {
                out["closure_hint"] = json!(hint);
            }
            out
        }

        "twist_resistance" => {
            if samples.is_empty() {
                return json!({
                    "probe_kind": "twist_resistance",
                    "verdict": "inconclusive_no_telemetry",
                    "reason": "edge returned no telemetry samples",
                    "windows": windows,
                });
            }
            let (tw0, tw1) = win_bounds(windows, "twist");
            let tw_s = window_samples(&samples, tw0, tw1, false);
            let mut tw_tq6 = Vec::new();
            let mut j6_ferr = Vec::new();
            let mut j7_meas = Vec::new();
            let mut j7_tq = Vec::new();
            let mut had_nonfinite = false;
            for &s in &tw_s {
                let tv6 = finite_vec(s.get("tau"), 6);
                let cv6 = finite_vec(s.get("cmd"), 6);
                let mv6 = finite_vec(s.get("meas"), 6);
                let mv7 = finite_vec(s.get("meas"), 7);
                let tv7 = finite_vec(s.get("tau"), 7);
                if (s.get("tau").map_or(false, |v| v.is_array()) && tv6.is_none())
                    || (s.get("cmd").map_or(false, |v| v.is_array()) && cv6.is_none())
                    || (s.get("meas").map_or(false, |v| v.is_array()) && mv6.is_none())
                    || is_bad_vec(s.get("meas"), 7)
                    || is_bad_vec(s.get("tau"), 7)
                {
                    had_nonfinite = true;
                }
                if let Some(t) = tv6 {
                    tw_tq6.push(t[5].abs());
                }
                if let (Some(c), Some(m)) = (cv6, mv6) {
                    j6_ferr.push((m[5] - c[5]).abs());
                }
                if let Some(m7) = mv7 {
                    j7_meas.push(m7[6]);
                }
                if let Some(t7) = tv7 {
                    j7_tq.push((-t7[6]).max(0.0));
                }
            }
            if had_nonfinite || tw_s.is_empty() || tw_tq6.is_empty() || j6_ferr.is_empty() || j7_meas.is_empty() || j7_tq.is_empty() {
                return json!({
                    "probe_kind": "twist_resistance",
                    "verdict": if had_nonfinite { "inconclusive_nonfinite_telemetry" } else { "inconclusive_missing_samples" },
                    "reason": if had_nonfinite {
                        "non-finite values in twist telemetry".to_string()
                    } else {
                        format!("missing twist telemetry (samples={}, tq6={}, j6_ferr={})", tw_s.len(), tw_tq6.len(), j6_ferr.len())
                    },
                    "windows": windows,
                });
            }
            let tq6_peak = round_n(max_f64(&tw_tq6), 3);
            let tq6_mean = round_n(mean(&tw_tq6), 3);
            let ferr_peak = round_n(max_f64(&j6_ferr), 4);
            let med_j7_meas = round_n(median(&j7_meas), 3);
            let med_j7_tq = round_n(median(&j7_tq), 3);
            let free_spin = tq6_mean <= thresh.free_spin_tq6_nm;
            let had_slip = had_slip_in_window(telemetry, tw0, tw1);
            let jaw_held = med_j7_meas >= thresh.grasp_hold_min_jaw_rad
                && med_j7_tq >= thresh.grasp_hold_min_torque_nm
                && !had_slip;
            let tw_deg = finite_num(windows.get("twist_deg")).unwrap_or(0.0);

            let (verdict, reason) = if tq6_peak > thresh.twist_jam_torque_nm || ferr_peak > thresh.twist_jam_follow_rad {
                ("high_torque_or_endstop", format!("twist resistance high (tq6_peak={tq6_peak:.2} Nm, j6_follow={ferr_peak:.3} rad)"))
            } else if !jaw_held {
                ("jaw_slip", format!("jaws lost retention during twist (j7_meas={med_j7_meas}, j7_tq={med_j7_tq}, slip={had_slip})"))
            } else if free_spin {
                ("free_spinning", format!("low rotary resistance (tq6_mean={tq6_mean:.2} Nm over {tw_deg:.0} deg)"))
            } else {
                ("turning_normal", format!("controlled rotary turn (tq6_peak={tq6_peak:.2} Nm, tq6_mean={tq6_mean:.2} Nm)"))
            };
            json!({
                "probe_kind": "twist_resistance",
                "verdict": verdict,
                "reason": reason,
                "twist_deg": windows.get("twist_deg"),
                "twist_tq6_peak_nm": tq6_peak,
                "twist_tq6_mean_nm": tq6_mean,
                "j6_follow_err_rad": ferr_peak,
                "free_spin_tq6": free_spin,
                "j7_hold_meas_rad": med_j7_meas,
                "j7_hold_torque_nm": med_j7_tq,
                "jaw_held": jaw_held,
                "windows": windows,
            })
        }

        "press_contact" => {
            if samples.is_empty() {
                return json!({
                    "probe_kind": "press_contact",
                    "contact_detected": false,
                    "verdict": "inconclusive_no_telemetry",
                    "reason": "edge returned no telemetry samples",
                    "windows": windows,
                });
            }
            let (p0, p1) = win_bounds(windows, "pre_press");
            let (d0, d1) = win_bounds(windows, "press_descent");
            let (h0, h1) = win_bounds(windows, "press_hold");
            let pre_s = window_samples(&samples, p0, p1, true);
            let desc_s = window_samples(&samples, d0, d1, false);
            let hold_s = window_samples(&samples, h0, h1, false);
            let (base_tau, base_ferr) = compute_baseline(&ws, &pre_s);
            let (desc_tau, desc_ferr, nf_desc) = delta_series(&ws, &desc_s, &[1, 2, 3, 4], &[1, 2, 3, 4], &base_tau, &base_ferr);
            let (hold_tau, hold_ferr, nf_hold) = delta_series(&ws, &hold_s, &[1, 2, 3, 4], &[1, 2, 3, 4], &base_tau, &base_ferr);
            let had_nonfinite = nf_desc || nf_hold;
            let mut all_tau = desc_tau.clone();
            all_tau.extend_from_slice(&hold_tau);
            let mut all_ferr = desc_ferr;
            all_ferr.extend_from_slice(&hold_ferr);

            if had_nonfinite || (desc_s.is_empty() && hold_s.is_empty()) || all_tau.is_empty() || all_ferr.is_empty() {
                return json!({
                    "probe_kind": "press_contact",
                    "contact_detected": false,
                    "verdict": if had_nonfinite { "inconclusive_nonfinite_telemetry" } else { "inconclusive_missing_samples" },
                    "reason": if had_nonfinite {
                        "non-finite values in press telemetry".to_string()
                    } else {
                        format!("missing press telemetry (active_samples={}, tau={})", desc_s.len() + hold_s.len(), all_tau.len())
                    },
                    "windows": windows,
                });
            }

            let peak_tau = round_n(max_f64(&all_tau), 3);
            let hold_med_tau = round_n(median(if hold_tau.is_empty() { &all_tau } else { &hold_tau }), 3);
            let peak_desc_tau = if desc_tau.is_empty() { peak_tau } else { max_f64(&desc_tau) };
            let click_drop = round_n((peak_desc_tau - hold_med_tau).max(0.0), 3);
            let peak_ferr = round_n(max_f64(&all_ferr), 4);

            let (contact, verdict, reason) = if peak_tau > thresh.press_excessive_tau_nm || peak_ferr > thresh.press_excessive_follow_rad {
                (true, "excessive_resistance", format!("hard stop / excessive press resistance (tau={peak_tau:.2} Nm, follow={peak_ferr:.3} rad)"))
            } else if peak_tau < thresh.press_contact_tau_nm {
                (false, "no_contact", format!("negligible vertical contact force (peak_tau={peak_tau:.2} Nm < {:.2} Nm)", thresh.press_contact_tau_nm))
            } else if click_drop >= thresh.press_click_drop_nm && hold_med_tau < peak_desc_tau {
                (true, "actuated_click", format!("contact peak {peak_desc_tau:.2} Nm dropped by {click_drop:.2} Nm into detent hold ({hold_med_tau:.2} Nm)"))
            } else {
                (true, "contact_firm", format!("firm vertical contact (peak_tau={peak_tau:.2} Nm, hold_tau={hold_med_tau:.2} Nm)"))
            };
            json!({
                "probe_kind": "press_contact",
                "contact_detected": contact,
                "verdict": verdict,
                "reason": reason,
                "press_peak_tau_err_nm": peak_tau,
                "press_hold_tau_err_nm": hold_med_tau,
                "click_drop_nm": click_drop,
                "press_follow_err_rad": peak_ferr,
                "windows": windows,
            })
        }

        "slide_friction" => {
            if samples.is_empty() {
                return json!({
                    "probe_kind": "slide_friction",
                    "verdict": "inconclusive_no_telemetry",
                    "reason": "edge returned no telemetry samples",
                    "windows": windows,
                });
            }
            let (p0, p1) = win_bounds(windows, "pre_slide");
            let (s0, s1) = win_bounds(windows, "slide");
            let pre_s = window_samples(&samples, p0, p1, true);
            let slide_s = window_samples(&samples, s0, s1, false);
            let (base_tau, base_ferr) = compute_baseline(&ws, &pre_s);
            let (tau_d, ferr_d, had_nonfinite) = delta_series(&ws, &slide_s, &[0, 1, 2, 3, 4], &[0, 1, 2, 3, 4], &base_tau, &base_ferr);
            if had_nonfinite || slide_s.is_empty() || tau_d.is_empty() || ferr_d.is_empty() {
                return json!({
                    "probe_kind": "slide_friction",
                    "verdict": if had_nonfinite { "inconclusive_nonfinite_telemetry" } else { "inconclusive_missing_samples" },
                    "reason": if had_nonfinite {
                        "non-finite values in slide telemetry".to_string()
                    } else {
                        format!("missing slide telemetry (samples={}, tau={})", slide_s.len(), tau_d.len())
                    },
                    "windows": windows,
                });
            }
            let peak_tau = round_n(max_f64(&tau_d), 3);
            let mean_tau = round_n(mean(&tau_d), 3);
            let peak_ferr = round_n(max_f64(&ferr_d), 4);
            let stiction_ratio = round_n(peak_tau / mean_tau.max(0.05), 2);
            let dist_mm = finite_num(windows.get("slide_distance_mm")).unwrap_or(0.0);

            let (verdict, reason) = if peak_tau > thresh.slide_snag_tau_nm || peak_ferr > thresh.slide_snag_follow_rad {
                ("snagged_or_blocked", format!("lateral snag or obstacle (peak_tau={peak_tau:.2} Nm, follow={peak_ferr:.3} rad)"))
            } else if peak_tau > thresh.slide_high_friction_tau_nm || mean_tau > thresh.slide_high_friction_tau_nm * 0.75 {
                ("high_friction", format!("elevated lateral drag (peak_tau={peak_tau:.2} Nm, mean_tau={mean_tau:.2} Nm)"))
            } else {
                ("smooth_slide", format!("smooth lateral slide over {dist_mm:.0} mm (mean_tau={mean_tau:.2} Nm)"))
            };
            json!({
                "probe_kind": "slide_friction",
                "verdict": verdict,
                "reason": reason,
                "slide_distance_mm": windows.get("slide_distance_mm"),
                "slide_peak_tau_err_nm": peak_tau,
                "slide_mean_tau_err_nm": mean_tau,
                "stiction_ratio": stiction_ratio,
                "slide_follow_err_rad": peak_ferr,
                "windows": windows,
            })
        }

        "grasp_lift" => {
            if samples.is_empty() {
                return json!({
                    "probe_kind": "grasp_lift",
                    "object_held_in_lift": false,
                    "verdict": "inconclusive_no_telemetry",
                    "reason": "edge returned no telemetry samples",
                    "windows": windows,
                });
            }
            let (p0, p1) = win_bounds(windows, "pre_lift");
            let (l0, l1) = win_bounds(windows, "lift");
            let (h0, h1) = win_bounds(windows, "lift_hold");
            let pre_s = window_samples(&samples, p0, p1, true);
            let lift_s = window_samples(&samples, l0, l1, false);
            let hold_s_raw = window_samples(&samples, h0, h1, false);
            let hold_s = if hold_s_raw.is_empty() { &lift_s } else { &hold_s_raw };

            let (base_tau, base_ferr) = compute_baseline(&ws, &pre_s);
            let (tau_d, ferr_d, mut had_nonfinite) = delta_series(&ws, &lift_s, &[1, 2, 3, 4], &[1, 2, 3, 4], &base_tau, &base_ferr);
            let mut j7_meas = Vec::new();
            let mut j7_tq = Vec::new();
            for &s in hold_s {
                if is_bad_vec(s.get("meas"), 7) || is_bad_vec(s.get("tau"), 7) {
                    had_nonfinite = true;
                }
                if let Some(mv) = finite_vec(s.get("meas"), 7) {
                    j7_meas.push(mv[6]);
                }
                if let Some(tv) = finite_vec(s.get("tau"), 7) {
                    j7_tq.push((-tv[6]).max(0.0));
                }
            }
            if had_nonfinite || lift_s.is_empty() || tau_d.is_empty() || ferr_d.is_empty() || j7_meas.is_empty() || j7_tq.is_empty() {
                return json!({
                    "probe_kind": "grasp_lift",
                    "object_held_in_lift": false,
                    "verdict": if had_nonfinite { "inconclusive_nonfinite_telemetry" } else { "inconclusive_missing_samples" },
                    "reason": if had_nonfinite {
                        "non-finite values in grasp-lift telemetry".to_string()
                    } else {
                        format!("missing grasp-lift telemetry (lift_samples={}, tau={})", lift_s.len(), tau_d.len())
                    },
                    "windows": windows,
                });
            }
            let lift_tau = round_n(max_f64(&tau_d), 3);
            let lift_ferr = round_n(max_f64(&ferr_d), 4);
            let med_j7_meas = round_n(median(&j7_meas), 3);
            let med_j7_tq = round_n(median(&j7_tq), 3);
            let had_slip = had_slip_in_window(telemetry, l0, l1);
            let held = med_j7_meas >= thresh.grasp_hold_min_jaw_rad
                && med_j7_tq >= thresh.grasp_hold_min_torque_nm
                && !had_slip;
            let so101_delta = so101_delta_in_window(telemetry, so101_baseline, so101_samples, l0, l1);

            let payload_class = if lift_tau <= thresh.grasp_light_tau_nm {
                "light"
            } else if lift_tau <= thresh.grasp_heavy_tau_nm {
                "moderate"
            } else {
                "heavy_or_stuck"
            };
            let resisted_partner = so101_delta.map_or(false, |d| d > thresh.grasp_so101_delta_pct);
            let lift_mm = finite_num(windows.get("lift_mm")).unwrap_or(0.0);

            let (verdict, reason) = if lift_ferr > thresh.grasp_stuck_follow_rad || resisted_partner || (lift_tau > thresh.grasp_heavy_tau_nm && !held) {
                let mut r = format!("vertical lift resisted (tau_delta={lift_tau:.2} Nm, follow={lift_ferr:.3} rad");
                if let Some(sd) = so101_delta {
                    r.push_str(&format!(", so101_delta={sd:.1}%"));
                }
                r.push(')');
                ("resisted_or_stuck", r)
            } else if !held {
                ("slip_or_empty", format!("object not retained during lift (j7_meas={med_j7_meas}, j7_tq={med_j7_tq}, slip={had_slip})"))
            } else if lift_tau > thresh.grasp_heavy_tau_nm {
                ("heavy_payload", format!("object held but heavy vertical load (tau_delta={lift_tau:.2} Nm)"))
            } else {
                ("lifted_clean", format!("clean {lift_mm:.0} mm lift ({payload_class} payload, tau_delta={lift_tau:.2} Nm)"))
            };
            json!({
                "probe_kind": "grasp_lift",
                "object_held_in_lift": held,
                "verdict": verdict,
                "reason": reason,
                "estimated_payload_class": payload_class,
                "lift_arm_tau_err_nm": lift_tau,
                "lift_follow_err_rad": lift_ferr,
                "so101_load_delta_pct": so101_delta,
                "j7_hold_meas_rad": med_j7_meas,
                "j7_hold_torque_nm": med_j7_tq,
                "windows": windows,
            })
        }

        _ => Value::Null,
    }
}
