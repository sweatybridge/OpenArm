//! reBot kinematics, dynamics, collision, planning, and calibration as a
//! memory-safe pgrx Postgres extension (pure Rust: openrr/k + nalgebra).
//!
//! No C++ FFI: bad input raises a SQL ERROR (pgrx catches panics at the FFI
//! boundary), never a backend crash. All exported functions are pure
//! (`immutable, parallel_safe`).

use k::prelude::*;
use nalgebra::{Isometry3, Translation3, UnitQuaternion};
use pgrx::prelude::*;

pg_module_magic!();

mod calib;
mod camera;
mod config;
mod mesh_collision;
mod meshes;
mod model;
mod plan;
mod probe;
mod so101_meshes;
mod so101_plan;

pub(crate) use config::Config;
use config::{json_finite, json_pos_usize};
use model::{seg_seg_distance, ArmModel, V3};

fn load_chain(urdf: &str) -> k::Chain<f64> {
    let robot = urdf_rs::read_from_string(urdf)
        .unwrap_or_else(|e| panic!("URDF parse failed: {e}"));
    k::Chain::<f64>::from(&robot)
}

/// Forward kinematics: world pose of `end_joint` at joint positions `q` (rad).
/// Returns `[x, y, z, qw, qx, qy, qz]` — metres + unit quaternion.
#[pg_extern(immutable, parallel_safe)]
fn rebot_fk(urdf: &str, q: Vec<f64>, end_joint: &str) -> Vec<f64> {
    if !q.iter().all(|v| v.is_finite()) {
        panic!("joint positions must be finite");
    }
    let chain = load_chain(urdf);
    if q.len() != chain.dof() {
        panic!(
            "joint length mismatch: expected {}, got {}",
            chain.dof(),
            q.len()
        );
    }
    chain.set_joint_positions_unchecked(&q);
    chain.update_transforms();
    let node = chain
        .find(end_joint)
        .unwrap_or_else(|| panic!("joint not found: {end_joint}"));
    let t = node
        .world_transform()
        .unwrap_or_else(|| panic!("no transform for {end_joint}"));
    let tr = t.translation.vector;
    let r = t.rotation;
    vec![tr.x, tr.y, tr.z, r.w, r.i, r.j, r.k]
}

/// Inverse kinematics: joint positions reaching `target` = `[x, y, z, qw, qx, qy, qz]`
/// from seed `q0` along serial chain ending at `end_joint`.
#[pg_extern(immutable, parallel_safe)]
fn b601_ik(urdf: &str, end_joint: &str, target: Vec<f64>, q0: Vec<f64>) -> Vec<f64> {
    if target.len() != 7 || !target.iter().all(|v| v.is_finite()) {
        panic!("target must be finite [x, y, z, qw, qx, qy, qz]");
    }
    if !q0.iter().all(|v| v.is_finite()) {
        panic!("seed q0 must be finite");
    }
    let q_quat = nalgebra::Quaternion::new(target[3], target[4], target[5], target[6]);
    let quat = UnitQuaternion::try_new(q_quat, 1e-12)
        .unwrap_or_else(|| panic!("target orientation quaternion must have non-zero norm"));
    let chain = load_chain(urdf);
    let node = chain
        .find(end_joint)
        .unwrap_or_else(|| panic!("joint not found: {end_joint}"));
    let arm = k::SerialChain::from_end(node);
    arm.set_joint_positions(&q0)
        .unwrap_or_else(|e| panic!("seed q0: {e}"));
    let pose = Isometry3::from_parts(Translation3::new(target[0], target[1], target[2]), quat);
    let solver = k::JacobianIkSolver::<f64>::default();
    solver
        .solve(&arm, &pose)
        .unwrap_or_else(|e| panic!("IK did not converge: {e}"));
    arm.joint_positions()
}

/// Degrees of freedom of the URDF chain.
#[pg_extern(immutable, parallel_safe)]
fn rebot_dof(urdf: &str) -> i32 {
    load_chain(urdf).dof() as i32
}

/// `gripper_end` position in the base frame at 6 arm joint angles `q6`.
#[pg_extern(immutable, parallel_safe)]
fn rebot_fk_tip(urdf: &str, q6: Vec<f64>) -> Vec<f64> {
    let arm = ArmModel::new(urdf);
    let p = arm.fk_pose(&q6).translation.vector;
    vec![p.x, p.y, p.z]
}

/// Tool tip point in the base frame: `gripper_end + R(gripper_end) * tip_offset`.
#[pg_extern(immutable, parallel_safe)]
fn rebot_tip_point(urdf: &str, q6: Vec<f64>, tip_offset: Vec<f64>) -> Vec<f64> {
    let arm = ArmModel::new(urdf);
    let p = arm.tip_point(&q6, &tip_offset);
    vec![p.x, p.y, p.z]
}

/// Joint torques (Nm, 6 arm joints) to hold pose `q` against gravity.
#[pg_extern(immutable, parallel_safe)]
fn rebot_gravity_torques(urdf: &str, q: Vec<f64>, config: pgrx::JsonB) -> Vec<f64> {
    let cfg = Config::from_json(&config.0);
    let arm = ArmModel::new(urdf);
    arm.gravity(&q, &cfg).to_vec()
}

/// Joint origins + `gripper_end` (7 points, flattened to 21 floats) at pose `q`.
#[pg_extern(immutable, parallel_safe)]
fn rebot_joint_points(urdf: &str, q: Vec<f64>) -> Vec<f64> {
    let arm = ArmModel::new(urdf);
    arm.joint_points(&q)
        .iter()
        .flat_map(|p| p.iter().copied())
        .collect()
}

/// Is the straight joint-space interpolation `a -> b` clear of the worktop (`sweep.path_safe`)?
#[pg_extern(immutable, parallel_safe)]
fn rebot_path_safe(
    urdf: &str,
    a: Vec<f64>,
    b: Vec<f64>,
    config: pgrx::JsonB,
    samples: default!(i32, 40),
) -> bool {
    if !(2..=10_000).contains(&samples) {
        panic!("samples must be in 2..=10000, got {samples}");
    }
    let cfg = Config::from_json(&config.0);
    let arm = ArmModel::new(urdf);
    arm.path_safe(&a, &b, samples as usize, &cfg)
}

// --------------------------------------------------------------------------- //
// Sag / gain residual map fitting — port of identify.fit_sag_map (§7.3b).
// --------------------------------------------------------------------------- //

struct SagHold {
    q: Vec<f64>,
    tau: [f64; 6],
    r: [f64; 6],
    tip: [f64; 3],
}

fn parse_fixed_arr<const N: usize>(v: &serde_json::Value, ctx: &str) -> [f64; N] {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("{ctx} must be an array of {N} numbers"));
    if a.len() < N {
        panic!("{ctx} must have at least {N} numbers, got {}", a.len());
    }
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = json_finite(&a[i], ctx);
    }
    out
}

fn parse_holds(v: &serde_json::Value) -> Vec<SagHold> {
    let Some(arr) = v.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .enumerate()
        .map(|(idx, h)| {
            let qa = h
                .get("q")
                .and_then(|x| x.as_array())
                .unwrap_or_else(|| panic!("hold {idx} missing q array"));
            if qa.len() < 6 {
                panic!("hold {idx} q must have at least 6 angles");
            }
            let q: Vec<f64> = qa.iter().map(|x| json_finite(x, "hold.q")).collect();
            SagHold {
                q,
                tau: parse_fixed_arr::<6>(&h["tau"], "hold.tau"),
                r: parse_fixed_arr::<6>(&h["r"], "hold.r"),
                tip: parse_fixed_arr::<3>(&h["tip"], "hold.tip"),
            }
        })
        .collect()
}

fn wls_affine(x: &[f64], y: &[f64], w: &[f64]) -> (f64, f64) {
    let (mut sxx, mut sx, mut sw, mut sxy, mut sy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..x.len() {
        let wi = w[i];
        sxx += wi * x[i] * x[i];
        sx += wi * x[i];
        sw += wi;
        sxy += wi * x[i] * y[i];
        sy += wi * y[i];
    }
    let det = sxx * sw - sx * sx;
    if det.abs() < 1e-12 {
        (0.0, sy / sw.max(1e-12))
    } else {
        ((sxy * sw - sy * sx) / det, (sxx * sy - sx * sxy) / det)
    }
}

fn huber_affine(x: &[f64], y: &[f64], huber_rad: f64) -> (f64, f64) {
    let n = x.len();
    let ones = vec![1.0; n];
    let mut coef = wls_affine(x, y, &ones);
    for _ in 0..20 {
        let w: Vec<f64> = (0..n)
            .map(|i| {
                let r = (y[i] - (coef.0 * x[i] + coef.1)).abs();
                if r > huber_rad {
                    huber_rad / r.max(1e-12)
                } else {
                    1.0
                }
            })
            .collect();
        coef = wls_affine(x, y, &w);
    }
    coef
}

fn per_joint_rms(holds: &[&SagHold], pm: &[(f64, f64); 6]) -> f64 {
    if holds.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for h in holds {
        for j in 0..6 {
            let pred = pm[j].0 * h.tau[j] + pm[j].1;
            total += (h.r[j] - pred).powi(2);
        }
    }
    1000.0 * (total / (holds.len() * 6) as f64).sqrt()
}

fn tool_mm_per_rad(arm: &ArmModel, q6: &[f64]) -> [f64; 6] {
    let base = arm.fk_pose(q6).translation.vector;
    let mut out = [0.0; 6];
    let mut moved = [0.0; 6];
    moved.copy_from_slice(&q6[..6]);
    for j in 0..6 {
        let orig = moved[j];
        moved[j] = orig + 1e-4;
        let shifted = arm.fk_pose(&moved).translation.vector;
        out[j] = (shifted - base).norm() / 1e-4;
        moved[j] = orig;
    }
    out
}

/// Canonical dynamics provenance key matching Python `b601_ik.dynamics_key()`.
#[pg_extern(immutable, parallel_safe)]
fn rebot_dynamics_key(config: pgrx::JsonB) -> String {
    Config::from_json(&config.0).dynamics_key()
}

/// Fit the per-joint sag residual map from hold samples (`identify.fit_sag_map`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_fit_sag_map(
    urdf: &str,
    holds: pgrx::JsonB,
    kp_key: &str,
    rig_fingerprint: &str,
    zeros_key: &str,
    config: pgrx::JsonB,
    min_holds: default!(Option<i32>, "NULL"),
    with_tau: default!(bool, "false"),
    dynamics_key: default!(Option<&str>, "NULL"),
) -> pgrx::JsonB {
    use serde_json::json;
    let cfg = config
        .0
        .as_object()
        .unwrap_or_else(|| panic!("learning config must be a jsonb object"));
    let gate = |key: &str| -> f64 {
        let v = cfg
            .get(key)
            .unwrap_or_else(|| panic!("learning config missing required key '{key}'"));
        json_finite(v, &format!("learning config {key}"))
    };
    let sag_huber_rad = gate("sag_huber_rad");
    let sag_validate_max_mrad = gate("sag_validate_max_mrad");
    let sag_validate_ratio = gate("sag_validate_ratio");
    let sag_span_radius_m = gate("sag_span_radius_m");
    let sag_span_height_m = gate("sag_span_height_m");
    let hs = parse_holds(&holds.0);
    let min_holds = match min_holds {
        Some(v) => {
            if v < 1 {
                panic!("min_holds must be >= 1, got {v}");
            }
            v as usize
        }
        None => json_pos_usize(
            cfg.get("sag_min_holds")
                .unwrap_or_else(|| panic!("learning config missing required key 'sag_min_holds'")),
            "learning config sag_min_holds",
            100_000,
        ),
    };
    if hs.len() < min_holds {
        return pgrx::JsonB(json!({
            "ok": false,
            "reasons": [format!("only {} holds (need {}): let more executions accumulate", hs.len(), min_holds)]
        }));
    }
    let radius: Vec<f64> = hs
        .iter()
        .map(|h| (h.tip[0].powi(2) + h.tip[1].powi(2)).sqrt())
        .collect();
    let height: Vec<f64> = hs.iter().map(|h| h.tip[2]).collect();
    let rmin = radius.iter().cloned().fold(f64::INFINITY, f64::min);
    let rmax = radius.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let hmin = height.iter().cloned().fold(f64::INFINITY, f64::min);
    let hmax = height.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if rmax - rmin < sag_span_radius_m || hmax - hmin < sag_span_height_m {
        return pgrx::JsonB(json!({
            "ok": false,
            "reasons": [format!("the holds do not span the workspace (radius span {:.2} m, height span {:.2} m)", rmax - rmin, hmax - hmin)]
        }));
    }
    let train: Vec<&SagHold> = hs
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 5 != 4)
        .map(|(_, h)| h)
        .collect();
    let test: Vec<&SagHold> = hs
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 5 == 4)
        .map(|(_, h)| h)
        .collect();
    let mut pm = [(0.0_f64, 0.0_f64); 6];
    for j in 0..6 {
        let x: Vec<f64> = train.iter().map(|h| h.tau[j]).collect();
        let y: Vec<f64> = train.iter().map(|h| h.r[j]).collect();
        pm[j] = huber_affine(&x, &y, sag_huber_rad);
    }
    let train_rms = per_joint_rms(&train, &pm);
    let test_rms = per_joint_rms(&test, &pm);
    if test_rms > sag_validate_max_mrad || test_rms > (sag_validate_ratio * train_rms).max(1.0) {
        return pgrx::JsonB(json!({
            "ok": false,
            "rms_mrad": (test_rms * 1000.0).round_ties_even() / 1000.0,
            "reasons": [format!("hold-out validation failed: {:.1} mrad held out vs {:.1} mrad train (an overfit map is not applied)", test_rms, train_rms)]
        }));
    }
    let dof = hs.iter().map(|h| h.q.len()).min().unwrap_or(6);
    let mut q_min = vec![f64::INFINITY; dof];
    let mut q_max = vec![f64::NEG_INFINITY; dof];
    let mut tau_min = vec![f64::INFINITY; 6];
    let mut tau_max = vec![f64::NEG_INFINITY; 6];
    for h in &hs {
        for j in 0..dof {
            q_min[j] = q_min[j].min(h.q[j]);
            q_max[j] = q_max[j].max(h.q[j]);
        }
        for j in 0..6 {
            tau_min[j] = tau_min[j].min(h.tau[j]);
            tau_max[j] = tau_max[j].max(h.tau[j]);
        }
    }
    let mean_q6: Vec<f64> = (0..6)
        .map(|j| hs.iter().map(|h| h.q[j]).sum::<f64>() / hs.len() as f64)
        .collect();
    let arm = ArmModel::new(urdf);
    let sens = tool_mm_per_rad(&arm, &mean_q6);
    let mut per_joint = [0.0_f64; 6];
    for j in 0..6 {
        let mut acc = 0.0;
        for h in &test {
            let e = h.r[j] - (pm[j].0 * h.tau[j] + pm[j].1);
            acc += e * e;
        }
        per_joint[j] = if test.is_empty() {
            0.0
        } else {
            (acc / test.len() as f64).sqrt()
        };
    }
    let validated_mm = 1000.0
        * (0..6)
            .map(|j| (per_joint[j] * sens[j]).powi(2))
            .sum::<f64>()
            .sqrt();
    let per_motor: serde_json::Map<String, serde_json::Value> = (0..6)
        .map(|j| (format!("{}", j + 1), json!({"a": pm[j].0, "b": pm[j].1})))
        .collect();
    pgrx::JsonB(json!({
        "ok": true,
        "rms_mrad": (test_rms * 1000.0).round_ties_even() / 1000.0,
        "train_rms_mrad": (train_rms * 1000.0).round_ties_even() / 1000.0,
        "map": {
            "version": 2,
            "kp_key": kp_key,
            "rig_fingerprint": rig_fingerprint,
            "zeros_key": zeros_key,
            "with_tau": with_tau,
            "dynamics_key": dynamics_key.unwrap_or(""),
            "per_motor": per_motor,
            "samples": hs.len(),
            "rms_mrad": (test_rms * 1000.0).round_ties_even() / 1000.0,
            "validated_mm": (validated_mm * 100.0).round_ties_even() / 100.0,
            "envelope": {"q_min": q_min, "q_max": q_max, "tau_min": tau_min, "tau_max": tau_max, "radius_m": [rmin, rmax], "height_m": [hmin, hmax]}
        }
    }))
}

// --------------------------------------------------------------------------- //
// Capsule-capsule self-collision & inter-arm segment distance.
// --------------------------------------------------------------------------- //

#[pg_extern(immutable, parallel_safe)]
fn rebot_self_collision_free(urdf: &str, q: Vec<f64>, config: pgrx::JsonB) -> bool {
    let cfg = Config::from_json(&config.0);
    let arm = ArmModel::new(urdf);
    arm.self_collision_free(&q, &cfg)
}

#[pg_extern(immutable, parallel_safe)]
fn rebot_seg_seg_distance(p1: Vec<f64>, q1: Vec<f64>, p2: Vec<f64>, q2: Vec<f64>) -> f64 {
    let v = |a: Vec<f64>| {
        if a.len() != 3 || !a.iter().all(|x| x.is_finite()) {
            panic!("segment endpoint must be finite [x,y,z]");
        }
        V3::new(a[0], a[1], a[2])
    };
    seg_seg_distance(v(p1), v(q1), v(p2), v(q2))
}

#[pg_extern(immutable, parallel_safe)]
fn rebot_min_self_clearance(urdf: &str, q: Vec<f64>, config: pgrx::JsonB) -> f64 {
    let cfg = Config::from_json(&config.0);
    let arm = ArmModel::new(urdf);
    arm.min_self_clearance(&q, &cfg)
}

/// Exact parry3d convex-hull signed self-clearance (m) across non-adjacent B601
/// link meshes (`base_link..gripper_right`). Negative = penetration depth.
#[pg_extern(immutable, parallel_safe)]
fn rebot_mesh_self_clearance(
    urdf: &str,
    q: Vec<f64>,
    jaw_slide_m: default!(f64, 0.0),
) -> f64 {
    let arm = ArmModel::new(urdf);
    mesh_collision::mesh_self_clearance(&arm, &q, jaw_slide_m)
        .unwrap_or_else(|| panic!("URDF does not contain the B601 link set for mesh collision"))
}

/// Exact lowest world-Z vertex (m) across moving B601 link meshes (`link2..gripper_right`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_mesh_lowest_z(
    urdf: &str,
    q: Vec<f64>,
    jaw_slide_m: default!(f64, 0.0),
) -> f64 {
    let arm = ArmModel::new(urdf);
    mesh_collision::mesh_lowest_z(&arm, &q, jaw_slide_m)
        .unwrap_or_else(|| panic!("URDF does not contain the B601 link set for mesh surface check"))
}

// --------------------------------------------------------------------------- //
// Joint limits + distorted projection + ray-plane intersection.
// --------------------------------------------------------------------------- //

#[pg_extern(immutable, parallel_safe)]
fn rebot_within_limits(
    q: Vec<f64>,
    config: pgrx::JsonB,
    margin: default!(f64, 0.0),
) -> bool {
    let cfg = Config::from_json(&config.0);
    if q.len() != 6 || !q.iter().all(|v| v.is_finite()) || !margin.is_finite() {
        panic!("expected 6 finite joint angles and finite margin");
    }
    q.iter()
        .zip(cfg.limits.iter())
        .all(|(v, l)| *v >= l[0] + margin && *v <= l[1] - margin)
}

/// Project a base-frame point with optional Brown-Conrady distortion (`dist` may be empty).
#[pg_extern(immutable, parallel_safe)]
fn rebot_project_dist(
    k: Vec<f64>,
    t_base_cam: Vec<f64>,
    point: Vec<f64>,
    dist: Vec<f64>,
) -> Option<Vec<f64>> {
    camera::project_dist(&k, &t_base_cam, &point, &dist)
        .unwrap_or_else(|e| panic!("{e}"))
        .map(|uv| uv.to_vec())
}

/// Where the pixel's ray meets the horizontal plane (`extrinsics.ray_plane`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_ray_plane(
    k: Vec<f64>,
    dist: Vec<f64>,
    t_base_cam: Vec<f64>,
    u: f64,
    v: f64,
    plane_z: f64,
) -> pgrx::JsonB {
    let (point, distance, grazing) = camera::ray_plane_impl(&k, &dist, &t_base_cam, u, v, plane_z)
        .unwrap_or_else(|e| panic!("{e}"));
    pgrx::JsonB(serde_json::json!({
        "point": point,
        "distance": distance,
        "grazing_deg": grazing,
    }))
}

// --------------------------------------------------------------------------- //
// SO-101 kinematics & heterogeneous B601 <-> SO-101 inter-arm collision
// --------------------------------------------------------------------------- //

/// Forward kinematics for SO-101 `gripper_frame_link` at 5 arm joint angles + jaw angle (rad).
/// Returns `[x, y, z, qw, qx, qy, qz]` in the SO-101 base frame.
#[pg_extern(immutable, parallel_safe)]
fn rebot_so101_fk(urdf: &str, q5: Vec<f64>, jaw_rad: default!(f64, 0.0)) -> Vec<f64> {
    let arm = mesh_collision::So101Model::new(urdf);
    let t = arm.fk_pose(&q5, jaw_rad);
    let tr = t.translation.vector;
    let r = t.rotation;
    vec![tr.x, tr.y, tr.z, r.w, r.i, r.j, r.k]
}

/// Exact convex-hull self-collision and lowest moving-link Z for an SO-101 pose.
#[pg_extern(immutable, parallel_safe)]
fn rebot_so101_self_collision(
    urdf: &str,
    q5: Vec<f64>,
    jaw_rad: default!(f64, 0.0),
) -> pgrx::JsonB {
    let arm = mesh_collision::So101Model::new(urdf);
    let res = mesh_collision::so101_self_collision(&arm, &q5, jaw_rad);
    pgrx::JsonB(serde_json::json!({
        "collision": res.collision,
        "min_clearance_m": res.min_clearance_m,
        "pair": res.pair.map(|(a, b)| vec![a, b]),
        "lowest_z_m": res.lowest_z_m,
    }))
}

/// Exact `parry3d-f64` signed clearance across all 70 B601 x SO-101 link hull pairs
/// in a shared world frame (`base_pose` = `[]` or `[x, y, z, roll, pitch, yaw]`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_inter_arm_clearance(
    b601_urdf: &str,
    b601_q6: Vec<f64>,
    b601_jaw_m: f64,
    b601_base_pose: Vec<f64>,
    so101_urdf: &str,
    so101_q5: Vec<f64>,
    so101_jaw_rad: f64,
    so101_base_pose: Vec<f64>,
) -> pgrx::JsonB {
    let b601 = ArmModel::new(b601_urdf);
    let so101 = mesh_collision::So101Model::new(so101_urdf);
    let b_iso = mesh_collision::iso_from_base_pose(&b601_base_pose);
    let s_iso = mesh_collision::iso_from_base_pose(&so101_base_pose);
    let res = mesh_collision::inter_arm_clearance(
        &b601,
        &b601_q6,
        b601_jaw_m,
        &b_iso,
        &so101,
        &so101_q5,
        so101_jaw_rad,
        &s_iso,
    );
    pgrx::JsonB(serde_json::json!({
        "collision": res.collision,
        "min_clearance_m": res.min_clearance_m,
        "b601_link": res.b601_link,
        "so101_link": res.so101_link,
        "b601_tip_world": res.b601_tip_world,
        "so101_tip_world": res.so101_tip_world,
        "tip_distance_m": res.tip_distance_m,
    }))
}

fn parse_traj_waypoints(
    waypoints: &[serde_json::Value],
    n_dof: usize,
    label: &str,
) -> Vec<(f64, Vec<f64>)> {
    if waypoints.is_empty() {
        panic!("{label} trajectory has no waypoints");
    }
    let mut parsed = Vec::with_capacity(waypoints.len());
    let mut prev_t: Option<f64> = None;
    for (idx, wp) in waypoints.iter().enumerate() {
        let wt = json_finite(&wp["t"], &format!("{label} waypoint {idx}.t"));
        if wt < 0.0 {
            panic!("{label} waypoint {idx} has negative timestamp {wt}");
        }
        if let Some(pt) = prev_t {
            if wt < pt {
                panic!("{label} waypoint {idx} timestamp {wt} precedes previous timestamp {pt}");
            }
        }
        prev_t = Some(wt);
        let qa = wp["q"]
            .as_array()
            .unwrap_or_else(|| panic!("{label} waypoint {idx} missing q array"));
        if qa.len() < n_dof {
            panic!("{label} waypoint {idx} q len {} < expected {n_dof}", qa.len());
        }
        let q: Vec<f64> = qa
            .iter()
            .map(|v| json_finite(v, &format!("{label} waypoint {idx}.q")))
            .collect();
        parsed.push((wt, q));
    }
    parsed
}

fn sample_parsed_traj_at(parsed: &[(f64, Vec<f64>)], t: f64) -> Vec<f64> {
    if t <= parsed[0].0 || parsed.len() == 1 {
        return parsed[0].1.clone();
    }
    let last = parsed.last().unwrap();
    if t >= last.0 {
        return last.1.clone();
    }
    for i in 1..parsed.len() {
        let (ta, ref qa) = parsed[i - 1];
        let (tb, ref qb) = parsed[i];
        if t <= tb {
            let dt = (tb - ta).max(1e-9);
            let alpha = ((t - ta) / dt).clamp(0.0, 1.0);
            return qa
                .iter()
                .zip(qb.iter())
                .map(|(a, b)| a + alpha * (b - a))
                .collect();
        }
    }
    last.1.clone()
}

/// Time-synchronized inter-arm `parry3d-f64` collision sweep across two planned
/// trajectories (`b601_traj` and `so101_traj` in `rebot-joint-trajectory` JSON format).
#[pg_extern(immutable, parallel_safe)]
fn rebot_inter_arm_path_safe(
    b601_urdf: &str,
    b601_traj: pgrx::JsonB,
    b601_base_pose: Vec<f64>,
    so101_urdf: &str,
    so101_traj: pgrx::JsonB,
    so101_base_pose: Vec<f64>,
    min_clearance_m: default!(f64, 0.015),
    samples: default!(i32, 60),
) -> pgrx::JsonB {
    if !(2..=2000).contains(&samples) || !min_clearance_m.is_finite() || min_clearance_m < 0.0 {
        panic!("invalid samples (2..=2000) or min_clearance_m (must be finite and >= 0)");
    }
    let b_wps = b601_traj.0["waypoints"]
        .as_array()
        .unwrap_or_else(|| panic!("b601_traj missing waypoints"));
    let s_wps = so101_traj.0["waypoints"]
        .as_array()
        .unwrap_or_else(|| panic!("so101_traj missing waypoints"));
    let b_parsed = parse_traj_waypoints(b_wps, 6, "b601");
    let s_parsed = parse_traj_waypoints(s_wps, 5, "so101");
    let dur_b = b_parsed.last().unwrap().0;
    let dur_s = s_parsed.last().unwrap().0;
    let total_dur = dur_b.max(dur_s).max(0.0);

    let b601 = ArmModel::new(b601_urdf);
    let so101 = mesh_collision::So101Model::new(so101_urdf);
    let b_iso = mesh_collision::iso_from_base_pose(&b601_base_pose);
    let s_iso = mesh_collision::iso_from_base_pose(&so101_base_pose);

    let mut worst_clr = f64::INFINITY;
    let mut worst_t = 0.0;
    let mut worst_b = "";
    let mut worst_s = "";

    // Guarantee temporal sampling density dt <= 0.05 s and sweep a bounded
    // inter-arm clock skew band |t_a - t_b| <= 0.15 s.
    const MAX_DT_S: f64 = 0.05;
    const SKEW_OFFSETS_S: [f64; 5] = [-0.15, -0.075, 0.0, 0.075, 0.15];
    let min_samples = ((total_dur / MAX_DT_S).ceil() as usize + 1).max(2);
    let n = (samples as usize).max(min_samples).min(10_000);
    let mut pairs_checked: usize = 0;

    for i in 0..n {
        let frac = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
        let t_a = frac * total_dur;
        let bq = sample_parsed_traj_at(&b_parsed, t_a);
        // Convert B601 motor 7 rad (0..4.9) roughly to finger slide (0..0.05 m).
        let b_jaw_m = if bq.len() >= 7 {
            ((bq[6] / 4.90).clamp(0.0, 1.0)) * 0.045
        } else {
            0.0
        };
        let mut last_tb: Option<f64> = None;
        for &dt in &SKEW_OFFSETS_S {
            let t_b = (t_a + dt).clamp(0.0, total_dur);
            if let Some(prev) = last_tb {
                if (t_b - prev).abs() < 1e-9 {
                    continue;
                }
            }
            last_tb = Some(t_b);
            let sq = sample_parsed_traj_at(&s_parsed, t_b);
            let s_jaw_rad = if sq.len() >= 6 { sq[5] } else { 0.0 };
            let chk = mesh_collision::inter_arm_clearance(
                &b601,
                &bq[..6],
                b_jaw_m,
                &b_iso,
                &so101,
                &sq[..5],
                s_jaw_rad,
                &s_iso,
            );
            pairs_checked += 1;
            let clr = if chk.min_clearance_m.is_finite() {
                chk.min_clearance_m
            } else {
                f64::NEG_INFINITY
            };
            if clr < worst_clr {
                worst_clr = clr;
                worst_t = t_a;
                worst_b = chk.b601_link;
                worst_s = chk.so101_link;
            }
        }
    }

    let safe = worst_clr.is_finite() && worst_clr >= min_clearance_m;
    pgrx::JsonB(serde_json::json!({
        "safe": safe,
        "min_clearance_m": if worst_clr.is_finite() { serde_json::json!(worst_clr) } else { serde_json::json!(null) },
        "required_clearance_m": min_clearance_m,
        "worst_t_s": worst_t,
        "b601_link": worst_b,
        "so101_link": worst_s,
        "samples_checked": n,
        "pairs_checked": pairs_checked,
        "skew_band_s": 0.15,
    }))
}

/// Summarize B601 motor-7 grasp contact/stiffness/deformation/slip telemetry.
#[pg_extern(immutable, parallel_safe)]
fn rebot_summarize_grasp_telemetry(telemetry: pgrx::JsonB) -> pgrx::JsonB {
    pgrx::JsonB(probe::summarize_grasp_telemetry(&telemetry.0))
}

/// Evaluate fail-closed proprioceptive probe telemetry against a planned trajectory.
#[pg_extern(immutable, parallel_safe)]
fn rebot_evaluate_probe(
    urdf: &str,
    trajectory: pgrx::JsonB,
    telemetry: pgrx::JsonB,
    so101_baseline: default!(Option<Vec<f64>>, "NULL"),
    so101_samples: default!(Option<pgrx::JsonB>, "NULL"),
    thresholds: default!(Option<pgrx::JsonB>, "NULL"),
) -> pgrx::JsonB {
    pgrx::JsonB(probe::evaluate_trajectory_probe(
        urdf,
        &trajectory.0,
        &telemetry.0,
        so101_baseline.as_deref(),
        so101_samples.as_ref().map(|j| &j.0),
        thresholds.as_ref().map(|j| &j.0),
    ))
}

/// Forward kinematics JSON for SO-101 (`gripper_frame_link` in `base_link` frame).
#[pg_extern(immutable, parallel_safe)]
fn rebot_so101_fk_pose(q5: Vec<f64>) -> pgrx::JsonB {
    pgrx::JsonB(so101_plan::fk_json(&q5))
}

/// Plan a 5-DOF + gripper SO-101 trajectory (`rebot-joint-trajectory` JSON + summary).
#[pg_extern(immutable, parallel_safe)]
fn rebot_plan_so101(
    start_q: Vec<f64>,
    targets: pgrx::JsonB,
    options: default!(pgrx::JsonB, "'{}'::jsonb"),
    gripper_mode: default!(&str, "'none'"),
) -> pgrx::JsonB {
    pgrx::JsonB(so101_plan::plan_so101_json(&start_q, &targets.0, &options.0, gripper_mode))
}

/// Plan a collision-aware lift-then-fold SO-101 return-to-home trajectory.
#[pg_extern(immutable, parallel_safe)]
fn rebot_plan_so101_home(
    start_q: Vec<f64>,
    options: default!(pgrx::JsonB, "'{}'::jsonb"),
) -> pgrx::JsonB {
    pgrx::JsonB(so101_plan::plan_so101_home_json(&start_q, &options.0))
}

/// Dual-camera stereo ray triangulation (`geometry.js:triangulateRays`).
#[pg_extern(immutable, parallel_safe)]
fn rebot_triangulate_pixel(
    k1: Vec<f64>,
    dist1: Vec<f64>,
    t_base_cam1: Vec<f64>,
    u1: f64,
    v1: f64,
    k2: Vec<f64>,
    dist2: Vec<f64>,
    t_base_cam2: Vec<f64>,
    u2: f64,
    v2: f64,
) -> pgrx::JsonB {
    let val = camera::triangulate_pixel_impl(
        &k1, &dist1, &t_base_cam1, u1, v1, &k2, &dist2, &t_base_cam2, u2, v2,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    pgrx::JsonB(val)
}

#[cfg(test)]
mod tests {
    const SAMPLE_URDF: &str = r#"
<robot name="test">
  <link name="base"/>
  <link name="l1"/>
  <link name="l2"/>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
  </joint>
</robot>
"#;

    #[test]
    fn test_dof() {
        assert_eq!(crate::rebot_dof(SAMPLE_URDF), 2);
    }

    #[test]
    fn test_fk_zero() {
        let pose = crate::rebot_fk(SAMPLE_URDF, vec![0.0, 0.0], "j2");
        assert_eq!(pose.len(), 7);
        assert!((pose[2] - 0.6).abs() < 1e-9, "tip z = {}", pose[2]);
    }
}
