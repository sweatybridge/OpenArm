//! Pure-Rust SO-101 kinematics, damped-least-squares 5-DOF IK, trajectory planner,
//! and safe return-home planner (`rebot_so101_fk`, `rebot_plan_so101`,
//! `rebot_plan_so101_home`).
//!
//! Parity port of `apps/host/lib/so101_ik.py` + `multi_arm.plan_so101_request`
//! matching `SO101_Arm.urdf` to <1e-12 m.

use nalgebra::{DMatrix, DVector, Matrix3, Matrix4, Vector3};
use serde_json::{json, Value};

const JOINTS: [([f64; 3], [f64; 3], [f64; 2]); 5] = [
    ([0.0388353, -8.97657e-09, 0.0624], [3.14159, 4.18253e-17, -3.14159], [-1.91986, 1.91986]),
    ([-0.0303992, -0.0182778, -0.0542], [-1.5708, -1.5708, 0.0], [-1.74533, 1.74533]),
    ([-0.11257, -0.028, 1.73763e-16], [-3.63608e-16, 8.74301e-16, 1.5708], [-1.69, 1.69]),
    ([-0.1349, 0.0052, 3.62355e-17], [4.02456e-15, 8.67362e-16, -1.5708], [-1.65806, 1.65806]),
    ([5.55112e-17, -0.0611, 0.0181], [1.5708, 0.0486795, 3.14159], [-2.74385, 2.84121]),
];

const TOOL_XYZ: [f64; 3] = [-0.0079, -0.000218121, -0.0981274];
const TOOL_RPY: [f64; 3] = [0.0, 3.14159, 0.0];

const GRIPPER_CLOSED: f64 = 0.0;
const GRIPPER_OPEN: f64 = 1.5;
const GRIPPER_LOWER: f64 = -0.174533;
const GRIPPER_UPPER: f64 = 1.74533;
const GRIPPER_STROKE_S: f64 = 2.5;
const MAX_ARM_MEAN_VEL_RAD_S: f64 = 0.45;
const START_PARK_SAG_MAX_RAD: f64 = 0.15;
const START_GRIPPER_MARGIN_RAD: f64 = 0.30;
const HOME_Q6: [f64; 6] = [0.0, -1.74, 1.67, 1.35, -1.5708, 0.0];
const RETURN_LIFT_Q4: [f64; 4] = [-0.80, 1.20, -0.20, -1.5708];

fn round_n(v: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    (v * f).round() / f
}

fn rot_x(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
}

fn rot_y(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
}

fn rot_z(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
}

fn rpy_to_rot(rpy: [f64; 3]) -> Matrix3<f64> {
    rot_z(rpy[2]) * rot_y(rpy[1]) * rot_x(rpy[0])
}

fn make_transform(xyz: [f64; 3], rpy: [f64; 3]) -> Matrix4<f64> {
    let mut t = Matrix4::identity();
    let rot = rpy_to_rot(rpy);
    for r in 0..3 {
        for c in 0..3 {
            t[(r, c)] = rot[(r, c)];
        }
    }
    t[(0, 3)] = xyz[0];
    t[(1, 3)] = xyz[1];
    t[(2, 3)] = xyz[2];
    t
}

fn transform_world_to_arm(point_world: [f64; 3], base_pose: [f64; 6]) -> [f64; 3] {
    let r = rpy_to_rot([base_pose[3], base_pose[4], base_pose[5]]);
    let t = Vector3::new(base_pose[0], base_pose[1], base_pose[2]);
    let p = Vector3::new(point_world[0], point_world[1], point_world[2]);
    let local = r.transpose() * (p - t);
    [local.x, local.y, local.z]
}

pub fn forward_mat(q5: &[f64; 5]) -> (Matrix4<f64>, Vec<[f64; 3]>) {
    let mut t = Matrix4::identity();
    let mut origins = Vec::with_capacity(7);
    origins.push([0.0, 0.0, 0.0]);
    for i in 0..5 {
        t *= make_transform(JOINTS[i].0, JOINTS[i].1);
        let mut rz = Matrix4::identity();
        let rot = rot_z(q5[i]);
        for r in 0..3 {
            for c in 0..3 {
                rz[(r, c)] = rot[(r, c)];
            }
        }
        t *= rz;
        origins.push([t[(0, 3)], t[(1, 3)], t[(2, 3)]]);
    }
    let t_tool = t * make_transform(TOOL_XYZ, TOOL_RPY);
    origins.push([t_tool[(0, 3)], t_tool[(1, 3)], t_tool[(2, 3)]]);
    (t_tool, origins)
}

pub fn fk_json(q5: &[f64]) -> Value {
    if q5.len() < 5 || !q5[..5].iter().all(|v| v.is_finite()) {
        panic!("SO-101 FK expects at least 5 finite joint angles");
    }
    let q = [q5[0], q5[1], q5[2], q5[3], q5[4]];
    let (t, origins) = forward_mat(&q);
    let tip = [t[(0, 3)], t[(1, 3)], t[(2, 3)]];
    let z_axis = [t[(0, 2)], t[(1, 2)], t[(2, 2)]];
    json!({
        "ok": true,
        "tip_m": tip,
        "tool_z": z_axis,
        "joint_points": origins,
    })
}

fn default_horizontal_wrist_roll(q_seed: Option<&[f64; 5]>) -> f64 {
    if let Some(qs) = q_seed {
        if qs[4].is_finite() {
            return if qs[4] < 0.0 { -std::f64::consts::FRAC_PI_2 } else { std::f64::consts::FRAC_PI_2 };
        }
    }
    -std::f64::consts::FRAC_PI_2
}

fn solve_ik(
    target_tip: [f64; 3],
    q_seed: Option<[f64; 5]>,
    approach_dir: &str,
    wrist_roll_rad: Option<f64>,
    pitch_down_deg: f64,
) -> ([f64; 5], f64, bool) {
    if !target_tip.iter().all(|v| v.is_finite()) {
        panic!("target_tip must be finite [x, y, z]");
    }
    let mode = approach_dir.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "auto" | "horizontal" | "side" | "top" | "vertical") {
        panic!("approach_dir must be auto, horizontal, side, top, or vertical (got {approach_dir})");
    }

    let mut eff_roll = wrist_roll_rad;
    let des_z: Option<Vector3<f64>> = match mode.as_str() {
        "horizontal" | "side" => {
            if !pitch_down_deg.is_finite() || !(-45.0..=60.0).contains(&pitch_down_deg) {
                panic!("pitch_down_deg must be in [-45, 60] (got {pitch_down_deg})");
            }
            let pd = pitch_down_deg.to_radians();
            let r_xy = target_tip[0].hypot(target_tip[1]);
            let dz = if r_xy < 1e-4 {
                Vector3::new(pd.cos(), 0.0, -pd.sin())
            } else {
                Vector3::new((target_tip[0] / r_xy) * pd.cos(), (target_tip[1] / r_xy) * pd.cos(), -pd.sin())
            };
            if eff_roll.is_none() {
                eff_roll = Some(default_horizontal_wrist_roll(q_seed.as_ref()));
            }
            Some(dz)
        }
        "top" | "vertical" => Some(Vector3::new(0.0, 0.0, -1.0)),
        _ => None,
    };

    let locked_roll = eff_roll.map(|r| {
        if !r.is_finite() {
            panic!("wrist_roll_rad must be finite");
        }
        r.clamp(JOINTS[4].2[0], JOINTS[4].2[1])
    });

    let pan = (-target_tip[1].atan2(target_tip[0].max(1e-4))).clamp(JOINTS[0].2[0], JOINTS[0].2[1]);
    let wr0 = locked_roll.unwrap_or(0.0);

    let mut seeds: Vec<[f64; 5]> = Vec::new();
    if let Some(mut s0) = q_seed {
        for j in 0..5 {
            s0[j] = s0[j].clamp(JOINTS[j].2[0], JOINTS[j].2[1]);
        }
        if let Some(lr) = locked_roll {
            s0[4] = lr;
        }
        seeds.push(s0);
    }
    if matches!(mode.as_str(), "horizontal" | "side") {
        seeds.extend_from_slice(&[
            [pan, 0.85, 0.75, -1.60, wr0],
            [pan, 0.65, 1.05, -1.65, wr0],
            [pan, 0.90, 0.50, -1.40, wr0],
            [pan, 0.45, 1.30, -1.65, wr0],
            [pan, -0.3, 0.6, 0.8, wr0],
        ]);
    } else {
        seeds.extend_from_slice(&[
            [pan, -0.3, 0.6, 0.8, wr0],
            [pan, 0.3, -0.4, 0.6, wr0],
            [pan, -0.8, 1.0, 0.5, wr0],
            [0.0, 0.0, 0.0, 0.0, wr0],
        ]);
    }

    let n_dof = if locked_roll.is_some() { 4usize } else { 5usize };
    let pos_tol = 0.003;
    let orient_tol = 0.25;
    let damping = 0.03;
    let orient_w = 0.08;
    let eps = 1e-5;
    let target_v = Vector3::new(target_tip[0], target_tip[1], target_tip[2]);

    let mut best_q = seeds[0];
    let mut best_err = f64::INFINITY;
    let mut best_score = f64::INFINITY;
    let mut best_ok = false;

    for seed in seeds {
        let mut q = seed;
        for j in 0..5 {
            q[j] = q[j].clamp(JOINTS[j].2[0], JOINTS[j].2[1]);
        }
        if let Some(lr) = locked_roll {
            q[4] = lr;
        }
        for _ in 0..120 {
            let (t, _) = forward_mat(&q);
            let p = Vector3::new(t[(0, 3)], t[(1, 3)], t[(2, 3)]);
            let z_ax = Vector3::new(t[(0, 2)], t[(1, 2)], t[(2, 2)]);
            let ep = target_v - p;
            let err = ep.norm();
            let z_err = des_z.map_or(0.0, |dz| (dz - z_ax).norm());
            let score = err + if des_z.is_some() { 0.04 * z_err } else { 0.0 };
            let ok_now = err <= pos_tol && (des_z.is_none() || z_err <= orient_tol);
            if (ok_now && !best_ok) || (ok_now == best_ok && score < best_score) {
                best_ok = ok_now;
                best_score = score;
                best_err = err;
                best_q = q;
            }
            if ok_now && (des_z.is_none() || z_err <= 0.03) {
                return (best_q, best_err, true);
            }

            let rows = if des_z.is_some() { 6 } else { 3 };
            let mut jmat = DMatrix::<f64>::zeros(rows, n_dof);
            for j in 0..n_dof {
                let mut qp = q;
                qp[j] += eps;
                let (tp, _) = forward_mat(&qp);
                let pp = Vector3::new(tp[(0, 3)], tp[(1, 3)], tp[(2, 3)]);
                let dp = (pp - p) / eps;
                jmat[(0, j)] = dp.x;
                jmat[(1, j)] = dp.y;
                jmat[(2, j)] = dp.z;
                if des_z.is_some() {
                    let zp = Vector3::new(tp[(0, 2)], tp[(1, 2)], tp[(2, 2)]);
                    let dzp = (zp - z_ax) * orient_w / eps;
                    jmat[(3, j)] = dzp.x;
                    jmat[(4, j)] = dzp.y;
                    jmat[(5, j)] = dzp.z;
                }
            }
            let mut evec = DVector::<f64>::zeros(rows);
            evec[0] = ep.x;
            evec[1] = ep.y;
            evec[2] = ep.z;
            if let Some(dz) = des_z {
                let ez = (dz - z_ax) * orient_w;
                evec[3] = ez.x;
                evec[4] = ez.y;
                evec[5] = ez.z;
            }

            let mut jtj = jmat.transpose() * &jmat;
            for d in 0..n_dof {
                jtj[(d, d)] += damping * damping;
            }
            let rhs = jmat.transpose() * evec;
            let Some(mut dq_sub) = jtj.lu().solve(&rhs) else {
                break;
            };
            let step_norm = dq_sub.norm();
            if step_norm > 0.25 {
                dq_sub *= 0.25 / step_norm;
            }
            for j in 0..n_dof {
                q[j] = (q[j] + dq_sub[j]).clamp(JOINTS[j].2[0], JOINTS[j].2[1]);
            }
            if let Some(lr) = locked_roll {
                q[4] = lr;
            }
        }
    }
    (best_q, best_err, best_ok)
}

fn ease_cosine(u: f64) -> f64 {
    0.5 * (1.0 - (std::f64::consts::PI * u.clamp(0.0, 1.0)).cos())
}

fn append_segment(waypoints: &mut Vec<(f64, [f64; 6])>, q_from: [f64; 6], q_to: [f64; 6], dur_s: f64, hz: usize) {
    let dur = dur_s.max(0.04);
    let steps = ((dur * hz as f64).round() as usize).max(2);
    let t_start = waypoints.last().map(|w| w.0).unwrap_or(0.0);
    let start_idx = if waypoints.is_empty() { 0 } else { 1 };
    for k in start_idx..=steps {
        let u = k as f64 / steps as f64;
        let s = ease_cosine(u);
        let mut q = [0.0; 6];
        for i in 0..6 {
            q[i] = round_n(q_from[i] + s * (q_to[i] - q_from[i]), 6);
        }
        waypoints.push((round_n(t_start + u * dur, 6), q));
    }
}

const SO101_SELF_RADII: [f64; 6] = [0.032, 0.022, 0.020, 0.018, 0.016, 0.018];
const SO101_SELF_PAIRS: [(usize, usize); 5] = [(0, 3), (0, 4), (0, 5), (1, 5), (2, 5)];
const SO101_BODY_RADIUS_M: f64 = 0.018;
const SO101_DESCENT_TOL_M: f64 = 5e-4;

fn seg_seg_dist3(a0: [f64; 3], a1: [f64; 3], b0: [f64; 3], b1: [f64; 3]) -> f64 {
    let va0 = Vector3::new(a0[0], a0[1], a0[2]);
    let va1 = Vector3::new(a1[0], a1[1], a1[2]);
    let vb0 = Vector3::new(b0[0], b0[1], b0[2]);
    let vb1 = Vector3::new(b1[0], b1[1], b1[2]);
    let u = va1 - va0;
    let v = vb1 - vb0;
    let w = va0 - vb0;
    let a = u.dot(&u);
    let b = u.dot(&v);
    let c = v.dot(&v);
    let d = u.dot(&w);
    let e = v.dot(&w);
    let denom = a * c - b * b;
    let eps = 1e-10;
    let mut sc = if denom < eps { 0.0 } else { (b * e - c * d) / denom };
    sc = sc.clamp(0.0, 1.0);
    let mut tc = if c > eps { (b * sc + e) / c } else { 0.0 };
    tc = tc.clamp(0.0, 1.0);
    sc = if a > eps { (b * tc - d) / a } else { 0.0 };
    sc = sc.clamp(0.0, 1.0);
    ((va0 + u * sc) - (vb0 + v * tc)).norm()
}

const SO101_HOME_MIN_TIP_Z_M: f64 = -0.016;
const SO101_MAX_BODY_BELOW_DRAG_M: f64 = 0.025;
const SO101_MAX_TIP_BELOW_DRAG_M: f64 = 0.040;

fn validate_home_q6(q_home: [f64; 6], label: &str) -> [f64; 6] {
    if !q_home.iter().all(|v| v.is_finite()) {
        panic!("SO-101 {label} contains non-finite joint angles");
    }
    for j in 0..5 {
        if q_home[j] < JOINTS[j].2[0] - 1e-6 || q_home[j] > JOINTS[j].2[1] + 1e-6 {
            panic!("SO-101 {label} motor {} ({:.4} rad) outside URDF bounds", j + 1, q_home[j]);
        }
    }
    if q_home[5] < GRIPPER_LOWER - 1e-6 || q_home[5] > GRIPPER_UPPER + 1e-6 {
        panic!("SO-101 {label} gripper ({:.4} rad) outside bounds", q_home[5]);
    }
    let tip_z = forward_mat(&[q_home[0], q_home[1], q_home[2], q_home[3], q_home[4]]).0[(2, 3)];
    if !tip_z.is_finite() || tip_z < SO101_HOME_MIN_TIP_Z_M {
        panic!(
            "SO-101 {label} places gripper tip below physical worktop floor ({:.1} mm < {:.1} mm)",
            tip_z * 1000.0,
            SO101_HOME_MIN_TIP_Z_M * 1000.0
        );
    }
    q_home
}

fn check_so101_waypoints_safe(
    waypoints: &[(f64, [f64; 6])],
    tip_floor_z: f64,
    require_exit_floor: bool,
    context: &str,
) {
    if waypoints.is_empty() {
        return;
    }
    let mut prev_body_zs: Option<[f64; 4]> = None;
    let mut prev_tip_z: Option<f64> = None;
    let mut prev_body_xy: Option<[[f64; 2]; 4]> = None;
    let mut prev_tip_xy: Option<[f64; 2]> = None;
    let mut body_below_xy_drag = 0.0_f64;
    let mut tip_below_xy_drag = 0.0_f64;
    for (idx, &(_, q)) in waypoints.iter().enumerate() {
        let q5 = [q[0], q[1], q[2], q[3], q[4]];
        if !q5.iter().all(|v| v.is_finite()) {
            panic!("SO-101 {context} waypoint {idx} has non-finite joint angles");
        }
        let (_, pts) = forward_mat(&q5);
        for &(i, j) in &SO101_SELF_PAIRS {
            let d = seg_seg_dist3(pts[i], pts[i + 1], pts[j], pts[j + 1]);
            let clr = d - SO101_SELF_RADII[i] - SO101_SELF_RADII[j];
            if !clr.is_finite() || clr < 0.0 {
                panic!(
                    "SO-101 {context} waypoint {idx} self-collision between links {i} and {j} (clearance {:.1} mm)",
                    clr * 1000.0
                );
            }
        }
        let cur_body_zs = [
            pts[2][2] - SO101_BODY_RADIUS_M,
            pts[3][2] - SO101_BODY_RADIUS_M,
            pts[4][2] - SO101_BODY_RADIUS_M,
            pts[5][2] - SO101_BODY_RADIUS_M,
        ];
        let body_z = cur_body_zs.iter().copied().fold(f64::INFINITY, f64::min);
        let tip_z = pts[6][2];
        let cur_body_xy = [
            [pts[2][0], pts[2][1]],
            [pts[3][0], pts[3][1]],
            [pts[4][0], pts[4][1]],
            [pts[5][0], pts[5][1]],
        ];
        let cur_tip_xy = [pts[6][0], pts[6][1]];
        if !cur_body_zs.iter().all(|z| z.is_finite())
            || !tip_z.is_finite()
            || !cur_tip_xy[0].is_finite()
            || !cur_tip_xy[1].is_finite()
        {
            panic!("SO-101 {context} waypoint {idx} produced non-finite link heights");
        }
        if let Some(pzs) = prev_body_zs {
            for k in 0..4 {
                if cur_body_zs[k] < 0.0 && cur_body_zs[k] < pzs[k] - SO101_DESCENT_TOL_M {
                    panic!(
                        "SO-101 {context} waypoint {idx} dips arm link {} below worktop ({:.1} mm)",
                        k + 2,
                        cur_body_zs[k] * 1000.0
                    );
                }
            }
            if body_z < 0.0 {
                if let Some(pxy) = prev_body_xy {
                    let step_xy = (0..4)
                        .map(|k| (cur_body_xy[k][0] - pxy[k][0]).hypot(cur_body_xy[k][1] - pxy[k][1]))
                        .fold(0.0_f64, f64::max);
                    body_below_xy_drag += step_xy;
                    if body_below_xy_drag > SO101_MAX_BODY_BELOW_DRAG_M {
                        panic!(
                            "SO-101 {context} waypoint {idx} drags arm body horizontally below worktop ({:.1} mm > {:.1} mm)",
                            body_below_xy_drag * 1000.0,
                            SO101_MAX_BODY_BELOW_DRAG_M * 1000.0
                        );
                    }
                }
            }
        }
        if let Some(pt) = prev_tip_z {
            if tip_z < tip_floor_z {
                if tip_z < pt - SO101_DESCENT_TOL_M {
                    panic!(
                        "SO-101 {context} waypoint {idx} descends tip below worktop/min_z floor ({:.1} mm < {:.1} mm)",
                        tip_z * 1000.0,
                        tip_floor_z * 1000.0
                    );
                }
                if let Some(ptxy) = prev_tip_xy {
                    tip_below_xy_drag += (cur_tip_xy[0] - ptxy[0]).hypot(cur_tip_xy[1] - ptxy[1]);
                    if tip_below_xy_drag > SO101_MAX_TIP_BELOW_DRAG_M {
                        panic!(
                            "SO-101 {context} waypoint {idx} drags tip horizontally below worktop/min_z floor ({:.1} mm > {:.1} mm)",
                            tip_below_xy_drag * 1000.0,
                            SO101_MAX_TIP_BELOW_DRAG_M * 1000.0
                        );
                    }
                }
            }
        }
        prev_body_zs = Some(cur_body_zs);
        prev_tip_z = Some(tip_z);
        prev_body_xy = Some(cur_body_xy);
        prev_tip_xy = Some(cur_tip_xy);
    }
    if let Some(end_zs) = prev_body_zs {
        let end_body = end_zs.iter().copied().fold(f64::INFINITY, f64::min);
        if end_body < -SO101_DESCENT_TOL_M {
            panic!(
                "SO-101 {context} ends with arm body below worktop ({:.1} mm)",
                end_body * 1000.0
            );
        }
    }
    if require_exit_floor {
        if let Some(end_tip) = prev_tip_z {
            if end_tip < tip_floor_z - SO101_DESCENT_TOL_M {
                panic!(
                    "SO-101 {context} ends with tip below worktop/min_z floor ({:.1} mm < {:.1} mm)",
                    end_tip * 1000.0,
                    tip_floor_z * 1000.0
                );
            }
        }
    }
}

fn validate_start_q6(start_q: &[f64]) -> ([f64; 6], [[f64; 2]; 6]) {
    let q_cur = match start_q.len() {
        5 => [start_q[0], start_q[1], start_q[2], start_q[3], start_q[4], GRIPPER_OPEN],
        6 => [start_q[0], start_q[1], start_q[2], start_q[3], start_q[4], start_q[5]],
        n => panic!("SO-101 start pose must have 5 or 6 angles, got {n}"),
    };
    if !q_cur.iter().all(|v| v.is_finite()) {
        panic!("SO-101 start pose contains non-finite joint angles");
    }
    let mut limits = [
        JOINTS[0].2,
        JOINTS[1].2,
        JOINTS[2].2,
        JOINTS[3].2,
        JOINTS[4].2,
        [GRIPPER_LOWER, GRIPPER_UPPER],
    ];
    for j in 0..6 {
        let lo = limits[j][0];
        let hi = limits[j][1];
        let margin = if j == 5 { START_GRIPPER_MARGIN_RAD } else { START_PARK_SAG_MAX_RAD };
        let val = q_cur[j];
        if val < lo - margin || val > hi + margin {
            panic!(
                "SO-101 start pose motor {} ({val:.4} rad) outside [{lo:.3}, {hi:.3}] by more than {margin:.2} rad",
                j + 1
            );
        }
        if val < lo {
            limits[j][0] = val;
        } else if val > hi {
            limits[j][1] = val;
        }
    }
    (q_cur, limits)
}

fn append_return_home(
    waypoints: &mut Vec<(f64, [f64; 6])>,
    q_cur: [f64; 6],
    q_target: [f64; 6],
    move_s: f64,
    gripper_s: f64,
    hz: usize,
) -> [f64; 6] {
    let mut q_goal = q_target;
    for j in 0..5 {
        q_goal[j] = q_goal[j].clamp(JOINTS[j].2[0], JOINTS[j].2[1]);
    }
    q_goal[5] = q_goal[5].clamp(GRIPPER_LOWER, GRIPPER_UPPER);

    let mut q_now = q_cur;
    let arm_delta = (0..5).map(|j| (q_goal[j] - q_now[j]).abs()).fold(0.0_f64, f64::max);
    if arm_delta > 1e-3 {
        if q_now[1] > -1.0 && arm_delta > 0.35 {
            let q_lift = [
                q_now[0].clamp(JOINTS[0].2[0], JOINTS[0].2[1]),
                RETURN_LIFT_Q4[0],
                RETURN_LIFT_Q4[1],
                RETURN_LIFT_Q4[2],
                RETURN_LIFT_Q4[3],
                q_now[5],
            ];
            let lift_delta = (0..5).map(|j| (q_lift[j] - q_now[j]).abs()).fold(0.0_f64, f64::max);
            if lift_delta > 1e-3 {
                let lift_s = (0.6_f64).max(move_s * 0.7).max(lift_delta / MAX_ARM_MEAN_VEL_RAD_S);
                append_segment(waypoints, q_now, q_lift, lift_s, hz);
                q_now = q_lift;
            }
        }
        let q_arm = [q_goal[0], q_goal[1], q_goal[2], q_goal[3], q_goal[4], q_now[5]];
        let fold_delta = (0..5).map(|j| (q_arm[j] - q_now[j]).abs()).fold(0.0_f64, f64::max);
        if fold_delta > 1e-3 {
            let ret_s = move_s.max(fold_delta / MAX_ARM_MEAN_VEL_RAD_S);
            append_segment(waypoints, q_now, q_arm, ret_s, hz);
            q_now = q_arm;
        }
    }
    let grip_delta = (q_goal[5] - q_now[5]).abs();
    if grip_delta > 1e-3 {
        let g_dur = (0.5_f64).max(gripper_s * (grip_delta / 1.5));
        append_segment(waypoints, q_now, q_goal, g_dur, hz);
        q_now = q_goal;
    }
    q_now
}

fn prepend_dwell(waypoints: &mut Vec<(f64, [f64; 6])>, hold_windows: &mut Vec<Value>, delay_s: f64, hz: usize) {
    if !delay_s.is_finite() || !(0.0..=120.0).contains(&delay_s) {
        panic!("start_delay_s must be finite in [0, 120] (got {delay_s})");
    }
    if delay_s <= 1e-6 || waypoints.is_empty() {
        return;
    }
    let steps = ((delay_s * hz.max(1) as f64).round() as usize).max(1);
    let q0 = waypoints[0].1;
    let mut prefix = Vec::with_capacity(steps + waypoints.len());
    for k in 0..steps {
        prefix.push((round_n((k as f64 / steps as f64) * delay_s, 6), q0));
    }
    for (t, q) in waypoints.iter() {
        prefix.push((round_n(t + delay_s, 6), *q));
    }
    *waypoints = prefix;
    for hw in hold_windows.iter_mut() {
        if let Some(ts) = hw.get("t_start").and_then(|v| v.as_f64()) {
            hw["t_start"] = json!(round_n(ts + delay_s, 6));
        }
        if let Some(te) = hw.get("t_end").and_then(|v| v.as_f64()) {
            hw["t_end"] = json!(round_n(te + delay_s, 6));
        }
    }
}

fn opt_f64(obj: &serde_json::Map<String, Value>, key: &str, default: f64) -> f64 {
    match obj.get(key) {
        None | Some(Value::Null) => default,
        Some(v) if v.is_boolean() => panic!("option '{key}' must be a finite number"),
        Some(v) => {
            let f = v.as_f64().unwrap_or_else(|| panic!("option '{key}' must be a finite number"));
            if !f.is_finite() {
                panic!("option '{key}' must be finite");
            }
            f
        }
    }
}

fn opt_q6(val: Option<&Value>) -> Option<[f64; 6]> {
    let v = val?;
    if v.is_null() {
        return None;
    }
    let arr = v.as_array().unwrap_or_else(|| panic!("home_q must be an array of 5 or 6 finite angles"));
    let mut q = [0.0; 6];
    match arr.len() {
        5 => {
            for i in 0..5 {
                q[i] = arr[i].as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("home_q must be finite"));
            }
            q[5] = HOME_Q6[5];
        }
        6 => {
            for i in 0..6 {
                q[i] = arr[i].as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("home_q must be finite"));
            }
        }
        n => panic!("SO-101 home pose must have 5 or 6 finite angles, got {n}"),
    }
    Some(q)
}

fn parse_base_pose_opt(opts: &serde_json::Map<String, Value>) -> Option<[f64; 6]> {
    let arr = opts.get("base_pose")?.as_array()?;
    if arr.len() != 6 {
        panic!("base_pose must have 6 finite floats");
    }
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = arr[i].as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("base_pose must be finite"));
    }
    Some(out)
}

pub fn plan_so101_home_json(start_q: &[f64], options: &Value) -> Value {
    let empty = serde_json::Map::new();
    let opts = options.as_object().unwrap_or(&empty);
    let hz_raw = opt_f64(opts, "hz", 50.0);
    if !(5.0..=200.0).contains(&hz_raw) {
        panic!("SO-101 hz ({hz_raw}) must be finite in [5, 200]");
    }
    let hz = hz_raw.round() as usize;
    let move_s = opt_f64(opts, "move_s", 1.5);
    if !(0.2..=60.0).contains(&move_s) {
        panic!("SO-101 move_s ({move_s}) must be finite in [0.2, 60.0] s");
    }
    let gripper_s = opt_f64(opts, "gripper_s", GRIPPER_STROKE_S);
    if !(0.2..=15.0).contains(&gripper_s) {
        panic!("SO-101 gripper_s ({gripper_s}) must be finite in [0.2, 15.0] s");
    }
    let start_delay_s = opt_f64(opts, "start_delay_s", 0.0);
    let q_home = validate_home_q6(
        opt_q6(opts.get("home_q").or_else(|| opts.get("return_home_q"))).unwrap_or(HOME_Q6),
        "home pose",
    );
    let (q_start, limits) = validate_start_q6(start_q);
    let mut waypoints = vec![(0.0_f64, q_start.map(|v| round_n(v, 6)))];
    let q_end = append_return_home(&mut waypoints, q_start, q_home, move_s, gripper_s, hz);
    if waypoints.len() < 2 {
        append_segment(&mut waypoints, q_end, q_end, 0.2, hz);
    }
    let (t_start, _) = forward_mat(&[q_start[0], q_start[1], q_start[2], q_start[3], q_start[4]]);
    let (t_end, _) = forward_mat(&[q_end[0], q_end[1], q_end[2], q_end[3], q_end[4]]);
    let home_tip_floor = (t_end[(2, 3)].min(0.01) - 0.003).max(SO101_HOME_MIN_TIP_Z_M);
    check_so101_waypoints_safe(&waypoints, home_tip_floor, true, "return-home");
    let mut hold_windows: Vec<Value> = Vec::new();
    if start_delay_s > 0.0 {
        prepend_dwell(&mut waypoints, &mut hold_windows, start_delay_s, hz);
    }
    let start_tcp = [round_n(t_start[(0, 3)], 5), round_n(t_start[(1, 3)], 5), round_n(t_start[(2, 3)], 5)];
    let end_tcp = [round_n(t_end[(0, 3)], 5), round_n(t_end[(1, 3)], 5), round_n(t_end[(2, 3)], 5)];
    let duration_s = round_n(waypoints.last().map(|w| w.0).unwrap_or(0.0), 4);
    let arm_id = opts.get("arm_id").and_then(|v| v.as_str()).unwrap_or("so101");

    let wps_json: Vec<Value> = waypoints.iter().map(|(t, q)| json!({"t": t, "q": q})).collect();
    let payload = json!({
        "format": "rebot-joint-trajectory",
        "arm_kind": "so101",
        "arm_id": arm_id,
        "ids": [1, 2, 3, 4, 5, 6],
        "control_hz": hz,
        "limits": limits,
        "start_tcp": start_tcp,
        "end_tcp": end_tcp,
        "worst_ik_residual_m": 0.0,
        "duration_s": duration_s,
        "hold_windows": hold_windows,
        "waypoints": wps_json,
    });
    let summary = json!({
        "arm": arm_id,
        "arm_kind": "so101",
        "home": true,
        "home_q": q_home.map(|v| round_n(v, 4)),
        "waypoints": waypoints.len(),
        "duration_s": duration_s,
        "worst_ik_m": 0.0,
        "start_tcp": start_tcp,
        "end_tcp": end_tcp,
    });
    json!({"payload": payload, "summary": summary})
}

pub fn plan_so101_json(start_q: &[f64], targets_val: &Value, options: &Value, gripper_mode: &str) -> Value {
    let targets = targets_val
        .as_array()
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| panic!("SO-101 plan requires at least one target"));
    let empty = serde_json::Map::new();
    let opts = options.as_object().unwrap_or(&empty);

    let hz_raw = opt_f64(opts, "hz", 50.0);
    if !(5.0..=200.0).contains(&hz_raw) {
        panic!("SO-101 hz ({hz_raw}) must be finite in [5, 200]");
    }
    let hz = hz_raw.round() as usize;
    let approach_m = opt_f64(opts, "approach", 0.04);
    if !(0.0..=0.30).contains(&approach_m) {
        panic!("SO-101 approach ({approach_m}) must be finite in [0.0, 0.30] m");
    }
    let move_s = opt_f64(opts, "move_s", 1.5);
    if !(0.2..=60.0).contains(&move_s) {
        panic!("SO-101 move_s ({move_s}) must be finite in [0.2, 60.0] s");
    }
    let hold_s = opt_f64(opts, "hold_s", 0.4);
    if !(0.0..=60.0).contains(&hold_s) {
        panic!("SO-101 hold_s ({hold_s}) must be finite in [0.0, 60.0] s");
    }
    let min_z = opt_f64(opts, "min_z", 0.01);
    if !(0.0..=0.50).contains(&min_z) {
        panic!("SO-101 min_z ({min_z}) must be finite in [0.0, 0.50] m");
    }
    let gripper_s = opt_f64(opts, "gripper_s", GRIPPER_STROKE_S);
    if !(0.2..=15.0).contains(&gripper_s) {
        panic!("SO-101 gripper_s ({gripper_s}) must be finite in [0.2, 15.0] s");
    }
    let start_delay_s = opt_f64(opts, "start_delay_s", 0.0);
    let pitch_down_deg = opt_f64(opts, "pitch_down_deg", 0.0);
    let no_return = opts.get("no_return").and_then(|v| v.as_bool()).unwrap_or(false);
    let return_home_q = opt_q6(opts.get("home_q").or_else(|| opts.get("return_home_q")));
    let approach_dir = opts.get("approach_dir").and_then(|v| v.as_str()).unwrap_or("auto");
    let wrist_roll_rad = match opts.get("wrist_roll_rad") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("wrist_roll_rad must be finite"))),
    };
    let frame = opts.get("frame").and_then(|v| v.as_str()).unwrap_or("arm").to_ascii_lowercase();
    let base_pose = parse_base_pose_opt(opts).unwrap_or([0.55, 0.0, 0.0, 0.0, 0.0, std::f64::consts::PI]);
    let arm_id = opts.get("arm_id").and_then(|v| v.as_str()).unwrap_or("so101");
    let g_mode = gripper_mode.trim().to_ascii_lowercase();

    let (q_start, limits) = validate_start_q6(start_q);
    let mut q_cur = q_start;
    let mut waypoints = vec![(0.0_f64, q_cur.map(|v| round_n(v, 6)))];
    let mut hold_windows: Vec<Value> = Vec::new();
    let mut worst_ik_m = 0.0_f64;

    let grip_dur = |cur_g: f64, target_g: f64| -> f64 {
        (0.5_f64).max(gripper_s * ((target_g - cur_g).abs() / 1.5))
    };

    // Open jaws at start pose if first gripper action is grasp or twist.
    let first_grip_action = targets
        .iter()
        .filter_map(|t| t.get("action").and_then(|a| a.as_str()).map(|s| s.trim().to_ascii_lowercase()))
        .find(|a| matches!(a.as_str(), "grasp" | "twist" | "release"))
        .unwrap_or_default();
    if matches!(first_grip_action.as_str(), "grasp" | "twist") && (q_cur[5] - GRIPPER_OPEN).abs() > 1e-3 {
        let mut q_open = q_cur;
        q_open[5] = GRIPPER_OPEN;
        append_segment(&mut waypoints, q_cur, q_open, grip_dur(q_cur[5], GRIPPER_OPEN), hz);
        q_cur = q_open;
    }

    let mut last_tip = [0.0; 3];
    for (idx0, tgt_val) in targets.iter().enumerate() {
        let idx = idx0 + 1;
        let tgt = tgt_val.as_object().unwrap_or_else(|| panic!("SO-101 target {idx} must be an object"));
        let raw_tip = tgt
            .get("tip")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 3)
            .unwrap_or_else(|| panic!("SO-101 target {idx} missing tip [x, y, z]"));
        let mut tip = [
            raw_tip[0].as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("target {idx} tip non-finite")),
            raw_tip[1].as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("target {idx} tip non-finite")),
            raw_tip[2].as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("target {idx} tip non-finite")),
        ];
        if frame == "world" {
            let loc = transform_world_to_arm(tip, base_pose);
            tip = [round_n(loc[0], 6), round_n(loc[1], 6), round_n(loc[2], 6)];
        }
        last_tip = tip;
        if tip[2] < min_z - 1e-4 {
            panic!("SO-101 target {idx} z={:.3} m is below min_z={min_z:.3} m", tip[2]);
        }

        let action = tgt.get("action").and_then(|v| v.as_str()).unwrap_or("").trim().to_ascii_lowercase();
        let tgt_dir = tgt.get("approach_dir").and_then(|v| v.as_str()).unwrap_or(approach_dir).trim().to_ascii_lowercase();
        let tgt_roll = match tgt.get("wrist_roll_rad") {
            None | Some(Value::Null) => wrist_roll_rad,
            Some(v) => Some(v.as_f64().filter(|x| x.is_finite()).unwrap_or_else(|| panic!("wrist_roll_rad non-finite"))),
        };
        let tgt_approach_m = opt_f64(tgt, "approach_m", approach_m);
        if !(0.0..=0.30).contains(&tgt_approach_m) {
            panic!("SO-101 target {idx} approach_m ({tgt_approach_m}) must be finite in [0.0, 0.30] m");
        }
        let tgt_hold_s = opt_f64(tgt, "hold_s", hold_s);
        if !(0.0..=60.0).contains(&tgt_hold_s) {
            panic!("SO-101 target {idx} hold_s ({tgt_hold_s}) must be finite in [0.0, 60.0] s");
        }
        let tgt_pitch = opt_f64(tgt, "pitch_down_deg", pitch_down_deg);

        if matches!(action.as_str(), "grasp" | "twist") && (q_cur[5] - GRIPPER_OPEN).abs() > 1e-3 {
            let mut q_open = q_cur;
            q_open[5] = GRIPPER_OPEN;
            append_segment(&mut waypoints, q_cur, q_open, grip_dur(q_cur[5], GRIPPER_OPEN), hz);
            q_cur = q_open;
        }

        if tgt_approach_m > 0.0 && action != "slide_to" {
            let pre = if matches!(tgt_dir.as_str(), "horizontal" | "side") {
                let r_xy = tip[0].hypot(tip[1]);
                if r_xy > 1e-4 {
                    [tip[0] - (tip[0] / r_xy) * tgt_approach_m, tip[1] - (tip[1] / r_xy) * tgt_approach_m, tip[2]]
                } else {
                    [tip[0], tip[1], tip[2] + tgt_approach_m]
                }
            } else {
                [tip[0], tip[1], tip[2] + tgt_approach_m]
            };
            if pre[2] < min_z - 1e-4 {
                panic!("SO-101 pre-approach for marker {idx} z={:.3} m is below min_z={min_z:.3} m", pre[2]);
            }
            let (q_above, err_a, ok_a) = solve_ik(
                pre,
                Some([q_cur[0], q_cur[1], q_cur[2], q_cur[3], q_cur[4]]),
                &tgt_dir,
                tgt_roll,
                tgt_pitch,
            );
            if !ok_a {
                panic!(
                    "SO-101 pre-approach IK failed for marker {idx} at {pre:?} (approach_dir={tgt_dir}, residual {:.1} mm)",
                    err_a * 1000.0
                );
            }
            let q_next = [q_above[0], q_above[1], q_above[2], q_above[3], q_above[4], q_cur[5]];
            let d_arm = (0..5).map(|j| (q_next[j] - q_cur[j]).abs()).fold(0.0_f64, f64::max);
            let seg_s = (0.5_f64).max(d_arm / MAX_ARM_MEAN_VEL_RAD_S).max(move_s * 0.6);
            append_segment(&mut waypoints, q_cur, q_next, seg_s, hz);
            q_cur = q_next;
            worst_ik_m = worst_ik_m.max(err_a);
        }

        let (q_goal, err_m, ok) = solve_ik(
            tip,
            Some([q_cur[0], q_cur[1], q_cur[2], q_cur[3], q_cur[4]]),
            &tgt_dir,
            tgt_roll,
            tgt_pitch,
        );
        if !ok {
            panic!("SO-101 IK failed for marker {idx} at {tip:?} (approach_dir={tgt_dir}, residual {:.1} mm)", err_m * 1000.0);
        }
        worst_ik_m = worst_ik_m.max(err_m);

        if action == "twist" {
            let twist_deg = opt_f64(tgt, "twist_deg", 360.0);
            let step_deg = opt_f64(tgt, "twist_step_deg", 150.0);
            let lift_mm = opt_f64(tgt, "twist_lift_mm", 0.0);
            let release = tgt.get("twist_release").and_then(|v| v.as_bool()).unwrap_or(true);
            if !(5.0..=1440.0).contains(&twist_deg.abs()) {
                panic!("SO-101 marker {idx}: |twist_deg| must be in [5, 1440]");
            }
            if !(15.0..=240.0).contains(&step_deg) {
                panic!("SO-101 marker {idx}: twist_step_deg must be in [15, 240]");
            }
            if !(-20.0..=40.0).contains(&lift_mm) {
                panic!("SO-101 marker {idx}: twist_lift_mm must be in [-20, 40]");
            }
            let n_turns = ((twist_deg.abs() / step_deg).ceil() as usize).max(1);
            let step_rad = twist_deg.to_radians() / n_turns as f64;
            let j5_lo = JOINTS[4].2[0] + 0.05;
            let j5_hi = JOINTS[4].2[1] - 0.05;
            let j5_start = (-0.5 * step_rad).clamp(j5_lo, j5_hi);
            let j5_end = (0.5 * step_rad).clamp(j5_lo, j5_hi);
            let q_next = [q_goal[0], q_goal[1], q_goal[2], q_goal[3], j5_start, q_cur[5]];
            let shifted_z0 = forward_mat(&[q_next[0], q_next[1], q_next[2], q_next[3], q_next[4]]).0[(2, 3)];
            if !shifted_z0.is_finite() || shifted_z0 < min_z - 0.002 {
                panic!("SO-101 marker {idx} pre-wound twist tip z={shifted_z0:.3} m below min_z={min_z:.3} m");
            }
            let d_arm = (0..5).map(|j| (q_next[j] - q_cur[j]).abs()).fold(0.0_f64, f64::max);
            let seg_s = (0.5_f64).max(d_arm / MAX_ARM_MEAN_VEL_RAD_S).max(move_s * 0.5);
            append_segment(&mut waypoints, q_cur, q_next, seg_s, hz);
            q_cur = q_next;
            let t_in = waypoints.last().unwrap().0;
            let lift_m = lift_mm * 0.001;
            for k in 0..n_turns {
                let mut q_close = q_cur;
                q_close[5] = GRIPPER_CLOSED;
                append_segment(&mut waypoints, q_cur, q_close, grip_dur(q_cur[5], GRIPPER_CLOSED), hz);
                q_cur = q_close;
                append_segment(&mut waypoints, q_cur, q_cur, 0.35, hz);
                let q_tw = if lift_m.abs() < 1e-6 {
                    let mut qt = q_cur;
                    qt[4] = j5_end;
                    qt
                } else {
                    let z_k1 = tip[2] + lift_m * ((k + 1) as f64 / n_turns as f64);
                    if z_k1 < min_z - 1e-4 {
                        panic!("SO-101 marker {idx} twist z={z_k1:.3} m below min_z={min_z:.3} m");
                    }
                    let (q_k, err_k, ok_k) = solve_ik(
                        [tip[0], tip[1], z_k1],
                        Some([q_cur[0], q_cur[1], q_cur[2], q_cur[3], q_cur[4]]),
                        &tgt_dir,
                        tgt_roll,
                        tgt_pitch,
                    );
                    if !ok_k {
                        panic!("SO-101 IK failed on twist turn {}/{n_turns}", k + 1);
                    }
                    worst_ik_m = worst_ik_m.max(err_k);
                    [q_k[0], q_k[1], q_k[2], q_k[3], j5_end, q_cur[5]]
                };
                let shifted_zk = forward_mat(&[q_tw[0], q_tw[1], q_tw[2], q_tw[3], q_tw[4]]).0[(2, 3)];
                if !shifted_zk.is_finite() || shifted_zk < min_z - 0.002 {
                    panic!(
                        "SO-101 marker {idx} twist turn {}/{n_turns} shifted tip z={shifted_zk:.3} m below min_z={min_z:.3} m",
                        k + 1
                    );
                }
                let d_arm4 = (0..4).map(|j| (q_tw[j] - q_cur[j]).abs()).fold(0.0_f64, f64::max);
                let d_j5 = (q_tw[4] - q_cur[4]).abs();
                let tw_s = (0.8_f64)
                    .max(d_arm4 / MAX_ARM_MEAN_VEL_RAD_S)
                    .max(d_j5 / 1.0);
                append_segment(&mut waypoints, q_cur, q_tw, tw_s, hz);
                q_cur = q_tw;
                append_segment(&mut waypoints, q_cur, q_cur, 0.25, hz);
                if k + 1 < n_turns {
                    let mut q_rel = q_cur;
                    q_rel[5] = GRIPPER_OPEN;
                    append_segment(&mut waypoints, q_cur, q_rel, grip_dur(q_cur[5], GRIPPER_OPEN), hz);
                    q_cur = q_rel;
                    let mut q_rew = q_cur;
                    q_rew[4] = j5_start;
                    let rew_s = (0.6_f64).max((q_rew[4] - q_cur[4]).abs() / 1.5);
                    append_segment(&mut waypoints, q_cur, q_rew, rew_s, hz);
                    q_cur = q_rew;
                } else if release {
                    let mut q_rel = q_cur;
                    q_rel[5] = GRIPPER_OPEN;
                    append_segment(&mut waypoints, q_cur, q_rel, grip_dur(q_cur[5], GRIPPER_OPEN), hz);
                    q_cur = q_rel;
                }
            }
            hold_windows.push(json!({"marker": idx, "t_start": t_in, "t_end": waypoints.last().unwrap().0}));
            continue;
        }

        let q_next = [q_goal[0], q_goal[1], q_goal[2], q_goal[3], q_goal[4], q_cur[5]];
        let d_arm = (0..5).map(|j| (q_next[j] - q_cur[j]).abs()).fold(0.0_f64, f64::max);
        let seg_s = (0.5_f64).max(d_arm / MAX_ARM_MEAN_VEL_RAD_S).max(move_s * 0.5);
        append_segment(&mut waypoints, q_cur, q_next, seg_s, hz);
        q_cur = q_next;

        let want_grip: Option<f64> = match action.as_str() {
            "grasp" => Some(GRIPPER_CLOSED),
            "release" => Some(GRIPPER_OPEN),
            "keep" | "hover" | "slide_to" => None,
            _ => match g_mode.as_str() {
                "alternate" => Some(if idx % 2 == 1 { GRIPPER_CLOSED } else { GRIPPER_OPEN }),
                "close" => Some(GRIPPER_CLOSED),
                "open" => Some(GRIPPER_OPEN),
                _ => None,
            },
        };
        if let Some(wg) = want_grip {
            let mut q_grip = q_cur;
            q_grip[5] = wg;
            append_segment(&mut waypoints, q_cur, q_grip, grip_dur(q_cur[5], wg), hz);
            q_cur = q_grip;
        }
        if tgt_hold_s > 0.0 {
            let t_in = waypoints.last().unwrap().0;
            append_segment(&mut waypoints, q_cur, q_cur, tgt_hold_s, hz);
            hold_windows.push(json!({"marker": idx, "t_start": t_in, "t_end": waypoints.last().unwrap().0}));
        }
    }

    let work_end_len = waypoints.len();
    check_so101_waypoints_safe(&waypoints[..work_end_len], min_z - 0.002, true, "working");

    if !no_return {
        let q_ret = match return_home_q {
            Some(custom) => validate_home_q6(custom, "return_home_q"),
            None => q_start,
        };
        let ret_start_idx = waypoints.len().saturating_sub(1);
        q_cur = append_return_home(&mut waypoints, q_cur, q_ret, move_s, gripper_s, hz);
        let z_ret_start = forward_mat(&[
            waypoints[ret_start_idx].1[0],
            waypoints[ret_start_idx].1[1],
            waypoints[ret_start_idx].1[2],
            waypoints[ret_start_idx].1[3],
            waypoints[ret_start_idx].1[4],
        ])
        .0[(2, 3)];
        let z_ret_end = forward_mat(&[q_cur[0], q_cur[1], q_cur[2], q_cur[3], q_cur[4]]).0[(2, 3)];
        let ret_floor = (min_z.min(z_ret_start).min(z_ret_end) - 0.003).max(SO101_HOME_MIN_TIP_Z_M);
        check_so101_waypoints_safe(
            &waypoints[ret_start_idx..],
            ret_floor,
            return_home_q.is_some(),
            "return",
        );
    }
    if start_delay_s > 0.0 {
        prepend_dwell(&mut waypoints, &mut hold_windows, start_delay_s, hz);
    }

    let (t_start, _) = forward_mat(&[q_start[0], q_start[1], q_start[2], q_start[3], q_start[4]]);
    let (t_end, _) = forward_mat(&[q_cur[0], q_cur[1], q_cur[2], q_cur[3], q_cur[4]]);
    let start_tcp = [round_n(t_start[(0, 3)], 5), round_n(t_start[(1, 3)], 5), round_n(t_start[(2, 3)], 5)];
    let end_tcp = [round_n(t_end[(0, 3)], 5), round_n(t_end[(1, 3)], 5), round_n(t_end[(2, 3)], 5)];
    let duration_s = round_n(waypoints.last().map(|w| w.0).unwrap_or(0.0), 4);
    let wps_json: Vec<Value> = waypoints.iter().map(|(t, q)| json!({"t": t, "q": q})).collect();

    let payload = json!({
        "format": "rebot-joint-trajectory",
        "arm_kind": "so101",
        "arm_id": arm_id,
        "ids": [1, 2, 3, 4, 5, 6],
        "control_hz": hz,
        "limits": limits,
        "start_tcp": start_tcp,
        "end_tcp": end_tcp,
        "worst_ik_residual_m": round_n(worst_ik_m, 6),
        "duration_s": duration_s,
        "hold_windows": hold_windows,
        "waypoints": wps_json,
    });
    let summary = json!({
        "arm": arm_id,
        "arm_kind": "so101",
        "target": last_tip,
        "waypoints": waypoints.len(),
        "duration_s": duration_s,
        "worst_ik_m": round_n(worst_ik_m, 6),
        "start_tcp": start_tcp,
        "end_tcp": end_tcp,
    });
    json!({"payload": payload, "summary": summary})
}
