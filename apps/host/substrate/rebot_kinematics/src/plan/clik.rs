//! `PlanCtx`, damped-LS CLIK IK solver & `Planner` trajectory state machine.

use nalgebra::{DMatrix, Isometry3, Matrix6, Translation3, UnitQuaternion, Vector6};

use crate::config::Config;
use crate::model::ArmModel;

use super::traj::{
    chain_path, chain_series, chain_travel, ease_fraction, gripper_seconds, max_diff,
    seconds_for_travel, Wp,
};
use super::{
    pitch_deltas, roty, validate_duration, validate_hz, work_orientation, M3, MAX_WAYPOINTS, V3,
};

// ── PlanCtx + CLIK IK solver ─────────────────────────────────────────────── //

pub(super) struct PlanCtx {
    pub(super) arm: ArmModel,
    pub(super) cfg: Config,
}

impl PlanCtx {
    pub(super) fn new(urdf: &str, cfg: Config) -> Self {
        PlanCtx {
            arm: ArmModel::new(urdf),
            cfg,
        }
    }

    pub(super) fn pose(&self, q6: &[f64]) -> Isometry3<f64> {
        self.arm.fk_pose(q6)
    }

    pub(super) fn gravity(&self, q6: &[f64]) -> [f64; 6] {
        self.arm.gravity(q6, &self.cfg)
    }

    pub(super) fn gravity_urdf(&self, q6: &[f64]) -> [f64; 6] {
        self.arm.gravity_urdf(q6, self.cfg.gravity)
    }

    pub(super) fn jacobian(&self, q6: &[f64], ee: &Isometry3<f64>) -> Matrix6<f64> {
        self.arm.jacobian(q6, ee)
    }

    pub(super) fn path_safe(&self, a: &[f64], b: &[f64]) -> bool {
        self.arm.path_safe(a, b, 40, &self.cfg)
    }

    pub(super) fn samples_safe(&self, samples: &[[f64; 6]]) -> bool {
        self.arm.samples_safe(samples, &self.cfg)
    }
}

pub(super) fn se3_error(cur: &Isometry3<f64>, target: &Isometry3<f64>) -> (f64, Vector6<f64>) {
    let rel = cur.inverse() * target;
    let omega = rel.rotation.scaled_axis();
    let t = rel.translation.vector;
    let theta = omega.norm();
    let v = if theta < 1e-12 {
        t
    } else {
        let u = omega / theta;
        let ux = M3::new(0.0, -u.z, u.y, u.z, 0.0, -u.x, -u.y, u.x, 0.0);
        let half = theta / 2.0;
        let c = 1.0 - half * (half.cos() / half.sin());
        let v_inv = M3::identity() - half * ux + c * (ux * ux);
        v_inv * t
    };
    let mut err = Vector6::zeros();
    for r in 0..3 {
        err[r] = v[r];
        err[r + 3] = omega[r];
    }
    (err.norm(), err)
}

pub(super) struct IkResult {
    q: [f64; 6],
    success: bool,
}

pub(super) fn solve_ik(
    ctx: &PlanCtx,
    target: &Isometry3<f64>,
    q_init: &[f64],
    max_iter: usize,
    tolerance: f64,
    damping: f64,
    step_size: f64,
) -> IkResult {
    let mut q = [0.0; 6];
    q.copy_from_slice(&q_init[..6]);
    let (mut prev_err, mut err) = se3_error(&ctx.pose(&q), target);
    if prev_err < tolerance {
        return IkResult { q, success: true };
    }
    for _ in 0..max_iter {
        let ee = ctx.pose(&q);
        let j = ctx.jacobian(&q, &ee);
        let lam = damping * (prev_err * 10.0).max(1.0);
        let dq = damped_step_active_limits(&q, &j, &err, lam, step_size, &ctx.cfg);
        if dq.norm() < 1e-12 {
            return IkResult { q, success: false };
        }
        let mut alpha = 1.0;
        let mut advanced = false;
        for _ in 0..8 {
            let mut q_new = [0.0; 6];
            for i in 0..6 {
                q_new[i] =
                    (q[i] + alpha * dq[i]).clamp(ctx.cfg.limits[i][0], ctx.cfg.limits[i][1]);
            }
            let (new_err, err_new) = se3_error(&ctx.pose(&q_new), target);
            if new_err < prev_err {
                q = q_new;
                err = err_new;
                prev_err = new_err;
                advanced = true;
                if prev_err < tolerance {
                    return IkResult { q, success: true };
                }
                break;
            }
            alpha *= 0.5;
        }
        if !advanced {
            return IkResult { q, success: false };
        }
    }
    IkResult {
        q,
        success: prev_err < tolerance,
    }
}

pub(super) fn damped_step_active_limits(
    q: &[f64],
    j: &Matrix6<f64>,
    err: &Vector6<f64>,
    damping: f64,
    step_size: f64,
    cfg: &Config,
) -> Vector6<f64> {
    let mut free = [true; 6];
    let limit_eps = 1e-10;
    let mut dq = Vector6::zeros();
    for _ in 0..7 {
        let cols: Vec<usize> = (0..6).filter(|&i| free[i]).collect();
        if cols.is_empty() {
            return dq;
        }
        let mut j_free = DMatrix::<f64>::zeros(6, cols.len());
        for (c, &orig) in cols.iter().enumerate() {
            for r in 0..6 {
                j_free[(r, c)] = j[(r, orig)];
            }
        }
        let mut system = &j_free * j_free.transpose();
        for r in 0..6 {
            system[(r, r)] += damping;
        }
        let x = system
            .lu()
            .solve(err)
            .unwrap_or_else(|| panic!("IK linear solve failed"));
        let dq_free = step_size * (j_free.transpose() * x);
        dq = Vector6::zeros();
        for (c, &orig) in cols.iter().enumerate() {
            dq[orig] = dq_free[c];
        }
        let mut any = false;
        for i in 0..6 {
            let (lo, hi) = (cfg.limits[i][0], cfg.limits[i][1]);
            let at_lower = q[i] <= lo + limit_eps;
            let at_upper = q[i] >= hi - limit_eps;
            if ((at_lower && dq[i] < 0.0) || (at_upper && dq[i] > 0.0)) && free[i] {
                free[i] = false;
                any = true;
            }
        }
        if !any {
            return dq;
        }
    }
    dq
}

// ── Planner state machine ────────────────────────────────────────────────── //

pub(super) struct Planner<'a> {
    pub(super) ctx: &'a PlanCtx,
    pub(super) hz: f64,
    pub(super) period: f64,
    pub(super) t: f64,
    pub(super) waypoints: Vec<Wp>,
    pub(super) current_q6: [f64; 6],
    pub(super) current_gripper: f64,
    pub(super) worst_residual: f64,
    pub(super) worst_where: String,
    pub(super) ik_pos_tol: f64,
    pub(super) ik_angle_tol: f64,
}

impl<'a> Planner<'a> {
    pub(super) fn new(
        ctx: &'a PlanCtx,
        hz: f64,
        q_start: [f64; 6],
        gripper_start: f64,
        ik_pos_tol: f64,
        ik_angle_tol: f64,
    ) -> Self {
        let hz = validate_hz(hz);
        Planner {
            ctx,
            hz,
            period: 1.0 / hz,
            t: 0.0,
            waypoints: Vec::new(),
            current_q6: q_start,
            current_gripper: gripper_start,
            worst_residual: 0.0,
            worst_where: String::new(),
            ik_pos_tol,
            ik_angle_tol,
        }
    }

    pub(super) fn append(&mut self, q6: &[f64], gripper: f64) {
        if self.waypoints.len() >= MAX_WAYPOINTS {
            panic!("trajectory exceeds {MAX_WAYPOINTS} waypoints");
        }
        let tau = self.ctx.gravity(q6);
        let mut q = [0.0; 7];
        q[..6].copy_from_slice(q6);
        q[6] = gripper;
        let mut tau7 = [0.0; 7];
        tau7[..6].copy_from_slice(&tau);
        self.current_q6.copy_from_slice(q6);
        self.current_gripper = gripper;
        self.waypoints.push(Wp {
            t: self.t,
            q,
            tau: tau7,
        });
    }

    pub(super) fn last_q6(&self) -> [f64; 6] {
        self.current_q6
    }

    pub(super) fn try_ik_to(
        &mut self,
        place: &V3,
        rotation: &M3,
        seed: &[f64],
        label: &str,
    ) -> Result<[f64; 6], String> {
        let target = Isometry3::from_parts(
            Translation3::from(*place),
            UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(
                *rotation,
            )),
        );
        let res = solve_ik(self.ctx, &target, seed, 300, 1e-6, 1e-8, 1.0);
        let reached = self.ctx.pose(&res.q);
        let position_error = (reached.translation.vector - place).norm();
        let cosine =
            ((reached.rotation.to_rotation_matrix().matrix().transpose() * rotation).trace()
                - 1.0)
                / 2.0;
        let angle_error = cosine.clamp(-1.0, 1.0).acos().to_degrees();
        let accepted =
            res.success || (position_error <= self.ik_pos_tol && angle_error <= self.ik_angle_tol);
        if !accepted {
            return Err(format!(
                "IK failed at [{:.3} {:.3} {:.3}] m ({label}): no solution; reached {position_error:.4} m / {angle_error:.2} deg off. The target is probably out of reach from this pose: try a smaller --yaw, a larger --approach, or start from a pose closer to the workspace.",
                place.x, place.y, place.z
            ));
        }
        for j in 0..6 {
            if res.q[j] < self.ctx.cfg.limits[j][0] - self.ctx.cfg.limit_tol
                || res.q[j] > self.ctx.cfg.limits[j][1] + self.ctx.cfg.limit_tol
            {
                return Err(format!(
                    "IK returned joint {} = {:.3} rad at {label}, outside its limits [{:.3}, {:.3}]",
                    j + 1,
                    res.q[j],
                    self.ctx.cfg.limits[j][0],
                    self.ctx.cfg.limits[j][1]
                ));
            }
        }
        if position_error > self.worst_residual {
            self.worst_residual = position_error;
            self.worst_where = label.to_string();
        }
        Ok(res.q)
    }

    pub(super) fn try_ik_with_fallback(
        &mut self,
        place: &V3,
        rotation: &M3,
        seed: &[f64],
        fallback_seed: &[f64],
        label: &str,
    ) -> Result<[f64; 6], String> {
        match self.try_ik_to(place, rotation, seed, label) {
            Ok(q) => Ok(q),
            Err(first_err) => {
                if max_diff(seed, fallback_seed) <= 1e-12 {
                    return Err(first_err);
                }
                self.try_ik_to(place, rotation, fallback_seed, label)
            }
        }
    }

    /// Read-only IK + safety probe for refusal advice: does not perturb `worst_residual`.
    pub(super) fn probe_pose_safe(
        &mut self,
        place: &V3,
        stage_place: Option<&V3>,
        vertical_stage: bool,
        rotation: &M3,
        seed: &[f64],
        fallback_seed: &[f64],
    ) -> bool {
        let prev_worst = self.worst_residual;
        let prev_where = self.worst_where.clone();
        let ok = (|| -> bool {
            let Ok(tq) = self.try_ik_with_fallback(place, rotation, seed, fallback_seed, "advice") else {
                return false;
            };
            if !self.ctx.arm.pose_safe(&tq, &self.ctx.cfg) {
                return false;
            }
            if let Some(sp) = stage_place {
                let sseed: &[f64] = if vertical_stage { &tq } else { seed };
                let Ok(sq) = self.try_ik_with_fallback(sp, rotation, sseed, fallback_seed, "advice_stage") else {
                    return false;
                };
                if !self.ctx.arm.pose_safe(&sq, &self.ctx.cfg) {
                    return false;
                }
            }
            true
        })();
        self.worst_residual = prev_worst;
        self.worst_where = prev_where;
        ok
    }

    /// Compute a self-verified recovery suggestion when IK/pose safety fails at `tip_point`.
    ///
    /// Every suggested alternative (alternate tool axis, rounded yaw, or rounded
    /// tip coordinate) is re-solved through IK and `pose_safe` before being returned.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ik_refusal_advice(
        &mut self,
        tip_point: &V3,
        tip_offset_m: f64,
        r0: &M3,
        requested_axis: &str,
        requested_yaw: f64,
        approach: f64,
        min_z: f64,
        max_z: f64,
        max_reach: f64,
        seed: &[f64],
        fallback_seed: &[f64],
    ) -> Option<String> {
        let flange = *tip_point + V3::new(0.0, 0.0, tip_offset_m);
        let req_vertical = requested_axis == "x+";
        let stage_for = |tp: &V3, vertical: bool| -> Option<V3> {
            if approach <= 1e-6 {
                return None;
            }
            if vertical {
                if tp.z + approach > max_z {
                    return None;
                }
                Some(*tp + V3::new(0.0, 0.0, approach + tip_offset_m))
            } else {
                let r = (tp.x * tp.x + tp.y * tp.y).sqrt();
                if r <= approach {
                    return None;
                }
                let s = (r - approach) / r;
                Some(V3::new(tp.x * s, tp.y * s, tp.z + tip_offset_m))
            }
        };

        // 1. Alternate tool axis (horizontal z- <-> top-down x+).
        let alt_axis = if requested_axis == "x+" { "z-" } else { "x+" };
        let alt_vertical = alt_axis == "x+";
        let alt_yaw = tip_point.y.atan2(tip_point.x).to_degrees();
        let r_alt_nom = work_orientation(r0, alt_axis, alt_yaw);
        let alt_stage = stage_for(tip_point, alt_vertical);
        for &delta in pitch_deltas(alt_axis) {
            let r_try = if delta.abs() < 1e-9 {
                r_alt_nom
            } else {
                r_alt_nom * roty(delta)
            };
            if self.probe_pose_safe(&flange, alt_stage.as_ref(), alt_vertical, &r_try, seed, fallback_seed) {
                let desc = if alt_vertical { "vertical top-down" } else { "horizontal" };
                return Some(format!(
                    "Verified alternative: try tool_axis=\"{alt_axis}\" ({desc})."
                ));
            }
        }

        // 2. Nearest reachable yaw (keeping requested axis & exact tip point).
        let req_stage = stage_for(tip_point, req_vertical);
        let yaw_offsets = [
            15.0_f64, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0,
            90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0,
        ];
        for offset in yaw_offsets {
            let mut cand_yaw = requested_yaw + offset;
            while cand_yaw > 180.0 {
                cand_yaw -= 360.0;
            }
            while cand_yaw <= -180.0 {
                cand_yaw += 360.0;
            }
            let rounded_yaw = (cand_yaw * 10.0).round() / 10.0;
            let r_yaw = work_orientation(r0, requested_axis, rounded_yaw);
            if self.probe_pose_safe(&flange, req_stage.as_ref(), req_vertical, &r_yaw, seed, fallback_seed) {
                return Some(format!(
                    "Verified alternative: try yaw={rounded_yaw:.1} deg with tool_axis=\"{requested_axis}\"."
                ));
            }
        }

        // 3. Closest verified reachable tip (radial pull-in and/or vertical lift).
        let mut candidates: Vec<(f64, V3)> = Vec::new();
        for &r_scale in &[1.0_f64, 0.90, 0.80, 0.70, 0.60] {
            for &dz in &[0.0_f64, 0.03, 0.06, 0.10] {
                if (r_scale - 1.0).abs() < 1e-9 && dz.abs() < 1e-9 {
                    continue;
                }
                let rx = ((tip_point.x * r_scale) * 1000.0).round() / 1000.0;
                let ry = ((tip_point.y * r_scale) * 1000.0).round() / 1000.0;
                let rz = ((tip_point.z + dz) * 1000.0).round() / 1000.0;
                let rad = (rx * rx + ry * ry).sqrt();
                if rz < min_z || rz > max_z || rad > max_reach || rad < 0.08 {
                    continue;
                }
                let cand = V3::new(rx, ry, rz);
                let dist = (cand - *tip_point).norm();
                candidates.push((dist, cand));
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (dist, cand) in candidates {
            let cand_flange = cand + V3::new(0.0, 0.0, tip_offset_m);
            let cand_yaw = cand.y.atan2(cand.x).to_degrees();
            for axis in [requested_axis, alt_axis] {
                let vert = axis == "x+";
                let stg = stage_for(&cand, vert);
                let r_cand = work_orientation(r0, axis, cand_yaw);
                if self.probe_pose_safe(&cand_flange, stg.as_ref(), vert, &r_cand, seed, fallback_seed) {
                    return Some(format!(
                        "Closest verified reachable tip: [{:.3}, {:.3}, {:.3}] m ({:.0} mm away, tool_axis=\"{axis}\").",
                        cand.x, cand.y, cand.z, dist * 1000.0
                    ));
                }
            }
        }
        None
    }

    pub(super) fn joint_leg(&mut self, base: &[f64], delta: &[f64], seconds: f64, gripper: f64) -> [f64; 6] {
        let seconds = validate_duration(seconds, "leg seconds");
        let count = (seconds * self.hz).round_ties_even().max(1.0) as usize;
        for index in 1..=count {
            self.t += self.period;
            let fraction = ease_fraction(
                index as f64 / count as f64,
                count as f64 / self.hz,
                &self.ctx.cfg,
            );
            let mut q = [0.0; 6];
            for j in 0..6 {
                q[j] = base[j] + delta[j] * fraction;
            }
            self.append(&q, gripper);
        }
        self.last_q6()
    }

    pub(super) fn hold(&mut self, seconds: f64) {
        let seconds = validate_duration(seconds, "hold_s");
        let count = (seconds * self.hz).round_ties_even().max(1.0) as usize;
        if let Some(last) = self.waypoints.last().cloned() {
            for _ in 0..count {
                self.t += self.period;
                self.waypoints.push(Wp {
                    t: self.t,
                    q: last.q,
                    tau: last.tau,
                });
            }
        } else {
            let q6 = self.current_q6;
            let g = self.current_gripper;
            for _ in 0..count {
                self.t += self.period;
                self.append(&q6, g);
            }
        }
    }

    pub(super) fn hold_g(&mut self, seconds: f64, gripper: f64) {
        let seconds = validate_duration(seconds, "hold_s");
        let count = (seconds * self.hz).round_ties_even().max(1.0) as usize;
        let q6 = self.last_q6();
        for _ in 0..count {
            self.t += self.period;
            self.append(&q6, gripper);
        }
    }

    pub(super) fn gripper_leg(&mut self, target_angle: f64, seconds: f64) {
        let seconds = validate_duration(seconds, "gripper seconds");
        if self.waypoints.is_empty() {
            let q6 = self.current_q6;
            let g = self.current_gripper;
            self.append(&q6, g);
        }
        let current = self.current_gripper;
        let seconds = seconds.max(gripper_seconds(target_angle - current, &self.ctx.cfg));
        let count = (seconds * self.hz).round_ties_even().max(1.0) as usize;
        let last = self.waypoints.last().unwrap().clone();
        for index in 1..=count {
            self.t += self.period;
            let angle = current
                + (target_angle - current)
                    * ease_fraction(
                        index as f64 / count as f64,
                        count as f64 / self.hz,
                        &self.ctx.cfg,
                    );
            let mut q = last.q;
            q[6] = angle;
            self.current_gripper = angle;
            self.waypoints.push(Wp {
                t: self.t,
                q,
                tau: last.tau,
            });
        }
    }

    pub(super) fn chain_leg(&mut self, knots: &[[f64; 6]], into_marker: usize, gripper: f64) -> [f64; 6] {
        let mut unique: Vec<[f64; 6]> = vec![knots[0]];
        for knot in &knots[1..] {
            if max_diff(knot, unique.last().unwrap()) > 1e-6 {
                unique.push(*knot);
            }
        }
        if unique.len() < 2 {
            return self.last_q6();
        }
        // Split at interior corners where cruising through the fillet would
        // exceed the jerk budget (turn > ~31.8 deg / cos < 0.85, or tight
        // clamped radius < 0.04 rad with cos < 0.96, Issue #16 P1) so the arm
        // decelerates smoothly via C2 quintic S-ramps instead of spiking jerk.
        let mut sub_chains: Vec<Vec<[f64; 6]>> = Vec::new();
        let mut current: Vec<[f64; 6]> = vec![unique[0]];
        for idx_k in 1..unique.len() - 1 {
            let mut dot = 0.0_f64;
            let mut n_in2 = 0.0_f64;
            let mut n_out2 = 0.0_f64;
            for j in 0..6 {
                let vin = unique[idx_k][j] - unique[idx_k - 1][j];
                let vout = unique[idx_k + 1][j] - unique[idx_k][j];
                dot += vin * vout;
                n_in2 += vin * vin;
                n_out2 += vout * vout;
            }
            let n_in = n_in2.sqrt();
            let n_out = n_out2.sqrt();
            current.push(unique[idx_k]);
            if n_in > 1e-12 && n_out > 1e-12 {
                let cos_turn = dot / (n_in * n_out);
                let r_eff = self
                    .ctx
                    .cfg
                    .corner_radius_rad
                    .min(n_in / 2.0)
                    .min(n_out / 2.0);
                if cos_turn < 0.85 || (r_eff < 0.04 && cos_turn < 0.96) {
                    sub_chains.push(current);
                    current = vec![unique[idx_k]];
                }
            }
        }
        current.push(*unique.last().unwrap());
        sub_chains.push(current);

        for sub in &sub_chains {
            let (samples, arc) = chain_path(sub, self.ctx.cfg.corner_radius_rad, &self.ctx.cfg);
            if !self.ctx.samples_safe(&samples) {
                panic!(
                    "the via chain into marker {into_marker} dips within a link radius of the worktop or folds j4 into the j2 casing; raise the via points or move the arm clear"
                );
            }
            let seconds = seconds_for_travel(chain_travel(&samples), &self.ctx.cfg);
            for q in chain_series(&samples, &arc, seconds, self.hz, &self.ctx.cfg) {
                self.t += self.period;
                self.append(&q, gripper);
            }
        }
        self.last_q6()
    }
}
