//! rebot_plan — pure, memory-safe SQL planning & trajectory cores.
//!
//! Decomposed into cohesive submodules:
//! - `traj`         — trapezoid easing, via-chain fillets, payload assembly & validation
//! - `sag`          — gravity sag models, KP parsing, park taper & compensation
//! - `clik`         — `PlanCtx`, damped-LS CLIK IK solver & `Planner` state machine
//! - `sequence`     — `rebot_plan` (hover) & `rebot_plan_sequence` (multi-marker)
//! - `move_builder` — `/move` builders & `rebot_sag_rad`

mod clik;
mod move_builder;
mod sag;
mod sequence;
mod traj;

use nalgebra::{Matrix3, Vector3};
use serde_json::{json, Value};

use crate::config::{json_finite, Config};

pub(super) type V3 = Vector3<f64>;
pub(super) type M3 = Matrix3<f64>;

pub(super) const MIT_POSITION_LIMIT: f64 = 4.0 * std::f64::consts::PI;
pub(super) const MAX_VIAS: usize = 5;
pub(super) const MAX_WAYPOINTS: usize = 100_000;
pub(super) const KP_DEFAULT: &str = "50,2:150,3:150";

pub(super) fn json_v3(v: &Value, ctx: &str) -> V3 {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("{ctx}: expected [x, y, z]"));
    if a.len() != 3 {
        panic!("{ctx}: expected 3 coordinates, got {}", a.len());
    }
    V3::new(
        json_finite(&a[0], ctx),
        json_finite(&a[1], ctx),
        json_finite(&a[2], ctx),
    )
}

pub(super) fn arr3(v: &V3) -> Value {
    json!([v.x, v.y, v.z])
}

pub(super) fn validate_hz(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 || hz > 500.0 {
        panic!("control_hz must be finite in (0, 500], got {hz}");
    }
    hz
}

pub(super) fn validate_duration(seconds: f64, ctx: &str) -> f64 {
    if !seconds.is_finite() || seconds < 0.0 || seconds > 3600.0 {
        panic!("{ctx} must be finite in [0, 3600] s, got {seconds}");
    }
    seconds
}

// ── orientation helpers (ports of plan_to_target) ────────────────────────── //

pub(super) fn rotz(deg: f64) -> M3 {
    let (c, s) = (deg.to_radians().cos(), deg.to_radians().sin());
    M3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
}

pub(super) fn roty(deg: f64) -> M3 {
    let (c, s) = (deg.to_radians().cos(), deg.to_radians().sin());
    M3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
}

pub(super) fn rotx(deg: f64) -> M3 {
    let (c, s) = (deg.to_radians().cos(), deg.to_radians().sin());
    M3::new(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
}

/// Build the marker orientation at pitch delta `delta`. For top-down (`x+`),
/// tilt in the arm's radial vertical plane (`radial_yaw_deg`) FIRST and then
/// roll the wrist (`j6`) around `tool +X` by `-(yaw_deg - radial_yaw_deg)`.
/// At `delta = 0` this equals `work_orientation(r0, "x+", yaw_deg)`, while at
/// `delta != 0` (e.g. 80 deg pitch) it keeps `j5 ~ 0` and preserves full
/// reachability for any ±90 deg narrow-side jaw alignment.
pub(super) fn marker_orientation(
    r0: &M3,
    axis: &str,
    radial_yaw_deg: f64,
    yaw_deg: f64,
    delta: f64,
) -> M3 {
    if axis == "x+" {
        let r_radial = work_orientation(r0, axis, radial_yaw_deg);
        let r_tilted = if delta.abs() < 1e-9 {
            r_radial
        } else {
            r_radial * roty(delta)
        };
        let yaw_delta = yaw_deg - radial_yaw_deg;
        if yaw_delta.abs() < 1e-9 {
            r_tilted
        } else {
            r_tilted * rotx(-yaw_delta)
        }
    } else {
        let r_nom = work_orientation(r0, axis, yaw_deg);
        if delta.abs() < 1e-9 {
            r_nom
        } else {
            r_nom * roty(delta)
        }
    }
}

/// Automatic pitch-delta candidates (degrees around tool +y) tried in order:
/// nominal first (0 deg delta), then progressively wider pitch up to 30 deg
/// downward for horizontal (`z-`) or down to 60 deg for top-down (`x+`).
pub(super) fn pitch_deltas(axis: &str) -> &'static [f64] {
    match axis {
        "z-" => &[0.0, 10.0, 20.0, 30.0],
        "x+" => &[0.0, -10.0, -20.0, -30.0],
        _ => &[0.0],
    }
}

pub(super) fn nominal_pitch_deg(axis: &str) -> f64 {
    match axis {
        "x+" => 90.0,
        _ => 0.0,
    }
}

pub(super) fn rotation_between(a: &V3, b: &V3) -> M3 {
    let a = a.normalize();
    let b = b.normalize();
    let cross = a.cross(&b);
    let sine = cross.norm();
    let cosine = a.dot(&b).clamp(-1.0, 1.0);
    if sine < 1e-9 {
        if cosine > 0.0 {
            return M3::identity();
        }
        let helper = if a.x.abs() < 0.9 {
            V3::new(1.0, 0.0, 0.0)
        } else {
            V3::new(0.0, 1.0, 0.0)
        };
        let axis = a.cross(&helper).normalize();
        return 2.0 * axis * axis.transpose() - M3::identity();
    }
    let axis = cross / sine;
    let skew = M3::new(
        0.0, -axis.z, axis.y, axis.z, 0.0, -axis.x, -axis.y, axis.x, 0.0,
    );
    let angle = sine.atan2(cosine);
    M3::identity() + angle.sin() * skew + (1.0 - angle.cos()) * (skew * skew)
}

pub(super) fn tool_axis_vec(name: &str) -> Option<(usize, f64)> {
    match name {
        "x+" => Some((0, 1.0)),
        "x-" => Some((0, -1.0)),
        "y+" => Some((1, 1.0)),
        "y-" => Some((1, -1.0)),
        "z+" => Some((2, 1.0)),
        "z-" => Some((2, -1.0)),
        _ => None,
    }
}

pub(super) fn work_orientation(r0: &M3, tool_axis: &str, yaw_deg: f64) -> M3 {
    if tool_axis == "current" {
        return *r0;
    }
    let (index, sign) =
        tool_axis_vec(tool_axis).unwrap_or_else(|| panic!("bad tool_axis {tool_axis}"));
    let mut local = V3::zeros();
    local[index] = sign;
    let approach = r0 * local;
    let aligned = rotation_between(&approach, &V3::new(0.0, 0.0, -1.0)) * r0;
    rotz(yaw_deg) * aligned
}

pub(super) fn stage_in_front(point: &V3, approach: f64) -> V3 {
    let radius = (point.x * point.x + point.y * point.y).sqrt();
    if radius <= approach {
        panic!(
            "target is {radius:.3} m from the base axis, inside the {:.0} mm approach standoff: no room to stage in front of it",
            approach * 1000.0
        );
    }
    point - V3::new(point.x, point.y, 0.0) * (approach / radius)
}

pub(super) fn resolve_entry(entry: &str, axis: &str) -> &'static str {
    match entry {
        "" | "auto" => {
            if axis == "x+" {
                "vertical"
            } else {
                "front"
            }
        }
        "front" => "front",
        "vertical" => "vertical",
        other => panic!("entry must be 'auto', 'front', or 'vertical', got '{other}'"),
    }
}

pub(super) fn stage_above(point: &V3, approach: f64, max_z: f64) -> V3 {
    let staged = point + V3::new(0.0, 0.0, approach);
    if staged.z > max_z + 1e-9 {
        panic!(
            "vertical staging z {:.3} m is above --max-z {max_z:.3}",
            staged.z
        );
    }
    staged
}

pub(super) fn resolve_marker_action(raw: Option<&Value>, index_1based: usize) -> &'static str {
    match raw {
        None | Some(Value::Null) => {
            if index_1based % 2 == 1 {
                "grasp"
            } else {
                "release"
            }
        }
        Some(v) => {
            let s = v
                .as_str()
                .unwrap_or_else(|| panic!("marker {index_1based}: action must be a string"))
                .trim();
            if s.is_empty() {
                return if index_1based % 2 == 1 {
                    "grasp"
                } else {
                    "release"
                };
            }
            match s.to_ascii_lowercase().as_str() {
                "grasp" => "grasp",
                "release" => "release",
                "press" => "press",
                "slide_to" => "slide_to",
                "hover" => "hover",
                "keep" => "keep",
                "twist" => "twist",
                other => panic!(
                    "marker {index_1based}: action must be one of grasp, release, press, slide_to, hover, keep, twist, got '{other}'"
                ),
            }
        }
    }
}

pub(super) struct TwistCfg {
    pub(super) twist_lift_mm: f64,
    pub(super) twist_rewind_lift_mm: f64,
    pub(super) twist_open_width_mm: Option<f64>,
    pub(super) twist_probe_lift_mm: f64,
    pub(super) twist_release: bool,
    pub(super) n_turns: usize,
    pub(super) step_rad: f64,
}

pub(super) fn resolve_twist_params(target_meta: &Value, index_1based: usize) -> TwistCfg {
    let twist_deg = match target_meta.get("twist_deg") {
        None | Some(Value::Null) => 360.0,
        Some(v) => {
            let val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: twist_deg must be a finite number")
            });
            if !val.is_finite() || !(5.0..=1440.0).contains(&val.abs()) {
                panic!("marker {index_1based}: |twist_deg| must be in [5, 1440] deg, got {val}");
            }
            val
        }
    };
    let twist_step_deg = match target_meta.get("twist_step_deg") {
        None | Some(Value::Null) => 150.0,
        Some(v) => {
            let val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: twist_step_deg must be a finite number")
            });
            if !val.is_finite() || !(15.0..=180.0).contains(&val) {
                panic!("marker {index_1based}: twist_step_deg must be in [15, 180] deg, got {val}");
            }
            val
        }
    };
    let twist_lift_mm = match target_meta.get("twist_lift_mm") {
        None | Some(Value::Null) => 0.0,
        Some(v) => {
            let val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: twist_lift_mm must be a finite number")
            });
            if !val.is_finite() || !(-20.0..=40.0).contains(&val) {
                panic!("marker {index_1based}: twist_lift_mm must be in [-20, 40] mm, got {val}");
            }
            val
        }
    };
    let twist_rewind_lift_mm = match target_meta.get("twist_rewind_lift_mm") {
        None | Some(Value::Null) => 30.0,
        Some(v) => {
            let val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: twist_rewind_lift_mm must be a finite number")
            });
            if !val.is_finite() || !(0.0..=80.0).contains(&val) {
                panic!(
                    "marker {index_1based}: twist_rewind_lift_mm must be in [0, 80] mm, got {val}"
                );
            }
            val
        }
    };
    let twist_open_width_mm = match target_meta.get("twist_open_width_mm") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: twist_open_width_mm must be a finite number")
            });
            if !val.is_finite() || !(10.0..=120.0).contains(&val) {
                panic!(
                    "marker {index_1based}: twist_open_width_mm must be in [10, 120] mm, got {val}"
                );
            }
            Some(val)
        }
    };
    let twist_probe_lift_mm = match target_meta.get("twist_probe_lift_mm") {
        None | Some(Value::Null) => 0.0,
        Some(v) => {
            let val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: twist_probe_lift_mm must be a finite number")
            });
            if !val.is_finite() || !(0.0..=35.0).contains(&val) {
                panic!(
                    "marker {index_1based}: twist_probe_lift_mm must be in [0, 35] mm, got {val}"
                );
            }
            val
        }
    };
    let twist_release = match target_meta.get("twist_release") {
        None | Some(Value::Null) => true,
        Some(v) => v.as_bool().unwrap_or_else(|| {
            panic!("marker {index_1based}: twist_release must be a boolean")
        }),
    };
    let n_turns = ((twist_deg.abs() / twist_step_deg).ceil().max(1.0)) as usize;
    let step_rad = twist_deg.to_radians() / (n_turns as f64);
    TwistCfg {
        twist_lift_mm,
        twist_rewind_lift_mm,
        twist_open_width_mm,
        twist_probe_lift_mm,
        twist_release,
        n_turns,
        step_rad,
    }
}

pub(super) fn wrap_yaw_near(yaw_deg: f64, ref_deg: f64, period_deg: f64) -> f64 {
    let half = 0.5 * period_deg;
    let delta = (yaw_deg - ref_deg + half).rem_euclid(period_deg) - half;
    ref_deg + delta
}

pub(super) fn resolve_marker_yaw(
    target_meta: &Value,
    radial_yaw_deg: f64,
    action: &str,
    index_1based: usize,
) -> f64 {
    let raw_yaw = target_meta.get("yaw_deg");
    match raw_yaw {
        None | Some(Value::Null) => radial_yaw_deg,
        Some(v) => {
            let yaw_val = v.as_f64().unwrap_or_else(|| {
                panic!("marker {index_1based}: yaw_deg must be a finite number")
            });
            if !yaw_val.is_finite() {
                panic!("marker {index_1based}: yaw_deg must be finite");
            }
            let symmetric = match target_meta.get("yaw_symmetric") {
                None | Some(Value::Null) => matches!(action, "grasp" | "release" | "press"),
                Some(b) => b.as_bool().unwrap_or_else(|| {
                    panic!("marker {index_1based}: yaw_symmetric must be a boolean")
                }),
            };
            wrap_yaw_near(yaw_val, radial_yaw_deg, if symmetric { 180.0 } else { 360.0 })
        }
    }
}

pub(super) fn close_angle(cfg: &Config, close_width_mm: Option<f64>, default: f64) -> f64 {
    match close_width_mm {
        None => default,
        Some(width) => {
            let max_width = cfg.gripper_max_width_mm();
            if !width.is_finite() || !(0.0..=max_width).contains(&width) {
                panic!(
                    "close_width_mm {width:.1} is outside the jaw stroke [0, {max_width:.1}] mm"
                );
            }
            cfg.motor7_closed + width * cfg.gripper_rad_per_mm
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::sag::*;
    use super::traj::*;
    use serde_json::json;

    #[test]
    fn kp_vector_defaults_and_overrides() {
        let def = kp_vector("default");
        assert_eq!(def, [50.0, 150.0, 150.0, 50.0, 50.0, 50.0]);
        assert_eq!(kp_vector(""), def);
        assert_eq!(kp_vector("60,2:180,3:160"), [60.0, 180.0, 160.0, 60.0, 60.0, 60.0]);
        assert!(kp_keys_match("default", "50,2:150,3:150"));
        assert!(!kp_keys_match("50,2:150,3:150", "50,2:120,3:150"));
    }

    #[test]
    fn round6_and_validation_helpers() {
        assert_eq!(round6(1.2345678), 1.234568);
        assert_eq!(validate_hz(50.0), 50.0);
        assert_eq!(validate_duration(2.5, "test"), 2.5);
        assert!((wrap_yaw_near(355.0, 0.0, 360.0) - (-5.0)).abs() < 1e-9);
    }

    #[test]
    fn entry_and_action_resolution() {
        assert_eq!(resolve_entry("auto", "x+"), "vertical");
        assert_eq!(resolve_entry("auto", "z-"), "front");
        assert_eq!(resolve_entry("vertical", "z-"), "vertical");
        assert_eq!(resolve_marker_action(None, 1), "grasp");
        assert_eq!(resolve_marker_action(None, 2), "release");
        assert_eq!(resolve_marker_action(Some(&json!("twist")), 1), "twist");
        let tw = resolve_twist_params(&json!({"twist_deg": 90.0, "twist_step_deg": 45.0}), 1);
        assert_eq!(tw.n_turns, 2);
        assert!((tw.step_rad - 45.0_f64.to_radians()).abs() < 1e-9);
    }

    #[test]
    fn park_taper_and_soft_clamp() {
        let parked = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(park_sag_taper(&parked) < 1e-6);
        let extended = [0.0, 1.2, 0.8, 0.5, 0.0, 0.0];
        assert!((park_sag_taper(&extended) - 1.0).abs() < 1e-6);
        let lims = [[-2.0, 2.0]; 6];
        let clamped = soft_clamp_sag(&[0.0; 6], &[0.0, 2.5, -2.5, 0.1, 0.0, 0.0], &lims);
        assert!(clamped[1] <= 2.0 && clamped[2] >= -2.0);
    }
}
