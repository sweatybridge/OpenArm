//! Exact convex-hull mesh self-collision and table surface clearance via `parry3d-f64`.
//!
//! Uses the precomputed per-link CAD convex hulls in `crate::meshes::B601_LINK_HULLS`
//! (extracted from `apps/host/lib/cad/meshes/*.STL` with <0.5 mm support error).
//! Polyhedra are built ONCE per Postgres worker via `OnceLock` so per-pose checks
//! take microseconds with zero runtime filesystem I/O.

use std::sync::OnceLock;

use nalgebra::{Isometry3, Point3};
use parry3d_f64::query;
use parry3d_f64::shape::ConvexPolyhedron;

use crate::meshes::B601_LINK_HULLS;
use crate::model::ArmModel;
use crate::so101_meshes::SO101_LINK_HULLS;
use nalgebra::{Translation3, UnitQuaternion};

/// Non-adjacent link index pairs into `B601_LINK_HULLS` checked for self-collision.
///
/// Link indices:
///   0: base_link, 1: link1, 2: link2, 3: link3, 4: link4,
///   5: link5, 6: link6, 7: gripper_end, 8: gripper_left, 9: gripper_right.
///
/// Excluded:
/// - Adjacent joint-connected pairs (0-1, 1-2, 2-3, 3-4, 4-5, 5-6, 6-7, 7-8, 7-9)
/// - Opposing gripper fingers (8-9), which close to contact
/// - Rigidly coupled flange/jaw housings (5-7, 6-8, 6-9) whose convex hulls graze
///   at normal wrist rotations
const CHECKED_PAIRS: &[(usize, usize)] = &[
    // base_link against forearm, wrist, and gripper
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (0, 8),
    (0, 9),
    // link1 against forearm, wrist, and gripper
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 7),
    (1, 8),
    (1, 9),
    // link2 (upper arm) against wrist and gripper — catches the b602e4 j4-into-j2 bind
    (2, 4),
    (2, 5),
    (2, 6),
    (2, 7),
    (2, 8),
    (2, 9),
    // link3 (forearm) against distal wrist and gripper
    (3, 5),
    (3, 6),
    (3, 7),
    (3, 8),
    (3, 9),
    // link4 against flange and gripper
    (4, 6),
    (4, 7),
    (4, 8),
    (4, 9),
    // link5 against gripper fingers
    (5, 8),
    (5, 9),
];

/// Moving links checked against the worktop plane (excludes static `base_link`
/// resting at z=0 and `link1` rotating on top of `base_link`).
const MOVING_LINK_INDICES: &[usize] = &[2, 3, 4, 5, 6, 7, 8, 9];

/// Maximum convex-hull penetration (m) tolerated for modeled self-collision
/// (accounts for convex-hull wrapping of concave motor/bracket cutouts and
/// minor resting contact when parked on the j2/j3 stops).
pub(crate) const MESH_SELF_PENETRATION_TOL_M: f64 = 0.008;

/// Noise floor (m) for deciding whether a path step is descending further below
/// the table surface (mirrors RUA's `surface_guard::DESCENT_NOISE_METERS`).
pub(crate) const DESCENT_NOISE_M: f64 = 1e-6;

struct LinkHull {
    name: &'static str,
    poly: ConvexPolyhedron,
    points: Vec<Point3<f64>>,
}

struct B601Hulls {
    links: Vec<LinkHull>,
}

static HULLS: OnceLock<B601Hulls> = OnceLock::new();

fn b601_hulls() -> &'static B601Hulls {
    HULLS.get_or_init(|| {
        let mut links = Vec::with_capacity(B601_LINK_HULLS.len());
        for def in B601_LINK_HULLS {
            let points: Vec<Point3<f64>> = def
                .vertices
                .iter()
                .map(|v| Point3::new(v[0], v[1], v[2]))
                .collect();
            let poly = ConvexPolyhedron::from_convex_hull(&points)
                .unwrap_or_else(|| panic!("convex hull failed for link {}", def.name));
            links.push(LinkHull {
                name: def.name,
                poly,
                points,
            });
        }
        B601Hulls { links }
    })
}

/// True if `chain` contains all 10 standard B601 mesh link names.
pub(crate) fn has_b601_links(chain: &k::Chain<f64>) -> bool {
    B601_LINK_HULLS
        .iter()
        .all(|def| chain.find_link(def.name).is_some())
}

/// Collect world poses of all 10 B601 links from an already-updated `ArmModel`.
/// Returns `None` if the URDF does not contain the standard B601 links (e.g. a
/// synthetic test URDF).
fn link_world_poses(arm: &ArmModel) -> Option<[Isometry3<f64>; 10]> {
    let hulls = b601_hulls();
    let mut poses = [Isometry3::identity(); 10];
    for (idx, link) in hulls.links.iter().enumerate() {
        poses[idx] = arm.link_world_transform(link.name)?;
    }
    Some(poses)
}

/// Exact signed surface clearance (m) between all checked non-adjacent B601
/// link convex hulls at `(q6, jaw_slide_m)`.
///
/// Positive = separated by that distance; negative = penetration depth.
/// Returns `None` if the URDF is not a B601 link tree.
pub(crate) fn mesh_self_clearance(arm: &ArmModel, q6: &[f64], jaw_slide_m: f64) -> Option<f64> {
    arm.set_arm_and_jaw(q6, jaw_slide_m);
    mesh_self_clearance_current(arm)
}

pub(crate) fn mesh_self_clearance_current(arm: &ArmModel) -> Option<f64> {
    let hulls = b601_hulls();
    let poses = link_world_poses(arm)?;
    let mut min_signed = f64::INFINITY;
    for &(i, j) in CHECKED_PAIRS {
        let poly_a = &hulls.links[i].poly;
        let poly_b = &hulls.links[j].poly;
        // query::contact with a generous prediction returns exact signed
        // distance (negative when penetrating, positive when separated).
        let signed = match query::contact(&poses[i], poly_a, &poses[j], poly_b, 0.25) {
            Ok(Some(contact)) => contact.dist,
            Ok(None) => query::distance(&poses[i], poly_a, &poses[j], poly_b)
                .unwrap_or(f64::NEG_INFINITY),
            Err(_) => f64::NEG_INFINITY,
        };
        if !signed.is_finite() {
            return Some(f64::NEG_INFINITY);
        }
        if signed < min_signed {
            min_signed = signed;
        }
    }
    Some(min_signed)
}

/// Exact lowest world-Z coordinate (m) of any vertex on moving B601 link hulls
/// (`link2..gripper_right`) at `(q6, jaw_slide_m)`.
///
/// Returns `None` if the URDF is not a B601 link tree.
pub(crate) fn mesh_lowest_z(arm: &ArmModel, q6: &[f64], jaw_slide_m: f64) -> Option<f64> {
    arm.set_arm_and_jaw(q6, jaw_slide_m);
    mesh_lowest_z_current(arm)
}

pub(crate) fn mesh_lowest_z_current(arm: &ArmModel) -> Option<f64> {
    let hulls = b601_hulls();
    let poses = link_world_poses(arm)?;
    let mut lowest = f64::INFINITY;
    for &idx in MOVING_LINK_INDICES {
        let iso = &poses[idx];
        for pt in &hulls.links[idx].points {
            let z = (iso * pt).z;
            if !z.is_finite() {
                return Some(f64::NEG_INFINITY);
            }
            if z < lowest {
                lowest = z;
            }
        }
    }
    Some(lowest)
}

// --------------------------------------------------------------------------- //
// SO-101 kinematics + self-collision + heterogeneous B601 <-> SO-101 collision
// --------------------------------------------------------------------------- //

/// Non-adjacent SO-101 link pairs checked for self-collision.
/// Indices: 0=base_link, 1=shoulder_link, 2=upper_arm_link, 3=lower_arm_link,
///          4=wrist_link, 5=gripper_link, 6=moving_jaw_so101_v1_link.
const SO101_CHECKED_PAIRS: &[(usize, usize)] = &[
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (2, 4),
    (2, 5),
    (2, 6),
    (3, 5),
    (3, 6),
];

const SO101_MOVING_LINK_INDICES: &[usize] = &[2, 3, 4, 5, 6];

pub(crate) const SO101_ARM_JOINTS: [&str; 5] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
];

static SO101_HULLS: OnceLock<B601Hulls> = OnceLock::new();

fn so101_hulls() -> &'static B601Hulls {
    SO101_HULLS.get_or_init(|| {
        let mut links = Vec::with_capacity(SO101_LINK_HULLS.len());
        for def in SO101_LINK_HULLS {
            let points: Vec<Point3<f64>> = def
                .vertices
                .iter()
                .map(|v| Point3::new(v[0], v[1], v[2]))
                .collect();
            let poly = ConvexPolyhedron::from_convex_hull(&points)
                .unwrap_or_else(|| panic!("SO-101 convex hull failed for link {}", def.name));
            links.push(LinkHull {
                name: def.name,
                poly,
                points,
            });
        }
        B601Hulls { links }
    })
}

pub(crate) struct So101Model {
    chain: k::Chain<f64>,
    arm_indices: [usize; 5],
    gripper_index: Option<usize>,
}

impl So101Model {
    pub fn new(urdf: &str) -> Self {
        let robot = urdf_rs::read_from_string(urdf)
            .unwrap_or_else(|e| panic!("SO-101 URDF parse failed: {e}"));
        let chain = k::Chain::<f64>::from(&robot);
        // Map each SO-101 joint name to its exact slot in `chain.set_joint_positions_unchecked`,
        // independent of `<joint>` declaration order in the URDF.
        let names: Vec<String> = chain
            .iter_joints()
            .map(|j| j.name.clone())
            .collect();
        let arm_indices = std::array::from_fn(|i| {
            let target = SO101_ARM_JOINTS[i];
            names
                .iter()
                .position(|n| n == target)
                .unwrap_or_else(|| panic!("SO-101 joint not found in chain: {target}"))
        });
        let gripper_index = names.iter().position(|n| n == "gripper");
        Self {
            chain,
            arm_indices,
            gripper_index,
        }
    }

    /// Set the 5 SO-101 arm joints + optional gripper angle (rad) by joint name.
    pub fn set_joints(&self, q5: &[f64], jaw_rad: f64) {
        if q5.len() != 5 || !q5.iter().all(|v| v.is_finite()) || !jaw_rad.is_finite() {
            panic!("SO-101 expects 5 finite arm joint angles and finite jaw_rad");
        }
        let mut q = vec![0.0; self.chain.dof()];
        for (i, &val) in q5.iter().enumerate() {
            q[self.arm_indices[i]] = val;
        }
        if let Some(g_idx) = self.gripper_index {
            q[g_idx] = jaw_rad;
        }
        self.chain.set_joint_positions_unchecked(&q);
        self.chain.update_transforms();
    }

    pub fn link_world_transform(&self, link_name: &str) -> Option<Isometry3<f64>> {
        let node = self.chain.find_link(link_name)?;
        let t = node.world_transform()?;
        Some(Isometry3::from_parts(t.translation, t.rotation))
    }

    pub fn fk_pose(&self, q5: &[f64], jaw_rad: f64) -> Isometry3<f64> {
        self.set_joints(q5, jaw_rad);
        self.link_world_transform("gripper_frame_link")
            .or_else(|| self.link_world_transform("gripper_link"))
            .unwrap_or_else(|| panic!("SO-101 gripper_frame_link not found"))
    }
}

pub(crate) fn iso_from_base_pose(base_pose: &[f64]) -> Isometry3<f64> {
    if base_pose.is_empty() {
        return Isometry3::identity();
    }
    if base_pose.len() != 6 || !base_pose.iter().all(|v| v.is_finite()) {
        panic!("base_pose must be empty or 6 finite floats [x, y, z, roll, pitch, yaw]");
    }
    let tr = Translation3::new(base_pose[0], base_pose[1], base_pose[2]);
    let rot = UnitQuaternion::from_euler_angles(base_pose[3], base_pose[4], base_pose[5]);
    Isometry3::from_parts(tr, rot)
}

fn so101_link_poses(arm: &So101Model) -> Option<[Isometry3<f64>; 7]> {
    let hulls = so101_hulls();
    let mut poses = [Isometry3::identity(); 7];
    for (idx, link) in hulls.links.iter().enumerate() {
        poses[idx] = arm.link_world_transform(link.name)?;
    }
    Some(poses)
}

pub(crate) struct So101SelfCheck {
    pub collision: bool,
    pub min_clearance_m: f64,
    pub pair: Option<(&'static str, &'static str)>,
    pub lowest_z_m: f64,
}

pub(crate) fn so101_self_collision(
    arm: &So101Model,
    q5: &[f64],
    jaw_rad: f64,
) -> So101SelfCheck {
    arm.set_joints(q5, jaw_rad);
    let hulls = so101_hulls();
    let poses = so101_link_poses(arm).unwrap_or_else(|| panic!("URDF is not an SO-101 link tree"));
    let mut min_signed = f64::INFINITY;
    let mut worst_pair = None;
    for &(i, j) in SO101_CHECKED_PAIRS {
        let poly_a = &hulls.links[i].poly;
        let poly_b = &hulls.links[j].poly;
        let raw_signed = match query::contact(&poses[i], poly_a, &poses[j], poly_b, 0.25) {
            Ok(Some(c)) => c.dist,
            Ok(None) => query::distance(&poses[i], poly_a, &poses[j], poly_b)
                .unwrap_or(f64::NEG_INFINITY),
            Err(_) => f64::NEG_INFINITY,
        };
        let signed = if raw_signed.is_finite() {
            raw_signed
        } else {
            f64::NEG_INFINITY
        };
        if signed < min_signed {
            min_signed = signed;
            worst_pair = Some((hulls.links[i].name, hulls.links[j].name));
        }
    }
    let mut lowest_z = f64::INFINITY;
    for &idx in SO101_MOVING_LINK_INDICES {
        let iso = &poses[idx];
        for pt in &hulls.links[idx].points {
            let z = (iso * pt).z;
            if !z.is_finite() {
                lowest_z = f64::NEG_INFINITY;
                break;
            }
            if z < lowest_z {
                lowest_z = z;
            }
        }
        if lowest_z == f64::NEG_INFINITY {
            break;
        }
    }
    So101SelfCheck {
        collision: !min_signed.is_finite() || min_signed < -0.005,
        min_clearance_m: min_signed,
        pair: worst_pair,
        lowest_z_m: lowest_z,
    }
}

pub(crate) struct InterArmCheck {
    pub collision: bool,
    pub min_clearance_m: f64,
    pub b601_link: &'static str,
    pub so101_link: &'static str,
    pub b601_tip_world: [f64; 3],
    pub so101_tip_world: [f64; 3],
    pub tip_distance_m: f64,
}

/// Exact signed surface clearance (m) across all 10 x 7 = 70 convex-hull link pairs
/// between a B601-RS and an SO-101 placed in a shared world frame via `base_pose`.
pub(crate) fn inter_arm_clearance(
    b601: &ArmModel,
    b601_q6: &[f64],
    b601_jaw_m: f64,
    b601_base: &Isometry3<f64>,
    so101: &So101Model,
    so101_q5: &[f64],
    so101_jaw_rad: f64,
    so101_base: &Isometry3<f64>,
) -> InterArmCheck {
    b601.set_arm_and_jaw(b601_q6, b601_jaw_m);
    so101.set_joints(so101_q5, so101_jaw_rad);

    let bh = b601_hulls();
    let sh = so101_hulls();
    let bp = link_world_poses(b601).unwrap_or_else(|| panic!("b601_urdf is not a B601 link tree"));
    let sp = so101_link_poses(so101).unwrap_or_else(|| panic!("so101_urdf is not an SO-101 link tree"));

    let mut b_world = [Isometry3::identity(); 10];
    for i in 0..10 {
        b_world[i] = b601_base * bp[i];
    }
    let mut s_world = [Isometry3::identity(); 7];
    for j in 0..7 {
        s_world[j] = so101_base * sp[j];
    }

    let mut min_signed = f64::INFINITY;
    let mut best_b = bh.links[0].name;
    let mut best_s = sh.links[0].name;

    for i in 0..10 {
        let poly_b = &bh.links[i].poly;
        for j in 0..7 {
            let poly_s = &sh.links[j].poly;
            let raw_signed = match query::contact(&b_world[i], poly_b, &s_world[j], poly_s, 0.5) {
                Ok(Some(c)) => c.dist,
                Ok(None) => query::distance(&b_world[i], poly_b, &s_world[j], poly_s)
                    .unwrap_or(f64::NEG_INFINITY),
                Err(_) => f64::NEG_INFINITY,
            };
            let signed = if raw_signed.is_finite() {
                raw_signed
            } else {
                f64::NEG_INFINITY
            };
            if signed < min_signed {
                min_signed = signed;
                best_b = bh.links[i].name;
                best_s = sh.links[j].name;
            }
        }
    }

    let b_tip = b_world[7].translation.vector;
    let s_tip = (so101_base * so101.fk_pose(so101_q5, so101_jaw_rad)).translation.vector;
    let tip_dist = (b_tip - s_tip).norm();

    InterArmCheck {
        collision: !min_signed.is_finite() || min_signed <= 0.0,
        min_clearance_m: min_signed,
        b601_link: best_b,
        so101_link: best_s,
        b601_tip_world: [b_tip.x, b_tip.y, b_tip.z],
        so101_tip_world: [s_tip.x, s_tip.y, s_tip.z],
        tip_distance_m: tip_dist,
    }
}
