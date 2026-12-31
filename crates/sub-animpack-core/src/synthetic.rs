//! Deterministic synthetic skeletal rigs and robotic arm trajectories for tests and benchmarks.

use alloc::vec::Vec;

use crate::math::Quat;
use crate::rig::{JointDef, JointKind, JointTransform, SkeletonDef, NO_PARENT};

/// Build a synthetic multi-branch humanoid-like rig (`joint_count >= 6`).
pub fn synthetic_rig(joint_count: usize, z_up: bool) -> SkeletonDef {
    let mut joints = Vec::with_capacity(joint_count);
    for i in 0..joint_count {
        let parent = if i == 0 {
            NO_PARENT
        } else if i < 5 {
            (i - 1) as u16
        } else if i == 5 || (i == 8 && joint_count > 8) {
            2 // left/right branches
        } else {
            (i - 1) as u16
        };
        let reach = (0.35 + ((joint_count - i) as f32) * 0.08).min(2.2);
        let rest_pos = if i == 0 {
            [0.0, 0.0, 0.0]
        } else if i == 5 {
            [-0.2, 0.15, 0.0]
        } else if i == 8 {
            [0.2, 0.15, 0.0]
        } else if z_up {
            [0.0, 0.0, 0.22]
        } else {
            [0.0, 0.22, 0.0]
        };
        joints.push(JointDef {
            parent,
            kind: if i == 0 {
                JointKind::FloatingSe3
            } else {
                JointKind::SphericalSo3
            },
            axis_flags: 0,
            rest_pos_m: rest_pos,
            rest_rot_xyzw: [0.0, 0.0, 0.0, 1.0],
            descendant_reach_m: reach,
            lower_limit: -1.5,
            upper_limit: 1.5,
        });
    }
    SkeletonDef {
        z_up,
        has_robot_limits: false,
        joints,
    }
}

/// Build a smooth deterministic multi-frame animation clip matching `skel`.
pub fn synthetic_clip_frames(
    skel: &SkeletonDef,
    frame_count: usize,
    fps: f32,
) -> Vec<JointTransform> {
    let jn = skel.joints.len();
    let mut frames = Vec::with_capacity(frame_count * jn);
    for t in 0..frame_count {
        let sec = t as f32 / fps;
        for (j, jd) in skel.joints.iter().enumerate() {
            let phase = sec * 2.4 + j as f32 * 0.37;
            let amp = if j == 0 { 0.08 } else { 0.32 };
            let rx = amp * libm::sinf(phase);
            let ry = amp * 0.6 * libm::cosf(phase * 0.8 + 0.5);
            let rz = amp * 0.3 * libm::sinf(phase * 1.3);
            let mut q = Quat::from_log_map([rx, ry, rz]);
            // Inject occasional antipodal sign flip on input to verify canonicalization.
            if (t % 17 == 9) && (j % 3 == 1) {
                q = q.negate();
            }
            let translation = if j == 0 {
                [
                    0.3 * libm::sinf(sec * 1.1),
                    0.05 * libm::cosf(sec * 4.8),
                    0.2 * libm::cosf(sec * 0.9),
                ]
            } else {
                jd.rest_pos_m
            };
            frames.push(JointTransform {
                translation,
                rotation: q,
            });
        }
    }
    frames
}

/// Build a 6-DoF robotic arm skeleton with joint limits (`Z`-up).
pub fn synthetic_robot_arm_6dof() -> SkeletonDef {
    let mut joints = Vec::with_capacity(6);
    for i in 0..6 {
        joints.push(JointDef {
            parent: if i == 0 { NO_PARENT } else { (i - 1) as u16 },
            kind: JointKind::RevoluteSo2,
            axis_flags: (i % 3) as u8,
            rest_pos_m: [0.0, 0.0, 0.35],
            rest_rot_xyzw: [0.0, 0.0, 0.0, 1.0],
            descendant_reach_m: ((6 - i) as f32) * 0.35,
            lower_limit: -2.8,
            upper_limit: 2.8,
        });
    }
    SkeletonDef {
        z_up: true,
        has_robot_limits: true,
        joints,
    }
}
