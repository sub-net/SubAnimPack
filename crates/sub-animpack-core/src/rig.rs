//! Skeleton definition, joint types, local/model transforms, and forward kinematics.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::math::{Mat4, Quat};
use crate::AnimError;

/// Sentinel parent index for root joints.
pub const NO_PARENT: u16 = 0xFFFF;

/// Supported skeletal and robotic joint types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum JointKind {
    FloatingSe3 = 0,
    SphericalSo3 = 1,
    RevoluteSo2 = 2,
    PrismaticR = 3,
    Fixed = 4,
}

impl JointKind {
    pub fn from_u8(v: u8) -> Result<Self, AnimError> {
        match v {
            0 => Ok(Self::FloatingSe3),
            1 => Ok(Self::SphericalSo3),
            2 => Ok(Self::RevoluteSo2),
            3 => Ok(Self::PrismaticR),
            4 => Ok(Self::Fixed),
            _ => Err(AnimError::InvalidParameter("invalid joint kind")),
        }
    }
}

/// Single joint entry inside a [`SkeletonDef`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointDef {
    pub parent: u16,
    pub kind: JointKind,
    pub axis_flags: u8,
    pub rest_pos_m: [f32; 3],
    pub rest_rot_xyzw: [f32; 4],
    pub descendant_reach_m: f32,
    pub lower_limit: f32,
    pub upper_limit: f32,
}

/// Skeleton topology and optional robotic joint limits.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonDef {
    pub z_up: bool,
    pub has_robot_limits: bool,
    pub joints: Vec<JointDef>,
}

impl SkeletonDef {
    /// Validate DAG ordering (`parent < idx` or `NO_PARENT`) and finite rest poses.
    pub fn validate(&self) -> Result<(), AnimError> {
        if self.joints.is_empty() || self.joints.len() > 4096 {
            return Err(AnimError::InvalidParameter(
                "joint_count must be in 1..=4096",
            ));
        }
        for (i, j) in self.joints.iter().enumerate() {
            if j.parent != NO_PARENT && (j.parent as usize) >= i {
                return Err(AnimError::CyclicSkeleton);
            }
            if !j.lower_limit.is_finite()
                || !j.upper_limit.is_finite()
                || !j.descendant_reach_m.is_finite()
                || j.descendant_reach_m < 0.0
            {
                return Err(AnimError::InvalidParameter("invalid descendant_reach_m"));
            }
            for v in j.rest_pos_m.into_iter().chain(j.rest_rot_xyzw) {
                if !v.is_finite() {
                    return Err(AnimError::InvalidParameter("non-finite rest transform"));
                }
            }
        }
        Ok(())
    }

    /// Evaluate forward kinematics from local transforms into model-space matrices.
    pub fn compute_fk(
        &self,
        local: &[JointTransform],
        out_model: &mut [Mat4],
    ) -> Result<(), AnimError> {
        let n = self.joints.len();
        if local.len() < n || out_model.len() < n {
            return Err(AnimError::InvalidParameter(
                "pose buffer smaller than skeleton",
            ));
        }
        for i in 0..n {
            if !local[i].valid() {
                return Err(AnimError::InvalidParameter("invalid local transform"));
            }
            let m_local = local[i].rotation.to_mat4(local[i].translation);
            let p = self.joints[i].parent;
            out_model[i] = if p == NO_PARENT {
                m_local
            } else {
                if p as usize >= i {
                    return Err(AnimError::CyclicSkeleton);
                }
                crate::simd::mul_mat(out_model[p as usize], m_local)
            };
            if out_model[i].translation().iter().any(|v| !v.is_finite()) {
                return Err(AnimError::InvalidParameter("non-finite model position"));
            }
        }
        Ok(())
    }

    /// Evaluate consecutive complete local poses in frame-major order.
    /// Each output frame contains one column-major matrix per joint.
    pub fn compute_fk_batch(
        &self,
        local: &[JointTransform],
        out: &mut [Mat4],
    ) -> Result<(), AnimError> {
        self.validate()?;
        if !local.len().is_multiple_of(self.joints.len()) || local.len() != out.len() {
            return Err(AnimError::InvalidParameter("invalid FK batch dimensions"));
        }
        if local.iter().any(|jt| !jt.valid()) {
            return Err(AnimError::InvalidParameter("invalid local transform"));
        }
        crate::simd::fk_batch(self, local, out)?;
        if out
            .iter()
            .any(|m| m.translation().iter().any(|v| !v.is_finite()))
        {
            return Err(AnimError::InvalidParameter("non-finite model position"));
        }
        Ok(())
    }

    /// Compute helper model-space joint positions for error evaluation.
    pub fn compute_fk_positions(&self, local: &[JointTransform], out_pos: &mut [[f32; 3]]) {
        let mut mats = vec![Mat4::IDENTITY; self.joints.len()];
        let _ = self.compute_fk(local, &mut mats);
        for (i, m) in mats.iter().enumerate() {
            out_pos[i] = m.translation();
        }
    }
}

/// Local-space joint transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointTransform {
    pub translation: [f32; 3],
    pub rotation: Quat,
}

impl JointTransform {
    pub(crate) fn valid(&self) -> bool {
        let norm = self.rotation.dot(self.rotation);
        norm.is_finite() && norm > 1e-16 && self.translation.iter().all(|x| x.is_finite())
    }
}

impl Default for JointTransform {
    fn default() -> Self {
        Self {
            translation: [0.0; 3],
            rotation: Quat::IDENTITY,
        }
    }
}

/// Clip event metadata (footstep, contact, cue marker).
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEventInput {
    pub frame_idx: u32,
    pub time_s: f32,
    pub tag_hash: u32,
    pub name: String,
}

/// Input animation clip passed into `encode_pack`.
#[derive(Clone, Debug)]
pub struct ClipInput<'a> {
    pub name: &'a str,
    pub looping: bool,
    pub root_motion: bool,
    pub fps: f32,
    pub phase_markers: [f32; 3],
    /// Row-major `[frame_idx * joint_count + joint_idx]`.
    pub frames: &'a [JointTransform],
    pub events: &'a [ClipEventInput],
}
