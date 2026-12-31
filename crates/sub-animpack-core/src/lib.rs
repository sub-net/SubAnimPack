//! `SubAnimPack` — `#![no_std]` + `alloc` skeleton-agnostic animation and robotic
//! joint-trajectory codec (`SAP1`).

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]
extern crate alloc;
#[cfg(any(feature = "std", test))]
extern crate std;
mod simd;

pub mod codec;
pub mod crc;
pub mod math;
pub mod rans;
pub mod rig;
pub mod synthetic;
pub mod wire;

use core::fmt;

pub use crc::crc32c;
pub use math::{vec3_dist, vec3_lerp, zigzag_decode, zigzag_encode, Mat4, Quat};
pub use rig::{
    ClipEventInput, ClipInput, JointDef, JointKind, JointTransform, SkeletonDef, NO_PARENT,
};
pub use wire::{
    encode_pack, open_pack, sample_pose, sample_pose_batch, sample_pose_fk, AnimPackView,
    ClipEntry, PoseBatchSoA, PoseRequest, SapHeader, SeekBlockEntry, FLAG_COORD_Z_UP,
    FLAG_HAS_EVENTS, FLAG_HAS_ROBOT_LIMITS, FLAG_TRANSFORM_ORTHO, MAX_CLIPS, MAX_EVENTS,
    MAX_FRAMES_PER_CLIP, MAX_JOINTS, MAX_PAYLOAD_BYTES, SAP1_HEADER_BYTES, SAP1_MAGIC,
    SAP1_VERSION,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ErrorContract {
    WorstCasePerJoint { pos_tol_m: f32 },
    MeanPerClip { pos_tol_m: f32 },
    FastSmallest3 { bits_per_component: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CodecProfile {
    LogMapRans = 0,
    Smallest3_48B = 1,
    Smallest3_32B = 2,
}

impl CodecProfile {
    pub fn from_u8(v: u8) -> Result<Self, AnimError> {
        match v {
            0 => Ok(Self::LogMapRans),
            1 => Ok(Self::Smallest3_48B),
            2 => Ok(Self::Smallest3_32B),
            _ => Err(AnimError::InvalidParameter("invalid codec profile")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    pub contract: ErrorContract,
    pub profile: CodecProfile,
    pub seek_block_frames: u32,
    pub rot_tol_rad: f32,
    pub transform_ortho: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            contract: ErrorContract::WorstCasePerJoint { pos_tol_m: 1e-4 },
            profile: CodecProfile::LogMapRans,
            seek_block_frames: 32,
            rot_tol_rad: 1e-4,
            transform_ortho: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimError {
    InvalidMagic,
    UnsupportedVersion(u8),
    CrcMismatch,
    TruncatedInput,
    AllocationLimit,
    CyclicSkeleton,
    ClipOutOfRange,
    CorruptStream(&'static str),
    InvalidParameter(&'static str),
}

impl fmt::Display for AnimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid SAP1 magic bytes"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SAP1 version {v}"),
            Self::CrcMismatch => f.write_str("SAP1 header CRC32C mismatch"),
            Self::TruncatedInput => f.write_str("truncated SAP1 input"),
            Self::AllocationLimit => f.write_str("SAP1 allocation limit exceeded"),
            Self::CyclicSkeleton => f.write_str("cyclic or non-topological skeleton parent index"),
            Self::ClipOutOfRange => f.write_str("clip index out of range"),
            Self::CorruptStream(m) => write!(f, "corrupt SAP1 stream: {m}"),
            Self::InvalidParameter(m) => f.write_str(m),
        }
    }
}
