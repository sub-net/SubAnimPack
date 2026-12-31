//! Little-endian `SAP1` binary container encoder, zero-copy view, and O(1) seek evaluator.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::codec::{decode_seek_block, encode_seek_block};
use crate::crc::crc32c;
use crate::math::{vec3_lerp, Mat4};
use crate::rig::{ClipInput, JointDef, JointKind, JointTransform, SkeletonDef};
use crate::{AnimError, CodecProfile, EncodeOptions, ErrorContract};

pub const SAP1_MAGIC: [u8; 4] = *b"SAP1";
pub const SAP1_VERSION: u8 = 1;
pub const SAP1_HEADER_BYTES: usize = 64;
pub const MAX_JOINTS: usize = 4096;
pub const MAX_CLIPS: usize = 65_535;
pub const MAX_FRAMES_PER_CLIP: u32 = 1_048_576;
pub const MAX_EVENTS: usize = 1_048_576;
pub const MAX_PAYLOAD_BYTES: u64 = 1_073_741_824;

pub const FLAG_COORD_Z_UP: u8 = 1 << 0;
pub const FLAG_HAS_ROBOT_LIMITS: u8 = 1 << 1;
pub const FLAG_HAS_EVENTS: u8 = 1 << 2;
pub const FLAG_TRANSFORM_ORTHO: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SapHeader {
    pub flags: u8,
    pub contract_mode: u8,
    pub codec_profile: CodecProfile,
    pub joint_count: u16,
    pub clip_count: u16,
    pub seek_block_frames: u32,
    pub pos_tol_m: f32,
    pub rot_tol_rad: f32,
    pub skel_offset: u32,
    pub clip_dir_offset: u32,
    pub event_offset: u32,
    pub payload_offset: u64,
    pub payload_len: u64,
    pub event_count: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClipEntry {
    pub name: String,
    pub looping: bool,
    pub root_motion: bool,
    pub fps: f32,
    pub frame_count: u32,
    pub block_count: u32,
    pub block_dir_offset: u64,
    pub phase_markers: [f32; 3],
    pub event_start: u32,
    pub event_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeekBlockEntry {
    pub block_offset: u64,
    pub block_len: u32,
    pub keyframe_flags: u32,
}

/// Decoded zero-copy view over an `SAP1` byte buffer.
#[derive(Clone, Debug)]
pub struct AnimPackView<'a> {
    pub header: SapHeader,
    pub skeleton: SkeletonDef,
    pub clips: Vec<ClipEntry>,
    blocks: Vec<Vec<SeekBlockEntry>>,
    payload: &'a [u8],
}

/// Batch pose request for [`sample_pose_batch`].
#[derive(Clone, Copy, Debug)]
pub struct PoseRequest {
    pub clip_idx: u32,
    pub time_s: f32,
}

/// Structure-of-Arrays output buffer for batched pose evaluation.
#[derive(Clone, Debug, Default)]
pub struct PoseBatchSoA {
    pub count: usize,
    pub joint_count: usize,
    pub tx: Vec<f32>,
    pub ty: Vec<f32>,
    pub tz: Vec<f32>,
    pub qx: Vec<f32>,
    pub qy: Vec<f32>,
    pub qz: Vec<f32>,
    pub qw: Vec<f32>,
}

fn pad8(buf: &mut Vec<u8>) {
    while (buf.len() & 7) != 0 {
        buf.push(0);
    }
}

fn read_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn read_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn read_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}
fn read_f32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Encode a skeleton and clip collection into a verified little-endian `SAP1` byte stream.
pub fn encode_pack(
    skel: &SkeletonDef,
    clips: &[ClipInput<'_>],
    opts: &EncodeOptions,
) -> Result<Vec<u8>, AnimError> {
    skel.validate()?;
    if clips.is_empty() || clips.len() > MAX_CLIPS {
        return Err(AnimError::InvalidParameter(
            "clip_count must be in 1..=65535",
        ));
    }
    let k = opts.seek_block_frames.clamp(8, 256);
    let jn = skel.joints.len();

    let (contract_mode, pos_tol_m) = match opts.contract {
        ErrorContract::WorstCasePerJoint { pos_tol_m } => (0u8, pos_tol_m.max(0.0)),
        ErrorContract::MeanPerClip { pos_tol_m } => (1u8, pos_tol_m.max(0.0)),
        ErrorContract::FastSmallest3 { .. } => (2u8, 0.0),
    };

    let mut flags = 0u8;
    if skel.z_up {
        flags |= FLAG_COORD_Z_UP;
    }
    if skel.has_robot_limits {
        flags |= FLAG_HAS_ROBOT_LIMITS;
    }
    if opts.transform_ortho {
        flags |= FLAG_TRANSFORM_ORTHO;
    }
    let total_events: usize = clips.iter().map(|c| c.events.len()).sum();
    if total_events > MAX_EVENTS {
        return Err(AnimError::AllocationLimit);
    }
    if total_events > 0 {
        flags |= FLAG_HAS_EVENTS;
    }

    // Reserve 64-byte header placeholder.
    let mut out = vec![0u8; SAP1_HEADER_BYTES];

    // 1. Skeleton Table (36 B base or 44 B with robot limits).
    pad8(&mut out);
    let skel_offset = out.len() as u32;
    for j in &skel.joints {
        out.extend_from_slice(&j.parent.to_le_bytes());
        out.push(j.kind as u8);
        out.push(j.axis_flags);
        for v in j.rest_pos_m {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in j.rest_rot_xyzw {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&j.descendant_reach_m.to_le_bytes());
        if skel.has_robot_limits {
            out.extend_from_slice(&j.lower_limit.to_le_bytes());
            out.extend_from_slice(&j.upper_limit.to_le_bytes());
        }
    }

    // 2. Encode all seek blocks into payload buffer and build per-clip block directories.
    let mut payload = Vec::new();
    let mut clip_meta = Vec::with_capacity(clips.len());
    let mut ev_cursor = 0u32;

    for clip in clips {
        if !clip.fps.is_finite() || clip.fps <= 0.0 {
            return Err(AnimError::InvalidParameter("clip fps must be > 0"));
        }
        if clip.frames.is_empty() || !clip.frames.len().is_multiple_of(jn) {
            return Err(AnimError::InvalidParameter("clip frame buffer mismatch"));
        }
        let frame_count = clip.frames.len() / jn;
        if frame_count as u32 > MAX_FRAMES_PER_CLIP {
            return Err(AnimError::AllocationLimit);
        }
        let name_bytes = clip.name.as_bytes();
        if name_bytes.len() > u16::MAX as usize {
            return Err(AnimError::InvalidParameter("clip name exceeds u16 length"));
        }
        let block_ranges: Vec<(usize, usize)> = (0..frame_count)
            .step_by(k as usize)
            .map(|t0| (t0, (t0 + k as usize).min(frame_count)))
            .collect();
        let encode_one = |&(t0, t1): &(usize, usize)| {
            let bf = &clip.frames[t0 * jn..t1 * jn];
            encode_seek_block(
                skel,
                bf,
                t1 - t0,
                opts.profile,
                opts.contract,
                opts.transform_ortho,
            )
        };
        #[cfg(feature = "parallel")]
        let encoded_blocks: Vec<Result<(Vec<u8>, u32), AnimError>> = {
            use rayon::prelude::*;
            block_ranges.par_iter().map(encode_one).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let encoded_blocks: Vec<Result<(Vec<u8>, u32), AnimError>> =
            block_ranges.iter().map(encode_one).collect();
        let mut block_entries = Vec::with_capacity(encoded_blocks.len());
        for res in encoded_blocks {
            let (blk_bytes, kflags) = res?;
            let blk_off = payload.len() as u64;
            let blk_len = u32::try_from(blk_bytes.len()).map_err(|_| AnimError::AllocationLimit)?;
            payload.extend_from_slice(&blk_bytes);
            if payload.len() as u64 > MAX_PAYLOAD_BYTES {
                return Err(AnimError::AllocationLimit);
            }
            block_entries.push(SeekBlockEntry {
                block_offset: blk_off,
                block_len: blk_len,
                keyframe_flags: kflags,
            });
        }
        clip_meta.push((clip, frame_count as u32, block_entries, ev_cursor));
        ev_cursor += clip.events.len() as u32;
    }

    // 3. Clip Directory (44 B fixed + UTF-8 name) followed by Seek Block Directories (16 B/entry).
    pad8(&mut out);
    let clip_dir_offset = out.len() as u32;
    let mut block_dir_patch_positions = Vec::with_capacity(clip_meta.len());
    for &(clip, frame_count, ref blocks, ev_start) in &clip_meta {
        let nb = clip.name.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        let cflags = u8::from(clip.looping) | (u8::from(clip.root_motion) << 1);
        out.push(cflags);
        out.push(0);
        out.extend_from_slice(&clip.fps.to_le_bytes());
        out.extend_from_slice(&frame_count.to_le_bytes());
        out.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
        block_dir_patch_positions.push(out.len());
        out.extend_from_slice(&0u64.to_le_bytes()); // patched below
        for m in clip.phase_markers {
            out.extend_from_slice(&m.to_le_bytes());
        }
        out.extend_from_slice(&ev_start.to_le_bytes());
        out.extend_from_slice(&(clip.events.len() as u32).to_le_bytes());
        out.extend_from_slice(nb);
    }
    for (ci, (_, _, blocks, _)) in clip_meta.iter().enumerate() {
        let off = out.len() as u64;
        let patch = block_dir_patch_positions[ci];
        out[patch..patch + 8].copy_from_slice(&off.to_le_bytes());
        for be in blocks {
            out.extend_from_slice(&be.block_offset.to_le_bytes());
            out.extend_from_slice(&be.block_len.to_le_bytes());
            out.extend_from_slice(&be.keyframe_flags.to_le_bytes());
        }
    }

    // 4. Optional Event Table (16 B + UTF-8 label).
    let event_offset = if total_events > 0 {
        pad8(&mut out);
        let eo = out.len() as u32;
        for (ci, clip) in clips.iter().enumerate() {
            for ev in clip.events {
                let nb = ev.name.as_bytes();
                if nb.len() > u16::MAX as usize {
                    return Err(AnimError::InvalidParameter("event label too long"));
                }
                out.extend_from_slice(&(ci as u16).to_le_bytes());
                out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                out.extend_from_slice(&ev.frame_idx.to_le_bytes());
                out.extend_from_slice(&ev.time_s.to_le_bytes());
                out.extend_from_slice(&ev.tag_hash.to_le_bytes());
                out.extend_from_slice(nb);
            }
        }
        eo
    } else {
        0
    };

    // 5. Seek-block payload (8-byte aligned).
    pad8(&mut out);
    let payload_offset = out.len() as u64;
    let payload_len = payload.len() as u64;
    out.extend_from_slice(&payload);

    // 6. Write 64-byte header + CRC32C over [0..60].
    out[0..4].copy_from_slice(&SAP1_MAGIC);
    out[4] = SAP1_VERSION;
    out[5] = flags;
    out[6] = contract_mode;
    out[7] = opts.profile as u8;
    out[8..10].copy_from_slice(&(jn as u16).to_le_bytes());
    out[10..12].copy_from_slice(&(clips.len() as u16).to_le_bytes());
    out[12..16].copy_from_slice(&k.to_le_bytes());
    out[16..20].copy_from_slice(&pos_tol_m.to_le_bytes());
    out[20..24].copy_from_slice(&opts.rot_tol_rad.max(0.0).to_le_bytes());
    out[24..28].copy_from_slice(&skel_offset.to_le_bytes());
    out[28..32].copy_from_slice(&clip_dir_offset.to_le_bytes());
    out[32..36].copy_from_slice(&event_offset.to_le_bytes());
    out[36..44].copy_from_slice(&payload_offset.to_le_bytes());
    out[44..52].copy_from_slice(&payload_len.to_le_bytes());
    out[52..56].copy_from_slice(&(total_events as u32).to_le_bytes());
    out[56..60].copy_from_slice(&0u32.to_le_bytes());
    let hcrc = crc32c(&out[0..60]);
    out[60..64].copy_from_slice(&hcrc.to_le_bytes());

    Ok(out)
}

/// Validate and open an `SAP1` byte buffer for O(1) random-time seek evaluation.
pub fn open_pack(bytes: &[u8]) -> Result<AnimPackView<'_>, AnimError> {
    if bytes.len() < SAP1_HEADER_BYTES {
        return Err(AnimError::TruncatedInput);
    }
    if bytes[0..4] != SAP1_MAGIC {
        return Err(AnimError::InvalidMagic);
    }
    if crc32c(&bytes[0..60]) != read_u32(bytes, 60) {
        return Err(AnimError::CrcMismatch);
    }
    if bytes[4] != SAP1_VERSION {
        return Err(AnimError::UnsupportedVersion(bytes[4]));
    }
    let flags = bytes[5];
    if (flags & !0x0F) != 0 {
        return Err(AnimError::InvalidParameter("unsupported SAP1 flags"));
    }
    let contract_mode = bytes[6];
    if contract_mode > 2 {
        return Err(AnimError::InvalidParameter("invalid contract_mode"));
    }
    let codec_profile = CodecProfile::from_u8(bytes[7])?;
    let joint_count = read_u16(bytes, 8);
    let clip_count = read_u16(bytes, 10);
    let seek_block_frames = read_u32(bytes, 12);
    let pos_tol_m = read_f32(bytes, 16);
    let rot_tol_rad = read_f32(bytes, 20);
    let skel_offset = read_u32(bytes, 24);
    let clip_dir_offset = read_u32(bytes, 28);
    let event_offset = read_u32(bytes, 32);
    let payload_offset = read_u64(bytes, 36);
    let payload_len = read_u64(bytes, 44);
    let event_count = read_u32(bytes, 52);
    let reserved = read_u32(bytes, 56);

    if reserved != 0 {
        return Err(AnimError::InvalidParameter("non-zero reserved header word"));
    }
    if joint_count == 0 || joint_count as usize > MAX_JOINTS {
        return Err(AnimError::AllocationLimit);
    }
    if clip_count == 0 {
        return Err(AnimError::InvalidParameter("clip_count must be >= 1"));
    }
    if !(8..=256).contains(&seek_block_frames) {
        return Err(AnimError::InvalidParameter(
            "seek_block_frames must be 8..=256",
        ));
    }
    if payload_len > MAX_PAYLOAD_BYTES || event_count as usize > MAX_EVENTS {
        return Err(AnimError::AllocationLimit);
    }
    if (skel_offset & 7) != 0
        || (clip_dir_offset & 7) != 0
        || (event_offset & 7) != 0
        || (payload_offset & 7) != 0
    {
        return Err(AnimError::InvalidParameter("unaligned table offset"));
    }
    let payload_off_usize =
        usize::try_from(payload_offset).map_err(|_| AnimError::AllocationLimit)?;
    let payload_end = payload_offset
        .checked_add(payload_len)
        .ok_or(AnimError::AllocationLimit)?;
    let payload_end_usize = usize::try_from(payload_end).map_err(|_| AnimError::AllocationLimit)?;
    if payload_end_usize > bytes.len() {
        return Err(AnimError::TruncatedInput);
    }

    // Parse skeleton table.
    let has_robot_limits = (flags & FLAG_HAS_ROBOT_LIMITS) != 0;
    let entry_size = if has_robot_limits { 44usize } else { 36usize };
    let skel_end = (skel_offset as usize)
        .checked_add(joint_count as usize * entry_size)
        .ok_or(AnimError::TruncatedInput)?;
    if skel_end > bytes.len() {
        return Err(AnimError::TruncatedInput);
    }
    let mut joints = Vec::with_capacity(joint_count as usize);
    for i in 0..joint_count as usize {
        let o = skel_offset as usize + i * entry_size;
        let parent = read_u16(bytes, o);
        let kind = JointKind::from_u8(bytes[o + 2])?;
        let axis_flags = bytes[o + 3];
        let rest_pos_m = [
            read_f32(bytes, o + 4),
            read_f32(bytes, o + 8),
            read_f32(bytes, o + 12),
        ];
        let rest_rot_xyzw = [
            read_f32(bytes, o + 16),
            read_f32(bytes, o + 20),
            read_f32(bytes, o + 24),
            read_f32(bytes, o + 28),
        ];
        let descendant_reach_m = read_f32(bytes, o + 32);
        let (lower_limit, upper_limit) = if has_robot_limits {
            (read_f32(bytes, o + 36), read_f32(bytes, o + 40))
        } else {
            (0.0, 0.0)
        };
        joints.push(JointDef {
            parent,
            kind,
            axis_flags,
            rest_pos_m,
            rest_rot_xyzw,
            descendant_reach_m,
            lower_limit,
            upper_limit,
        });
    }
    let skeleton = SkeletonDef {
        z_up: (flags & FLAG_COORD_Z_UP) != 0,
        has_robot_limits,
        joints,
    };
    skeleton.validate()?;

    // Parse clip directory + block index tables.
    let mut pos = usize::try_from(clip_dir_offset).map_err(|_| AnimError::AllocationLimit)?;
    let mut clips = Vec::with_capacity(clip_count as usize);
    let mut blocks = Vec::with_capacity(clip_count as usize);
    for _ in 0..clip_count as usize {
        let header_end = pos.checked_add(44).ok_or(AnimError::TruncatedInput)?;
        if header_end > bytes.len() {
            return Err(AnimError::TruncatedInput);
        }
        let name_len = read_u16(bytes, pos) as usize;
        let cflags = bytes[pos + 2];
        let fps = read_f32(bytes, pos + 4);
        let frame_count = read_u32(bytes, pos + 8);
        let block_count = read_u32(bytes, pos + 12);
        let block_dir_offset = read_u64(bytes, pos + 16);
        let phase_markers = [
            read_f32(bytes, pos + 24),
            read_f32(bytes, pos + 28),
            read_f32(bytes, pos + 32),
        ];
        let event_start = read_u32(bytes, pos + 36);
        let ev_cnt = read_u32(bytes, pos + 40);
        pos = header_end;
        let name_end = pos.checked_add(name_len).ok_or(AnimError::TruncatedInput)?;
        if name_end > bytes.len() {
            return Err(AnimError::TruncatedInput);
        }
        let name = core::str::from_utf8(&bytes[pos..name_end])
            .map_err(|_| AnimError::CorruptStream("invalid UTF-8 clip name"))?
            .into();
        pos = name_end;
        if frame_count == 0 || frame_count > MAX_FRAMES_PER_CLIP || block_count == 0 {
            return Err(AnimError::CorruptStream("invalid clip frame/block count"));
        }
        let bdir_off = usize::try_from(block_dir_offset).map_err(|_| AnimError::AllocationLimit)?;
        let bdir_bytes = (block_count as usize)
            .checked_mul(16)
            .ok_or(AnimError::AllocationLimit)?;
        let bdir_end = bdir_off
            .checked_add(bdir_bytes)
            .ok_or(AnimError::TruncatedInput)?;
        if bdir_end > bytes.len() {
            return Err(AnimError::TruncatedInput);
        }
        let mut blist = Vec::with_capacity(block_count as usize);
        for bi in 0..block_count as usize {
            let bo = bdir_off + bi * 16;
            let block_offset = read_u64(bytes, bo);
            let block_len = read_u32(bytes, bo + 8);
            let keyframe_flags = read_u32(bytes, bo + 12);
            let bend = block_offset
                .checked_add(u64::from(block_len))
                .ok_or(AnimError::AllocationLimit)?;
            if bend > payload_len {
                return Err(AnimError::TruncatedInput);
            }
            blist.push(SeekBlockEntry {
                block_offset,
                block_len,
                keyframe_flags,
            });
        }
        clips.push(ClipEntry {
            name,
            looping: (cflags & 1) != 0,
            root_motion: (cflags & 2) != 0,
            fps,
            frame_count,
            block_count,
            block_dir_offset,
            phase_markers,
            event_start,
            event_count: ev_cnt,
        });
        blocks.push(blist);
    }

    Ok(AnimPackView {
        header: SapHeader {
            flags,
            contract_mode,
            codec_profile,
            joint_count,
            clip_count,
            seek_block_frames,
            pos_tol_m,
            rot_tol_rad,
            skel_offset,
            clip_dir_offset,
            event_offset,
            payload_offset,
            payload_len,
            event_count,
        },
        skeleton,
        clips,
        blocks,
        payload: &bytes[payload_off_usize..payload_end_usize],
    })
}

/// Decode a pose at `time_s` in `O(1)` seek-block time into `out_local`.
pub fn sample_pose(
    pack: &AnimPackView<'_>,
    clip_idx: u32,
    time_s: f32,
    out_local: &mut [JointTransform],
) -> Result<(), AnimError> {
    let clip = pack
        .clips
        .get(clip_idx as usize)
        .ok_or(AnimError::ClipOutOfRange)?;
    let jn = pack.skeleton.joints.len();
    if out_local.len() < jn {
        return Err(AnimError::InvalidParameter(
            "out_local smaller than skeleton",
        ));
    }
    let dur = if clip.frame_count <= 1 {
        0.0
    } else {
        (clip.frame_count - 1) as f32 / clip.fps
    };
    let t_clamped = if dur <= 0.0 {
        0.0
    } else if clip.looping {
        let r = time_s % dur;
        if r < 0.0 {
            r + dur
        } else {
            r
        }
    } else {
        time_s.clamp(0.0, dur)
    };
    let fpos = (t_clamped * clip.fps).clamp(0.0, (clip.frame_count - 1) as f32);
    let f0 = libm::floorf(fpos) as usize;
    let f1 = (f0 + 1).min(clip.frame_count as usize - 1);
    let frac = (fpos - f0 as f32).clamp(0.0, 1.0);

    let k = pack.header.seek_block_frames as usize;
    let b0 = f0 / k;
    let b1 = f1 / k;

    let decode_blk = |b_idx: usize| -> Result<(usize, Vec<JointTransform>), AnimError> {
        let be = pack.blocks[clip_idx as usize][b_idx];
        let start = b_idx * k;
        let end = (start + k).min(clip.frame_count as usize);
        let slice = &pack.payload
            [be.block_offset as usize..(be.block_offset as usize + be.block_len as usize)];
        let frames = decode_seek_block(slice, jn, end - start, pack.header.codec_profile)?;
        Ok((start, frames))
    };

    let (start0, frames0) = decode_blk(b0)?;
    let local0 = &frames0[(f0 - start0) * jn..(f0 - start0 + 1) * jn];
    if f0 == f1 || frac <= 0.0 {
        out_local[..jn].copy_from_slice(local0);
        return Ok(());
    }
    if b0 == b1 {
        let local1 = &frames0[(f1 - start0) * jn..(f1 - start0 + 1) * jn];
        for j in 0..jn {
            out_local[j] = JointTransform {
                translation: vec3_lerp(local0[j].translation, local1[j].translation, frac),
                rotation: local0[j].rotation.slerp(local1[j].rotation, frac),
            };
        }
    } else {
        let (start1, frames1) = decode_blk(b1)?;
        let local1 = &frames1[(f1 - start1) * jn..(f1 - start1 + 1) * jn];
        for j in 0..jn {
            out_local[j] = JointTransform {
                translation: vec3_lerp(local0[j].translation, local1[j].translation, frac),
                rotation: local0[j].rotation.slerp(local1[j].rotation, frac),
            };
        }
    }
    Ok(())
}

/// Evaluate local pose and forward kinematics into model-space `Mat4` matrices.
pub fn sample_pose_fk(
    pack: &AnimPackView<'_>,
    clip_idx: u32,
    time_s: f32,
    out_model: &mut [Mat4],
) -> Result<(), AnimError> {
    let jn = pack.skeleton.joints.len();
    let mut local = vec![JointTransform::default(); jn];
    sample_pose(pack, clip_idx, time_s, &mut local)?;
    pack.skeleton.compute_fk(&local, out_model)
}

/// Decode multiple pose requests into Structure-of-Arrays output buffers.
pub fn sample_pose_batch(
    pack: &AnimPackView<'_>,
    reqs: &[PoseRequest],
    out_soa: &mut PoseBatchSoA,
) -> Result<(), AnimError> {
    let jn = pack.skeleton.joints.len();
    let total = reqs.len() * jn;
    out_soa.count = reqs.len();
    out_soa.joint_count = jn;
    out_soa.tx.resize(total, 0.0);
    out_soa.ty.resize(total, 0.0);
    out_soa.tz.resize(total, 0.0);
    out_soa.qx.resize(total, 0.0);
    out_soa.qy.resize(total, 0.0);
    out_soa.qz.resize(total, 0.0);
    out_soa.qw.resize(total, 1.0);
    let mut tmp = vec![JointTransform::default(); jn];
    for (ri, req) in reqs.iter().enumerate() {
        sample_pose(pack, req.clip_idx, req.time_s, &mut tmp)?;
        let base = ri * jn;
        for (j, jt) in tmp.iter().enumerate() {
            out_soa.tx[base + j] = jt.translation[0];
            out_soa.ty[base + j] = jt.translation[1];
            out_soa.tz[base + j] = jt.translation[2];
            out_soa.qx[base + j] = jt.rotation.x;
            out_soa.qy[base + j] = jt.rotation.y;
            out_soa.qz[base + j] = jt.rotation.z;
            out_soa.qw[base + j] = jt.rotation.w;
        }
    }
    Ok(())
}
