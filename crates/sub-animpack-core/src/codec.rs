//! Closed-loop log-map curve coding, hierarchical FK bone-tip error thinning,
//! optional DCT-II transform coding, smallest-3 fast seek encoding, and block decoders.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::PI;

use crate::math::{vec3_dist, vec3_lerp, zigzag_decode, zigzag_encode, Quat};
use crate::rans::{decode_u32_residuals, encode_u32_residuals};
use crate::rig::{JointTransform, SkeletonDef};
use crate::{AnimError, CodecProfile, ErrorContract};

#[inline]
fn quant_step_for_joint(skel: &SkeletonDef, j: usize, tol_pos_m: f32) -> (f32, f32) {
    let reach = skel.joints[j].descendant_reach_m.max(0.05);
    let pos_step = (tol_pos_m * 0.25).max(1e-6);
    let rot_step = ((tol_pos_m * 0.25) / reach).max(1e-5);
    (pos_step, rot_step)
}

fn dct_1d(input: &[f32], out: &mut [f32]) {
    let n = input.len();
    let nf = n as f32;
    let scale0 = libm::sqrtf(1.0 / nf);
    let scalek = libm::sqrtf(2.0 / nf);
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let mut sum = 0.0f32;
        for (t, &x) in input.iter().enumerate() {
            sum += x * libm::cosf(PI * (t as f32 + 0.5) * (k as f32) / nf);
        }
        *slot = sum * if k == 0 { scale0 } else { scalek };
    }
}

fn idct_1d(coeffs: &[f32], out: &mut [f32]) {
    let n = coeffs.len();
    let nf = n as f32;
    let scale0 = libm::sqrtf(1.0 / nf);
    let scalek = libm::sqrtf(2.0 / nf);
    for (t, slot) in out.iter_mut().enumerate().take(n) {
        let mut sum = 0.0f32;
        for (k, &c) in coeffs.iter().enumerate() {
            let s = if k == 0 { scale0 } else { scalek };
            sum += s * c * libm::cosf(PI * (t as f32 + 0.5) * (k as f32) / nf);
        }
        *slot = sum;
    }
}

/// Encode one independent seek block (`block_frames` frames x `joint_count` joints).
pub fn encode_seek_block(
    skel: &SkeletonDef,
    block_frames: &[JointTransform],
    frame_count: usize,
    profile: CodecProfile,
    contract: ErrorContract,
    use_ortho_dct: bool,
) -> Result<(Vec<u8>, u32), AnimError> {
    let jn = skel.joints.len();
    if frame_count == 0 || block_frames.len() != frame_count * jn {
        return Err(AnimError::InvalidParameter("seek block size mismatch"));
    }

    match profile {
        CodecProfile::Smallest3_48B => {
            let mut out = Vec::with_capacity(frame_count * jn * 18);
            for ft in block_frames {
                for v in ft.translation {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&ft.rotation.pack_smallest3_48());
            }
            Ok((out, 1))
        }
        CodecProfile::Smallest3_32B => {
            let mut out = Vec::with_capacity(frame_count * jn * 16);
            for ft in block_frames {
                for v in ft.translation {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&ft.rotation.pack_smallest3_32());
            }
            Ok((out, 1))
        }
        CodecProfile::LogMapRans => {
            let (tol_pos_m, is_mean) = match contract {
                ErrorContract::WorstCasePerJoint { pos_tol_m } => (pos_tol_m.max(1e-6), false),
                ErrorContract::MeanPerClip { pos_tol_m } => (pos_tol_m.max(1e-6), true),
                ErrorContract::FastSmallest3 { .. } => (1e-4, false),
            };
            let _ = is_mean;

            // Convert every track to hemisphere-continuous translation + log-map `so(3)` curves.
            // 6 sub-tracks per joint: tx, ty, tz, rx, ry, rz.
            let num_tracks = jn * 6;
            let mut curves = vec![0.0f32; num_tracks * frame_count];
            for j in 0..jn {
                let mut prev_q = block_frames[j].rotation.normalize();
                for t in 0..frame_count {
                    let ft = block_frames[t * jn + j];
                    let q = if t == 0 {
                        prev_q
                    } else {
                        ft.rotation.normalize().align_to(prev_q)
                    };
                    prev_q = q;
                    let r = q.to_log_map();
                    let base = j * 6 * frame_count;
                    curves[base + t] = ft.translation[0];
                    curves[base + frame_count + t] = ft.translation[1];
                    curves[base + 2 * frame_count + t] = ft.translation[2];
                    curves[base + 3 * frame_count + t] = r[0];
                    curves[base + 4 * frame_count + t] = r[1];
                    curves[base + 5 * frame_count + t] = r[2];
                }
            }

            // Compute step sizes per track.
            let mut steps = vec![1e-4f32; num_tracks];
            for j in 0..jn {
                let (ps, rs) = quant_step_for_joint(skel, j, tol_pos_m);
                steps[j * 6] = ps;
                steps[j * 6 + 1] = ps;
                steps[j * 6 + 2] = ps;
                steps[j * 6 + 3] = rs;
                steps[j * 6 + 4] = rs;
                steps[j * 6 + 5] = rs;
            }

            // Evaluate reference FK positions for closed-loop bone-tip key thinning.
            let mut ref_pos = vec![[0.0f32; 3]; frame_count * jn];
            for t in 0..frame_count {
                skel.compute_fk_positions(
                    &block_frames[t * jn..(t + 1) * jn],
                    &mut ref_pos[t * jn..(t + 1) * jn],
                );
            }

            // Optionally apply DCT-II per sub-track when TRANSFORM_ORTHO flag is enabled.
            if use_ortho_dct {
                let mut zz_all = Vec::with_capacity(num_tracks * frame_count);
                let mut dct_tmp = vec![0.0f32; frame_count];
                for tr in 0..num_tracks {
                    let src = &curves[tr * frame_count..(tr + 1) * frame_count];
                    dct_1d(src, &mut dct_tmp);
                    let inv_step = 1.0 / steps[tr];
                    for &c in &dct_tmp {
                        let q = libm::roundf(c * inv_step) as i32;
                        zz_all.push(zigzag_encode(q));
                    }
                }
                let rans = encode_u32_residuals(&zz_all);
                let mut out = Vec::with_capacity(1 + 4 + num_tracks * 4 + rans.len());
                out.push(1u8); // DCT mode marker
                out.extend_from_slice(&(frame_count as u32).to_le_bytes());
                for s in &steps {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                out.extend_from_slice(&rans);
                return Ok((out, 1));
            }

            // Closed-loop quantized key selection: start with endpoints kept, add worst violating
            // frame until every frame stays inside the joint tolerance (zero drift!).
            let mut kept = vec![false; frame_count];
            kept[0] = true;
            if frame_count > 1 {
                kept[frame_count - 1] = true;
            }

            let mut recon_local = vec![JointTransform::default(); jn];
            let mut recon_pos = vec![[0.0f32; 3]; jn];
            let eval_curve = |t: usize, kept: &[bool], out_local: &mut [JointTransform]| {
                let mut prev = t;
                while prev > 0 && !kept[prev] {
                    prev -= 1;
                }
                let mut next = t;
                while next + 1 < frame_count && !kept[next] {
                    next += 1;
                }
                let alpha = if next == prev {
                    0.0
                } else {
                    (t - prev) as f32 / (next - prev) as f32
                };
                for (j, slot) in out_local.iter_mut().enumerate().take(jn) {
                    let base = j * 6 * frame_count;
                    let tx0 = curves[base + prev];
                    let ty0 = curves[base + frame_count + prev];
                    let tz0 = curves[base + 2 * frame_count + prev];
                    let tx1 = curves[base + next];
                    let ty1 = curves[base + frame_count + next];
                    let tz1 = curves[base + 2 * frame_count + next];
                    let rx0 = curves[base + 3 * frame_count + prev];
                    let ry0 = curves[base + 4 * frame_count + prev];
                    let rz0 = curves[base + 5 * frame_count + prev];
                    let rx1 = curves[base + 3 * frame_count + next];
                    let ry1 = curves[base + 4 * frame_count + next];
                    let rz1 = curves[base + 5 * frame_count + next];
                    let r = vec3_lerp([rx0, ry0, rz0], [rx1, ry1, rz1], alpha);
                    *slot = JointTransform {
                        translation: vec3_lerp([tx0, ty0, tz0], [tx1, ty1, tz1], alpha),
                        rotation: Quat::from_log_map(r),
                    };
                }
            };

            // Iteratively insert frames exceeding tolerance.
            let target_err = tol_pos_m * 0.72;
            loop {
                let mut worst_t = None;
                let mut worst_err = 0.0f32;
                let mut err_sum = 0.0f64;
                let mut err_cnt = 0usize;
                for t in 0..frame_count {
                    if kept[t] {
                        continue;
                    }
                    eval_curve(t, &kept, &mut recon_local);
                    skel.compute_fk_positions(&recon_local, &mut recon_pos);
                    for j in 0..jn {
                        let e = vec3_dist(recon_pos[j], ref_pos[t * jn + j]);
                        err_sum += f64::from(e);
                        err_cnt += 1;
                        if e > worst_err {
                            worst_err = e;
                            worst_t = Some(t);
                        }
                    }
                }
                let stop = if let ErrorContract::MeanPerClip { .. } = contract {
                    err_cnt == 0 || (err_sum / err_cnt as f64) <= f64::from(target_err)
                } else {
                    worst_err <= target_err
                };
                if stop {
                    break;
                }
                match worst_t {
                    Some(wt) => kept[wt] = true,
                    None => break,
                }
            }

            let key_indices: Vec<usize> = kept
                .iter()
                .enumerate()
                .filter_map(|(i, &k)| k.then_some(i))
                .collect();
            let k_cnt = key_indices.len();

            // Closed-loop predictive quantization on kept key values.
            let mut zz_all = Vec::with_capacity(num_tracks * k_cnt);
            for (tr, &step) in steps.iter().enumerate().take(num_tracks) {
                let inv_step = 1.0 / step;
                let base = tr * frame_count;
                let mut qhat_prev1 = 0.0f32;
                let mut qhat_prev2 = 0.0f32;
                for (ki, &t) in key_indices.iter().enumerate() {
                    let pred = if ki == 0 {
                        0.0
                    } else if ki == 1 {
                        qhat_prev1
                    } else {
                        2.0 * qhat_prev1 - qhat_prev2
                    };
                    let x = curves[base + t];
                    let dq = libm::roundf((x - pred) * inv_step) as i32;
                    let qhat = pred + (dq as f32) * step;
                    qhat_prev2 = qhat_prev1;
                    qhat_prev1 = qhat;
                    zz_all.push(zigzag_encode(dq));
                }
            }

            let mask_bytes = frame_count.div_ceil(8);
            let mut mask = vec![0u8; mask_bytes];
            for &t in &key_indices {
                mask[t >> 3] |= 1u8 << (t & 7);
            }

            let rans = encode_u32_residuals(&zz_all);
            let mut out = Vec::with_capacity(1 + 4 + mask_bytes + num_tracks * 4 + rans.len());
            out.push(0u8); // Key-thinned closed-loop log-map mode marker
            out.extend_from_slice(&(frame_count as u32).to_le_bytes());
            out.extend_from_slice(&mask);
            for s in &steps {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out.extend_from_slice(&rans);
            Ok((out, k_cnt as u32))
        }
    }
}

/// Decode one full seek block back into `frame_count * joint_count` local transforms.
pub fn decode_seek_block(
    bytes: &[u8],
    joint_count: usize,
    frame_count: usize,
    profile: CodecProfile,
) -> Result<Vec<JointTransform>, AnimError> {
    if frame_count == 0 || joint_count == 0 {
        return Err(AnimError::InvalidParameter("empty seek block"));
    }
    match profile {
        CodecProfile::Smallest3_48B => {
            let expected = frame_count * joint_count * 18;
            if bytes.len() != expected {
                return Err(AnimError::CorruptStream("smallest3_48 block size mismatch"));
            }
            let mut out = Vec::with_capacity(frame_count * joint_count);
            for i in 0..frame_count * joint_count {
                let off = i * 18;
                let tx = f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                let ty = f32::from_le_bytes([
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]);
                let tz = f32::from_le_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                ]);
                let q = Quat::unpack_smallest3_48([
                    bytes[off + 12],
                    bytes[off + 13],
                    bytes[off + 14],
                    bytes[off + 15],
                    bytes[off + 16],
                    bytes[off + 17],
                ]);
                out.push(JointTransform {
                    translation: [tx, ty, tz],
                    rotation: q,
                });
            }
            Ok(out)
        }
        CodecProfile::Smallest3_32B => {
            let expected = frame_count * joint_count * 16;
            if bytes.len() != expected {
                return Err(AnimError::CorruptStream("smallest3_32 block size mismatch"));
            }
            let mut out = Vec::with_capacity(frame_count * joint_count);
            for i in 0..frame_count * joint_count {
                let off = i * 16;
                let tx = f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
                let ty = f32::from_le_bytes([
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]);
                let tz = f32::from_le_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                ]);
                let q = Quat::unpack_smallest3_32([
                    bytes[off + 12],
                    bytes[off + 13],
                    bytes[off + 14],
                    bytes[off + 15],
                ]);
                out.push(JointTransform {
                    translation: [tx, ty, tz],
                    rotation: q,
                });
            }
            Ok(out)
        }
        CodecProfile::LogMapRans => {
            if bytes.len() < 5 {
                return Err(AnimError::TruncatedInput);
            }
            let mode = bytes[0];
            let stored_frames =
                u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
            if stored_frames != frame_count {
                return Err(AnimError::CorruptStream("seek block frame count mismatch"));
            }
            let num_tracks = joint_count * 6;
            let mut pos = 5usize;

            if mode == 1 {
                // DCT-II ortho mode
                let steps_end = pos
                    .checked_add(num_tracks * 4)
                    .ok_or(AnimError::TruncatedInput)?;
                if steps_end > bytes.len() {
                    return Err(AnimError::TruncatedInput);
                }
                let mut steps = Vec::with_capacity(num_tracks);
                for tr in 0..num_tracks {
                    let o = pos + tr * 4;
                    steps.push(f32::from_le_bytes([
                        bytes[o],
                        bytes[o + 1],
                        bytes[o + 2],
                        bytes[o + 3],
                    ]));
                }
                let zz = decode_u32_residuals(&bytes[steps_end..], num_tracks * frame_count)?;
                let mut curves = vec![0.0f32; num_tracks * frame_count];
                let mut coeffs = vec![0.0f32; frame_count];
                let mut vals = vec![0.0f32; frame_count];
                for tr in 0..num_tracks {
                    for k in 0..frame_count {
                        coeffs[k] = zigzag_decode(zz[tr * frame_count + k]) as f32 * steps[tr];
                    }
                    idct_1d(&coeffs, &mut vals);
                    curves[tr * frame_count..(tr + 1) * frame_count].copy_from_slice(&vals);
                }
                let mut out = Vec::with_capacity(frame_count * joint_count);
                for t in 0..frame_count {
                    for j in 0..joint_count {
                        let b = j * 6 * frame_count;
                        out.push(JointTransform {
                            translation: [
                                curves[b + t],
                                curves[b + frame_count + t],
                                curves[b + 2 * frame_count + t],
                            ],
                            rotation: Quat::from_log_map([
                                curves[b + 3 * frame_count + t],
                                curves[b + 4 * frame_count + t],
                                curves[b + 5 * frame_count + t],
                            ]),
                        });
                    }
                }
                return Ok(out);
            }

            if mode != 0 {
                return Err(AnimError::CorruptStream("unknown seek block mode"));
            }

            let mask_bytes = frame_count.div_ceil(8);
            let steps_start = pos
                .checked_add(mask_bytes)
                .ok_or(AnimError::TruncatedInput)?;
            let steps_end = steps_start
                .checked_add(num_tracks * 4)
                .ok_or(AnimError::TruncatedInput)?;
            if steps_end > bytes.len() {
                return Err(AnimError::TruncatedInput);
            }
            let mask = &bytes[pos..steps_start];
            let mut key_indices = Vec::new();
            for t in 0..frame_count {
                if (mask[t >> 3] & (1u8 << (t & 7))) != 0 {
                    key_indices.push(t);
                }
            }
            if key_indices.is_empty() || key_indices[0] != 0 {
                return Err(AnimError::CorruptStream(
                    "missing initial keyframe in seek block",
                ));
            }
            pos = steps_start;
            let mut steps = Vec::with_capacity(num_tracks);
            for tr in 0..num_tracks {
                let o = pos + tr * 4;
                steps.push(f32::from_le_bytes([
                    bytes[o],
                    bytes[o + 1],
                    bytes[o + 2],
                    bytes[o + 3],
                ]));
            }

            let k_cnt = key_indices.len();
            let zz = decode_u32_residuals(&bytes[steps_end..], num_tracks * k_cnt)?;
            let mut key_vals = vec![0.0f32; num_tracks * k_cnt];
            for tr in 0..num_tracks {
                let step = steps[tr];
                let mut prev1 = 0.0f32;
                let mut prev2 = 0.0f32;
                for ki in 0..k_cnt {
                    let pred = if ki == 0 {
                        0.0
                    } else if ki == 1 {
                        prev1
                    } else {
                        2.0 * prev1 - prev2
                    };
                    let dq = zigzag_decode(zz[tr * k_cnt + ki]) as f32;
                    let val = pred + dq * step;
                    prev2 = prev1;
                    prev1 = val;
                    key_vals[tr * k_cnt + ki] = val;
                }
            }

            // Reconstruct all frames in the block via deterministic key interpolation.
            let mut out = Vec::with_capacity(frame_count * joint_count);
            let mut seg = 0usize;
            for t in 0..frame_count {
                while seg + 1 < k_cnt && key_indices[seg + 1] <= t {
                    seg += 1;
                }
                let k0 = seg;
                let k1 = (seg + 1).min(k_cnt - 1);
                let t0 = key_indices[k0];
                let t1 = key_indices[k1];
                let alpha = if t1 == t0 {
                    0.0
                } else {
                    (t - t0) as f32 / (t1 - t0) as f32
                };
                for j in 0..joint_count {
                    let get = |sub: usize, ki: usize| key_vals[(j * 6 + sub) * k_cnt + ki];
                    let tx = get(0, k0) + (get(0, k1) - get(0, k0)) * alpha;
                    let ty = get(1, k0) + (get(1, k1) - get(1, k0)) * alpha;
                    let tz = get(2, k0) + (get(2, k1) - get(2, k0)) * alpha;
                    let rx = get(3, k0) + (get(3, k1) - get(3, k0)) * alpha;
                    let ry = get(4, k0) + (get(4, k1) - get(4, k0)) * alpha;
                    let rz = get(5, k0) + (get(5, k1) - get(5, k0)) * alpha;
                    out.push(JointTransform {
                        translation: [tx, ty, tz],
                        rotation: Quat::from_log_map([rx, ry, rz]),
                    });
                }
            }
            Ok(out)
        }
    }
}
