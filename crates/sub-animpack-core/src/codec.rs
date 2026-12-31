//! Independent log-map and fixed-width seek blocks.
use crate::math::{zigzag_encode, Mat4, Quat};
use crate::rans::{decode_signed, encode_u32_residuals};
use crate::rig::{JointTransform, SkeletonDef};
use crate::{AnimError, CodecProfile, ErrorContract, MAX_JOINTS};
use alloc::{vec, vec::Vec};

pub(crate) fn quantize(x: f32, step: f32) -> Result<i32, AnimError> {
    let q = libm::roundf(x / step);
    // i32::MAX rounds up to 2^31 in f32.
    if !(-2147483648.0..2147483648.0).contains(&q) {
        return Err(AnimError::InvalidParameter("residual exceeds i32 range"));
    }
    Ok(q as i32)
}

#[cfg(feature = "std")]
fn basis(n: usize) -> alloc::sync::Arc<[f32]> {
    use alloc::sync::Arc;
    use std::sync::OnceLock;
    // Bound the permanent cache to the common power-of-two block lengths.
    static BASES: [OnceLock<Arc<[f32]>>; 6] = [const { OnceLock::new() }; 6];
    if n.is_power_of_two() && (8..=256).contains(&n) {
        BASES[n.trailing_zeros() as usize - 3]
            .get_or_init(|| build_basis(n).into())
            .clone()
    } else {
        build_basis(n).into()
    }
}
#[cfg(not(feature = "std"))]
use build_basis as basis;

fn build_basis(n: usize) -> Vec<f32> {
    let nf = n as f64;
    let mut matrix = Vec::with_capacity(n * n);
    for k in 0..n {
        let scale = libm::sqrt(if k == 0 { 1.0 } else { 2.0 } / nf);
        for t in 0..n {
            matrix.push(
                (scale * libm::cos(core::f64::consts::PI * (t as f64 + 0.5) * k as f64 / nf))
                    as f32,
            );
        }
    }
    matrix
}

// Row-major time x tracks. Keep the sum order identical in both directions.
fn transform(matrix: &[f32], input: &[f32], tracks: usize, inverse: bool) -> Vec<f32> {
    let n = input.len() / tracks;
    let mut out = vec![0.; input.len()];
    for (i, row) in out.chunks_exact_mut(tracks).enumerate() {
        for (j, src) in input.chunks_exact(tracks).enumerate() {
            let scale = matrix[if inverse { j * n + i } else { i * n + j }];
            crate::simd::add_scaled(row, src, scale);
        }
    }
    out
}

fn pose(a: &[f32], b: &[f32], alpha: f32, out: &mut [JointTransform]) -> Result<(), AnimError> {
    for ((x, y), jt) in a
        .as_chunks::<6>()
        .0
        .iter()
        .zip(b.as_chunks::<6>().0)
        .zip(out)
    {
        let at = |i: usize| x[i] + (y[i] - x[i]) * alpha;
        let r = [at(3), at(4), at(5)];
        if !r.iter().all(|v| v.abs() <= 4.) {
            return Err(AnimError::CorruptStream("invalid log rotation"));
        }
        *jt = JointTransform {
            translation: [at(0), at(1), at(2)],
            rotation: Quat::from_log_map(r),
        };
        if !jt.valid() {
            return Err(AnimError::CorruptStream("invalid decoded transform"));
        }
    }
    Ok(())
}

fn reconstruct(
    values: &[f32],
    keys: &[usize],
    jn: usize,
    n: usize,
) -> Result<Vec<JointTransform>, AnimError> {
    let mut frames = vec![JointTransform::default(); jn * n];
    let row = |i: usize| &values[i * jn * 6..(i + 1) * jn * 6];
    let mut seg = 0;
    for (t, frame) in frames.chunks_exact_mut(jn).enumerate() {
        if seg + 1 < keys.len() && keys[seg + 1] == t {
            seg += 1;
        }
        if keys[seg] == t {
            pose(row(seg), row(seg), 0., frame)?;
        } else {
            let alpha = (t - keys[seg]) as f32 / (keys[seg + 1] - keys[seg]) as f32;
            pose(row(seg), row(seg + 1), alpha, frame)?;
        }
    }
    Ok(frames)
}

// Squared quaternion chord after sign alignment. A dot/acos test loses
// all resolution near the default 100 microradian threshold in f32.
fn chord2(a: Quat, b: Quat) -> f64 {
    let vec = |q: Quat| [q.x, q.y, q.z, q.w].map(f64::from);
    let a = vec(a);
    let b = vec(b);
    let dot = |u: [f64; 4], v: [f64; 4]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3];
    let ra = 1. / libm::sqrt(dot(a, a));
    let rb = libm::copysign(1. / libm::sqrt(dot(b, b)), dot(a, b));
    let d = core::array::from_fn(|i| a[i] * ra - b[i] * rb);
    dot(d, d)
}

struct ErrorCheck<'a> {
    skeleton: &'a SkeletonDef,
    source: &'a [JointTransform],
    positions: [Vec<f32>; 3],
    actual: [Vec<f32>; 3],
    dist2: Vec<f32>,
    pos_tol: f32,
    chord_limit: f64,
}

impl ErrorCheck<'_> {
    fn error_from_models(
        &mut self,
        t: usize,
        local: &[JointTransform],
        models: &[Mat4],
    ) -> Result<f64, AnimError> {
        let base = t * local.len();
        for (i, m) in models.iter().enumerate() {
            for (axis, value) in self.actual.iter_mut().zip(m.translation()) {
                axis[i] = value;
            }
        }
        let reference = self
            .positions
            .each_ref()
            .map(|a| &a[base..base + local.len()]);
        let actual = self.actual.each_ref().map(Vec::as_slice);
        crate::simd::distances(reference, actual, &mut self.dist2);
        let mut worst = 0f64;
        for (j, joint) in local.iter().enumerate() {
            let idx = base + j;
            let dist2 = self.dist2[j];
            if !dist2.is_finite() {
                return Err(AnimError::InvalidParameter("non-finite FK distance"));
            }
            let tol = f64::from(self.pos_tol);
            let scaled = if dist2 < f32::MIN_POSITIVE || dist2 >= 0.99 * self.pos_tol * self.pos_tol
            {
                // Check borderline distances in f64, including subnormal squares.
                (0..3)
                    .map(|k| {
                        let x = f64::from(reference[k][j]) - f64::from(actual[k][j]);
                        x * x
                    })
                    .sum::<f64>()
                    / (tol * tol)
            } else {
                f64::from(dist2) / (tol * tol)
            };
            worst = worst
                .max(scaled)
                .max(chord2(self.source[idx].rotation, joint.rotation) / self.chord_limit);
        }
        Ok(worst)
    }
}

/// Encode one independent seek block. Fast fixed-width profiles do not
/// promise the log-map profile's position and rotation bounds.
pub fn encode_seek_block(
    skel: &SkeletonDef,
    block_frames: &[JointTransform],
    frame_count: usize,
    profile: CodecProfile,
    contract: ErrorContract,
    rot_tol_rad: f32,
    use_ortho_dct: bool,
) -> Result<(Vec<u8>, u32), AnimError> {
    skel.validate()?;
    let jn = skel.joints.len();
    let n = frame_count;
    if !(1..=256).contains(&n)
        || block_frames.len() != n * jn
        || block_frames.iter().any(|jt| !jt.valid())
    {
        return Err(AnimError::InvalidParameter(
            "invalid seek block dimensions or transforms",
        ));
    }
    let pos_tol = match contract {
        ErrorContract::WorstCasePerJoint { pos_tol_m }
        | ErrorContract::MeanPerClip { pos_tol_m } => pos_tol_m,
        ErrorContract::FastSmallest3 { .. } if profile != CodecProfile::LogMapRans => 1.,
        _ => return Err(AnimError::InvalidParameter("invalid log-map contract")),
    };
    if !pos_tol.is_finite() || pos_tol <= 0. || !rot_tol_rad.is_finite() || rot_tol_rad <= 0. {
        return Err(AnimError::InvalidParameter("invalid tolerance"));
    }
    if profile != CodecProfile::LogMapRans {
        let mut out = Vec::with_capacity(n * jn * stride(profile));
        for ft in block_frames {
            for v in ft.translation {
                out.extend_from_slice(&v.to_le_bytes());
            }
            if profile == CodecProfile::Smallest3_48B {
                out.extend_from_slice(&ft.rotation.pack_smallest3_48());
            } else {
                out.extend_from_slice(&ft.rotation.pack_smallest3_32());
            }
        }
        return Ok((out, 1));
    }

    let tracks = jn * 6;
    let mut curves = Vec::with_capacity(n * tracks);
    for ft in block_frames {
        curves.extend_from_slice(&ft.translation);
        curves.extend_from_slice(&ft.rotation.to_log_map());
    }
    let mut steps = Vec::with_capacity(tracks);
    for jd in &skel.joints {
        let ps = pos_tol * 0.25;
        let rs = (ps / jd.descendant_reach_m.max(0.05)).min(rot_tol_rad * 0.5);
        steps.extend_from_slice(&[ps, ps, ps, rs, rs, rs]);
    }
    let mut models = vec![Mat4::IDENTITY; block_frames.len()];
    fk_batch_ready(skel, block_frames, &mut models)?;
    let mut positions: [Vec<f32>; 3] = core::array::from_fn(|_| Vec::with_capacity(n * jn));
    for m in &models {
        for (axis, v) in positions.iter_mut().zip(m.translation()) {
            axis.push(v);
        }
    }
    let mut check = ErrorCheck {
        skeleton: skel,
        source: block_frames,
        positions,
        actual: core::array::from_fn(|_| vec![0.; jn]),
        dist2: vec![0.; jn],
        pos_tol,
        chord_limit: {
            let s = libm::sin(f64::from(rot_tol_rad.min(core::f32::consts::PI)) * 0.25);
            4. * s * s
        },
    };
    let dct = use_ortho_dct;
    let mut kept = vec![dct; n];
    kept[0] = true;
    kept[n - 1] = true;
    let matrix = if dct { basis(n) } else { Default::default() };
    if dct {
        curves = transform(&matrix, &curves, tracks, false);
    } else {
        // Split only changed intervals. This is a proposal, never the acceptance test.
        let mut pending = vec![(0, n - 1)];
        let row = |i: usize| &curves[i * tracks..(i + 1) * tracks];
        let mut locals = vec![JointTransform::default(); n.saturating_sub(2) * jn];
        let mut thin_models = vec![Mat4::IDENTITY; n.saturating_sub(2) * jn];
        while let Some((lo, hi)) = pending.pop() {
            let mut worst = 1.;
            let mut split = None;
            let count = hi.saturating_sub(lo + 1);
            if count > 0 {
                for t in lo + 1..hi {
                    pose(
                        row(lo),
                        row(hi),
                        (t - lo) as f32 / (hi - lo) as f32,
                        &mut locals[(t - lo - 1) * jn..(t - lo) * jn],
                    )?;
                }
                fk_batch_ready(
                    check.skeleton,
                    &locals[..count * jn],
                    &mut thin_models[..count * jn],
                )?;
                for t in lo + 1..hi {
                    let start = (t - lo - 1) * jn;
                    let error = check.error_from_models(
                        t,
                        &locals[start..start + jn],
                        &thin_models[start..start + jn],
                    )?;
                    if error > worst {
                        worst = error;
                        split = Some(t);
                    }
                }
            }
            if let Some(t) = split {
                kept[t] = true;
                pending.extend([(lo, t), (t, hi)]);
            }
        }
    }

    // Every retained key and every interpolated frame must pass on the
    // exact decoder reconstruction. The stronger per-joint test also
    // implies the mean contract for every clip, including short tails.
    for _ in 0..16 {
        if steps.iter().any(|&v| v <= 0. || !v.is_finite()) {
            break;
        }
        let keys: Vec<_> = (0..n).filter(|&t| kept[t]).collect();
        let mut residuals = Vec::with_capacity(tracks * keys.len());
        let mut values = vec![0.; tracks * keys.len()];
        for (tr, &step) in steps.iter().enumerate() {
            let (mut last, mut older) = (0., 0.);
            for (i, &t) in keys.iter().enumerate() {
                let pred = if dct {
                    0.
                } else {
                    match i {
                        0 => 0.,
                        1 => last,
                        _ => 2. * last - older,
                    }
                };
                let q = quantize(curves[t * tracks + tr] - pred, step)?;
                older = last;
                last = pred + q as f32 * step;
                values[i * tracks + tr] = last;
                residuals.push(zigzag_encode(q));
            }
        }
        if dct {
            values = transform(&matrix, &values, tracks, true);
        }
        let decoded = reconstruct(&values, &keys, jn, n)?;
        let mut models = vec![Mat4::IDENTITY; decoded.len()];
        fk_batch_ready(check.skeleton, &decoded, &mut models)?;
        let mut refine = false;
        let mut added = false;
        for (t, local) in decoded.chunks_exact(jn).enumerate() {
            if check.error_from_models(t, local, &models[t * jn..(t + 1) * jn])? > 1. {
                if kept[t] {
                    refine = true;
                } else {
                    kept[t] = true;
                    added = true;
                }
            }
        }
        if refine {
            for step in &mut steps {
                *step *= 0.5;
            }
        }
        if refine || added {
            continue;
        }
        let mut out = vec![u8::from(dct)];
        out.extend_from_slice(&(n as u32).to_le_bytes());
        if !dct {
            out.resize(5 + n.div_ceil(8), 0);
            for &t in &keys {
                out[5 + t / 8] |= 1 << (t % 8);
            }
        }
        for step in steps {
            out.extend_from_slice(&step.to_le_bytes());
        }
        out.extend_from_slice(&encode_u32_residuals(&residuals));
        return Ok((out, if dct { 1 } else { keys.len() as u32 }));
    }
    Err(AnimError::InvalidParameter(
        "unrepresentable error tolerance",
    ))
}

fn fk_batch_ready(
    skel: &SkeletonDef,
    local: &[JointTransform],
    out: &mut [Mat4],
) -> Result<(), AnimError> {
    if local.iter().any(|jt| !jt.valid()) {
        return Err(AnimError::InvalidParameter("invalid local transform"));
    }
    crate::simd::fk_batch(skel, local, out)?;
    if out
        .iter()
        .any(|m| m.translation().iter().any(|v| !v.is_finite()))
    {
        return Err(AnimError::InvalidParameter("non-finite model position"));
    }
    Ok(())
}

pub(crate) fn stride(profile: CodecProfile) -> usize {
    if profile == CodecProfile::Smallest3_48B {
        18
    } else {
        16
    }
}
pub(crate) fn decode_fixed(
    bytes: &[u8],
    profile: CodecProfile,
    out: &mut [JointTransform],
) -> Result<(), AnimError> {
    let size = stride(profile);
    if bytes.len() != out.len() * size {
        return Err(AnimError::CorruptStream("smallest3 block size mismatch"));
    }
    crate::simd::unpack(bytes, size, out);
    if out.iter().any(|jt| !jt.valid()) {
        return Err(AnimError::CorruptStream("invalid smallest3 transform"));
    }
    Ok(())
}

/// Decode a full independent block into frame-major local transforms.
pub fn decode_seek_block(
    bytes: &[u8],
    joint_count: usize,
    frame_count: usize,
    profile: CodecProfile,
) -> Result<Vec<JointTransform>, AnimError> {
    let (jn, n) = (joint_count, frame_count);
    if !(1..=256).contains(&n) || !(1..=MAX_JOINTS).contains(&jn) {
        return Err(AnimError::AllocationLimit);
    }
    if profile != CodecProfile::LogMapRans {
        if bytes.len() != jn * n * stride(profile) {
            return Err(AnimError::CorruptStream("smallest3 block size mismatch"));
        }
        let mut out = vec![JointTransform::default(); jn * n];
        decode_fixed(bytes, profile, &mut out)?;
        return Ok(out);
    }
    let tracks = jn * 6;
    if bytes.len() < 5
        || bytes[0] > 1
        || u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize != n
    {
        return Err(AnimError::CorruptStream("invalid seek block header"));
    }
    let dct = bytes[0] == 1;
    let start = 5 + if dct { 0 } else { n.div_ceil(8) };
    let end = start + tracks * 4;
    if bytes.len() < end {
        return Err(AnimError::TruncatedInput);
    }
    let keys: Vec<_> = (0..n)
        .filter(|&t| dct || bytes[5 + t / 8] & (1 << (t % 8)) != 0)
        .collect();
    if keys.first() != Some(&0) || keys.last() != Some(&(n - 1)) {
        return Err(AnimError::CorruptStream("missing endpoint key"));
    }
    let steps = bytes[start..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b));
    if steps.clone().any(|s| !s.is_finite() || s <= 0.) {
        return Err(AnimError::CorruptStream("invalid quantization step"));
    }
    let residuals = decode_signed(&bytes[end..], tracks * keys.len())?;
    let steps: Vec<f32> = steps.collect();
    let mut values = vec![0.; residuals.len()];
    crate::simd::dequant_keys(&residuals, &steps, keys.len(), dct, &mut values);
    if dct {
        values = transform(&basis(n), &values, tracks, true);
    }
    reconstruct(&values, &keys, jn, n)
}
