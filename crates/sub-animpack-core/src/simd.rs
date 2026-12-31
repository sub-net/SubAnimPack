//! Exact SIMD primitives. Keep accumulation order and separate multiplies
//! and adds so encoder choices don't depend on the machine.
use crate::{AnimError, JointTransform, Mat4, Quat, SkeletonDef};

#[cfg(test)]
std::thread_local! {static MAX_LANES:core::cell::Cell<usize>=const{core::cell::Cell::new(16)};}
#[cfg(any(
    all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
    all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
    all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
fn enabled(lanes: usize) -> bool {
    #[cfg(test)]
    return MAX_LANES.with(|v| lanes <= v.get());
    #[cfg(not(test))]
    {
        let _ = lanes;
        true
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
macro_rules! available {
    ($feature:tt) => {{
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!($feature)
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = $feature)
        }
    }};
}

macro_rules! dispatch {
    ($name:ident,$n:expr,$($args:expr),+) => {
        #[cfg(all(feature="simd",target_arch="x86_64",target_feature="sse2"))]
        {
            if $n>=16 && enabled(16) && available!("avx512f") {
                // SAFETY: feature checked above. The kernel uses bounded chunks
                // of disjoint slices with unaligned accesses and a scalar tail.
                return unsafe { x86::wide::$name($($args),+) };
            }
            if $n>=8 && enabled(8) && available!("avx2") {
                // SAFETY: AVX2 checked, unaligned accesses stay inside complete
                // chunks and the exclusive destination cannot alias inputs.
                return unsafe { x86::medium::$name($($args),+) };
            }
            if $n>=4 && enabled(4) {
                // SAFETY: SSE2 is a target feature. Unaligned loads and stores
                // use full chunks of disjoint slices only.
                return unsafe { x86::base::$name($($args),+) };
            }
        }
        #[cfg(any(all(feature="simd",target_arch="aarch64",target_feature="neon"),
                  all(feature="simd",target_arch="wasm32",target_feature="simd128")))]
        if $n>=4 && enabled(4){
            // SAFETY: target feature guaranteed by cfg, unaligned operations
            // are limited to full chunks and destination is exclusively borrowed.
            return unsafe { native::$name($($args),+) };
        }
    };
}

#[inline]
fn add_scalar(out: &mut [f32], src: &[f32], scale: f32) {
    for (dst, x) in out.iter_mut().zip(src) {
        *dst += scale * x;
    }
}
pub(crate) fn add_scaled(out: &mut [f32], src: &[f32], scale: f32) {
    assert_eq!(out.len(), src.len());
    dispatch!(add, out.len(), out, src, scale);
    add_scalar(out, src, scale);
}

type Axes<'a> = [&'a [f32]; 3];
fn dist_scalar(a: Axes<'_>, b: Axes<'_>, out: &mut [f32], start: usize) {
    for i in start..out.len() {
        let x = a[0][i] - b[0][i];
        let y = a[1][i] - b[1][i];
        let z = a[2][i] - b[2][i];
        out[i] = x * x + y * y + z * z;
    }
}
pub(crate) fn distances(a: Axes<'_>, b: Axes<'_>, out: &mut [f32]) {
    assert!(a.iter().chain(&b).all(|s| s.len() == out.len()));
    dispatch!(dist, out.len(), a, b, out);
    dist_scalar(a, b, out, 0);
}

#[inline]
fn translation(b: &[u8]) -> [f32; 3] {
    core::array::from_fn(|i| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
}
fn fk_scalar(
    rig: &SkeletonDef,
    input: &[JointTransform],
    out: &mut [Mat4],
) -> Result<(), AnimError> {
    let jn = rig.joints.len();
    for (pose, model) in input.chunks_exact(jn).zip(out.chunks_exact_mut(jn)) {
        rig.compute_fk(pose, model)?;
    }
    Ok(())
}
pub(crate) fn fk_batch(
    rig: &SkeletonDef,
    input: &[JointTransform],
    out: &mut [Mat4],
) -> Result<(), AnimError> {
    dispatch!(fk, input.len() / rig.joints.len(), rig, input, out);
    fk_scalar(rig, input, out)
}

fn unpack_scalar(bytes: &[u8], size: usize, out: &mut [JointTransform]) {
    for (jt, b) in out.iter_mut().zip(bytes.chunks_exact(size)) {
        jt.translation = translation(b);
        jt.rotation = if size == 18 {
            Quat::unpack_smallest3_48(b[12..].try_into().unwrap())
        } else {
            Quat::unpack_smallest3_32(b[12..].try_into().unwrap())
        };
    }
}
pub(crate) fn unpack(bytes: &[u8], size: usize, out: &mut [JointTransform]) {
    assert!(matches!(size, 16 | 18) && bytes.len() / size == out.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if enabled(16) && out.len() >= 16 && available!("avx512f") {
        // SAFETY: checked AVX-512F, validated 16/18-byte input stride and
        // non-overlapping output, only complete groups are gathered.
        return unsafe { unpack_wide(bytes, size, out) };
    }
    dispatch!(unpack, out.len(), bytes, size, out);
    unpack_scalar(bytes, size, out);
}

#[cfg(any(
    all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
    all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
    all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! kernels {
    ($isa:literal,$width:literal,$load:ident,$store:ident,$splat:ident,$mul:ident,$add:ident,$sub:ident,$sqrt:ident,$max:ident) => {
        const N: usize = $width;
        // A lane is a pose. Parent matrices stay transposed until all
        // their children have been evaluated. The affine bottom row is implicit.
        #[target_feature(enable=$isa)]
        pub(crate) unsafe fn fk(
            rig: &SkeletonDef,
            input: &[JointTransform],
            out: &mut [Mat4],
        ) -> Result<(), AnimError> {
            let jn = rig.joints.len();
            let mut model = alloc::vec![[[0f32;N];12];jn];
            let mut start = 0;
            while start + N * jn <= input.len() {
                for (j, def) in rig.joints.iter().enumerate() {
                    let mut local = [[0f32; N]; 12];
                    for lane in 0..N {
                        let jt = input[start + lane * jn + j];
                        let m = jt.rotation.to_mat4(jt.translation);
                        for (k, row) in local.iter_mut().enumerate() {
                            row[lane] = m.cols[k / 3][k % 3];
                        }
                    }
                    if def.parent == crate::NO_PARENT {
                        model[j] = local;
                    } else {
                        let (prior, rest) = model.split_at_mut(j);
                        let parent = &prior[def.parent as usize];
                        // SAFETY: ISA checked at dispatch. Each load/store uses
                        // an unaligned N-float row. split_at_mut separates the
                        // validated parent from its child and local is on stack.
                        unsafe {
                            let a = |k: usize| $load(parent[k].as_ptr().cast());
                            let b = |k: usize| $load(local[k].as_ptr().cast());
                            for c in 0..4 {
                                for r in 0..3 {
                                    let xy = $add(
                                        $mul(a(r), b(c * 3)),
                                        $mul(a(3 + r), b(c * 3 + 1)),
                                    );
                                    let xyz = $add(xy, $mul(a(6 + r), b(c * 3 + 2)));
                                    let v = if c == 3 {
                                        $add(xyz, a(9 + r))
                                    } else {
                                        xyz
                                    };
                                    $store(rest[0][c * 3 + r].as_mut_ptr().cast(), v);
                                }
                            }
                        }
                    }
                    for lane in 0..N {
                        let m = &mut out[start + lane * jn + j];
                        *m = Mat4::IDENTITY;
                        for (k, row) in model[j].iter().enumerate() {
                            m.cols[k / 3][k % 3] = row[lane];
                        }
                    }
                }
                start += N * jn;
            }
            fk_scalar(rig, &input[start..], &mut out[start..])
        }
        #[target_feature(enable=$isa)]
        pub(crate) unsafe fn add(out: &mut [f32], src: &[f32], scale: f32) {
            let mut i = 0;
            let s = $splat(scale);
            while i + N <= out.len() {
                // SAFETY: dispatched ISA, i..i+N in both equal-length slices.
                // Unaligned load/store, exclusive output disjoint from src.
                unsafe {
                    let p = out.as_mut_ptr().add(i);
                    let x = $load(src.as_ptr().add(i).cast());
                    $store(p.cast(), $add($load(p.cast()), $mul(s, x)));
                }
                i += N;
            }
            add_scalar(&mut out[i..], &src[i..], scale);
        }
        #[target_feature(enable=$isa)]
        pub(crate) unsafe fn dist(a: Axes<'_>, b: Axes<'_>, out: &mut [f32]) {
            let mut i = 0;
            while i + N <= out.len() {
                // SAFETY: dispatched ISA, all six inputs cover i..i+N,
                // unaligned accesses, and the output is exclusively borrowed.
                unsafe {
                    let delta = |k: usize| {
                        $sub(
                            $load(a[k].as_ptr().add(i).cast()),
                            $load(b[k].as_ptr().add(i).cast()),
                        )
                    };
                    let (x, y, z) = (delta(0), delta(1), delta(2));
                    let sum = $add($add($mul(x, x), $mul(y, y)), $mul(z, z));
                    $store(out.as_mut_ptr().add(i).cast(), sum);
                }
                i += N;
            }
            dist_scalar(a, b, out, i);
        }

        #[target_feature(enable=$isa)]
        pub(crate) unsafe fn unpack(bytes: &[u8], size: usize, out: &mut [JointTransform]) {
            let bits = if size == 18 { 14 } else { 10 };
            let mask = (1u64 << bits) - 1;
            let inv = $splat(1. / mask as f32);
            let one = $splat(1.);
            let mut i = 0;
            while i + N <= out.len() {
                let mut comps = [[0f32; N]; 4];
                let mut dropped = [0usize; N];
                for lane in 0..N {
                    let o = (i + lane) * size;
                    let b = &bytes[o..o + size];
                    out[i + lane].translation = translation(b);
                    let v=u64::from_le_bytes(b[size-8..].try_into().unwrap()) >> ((20-size)*8);
                    dropped[lane] = (v & 3) as usize;
                    for k in 0..3 {
                        comps[k][lane] = ((v >> (2 + k * bits)) & mask) as f32;
                    }
                }
                // SAFETY: dispatched ISA, each stack array has N f32s.
                // Unaligned loads precede stores to the same exclusive rows.
                unsafe {
                    let mut sum = $splat(0.);
                    for row in &mut comps[..3] {
                        let x = $mul($load(row.as_ptr().cast()), inv);
                        let v = $mul(
                            $sub($add(x, x), one),
                            $splat(core::f32::consts::FRAC_1_SQRT_2),
                        );
                        sum = $add(sum, $mul(v, v));
                        $store(row.as_mut_ptr().cast(), v);
                    }
                    $store(
                        comps[3].as_mut_ptr().cast(),
                        $sqrt($max($sub(one, sum), $splat(0.))),
                    );
                }
                for lane in 0..N {
                    let [a, b, c, d] = comps.each_ref().map(|row| row[lane]);
                    let [x, y, z, w] = match dropped[lane] {
                        0 => [d, a, b, c],
                        1 => [a, d, b, c],
                        2 => [a, b, d, c],
                        _ => [a, b, c, d],
                    };
                    out[i + lane].rotation = Quat::from_xyzw(x, y, z, w).normalize();
                }
                i += N;
            }
            unpack_scalar(&bytes[i * size..], size, &mut out[i..]);
        }
    };
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;
    pub(super) mod wide {
        use super::*;
        kernels!(
            "avx512f",
            16,
            _mm512_loadu_ps,
            _mm512_storeu_ps,
            _mm512_set1_ps,
            _mm512_mul_ps,
            _mm512_add_ps,
            _mm512_sub_ps,
            _mm512_sqrt_ps,
            _mm512_max_ps
        );
    }
    pub(super) mod medium {
        use super::*;
        kernels!(
            "avx2",
            8,
            _mm256_loadu_ps,
            _mm256_storeu_ps,
            _mm256_set1_ps,
            _mm256_mul_ps,
            _mm256_add_ps,
            _mm256_sub_ps,
            _mm256_sqrt_ps,
            _mm256_max_ps
        );
    }
    pub(super) mod base {
        use super::*;
        kernels!(
            "sse2",
            4,
            _mm_loadu_ps,
            _mm_storeu_ps,
            _mm_set1_ps,
            _mm_mul_ps,
            _mm_add_ps,
            _mm_sub_ps,
            _mm_sqrt_ps,
            _mm_max_ps
        );
    }
}
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod native {
    use super::*;
    use core::arch::aarch64::*;
    kernels!(
        "neon",
        4,
        vld1q_f32,
        vst1q_f32,
        vdupq_n_f32,
        vmulq_f32,
        vaddq_f32,
        vsubq_f32,
        vsqrtq_f32,
        vmaxq_f32
    );
}
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod native {
    use super::*;
    use core::arch::wasm32::*;
    kernels!(
        "simd128",
        4,
        v128_load,
        v128_store,
        f32x4_splat,
        f32x4_mul,
        f32x4_add,
        f32x4_sub,
        f32x4_sqrt,
        f32x4_max
    );
}

// Gather the packed fields directly. For 48-bit records the overlapping
// second read ends at byte 18, including on the very last record.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f")]
unsafe fn unpack_wide(bytes: &[u8], size: usize, out: &mut [JointTransform]) {
    use core::arch::x86_64::*;
    let offsets = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(size as i32),
    );
    let mask = if size == 18 { 16383 } else { 1023 };
    let inv = _mm512_set1_ps(1. / mask as f32);
    let one = _mm512_set1_ps(1.);
    let mut i = 0;
    while i + 16 <= out.len() {
        let src = &bytes[i * size..(i + 16) * size];
        // SAFETY: AVX-512F enabled. Unaligned dword gathers at lane*size
        // + 12 and + size-4 are contained in src. The caller guarantees
        // disjoint input and output, all local stores cover exactly 16 floats.
        unsafe {
            let lo = _mm512_i32gather_epi32::<1>(offsets, src.as_ptr().add(12).cast());
            let (mid, hi) = if size == 18 {
                let word = _mm512_i32gather_epi32::<1>(offsets, src.as_ptr().add(14).cast());
                (_mm512_srli_epi32::<16>(lo), _mm512_srli_epi32::<14>(word))
            } else {
                (_mm512_srli_epi32::<12>(lo), _mm512_srli_epi32::<22>(lo))
            };
            let convert = |v| {
                let raw = _mm512_cvtepi32_ps(_mm512_and_si512(v, _mm512_set1_epi32(mask)));
                let x = _mm512_mul_ps(raw, inv);
                _mm512_mul_ps(
                    _mm512_sub_ps(_mm512_add_ps(x, x), one),
                    _mm512_set1_ps(core::f32::consts::FRAC_1_SQRT_2),
                )
            };
            let (a, b, c) = (
                convert(_mm512_srli_epi32::<2>(lo)),
                convert(mid),
                convert(hi),
            );
            let sq = |v| _mm512_mul_ps(v, v);
            let sum = _mm512_add_ps(_mm512_add_ps(sq(a), sq(b)), sq(c));
            let d = _mm512_sqrt_ps(_mm512_max_ps(_mm512_sub_ps(one, sum), _mm512_setzero_ps()));
            let index = _mm512_and_si512(lo, _mm512_set1_epi32(3));
            let is = |k| _mm512_cmpeq_epi32_mask(index, _mm512_set1_epi32(k));
            let x = _mm512_mask_blend_ps(is(0), a, d);
            let y = _mm512_mask_blend_ps(is(1), _mm512_mask_blend_ps(is(0), b, a), d);
            let z = _mm512_mask_blend_ps(is(2), _mm512_mask_blend_ps(is(3), b, c), d);
            let w = _mm512_mask_blend_ps(is(3), c, d);
            let norm = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(sq(x), sq(y)), sq(z)), sq(w));
            let factor = _mm512_div_ps(one, _mm512_sqrt_ps(norm));
            let [xs, ys, zs, ws] = [x, y, z, w].map(|v| {
                let mut row = [0.; 16];
                _mm512_storeu_ps(row.as_mut_ptr(), _mm512_mul_ps(v, factor));
                row
            });
            for lane in 0..16 {
                out[i + lane] = JointTransform {
                    translation: translation(&src[lane * size..]),
                    rotation: Quat::from_xyzw(xs[lane], ys[lane], zs[lane], ws[lane]),
                };
            }
        }
        i += 16;
    }
    unpack_scalar(&bytes[i * size..], size, &mut out[i..]);
}

pub(crate) fn crc(bytes: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if enabled(4) && available!("sse4.2") {
        if bytes.len() >= 768 && enabled(8) && available!("pclmulqdq") {
            // SAFETY: both ISAs checked, all input is read via bounded byte
            // chunks. No aligned pointer assumptions or output aliases.
            return unsafe { crc_x86::striped(bytes) };
        }
        // SAFETY: SSE4.2 checked, only complete 8-byte chunks and individual
        // tail bytes are read by value. No output storage.
        return unsafe { crc_x86::serial(!0, bytes) };
    }
    crate::crc::scalar(bytes)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod crc_x86 {
    use core::arch::x86_64::*;
    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn serial(mut crc: u32, bytes: &[u8]) -> u32 {
        let (words, tail) = bytes.as_chunks::<8>();
        for &w in words {
            crc = _mm_crc32_u64(crc.into(), u64::from_le_bytes(w)) as u32;
        }
        for &b in tail {
            crc = _mm_crc32_u8(crc, b);
        }
        !crc
    }

    // Multiply by the reflected shift for n-8 zero bytes. The final CRC
    // instruction reduces the 64-bit product and supplies the last 8 bytes.
    const fn shift(n: usize) -> i64 {
        let mut v = 1u32;
        let mut i = 0;
        while i < (n - 8) * 8 {
            v = (v >> 1) ^ if v & 1 != 0 { 0x82f63b78 } else { 0 };
            i += 1;
        }
        v as i64
    }

    #[target_feature(enable = "sse4.2,pclmulqdq")]
    pub(super) unsafe fn striped(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        let (groups, tail) = bytes.as_chunks::<768>();
        for group in groups {
            let words = group.as_chunks::<8>().0;
            let (mut a, mut b, mut c) = (u64::from(crc), 0u64, 0u64);
            for i in 0..32 {
                a = _mm_crc32_u64(a, u64::from_le_bytes(words[i]));
                b = _mm_crc32_u64(b, u64::from_le_bytes(words[32 + i]));
                c = _mm_crc32_u64(c, u64::from_le_bytes(words[64 + i]));
            }
            let x = _mm_clmulepi64_si128::<0>(
                _mm_cvtsi64_si128(a as i64),
                _mm_cvtsi64_si128(shift(512)),
            );
            let y = _mm_clmulepi64_si128::<0>(
                _mm_cvtsi64_si128(b as i64),
                _mm_cvtsi64_si128(shift(256)),
            );
            crc = (_mm_crc32_u64(0, _mm_cvtsi128_si64(_mm_xor_si128(x, y)) as u64) ^ c) as u32;
        }
        // SAFETY: SSE4.2 enabled here, read-only remainder is a valid sub-slice.
        unsafe { serial(crc, tail) }
    }
}

pub(crate) fn signed_literals(classes: &[u8], out: &mut [i32]) {
    assert_eq!(classes.len(), out.len());
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if enabled(16)
        && classes.len() >= 16
        && available!("gfni")
        && available!("avx512f")
        && available!("avx512bw")
    {
        // SAFETY: feature checks above, equal-length non-aliasing slices.
        // Only full chunks enter the unaligned vector loop.
        return unsafe { literal_gfni(classes, out) };
    }
    for (c, v) in classes.iter().zip(out) {
        *v = crate::zigzag_decode(u32::from(*c));
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "gfni,avx512f,avx512bw")]
unsafe fn literal_gfni(classes: &[u8], out: &mut [i32]) {
    use core::arch::x86_64::*;
    // Inverse ZigZag is a linear map over bits. Output bit i is input
    // bit i+1 XOR the low bit, with the low bit replicated into bit 7.
    let matrix = _mm_set1_epi64x(0x0305_0911_2141_8101);
    let mut i = 0;
    while i + 16 <= out.len() {
        // SAFETY: GFNI and AVX-512 enabled. The unaligned 16-byte input
        // and exclusive 16-i32 output both cover i..i+16, without aliasing.
        unsafe {
            let c = _mm_loadu_si128(classes.as_ptr().add(i).cast());
            let signed = _mm_gf2p8affine_epi64_epi8::<0>(c, matrix);
            _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), _mm512_cvtepi8_epi32(signed));
        }
        i += 16;
    }
    for (c, v) in classes[i..].iter().zip(&mut out[i..]) {
        *v = crate::zigzag_decode(u32::from(*c));
    }
}

// Packed LUT: 8-bit class, 12-bit frequency minus one, 12-bit interval start.
pub(crate) fn rans_classes(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    words: &mut core::slice::Iter<'_, [u8; 2]>,
    out: &mut [u8],
) -> Result<(), crate::AnimError> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if enabled(16) && available!("avx512f") && available!("avx512bw") && available!("avx512vl") {
        // SAFETY: all three features checked. Input words are bounded by
        // the iterator, and the states, LUT and output are disjoint.
        return unsafe { rans_wide(states, lut, words, out) };
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if enabled(4) && available!("sse4.1") {
        // SAFETY: SSE4.1 checked. Four lanes are local arrays, LUT indices
        // are masked, and the output cannot alias input or states.
        return unsafe { rans_sse(states, lut, words, out) };
    }
    rans_groups(states, lut, words, out, |x, entries| {
        core::array::from_fn(|i| {
            let e = entries[i];
            (((e >> 12) & 4095) + 1) * (x[i] >> 12) + ((x[i] & 4095) - (e & 4095))
        })
    })
}

#[inline(always)]
fn rans_groups(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    words: &mut core::slice::Iter<'_, [u8; 2]>,
    out: &mut [u8],
    step: impl Fn([u32; 4], [u32; 4]) -> [u32; 4],
) -> Result<(), crate::AnimError> {
    for chunk in out.chunks_mut(4) {
        let entries = states.map(|x| lut[(x & 4095) as usize]);
        let next = step(*states, entries);
        for (i, sym) in chunk.iter_mut().enumerate() {
            *sym = (entries[i] >> 24) as u8;
            let mut x = next[i];
            if x < crate::rans::RANS_L {
                let b = words.next().ok_or(crate::AnimError::TruncatedInput)?;
                x = (x << 16) | u32::from(u16::from_le_bytes([b[0], b[1]]));
            }
            states[i] = x;
        }
    }
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse4.1")]
unsafe fn rans_sse(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    words: &mut core::slice::Iter<'_, [u8; 2]>,
    out: &mut [u8],
) -> Result<(), crate::AnimError> {
    use core::arch::x86_64::*;
    rans_groups(states, lut, words, out, |x, e| {
        let mut result = [0u32; 4];
        // SAFETY: SSE4.1 enabled by caller, unaligned 16-byte loads and
        // store use separate initialized arrays of exactly four u32s.
        unsafe {
            let a = _mm_loadu_si128(x.as_ptr().cast());
            let b = _mm_loadu_si128(e.as_ptr().cast());
            let mask = _mm_set1_epi32(4095);
            let freq = _mm_add_epi32(
                _mm_and_si128(_mm_srli_epi32::<12>(b), mask),
                _mm_set1_epi32(1),
            );
            let offset = _mm_and_si128(_mm_sub_epi32(a, b), mask);
            let next = _mm_add_epi32(_mm_mullo_epi32(freq, _mm_srli_epi32::<12>(a)), offset);
            _mm_storeu_si128(result.as_mut_ptr().cast(), next);
        }
        result
    })
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn rans_wide(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    words: &mut core::slice::Iter<'_, [u8; 2]>,
    out: &mut [u8],
) -> Result<(), AnimError> {
    use core::arch::x86_64::*;
    let (chunks, tail) = out.as_chunks_mut::<4>();
    let mask = _mm_set1_epi32(4095);
    // SAFETY: features enabled on this function. Unaligned 16-byte access
    // to the exclusive states array. Masked LUT indices are always <4096.
    // The masked load reads exactly count words, checked before advancing.
    unsafe {
        let mut x = _mm_loadu_si128(states.as_ptr().cast());
        for chunk in chunks {
            let slots = _mm_and_si128(x, mask);
            let entries = _mm_i32gather_epi32::<4>(lut.as_ptr().cast(), slots);
            *chunk =
                _mm_cvtsi128_si32(_mm_cvtepi32_epi8(_mm_srli_epi32::<24>(entries))).to_le_bytes();
            let freq = _mm_add_epi32(
                _mm_and_si128(_mm_srli_epi32::<12>(entries), mask),
                _mm_set1_epi32(1),
            );
            let offset = _mm_and_si128(_mm_sub_epi32(x, entries), mask);
            x = _mm_add_epi32(_mm_mullo_epi32(freq, _mm_srli_epi32::<12>(x)), offset);
            let need = _mm_cmplt_epu32_mask(x, _mm_set1_epi32(65536));
            if need != 0 {
                let count = need.count_ones() as usize;
                if words.len() < count {
                    return Err(AnimError::TruncatedInput);
                }
                let w = _mm_maskz_loadu_epi16((1 << count) - 1, words.as_slice().as_ptr().cast());
                words.nth(count - 1);
                let extra = _mm_maskz_expand_epi32(need, _mm_cvtepu16_epi32(w));
                x = _mm_or_si128(_mm_mask_slli_epi32::<16>(x, need, x), extra);
            }
        }
        _mm_storeu_si128(states.as_mut_ptr().cast(), x);
        // SAFETY: AVX-512F implies SSE4.1. The remainder is disjoint from
        // completed chunks, with no outstanding state or word references.
        rans_sse(states, lut, words, tail)
    }
}

#[cfg(test)]
mod simd_parity {
    use super::*;
    use crate::{codec::*, rans::*, synthetic::*, CodecProfile, EncodeOptions};
    use alloc::{vec, vec::Vec};

    fn tiers(mut test: impl FnMut()) {
        for width in [0, 4, 8, 16] {
            MAX_LANES.with(|v| v.set(width));
            test();
        }
        MAX_LANES.with(|v| v.set(16));
    }

    #[test]
    fn crc_unaligned_stripes_and_tails() {
        let bytes: Vec<u8> = (0..4150)
            .map(|i| ((i * 97 + i / 13) ^ 0x5b) as u8)
            .collect();
        tiers(|| {
            assert_eq!(crc(b"123456789"), 0xe3069283);
            for len in (0..70).chain(764..786).chain([1536, 2345, 4096]) {
                let b = &bytes[3..3 + len];
                assert_eq!(crc(b), crate::crc::scalar(b), "len={len}");
            }
        });
    }

    #[test]
    fn exact_arithmetic_unaligned_and_short() {
        let x: Vec<_> = (0..140).map(|v| v as f32 * 0.037 - 2.1).collect();
        for n in 0..68 {
            let a = [&x[1..n + 1], &x[3..n + 3], &x[5..n + 5]];
            let b = [&x[8..n + 8], &x[34..n + 34], &x[0..n]];
            let mut reference = vec![0.; n];
            dist_scalar(a, b, &mut reference, 0);
            add_scalar(&mut reference, b[0], -0.017);
            tiers(|| {
                let mut out = vec![-1.; n + 2];
                distances(a, b, &mut out[1..n + 1]);
                add_scaled(&mut out[1..n + 1], b[0], -0.017);
                assert_eq!(&out[1..n + 1], reference);
                assert_eq!([out[0], out[n + 1]], [-1.; 2]);
            });
        }
    }

    #[test]
    fn interleaved_entropy_all_classes_and_tails() {
        let data: Vec<_> = (0..8195u32)
            .map(|i| match i % 5 {
                0 => u32::MAX,
                1 => i % 64,
                2 => 1 << (i % 32),
                3 => 0,
                _ => i.wrapping_mul(0x9e3779b9),
            })
            .collect();
        for n in (0..21).chain(8191..=8195) {
            let mut encoded = vec![0];
            encoded.extend(encode_u32_residuals(&data[..n]));
            tiers(|| {
                assert_eq!(decode_u32_residuals(&encoded[1..], n).unwrap(), data[..n]);
                assert_eq!(encode_u32_residuals(&data[..n]), encoded[1..]);
                assert_eq!(
                    decode_signed(&encoded[1..], n).unwrap(),
                    data[..n]
                        .iter()
                        .copied()
                        .map(crate::zigzag_decode)
                        .collect::<Vec<_>>()
                );
            });
        }
    }

    #[test]
    fn quaternion_packing_all_dropped_components_and_tails() {
        let cases = [
            Quat::IDENTITY,
            Quat::from_xyzw(-1., 0.2, 0.3, 0.4),
            Quat::from_xyzw(0., 1., 0., 0.),
            Quat::from_xyzw(-0.2, 0.3, 1., 0.),
            Quat::from_xyzw(0.5, -0.5, 0.5, -0.5),
        ];
        for size in [16, 18] {
            let mut bytes = vec![1];
            for i in 0..50 {
                bytes.extend([0; 12]);
                let q = cases[i % cases.len()];
                if size == 18 {
                    bytes.extend(q.pack_smallest3_48());
                } else {
                    bytes.extend(q.pack_smallest3_32());
                }
            }
            for n in 0..50 {
                let b = &bytes[1..1 + n * size];
                let mut reference = vec![JointTransform::default(); n];
                unpack_scalar(b, size, &mut reference);
                tiers(|| {
                    let mut out = vec![JointTransform::default(); n];
                    unpack(b, size, &mut out);
                    assert_eq!(out, reference);
                });
            }
        }
    }

    #[test]
    fn byte_exact_encoder_decisions_and_decoder() {
        let rig = synthetic_rig(19, false);
        let options = EncodeOptions::default();
        for n in [1, 7, 17, 32, 33] {
            let frames = synthetic_clip_frames(&rig, n, 30.);
            for (p, dct) in [
                (CodecProfile::LogMapRans, false),
                (CodecProfile::LogMapRans, true),
                (CodecProfile::Smallest3_48B, false),
                (CodecProfile::Smallest3_32B, false),
            ] {
                let mut reference = None;
                tiers(|| {
                    let (b, k) = encode_seek_block(
                        &rig,
                        &frames,
                        n,
                        p,
                        options.contract,
                        options.rot_tol_rad,
                        dct,
                    )
                    .unwrap();
                    let f = decode_seek_block(&b, 19, n, p).unwrap();
                    let actual = (b, k, f);
                    assert_eq!(&actual, reference.get_or_insert_with(|| actual.clone()));
                });
            }
        }
    }

    #[test]
    fn batch_fk_parent_composition_matches_scalar() {
        let rig = synthetic_rig(19, true);
        for n in [0, 1, 4, 7, 8, 16, 19, 33] {
            let frames = synthetic_clip_frames(&rig, n, 30.);
            let mut expected = vec![Mat4::IDENTITY; frames.len()];
            fk_scalar(&rig, &frames, &mut expected).unwrap();
            tiers(|| {
                let mut out = vec![Mat4::IDENTITY; frames.len()];
                rig.compute_fk_batch(&frames, &mut out).unwrap();
                assert_eq!(out, expected);
            });
        }
    }
}
