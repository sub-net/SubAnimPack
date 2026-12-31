//! Bit-exact 4-way 16-bit-renorm interleaved rANS entropy coder (`PROB_BITS = 12`,
//! `PROB_SCALE = 4096`) with symbol-class/extra-bit coding for quantized curve residuals.

use alloc::vec;
use alloc::vec::Vec;

use crate::AnimError;

pub const PROB_BITS: u32 = 12;
pub const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
pub const RANS_L: u32 = 1 << 16;
pub const NUM_CLASSES: usize = 80; // 0..63 literal, 64..79 exponent

#[inline]
fn split_class(v: u32) -> (u8, u8, u32) {
    if v < 64 {
        (v as u8, 0, 0)
    } else {
        let bits = 32 - v.leading_zeros();
        let extra_bits = (bits - 1).min(31);
        let class = (64 + (extra_bits.saturating_sub(6)).min(15)) as u8;
        let payload_bits = if class == 79 { 32 } else { extra_bits };
        let extra = if payload_bits == 32 {
            v
        } else {
            v & ((1u32 << payload_bits) - 1)
        };
        (class, payload_bits as u8, extra)
    }
}

#[inline]
fn join_class(class: u8, extra: u32) -> (u8, u32) {
    if class < 64 {
        (0, u32::from(class))
    } else if class == 79 {
        (32, extra)
    } else {
        let extra_bits = u32::from(class - 64) + 6;
        (extra_bits as u8, (1u32 << extra_bits) | extra)
    }
}

#[inline]
fn extra_bit_count(class: u8) -> u8 {
    if class < 64 {
        0
    } else if class == 79 {
        32
    } else {
        class - 64 + 6
    }
}

fn build_normalized_freqs(symbols: &[u8]) -> [u16; NUM_CLASSES] {
    let mut raw = [0u64; NUM_CLASSES];
    for &s in symbols {
        raw[s as usize] += 1;
    }
    let total = symbols.len() as u64;
    let mut freqs = [0u16; NUM_CLASSES];
    if total == 0 {
        freqs[0] = PROB_SCALE as u16;
        return freqs;
    }
    let mut assigned = 0u32;
    let mut max_idx = 0usize;
    let mut max_val = 0u64;
    for i in 0..NUM_CLASSES {
        if raw[i] > 0 {
            let scaled = ((raw[i] * u64::from(PROB_SCALE)) / total).max(1) as u32;
            freqs[i] = scaled as u16;
            assigned += scaled;
            if raw[i] > max_val {
                max_val = raw[i];
                max_idx = i;
            }
        }
    }
    if assigned < PROB_SCALE {
        freqs[max_idx] = (u32::from(freqs[max_idx]) + (PROB_SCALE - assigned)) as u16;
    } else if assigned > PROB_SCALE {
        let mut excess = assigned - PROB_SCALE;
        // Trim excess cleanly from the largest bins while keeping non-zero symbols >= 1.
        while excess > 0 {
            let mut best = max_idx;
            let mut best_f = 0u16;
            for (i, &f) in freqs.iter().enumerate() {
                if f > best_f {
                    best_f = f;
                    best = i;
                }
            }
            if best_f <= 1 {
                break;
            }
            let take = excess.min(u32::from(best_f - 1));
            freqs[best] -= take as u16;
            excess -= take;
        }
    }
    freqs
}

/// Encode `u32` ZigZag residuals using 4-way 16-bit-renorm interleaved rANS + packed extra bits.
pub fn encode_u32_residuals(values: &[u32]) -> Vec<u8> {
    let n = values.len();
    let mut classes = Vec::with_capacity(n);
    let mut extra_buf = Vec::new();
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;

    for &v in values {
        let (cls, nbits, extra) = split_class(v);
        classes.push(cls);
        if nbits > 0 {
            bit_acc |= u64::from(extra) << bit_cnt;
            bit_cnt += u32::from(nbits);
            while bit_cnt >= 8 {
                extra_buf.push((bit_acc & 0xFF) as u8);
                bit_acc >>= 8;
                bit_cnt -= 8;
            }
        }
    }
    if bit_cnt > 0 {
        extra_buf.push((bit_acc & 0xFF) as u8);
    }

    let freqs = build_normalized_freqs(&classes);
    let mut cdf = [0u16; NUM_CLASSES + 1];
    for i in 0..NUM_CLASSES {
        cdf[i + 1] = cdf[i] + freqs[i];
    }

    // Encode in reverse so decoder reads forward.
    let mut states = [RANS_L; 4];
    let mut rans_words: Vec<u16> = Vec::new();
    for i in (0..n).rev() {
        let lane = i & 3;
        let sym = classes[i] as usize;
        let freq = u32::from(freqs[sym]);
        let start = u32::from(cdf[sym]);
        let x_max = u64::from((RANS_L >> PROB_BITS) << 16) * u64::from(freq);
        let mut x = states[lane];
        if u64::from(x) >= x_max {
            rans_words.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        states[lane] = ((x / freq) << PROB_BITS) + (x % freq) + start;
    }
    rans_words.reverse();

    // Compact frequency header: u32 count, u8 active_syms, (sym, freq_u16)*active,
    // 4 x u32 final states, u32 rans_word_count, u32 extra_len, words, extra.
    let active: Vec<(u8, u16)> = freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(i, &f)| (i as u8, f))
        .collect();

    let mut out = Vec::with_capacity(
        4 + 1 + active.len() * 3 + 16 + 8 + rans_words.len() * 2 + extra_buf.len(),
    );
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.push(active.len() as u8);
    for (sym, freq) in active {
        out.push(sym);
        out.extend_from_slice(&freq.to_le_bytes());
    }
    for s in states {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.extend_from_slice(&(rans_words.len() as u32).to_le_bytes());
    out.extend_from_slice(&(extra_buf.len() as u32).to_le_bytes());
    for w in rans_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&extra_buf);
    out
}

/// Decode `expected_count` `u32` ZigZag residuals from an interleaved rANS stream.
pub fn decode_u32_residuals(bytes: &[u8], expected_count: usize) -> Result<Vec<u32>, AnimError> {
    decode_residuals(
        bytes,
        expected_count,
        |v| v,
        |classes, out| {
            for (c, v) in classes.iter().zip(out) {
                *v = u32::from(*c);
            }
        },
    )
}

pub(crate) fn decode_signed(bytes: &[u8], expected_count: usize) -> Result<Vec<i32>, AnimError> {
    decode_residuals(
        bytes,
        expected_count,
        crate::zigzag_decode,
        crate::simd::signed_literals,
    )
}

fn decode_residuals<T: Copy + Default>(
    bytes: &[u8],
    expected_count: usize,
    convert: impl Fn(u32) -> T,
    literals: impl Fn(&[u8], &mut [T]),
) -> Result<Vec<T>, AnimError> {
    if bytes.len() < 5 {
        return Err(AnimError::TruncatedInput);
    }
    let n = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if n != expected_count {
        return Err(AnimError::CorruptStream("rANS symbol count mismatch"));
    }
    if n > 6 * crate::MAX_JOINTS * 256 {
        return Err(AnimError::AllocationLimit);
    }
    let active_len = bytes[4] as usize;
    let mut pos = 5usize;
    let mut freqs = [0u16; NUM_CLASSES];
    let mut sum = 0u32;
    for _ in 0..active_len {
        if pos + 3 > bytes.len() {
            return Err(AnimError::TruncatedInput);
        }
        let sym = bytes[pos] as usize;
        let f = u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]);
        pos += 3;
        if sym >= NUM_CLASSES || f == 0 || freqs[sym] != 0 {
            return Err(AnimError::CorruptStream("invalid rANS symbol frequency"));
        }
        freqs[sym] = f;
        sum += u32::from(f);
    }
    if sum != PROB_SCALE {
        return Err(AnimError::CorruptStream(
            "rANS frequencies do not sum to 4096",
        ));
    }
    if pos + 24 > bytes.len() {
        return Err(AnimError::TruncatedInput);
    }
    let mut states = [0u32; 4];
    for slot in &mut states {
        *slot = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        pos += 4;
    }
    if states.iter().any(|&s| s < RANS_L) {
        return Err(AnimError::CorruptStream("invalid rANS state"));
    }
    let word_cnt =
        u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
    pos += 4;
    let extra_len =
        u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
    pos += 4;

    let words_bytes = word_cnt.checked_mul(2).ok_or(AnimError::AllocationLimit)?;
    let extra_start = pos
        .checked_add(words_bytes)
        .ok_or(AnimError::TruncatedInput)?;
    let extra_end = extra_start
        .checked_add(extra_len)
        .ok_or(AnimError::TruncatedInput)?;
    if extra_end != bytes.len() {
        return Err(AnimError::CorruptStream("rANS stream length mismatch"));
    }

    let mut start = 0usize;
    let mut lut = [0u32; PROB_SCALE as usize];
    for (sym, &freq) in freqs.iter().enumerate() {
        if freq != 0 {
            let end = start + freq as usize;
            lut[start..end].fill(((sym as u32) << 24) | (u32::from(freq - 1) << 12) | start as u32);
            start = end;
        }
    }
    let mut words = bytes[pos..extra_start].as_chunks::<2>().0.iter();
    let mut classes = vec![0u8; n];
    crate::simd::rans_classes(&mut states, &lut, &mut words, &mut classes)?;
    if words.len() != 0 || states != [RANS_L; 4] {
        return Err(AnimError::CorruptStream(
            "unused words or invalid terminal state",
        ));
    }
    // Reconstruct extra bits in forward order.
    let extra_bytes = &bytes[extra_start..extra_end];
    let mut epos = 0usize;
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;
    // Expand literal classes in parallel. Patch exponent classes only.
    let mut out = vec![T::default(); n];
    literals(&classes, &mut out);
    for (i, &cls) in classes.iter().enumerate() {
        if cls < 64 {
            continue;
        }
        let need = u32::from(extra_bit_count(cls));
        while bit_cnt < need {
            if epos >= extra_bytes.len() {
                return Err(AnimError::TruncatedInput);
            }
            bit_acc |= u64::from(extra_bytes[epos]) << bit_cnt;
            epos += 1;
            bit_cnt += 8;
        }
        let extra = if need == 32 {
            (bit_acc & 0xFFFF_FFFF) as u32
        } else if need == 0 {
            0
        } else {
            (bit_acc & ((1u64 << need) - 1)) as u32
        };
        if need > 0 {
            bit_acc >>= need;
            bit_cnt -= need;
        }
        let (_, val) = join_class(cls, extra);
        out[i] = convert(val);
    }
    if epos != extra_len || bit_acc != 0 {
        return Err(AnimError::CorruptStream("unused extra bits"));
    }
    Ok(out)
}
