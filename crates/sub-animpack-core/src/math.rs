//! Pure `#![no_std]` quaternion, `so(3)` log/exp map, smallest-3 packing, and 4x4 matrix math.

use core::f32::consts::FRAC_1_SQRT_2;

/// Unit quaternion stored in `(x, y, z, w)` order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    #[inline]
    pub fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let len_sq = self.dot(self);
        if !len_sq.is_finite() || len_sq <= 1e-16 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / libm::sqrtf(len_sq);
        Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        }
    }

    #[inline]
    pub fn negate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: -self.w,
        }
    }

    /// Enforce hemisphere continuity relative to `prev` (`self · prev >= 0`).
    #[inline]
    pub fn align_to(self, prev: Self) -> Self {
        if self.dot(prev) < 0.0 {
            self.negate()
        } else {
            self
        }
    }

    #[inline]
    pub fn mul_quat(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    #[inline]
    pub fn rotate_vec(self, v: [f32; 3]) -> [f32; 3] {
        let qv = [self.x, self.y, self.z];
        let t = [
            2.0 * (qv[1] * v[2] - qv[2] * v[1]),
            2.0 * (qv[2] * v[0] - qv[0] * v[2]),
            2.0 * (qv[0] * v[1] - qv[1] * v[0]),
        ];
        [
            v[0] + self.w * t[0] + (qv[1] * t[2] - qv[2] * t[1]),
            v[1] + self.w * t[1] + (qv[2] * t[0] - qv[0] * t[2]),
            v[2] + self.w * t[2] + (qv[0] * t[1] - qv[1] * t[0]),
        ]
    }

    /// Map unit quaternion to `so(3)` rotation vector `r = theta * u` (`w >= 0` enforced).
    #[inline]
    pub fn to_log_map(self) -> [f32; 3] {
        let q = if self.w < 0.0 {
            self.normalize().negate()
        } else {
            self.normalize()
        };
        let sin_half = libm::sqrtf(q.x * q.x + q.y * q.y + q.z * q.z);
        let scale = if sin_half > 1e-6 {
            let theta = 2.0 * libm::atan2f(sin_half, q.w.max(0.0));
            theta / sin_half
        } else {
            // Smooth Taylor expansion near identity avoids 0/0.
            2.0 + (sin_half * sin_half) * (1.0 / 3.0)
        };
        [q.x * scale, q.y * scale, q.z * scale]
    }

    /// Map `so(3)` rotation vector `r` back to a unit quaternion.
    #[inline]
    pub fn from_log_map(r: [f32; 3]) -> Self {
        let norm_sq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        if norm_sq <= 1e-12 {
            let half = 0.5;
            return Self {
                x: r[0] * half,
                y: r[1] * half,
                z: r[2] * half,
                w: 1.0 - 0.125 * norm_sq,
            }
            .normalize();
        }
        let theta = libm::sqrtf(norm_sq);
        let half = 0.5 * theta;
        let (sin_half, cos_half) = libm::sincosf(half);
        let sinc_half = sin_half / theta;
        Self {
            x: r[0] * sinc_half,
            y: r[1] * sinc_half,
            z: r[2] * sinc_half,
            w: cos_half,
        }
        .normalize()
    }

    /// Shortest-arc spherical linear interpolation.
    #[inline]
    pub fn slerp(self, other: Self, t: f32) -> Self {
        let a = self.normalize();
        let mut b = other.normalize();
        let mut dot = a.dot(b);
        if dot < 0.0 {
            b = b.negate();
            dot = -dot;
        }
        if dot > 0.9995 {
            return Self {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                z: a.z + (b.z - a.z) * t,
                w: a.w + (b.w - a.w) * t,
            }
            .normalize();
        }
        let theta = libm::acosf(dot.clamp(-1.0, 1.0));
        let (sin_t, _) = libm::sincosf(theta);
        let wa = libm::sinf((1.0 - t) * theta) / sin_t;
        let wb = libm::sinf(t * theta) / sin_t;
        Self {
            x: a.x * wa + b.x * wb,
            y: a.y * wa + b.y * wb,
            z: a.z * wa + b.z * wb,
            w: a.w * wa + b.w * wb,
        }
        .normalize()
    }

    /// Pack into smallest-3 encoding (14 bits/component -> 6 bytes).
    pub fn pack_smallest3_48(self) -> [u8; 6] {
        let q = self.normalize();
        let comps = [q.x, q.y, q.z, q.w];
        let mut drop_idx = 0usize;
        let mut max_abs = libm::fabsf(comps[0]);
        for (i, &c) in comps.iter().enumerate().skip(1) {
            let a = libm::fabsf(c);
            if a > max_abs {
                max_abs = a;
                drop_idx = i;
            }
        }
        let sign = if comps[drop_idx] < 0.0 { -1.0 } else { 1.0 };
        let scale = 16383.0f32;
        let mut qvals = [0u64; 3];
        let mut out_i = 0usize;
        for (i, &c) in comps.iter().enumerate() {
            if i == drop_idx {
                continue;
            }
            let norm = (((c * sign) / FRAC_1_SQRT_2) * 0.5 + 0.5).clamp(0.0, 1.0);
            qvals[out_i] = libm::roundf(norm * scale) as u64;
            out_i += 1;
        }
        // 2-bit drop index + 3 * 14-bit components = 44 bits in low bytes of 6-byte LE array.
        let packed: u64 = (drop_idx as u64) | (qvals[0] << 2) | (qvals[1] << 16) | (qvals[2] << 30);
        let b = packed.to_le_bytes();
        [b[0], b[1], b[2], b[3], b[4], b[5]]
    }

    /// Unpack smallest-3 48-bit (14-bit/component) encoding.
    pub fn unpack_smallest3_48(bytes: [u8; 6]) -> Self {
        let packed = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], 0, 0,
        ]);
        let drop_idx = (packed & 3) as usize;
        let inv = 1.0 / 16383.0f32;
        let vals = [
            (((packed >> 2) & 0x3FFF) as f32 * inv * 2.0 - 1.0) * FRAC_1_SQRT_2,
            (((packed >> 16) & 0x3FFF) as f32 * inv * 2.0 - 1.0) * FRAC_1_SQRT_2,
            (((packed >> 30) & 0x3FFF) as f32 * inv * 2.0 - 1.0) * FRAC_1_SQRT_2,
        ];
        let rem_sq = (1.0 - (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])).max(0.0);
        let dropped = libm::sqrtf(rem_sq);
        let mut out = [0.0f32; 4];
        let mut src = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            if i == drop_idx {
                *slot = dropped;
            } else {
                *slot = vals[src];
                src += 1;
            }
        }
        Self::from_xyzw(out[0], out[1], out[2], out[3]).normalize()
    }

    /// Pack into smallest-3 32-bit encoding (10 bits/component -> 4 bytes).
    pub fn pack_smallest3_32(self) -> [u8; 4] {
        let q = self.normalize();
        let comps = [q.x, q.y, q.z, q.w];
        let mut drop_idx = 0usize;
        let mut max_abs = libm::fabsf(comps[0]);
        for (i, &c) in comps.iter().enumerate().skip(1) {
            let a = libm::fabsf(c);
            if a > max_abs {
                max_abs = a;
                drop_idx = i;
            }
        }
        let sign = if comps[drop_idx] < 0.0 { -1.0 } else { 1.0 };
        let scale = 1023.0f32;
        let mut qvals = [0u32; 3];
        let mut out_i = 0usize;
        for (i, &c) in comps.iter().enumerate() {
            if i == drop_idx {
                continue;
            }
            let norm = (((c * sign) / FRAC_1_SQRT_2) * 0.5 + 0.5).clamp(0.0, 1.0);
            qvals[out_i] = libm::roundf(norm * scale) as u32;
            out_i += 1;
        }
        let packed = (drop_idx as u32) | (qvals[0] << 2) | (qvals[1] << 12) | (qvals[2] << 22);
        packed.to_le_bytes()
    }

    /// Unpack smallest-3 32-bit (10-bit/component) encoding.
    pub fn unpack_smallest3_32(bytes: [u8; 4]) -> Self {
        let packed = u32::from_le_bytes(bytes);
        let drop_idx = (packed & 3) as usize;
        let inv = 1.0 / 1023.0f32;
        let vals = [
            (((packed >> 2) & 0x03FF) as f32 * inv * 2.0 - 1.0) * FRAC_1_SQRT_2,
            (((packed >> 12) & 0x03FF) as f32 * inv * 2.0 - 1.0) * FRAC_1_SQRT_2,
            (((packed >> 22) & 0x03FF) as f32 * inv * 2.0 - 1.0) * FRAC_1_SQRT_2,
        ];
        let rem_sq = (1.0 - (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])).max(0.0);
        let dropped = libm::sqrtf(rem_sq);
        let mut out = [0.0f32; 4];
        let mut src = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            if i == drop_idx {
                *slot = dropped;
            } else {
                *slot = vals[src];
                src += 1;
            }
        }
        Self::from_xyzw(out[0], out[1], out[2], out[3]).normalize()
    }

    /// Convert quaternion and translation to column-major 4x4 affine matrix.
    pub fn to_mat4(self, t: [f32; 3]) -> Mat4 {
        let q = self.normalize();
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;
        Mat4 {
            cols: [
                [1.0 - (yy + zz), xy + wz, xz - wy, 0.0],
                [xy - wz, 1.0 - (xx + zz), yz + wx, 0.0],
                [xz + wy, yz - wx, 1.0 - (xx + yy), 0.0],
                [t[0], t[1], t[2], 1.0],
            ],
        }
    }
}

/// Column-major `4x4` matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    #[inline]
    pub fn mul_mat(self, rhs: Self) -> Self {
        let mut cols = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                cols[c][r] = self.cols[0][r] * rhs.cols[c][0]
                    + self.cols[1][r] * rhs.cols[c][1]
                    + self.cols[2][r] * rhs.cols[c][2]
                    + self.cols[3][r] * rhs.cols[c][3];
            }
        }
        Self { cols }
    }

    #[inline]
    pub fn translation(self) -> [f32; 3] {
        [self.cols[3][0], self.cols[3][1], self.cols[3][2]]
    }
}

#[inline]
pub fn zigzag_encode(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
pub fn zigzag_decode(z: u32) -> i32 {
    ((z >> 1) as i32) ^ (-((z & 1) as i32))
}

#[inline]
pub fn vec3_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    libm::sqrtf(dx * dx + dy * dy + dz * dz)
}

#[inline]
pub fn vec3_lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
