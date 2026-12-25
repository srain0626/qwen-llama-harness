//! GGUF/GGML quantization block layouts, activation quantizers, dequantization,
//! and AVX2+FMA / scalar fused dot-product kernels matching ggml-common.h & ggml-quants.c.

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ4NL = 20,
    IQ4XS = 23,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            20 => Some(Self::IQ4NL),
            23 => Some(Self::IQ4XS),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ4XS => "IQ4_XS",
            Self::BF16 => "BF16",
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q4K | Self::Q5K | Self::Q6K | Self::IQ4XS => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ4NL => 18,
            Self::IQ4XS => 136,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let bl = self.block_elements();
        let nb = (cols + bl - 1) / bl;
        nb * self.block_bytes()
    }

    pub fn spirv_id(self) -> u32 {
        self as u32
    }
}

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) as u32) << 31;
    let e = ((bits >> 10) & 0x1f) as u32;
    let m = (bits & 0x03ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut mm = m;
        let mut ee = 0i32;
        while (mm & 0x0400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        let exp = (127 - 15 + 1 + ee) as u32;
        return f32::from_bits(s | (exp << 23) | ((mm & 0x03ff) << 13));
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x007f_ffff;
    if e == 255 {
        return s | if m != 0 { 0x7e00 } else { 0x7c00 };
    }
    let exp = e - 127 + 15;
    if exp >= 31 {
        return s | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return s;
        }
        let mant = (m | 0x0080_0000) >> (1 - exp);
        return s | (((mant + 0x1000) >> 13) as u16);
    }
    s | ((exp as u16) << 10) | (((m + 0x1000) >> 13) as u16)
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn rd_f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(rd_u16(b, off))
}

#[inline(always)]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// ---------------------------------------------------------------------------
// Activation quantizers (quantize once per token for all rows!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; 32],
}

pub fn quantize_f32_to_q8_0(x: &[f32], out: &mut Vec<BlockQ8_0>) {
    out.clear();
    let nb = (x.len() + 31) / 32;
    out.reserve(nb);
    for i in 0..nb {
        let start = i * 32;
        let end = (start + 32).min(x.len());
        let mut amax = 0.0f32;
        for &v in &x[start..end] {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for (j, &v) in x[start..end].iter().enumerate() {
            qs[j] = (v * id).round().clamp(-127.0, 127.0) as i8;
        }
        out.push(BlockQ8_0 { d, qs });
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

#[allow(dead_code)]
pub fn quantize_f32_to_q8_k(x: &[f32], out: &mut Vec<BlockQ8K>) {
    out.clear();
    let nb = (x.len() + 255) / 256;
    out.reserve(nb);
    for i in 0..nb {
        let start = i * 256;
        let end = (start + 256).min(x.len());
        let mut amax = 0.0f32;
        for &v in &x[start..end] {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let iscale = if amax != 0.0 { -127.0 / amax } else { 0.0 };
        let d = if iscale != 0.0 { 1.0 / iscale } else { 0.0 };
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for (j, &v) in x[start..end].iter().enumerate() {
            let q = (v * iscale).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            bsums[j / 16] += q as i16;
        }
        out.push(BlockQ8K { d, qs, bsums });
    }
}

// ---------------------------------------------------------------------------
// Exact dequantization
// ---------------------------------------------------------------------------

pub fn dequantize_row(qtype: GgmlType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    match qtype {
        GgmlType::F32 => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = rd_f32(src, i * 4);
            }
        }
        GgmlType::F16 => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = rd_f16(src, i * 2);
            }
        }
        GgmlType::BF16 => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = bf16_to_f32(rd_u16(src, i * 2));
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let base = i * 32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[base + j] = ((q & 0x0f) as i32 - 8) as f32 * d;
                    out[base + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 20..i * 20 + 20];
                let d = rd_f16(blk, 0);
                let m = rd_f16(blk, 2);
                let base = i * 32;
                for j in 0..16 {
                    let q = blk[4 + j];
                    out[base + j] = (q & 0x0f) as f32 * d + m;
                    out[base + j + 16] = (q >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 34..i * 34 + 34];
                let d = rd_f16(blk, 0);
                let base = i * 32;
                for j in 0..32 {
                    out[base + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 144..i * 144 + 144];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut y = i * 256;
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let mm1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let mm2 = dmin * m2 as f32;
                    let q = &qs[j * 32..j * 32 + 32];
                    for l in 0..32 {
                        out[y + l] = d1 * (q[l] & 0x0f) as f32 - mm1;
                        out[y + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
                    }
                    y += 64;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 176..i * 176 + 176];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut y = i * 256;
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let mm1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let mm2 = dmin * m2 as f32;
                    let ql = &qs[j * 32..j * 32 + 32];
                    for l in 0..32 {
                        let q1 = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q2 = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[y + l] = d1 * q1 as f32 - mm1;
                        out[y + 32 + l] = d2 * q2 as f32 - mm2;
                    }
                    y += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 210..i * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                let mut y = i * 256;
                for half in 0..2 {
                    let ql_h = &ql[half * 64..half * 64 + 64];
                    let qh_h = &qh[half * 32..half * 32 + 32];
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        out[y + l] = d * (sc_h[is] as i8) as f32 * q1 as f32;
                        out[y + l + 32] = d * (sc_h[is + 2] as i8) as f32 * q2 as f32;
                        out[y + l + 64] = d * (sc_h[is + 4] as i8) as f32 * q3 as f32;
                        out[y + l + 96] = d * (sc_h[is + 6] as i8) as f32 * q4 as f32;
                    }
                    y += 128;
                }
            }
        }
        GgmlType::IQ4NL => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let base = i * 32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[base + j] = d * KVALUES_IQ4NL[(q & 0x0f) as usize] as f32;
                    out[base + j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::IQ4XS => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 136..i * 136 + 136];
                let d = rd_f16(blk, 0);
                let scales_h = rd_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let base = i * 256 + ib * 32;
                    for j in 0..16 {
                        out[base + j] = dl * KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32;
                        out[base + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused quantized dot products (AVX2+FMA runtime dispatch + scalar fallback)
// ---------------------------------------------------------------------------

#[inline]
pub fn vec_dot_row(
    qtype: GgmlType,
    row: &[u8],
    x_f32: &[f32],
    x_q8_0: &[BlockQ8_0],
    cols: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_row_avx2(qtype, row, x_f32, x_q8_0, cols) };
        }
    }
    vec_dot_row_scalar(qtype, row, x_f32, x_q8_0, cols)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let p = row.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let mut i = 0usize;
    while i + 8 <= cols {
        let a = _mm256_loadu_ps(p.add(i));
        let b = _mm256_loadu_ps(xp.add(i));
        acc = _mm256_fmadd_ps(a, b, acc);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc);
    while i < cols {
        sum += *p.add(i) * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_i32_avx2(s32: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(s32, 1);
    let lo = _mm256_castsi256_si128(s32);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0b10_11_00_01);
    let s2 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(s2, 0b01_00_11_10);
    _mm_cvtsi128_si32(_mm_add_epi32(s2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_vec_avx2(va: std::arch::x86_64::__m256i, vb: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(va, va);
    let sy = _mm256_sign_epi8(vb, va);
    let prod = _mm256_maddubs_epi16(ax, sy);
    let s32 = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    hsum_i32_avx2(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_i8_32(a: *const i8, b: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let va = _mm256_loadu_si256(a as *const __m256i);
    let vb = _mm256_loadu_si256(b as *const __m256i);
    dot_i8_vec_avx2(va, vb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u8_i8_32(vu: std::arch::x86_64::__m256i, vb: std::arch::x86_64::__m256i) -> (i32, i32) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let prod = _mm256_maddubs_epi16(vu, vb);
    let psum = hsum_i32_avx2(_mm256_madd_epi16(prod, ones16));
    let xsum16 = _mm256_maddubs_epi16(ones8, vb);
    let xsum = hsum_i32_avx2(_mm256_madd_epi16(xsum16, ones16));
    (psum, xsum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_i8_halves(va: std::arch::x86_64::__m256i, vb: std::arch::x86_64::__m256i) -> (i32, i32) {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(va, va);
    let sy = _mm256_sign_epi8(vb, va);
    let prod = _mm256_maddubs_epi16(ax, sy);
    let s32 = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    let lo = _mm256_castsi256_si128(s32);
    let hi = _mm256_extracti128_si256(s32, 1);
    let hsum128 = |v: __m128i| -> i32 {
        let s1 = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01));
        _mm_cvtsi128_si32(_mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10)))
    };
    (hsum128(lo), hsum128(hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_row_avx2(
    qtype: GgmlType,
    row: &[u8],
    x_f32: &[f32],
    x_q8_0: &[BlockQ8_0],
    cols: usize,
) -> f32 {
    use std::arch::x86_64::*;
    match qtype {
        GgmlType::F32 => dot_f32_avx2(row, x_f32, cols),
        GgmlType::Q8_0 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = row.as_ptr().add(i * 34);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let isum = dot_i8_i8_32(blk.add(2) as *const i8, x_q8_0[i].qs.as_ptr());
                sum += d * x_q8_0[i].d * isum as f32;
            }
            sum
        }
        GgmlType::Q4_0 => {
            let nb = cols / 32;
            let mask = _mm_set1_epi8(0x0f);
            let off8 = _mm256_set1_epi8(8);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = row.as_ptr().add(i * 18);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let qs16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let lo = _mm_and_si128(qs16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask);
                let q32 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), off8);
                let vb = _mm256_loadu_si256(x_q8_0[i].qs.as_ptr() as *const __m256i);
                sum += d * x_q8_0[i].d * dot_i8_vec_avx2(q32, vb) as f32;
            }
            sum
        }
        GgmlType::IQ4NL => {
            let nb = cols / 32;
            let mask = _mm_set1_epi8(0x0f);
            let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = row.as_ptr().add(i * 18);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let qs16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let lo = _mm_and_si128(qs16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask);
                let w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                let vb = _mm256_loadu_si256(x_q8_0[i].qs.as_ptr() as *const __m256i);
                sum += d * x_q8_0[i].d * dot_i8_vec_avx2(w32, vb) as f32;
            }
            sum
        }
        GgmlType::IQ4XS => {
            let nb = cols / 256;
            let mask = _mm_set1_epi8(0x0f);
            let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 136..i * 136 + 136];
                let d = rd_f16(blk, 0);
                let scales_h = rd_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = blk.as_ptr().add(8);
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qs16 = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
                    let lo = _mm_and_si128(qs16, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask);
                    let w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                    let xb = &x_q8_0[i * 8 + ib];
                    let vb = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
                    sum += dl * xb.d * dot_i8_vec_avx2(w32, vb) as f32;
                }
            }
            sum
        }
        GgmlType::Q4K => {
            let nb = cols / 256;
            let mask32 = _mm256_set1_epi8(0x0f);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 144..i * 144 + 144];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = blk.as_ptr().add(16);
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q32 = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
                    let lo = _mm256_and_si256(q32, mask32);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask32);
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let (p1, s1) = dot_u8_i8_32(lo, _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i));
                    let (p2, s2) = dot_u8_i8_32(hi, _mm256_loadu_si256(xb2.qs.as_ptr() as *const __m256i));
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                }
            }
            sum
        }
        GgmlType::Q5K => {
            let nb = cols / 256;
            let mask32 = _mm256_set1_epi8(0x0f);
            let zero = _mm256_setzero_si256();
            let bit16 = _mm256_set1_epi8(16);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 176..i * 176 + 176];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh32 = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
                let qs = blk.as_ptr().add(48);
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q32 = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
                    let h1_nz = _mm256_cmpeq_epi8(_mm256_and_si256(qh32, _mm256_set1_epi8(u1 as i8)), zero);
                    let h2_nz = _mm256_cmpeq_epi8(_mm256_and_si256(qh32, _mm256_set1_epi8(u2 as i8)), zero);
                    let lo = _mm256_or_si256(_mm256_and_si256(q32, mask32), _mm256_andnot_si256(h1_nz, bit16));
                    let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q32, 4), mask32), _mm256_andnot_si256(h2_nz, bit16));
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let (p1, s1) = dot_u8_i8_32(lo, _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i));
                    let (p2, s2) = dot_u8_i8_32(hi, _mm256_loadu_si256(xb2.qs.as_ptr() as *const __m256i));
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            sum
        }
        GgmlType::Q6K => {
            let nb = cols / 256;
            let mask4 = _mm256_set1_epi8(0x0f);
            let mask2 = _mm256_set1_epi8(0x03);
            let off32 = _mm256_set1_epi8(32);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 210..i * 210 + 210];
                let ql = blk.as_ptr();
                let qh = blk.as_ptr().add(128);
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                for half in 0..2 {
                    let ql0 = _mm256_loadu_si256(ql.add(half * 64) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i);
                    let qhv = _mm256_loadu_si256(qh.add(half * 32) as *const __m256i);
                    let q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, mask4), _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4)), off32);
                    let q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4)), off32);
                    let q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4)), off32);
                    let q4 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4)), off32);
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    let b0 = &x_q8_0[i * 8 + half * 4];
                    let b1 = &x_q8_0[i * 8 + half * 4 + 1];
                    let b2 = &x_q8_0[i * 8 + half * 4 + 2];
                    let b3 = &x_q8_0[i * 8 + half * 4 + 3];
                    let (a0, c0) = dot_i8_i8_halves(q1, _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i));
                    let (a1, c1) = dot_i8_i8_halves(q2, _mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i));
                    let (a2, c2) = dot_i8_i8_halves(q3, _mm256_loadu_si256(b2.qs.as_ptr() as *const __m256i));
                    let (a3, c3) = dot_i8_i8_halves(q4, _mm256_loadu_si256(b3.qs.as_ptr() as *const __m256i));
                    let p0 = (sc_h[0] as i8) as f32 * a0 as f32 + (sc_h[1] as i8) as f32 * c0 as f32;
                    let p1 = (sc_h[2] as i8) as f32 * a1 as f32 + (sc_h[3] as i8) as f32 * c1 as f32;
                    let p2 = (sc_h[4] as i8) as f32 * a2 as f32 + (sc_h[5] as i8) as f32 * c2 as f32;
                    let p3 = (sc_h[6] as i8) as f32 * a3 as f32 + (sc_h[7] as i8) as f32 * c3 as f32;
                    sum += d * (p0 * b0.d + p1 * b1.d + p2 * b2.d + p3 * b3.d);
                }
            }
            sum
        }
        _ => vec_dot_row_scalar(qtype, row, x_f32, x_q8_0, cols),
    }
}

pub fn vec_dot_row_scalar(
    qtype: GgmlType,
    row: &[u8],
    x_f32: &[f32],
    x_q8_0: &[BlockQ8_0],
    cols: usize,
) -> f32 {
    match qtype {
        GgmlType::F32 => {
            let mut sum = 0.0f32;
            for i in 0..cols {
                sum += rd_f32(row, i * 4) * x_f32[i];
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for i in 0..cols {
                sum += rd_f16(row, i * 2) * x_f32[i];
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for i in 0..cols {
                sum += bf16_to_f32(rd_u16(row, i * 2)) * x_f32[i];
            }
            sum
        }
        GgmlType::Q4_0 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    isum += ((q & 0x0f) as i32 - 8) * xb.qs[j] as i32;
                    isum += ((q >> 4) as i32 - 8) * xb.qs[j + 16] as i32;
                }
                sum += d * xb.d * isum as f32;
            }
            sum
        }
        GgmlType::Q4_1 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 20..i * 20 + 20];
                let d = rd_f16(blk, 0);
                let m = rd_f16(blk, 2);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                let mut qsum = 0i32;
                for j in 0..16 {
                    let q = blk[4 + j];
                    let x0 = xb.qs[j] as i32;
                    let x1 = xb.qs[j + 16] as i32;
                    isum += (q & 0x0f) as i32 * x0 + (q >> 4) as i32 * x1;
                    qsum += x0 + x1;
                }
                sum += (d * isum as f32 + m * qsum as f32) * xb.d;
            }
            sum
        }
        GgmlType::Q8_0 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 34..i * 34 + 34];
                let d = rd_f16(blk, 0);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                for j in 0..32 {
                    isum += (blk[2 + j] as i8) as i32 * xb.qs[j] as i32;
                }
                sum += d * xb.d * isum as f32;
            }
            sum
        }
        GgmlType::Q4K => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 144..i * 144 + 144];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q = &qs[j * 32..j * 32 + 32];
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let mut p1 = 0i32;
                    let mut s1 = 0i32;
                    let mut p2 = 0i32;
                    let mut s2 = 0i32;
                    for l in 0..32 {
                        let x1 = xb1.qs[l] as i32;
                        let x2 = xb2.qs[l] as i32;
                        p1 += (q[l] & 0x0f) as i32 * x1;
                        s1 += x1;
                        p2 += (q[l] >> 4) as i32 * x2;
                        s2 += x2;
                    }
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                }
            }
            sum
        }
        GgmlType::Q5K => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 176..i * 176 + 176];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let ql = &qs[j * 32..j * 32 + 32];
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let mut p1 = 0i32;
                    let mut s1 = 0i32;
                    let mut p2 = 0i32;
                    let mut s2 = 0i32;
                    for l in 0..32 {
                        let q1 = (ql[l] & 0x0f) as i32 + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q2 = (ql[l] >> 4) as i32 + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        let x1 = xb1.qs[l] as i32;
                        let x2 = xb2.qs[l] as i32;
                        p1 += q1 * x1;
                        s1 += x1;
                        p2 += q2 * x2;
                        s2 += x2;
                    }
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            sum
        }
        GgmlType::Q6K => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 210..i * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                for half in 0..2 {
                    let ql_h = &ql[half * 64..half * 64 + 64];
                    let qh_h = &qh[half * 32..half * 32 + 32];
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    let b0 = &x_q8_0[i * 8 + half * 4];
                    let b1 = &x_q8_0[i * 8 + half * 4 + 1];
                    let b2 = &x_q8_0[i * 8 + half * 4 + 2];
                    let b3 = &x_q8_0[i * 8 + half * 4 + 3];
                    let mut p0 = 0.0f32;
                    let mut p1 = 0.0f32;
                    let mut p2 = 0.0f32;
                    let mut p3 = 0.0f32;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        p0 += (sc_h[is] as i8) as f32 * (q1 * b0.qs[l] as i32) as f32;
                        p1 += (sc_h[is + 2] as i8) as f32 * (q2 * b1.qs[l] as i32) as f32;
                        p2 += (sc_h[is + 4] as i8) as f32 * (q3 * b2.qs[l] as i32) as f32;
                        p3 += (sc_h[is + 6] as i8) as f32 * (q4 * b3.qs[l] as i32) as f32;
                    }
                    sum += d * (p0 * b0.d + p1 * b1.d + p2 * b2.d + p3 * b3.d);
                }
            }
            sum
        }
        GgmlType::IQ4NL => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    isum += KVALUES_IQ4NL[(q & 0x0f) as usize] as i32 * xb.qs[j] as i32;
                    isum += KVALUES_IQ4NL[(q >> 4) as usize] as i32 * xb.qs[j + 16] as i32;
                }
                sum += d * xb.d * isum as f32;
            }
            sum
        }
        GgmlType::IQ4XS => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 136..i * 136 + 136];
                let d = rd_f16(blk, 0);
                let scales_h = rd_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let xb = &x_q8_0[i * 8 + ib];
                    let mut isum = 0i32;
                    for j in 0..16 {
                        isum += KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32 * xb.qs[j] as i32;
                        isum += KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32 * xb.qs[j + 16] as i32;
                    }
                    sum += dl * xb.d * isum as f32;
                }
            }
            sum
        }
    }
}

#[cfg(test)]
pub fn pack_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len() % 32 == 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for chunk in src.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in chunk {
            out.push(((v * id).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_vec_dot_accuracy() {
        for cols in [256usize, 2048usize] {
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.8).collect();
        let w: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.29).cos()) * 0.5).collect();
        let mut xq = Vec::new();
        quantize_f32_to_q8_0(&x, &mut xq);

        // F32 exact
        let mut w_f32 = Vec::new();
        for &v in &w {
            w_f32.extend_from_slice(&v.to_le_bytes());
        }
        let ref_dot: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((vec_dot_row(GgmlType::F32, &w_f32, &x, &xq, cols) - ref_dot).abs() < 1e-3);

        // Q8_0
        let w_q8 = pack_q8_0(&w);
        let mut deq = vec![0.0f32; cols];
        dequantize_row(GgmlType::Q8_0, &w_q8, &mut deq);
        let deq_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((vec_dot_row(GgmlType::Q8_0, &w_q8, &x, &xq, cols) - deq_dot).abs() < 0.2);

        // Q4_0, Q4_1, Q4K, Q5K, Q6K, IQ4NL, IQ4XS, F16, BF16 synthetic block dequant vs vec_dot consistency
        let mut rng = 0x1234_5678u32;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as u8
        };
        for qt in [
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::F16,
            GgmlType::BF16,
        ] {
            let mut raw = vec![0u8; qt.row_bytes(cols)];
            let nb = cols / qt.block_elements();
            for bi in 0..nb {
                let bb = qt.block_bytes();
                let b = &mut raw[bi * bb..(bi + 1) * bb];
                for byte in b.iter_mut() {
                    *byte = next_u8();
                }
                let d_bits = f32_to_f16(0.02);
                match qt {
                    GgmlType::Q6K => {
                        b[208] = d_bits as u8;
                        b[209] = (d_bits >> 8) as u8;
                    }
                    GgmlType::F16 => {
                        let v = f32_to_f16((bi as f32 - (cols / 2) as f32) * 0.001);
                        b[0] = v as u8;
                        b[1] = (v >> 8) as u8;
                    }
                    GgmlType::BF16 => {
                        let v = (((bi as f32 - (cols / 2) as f32) * 0.001).to_bits() >> 16) as u16;
                        b[0] = v as u8;
                        b[1] = (v >> 8) as u8;
                    }
                    _ => {
                        b[0] = d_bits as u8;
                        b[1] = (d_bits >> 8) as u8;
                        if matches!(qt, GgmlType::Q4_1 | GgmlType::Q4K | GgmlType::Q5K) {
                            let m_bits = f32_to_f16(0.01);
                            b[2] = m_bits as u8;
                            b[3] = (m_bits >> 8) as u8;
                        }
                    }
                }
            }
            let mut deq_row = vec![0.0f32; cols];
            dequantize_row(qt, &raw, &mut deq_row);
            let exact: f32 = deq_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let qdot = vec_dot_row(qt, &raw, &x, &xq, cols);
            let tol = (exact.abs() * 0.06).max(0.5);
            assert!(
                (qdot - exact).abs() <= tol,
                "cols={} {:?}: qdot={} exact={} diff={}",
                cols, qt, qdot, exact, (qdot - exact).abs()
            );
            // Also verify AVX2 matches scalar reference tightly!
            let sdot = vec_dot_row_scalar(qt, &raw, &x, &xq, cols);
            assert!(
                (qdot - sdot).abs() <= 1e-2 * sdot.abs().max(1.0),
                "cols={} {:?}: avx2={} scalar={}",
                cols, qt, qdot, sdot
            );
        }
        }
    }
}
