//! 100% GPU-resident single-stream ROCm/HIP engine for `qwen4exp` (`Qwen4-35B-A3B`).
//!
//! Zero external crates: freestanding headerless HIP C++17 kernels JIT-compiled via
//! `hiprtc` (cached as `.hsaco`), using:
//! - Hardware `sudot4` (`__builtin_amdgcn_sudot4`) on RDNA3/4 (`gfx11*`/`gfx12*`)
//!   with portable 4-byte shift-multiply `dp4a` fallback
//! - On-GPU `Q8_1` activation quantization + `uint2` coalesced loads (`rd_u32_align2`
//!   for 2-byte-aligned `Q8_0`/`Q6_K`)
//! - Dedicated VRAM for dense/output/PLE/head MoE layers + zero-copy pinned
//!   `HIP_HOST_MALLOC_MAPPED` host memory for overflow MoE experts so ALL 40 trunk
//!   layers + `blk.40` MTP execute inside one uninterrupted HIP stream (1 sync/cycle!)
//! - Fused GPU MoE (`topk_softmax` -> `gate_up_swiglu` -> `q8_1` -> `down` -> `combine_shexp`)
//! - Register-resident VGPR Gated DeltaNet (`float4` per lane, 1 wave/row)
//! - GPU `Q8_0`/`F16` KV cache + split-K online-softmax Flash-Decoding
//! - On-GPU rollback snapshots (`snap_0`, `snap_1`) for batched MTP verification (`B=2..3`)
//! - Optional `FERRUM_PROFILE=1` stage timer via `hipEventElapsedTime`

use std::collections::HashMap;
use std::sync::Mutex;

use crate::backend_rocm::{RocmBackend, RocmBuffer};
use crate::gguf::{GgufModelFile, TensorInfo};
use crate::kv_cache::KvQuant;
use crate::model::ModelConfig;
use crate::quant::GgmlType;

pub const MAX_BATCH: usize = 256;
pub const MAX_LOGIT_B: usize = 4;
pub const MAX_SPLIT_K: usize = 16;

const HIP_QWEN4_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;
typedef __SIZE_TYPE__ size_t;

struct __attribute__((aligned(8))) block_q8_1 {
    float d;
    float s;
    int qs[8];
};

struct __attribute__((aligned(8))) u32x2 {
    uint32_t x;
    uint32_t y;
};

struct __attribute__((aligned(16))) f32x4 {
    float x, y, z, w;
};

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) \
 || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
#define FERRUM_HAS_SUDOT4 1
#else
#define FERRUM_HAS_SUDOT4 0
#endif

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if FERRUM_HAS_SUDOT4
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return c
        + (int)(int8_t)(a)       * (int)(int8_t)(b)
        + (int)(int8_t)(a >> 8)  * (int)(int8_t)(b >> 8)
        + (int)(int8_t)(a >> 16) * (int)(int8_t)(b >> 16)
        + (int)(int8_t)(a >> 24) * (int)(int8_t)(b >> 24);
#endif
}

__device__ __forceinline__ int dp4a_u8s8(int u, int s, int c) {
#if FERRUM_HAS_SUDOT4
    return __builtin_amdgcn_sudot4(false, u, true, s, c, false);
#else
    return c
        + (int)(uint8_t)(u)       * (int)(int8_t)(s)
        + (int)(uint8_t)(u >> 8)  * (int)(int8_t)(s >> 8)
        + (int)(uint8_t)(u >> 16) * (int)(int8_t)(s >> 16)
        + (int)(uint8_t)(u >> 24) * (int)(int8_t)(s >> 24);
#endif
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    uint32_t s = ((uint32_t)(bits >> 15)) << 31;
    uint32_t e = (bits >> 10) & 0x1fu;
    uint32_t m = bits & 0x03ffu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        int ee = 0;
        while ((m & 0x0400u) == 0u) { m <<= 1; ee -= 1; }
        return __uint_as_float(s | ((uint32_t)(113 + ee) << 23) | ((m & 0x03ffu) << 13));
    }
    if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    uint32_t b = __float_as_uint(x);
    uint32_t s = (b >> 16) & 0x8000u;
    int e = (int)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t rd_u32_align2(const uint8_t* p) {
    return (uint32_t)rd_u16(p) | ((uint32_t)rd_u16(p + 2) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor(v, off, 32);
        v = (o > v) ? o : v;
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i_all(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __constant__ uint8_t KVAL_IQ4NL_U8[16] = {
    (uint8_t)(-127), (uint8_t)(-104), (uint8_t)(-83), (uint8_t)(-65),
    (uint8_t)(-49),  (uint8_t)(-35),  (uint8_t)(-22), (uint8_t)(-10),
    1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
};

__device__ __forceinline__ int iq4_pack4_lo(uint32_t w) {
    return (int)(
        ((uint32_t)KVAL_IQ4NL_U8[ w        & 0x0fu])       |
        ((uint32_t)KVAL_IQ4NL_U8[(w >>  8) & 0x0fu] <<  8) |
        ((uint32_t)KVAL_IQ4NL_U8[(w >> 16) & 0x0fu] << 16) |
        ((uint32_t)KVAL_IQ4NL_U8[(w >> 24) & 0x0fu] << 24)
    );
}

__device__ __forceinline__ int iq4_pack4_hi(uint32_t w) {
    return (int)(
        ((uint32_t)KVAL_IQ4NL_U8[(w >>  4) & 0x0fu])       |
        ((uint32_t)KVAL_IQ4NL_U8[(w >> 12) & 0x0fu] <<  8) |
        ((uint32_t)KVAL_IQ4NL_U8[(w >> 20) & 0x0fu] << 16) |
        ((uint32_t)KVAL_IQ4NL_U8[(w >> 28) & 0x0fu] << 24)
    );
}

// ---- On-GPU Q8_1 Quantizer (1 wave / 32 floats, 4 waves / block) ----
extern "C" __global__ void quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ out, int total_blocks) {
    int bi = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (bi >= total_blocks) return;
    int lane = threadIdx.x & 31;
    float v = x[(size_t)bi * 32 + lane];
    float amax = warp_max_all(v < 0.0f ? -v : v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int qsum = warp_sum_i_all(q);
    int g0 = (lane & ~3);
    int q0 = __shfl(q, g0 + 0, 32);
    int q1 = __shfl(q, g0 + 1, 32);
    int q2 = __shfl(q, g0 + 2, 32);
    int q3 = __shfl(q, g0 + 3, 32);
    if ((lane & 3) == 0) {
        int packed = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
        out[bi].qs[lane >> 2] = packed;
    }
    if (lane == 0) {
        out[bi].d = d;
        out[bi].s = d * (float)qsum;
    }
}

// ---- Single-row embed from GPU token id (for zero-sync 2-step MTP chaining) ----
extern "C" __global__ void embed_tok_q5_k(
    const uint8_t* __restrict__ w,
    const uint32_t* __restrict__ tok_ptr,
    int cols,
    float* __restrict__ out
) {
    int tid = threadIdx.x;
    uint32_t tok = *tok_ptr;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)tok * nb * 176;
    for (int i = tid; i < cols; i += blockDim.x) {
        int bi = i >> 8;
        int off = i & 255;
        int j = off >> 6;
        int rem = off & 63;
        int is_hi = rem >> 5;
        int l = rem & 31;
        const uint8_t* blk = row + bi * 176;
        float d = f16_to_f32(rd_u16(blk));
        float dmin = f16_to_f32(rd_u16(blk + 2));
        uint8_t s, m;
        get_scale_min_k4(j * 2 + is_hi, blk + 4, &s, &m);
        uint8_t ql = blk[48 + j * 32 + l];
        uint8_t qh = blk[16 + l];
        uint8_t u = (uint8_t)(1u << (j * 2 + is_hi));
        int q = (int)(is_hi ? (ql >> 4) : (ql & 0x0f)) + ((qh & u) ? 16 : 0);
        out[i] = d * (float)s * (float)q - dmin * (float)m;
    }
}

extern "C" __global__ void embed_tok_f32(
    const uint8_t* __restrict__ w,
    const uint32_t* __restrict__ tok_ptr,
    int cols,
    float* __restrict__ out
) {
    uint32_t tok = *tok_ptr;
    const float* row = (const float*)(w + (size_t)tok * cols * 4);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[i] = row[i];
}

// ---- Batched Linear Kernels (1 wave = 1 row, 4 rows/block, up to 4 tokens/tile) ----
// grid = ((rows+3)/4, (B+3)/4), writes out[b * out_stride + local_r]

__device__ __forceinline__ float dot_iq4_xs_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    int ib = sub >> 1;
    int half = sub & 1;
    float d = f16_to_f32(rd_u16(blk));
    uint16_t sh = rd_u16(blk + 2);
    const uint8_t* sl = blk + 4;
    int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (int)(((sh >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);
    u32x2 w = *(const u32x2*)(blk + 8 + ib * 16 + half * 8);
    const block_q8_1* xqb = xq_sb + ib;
    int acc = 0;
    acc = dp4a_s8(iq4_pack4_lo(w.x), xqb->qs[half * 2 + 0], acc);
    acc = dp4a_s8(iq4_pack4_lo(w.y), xqb->qs[half * 2 + 1], acc);
    acc = dp4a_s8(iq4_pack4_hi(w.x), xqb->qs[half * 2 + 4], acc);
    acc = dp4a_s8(iq4_pack4_hi(w.y), xqb->qs[half * 2 + 5], acc);
    return dl * xqb->d * (float)acc;
}

__device__ __forceinline__ float dot_q4_k_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    int j = sub >> 2;
    int k4 = sub & 3;
    int is = j * 2;
    float d = f16_to_f32(rd_u16(blk));
    float dmin = f16_to_f32(rd_u16(blk + 2));
    uint8_t s1, m1, s2, m2;
    get_scale_min_k4(is, blk + 4, &s1, &m1);
    get_scale_min_k4(is + 1, blk + 4, &s2, &m2);
    u32x2 w = *(const u32x2*)(blk + 16 + j * 32 + k4 * 8);
    const block_q8_1* x0 = xq_sb + is;
    const block_q8_1* x1 = xq_sb + is + 1;
    int a0 = dp4a_u8s8((int)(w.x & 0x0f0f0f0fu), x0->qs[k4 * 2 + 0], 0);
    a0     = dp4a_u8s8((int)(w.y & 0x0f0f0f0fu), x0->qs[k4 * 2 + 1], a0);
    int a1 = dp4a_u8s8((int)((w.x >> 4) & 0x0f0f0f0fu), x1->qs[k4 * 2 + 0], 0);
    a1     = dp4a_u8s8((int)((w.y >> 4) & 0x0f0f0f0fu), x1->qs[k4 * 2 + 1], a1);
    float r0 = d * (float)s1 * x0->d * (float)a0 - 0.25f * dmin * (float)m1 * x0->s;
    float r1 = d * (float)s2 * x1->d * (float)a1 - 0.25f * dmin * (float)m2 * x1->s;
    return r0 + r1;
}

__device__ __forceinline__ float dot_q5_k_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    int j = sub >> 2;
    int k4 = sub & 3;
    int is = j * 2;
    float d = f16_to_f32(rd_u16(blk));
    float dmin = f16_to_f32(rd_u16(blk + 2));
    uint8_t s1, m1, s2, m2;
    get_scale_min_k4(is, blk + 4, &s1, &m1);
    get_scale_min_k4(is + 1, blk + 4, &s2, &m2);
    u32x2 h = *(const u32x2*)(blk + 16 + k4 * 8);
    u32x2 w = *(const u32x2*)(blk + 48 + j * 32 + k4 * 8);
    uint32_t m_lo = 0x01010101u << is;
    uint32_t m_hi = 0x01010101u << (is + 1);
    uint32_t lo0 = (w.x & 0x0f0f0f0fu) | (((h.x & m_lo) >> is) << 4);
    uint32_t lo1 = (w.y & 0x0f0f0f0fu) | (((h.y & m_lo) >> is) << 4);
    uint32_t hi0 = ((w.x >> 4) & 0x0f0f0f0fu) | (((h.x & m_hi) >> (is + 1)) << 4);
    uint32_t hi1 = ((w.y >> 4) & 0x0f0f0f0fu) | (((h.y & m_hi) >> (is + 1)) << 4);
    const block_q8_1* x0 = xq_sb + is;
    const block_q8_1* x1 = xq_sb + is + 1;
    int a0 = dp4a_u8s8((int)lo0, x0->qs[k4 * 2 + 0], 0);
    a0     = dp4a_u8s8((int)lo1, x0->qs[k4 * 2 + 1], a0);
    int a1 = dp4a_u8s8((int)hi0, x1->qs[k4 * 2 + 0], 0);
    a1     = dp4a_u8s8((int)hi1, x1->qs[k4 * 2 + 1], a1);
    float r0 = d * (float)s1 * x0->d * (float)a0 - 0.25f * dmin * (float)m1 * x0->s;
    float r1 = d * (float)s2 * x1->d * (float)a1 - 0.25f * dmin * (float)m2 * x1->s;
    return r0 + r1;
}

__device__ __forceinline__ int pack_q6_sub4(uint32_t ql_nib, uint32_t qh_sh) {
    uint32_t v = (ql_nib & 0x0f0f0f0fu) | ((qh_sh & 0x03030303u) << 4);
    // Subtract 32 from each unsigned 6-bit byte [0..63] -> signed [-32..31] (two's complement!)
    uint32_t b0 = ((v        & 0xffu) - 32u) & 0xffu;
    uint32_t b1 = (((v >> 8) & 0xffu) - 32u) & 0xffu;
    uint32_t b2 = (((v >>16) & 0xffu) - 32u) & 0xffu;
    uint32_t b3 = (((v >>24) & 0xffu) - 32u) & 0xffu;
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__device__ __forceinline__ float dot_q6_k_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    int half = sub >> 3;
    int k8 = sub & 7;
    int l0 = k8 * 4;
    int is = l0 >> 4;
    const uint8_t* ql_h = blk + half * 64;
    const uint8_t* qh_h = blk + 128 + half * 32;
    const int8_t* sc_h = (const int8_t*)(blk + 192 + half * 8);
    float d = f16_to_f32(rd_u16(blk + 208));
    uint32_t ql0 = rd_u32_align2(ql_h + l0);
    uint32_t ql1 = rd_u32_align2(ql_h + 32 + l0);
    uint32_t qh0 = rd_u32_align2(qh_h + l0);
    const block_q8_1* x0 = xq_sb + half * 4;
    int a0 = dp4a_s8(pack_q6_sub4(ql0,      qh0),      x0[0].qs[k8], 0);
    int a1 = dp4a_s8(pack_q6_sub4(ql1,      qh0 >> 2), x0[1].qs[k8], 0);
    int a2 = dp4a_s8(pack_q6_sub4(ql0 >> 4, qh0 >> 4), x0[2].qs[k8], 0);
    int a3 = dp4a_s8(pack_q6_sub4(ql1 >> 4, qh0 >> 6), x0[3].qs[k8], 0);
    return d * (
        (float)sc_h[is + 0] * x0[0].d * (float)a0 +
        (float)sc_h[is + 2] * x0[1].d * (float)a1 +
        (float)sc_h[is + 4] * x0[2].d * (float)a2 +
        (float)sc_h[is + 6] * x0[3].d * (float)a3
    );
}

#define DEFINE_GEMM_SB256(NAME, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* __restrict__ w, \
    const block_q8_1* __restrict__ xq, \
    float* __restrict__ y, \
    int cols, int rows, int b_cnt, int out_stride \
) { \
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5)); \
    int b0 = (int)blockIdx.y * 4; \
    if (r >= rows || b0 >= b_cnt) return; \
    int bn = b_cnt - b0; if (bn > 4) bn = 4; \
    int lane = threadIdx.x & 31; \
    int sub = lane & 15; \
    int nb256 = cols / 256; \
    int nb32 = cols / 32; \
    const uint8_t* row = w + (size_t)r * nb256 * BLK_BYTES; \
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f; \
    for (int bi = (lane >> 4); bi < nb256; bi += 2) { \
        const uint8_t* blk = row + bi * BLK_BYTES; \
        s0 += DOT_FN(blk, sub, xq + (size_t)(b0 + 0) * nb32 + bi * 8); \
        if (bn > 1) s1 += DOT_FN(blk, sub, xq + (size_t)(b0 + 1) * nb32 + bi * 8); \
        if (bn > 2) s2 += DOT_FN(blk, sub, xq + (size_t)(b0 + 2) * nb32 + bi * 8); \
        if (bn > 3) s3 += DOT_FN(blk, sub, xq + (size_t)(b0 + 3) * nb32 + bi * 8); \
    } \
    s0 = warp_sum(s0); \
    if (bn > 1) s1 = warp_sum(s1); \
    if (bn > 2) s2 = warp_sum(s2); \
    if (bn > 3) s3 = warp_sum(s3); \
    if (lane == 0) { \
        y[(size_t)(b0 + 0) * out_stride + r] = s0; \
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = s1; \
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = s2; \
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = s3; \
    } \
}

DEFINE_GEMM_SB256(q4_gemm_iq4_xs, 136, dot_iq4_xs_one)
DEFINE_GEMM_SB256(q4_gemm_q4_k,   144, dot_q4_k_one)
DEFINE_GEMM_SB256(q4_gemm_q5_k,   176, dot_q5_k_one)
DEFINE_GEMM_SB256(q4_gemm_q6_k,   210, dot_q6_k_one)

#define DEFINE_GEMM_SB256_B8(NAME, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* __restrict__ w, \
    const block_q8_1* __restrict__ xq, \
    float* __restrict__ y, \
    int cols, int rows, int b_cnt, int out_stride \
) { \
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5)); \
    int b0 = (int)blockIdx.y * 8; \
    if (r >= rows || b0 >= b_cnt) return; \
    int bn = b_cnt - b0; if (bn > 8) bn = 8; \
    int lane = threadIdx.x & 31; \
    int sub = lane & 15; \
    int nb256 = cols / 256; \
    int nb32 = cols / 32; \
    const uint8_t* row = w + (size_t)r * nb256 * BLK_BYTES; \
    float s[8] = {0,0,0,0,0,0,0,0}; \
    for (int bi = (lane >> 4); bi < nb256; bi += 2) { \
        const uint8_t* blk = row + bi * BLK_BYTES; \
        s[0] += DOT_FN(blk, sub, xq + (size_t)(b0 + 0) * nb32 + bi * 8); \
        if (bn > 1) s[1] += DOT_FN(blk, sub, xq + (size_t)(b0 + 1) * nb32 + bi * 8); \
        if (bn > 2) s[2] += DOT_FN(blk, sub, xq + (size_t)(b0 + 2) * nb32 + bi * 8); \
        if (bn > 3) s[3] += DOT_FN(blk, sub, xq + (size_t)(b0 + 3) * nb32 + bi * 8); \
        if (bn > 4) s[4] += DOT_FN(blk, sub, xq + (size_t)(b0 + 4) * nb32 + bi * 8); \
        if (bn > 5) s[5] += DOT_FN(blk, sub, xq + (size_t)(b0 + 5) * nb32 + bi * 8); \
        if (bn > 6) s[6] += DOT_FN(blk, sub, xq + (size_t)(b0 + 6) * nb32 + bi * 8); \
        if (bn > 7) s[7] += DOT_FN(blk, sub, xq + (size_t)(b0 + 7) * nb32 + bi * 8); \
    } \
    _Pragma("unroll") \
    for (int t = 0; t < 8; ++t) { \
        if (t < bn) { \
            float sv = warp_sum(s[t]); \
            if (lane == 0) y[(size_t)(b0 + t) * out_stride + r] = sv; \
        } \
    } \
}

DEFINE_GEMM_SB256_B8(q4_gemm_q4_k_b8,   144, dot_q4_k_one)
DEFINE_GEMM_SB256_B8(q4_gemm_q5_k_b8,   176, dot_q5_k_one)
DEFINE_GEMM_SB256_B8(q4_gemm_q6_k_b8,   210, dot_q6_k_one)
DEFINE_GEMM_SB256_B8(q4_gemm_iq4_xs_b8, 136, dot_iq4_xs_one)

// Dedicated LDS-cached LM head for Q6_K (`output.weight`: cols=2048 -> 64 blocks * 4 tokens = 10 KB LDS!)
extern "C" __global__ void q4_lm_head_q6_k_lds(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    __shared__ block_q8_1 sxq[64 * 4];
    int b0 = (int)blockIdx.y * 4;
    if (b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    int nb32 = cols / 32; // <= 64
    int total = bn * nb32;
    const block_q8_1* src_xq = xq + (size_t)b0 * nb32;
    // Cooperatively load block_q8_1 (40 bytes = 10 ints)
    int* dst_i = (int*)sxq;
    const int* src_i = (const int*)src_xq;
    for (int i = threadIdx.x; i < total * 10; i += blockDim.x) dst_i[i] = src_i[i];
    __syncthreads();

    int r = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    int sub = lane & 15;
    int nb256 = cols / 256;
    const uint8_t* row = w + (size_t)r * nb256 * 210;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int bi = (lane >> 4); bi < nb256; bi += 2) {
        const uint8_t* blk = row + bi * 210;
        int half = sub >> 3;
        int k8 = sub & 7;
        int l0 = k8 * 4;
        int is = l0 >> 4;
        const uint8_t* ql_h = blk + half * 64;
        const uint8_t* qh_h = blk + 128 + half * 32;
        const int8_t* sc_h = (const int8_t*)(blk + 192 + half * 8);
        float d = f16_to_f32(rd_u16(blk + 208));
        uint32_t ql0 = rd_u32_align2(ql_h + l0);
        uint32_t ql1 = rd_u32_align2(ql_h + 32 + l0);
        uint32_t qh0 = rd_u32_align2(qh_h + l0);
        int p0 = pack_q6_sub4(ql0,      qh0);
        int p1 = pack_q6_sub4(ql1,      qh0 >> 2);
        int p2 = pack_q6_sub4(ql0 >> 4, qh0 >> 4);
        int p3 = pack_q6_sub4(ql1 >> 4, qh0 >> 6);
        float ds0 = d * (float)sc_h[is + 0];
        float ds1 = d * (float)sc_h[is + 2];
        float ds2 = d * (float)sc_h[is + 4];
        float ds3 = d * (float)sc_h[is + 6];
        #define ACC_TOK(ACC, B_IDX) do { \
            const block_q8_1* x0 = sxq + (B_IDX) * nb32 + bi * 8 + half * 4; \
            ACC += ds0 * x0[0].d * (float)dp4a_s8(p0, x0[0].qs[k8], 0) \
                 + ds1 * x0[1].d * (float)dp4a_s8(p1, x0[1].qs[k8], 0) \
                 + ds2 * x0[2].d * (float)dp4a_s8(p2, x0[2].qs[k8], 0) \
                 + ds3 * x0[3].d * (float)dp4a_s8(p3, x0[3].qs[k8], 0); \
        } while (0)
        ACC_TOK(s0, 0);
        if (bn > 1) ACC_TOK(s1, 1);
        if (bn > 2) ACC_TOK(s2, 2);
        if (bn > 3) ACC_TOK(s3, 3);
        #undef ACC_TOK
    }
    s0 = warp_sum(s0);
    if (bn > 1) s1 = warp_sum(s1);
    if (bn > 2) s2 = warp_sum(s2);
    if (bn > 3) s3 = warp_sum(s3);
    if (lane == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = s0;
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = s1;
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = s2;
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = s3;
    }
}

extern "C" __global__ void q4_gemm_q8_0(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int b0 = (int)blockIdx.y * 4;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    int lane = threadIdx.x & 31;
    int sub = lane & 7;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 34;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int bi = (lane >> 3); bi < nb; bi += 4) {
        const uint8_t* blk = row + bi * 34;
        float d = f16_to_f32(rd_u16(blk));
        int qw = (int)rd_u32_align2(blk + 2 + sub * 4);
        const block_q8_1* xb0 = xq + (size_t)(b0 + 0) * nb + bi;
        s0 += d * xb0->d * (float)dp4a_s8(qw, xb0->qs[sub], 0);
        if (bn > 1) { const block_q8_1* xb = xq + (size_t)(b0 + 1) * nb + bi; s1 += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0); }
        if (bn > 2) { const block_q8_1* xb = xq + (size_t)(b0 + 2) * nb + bi; s2 += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0); }
        if (bn > 3) { const block_q8_1* xb = xq + (size_t)(b0 + 3) * nb + bi; s3 += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0); }
    }
    s0 = warp_sum(s0);
    if (bn > 1) s1 = warp_sum(s1);
    if (bn > 2) s2 = warp_sum(s2);
    if (bn > 3) s3 = warp_sum(s3);
    if (lane == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = s0;
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = s1;
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = s2;
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = s3;
    }
}

// High-occupancy 1-row/block (4 waves cooperating on 1 row) for tiny-row matrices (`hc_down_inject` 260 rows, `router` 256 rows)
extern "C" __global__ void q4_gemm_q8_0_row1(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)blockIdx.x;
    int b0 = (int)blockIdx.y * 4;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int sub = lane & 7;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 34;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int bi = wid * 4 + (lane >> 3); bi < nb; bi += 16) {
        const uint8_t* blk = row + bi * 34;
        float d = f16_to_f32(rd_u16(blk));
        int qw = (int)rd_u32_align2(blk + 2 + sub * 4);
        const block_q8_1* xb0 = xq + (size_t)(b0 + 0) * nb + bi;
        s0 += d * xb0->d * (float)dp4a_s8(qw, xb0->qs[sub], 0);
        if (bn > 1) { const block_q8_1* xb = xq + (size_t)(b0 + 1) * nb + bi; s1 += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0); }
        if (bn > 2) { const block_q8_1* xb = xq + (size_t)(b0 + 2) * nb + bi; s2 += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0); }
        if (bn > 3) { const block_q8_1* xb = xq + (size_t)(b0 + 3) * nb + bi; s3 += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0); }
    }
    __shared__ float sm[4][4];
    s0 = warp_sum(s0); if (lane == 0) sm[0][wid] = s0;
    if (bn > 1) { s1 = warp_sum(s1); if (lane == 0) sm[1][wid] = s1; }
    if (bn > 2) { s2 = warp_sum(s2); if (lane == 0) sm[2][wid] = s2; }
    if (bn > 3) { s3 = warp_sum(s3); if (lane == 0) sm[3][wid] = s3; }
    __syncthreads();
    if (threadIdx.x == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = sm[0][0] + sm[0][1] + sm[0][2] + sm[0][3];
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = sm[1][0] + sm[1][1] + sm[1][2] + sm[1][3];
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = sm[2][0] + sm[2][1] + sm[2][2] + sm[2][3];
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = sm[3][0] + sm[3][1] + sm[3][2] + sm[3][3];
    }
}

extern "C" __global__ void q4_gemm_q8_0_b8(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int b0 = (int)blockIdx.y * 8;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 8) bn = 8;
    int lane = threadIdx.x & 31;
    int sub = lane & 7;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 34;
    float s[8] = {0,0,0,0,0,0,0,0};
    for (int bi = (lane >> 3); bi < nb; bi += 4) {
        const uint8_t* blk = row + bi * 34;
        float d = f16_to_f32(rd_u16(blk));
        int qw = (int)rd_u32_align2(blk + 2 + sub * 4);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < bn) {
                const block_q8_1* xb = xq + (size_t)(b0 + t) * nb + bi;
                s[t] += d * xb->d * (float)dp4a_s8(qw, xb->qs[sub], 0);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < bn) {
            float sv = warp_sum(s[t]);
            if (lane == 0) y[(size_t)(b0 + t) * out_stride + r] = sv;
        }
    }
}

extern "C" __global__ void q4_gemm_f32_row1(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)blockIdx.x;
    int b0 = (int)blockIdx.y * 4;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    const float* row = (const float*)(w + (size_t)r * cols * 4);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = threadIdx.x; i < cols; i += 128) {
        float wv = row[i];
        s0 += wv * x[(size_t)(b0 + 0) * cols + i];
        if (bn > 1) s1 += wv * x[(size_t)(b0 + 1) * cols + i];
        if (bn > 2) s2 += wv * x[(size_t)(b0 + 2) * cols + i];
        if (bn > 3) s3 += wv * x[(size_t)(b0 + 3) * cols + i];
    }
    __shared__ float sm[4][4];
    s0 = warp_sum(s0); if (lane == 0) sm[0][wid] = s0;
    if (bn > 1) { s1 = warp_sum(s1); if (lane == 0) sm[1][wid] = s1; }
    if (bn > 2) { s2 = warp_sum(s2); if (lane == 0) sm[2][wid] = s2; }
    if (bn > 3) { s3 = warp_sum(s3); if (lane == 0) sm[3][wid] = s3; }
    __syncthreads();
    if (threadIdx.x == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = sm[0][0] + sm[0][1] + sm[0][2] + sm[0][3];
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = sm[1][0] + sm[1][1] + sm[1][2] + sm[1][3];
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = sm[2][0] + sm[2][1] + sm[2][2] + sm[2][3];
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = sm[3][0] + sm[3][1] + sm[3][2] + sm[3][3];
    }
}

extern "C" __global__ void moe_build_unique_k(
    const int* __restrict__ exp_ids,
    int* __restrict__ u_eids,
    int* __restrict__ u_off,
    int* __restrict__ u_pairs,
    int* __restrict__ u_cnt_out,
    int n_exp, int total_pairs
) {
    __shared__ int cnt[256];
    __shared__ int cursor[256];
    __shared__ int eid_to_u[256];
    int tid = threadIdx.x;
    if (tid < 256) cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int eid = exp_ids[p];
        if (eid >= 0 && eid < n_exp) atomicAdd(&cnt[eid], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int u = 0;
        int acc = 0;
        for (int e = 0; e < n_exp; ++e) {
            int c = cnt[e];
            if (c > 0) {
                eid_to_u[e] = u;
                u_eids[u] = e;
                u_off[u] = acc;
                cursor[u] = acc;
                acc += c;
                u += 1;
            }
        }
        u_off[u] = acc;
        *u_cnt_out = u;
    }
    __syncthreads();
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int eid = exp_ids[p];
        if (eid >= 0 && eid < n_exp) {
            int u = eid_to_u[eid];
            int dst = atomicAdd(&cursor[u], 1);
            u_pairs[dst] = p;
        }
    }
}

#define DEFINE_MOE_GU_GROUPED_SB256(NAME, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* __restrict__ w_gate, \
    const uint8_t* __restrict__ w_up, \
    const block_q8_1* __restrict__ xq, \
    const int* __restrict__ u_eids, \
    const int* __restrict__ u_off, \
    const int* __restrict__ u_pairs, \
    const int* __restrict__ u_cnt_out, \
    float* __restrict__ moe_h, \
    int cols, int ff, int top_k \
) { \
    int u = (int)blockIdx.y; \
    if (u >= *u_cnt_out) return; \
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5)); \
    if (r >= ff) return; \
    int eid = u_eids[u]; \
    int p0 = u_off[u]; \
    int p1 = u_off[u + 1]; \
    int lane = threadIdx.x & 31; \
    int sub = lane & 15; \
    int nb256 = cols / 256; \
    int nb32 = cols / 32; \
    size_t row_idx = (size_t)eid * ff + r; \
    const uint8_t* rg = w_gate + row_idx * nb256 * BLK_BYTES; \
    const uint8_t* ru = w_up   + row_idx * nb256 * BLK_BYTES; \
    int z_step = (int)gridDim.z * 8; \
    for (int idx = p0 + (int)blockIdx.z * 8; idx < p1; idx += z_step) { \
        int cnt = p1 - idx; if (cnt > 8) cnt = 8; \
        int ps[8]; \
        const block_q8_1* xbs[8]; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            if (t < cnt) { ps[t] = u_pairs[idx + t]; xbs[t] = xq + (size_t)(ps[t] / top_k) * nb32; } \
        } \
        float sg[8] = {0,0,0,0,0,0,0,0}; \
        float su[8] = {0,0,0,0,0,0,0,0}; \
        for (int bi = (lane >> 4); bi < nb256; bi += 2) { \
            const uint8_t* bg = rg + bi * BLK_BYTES; \
            const uint8_t* bu = ru + bi * BLK_BYTES; \
            _Pragma("unroll") \
            for (int t = 0; t < 8; ++t) { \
                if (t < cnt) { \
                    sg[t] += DOT_FN(bg, sub, xbs[t] + bi * 8); \
                    su[t] += DOT_FN(bu, sub, xbs[t] + bi * 8); \
                } \
            } \
        } \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            if (t < cnt) { \
                float g = warp_sum(sg[t]); \
                float uv = warp_sum(su[t]); \
                if (lane == 0) moe_h[(size_t)ps[t] * ff + r] = silu_f(g) * uv; \
            } \
        } \
    } \
}

DEFINE_MOE_GU_GROUPED_SB256(moe_gu_grp_iq4_xs, 136, dot_iq4_xs_one)
DEFINE_MOE_GU_GROUPED_SB256(moe_gu_grp_q4_k,   144, dot_q4_k_one)
DEFINE_MOE_GU_GROUPED_SB256(moe_gu_grp_q5_k,   176, dot_q5_k_one)

#define DEFINE_MOE_DOWN_GROUPED_SB256(NAME, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* __restrict__ w_down, \
    const block_q8_1* __restrict__ hq, \
    const int* __restrict__ u_eids, \
    const int* __restrict__ u_off, \
    const int* __restrict__ u_pairs, \
    const int* __restrict__ u_cnt_out, \
    float* __restrict__ down_part, \
    int cols, int rows \
) { \
    int u = (int)blockIdx.y; \
    if (u >= *u_cnt_out) return; \
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5)); \
    if (r >= rows) return; \
    int eid = u_eids[u]; \
    int p0 = u_off[u]; \
    int p1 = u_off[u + 1]; \
    int lane = threadIdx.x & 31; \
    int sub = lane & 15; \
    int nb256 = cols / 256; \
    int nb32 = cols / 32; \
    const uint8_t* rd = w_down + ((size_t)eid * rows + r) * nb256 * BLK_BYTES; \
    int z_step = (int)gridDim.z * 8; \
    for (int idx = p0 + (int)blockIdx.z * 8; idx < p1; idx += z_step) { \
        int cnt = p1 - idx; if (cnt > 8) cnt = 8; \
        int ps[8]; \
        const block_q8_1* hbs[8]; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            if (t < cnt) { ps[t] = u_pairs[idx + t]; hbs[t] = hq + (size_t)ps[t] * nb32; } \
        } \
        float sd[8] = {0,0,0,0,0,0,0,0}; \
        for (int bi = (lane >> 4); bi < nb256; bi += 2) { \
            const uint8_t* bd = rd + bi * BLK_BYTES; \
            _Pragma("unroll") \
            for (int t = 0; t < 8; ++t) { \
                if (t < cnt) sd[t] += DOT_FN(bd, sub, hbs[t] + bi * 8); \
            } \
        } \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            if (t < cnt) { \
                float sv = warp_sum(sd[t]); \
                if (lane == 0) down_part[(size_t)ps[t] * rows + r] = sv; \
            } \
        } \
    } \
}

DEFINE_MOE_DOWN_GROUPED_SB256(moe_down_grp_q4_k, 144, dot_q4_k_one)
DEFINE_MOE_DOWN_GROUPED_SB256(moe_down_grp_q5_k, 176, dot_q5_k_one)

extern "C" __global__ void q4_gemm_bf16(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int b0 = (int)blockIdx.y * 4;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    int lane = threadIdx.x & 31;
    const uint16_t* row = (const uint16_t*)(w + (size_t)r * cols * 2);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        float wv = bf16_to_f32(row[i]);
        s0 += wv * x[(size_t)(b0 + 0) * cols + i];
        if (bn > 1) s1 += wv * x[(size_t)(b0 + 1) * cols + i];
        if (bn > 2) s2 += wv * x[(size_t)(b0 + 2) * cols + i];
        if (bn > 3) s3 += wv * x[(size_t)(b0 + 3) * cols + i];
    }
    s0 = warp_sum(s0);
    if (bn > 1) s1 = warp_sum(s1);
    if (bn > 2) s2 = warp_sum(s2);
    if (bn > 3) s3 = warp_sum(s3);
    if (lane == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = s0;
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = s1;
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = s2;
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = s3;
    }
}

extern "C" __global__ void q4_gemm_f16(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int b0 = (int)blockIdx.y * 4;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    int lane = threadIdx.x & 31;
    const uint16_t* row = (const uint16_t*)(w + (size_t)r * cols * 2);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        float wv = f16_to_f32(row[i]);
        s0 += wv * x[(size_t)(b0 + 0) * cols + i];
        if (bn > 1) s1 += wv * x[(size_t)(b0 + 1) * cols + i];
        if (bn > 2) s2 += wv * x[(size_t)(b0 + 2) * cols + i];
        if (bn > 3) s3 += wv * x[(size_t)(b0 + 3) * cols + i];
    }
    s0 = warp_sum(s0);
    if (bn > 1) s1 = warp_sum(s1);
    if (bn > 2) s2 = warp_sum(s2);
    if (bn > 3) s3 = warp_sum(s3);
    if (lane == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = s0;
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = s1;
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = s2;
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = s3;
    }
}

extern "C" __global__ void q4_gemm_f32(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int b0 = (int)blockIdx.y * 4;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 4) bn = 4;
    int lane = threadIdx.x & 31;
    const float* row = (const float*)(w + (size_t)r * cols * 4);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        float wv = row[i];
        s0 += wv * x[(size_t)(b0 + 0) * cols + i];
        if (bn > 1) s1 += wv * x[(size_t)(b0 + 1) * cols + i];
        if (bn > 2) s2 += wv * x[(size_t)(b0 + 2) * cols + i];
        if (bn > 3) s3 += wv * x[(size_t)(b0 + 3) * cols + i];
    }
    s0 = warp_sum(s0);
    if (bn > 1) s1 = warp_sum(s1);
    if (bn > 2) s2 = warp_sum(s2);
    if (bn > 3) s3 = warp_sum(s3);
    if (lane == 0) {
        y[(size_t)(b0 + 0) * out_stride + r] = s0;
        if (bn > 1) y[(size_t)(b0 + 1) * out_stride + r] = s1;
        if (bn > 2) y[(size_t)(b0 + 2) * out_stride + r] = s2;
        if (bn > 3) y[(size_t)(b0 + 3) * out_stride + r] = s3;
    }
}

// ---- Fused MoE Kernels (ZERO CPU round-trip!) ----
extern "C" __global__ void moe_topk_softmax(
    const float* __restrict__ router,
    int* __restrict__ exp_ids,
    float* __restrict__ exp_w,
    int n_exp, int top_k, int b_cnt
) {
    int b = blockIdx.x;
    if (b >= b_cnt) return;
    int lane = threadIdx.x;
    const float* row = router + (size_t)b * n_exp;
    float mx = -1e30f;
    for (int i = lane; i < n_exp; i += 32) {
        float v = row[i];
        if (v > mx) mx = v;
    }
    mx = warp_max_all(mx);
    float sum = 0.0f;
    for (int i = lane; i < n_exp; i += 32) sum += __expf(row[i] - mx);
    sum = warp_sum_all(sum);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    // Select top_k directly in registers using warp-max iterations (n_exp <= 256 -> 8 rounds!)
    uint32_t used_mask[8] = {0,0,0,0,0,0,0,0};
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = lane; i < n_exp; i += 32) {
            int blk = i >> 5;
            if (!((used_mask[blk] >> (i & 31)) & 1u)) {
                float p = __expf(row[i] - mx) * inv;
                if (p > bv) { bv = p; bi = i; }
            }
        }
        // Warp argmax (break ties by lower index)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == (bi & 31)) used_mask[bi >> 5] |= (1u << (bi & 31));
        if (lane == 0) {
            exp_ids[b * top_k + k] = bi;
            exp_w[b * top_k + k] = bv;
        }
        wsum += bv;
    }
    if (lane == 0 && wsum > 0.0f) {
        float winv = 1.0f / wsum;
        for (int k = 0; k < top_k; ++k) exp_w[b * top_k + k] *= winv;
    }
}

#define DEFINE_MOE_GATE_UP_SB256(NAME, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* __restrict__ w_gate, \
    const uint8_t* __restrict__ w_up, \
    const block_q8_1* __restrict__ xq, \
    const int* __restrict__ exp_ids, \
    float* __restrict__ moe_h, \
    int cols, int ff, int top_k \
) { \
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5)); \
    int s = (int)blockIdx.y; \
    int b = (int)blockIdx.z; \
    if (r >= ff) return; \
    int eid = exp_ids[b * top_k + s]; \
    int lane = threadIdx.x & 31; \
    int sub = lane & 15; \
    int nb256 = cols / 256; \
    int nb32 = cols / 32; \
    size_t row_idx = (size_t)eid * ff + r; \
    const uint8_t* rg = w_gate + row_idx * nb256 * BLK_BYTES; \
    const uint8_t* ru = w_up   + row_idx * nb256 * BLK_BYTES; \
    const block_q8_1* xb = xq + (size_t)b * nb32; \
    float sg = 0.0f, su = 0.0f; \
    for (int bi = (lane >> 4); bi < nb256; bi += 2) { \
        sg += DOT_FN(rg + bi * BLK_BYTES, sub, xb + bi * 8); \
        su += DOT_FN(ru + bi * BLK_BYTES, sub, xb + bi * 8); \
    } \
    sg = warp_sum(sg); \
    su = warp_sum(su); \
    if (lane == 0) moe_h[(size_t)(b * top_k + s) * ff + r] = silu_f(sg) * su; \
}

DEFINE_MOE_GATE_UP_SB256(moe_gu_iq4_xs, 136, dot_iq4_xs_one)
DEFINE_MOE_GATE_UP_SB256(moe_gu_q4_k,   144, dot_q4_k_one)
DEFINE_MOE_GATE_UP_SB256(moe_gu_q5_k,   176, dot_q5_k_one)

extern "C" __global__ void moe_gu_f32(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    const int* __restrict__ exp_ids,
    float* __restrict__ moe_h,
    int cols, int ff, int top_k
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int s = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (r >= ff) return;
    int eid = exp_ids[b * top_k + s];
    int lane = threadIdx.x & 31;
    size_t row_idx = (size_t)eid * ff + r;
    const float* rg = (const float*)(w_gate + row_idx * cols * 4);
    const float* ru = (const float*)(w_up   + row_idx * cols * 4);
    const float* xb = x + (size_t)b * cols;
    float sg = 0.0f, su = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        float xv = xb[i];
        sg += rg[i] * xv;
        su += ru[i] * xv;
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) moe_h[(size_t)(b * top_k + s) * ff + r] = silu_f(sg) * su;
}

#define DEFINE_MOE_DOWN_SB256(NAME, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* __restrict__ w_down, \
    const block_q8_1* __restrict__ hq, \
    const int* __restrict__ exp_ids, \
    float* __restrict__ down_part, \
    int cols, int rows, int top_k \
) { \
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5)); \
    int s = (int)blockIdx.y; \
    int b = (int)blockIdx.z; \
    if (r >= rows) return; \
    int eid = exp_ids[b * top_k + s]; \
    int lane = threadIdx.x & 31; \
    int sub = lane & 15; \
    int nb256 = cols / 256; \
    int nb32 = cols / 32; \
    const uint8_t* rd = w_down + ((size_t)eid * rows + r) * nb256 * BLK_BYTES; \
    const block_q8_1* hb = hq + (size_t)(b * top_k + s) * nb32; \
    float sd = 0.0f; \
    for (int bi = (lane >> 4); bi < nb256; bi += 2) sd += DOT_FN(rd + bi * BLK_BYTES, sub, hb + bi * 8); \
    sd = warp_sum(sd); \
    if (lane == 0) down_part[(size_t)(b * top_k + s) * rows + r] = sd; \
}

DEFINE_MOE_DOWN_SB256(moe_down_q4_k, 144, dot_q4_k_one)
DEFINE_MOE_DOWN_SB256(moe_down_q5_k, 176, dot_q5_k_one)

extern "C" __global__ void moe_down_f32(
    const uint8_t* __restrict__ w_down,
    const float* __restrict__ h,
    const int* __restrict__ exp_ids,
    float* __restrict__ down_part,
    int cols, int rows, int top_k
) {
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int s = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (r >= rows) return;
    int eid = exp_ids[b * top_k + s];
    int lane = threadIdx.x & 31;
    const float* rd = (const float*)(w_down + ((size_t)eid * rows + r) * cols * 4);
    const float* hb = h + (size_t)(b * top_k + s) * cols;
    float sd = 0.0f;
    for (int i = lane; i < cols; i += 32) sd += rd[i] * hb[i];
    sd = warp_sum(sd);
    if (lane == 0) down_part[(size_t)(b * top_k + s) * rows + r] = sd;
}

extern "C" __global__ void shexp_swiglu_dot(
    const float* __restrict__ sg,
    const float* __restrict__ su,
    const float* __restrict__ ginp_w,
    const float* __restrict__ x_in,
    float* __restrict__ sh_h,
    float* __restrict__ sh_gate,
    int ff, int n_embd, int b_cnt
) {
    int b = blockIdx.y;
    if (b >= b_cnt) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ff) sh_h[(size_t)b * ff + i] = silu_f(sg[(size_t)b * ff + i]) * su[(size_t)b * ff + i];
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        int lane = threadIdx.x;
        float dot = 0.0f;
        for (int j = lane; j < n_embd; j += 32) dot += ginp_w[j] * x_in[(size_t)b * n_embd + j];
        dot = warp_sum(dot);
        if (lane == 0) sh_gate[b] = sigmoid_f(dot);
    }
}

extern "C" __global__ void moe_combine_shexp(
    const float* __restrict__ down_part,
    const float* __restrict__ exp_w,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate,
    float* __restrict__ block_out,
    int n_embd, int top_k, int b_cnt
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= b_cnt || i >= n_embd) return;
    float acc = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        acc += down_part[(size_t)(b * top_k + s) * n_embd + i] * exp_w[b * top_k + s];
    }
    if (shexp_out && shexp_gate) acc += shexp_out[(size_t)b * n_embd + i] * shexp_gate[b];
    block_out[(size_t)b * n_embd + i] = acc;
}

// ---- Hyper-Connections & RMSNorm Kernels ----
extern "C" __global__ void grouped_rms_norm_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int group_size, int n_groups, float eps, int b_cnt
) {
    int g = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (g >= n_groups || b >= b_cnt) return;
    int off = b * (group_size * n_groups) + g * group_size;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = x[off + i];
        ss += v * v;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? sm[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) sm[0] = rsqrtf((t / (float)group_size) + eps);
    }
    __syncthreads();
    float sc = sm[0];
    const float* wg = w ? (w + g * group_size) : nullptr;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        out[off + i] = x[off + i] * sc * (wg ? wg[i] : 1.0f);
    }
}

// Fused grouped RMSNorm + Q8_1 quantization (eliminates 80 launches + global round-trips!)
extern "C" __global__ void grouped_rms_norm_q8_1_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    block_q8_1* __restrict__ out_q,
    int group_size, int n_groups, float eps, int b_cnt
) {
    int g = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (g >= n_groups || b >= b_cnt) return;
    int off = b * (group_size * n_groups) + g * group_size;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = x[off + i];
        ss += v * v;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? sm[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) sm[0] = rsqrtf((t / (float)group_size) + eps);
    }
    __syncthreads();
    float sc = sm[0];
    const float* wg = w ? (w + g * group_size) : nullptr;
    int nb_g = group_size / 32;
    int nw = blockDim.x >> 5;
    int q_base = (b * n_groups + g) * nb_g;
    for (int bi = wid; bi < nb_g; bi += nw) {
        int i = bi * 32 + lane;
        float v = x[off + i] * sc * (wg ? wg[i] : 1.0f);
        out[off + i] = v;
        float amax = warp_max_all(v < 0.0f ? -v : v);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = warp_sum_i_all(q);
        int g0 = (lane & ~3);
        int q0 = __shfl(q, g0 + 0, 32);
        int q1 = __shfl(q, g0 + 1, 32);
        int q2 = __shfl(q, g0 + 2, 32);
        int q3 = __shfl(q, g0 + 3, 32);
        if ((lane & 3) == 0) {
            out_q[q_base + bi].qs[lane >> 2] =
                (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
        }
        if (lane == 0) {
            out_q[q_base + bi].d = d;
            out_q[q_base + bi].s = d * (float)qsum;
        }
    }
}

extern "C" __global__ void hc_post_down_q8_1_k(
    const float* __restrict__ lo_inj,
    block_q8_1* __restrict__ lo_act_q,
    float* __restrict__ inject,
    int total_rows, int lr, int hc, int b_cnt
) {
    int bi = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int nb_lr = lr / 32;
    if (bi >= nb_lr || b >= b_cnt) return;
    int lane = threadIdx.x;
    int i = bi * 32 + lane;
    float inv_hc = 1.0f / (float)hc;
    float v = silu_f(lo_inj[(size_t)b * total_rows + i] * inv_hc);
    float amax = warp_max_all(v < 0.0f ? -v : v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int qsum = warp_sum_i_all(q);
    int g0 = (lane & ~3);
    int q0 = __shfl(q, g0 + 0, 32);
    int q1 = __shfl(q, g0 + 1, 32);
    int q2 = __shfl(q, g0 + 2, 32);
    int q3 = __shfl(q, g0 + 3, 32);
    int qb = b * nb_lr + bi;
    if ((lane & 3) == 0) {
        lo_act_q[qb].qs[lane >> 2] =
            (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    }
    if (lane == 0) {
        lo_act_q[qb].d = d;
        lo_act_q[qb].s = d * (float)qsum;
    }
    if (bi == 0 && total_rows >= lr + hc && lane < hc) {
        inject[(size_t)b * hc + lane] = lo_inj[(size_t)b * total_rows + lr + lane] * inv_hc;
    }
}

extern "C" __global__ void hc_apply_gate_q8_1_k(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    block_q8_1* __restrict__ out_q,
    int d, int hc, int b_cnt
) {
    int bi = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int nb_d = d / 32;
    if (bi >= nb_d || b >= b_cnt) return;
    int lane = threadIdx.x;
    int i = bi * 32 + lane;
    float acc = 0.0f;
    float inv_hc = 1.0f / (float)hc;
    size_t base = (size_t)b * d * hc;
    for (int s = 0; s < hc; ++s) {
        acc += xn[base + s * d + i] * sigmoid_f(gate[base + s * d + i]) * inv_hc;
    }
    out[(size_t)b * d + i] = acc;
    float amax = warp_max_all(acc < 0.0f ? -acc : acc);
    float dq = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(acc * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int qsum = warp_sum_i_all(q);
    int g0 = (lane & ~3);
    int q0 = __shfl(q, g0 + 0, 32);
    int q1 = __shfl(q, g0 + 1, 32);
    int q2 = __shfl(q, g0 + 2, 32);
    int q3 = __shfl(q, g0 + 3, 32);
    int qb = b * nb_d + bi;
    if ((lane & 3) == 0) {
        out_q[qb].qs[lane >> 2] =
            (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    }
    if (lane == 0) {
        out_q[qb].d = dq;
        out_q[qb].s = dq * (float)qsum;
    }
}

extern "C" __global__ void hc_post_down_k(
    const float* __restrict__ lo_inj,
    float* __restrict__ lo_act,
    float* __restrict__ inject,
    int total_rows, int lr, int hc, int b_cnt
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= b_cnt || i >= total_rows) return;
    float v = lo_inj[(size_t)b * total_rows + i] / (float)hc;
    if (i < lr) lo_act[(size_t)b * lr + i] = silu_f(v);
    if (total_rows >= lr + hc && i >= lr && i < lr + hc) {
        inject[(size_t)b * hc + (i - lr)] = v;
    }
}

extern "C" __global__ void hc_apply_gate_k(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int d, int hc, int b_cnt
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= b_cnt || i >= d) return;
    float acc = 0.0f;
    float inv_hc = 1.0f / (float)hc;
    size_t base = (size_t)b * d * hc;
    for (int s = 0; s < hc; ++s) {
        acc += xn[base + s * d + i] * sigmoid_f(gate[base + s * d + i]) * inv_hc;
    }
    out[(size_t)b * d + i] = acc;
}

extern "C" __global__ void hc_combine_k(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int d, int hc, int b_cnt
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= b_cnt || i >= d) return;
    float bv = block_out[(size_t)b * d + i];
    for (int s = 0; s < hc; ++s) {
        float g = 2.0f * sigmoid_f(inject[(size_t)b * hc + s]);
        res_hc[(size_t)b * d * hc + s * d + i] += bv * g;
    }
}

extern "C" __global__ void hc_broadcast_emb_k(
    const float* __restrict__ emb,
    float* __restrict__ res_hc,
    int d, int hc, int b_cnt
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= b_cnt || i >= d) return;
    float v = emb[(size_t)b * d + i];
    for (int s = 0; s < hc; ++s) res_hc[(size_t)b * d * hc + s * d + i] = v;
}

// ---- Engram PLE Gate + Dilated Causal Conv1d ----
extern "C" __global__ void ple_gate_k(
    const float* __restrict__ key_n,
    const float* __restrict__ qry_n,
    const float* __restrict__ val,
    float* __restrict__ gated,
    int d, int hc, int b_cnt
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    if (s >= hc || b >= b_cnt) return;
    const float* ks = key_n + ((size_t)b * hc + s) * d;
    const float* qs = qry_n + ((size_t)b * hc + s) * d;
    const float* vb = val + (size_t)b * d;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dot += ks[i] * qs[i];
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    dot = warp_sum(dot);
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float t = (lane < nw) ? sm[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) {
            float sc = t * rsqrtf((float)d);
            float mag = (sc >= 0.0f ? sc : -sc);
            float sg = (sc >= 0.0f ? 1.0f : -1.0f) * sqrtf(mag > 1e-6f ? mag : 1e-6f);
            sm[0] = sigmoid_f(sg);
        }
    }
    __syncthreads();
    float gate = sm[0];
    float* dst = gated + ((size_t)b * hc + s) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = vb[i] * gate;
}

extern "C" __global__ void ple_conv_add_k(
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ cw,
    float* __restrict__ state,
    float* __restrict__ snap0,
    float* __restrict__ snap1,
    float* __restrict__ res_hc,
    int hc_dim, int ks, int dil, int b_cnt, int snap0_b, int snap1_b
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    int hist_len = (ks - 1) * dil;
    float* st = state + (size_t)ch * hist_len;
    const float* cwc = cw + (size_t)ch * ks;
    for (int b = 0; b < b_cnt; ++b) {
        float x = normed[(size_t)b * hc_dim + ch];
        float sum = x * cwc[ks - 1];
        for (int k = 0; k < ks - 1; ++k) sum += st[k * dil] * cwc[k];
        for (int h = 0; h < hist_len - 1; ++h) st[h] = st[h + 1];
        st[hist_len - 1] = x;
        if (b == snap0_b && snap0) {
            float* s0 = snap0 + (size_t)ch * hist_len;
            for (int h = 0; h < hist_len; ++h) s0[h] = st[h];
        }
        if (b == snap1_b && snap1) {
            float* s1 = snap1 + (size_t)ch * hist_len;
            for (int h = 0; h < hist_len; ++h) s1[h] = st[h];
        }
        res_hc[(size_t)b * hc_dim + ch] += gated[(size_t)b * hc_dim + ch] + silu_f(sum);
    }
}

// ---- Gated DeltaNet Kernels (register-resident VGPR state!) ----
extern "C" __global__ void deltanet_conv_silu_k(
    const float* __restrict__ mixed,
    const float* __restrict__ cw,
    float* __restrict__ conv_state,
    float* __restrict__ snap0,
    float* __restrict__ snap1,
    float* __restrict__ conv_out,
    int mixed_stride, int conv_dim, int ks, int b_cnt, int snap0_b, int snap1_b
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    int hist = ks - 1;
    float* st = conv_state + (size_t)ch * hist;
    const float* cwc = cw + (size_t)ch * ks;
    for (int b = 0; b < b_cnt; ++b) {
        float x = mixed[(size_t)b * mixed_stride + ch];
        float sum = x * cwc[ks - 1];
        for (int j = 0; j < hist; ++j) sum += st[j] * cwc[j];
        for (int j = 0; j < hist - 1; ++j) st[j] = st[j + 1];
        if (hist > 0) st[hist - 1] = x;
        if (b == snap0_b && snap0) {
            for (int j = 0; j < hist; ++j) snap0[(size_t)ch * hist + j] = st[j];
        }
        if (b == snap1_b && snap1) {
            for (int j = 0; j < hist; ++j) snap1[(size_t)ch * hist + j] = st[j];
        }
        conv_out[(size_t)b * conv_dim + ch] = silu_f(sum);
    }
}

extern "C" __global__ void deltanet_l2norm_qk_k(
    float* __restrict__ conv_out,
    int conv_dim, int nk, int hd, int b_cnt
) {
    int h = blockIdx.x; // 0 .. 2*nk - 1
    int b = blockIdx.y;
    if (h >= 2 * nk || b >= b_cnt) return;
    int lane = threadIdx.x;
    float* p = conv_out + (size_t)b * conv_dim + h * hd;
    float ss = 0.0f;
    for (int i = lane; i < hd; i += 32) { float v = p[i]; ss += v * v; }
    ss = warp_sum_all(ss);
    float inv = rsqrtf(ss + 1e-6f);
    for (int i = lane; i < hd; i += 32) p[i] *= inv;
}

extern "C" __global__ void deltanet_ba_prep_k(
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int nv, int b_cnt
) {
    int hv = threadIdx.x;
    int b = blockIdx.x;
    if (hv >= nv || b >= b_cnt) return;
    const float* bab = ba + (size_t)b * (nv * 2);
    beta_out[(size_t)b * nv + hv] = sigmoid_f(bab[hv]);
    float dt = ssm_dt ? ssm_dt[hv] : 0.0f;
    float a = ssm_a ? ssm_a[hv] : -1.0f;
    decay_out[(size_t)b * nv + hv] = __expf(softplus_f(bab[nv + hv] + dt) * a);
}

// 1 wave (32 lanes) owns 1 independent row `j` of M[hv] (128 floats = float4/lane in VGPRs!).
// grid = (nv, hd / 8), blockDim = 256 (8 waves / block).
extern "C" __global__ void gated_deltanet_step_vgpr(
    const float* __restrict__ conv_out,
    const float* __restrict__ decay_all,
    const float* __restrict__ beta_all,
    float* __restrict__ state_all,
    float* __restrict__ snap0_all,
    float* __restrict__ snap1_all,
    float* __restrict__ core_out,
    int conv_dim, int nk, int nv, int hd, int b_cnt, int snap0_b, int snap1_b
) {
    int hv = blockIdx.x;
    int j = (int)blockIdx.y * 8 + (threadIdx.x >> 5);
    if (hv >= nv || j >= hd) return;
    int lane = threadIdx.x & 31;
    int hk = hv % nk;
    int qk_dim = nk * hd;
    float scale = rsqrtf((float)hd);

    size_t row_off = ((size_t)hv * hd + j) * hd;
    f32x4* m_row = (f32x4*)(state_all + row_off);
    f32x4 m = m_row[lane];

    for (int b = 0; b < b_cnt; ++b) {
        const float* cb = conv_out + (size_t)b * conv_dim;
        f32x4 q4 = ((const f32x4*)(cb + hk * hd))[lane];
        f32x4 k4 = ((const f32x4*)(cb + qk_dim + hk * hd))[lane];
        float v_j = cb[2 * qk_dim + hv * hd + j];
        float dec = decay_all[(size_t)b * nv + hv];
        float bv = beta_all[(size_t)b * nv + hv];

        m.x *= dec; m.y *= dec; m.z *= dec; m.w *= dec;
        float dk = m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w;
        dk = warp_sum_all(dk);
        float dj = (v_j - dk) * bv;
        m.x += dj * k4.x; m.y += dj * k4.y; m.z += dj * k4.z; m.w += dj * k4.w;
        float dq = m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w;
        dq = warp_sum_all(dq);
        if (lane == 0) core_out[((size_t)b * nv + hv) * hd + j] = dq * scale;
        if (b == snap0_b && snap0_all) ((f32x4*)(snap0_all + row_off))[lane] = m;
        if (b == snap1_b && snap1_all) ((f32x4*)(snap1_all + row_off))[lane] = m;
    }
    m_row[lane] = m;
}

extern "C" __global__ void ssm_norm_gate_k(
    const float* __restrict__ core_out,
    const float* __restrict__ mixed,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int mixed_stride, int z_off, int nv, int hd, float eps, int b_cnt
) {
    int hv = blockIdx.x;
    int b = blockIdx.y;
    if (hv >= nv || b >= b_cnt) return;
    int lane = threadIdx.x;
    int s = hv * hd;
    const float* x = core_out + (size_t)b * (nv * hd) + s;
    const float* z = mixed + (size_t)b * mixed_stride + z_off + s;
    float ss = 0.0f;
    for (int i = lane; i < hd; i += 32) { float v = x[i]; ss += v * v; }
    ss = warp_sum_all(ss);
    float inv = rsqrtf((ss / (float)hd) + eps);
    float* o = out + (size_t)b * (nv * hd) + s;
    for (int i = lane; i < hd; i += 32) {
        float w = norm_w ? norm_w[i] : 1.0f;
        o[i] = x[i] * inv * w * sigmoid_f(z[i]);
    }
}

// ---- Full-Attention Prep (de-interleave, QK-norm, IMRoPE, KV Cache write) ----
extern "C" __global__ void qkv_prep_imrope_kv_k(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int n_heads, int n_kv_heads, int hd, int rope_dim, float freq_base, float eps,
    int pos0, int b_cnt, int kv_is_q8, int q_has_gate, int kv_only
) {
    int h = (int)blockIdx.x + (kv_only ? n_heads : 0);
    int b = blockIdx.y;
    int total_h = n_heads + 2 * n_kv_heads;
    if (h >= total_h || b >= b_cnt) return;
    int lane = threadIdx.x;
    int pos = pos0 + b;

    if (h < n_heads) {
        // De-interleave Q and gate + RMSNorm + IMRoPE
        const float* src = q_has_gate
            ? (qg_in + (size_t)b * (n_heads * hd * 2) + h * hd * 2)
            : (qg_in + (size_t)b * (n_heads * hd) + h * hd);
        float* qo = q_out + ((size_t)b * n_heads + h) * hd;
        float* go = gate_out + ((size_t)b * n_heads + h) * hd;
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) {
            float v = src[i];
            ss += v * v;
            go[i] = q_has_gate ? src[hd + i] : 10.0f;
        }
        ss = warp_sum_all(ss);
        float inv = rsqrtf((ss / (float)hd) + eps);
        int half = rope_dim / 2;
        for (int i = lane; i < hd; i += 32) {
            float w = q_norm_w ? q_norm_w[i] : 1.0f;
            qo[i] = src[i] * inv * w;
        }
        __syncwarp();
        for (int i = lane; i < half; i += 32) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
            float sn, cs;
            __sincosf(theta, &sn, &cs);
            float x0 = qo[i];
            float x1 = qo[i + half];
            qo[i]        = x0 * cs - x1 * sn;
            qo[i + half] = x0 * sn + x1 * cs;
        }
    } else if (h < n_heads + n_kv_heads) {
        // K head: RMSNorm + IMRoPE + write cache
        int kvh = h - n_heads;
        int kv_dim = n_kv_heads * hd;
        const float* src = k_in + (size_t)b * kv_dim + kvh * hd;
        __shared__ float kbuf[256];
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) { float v = src[i]; ss += v * v; }
        ss = warp_sum_all(ss);
        float inv = rsqrtf((ss / (float)hd) + eps);
        for (int i = lane; i < hd; i += 32) {
            float w = k_norm_w ? k_norm_w[i] : 1.0f;
            kbuf[i] = src[i] * inv * w;
        }
        __syncwarp();
        int half = rope_dim / 2;
        for (int i = lane; i < half; i += 32) {
            float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
            float sn, cs;
            __sincosf(theta, &sn, &cs);
            float x0 = kbuf[i];
            float x1 = kbuf[i + half];
            kbuf[i]        = x0 * cs - x1 * sn;
            kbuf[i + half] = x0 * sn + x1 * cs;
        }
        __syncwarp();
        if (kv_is_q8) {
            int nb_h = hd / 32;
            size_t row_bytes = (size_t)n_kv_heads * nb_h * 36; // 4B float scale + 32B i8
            uint8_t* dst = k_cache + (size_t)pos * row_bytes + kvh * nb_h * 36;
            for (int bi = 0; bi < nb_h; ++bi) {
                float v = kbuf[bi * 32 + lane];
                float amax = warp_max_all(v < 0.0f ? -v : v);
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                uint8_t* blk = dst + bi * 36;
                if (lane == 0) *(float*)blk = d;
                ((int8_t*)(blk + 4))[lane] = (int8_t)q;
            }
        } else {
            uint16_t* dst = ((uint16_t*)k_cache) + (size_t)pos * kv_dim + kvh * hd;
            for (int i = lane; i < hd; i += 32) dst[i] = f32_to_f16(kbuf[i]);
        }
    } else {
        // V head: write cache directly
        int kvh = h - n_heads - n_kv_heads;
        int kv_dim = n_kv_heads * hd;
        const float* src = v_in + (size_t)b * kv_dim + kvh * hd;
        if (kv_is_q8) {
            int nb_h = hd / 32;
            size_t row_bytes = (size_t)n_kv_heads * nb_h * 36;
            uint8_t* dst = v_cache + (size_t)pos * row_bytes + kvh * nb_h * 36;
            for (int bi = 0; bi < nb_h; ++bi) {
                float v = src[bi * 32 + lane];
                float amax = warp_max_all(v < 0.0f ? -v : v);
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                uint8_t* blk = dst + bi * 36;
                if (lane == 0) *(float*)blk = d;
                ((int8_t*)(blk + 4))[lane] = (int8_t)q;
            }
        } else {
            uint16_t* dst = ((uint16_t*)v_cache) + (size_t)pos * kv_dim + kvh * hd;
            for (int i = lane; i < hd; i += 32) dst[i] = f32_to_f16(src[i]);
        }
    }
}

// Split-K Flash-Decoding (1 wave = 32 lanes, head_dim <= 256 -> 8 floats/lane in VGPRs!)
// grid = (n_heads, split_k, b_cnt), blockDim = 32
extern "C" __global__ void gqa_flash_decode_k(
    const float* __restrict__ q_all,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ gate_all,
    float* __restrict__ part_m,   // [b_cnt, n_heads, split_k]
    float* __restrict__ part_l,
    float* __restrict__ part_acc, // [b_cnt, n_heads, split_k, hd]
    float* __restrict__ out_direct, // used when split_k == 1
    int n_heads, int n_kv_heads, int hd, int pos0, int split_k, int kv_is_q8
) {
    int h = blockIdx.x;
    int sk = blockIdx.y;
    int b = blockIdx.z;
    int lane = threadIdx.x;
    int group = n_heads / n_kv_heads;
    int kvh = h / group;
    int n_pos = pos0 + b + 1;
    int chunk = (n_pos + split_k - 1) / split_k;
    int t0 = sk * chunk;
    int t1 = t0 + chunk; if (t1 > n_pos) t1 = n_pos;
    float scale = rsqrtf((float)hd);
    const float* qh = q_all + ((size_t)b * n_heads + h) * hd;

    int per_lane = hd / 32; // 8 when hd=256
    float qreg[8];
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qreg[k] = (k < per_lane) ? qh[k * 32 + lane] : 0.0f;
        acc[k] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;
    int nb_h = hd / 32;
    size_t q8_stride = (size_t)n_kv_heads * nb_h * 36;
    int kv_dim = n_kv_heads * hd;

    for (int t = t0; t < t1; ++t) {
        float dot = 0.0f;
        if (kv_is_q8) {
            const uint8_t* kp = k_cache + (size_t)t * q8_stride + kvh * nb_h * 36;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < per_lane) {
                    const uint8_t* blk = kp + k * 36;
                    float kd = *(const float*)blk;
                    int8_t kq = ((const int8_t*)(blk + 4))[lane];
                    dot += qreg[k] * kd * (float)kq;
                }
            }
        } else {
            const uint16_t* kp = ((const uint16_t*)k_cache) + (size_t)t * kv_dim + kvh * hd;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < per_lane) dot += qreg[k] * f16_to_f32(kp[k * 32 + lane]);
            }
        }
        float sc = warp_sum_all(dot) * scale;
        float m_new = (sc > m) ? sc : m;
        float alpha = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
        float p = __expf(sc - m_new);
        l = l * alpha + p;
        m = m_new;
        if (kv_is_q8) {
            const uint8_t* vp = v_cache + (size_t)t * q8_stride + kvh * nb_h * 36;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < per_lane) {
                    const uint8_t* blk = vp + k * 36;
                    float vd = *(const float*)blk;
                    int8_t vq = ((const int8_t*)(blk + 4))[lane];
                    acc[k] = acc[k] * alpha + p * vd * (float)vq;
                }
            }
        } else {
            const uint16_t* vp = ((const uint16_t*)v_cache) + (size_t)t * kv_dim + kvh * hd;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < per_lane) acc[k] = acc[k] * alpha + p * f16_to_f32(vp[k * 32 + lane]);
            }
        }
    }

    if (split_k == 1) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* od = out_direct + ((size_t)b * n_heads + h) * hd;
        const float* gd = gate_all + ((size_t)b * n_heads + h) * hd;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < per_lane) od[k * 32 + lane] = acc[k] * inv_l * sigmoid_f(gd[k * 32 + lane]);
        }
    } else {
        size_t idx = ((size_t)b * n_heads + h) * split_k + sk;
        if (lane == 0) { part_m[idx] = m; part_l[idx] = l; }
        float* pa = part_acc + idx * hd;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < per_lane) pa[k * 32 + lane] = acc[k];
        }
    }
}

extern "C" __global__ void gqa_splitk_reduce_gate_k(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_acc,
    const float* __restrict__ gate_all,
    float* __restrict__ out,
    int n_heads, int hd, int split_k
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    size_t base = ((size_t)b * n_heads + h) * split_k;
    float m = -1e30f;
    for (int s = 0; s < split_k; ++s) {
        float ms = part_m[base + s];
        if (part_l[base + s] > 0.0f && ms > m) m = ms;
    }
    float l = 0.0f;
    int per_lane = hd / 32;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = __expf(part_m[base + s] - m);
        l += ls * w;
        const float* pa = part_acc + (base + s) * hd;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < per_lane) acc[k] += pa[k * 32 + lane] * w;
        }
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* od = out + ((size_t)b * n_heads + h) * hd;
    const float* gd = gate_all + ((size_t)b * n_heads + h) * hd;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < per_lane) od[k * 32 + lane] = acc[k] * inv_l * sigmoid_f(gd[k * 32 + lane]);
    }
}

// ---- MTP Concat [e_norm; h_norm[s]] helper ----
extern "C" __global__ void mtp_concat_eh_k(
    const float* __restrict__ e_norm,
    const float* __restrict__ h_norm,
    float* __restrict__ eh_in,
    int d, int hc, int b_cnt
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    if (s >= hc || b >= b_cnt) return;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float* dst = eh_in + ((size_t)b * hc + s) * (d * 2);
        dst[i] = e_norm[(size_t)b * d + i];
        dst[d + i] = h_norm[((size_t)b * hc + s) * d + i];
    }
}

// ---- Two-stage GPU Argmax (transfers 4 bytes instead of 1 MB logits!) ----
extern "C" __global__ void argmax_stage1_k(
    const float* __restrict__ logits,
    float* __restrict__ part_v,
    uint32_t* __restrict__ part_i,
    int vocab, int n_blocks, int b_cnt
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    if (b >= b_cnt) return;
    const float* row = logits + (size_t)b * vocab;
    float bv = -1e30f;
    uint32_t bi = 0;
    int stride = n_blocks * blockDim.x;
    for (int i = blk * blockDim.x + threadIdx.x; i < vocab; i += stride) {
        float v = row[i];
        if (v > bv) { bv = v; bi = (uint32_t)i; }
    }
    __shared__ float smv[8];
    __shared__ uint32_t smi[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        uint32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { smv[wid] = bv; smi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? smv[lane] : -1e30f;
        bi = (lane < 8) ? smi[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            uint32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_v[(size_t)b * n_blocks + blk] = bv;
            part_i[(size_t)b * n_blocks + blk] = bi;
        }
    }
}

extern "C" __global__ void argmax_stage2_k(
    const float* __restrict__ part_v,
    const uint32_t* __restrict__ part_i,
    uint32_t* __restrict__ out_ids,
    int n_blocks, int b_cnt
) {
    int b = blockIdx.x;
    if (b >= b_cnt) return;
    int lane = threadIdx.x;
    float bv = -1e30f;
    uint32_t bi = 0;
    for (int i = lane; i < n_blocks; i += 32) {
        float v = part_v[(size_t)b * n_blocks + i];
        uint32_t idx = part_i[(size_t)b * n_blocks + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(bv, off, 32);
        uint32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[b] = bi;
}
"#;

#[derive(Clone, Copy)]
struct GpuWeight {
    ptr: *mut core::ffi::c_void,
    qtype: GgmlType,
    cols: usize,
    rows: usize,
    is_mapped: bool,
}

unsafe impl Send for GpuWeight {}
unsafe impl Sync for GpuWeight {}

struct LayerKvGpu {
    k_ptr: *mut core::ffi::c_void,
    v_ptr: *mut core::ffi::c_void,
    ssm_ptr: *mut core::ffi::c_void,
    ssm_bytes: usize,
    conv_ptr: *mut core::ffi::c_void,
    conv_bytes: usize,
    ple_conv_ptr: *mut core::ffi::c_void,
    ple_conv_bytes: usize,
    snap_ssm_off: usize,
    snap_conv_off: usize,
    snap_ple_off: usize,
}

unsafe impl Send for LayerKvGpu {}
unsafe impl Sync for LayerKvGpu {}

struct GpuSlot {
    layers: Vec<LayerKvGpu>,
    h_trunk_ptr: *mut core::ffi::c_void, // [n_embd * hc] latest trunk residual for MTP
}

unsafe impl Send for GpuSlot {}
unsafe impl Sync for GpuSlot {}

pub struct StageProfiler {
    enabled: bool,
    hc_ms: f64,
    ple_ms: f64,
    deltanet_ms: f64,
    attn_ms: f64,
    moe_vram_ms: f64,
    moe_pcie_ms: f64,
    lm_head_ms: f64,
    mtp_ms: f64,
    calls: usize,
}

impl StageProfiler {
    fn new() -> Self {
        Self {
            enabled: std::env::var("FERRUM_PROFILE").ok().as_deref() == Some("1"),
            hc_ms: 0.0, ple_ms: 0.0, deltanet_ms: 0.0, attn_ms: 0.0,
            moe_vram_ms: 0.0, moe_pcie_ms: 0.0, lm_head_ms: 0.0, mtp_ms: 0.0, calls: 0,
        }
    }
    pub fn reset(&mut self) {
        self.hc_ms = 0.0; self.ple_ms = 0.0; self.deltanet_ms = 0.0; self.attn_ms = 0.0;
        self.moe_vram_ms = 0.0; self.moe_pcie_ms = 0.0; self.lm_head_ms = 0.0; self.mtp_ms = 0.0; self.calls = 0;
    }
    pub fn print_if_enabled(&self, tag: &str) {
        if !self.enabled { return; }
        let tot = self.hc_ms + self.ple_ms + self.deltanet_ms + self.attn_ms
            + self.moe_vram_ms + self.moe_pcie_ms + self.lm_head_ms + self.mtp_ms;
        eprintln!(
            "ferrum-prof [{}] total={:.2}ms (hc={:.2} ple={:.2} ssm={:.2} attn={:.2} moe_vram={:.2} moe_pcie={:.2} lm={:.2} mtp={:.2}) calls={}",
            tag, tot, self.hc_ms, self.ple_ms, self.deltanet_ms, self.attn_ms,
            self.moe_vram_ms, self.moe_pcie_ms, self.lm_head_ms, self.mtp_ms, self.calls
        );
    }
}

struct Kernels {
    quantize_q8_1: *mut core::ffi::c_void,
    embed_tok_q5_k: *mut core::ffi::c_void,
    embed_tok_f32: *mut core::ffi::c_void,
    gemm_iq4_xs: *mut core::ffi::c_void,
    gemm_iq4_xs_b8: *mut core::ffi::c_void,
    gemm_q4_k: *mut core::ffi::c_void,
    gemm_q4_k_b8: *mut core::ffi::c_void,
    gemm_q5_k: *mut core::ffi::c_void,
    gemm_q5_k_b8: *mut core::ffi::c_void,
    gemm_q6_k: *mut core::ffi::c_void,
    gemm_q6_k_b8: *mut core::ffi::c_void,
    lm_head_q6_k_lds: *mut core::ffi::c_void,
    gemm_q8_0: *mut core::ffi::c_void,
    gemm_q8_0_row1: *mut core::ffi::c_void,
    gemm_q8_0_b8: *mut core::ffi::c_void,
    gemm_bf16: *mut core::ffi::c_void,
    gemm_f16: *mut core::ffi::c_void,
    gemm_f32: *mut core::ffi::c_void,
    gemm_f32_row1: *mut core::ffi::c_void,
    moe_topk_softmax: *mut core::ffi::c_void,
    moe_build_unique: *mut core::ffi::c_void,
    moe_gu_iq4_xs: *mut core::ffi::c_void,
    moe_gu_q4_k: *mut core::ffi::c_void,
    moe_gu_q5_k: *mut core::ffi::c_void,
    moe_gu_f32: *mut core::ffi::c_void,
    moe_gu_grp_iq4_xs: *mut core::ffi::c_void,
    moe_gu_grp_q4_k: *mut core::ffi::c_void,
    moe_gu_grp_q5_k: *mut core::ffi::c_void,
    moe_down_q4_k: *mut core::ffi::c_void,
    moe_down_q5_k: *mut core::ffi::c_void,
    moe_down_f32: *mut core::ffi::c_void,
    moe_down_grp_q4_k: *mut core::ffi::c_void,
    moe_down_grp_q5_k: *mut core::ffi::c_void,
    shexp_swiglu_dot: *mut core::ffi::c_void,
    moe_combine_shexp: *mut core::ffi::c_void,
    grouped_rms_norm: *mut core::ffi::c_void,
    grouped_rms_norm_q8_1: *mut core::ffi::c_void,
    hc_post_down: *mut core::ffi::c_void,
    hc_post_down_q8_1: *mut core::ffi::c_void,
    hc_apply_gate: *mut core::ffi::c_void,
    hc_apply_gate_q8_1: *mut core::ffi::c_void,
    hc_combine: *mut core::ffi::c_void,
    hc_broadcast_emb: *mut core::ffi::c_void,
    ple_gate: *mut core::ffi::c_void,
    ple_conv_add: *mut core::ffi::c_void,
    deltanet_conv_silu: *mut core::ffi::c_void,
    deltanet_l2norm_qk: *mut core::ffi::c_void,
    deltanet_ba_prep: *mut core::ffi::c_void,
    deltanet_step: *mut core::ffi::c_void,
    ssm_norm_gate: *mut core::ffi::c_void,
    qkv_prep_imrope_kv: *mut core::ffi::c_void,
    gqa_flash_decode: *mut core::ffi::c_void,
    gqa_splitk_reduce: *mut core::ffi::c_void,
    mtp_concat_eh: *mut core::ffi::c_void,
    argmax_stage1: *mut core::ffi::c_void,
    argmax_stage2: *mut core::ffi::c_void,
}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

struct ScratchBufs {
    emb: *mut core::ffi::c_void,
    emb_host: *mut core::ffi::c_void,
    ple_emb_host: *mut core::ffi::c_void,
    ple_emb_mapped_dev: *mut core::ffi::c_void,
    res_hc: *mut core::ffi::c_void,
    xn: *mut core::ffi::c_void,
    xq: *mut core::ffi::c_void,
    lo_inj: *mut core::ffi::c_void,
    lo_act: *mut core::ffi::c_void,
    inject: *mut core::ffi::c_void,
    hc_gate: *mut core::ffi::c_void,
    block_in: *mut core::ffi::c_void,
    block_in_q: *mut core::ffi::c_void,
    block_out: *mut core::ffi::c_void,
    // PLE
    ple_key: *mut core::ffi::c_void,
    ple_key_n: *mut core::ffi::c_void,
    ple_qry_n: *mut core::ffi::c_void,
    ple_val: *mut core::ffi::c_void,
    ple_gated: *mut core::ffi::c_void,
    ple_normed: *mut core::ffi::c_void,
    // DeltaNet
    dn_mixed: *mut core::ffi::c_void,
    dn_conv: *mut core::ffi::c_void,
    dn_ba: *mut core::ffi::c_void,
    dn_decay: *mut core::ffi::c_void,
    dn_beta: *mut core::ffi::c_void,
    dn_core: *mut core::ffi::c_void,
    dn_norm: *mut core::ffi::c_void,
    dn_norm_q: *mut core::ffi::c_void,
    // Full Attn
    fa_qg: *mut core::ffi::c_void,
    fa_q: *mut core::ffi::c_void,
    fa_gate: *mut core::ffi::c_void,
    fa_k: *mut core::ffi::c_void,
    fa_v: *mut core::ffi::c_void,
    fa_out: *mut core::ffi::c_void,
    fa_out_q: *mut core::ffi::c_void,
    fa_pm: *mut core::ffi::c_void,
    fa_pl: *mut core::ffi::c_void,
    fa_pa: *mut core::ffi::c_void,
    // MoE
    router: *mut core::ffi::c_void,
    exp_ids: *mut core::ffi::c_void,
    exp_w: *mut core::ffi::c_void,
    u_eids: *mut core::ffi::c_void,
    u_off: *mut core::ffi::c_void,
    u_pairs: *mut core::ffi::c_void,
    u_cnt_dev: *mut core::ffi::c_void,
    moe_h: *mut core::ffi::c_void,
    moe_hq: *mut core::ffi::c_void,
    down_part: *mut core::ffi::c_void,
    sh_g: *mut core::ffi::c_void,
    sh_u: *mut core::ffi::c_void,
    sh_h: *mut core::ffi::c_void,
    sh_hq: *mut core::ffi::c_void,
    sh_out: *mut core::ffi::c_void,
    sh_gate: *mut core::ffi::c_void,
    // Non-overlapping scratch arenas (saves ~144 MiB VRAM at MAX_BATCH=256!)
    arena: *mut core::ffi::c_void,
    q_arena: *mut core::ffi::c_void,
    // MTP
    mtp_e_norm: *mut core::ffi::c_void,
    mtp_h_in: *mut core::ffi::c_void,
    mtp_h_norm: *mut core::ffi::c_void,
    mtp_eh_in: *mut core::ffi::c_void,
    mtp_eh_q: *mut core::ffi::c_void,
    mtp_res_hc: *mut core::ffi::c_void,
    h_batch_dev: *mut core::ffi::c_void, // [MAX_BATCH * hc_dim]
    // Logits & argmax
    logits: *mut core::ffi::c_void,
    logits_host: *mut core::ffi::c_void,
    argmax_pv: *mut core::ffi::c_void,
    argmax_pi: *mut core::ffi::c_void,
    argmax_out_host: *mut core::ffi::c_void,
    argmax_out_dev: *mut core::ffi::c_void,
    draft_tok_dev: *mut core::ffi::c_void,
    draft_out_host: *mut core::ffi::c_void,
    draft_out_dev: *mut core::ffi::c_void,
}

unsafe impl Send for ScratchBufs {}
unsafe impl Sync for ScratchBufs {}

pub struct RocmQwen4Plan {
    module: *mut core::ffi::c_void,
    k: Kernels,
    weights: HashMap<String, GpuWeight>,
    owned_bufs: Vec<RocmBuffer>,
    slots: Vec<GpuSlot>,
    snap_bufs: [*mut core::ffi::c_void; 2],
    snap_prefill_host: *mut core::ffi::c_void,
    prefill_snap: Mutex<Option<(usize, usize)>>,
    snap_total_bytes: usize,
    sc: ScratchBufs,
    ev_a: Option<*mut core::ffi::c_void>,
    ev_b: Option<*mut core::ffi::c_void>,
    kv_is_q8: bool,
    slot_ctx: usize,
    hc_dim: usize,
    pub vram_used_bytes: u64,
    pub mapped_used_bytes: u64,
    prof: Mutex<StageProfiler>,
    mu: Mutex<()>,
}

unsafe impl Send for RocmQwen4Plan {}
unsafe impl Sync for RocmQwen4Plan {}

impl RocmQwen4Plan {
    pub fn try_build(
        rocm: &RocmBackend,
        gguf: &GgufModelFile,
        cfg: &ModelConfig,
        n_slots: usize,
        slot_ctx: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
        n_cpu_moe: usize,
    ) -> Result<Self, String> {
        rocm.set_device_active();
        if !cfg.arch.is_qwen4() {
            return Err("not qwen4exp".to_string());
        }
        let module = rocm.compile_module_from_src(HIP_QWEN4_SRC, "ferrum_qwen4")?;
        let get_k = |nm: &str| rocm.module_get_fn(module, nm);
        let k = Kernels {
            quantize_q8_1: get_k("quantize_q8_1")?,
            embed_tok_q5_k: get_k("embed_tok_q5_k")?,
            embed_tok_f32: get_k("embed_tok_f32")?,
            gemm_iq4_xs: get_k("q4_gemm_iq4_xs")?,
            gemm_iq4_xs_b8: get_k("q4_gemm_iq4_xs_b8")?,
            gemm_q4_k: get_k("q4_gemm_q4_k")?,
            gemm_q4_k_b8: get_k("q4_gemm_q4_k_b8")?,
            gemm_q5_k: get_k("q4_gemm_q5_k")?,
            gemm_q5_k_b8: get_k("q4_gemm_q5_k_b8")?,
            gemm_q6_k: get_k("q4_gemm_q6_k")?,
            gemm_q6_k_b8: get_k("q4_gemm_q6_k_b8")?,
            lm_head_q6_k_lds: get_k("q4_lm_head_q6_k_lds")?,
            gemm_q8_0: get_k("q4_gemm_q8_0")?,
            gemm_q8_0_row1: get_k("q4_gemm_q8_0_row1")?,
            gemm_q8_0_b8: get_k("q4_gemm_q8_0_b8")?,
            gemm_bf16: get_k("q4_gemm_bf16")?,
            gemm_f16: get_k("q4_gemm_f16")?,
            gemm_f32: get_k("q4_gemm_f32")?,
            gemm_f32_row1: get_k("q4_gemm_f32_row1")?,
            moe_topk_softmax: get_k("moe_topk_softmax")?,
            moe_build_unique: get_k("moe_build_unique_k")?,
            moe_gu_iq4_xs: get_k("moe_gu_iq4_xs")?,
            moe_gu_q4_k: get_k("moe_gu_q4_k")?,
            moe_gu_q5_k: get_k("moe_gu_q5_k")?,
            moe_gu_f32: get_k("moe_gu_f32")?,
            moe_gu_grp_iq4_xs: get_k("moe_gu_grp_iq4_xs")?,
            moe_gu_grp_q4_k: get_k("moe_gu_grp_q4_k")?,
            moe_gu_grp_q5_k: get_k("moe_gu_grp_q5_k")?,
            moe_down_q4_k: get_k("moe_down_q4_k")?,
            moe_down_q5_k: get_k("moe_down_q5_k")?,
            moe_down_f32: get_k("moe_down_f32")?,
            moe_down_grp_q4_k: get_k("moe_down_grp_q4_k")?,
            moe_down_grp_q5_k: get_k("moe_down_grp_q5_k")?,
            shexp_swiglu_dot: get_k("shexp_swiglu_dot")?,
            moe_combine_shexp: get_k("moe_combine_shexp")?,
            grouped_rms_norm: get_k("grouped_rms_norm_k")?,
            grouped_rms_norm_q8_1: get_k("grouped_rms_norm_q8_1_k")?,
            hc_post_down: get_k("hc_post_down_k")?,
            hc_post_down_q8_1: get_k("hc_post_down_q8_1_k")?,
            hc_apply_gate: get_k("hc_apply_gate_k")?,
            hc_apply_gate_q8_1: get_k("hc_apply_gate_q8_1_k")?,
            hc_combine: get_k("hc_combine_k")?,
            hc_broadcast_emb: get_k("hc_broadcast_emb_k")?,
            ple_gate: get_k("ple_gate_k")?,
            ple_conv_add: get_k("ple_conv_add_k")?,
            deltanet_conv_silu: get_k("deltanet_conv_silu_k")?,
            deltanet_l2norm_qk: get_k("deltanet_l2norm_qk_k")?,
            deltanet_ba_prep: get_k("deltanet_ba_prep_k")?,
            deltanet_step: get_k("gated_deltanet_step_vgpr")?,
            ssm_norm_gate: get_k("ssm_norm_gate_k")?,
            qkv_prep_imrope_kv: get_k("qkv_prep_imrope_kv_k")?,
            gqa_flash_decode: get_k("gqa_flash_decode_k")?,
            gqa_splitk_reduce: get_k("gqa_splitk_reduce_gate_k")?,
            mtp_concat_eh: get_k("mtp_concat_eh_k")?,
            argmax_stage1: get_k("argmax_stage1_k")?,
            argmax_stage2: get_k("argmax_stage2_k")?,
        };

        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;
        let kv_is_q8 = ctk == KvQuant::Q8_0 && ctv == KvQuant::Q8_0;
        let kv_dim = cfg.kv_dim();
        let kv_row_bytes = if kv_is_q8 {
            cfg.n_kv_heads * (cfg.head_dim / 32) * 36
        } else {
            kv_dim * 2
        };

        // 1. Allocate GPU KV + recurrent states FIRST, plus ONE shared rollback snapshot pair across slots!
        let total_layers = cfg.n_layers + cfg.n_nextn_layers;
        let mut slots = Vec::with_capacity(n_slots);
        let mut state_bytes_total = 0u64;
        let mut shared_snap_total = 0usize;
        for _ in 0..n_slots {
            let mut layers_gpu = Vec::with_capacity(total_layers);
            let mut snap_total = 0usize;
            for l in 0..total_layers {
                let is_recr = l < cfg.n_layers && cfg.is_recurrent_layer(l);
                let has_ple = l < cfg.n_layers
                    && (cfg.is_ple_layer(l) || gguf.tensors.contains_key(&format!("blk.{}.ple_key.weight", l)));
                let k_bytes = if is_recr { 0 } else { slot_ctx * kv_row_bytes };
                let (k_ptr, v_ptr) = if k_bytes > 0 {
                    let kp = rocm.raw_alloc_dev(k_bytes)?;
                    let vp = rocm.raw_alloc_dev(k_bytes)?;
                    unsafe {
                        let _ = rocm.raw_memset_async(kp, 0, k_bytes);
                        let _ = rocm.raw_memset_async(vp, 0, k_bytes);
                    }
                    state_bytes_total += (k_bytes * 2) as u64;
                    (kp, vp)
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut())
                };
                let ssm_bytes = if is_recr { cfg.ssm_state_len() * 4 } else { 0 };
                let conv_bytes = if is_recr { cfg.conv_state_len() * 4 } else { 0 };
                let ple_conv_bytes = if has_ple { cfg.ple_conv_len() * 4 } else { 0 };
                let ssm_ptr = if ssm_bytes > 0 {
                    let p = rocm.raw_alloc_dev(ssm_bytes)?;
                    unsafe { let _ = rocm.raw_memset_async(p, 0, ssm_bytes); }
                    state_bytes_total += ssm_bytes as u64;
                    p
                } else { std::ptr::null_mut() };
                let conv_ptr = if conv_bytes > 0 {
                    let p = rocm.raw_alloc_dev(conv_bytes)?;
                    unsafe { let _ = rocm.raw_memset_async(p, 0, conv_bytes); }
                    state_bytes_total += conv_bytes as u64;
                    p
                } else { std::ptr::null_mut() };
                let ple_conv_ptr = if ple_conv_bytes > 0 {
                    let p = rocm.raw_alloc_dev(ple_conv_bytes)?;
                    unsafe { let _ = rocm.raw_memset_async(p, 0, ple_conv_bytes); }
                    state_bytes_total += ple_conv_bytes as u64;
                    p
                } else { std::ptr::null_mut() };
                let snap_ssm_off = snap_total;
                snap_total += ssm_bytes;
                let snap_conv_off = snap_total;
                snap_total += conv_bytes;
                let snap_ple_off = snap_total;
                snap_total += ple_conv_bytes;
                layers_gpu.push(LayerKvGpu {
                    k_ptr, v_ptr, ssm_ptr, ssm_bytes, conv_ptr, conv_bytes,
                    ple_conv_ptr, ple_conv_bytes, snap_ssm_off, snap_conv_off, snap_ple_off,
                });
            }
            shared_snap_total = shared_snap_total.max(snap_total);
            let h_trunk_ptr = rocm.raw_alloc_dev(hc_dim * 4)?;
            state_bytes_total += (hc_dim * 4) as u64;
            slots.push(GpuSlot {
                layers: layers_gpu,
                h_trunk_ptr,
            });
        }
        let snap0 = if shared_snap_total > 0 {
            state_bytes_total += (shared_snap_total * 2) as u64;
            rocm.raw_alloc_dev(shared_snap_total)?
        } else { std::ptr::null_mut() };
        let snap1 = if shared_snap_total > 0 { rocm.raw_alloc_dev(shared_snap_total)? } else { std::ptr::null_mut() };
        let snap_bufs = [snap0, snap1];
        let snap_prefill_host = if shared_snap_total > 0 {
            let (hp, _dp) = rocm.raw_alloc_mapped(shared_snap_total)?;
            hp
        } else {
            std::ptr::null_mut()
        };

        // 2. Allocate reusable scratch buffers in VRAM for up to MAX_BATCH tokens.
        let mb = MAX_BATCH;
        let max_ff = cfg.n_ff_exp.max(cfg.n_ff_shexp).max(512);
        let qk_dim = cfg.ssm_group_count * cfg.ssm_state_size;
        let v_dim = cfg.ssm_inner_size;
        let conv_dim = qk_dim * 2 + v_dim;
        let max_lr = cfg.hc_low_rank.max(256) + hc;
        let ple_in_dim = cfg.ple_n_heads * cfg.ple_head_dim;
        let max_q_dim = (cfg.n_heads * cfg.head_dim * 2).max(conv_dim + v_dim);
        let top_k = cfg.n_experts_used.max(1);
        let max_q8_blocks = mb * (hc_dim.max(max_ff * top_k).max(d * 2) / 32).max(1);
        let q8_blk_bytes = 40usize;
        let alloc_f = |n: usize| rocm.raw_alloc_dev(n.max(4) * 4);

        let align256 = |n: usize| (n.max(16) + 255) & !255;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let b_hc = align256(mb * hc_dim * 4);
        let b_d = align256(mb * d * 4);
        let b_max_q = align256(mb * max_q_dim * 4);
        let b_conv = align256(mb * conv_dim * 4);
        let b_v = align256(mb * v_dim * 4);
        let b_q = align256(mb * q_dim * 4);
        let b_kv = align256(mb * kv_dim * 4);
        let b_moe_h = align256(mb * top_k * max_ff * 4);
        let b_down = align256(mb * top_k * d * 4);
        let b_sh = align256(mb * max_ff * 4);
        let b_mtp_eh = align256(mb * d * 2 * hc * 4);
        let hc_need = 2 * b_hc;
        let ple_need = 4 * b_hc + b_d;
        let dn_need = b_max_q + b_conv + 2 * b_v;
        let fa_need = 5 * b_q + 2 * b_kv;
        let moe_need = b_moe_h + b_down + 3 * b_sh + b_d;
        let mtp_need = 2 * b_hc + b_mtp_eh;
        let arena_bytes = hc_need.max(ple_need).max(dn_need).max(fa_need).max(moe_need).max(mtp_need);
        let arena = rocm.raw_alloc_dev(arena_bytes)?;
        let q_dn = align256(mb * (v_dim / 32).max(1) * q8_blk_bytes);
        let q_fa = align256(mb * (q_dim / 32).max(1) * q8_blk_bytes);
        let q_moe = align256(mb * top_k * (max_ff / 32).max(1) * q8_blk_bytes);
        let q_sh = align256(mb * (max_ff / 32).max(1) * q8_blk_bytes);
        let q_mtp = align256(mb * hc * ((d * 2) / 32).max(1) * q8_blk_bytes);
        let q_arena_bytes = q_dn.max(q_fa).max(q_moe).max(q_sh).max(q_mtp);
        let q_arena = rocm.raw_alloc_dev(q_arena_bytes)?;
        let at = |base: *mut core::ffi::c_void, off: usize| unsafe { (base as *mut u8).add(off) as *mut core::ffi::c_void };

        let (emb_host, _emb_mapped_dev) = rocm.raw_alloc_mapped(mb * d * 4)?;
        let (ple_emb_host, ple_emb_mapped_dev) = rocm.raw_alloc_mapped(mb * ple_in_dim.max(16) * 4)?;
        let (logits_host, _) = rocm.raw_alloc_mapped(MAX_LOGIT_B * cfg.vocab_size * 4)?;
        let (argmax_out_host, argmax_out_dev) = rocm.raw_alloc_mapped(mb * 4)?;
        let (draft_out_host, draft_out_dev) = rocm.raw_alloc_mapped(4 * 4)?;
        let sc = ScratchBufs {
            emb: alloc_f(mb * d)?,
            emb_host,
            ple_emb_host, ple_emb_mapped_dev,
            res_hc: alloc_f(mb * hc_dim)?,
            xn: at(arena, 0),
            xq: rocm.raw_alloc_dev(max_q8_blocks * q8_blk_bytes)?,
            lo_inj: alloc_f(mb * max_lr)?,
            lo_act: alloc_f(mb * max_lr)?,
            inject: alloc_f(mb * hc)?,
            hc_gate: at(arena, b_hc),
            block_in: alloc_f(mb * d)?,
            block_in_q: rocm.raw_alloc_dev(mb * (d / 32).max(1) * q8_blk_bytes)?,
            block_out: alloc_f(mb * d)?,
            arena,
            q_arena,
            ple_key: at(arena, 0),
            ple_key_n: at(arena, b_hc),
            ple_qry_n: at(arena, 2 * b_hc),
            ple_gated: at(arena, 3 * b_hc),
            ple_val: at(arena, 4 * b_hc),
            ple_normed: at(arena, 0), // aliases dead ple_key after ple_key_n is computed
            dn_mixed: at(arena, 0),
            dn_conv: at(arena, b_max_q),
            dn_ba: alloc_f(mb * cfg.ssm_time_step_rank * 2)?,
            dn_decay: alloc_f(mb * cfg.ssm_time_step_rank)?,
            dn_beta: alloc_f(mb * cfg.ssm_time_step_rank)?,
            dn_core: at(arena, b_max_q + b_conv),
            dn_norm: at(arena, b_max_q + b_conv + b_v),
            dn_norm_q: q_arena,
            fa_qg: at(arena, 0),
            fa_q: at(arena, 2 * b_q),
            fa_gate: at(arena, 3 * b_q),
            fa_k: at(arena, 4 * b_q),
            fa_v: at(arena, 4 * b_q + b_kv),
            fa_out: at(arena, 4 * b_q + 2 * b_kv),
            fa_out_q: q_arena,
            fa_pm: alloc_f(MAX_LOGIT_B * cfg.n_heads * MAX_SPLIT_K)?,
            fa_pl: alloc_f(MAX_LOGIT_B * cfg.n_heads * MAX_SPLIT_K)?,
            fa_pa: alloc_f(MAX_LOGIT_B * cfg.n_heads * MAX_SPLIT_K * cfg.head_dim)?,
            router: alloc_f(mb * cfg.n_experts.max(4))?,
            exp_ids: rocm.raw_alloc_dev(mb * top_k * 4)?,
            exp_w: alloc_f(mb * top_k)?,
            u_eids: rocm.raw_alloc_dev(cfg.n_experts.max(4) * 4)?,
            u_off: rocm.raw_alloc_dev((cfg.n_experts.max(4) + 1) * 4)?,
            u_pairs: rocm.raw_alloc_dev(mb * top_k * 4)?,
            u_cnt_dev: rocm.raw_alloc_dev(16)?,
            moe_h: at(arena, 0),
            moe_hq: q_arena,
            down_part: at(arena, b_moe_h),
            sh_g: at(arena, b_moe_h + b_down),
            sh_u: at(arena, b_moe_h + b_down + b_sh),
            sh_h: at(arena, b_moe_h + b_down + 2 * b_sh),
            sh_hq: q_arena,
            sh_out: at(arena, b_moe_h + b_down + 3 * b_sh),
            sh_gate: alloc_f(mb)?,
            mtp_e_norm: alloc_f(mb * d)?,
            mtp_h_in: at(arena, 0),
            mtp_h_norm: at(arena, b_hc),
            mtp_eh_in: at(arena, 2 * b_hc),
            mtp_eh_q: q_arena,
            mtp_res_hc: alloc_f(mb * hc_dim)?,
            h_batch_dev: alloc_f(mb * hc_dim)?,
            logits: alloc_f(MAX_LOGIT_B * cfg.vocab_size)?,
            logits_host,
            argmax_pv: alloc_f(MAX_LOGIT_B * 256)?,
            argmax_pi: rocm.raw_alloc_dev(MAX_LOGIT_B * 256 * 4)?,
            argmax_out_host, argmax_out_dev,
            draft_tok_dev: rocm.raw_alloc_dev(16)?,
            draft_out_host, draft_out_dev,
        };
        let _ = rocm.raw_stream_sync();

        // 3. Priority-tiered weight upload: VRAM first (output -> dense trunk -> nextn dense -> trunk MoE),
        //    then zero-copy `HIP_HOST_MALLOC_MAPPED` for overflow MoE + nextn_exps + token_embd!
        let reserve = vram_reserve_mb.saturating_mul(1024 * 1024);
        let mut vram_rem = rocm.free_vram().saturating_sub(reserve);
        let mut names: Vec<(u8, usize, String)> = gguf
            .tensors
            .keys()
            .filter(|nm| !nm.contains("per_layer_token_embd"))
            .map(|nm| (crate::model::priority_tier(nm), crate::model::layer_index_of(nm), nm.clone()))
            .collect();
        names.sort();

        let mut weights = HashMap::with_capacity(names.len());
        let mut owned_bufs = Vec::with_capacity(names.len());
        let mut vram_used_bytes = state_bytes_total;
        let mut mapped_used_bytes = 0u64;
        let mut vram_moe_set = std::collections::HashSet::new();
        let mut pcie_moe_set = std::collections::HashSet::new();

        for (tier, lidx, name) in names {
            let ti: &TensorInfo = &gguf.tensors[&name];
            let raw = gguf.tensor_bytes(ti);
            let is_exps = name.contains("_exps");
            // Prefer keeping critical tiers 0..2 + trunk MoE layers (>= n_cpu_moe) in VRAM!
            let prefer_vram = tier <= 2 || (tier == 3 && lidx >= n_cpu_moe);
            // Convert small 1D F16/BF16 tensors or 2D conv1d weights directly to F32 on GPU.
            let conv_or_1d = (ti.dims.len() == 1 && ti.n_elements() <= 65536)
                || (name.ends_with("conv1d.weight") && ti.n_elements() <= 131072);
            let (upload_bytes_owned, effective_qt) = if conv_or_1d && ti.qtype != GgmlType::F32 {
                let mut fbuf = vec![0.0f32; ti.n_elements()];
                crate::quant::dequantize_row(ti.qtype, raw, &mut fbuf);
                let b: Vec<u8> = fbuf.iter().flat_map(|v| v.to_le_bytes()).collect();
                (Some(b), GgmlType::F32)
            } else {
                (None, ti.qtype)
            };
            let slice = upload_bytes_owned.as_deref().unwrap_or(raw);
            let wbuf = rocm.upload_weight_auto(slice, prefer_vram, &mut vram_rem)?;
            if wbuf.is_mapped {
                mapped_used_bytes += wbuf.len as u64;
                if is_exps && lidx < cfg.n_layers { pcie_moe_set.insert(lidx); }
            } else {
                vram_used_bytes += wbuf.len as u64;
                if is_exps && lidx < cfg.n_layers { vram_moe_set.insert(lidx); }
            }
            weights.insert(name, GpuWeight {
                ptr: wbuf.ptr,
                qtype: effective_qt,
                cols: ti.cols(),
                rows: ti.rows(),
                is_mapped: wbuf.is_mapped,
            });
            owned_bufs.push(wbuf);
        }

        let ev_a = rocm.raw_event_create();
        let ev_b = rocm.raw_event_create();
        eprintln!(
            "ferrum-rocm-qwen4: ready (vram={:.1} MiB, mapped_pcie={:.1} MiB, moe_layers={} vram / {} pcie, kv={})",
            vram_used_bytes as f64 / (1024.0 * 1024.0),
            mapped_used_bytes as f64 / (1024.0 * 1024.0),
            vram_moe_set.len(),
            pcie_moe_set.len(),
            if kv_is_q8 { "q8_0" } else { "f16" }
        );

        let plan = Self {
            module, k, weights, owned_bufs, slots, snap_bufs, snap_prefill_host,
            prefill_snap: Mutex::new(None),
            snap_total_bytes: shared_snap_total, sc, ev_a, ev_b, kv_is_q8,
            slot_ctx, hc_dim,
            vram_used_bytes, mapped_used_bytes,
            prof: Mutex::new(StageProfiler::new()),
            mu: Mutex::new(()),
        };
        // Warm up GPU residency & HIP command buffers on real large models so the first
        // user request never pays WDDM cold-paging latency.
        if plan.vram_used_bytes > 512 * 1024 * 1024 {
            let emb0 = vec![0.0f32; d];
            let ple0 = vec![0.0f32; ple_in_dim];
            let _ = plan.forward_trunk_batch(rocm, cfg, 0, 0, 1, &emb0, &ple0, -1, -1, false, false, true, false, true);
            plan.reset_slot_state(rocm, 0);
        }
        Ok(plan)
    }

    pub fn reset_slot_state(&self, rocm: &RocmBackend, sid: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        unsafe {
            for l in &sl.layers {
                if l.ssm_bytes > 0 { let _ = rocm.raw_memset_async(l.ssm_ptr, 0, l.ssm_bytes); }
                if l.conv_bytes > 0 { let _ = rocm.raw_memset_async(l.conv_ptr, 0, l.conv_bytes); }
                if l.ple_conv_bytes > 0 { let _ = rocm.raw_memset_async(l.ple_conv_ptr, 0, l.ple_conv_bytes); }
            }
        }
        let _ = rocm.raw_stream_sync();
    }

    pub fn save_slot_recurrent_to_host(&self, rocm: &RocmBackend, slot: &mut crate::kv_cache::Slot) {
        let Some(sl) = self.slots.get(slot.id) else { return };
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        unsafe {
            for (lg, lh) in sl.layers.iter().zip(slot.layers.iter_mut()) {
                if lg.ssm_bytes > 0 && lh.ssm_state.len() * 4 == lg.ssm_bytes {
                    let _ = rocm.raw_d2h_async(lh.ssm_state.as_mut_ptr() as *mut _, lg.ssm_ptr, lg.ssm_bytes);
                }
                if lg.conv_bytes > 0 && lh.conv_state.len() * 4 == lg.conv_bytes {
                    let _ = rocm.raw_d2h_async(lh.conv_state.as_mut_ptr() as *mut _, lg.conv_ptr, lg.conv_bytes);
                }
                if lg.ple_conv_bytes > 0 && lh.ple_conv_state.len() * 4 == lg.ple_conv_bytes {
                    let _ = rocm.raw_d2h_async(lh.ple_conv_state.as_mut_ptr() as *mut _, lg.ple_conv_ptr, lg.ple_conv_bytes);
                }
            }
            if !sl.h_trunk_ptr.is_null() && slot.last_h_nextn.len() * 4 == self.hc_dim * 4 {
                let _ = rocm.raw_d2h_async(slot.last_h_nextn.as_mut_ptr() as *mut _, sl.h_trunk_ptr, self.hc_dim * 4);
            }
        }
        let _ = rocm.raw_stream_sync();
    }

    pub fn restore_slot_recurrent_from_host(&self, rocm: &RocmBackend, slot: &crate::kv_cache::Slot) {
        let Some(sl) = self.slots.get(slot.id) else { return };
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        unsafe {
            for (lg, lh) in sl.layers.iter().zip(slot.layers.iter()) {
                if lg.ssm_bytes > 0 && lh.ssm_state.len() * 4 == lg.ssm_bytes {
                    let _ = rocm.raw_h2d_async(lg.ssm_ptr, lh.ssm_state.as_ptr() as *const _, lg.ssm_bytes);
                }
                if lg.conv_bytes > 0 && lh.conv_state.len() * 4 == lg.conv_bytes {
                    let _ = rocm.raw_h2d_async(lg.conv_ptr, lh.conv_state.as_ptr() as *const _, lg.conv_bytes);
                }
                if lg.ple_conv_bytes > 0 && lh.ple_conv_state.len() * 4 == lg.ple_conv_bytes {
                    let _ = rocm.raw_h2d_async(lg.ple_conv_ptr, lh.ple_conv_state.as_ptr() as *const _, lg.ple_conv_bytes);
                }
            }
            if !sl.h_trunk_ptr.is_null() && slot.last_h_nextn.len() * 4 == self.hc_dim * 4 {
                let _ = rocm.raw_h2d_async(sl.h_trunk_ptr, slot.last_h_nextn.as_ptr() as *const _, self.hc_dim * 4);
            }
        }
        let _ = rocm.raw_stream_sync();
    }

    pub fn restore_gpu_snap(&self, rocm: &RocmBackend, sid: usize, snap_idx: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        if snap_idx >= 2 || self.snap_total_bytes == 0 { return; }
        let snap = self.snap_bufs[snap_idx];
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        unsafe {
            for l in &sl.layers {
                if l.ssm_bytes > 0 {
                    let _ = rocm.raw_d2d_async(l.ssm_ptr, (snap as *const u8).add(l.snap_ssm_off) as *const _, l.ssm_bytes);
                }
                if l.conv_bytes > 0 {
                    let _ = rocm.raw_d2d_async(l.conv_ptr, (snap as *const u8).add(l.snap_conv_off) as *const _, l.conv_bytes);
                }
                if l.ple_conv_bytes > 0 {
                    let _ = rocm.raw_d2d_async(l.ple_conv_ptr, (snap as *const u8).add(l.snap_ple_off) as *const _, l.ple_conv_bytes);
                }
            }
        }
    }

    pub fn set_last_h_from_batch(&self, rocm: &RocmBackend, sid: usize, batch_idx: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        unsafe {
            let src = (self.sc.h_batch_dev as *const u8).add(batch_idx * self.hc_dim * 4) as *const _;
            let _ = rocm.raw_d2d_async(sl.h_trunk_ptr, src, self.hc_dim * 4);
        }
    }

    pub fn take_prefill_snap_to_slot(&self, slot: &mut crate::kv_cache::Slot) {
        let Some(sl) = self.slots.get(slot.id) else { return };
        if self.snap_prefill_host.is_null() || self.snap_total_bytes == 0 {
            return;
        }
        let _g = self.mu.lock().unwrap();
        let meta = *self.prefill_snap.lock().unwrap();
        let Some((sid, pos)) = meta else { return };
        if sid != slot.id {
            return;
        }
        *self.prefill_snap.lock().unwrap() = None;
        let base = self.snap_prefill_host as *const u8;
        let mut layers = Vec::with_capacity(slot.layers.len());
        unsafe {
            for (lg, lh) in sl.layers.iter().zip(slot.layers.iter()) {
                let ssm_state = if lg.ssm_bytes > 0 && lh.ssm_state.len() * 4 == lg.ssm_bytes {
                    let mut v = vec![0.0f32; lg.ssm_bytes / 4];
                    std::ptr::copy_nonoverlapping(base.add(lg.snap_ssm_off) as *const f32, v.as_mut_ptr(), v.len());
                    v
                } else {
                    Vec::new()
                };
                let conv_state = if lg.conv_bytes > 0 && lh.conv_state.len() * 4 == lg.conv_bytes {
                    let mut v = vec![0.0f32; lg.conv_bytes / 4];
                    std::ptr::copy_nonoverlapping(base.add(lg.snap_conv_off) as *const f32, v.as_mut_ptr(), v.len());
                    v
                } else {
                    Vec::new()
                };
                let ple_conv_state = if lg.ple_conv_bytes > 0 && lh.ple_conv_state.len() * 4 == lg.ple_conv_bytes {
                    let mut v = vec![0.0f32; lg.ple_conv_bytes / 4];
                    std::ptr::copy_nonoverlapping(base.add(lg.snap_ple_off) as *const f32, v.as_mut_ptr(), v.len());
                    v
                } else {
                    Vec::new()
                };
                layers.push(crate::kv_cache::RecurrentLayerSnap {
                    ssm_state,
                    conv_state,
                    ple_conv_state,
                });
            }
        }
        slot.save_checkpoint_at(pos, vec![0.0f32; self.hc_dim], layers);
    }

    pub fn clear_prefill_snap(&self, slot_id: usize) {
        let mut g = self.prefill_snap.lock().unwrap();
        if let Some((sid, _)) = *g {
            if sid == slot_id {
                *g = None;
            }
        }
    }

    pub fn reset_profiler(&self) {
        self.prof.lock().unwrap().reset();
    }

    pub fn print_profiler(&self, tag: &str) {
        self.prof.lock().unwrap().print_if_enabled(tag);
    }

    #[inline]
    fn prof_start(&self, rocm: &RocmBackend) -> bool {
        let en = self.prof.lock().unwrap().enabled;
        if en {
            if let Some(a) = self.ev_a { rocm.raw_event_record(a); return true; }
        }
        false
    }

    #[inline]
    fn prof_end(&self, rocm: &RocmBackend, started: bool, slot: u8) {
        if !started { return; }
        if let (Some(a), Some(b)) = (self.ev_a, self.ev_b) {
            rocm.raw_event_record(b);
            let ms = rocm.raw_event_elapsed_ms(a, b) as f64;
            let mut p = self.prof.lock().unwrap();
            match slot {
                0 => p.hc_ms += ms,
                1 => p.ple_ms += ms,
                2 => p.deltanet_ms += ms,
                3 => p.attn_ms += ms,
                4 => p.moe_vram_ms += ms,
                5 => p.moe_pcie_ms += ms,
                6 => p.lm_head_ms += ms,
                7 => p.mtp_ms += ms,
                _ => {}
            }
        }
    }

    #[inline]
    unsafe fn launch_quant(&self, rocm: &RocmBackend, x_dev: *mut core::ffi::c_void, xq_dev: *mut core::ffi::c_void, total_elems: usize) {
        let tb = (total_elems / 32) as i32;
        if tb <= 0 { return; }
        let mut x_a = x_dev;
        let mut q_a = xq_dev;
        let mut tb_a = tb;
        let mut ps: [*mut core::ffi::c_void; 3] = [
            &mut x_a as *mut _ as *mut _,
            &mut q_a as *mut _ as *mut _,
            &mut tb_a as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(self.k.quantize_q8_1, ((tb as u32) + 3) / 4, 1, 1, 128, 1, 1, 0, &mut ps);
    }

    #[inline]
    unsafe fn launch_gemm(
        &self,
        rocm: &RocmBackend,
        w: GpuWeight,
        x_f32: *mut core::ffi::c_void,
        x_q8: *mut core::ffi::c_void,
        y: *mut core::ffi::c_void,
        b_cnt: usize,
        out_stride: usize,
    ) {
        let use_b8 = b_cnt >= 5;
        let (fn_ptr, use_q8, gx, gy, bx) = match w.qtype {
            GgmlType::IQ4XS => {
                if use_b8 { (self.k.gemm_iq4_xs_b8, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 7) / 8) as u32, 128u32) }
                else { (self.k.gemm_iq4_xs, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32) }
            }
            GgmlType::Q4K => {
                if use_b8 { (self.k.gemm_q4_k_b8, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 7) / 8) as u32, 128u32) }
                else { (self.k.gemm_q4_k, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32) }
            }
            GgmlType::Q5K => {
                if use_b8 { (self.k.gemm_q5_k_b8, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 7) / 8) as u32, 128u32) }
                else { (self.k.gemm_q5_k, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32) }
            }
            GgmlType::Q6K => {
                if w.rows >= 65536 && w.cols <= 2048 {
                    (self.k.lm_head_q6_k_lds, true, ((w.rows + 7) / 8) as u32, ((b_cnt + 3) / 4) as u32, 256u32)
                } else if use_b8 {
                    (self.k.gemm_q6_k_b8, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 7) / 8) as u32, 128u32)
                } else {
                    (self.k.gemm_q6_k, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                }
            }
            GgmlType::Q8_0 => {
                if use_b8 {
                    (self.k.gemm_q8_0_b8, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 7) / 8) as u32, 128u32)
                } else if w.rows <= 320 {
                    (self.k.gemm_q8_0_row1, true, w.rows as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                } else {
                    (self.k.gemm_q8_0, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                }
            }
            GgmlType::BF16 => (self.k.gemm_bf16, false, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32),
            GgmlType::F16 => (self.k.gemm_f16, false, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32),
            _ => {
                if !use_b8 && w.rows <= 320 {
                    (self.k.gemm_f32_row1, false, w.rows as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                } else {
                    (self.k.gemm_f32, false, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                }
            }
        };
        let mut wp = w.ptr;
        let mut xp = if use_q8 { x_q8 } else { x_f32 };
        let mut yp = y;
        let mut c = w.cols as i32;
        let mut r = w.rows as i32;
        let mut bc = b_cnt as i32;
        let mut os = out_stride as i32;
        let mut ps: [*mut core::ffi::c_void; 7] = [
            &mut wp as *mut _ as *mut _,
            &mut xp as *mut _ as *mut _,
            &mut yp as *mut _ as *mut _,
            &mut c as *mut _ as *mut _,
            &mut r as *mut _ as *mut _,
            &mut bc as *mut _ as *mut _,
            &mut os as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(fn_ptr, gx, gy, 1, bx, 1, 1, 0, &mut ps);
    }

    #[inline]
    unsafe fn launch_grouped_norm(
        &self,
        rocm: &RocmBackend,
        x: *mut core::ffi::c_void,
        w_ptr: *mut core::ffi::c_void,
        out: *mut core::ffi::c_void,
        group_size: usize,
        n_groups: usize,
        eps: f32,
        b_cnt: usize,
    ) {
        let mut xp = x;
        let mut wp = w_ptr;
        let mut op = out;
        let mut gs = group_size as i32;
        let mut ng = n_groups as i32;
        let mut ep = eps;
        let mut bc = b_cnt as i32;
        let mut ps: [*mut core::ffi::c_void; 7] = [
            &mut xp as *mut _ as *mut _,
            &mut wp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _,
            &mut gs as *mut _ as *mut _,
            &mut ng as *mut _ as *mut _,
            &mut ep as *mut _ as *mut _,
            &mut bc as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(self.k.grouped_rms_norm, n_groups as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
    }

    #[inline]
    unsafe fn launch_hc_mix(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        norm_name: &str,
        di_name: &str,
        up_name: &str,
        res_hc: *mut core::ffi::c_void,
        out: *mut core::ffi::c_void,
        out_q: *mut core::ffi::c_void,
        b_cnt: usize,
    ) {
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let nw = self.weights.get(norm_name).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let (Some(&di), Some(&up)) = (self.weights.get(di_name), self.weights.get(up_name)) else {
            self.launch_grouped_norm(rocm, res_hc, nw, self.sc.xn, d, hc, cfg.rms_eps, b_cnt);
            return;
        };
        let has_inj = di.rows >= cfg.hc_low_rank + hc;
        let lr = if has_inj { di.rows - hc } else { di.rows };
        if d % 32 == 0 {
            let mut xp = res_hc;
            let mut wp = nw;
            let mut op = self.sc.xn;
            let mut oq = self.sc.xq;
            let mut gs = d as i32;
            let mut ng = hc as i32;
            let mut ep = cfg.rms_eps;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut xp as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut oq as *mut _ as *mut _,
                &mut gs as *mut _ as *mut _, &mut ng as *mut _ as *mut _,
                &mut ep as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.grouped_rms_norm_q8_1, hc as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        } else {
            self.launch_grouped_norm(rocm, res_hc, nw, self.sc.xn, d, hc, cfg.rms_eps, b_cnt);
            self.launch_quant(rocm, self.sc.xn, self.sc.xq, b_cnt * d * hc);
        }
        self.launch_gemm(rocm, di, self.sc.xn, self.sc.xq, self.sc.lo_inj, b_cnt, di.rows);
        if lr % 32 == 0 {
            let mut lip = self.sc.lo_inj;
            let mut laq = self.sc.xq;
            let mut inj = self.sc.inject;
            let mut tr = di.rows as i32;
            let mut lri = lr as i32;
            let mut hci = hc as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 7] = [
                &mut lip as *mut _ as *mut _, &mut laq as *mut _ as *mut _,
                &mut inj as *mut _ as *mut _, &mut tr as *mut _ as *mut _,
                &mut lri as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.hc_post_down_q8_1, (lr / 32) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        } else {
            let mut lip = self.sc.lo_inj;
            let mut lap = self.sc.lo_act;
            let mut inj = self.sc.inject;
            let mut tr = di.rows as i32;
            let mut lri = lr as i32;
            let mut hci = hc as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 7] = [
                &mut lip as *mut _ as *mut _, &mut lap as *mut _ as *mut _,
                &mut inj as *mut _ as *mut _, &mut tr as *mut _ as *mut _,
                &mut lri as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.hc_post_down, ((di.rows as u32) + 127) / 128, b_cnt as u32, 1, 128, 1, 1, 0, &mut ps);
            self.launch_quant(rocm, self.sc.lo_act, self.sc.xq, b_cnt * lr);
        }
        self.launch_gemm(rocm, up, self.sc.lo_act, self.sc.xq, self.sc.hc_gate, b_cnt, d * hc);
        if !out_q.is_null() && d % 32 == 0 {
            let mut xnp = self.sc.xn;
            let mut gp = self.sc.hc_gate;
            let mut op = out;
            let mut oq = out_q;
            let mut di_i = d as i32;
            let mut hci = hc as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 7] = [
                &mut xnp as *mut _ as *mut _, &mut gp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut oq as *mut _ as *mut _,
                &mut di_i as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.hc_apply_gate_q8_1, (d / 32) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        } else {
            let mut xnp = self.sc.xn;
            let mut gp = self.sc.hc_gate;
            let mut op = out;
            let mut di_i = d as i32;
            let mut hci = hc as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut xnp as *mut _ as *mut _, &mut gp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut di_i as *mut _ as *mut _,
                &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.hc_apply_gate, ((d as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            if !out_q.is_null() {
                self.launch_quant(rocm, out, out_q, b_cnt * d);
            }
        }
    }

    #[inline]
    unsafe fn launch_hc_combine(&self, rocm: &RocmBackend, cfg: &ModelConfig, res_hc: *mut core::ffi::c_void, block_out: *mut core::ffi::c_void, b_cnt: usize) {
        let mut rp = res_hc;
        let mut bp = block_out;
        let mut ip = self.sc.inject;
        let mut di = cfg.n_embd as i32;
        let mut hci = cfg.hc_count as i32;
        let mut bc = b_cnt as i32;
        let mut ps: [*mut core::ffi::c_void; 6] = [
            &mut rp as *mut _ as *mut _,
            &mut bp as *mut _ as *mut _,
            &mut ip as *mut _ as *mut _,
            &mut di as *mut _ as *mut _,
            &mut hci as *mut _ as *mut _,
            &mut bc as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(self.k.hc_combine, ((cfg.n_embd as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
    }

    unsafe fn launch_full_attn_layer(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        pre: &str,
        lkv: &LayerKvGpu,
        pos0: usize,
        b_cnt: usize,
        kv_only: bool,
    ) {
        let Some(&wk) = self.weights.get(&format!("{}.attn_k.weight", pre)) else { return };
        let Some(&wv) = self.weights.get(&format!("{}.attn_v.weight", pre)) else { return };
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.kv_dim();
        let q_has_gate = if !kv_only {
            let Some(&wq) = self.weights.get(&format!("{}.attn_q.weight", pre)) else { return };
            self.launch_gemm(rocm, wq, self.sc.block_in, self.sc.block_in_q, self.sc.fa_qg, b_cnt, wq.rows);
            if wq.rows == q_dim * 2 { 1i32 } else { 0i32 }
        } else {
            0i32
        };
        self.launch_gemm(rocm, wk, self.sc.block_in, self.sc.block_in_q, self.sc.fa_k, b_cnt, kv_dim);
        self.launch_gemm(rocm, wv, self.sc.block_in, self.sc.block_in_q, self.sc.fa_v, b_cnt, kv_dim);
        let qnw = self.weights.get(&format!("{}.attn_q_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let knw = self.weights.get(&format!("{}.attn_k_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        {
            let mut qg = self.sc.fa_qg;
            let mut ki = self.sc.fa_k;
            let mut vi = self.sc.fa_v;
            let mut qnp = qnw;
            let mut knp = knw;
            let mut qo = self.sc.fa_q;
            let mut go = self.sc.fa_gate;
            let mut kc = lkv.k_ptr;
            let mut vc = lkv.v_ptr;
            let mut nh = cfg.n_heads as i32;
            let mut nkv = cfg.n_kv_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut rd = cfg.rope_dim as i32;
            let mut fb = cfg.rope_freq_base;
            let mut ep = cfg.rms_eps;
            let mut p0 = pos0 as i32;
            let mut bc = b_cnt as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut qhg = q_has_gate;
            let mut kvo = if kv_only { 1i32 } else { 0i32 };
            let mut ps: [*mut core::ffi::c_void; 20] = [
                &mut qg as *mut _ as *mut _, &mut ki as *mut _ as *mut _, &mut vi as *mut _ as *mut _,
                &mut qnp as *mut _ as *mut _, &mut knp as *mut _ as *mut _,
                &mut qo as *mut _ as *mut _, &mut go as *mut _ as *mut _,
                &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut rd as *mut _ as *mut _, &mut fb as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut qhg as *mut _ as *mut _, &mut kvo as *mut _ as *mut _,
            ];
            let gx = if kv_only { 2 * cfg.n_kv_heads } else { cfg.n_heads + 2 * cfg.n_kv_heads } as u32;
            let _ = rocm.raw_launch(self.k.qkv_prep_imrope_kv, gx, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        if kv_only {
            return;
        }
        let Some(&wo) = self.weights.get(&format!("{}.attn_output.weight", pre)) else { return };
        let max_pos = pos0 + b_cnt;
        let split_k = if max_pos >= 512 && b_cnt <= 4 {
            16usize
        } else if max_pos >= 256 && b_cnt <= 4 {
            8usize
        } else {
            1usize
        };
        {
            let mut qp = self.sc.fa_q;
            let mut kc = lkv.k_ptr;
            let mut vc = lkv.v_ptr;
            let mut gp = self.sc.fa_gate;
            let mut pm = self.sc.fa_pm;
            let mut pl = self.sc.fa_pl;
            let mut pa = self.sc.fa_pa;
            let mut od = self.sc.fa_out;
            let mut nh = cfg.n_heads as i32;
            let mut nkv = cfg.n_kv_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut p0 = pos0 as i32;
            let mut ski = split_k as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut ps: [*mut core::ffi::c_void; 14] = [
                &mut qp as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut gp as *mut _ as *mut _, &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _,
                &mut pa as *mut _ as *mut _, &mut od as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut ski as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.gqa_flash_decode, cfg.n_heads as u32, split_k as u32, b_cnt as u32, 32, 1, 1, 0, &mut ps);
        }
        if split_k > 1 {
            let mut pm = self.sc.fa_pm;
            let mut pl = self.sc.fa_pl;
            let mut pa = self.sc.fa_pa;
            let mut gp = self.sc.fa_gate;
            let mut od = self.sc.fa_out;
            let mut nh = cfg.n_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut ski = split_k as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _, &mut pa as *mut _ as *mut _,
                &mut gp as *mut _ as *mut _, &mut od as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut ski as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.gqa_splitk_reduce, cfg.n_heads as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        self.launch_quant(rocm, self.sc.fa_out, self.sc.fa_out_q, b_cnt * q_dim);
        self.launch_gemm(rocm, wo, self.sc.fa_out, self.sc.fa_out_q, self.sc.block_out, b_cnt, cfg.n_embd);
    }

    unsafe fn launch_deltanet_layer(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        pre: &str,
        lkv: &LayerKvGpu,
        snap0: *mut core::ffi::c_void,
        snap1: *mut core::ffi::c_void,
        b_cnt: usize,
        snap0_b: i32,
        snap1_b: i32,
    ) {
        let Some(&wqkvg) = self.weights.get(&format!("{}.attn_qkv_gate.weight", pre))
            .or_else(|| self.weights.get(&format!("{}.attn_qkv_z.weight", pre))) else { return };
        let Some(&wba) = self.weights.get(&format!("{}.ssm_beta_alpha.weight", pre))
            .or_else(|| self.weights.get(&format!("{}.ssm_ba.weight", pre))) else { return };
        let Some(&wconv) = self.weights.get(&format!("{}.ssm_conv1d.weight", pre)) else { return };
        let Some(&wout) = self.weights.get(&format!("{}.ssm_out.weight", pre)) else { return };
        let nk = cfg.ssm_group_count;
        let nv = cfg.ssm_time_step_rank;
        let hd = cfg.ssm_state_size;
        let v_dim = cfg.ssm_inner_size;
        let conv_dim = nk * hd * 2 + v_dim;
        let mixed_stride = conv_dim + v_dim;

        self.launch_gemm(rocm, wqkvg, self.sc.block_in, self.sc.block_in_q, self.sc.dn_mixed, b_cnt, mixed_stride);
        self.launch_gemm(rocm, wba, self.sc.block_in, self.sc.block_in_q, self.sc.dn_ba, b_cnt, nv * 2);

        let s0_c = if !snap0.is_null() { (snap0 as *mut u8).add(lkv.snap_conv_off) as *mut _ } else { std::ptr::null_mut() };
        let s1_c = if !snap1.is_null() { (snap1 as *mut u8).add(lkv.snap_conv_off) as *mut _ } else { std::ptr::null_mut() };
        {
            let mut mp = self.sc.dn_mixed;
            let mut cw = wconv.ptr;
            let mut st = lkv.conv_ptr;
            let mut sn0 = s0_c;
            let mut sn1 = s1_c;
            let mut co = self.sc.dn_conv;
            let mut ms = mixed_stride as i32;
            let mut cd = conv_dim as i32;
            let mut ks = cfg.ssm_conv_kernel as i32;
            let mut bc = b_cnt as i32;
            let mut s0b = snap0_b;
            let mut s1b = snap1_b;
            let mut ps: [*mut core::ffi::c_void; 12] = [
                &mut mp as *mut _ as *mut _, &mut cw as *mut _ as *mut _, &mut st as *mut _ as *mut _,
                &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _, &mut co as *mut _ as *mut _,
                &mut ms as *mut _ as *mut _, &mut cd as *mut _ as *mut _, &mut ks as *mut _ as *mut _,
                &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _, &mut s1b as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.deltanet_conv_silu, ((conv_dim as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
        }
        {
            let mut co = self.sc.dn_conv;
            let mut cd = conv_dim as i32;
            let mut nki = nk as i32;
            let mut hdi = hd as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 5] = [
                &mut co as *mut _ as *mut _, &mut cd as *mut _ as *mut _,
                &mut nki as *mut _ as *mut _, &mut hdi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.deltanet_l2norm_qk, (2 * nk) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        {
            let sa = self.weights.get(&format!("{}.ssm_a", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let sdt = self.weights.get(&format!("{}.ssm_dt.bias", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let mut bp = self.sc.dn_ba;
            let mut sap = sa;
            let mut sdtp = sdt;
            let mut dp = self.sc.dn_decay;
            let mut bep = self.sc.dn_beta;
            let mut nvi = nv as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 7] = [
                &mut bp as *mut _ as *mut _, &mut sap as *mut _ as *mut _, &mut sdtp as *mut _ as *mut _,
                &mut dp as *mut _ as *mut _, &mut bep as *mut _ as *mut _,
                &mut nvi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.deltanet_ba_prep, b_cnt as u32, 1, 1, ((nv as u32) + 31) & !31, 1, 1, 0, &mut ps);
        }
        let s0_s = if !snap0.is_null() { (snap0 as *mut u8).add(lkv.snap_ssm_off) as *mut _ } else { std::ptr::null_mut() };
        let s1_s = if !snap1.is_null() { (snap1 as *mut u8).add(lkv.snap_ssm_off) as *mut _ } else { std::ptr::null_mut() };
        {
            let mut co = self.sc.dn_conv;
            let mut dec = self.sc.dn_decay;
            let mut bet = self.sc.dn_beta;
            let mut st = lkv.ssm_ptr;
            let mut sn0 = s0_s;
            let mut sn1 = s1_s;
            let mut out = self.sc.dn_core;
            let mut cd = conv_dim as i32;
            let mut nki = nk as i32;
            let mut nvi = nv as i32;
            let mut hdi = hd as i32;
            let mut bc = b_cnt as i32;
            let mut s0b = snap0_b;
            let mut s1b = snap1_b;
            let mut ps: [*mut core::ffi::c_void; 14] = [
                &mut co as *mut _ as *mut _, &mut dec as *mut _ as *mut _, &mut bet as *mut _ as *mut _,
                &mut st as *mut _ as *mut _, &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _,
                &mut out as *mut _ as *mut _,
                &mut cd as *mut _ as *mut _, &mut nki as *mut _ as *mut _, &mut nvi as *mut _ as *mut _,
                &mut hdi as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _,
                &mut s1b as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.deltanet_step, nv as u32, ((hd + 7) / 8) as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        {
            let nw = self.weights.get(&format!("{}.ssm_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let mut core_p = self.sc.dn_core;
            let mut mp = self.sc.dn_mixed;
            let mut nwp = nw;
            let mut op = self.sc.dn_norm;
            let mut ms = mixed_stride as i32;
            let mut zoff = conv_dim as i32;
            let mut nvi = nv as i32;
            let mut hdi = hd as i32;
            let mut ep = cfg.rms_eps;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 10] = [
                &mut core_p as *mut _ as *mut _, &mut mp as *mut _ as *mut _, &mut nwp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut ms as *mut _ as *mut _, &mut zoff as *mut _ as *mut _,
                &mut nvi as *mut _ as *mut _, &mut hdi as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.ssm_norm_gate, nv as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        self.launch_quant(rocm, self.sc.dn_norm, self.sc.dn_norm_q, b_cnt * v_dim);
        self.launch_gemm(rocm, wout, self.sc.dn_norm, self.sc.dn_norm_q, self.sc.block_out, b_cnt, cfg.n_embd);
    }

    unsafe fn launch_moe_layer(&self, rocm: &RocmBackend, cfg: &ModelConfig, pre: &str, b_cnt: usize) -> bool {
        let Some(&wrouter) = self.weights.get(&format!("{}.ffn_gate_inp.weight", pre)) else { return false };
        let Some(&wg) = self.weights.get(&format!("{}.ffn_gate_exps.weight", pre)) else { return false };
        let Some(&wu) = self.weights.get(&format!("{}.ffn_up_exps.weight", pre)) else { return false };
        let Some(&wd) = self.weights.get(&format!("{}.ffn_down_exps.weight", pre)) else { return false };
        let top_k = cfg.n_experts_used.min(cfg.n_experts).max(1);
        let ff = wg.rows;

        self.launch_gemm(rocm, wrouter, self.sc.block_in, self.sc.block_in_q, self.sc.router, b_cnt, cfg.n_experts);
        {
            let mut rp = self.sc.router;
            let mut ip = self.sc.exp_ids;
            let mut wp = self.sc.exp_w;
            let mut ne = cfg.n_experts as i32;
            let mut tk = top_k as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut rp as *mut _ as *mut _, &mut ip as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut ne as *mut _ as *mut _, &mut tk as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.moe_topk_softmax, b_cnt as u32, 1, 1, 32, 1, 1, 0, &mut ps);
        }
        // When b_cnt >= 2 and quantized, deduplicate active experts so EVERY unique expert
        // weight row is read ONCE (huge win on BOTH PCIe overflow layers and B=64 prefill!).
        let use_grouped = b_cnt >= 2
            && cfg.n_experts <= 256
            && matches!(wg.qtype, GgmlType::IQ4XS | GgmlType::Q4K | GgmlType::Q5K)
            && matches!(wd.qtype, GgmlType::Q4K | GgmlType::Q5K);
        if use_grouped {
            let total_pairs = (b_cnt * top_k) as i32;
            let max_u = (b_cnt * top_k).min(cfg.n_experts) as u32;
            {
                let mut ep = self.sc.exp_ids;
                let mut ue = self.sc.u_eids;
                let mut uo = self.sc.u_off;
                let mut up = self.sc.u_pairs;
                let mut uc = self.sc.u_cnt_dev;
                let mut ne = cfg.n_experts as i32;
                let mut tp = total_pairs;
                let mut ps: [*mut core::ffi::c_void; 7] = [
                    &mut ep as *mut _ as *mut _, &mut ue as *mut _ as *mut _,
                    &mut uo as *mut _ as *mut _, &mut up as *mut _ as *mut _,
                    &mut uc as *mut _ as *mut _, &mut ne as *mut _ as *mut _, &mut tp as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(self.k.moe_build_unique, 1, 1, 1, 256, 1, 1, 0, &mut ps);
            }
            let gz = if b_cnt >= 32 {
                std::env::var("FERRUM_MOE_GZ")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|&g| (1..=8).contains(&g))
                    .unwrap_or(1)
            } else {
                1u32
            };
            let gu_fn = match wg.qtype {
                GgmlType::IQ4XS => self.k.moe_gu_grp_iq4_xs,
                GgmlType::Q4K => self.k.moe_gu_grp_q4_k,
                _ => self.k.moe_gu_grp_q5_k,
            };
            {
                let mut gp = wg.ptr;
                let mut up_w = wu.ptr;
                let mut xp = self.sc.block_in_q;
                let mut ue = self.sc.u_eids;
                let mut uo = self.sc.u_off;
                let mut up = self.sc.u_pairs;
                let mut uc = self.sc.u_cnt_dev;
                let mut hp = self.sc.moe_h;
                let mut c = wg.cols as i32;
                let mut ffi = ff as i32;
                let mut tk = top_k as i32;
                let mut ps: [*mut core::ffi::c_void; 11] = [
                    &mut gp as *mut _ as *mut _, &mut up_w as *mut _ as *mut _,
                    &mut xp as *mut _ as *mut _, &mut ue as *mut _ as *mut _,
                    &mut uo as *mut _ as *mut _, &mut up as *mut _ as *mut _,
                    &mut uc as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                    &mut c as *mut _ as *mut _, &mut ffi as *mut _ as *mut _, &mut tk as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(gu_fn, ((ff as u32) + 3) / 4, max_u, gz, 128, 1, 1, 0, &mut ps);
            }
            self.launch_quant(rocm, self.sc.moe_h, self.sc.moe_hq, b_cnt * top_k * ff);
            let dn_fn = match wd.qtype {
                GgmlType::Q4K => self.k.moe_down_grp_q4_k,
                _ => self.k.moe_down_grp_q5_k,
            };
            {
                let mut dp = wd.ptr;
                let mut hp = self.sc.moe_hq;
                let mut ue = self.sc.u_eids;
                let mut uo = self.sc.u_off;
                let mut up = self.sc.u_pairs;
                let mut uc = self.sc.u_cnt_dev;
                let mut out = self.sc.down_part;
                let mut c = wd.cols as i32;
                let mut r = wd.rows as i32;
                let mut ps: [*mut core::ffi::c_void; 9] = [
                    &mut dp as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                    &mut ue as *mut _ as *mut _, &mut uo as *mut _ as *mut _,
                    &mut up as *mut _ as *mut _, &mut uc as *mut _ as *mut _,
                    &mut out as *mut _ as *mut _, &mut c as *mut _ as *mut _, &mut r as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(dn_fn, ((wd.rows as u32) + 3) / 4, max_u, gz, 128, 1, 1, 0, &mut ps);
            }
        } else {
            // Direct B=1 (or F32 fixture) path: Fused Gate + Up + SwiGLU
            let (gu_fn, gu_q8) = match wg.qtype {
                GgmlType::IQ4XS => (self.k.moe_gu_iq4_xs, true),
                GgmlType::Q4K => (self.k.moe_gu_q4_k, true),
                GgmlType::Q5K => (self.k.moe_gu_q5_k, true),
                _ => (self.k.moe_gu_f32, false),
            };
            {
                let mut gp = wg.ptr;
                let mut up = wu.ptr;
                let mut xp = if gu_q8 { self.sc.block_in_q } else { self.sc.block_in };
                let mut eid = self.sc.exp_ids;
                let mut hp = self.sc.moe_h;
                let mut c = wg.cols as i32;
                let mut ffi = ff as i32;
                let mut tk = top_k as i32;
                let mut ps: [*mut core::ffi::c_void; 8] = [
                    &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _, &mut xp as *mut _ as *mut _,
                    &mut eid as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                    &mut c as *mut _ as *mut _, &mut ffi as *mut _ as *mut _, &mut tk as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(gu_fn, ((ff as u32) + 3) / 4, top_k as u32, b_cnt as u32, 128, 1, 1, 0, &mut ps);
            }
            let (dn_fn, dn_q8) = match wd.qtype {
                GgmlType::Q4K => (self.k.moe_down_q4_k, true),
                GgmlType::Q5K => (self.k.moe_down_q5_k, true),
                _ => (self.k.moe_down_f32, false),
            };
            if dn_q8 {
                self.launch_quant(rocm, self.sc.moe_h, self.sc.moe_hq, b_cnt * top_k * ff);
            }
            {
                let mut dp = wd.ptr;
                let mut hp = if dn_q8 { self.sc.moe_hq } else { self.sc.moe_h };
                let mut eid = self.sc.exp_ids;
                let mut out = self.sc.down_part;
                let mut c = wd.cols as i32;
                let mut r = wd.rows as i32;
                let mut tk = top_k as i32;
                let mut ps: [*mut core::ffi::c_void; 7] = [
                    &mut dp as *mut _ as *mut _, &mut hp as *mut _ as *mut _, &mut eid as *mut _ as *mut _,
                    &mut out as *mut _ as *mut _, &mut c as *mut _ as *mut _, &mut r as *mut _ as *mut _,
                    &mut tk as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(dn_fn, ((wd.rows as u32) + 3) / 4, top_k as u32, b_cnt as u32, 128, 1, 1, 0, &mut ps);
            }
        }
        // Optional shared expert
        let mut sh_out_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let mut sh_gate_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        if let (Some(&sg), Some(&su), Some(&sd)) = (
            self.weights.get(&format!("{}.ffn_gate_shexp.weight", pre)),
            self.weights.get(&format!("{}.ffn_up_shexp.weight", pre)),
            self.weights.get(&format!("{}.ffn_down_shexp.weight", pre)),
        ) {
            let sff = sg.rows;
            self.launch_gemm(rocm, sg, self.sc.block_in, self.sc.block_in_q, self.sc.sh_g, b_cnt, sff);
            self.launch_gemm(rocm, su, self.sc.block_in, self.sc.block_in_q, self.sc.sh_u, b_cnt, sff);
            let ginp = self.weights.get(&format!("{}.ffn_gate_inp_shexp.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            if !ginp.is_null() {
                let mut gp = self.sc.sh_g;
                let mut up = self.sc.sh_u;
                let mut gw = ginp;
                let mut xi = self.sc.block_in;
                let mut hp = self.sc.sh_h;
                let mut gt = self.sc.sh_gate;
                let mut ffi = sff as i32;
                let mut ne = cfg.n_embd as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 9] = [
                    &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _, &mut gw as *mut _ as *mut _,
                    &mut xi as *mut _ as *mut _, &mut hp as *mut _ as *mut _, &mut gt as *mut _ as *mut _,
                    &mut ffi as *mut _ as *mut _, &mut ne as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(self.k.shexp_swiglu_dot, ((sff as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
                sh_gate_ptr = self.sc.sh_gate;
            }
            self.launch_quant(rocm, self.sc.sh_h, self.sc.sh_hq, b_cnt * sff);
            self.launch_gemm(rocm, sd, self.sc.sh_h, self.sc.sh_hq, self.sc.sh_out, b_cnt, cfg.n_embd);
            sh_out_ptr = self.sc.sh_out;
        }
        {
            let mut dp = self.sc.down_part;
            let mut ew = self.sc.exp_w;
            let mut sop = sh_out_ptr;
            let mut sgp = sh_gate_ptr;
            let mut bo = self.sc.block_out;
            let mut ne = cfg.n_embd as i32;
            let mut tk = top_k as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut dp as *mut _ as *mut _, &mut ew as *mut _ as *mut _,
                &mut sop as *mut _ as *mut _, &mut sgp as *mut _ as *mut _, &mut bo as *mut _ as *mut _,
                &mut ne as *mut _ as *mut _, &mut tk as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.moe_combine_shexp, ((cfg.n_embd as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        wg.is_mapped
    }

    unsafe fn launch_argmax(&self, rocm: &RocmBackend, vocab: usize, b_cnt: usize, out_dev: *mut core::ffi::c_void) {
        let n_blk = 256u32;
        {
            let mut lp = self.sc.logits;
            let mut pv = self.sc.argmax_pv;
            let mut pi = self.sc.argmax_pi;
            let mut vi = vocab as i32;
            let mut nbi = n_blk as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut lp as *mut _ as *mut _, &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _,
                &mut vi as *mut _ as *mut _, &mut nbi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.argmax_stage1, n_blk, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        {
            let mut pv = self.sc.argmax_pv;
            let mut pi = self.sc.argmax_pi;
            let mut oi = out_dev;
            let mut nbi = n_blk as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 5] = [
                &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _, &mut oi as *mut _ as *mut _,
                &mut nbi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.argmax_stage2, b_cnt as u32, 1, 1, 32, 1, 1, 0, &mut ps);
        }
    }

    /// Execute a trunk batch `[0..b_cnt)` starting at `pos0` inside `slot_id`.
    /// `emb_batch`: `[b_cnt * n_embd]`, `ple_batch`: `[b_cnt * ple_in_dim]` (empty if no PLE layer).
    /// Returns either `argmax_ids[0..b_cnt]` (when `want_logits == false`, 4*B bytes sync!)
    /// OR full `logits[b_cnt * vocab]` (only last token when `last_logit_only`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_batch(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        need_logits: bool,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        if b_cnt == 0 || b_cnt > MAX_BATCH || pos0 + b_cnt > self.slot_ctx {
            return Err(format!("invalid batch b_cnt={} pos0={} ctx={}", b_cnt, pos0, self.slot_ctx));
        }
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        let sl = &self.slots[slot_id];
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;

        unsafe {
            std::ptr::copy_nonoverlapping(emb_batch.as_ptr(), self.sc.emb_host as *mut f32, b_cnt * d);
            if !ple_batch.is_empty() {
                std::ptr::copy_nonoverlapping(ple_batch.as_ptr(), self.sc.ple_emb_host as *mut f32, ple_batch.len());
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let _ = rocm.raw_h2d_async(self.sc.emb, self.sc.emb_host, b_cnt * d * 4);
            {
                let mut ep = self.sc.emb;
                let mut rp = self.sc.res_hc;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 5] = [
                    &mut ep as *mut _ as *mut _, &mut rp as *mut _ as *mut _,
                    &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(self.k.hc_broadcast_emb, ((d as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            }

            let snap0 = if snap0_b >= 0 { self.snap_bufs[0] } else { std::ptr::null_mut() };
            let snap1 = if snap1_b >= 0 { self.snap_bufs[1] } else { std::ptr::null_mut() };

            for l in 0..cfg.n_layers {
                let pre = format!("blk.{}", l);
                let lkv = &sl.layers[l];

                // 1. Engram PLE
                if lkv.ple_conv_bytes > 0 && !ple_batch.is_empty() {
                    if let (Some(&wk), Some(&wv)) = (
                        self.weights.get(&format!("{}.ple_key.weight", pre)),
                        self.weights.get(&format!("{}.ple_value.weight", pre)),
                    ) {
                        let ps_t = self.prof_start(rocm);
                        let ple_in_dim = wk.cols;
                        let ple_dev = self.sc.ple_emb_mapped_dev;
                        self.launch_gemm(rocm, wk, ple_dev, std::ptr::null_mut(), self.sc.ple_key, b_cnt, hc_dim);
                        self.launch_gemm(rocm, wv, ple_dev, std::ptr::null_mut(), self.sc.ple_val, b_cnt, d);
                        let knw = self.weights.get(&format!("{}.ple_norm_key.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                        let qnw = self.weights.get(&format!("{}.ple_norm_query.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                        let cnw = self.weights.get(&format!("{}.ple_norm_conv.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                        self.launch_grouped_norm(rocm, self.sc.ple_key, knw, self.sc.ple_key_n, d, hc, cfg.rms_eps, b_cnt);
                        self.launch_grouped_norm(rocm, self.sc.res_hc, qnw, self.sc.ple_qry_n, d, hc, cfg.rms_eps, b_cnt);
                        {
                            let mut kp = self.sc.ple_key_n;
                            let mut qp = self.sc.ple_qry_n;
                            let mut vp = self.sc.ple_val;
                            let mut gp = self.sc.ple_gated;
                            let mut di = d as i32;
                            let mut hci = hc as i32;
                            let mut bc = b_cnt as i32;
                            let mut ps: [*mut core::ffi::c_void; 7] = [
                                &mut kp as *mut _ as *mut _, &mut qp as *mut _ as *mut _,
                                &mut vp as *mut _ as *mut _, &mut gp as *mut _ as *mut _,
                                &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                            ];
                            let _ = rocm.raw_launch(self.k.ple_gate, hc as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
                        }
                        self.launch_grouped_norm(rocm, self.sc.ple_gated, cnw, self.sc.ple_normed, d, hc, cfg.rms_eps, b_cnt);
                        if let Some(&cw) = self.weights.get(&format!("{}.ple_conv1d.weight", pre)) {
                            let s0_p = if !snap0.is_null() { (snap0 as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
                            let s1_p = if !snap1.is_null() { (snap1 as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
                            let mut gp = self.sc.ple_gated;
                            let mut np = self.sc.ple_normed;
                            let mut cwp = cw.ptr;
                            let mut st = lkv.ple_conv_ptr;
                            let mut sn0 = s0_p;
                            let mut sn1 = s1_p;
                            let mut rhc = self.sc.res_hc;
                            let mut hcd = hc_dim as i32;
                            let mut ks = cfg.ple_conv_kernel as i32;
                            let mut dil = cfg.ple_ngram_size as i32;
                            let mut bc = b_cnt as i32;
                            let mut s0b = snap0_b;
                            let mut s1b = snap1_b;
                            let mut ps: [*mut core::ffi::c_void; 13] = [
                                &mut gp as *mut _ as *mut _, &mut np as *mut _ as *mut _, &mut cwp as *mut _ as *mut _,
                                &mut st as *mut _ as *mut _, &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _,
                                &mut rhc as *mut _ as *mut _, &mut hcd as *mut _ as *mut _, &mut ks as *mut _ as *mut _,
                                &mut dil as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _,
                                &mut s1b as *mut _ as *mut _,
                            ];
                            let _ = rocm.raw_launch(self.k.ple_conv_add, ((hc_dim as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
                        }
                        let _ = ple_in_dim;
                        self.prof_end(rocm, ps_t, 1);
                    }
                }

                // 2. Pre-attn HC mix
                let p_hc = self.prof_start(rocm);
                self.launch_hc_mix(
                    rocm, cfg,
                    &format!("{}.hc_attn_norm.weight", pre),
                    &format!("{}.hc_attn_down_inject.weight", pre),
                    &format!("{}.hc_attn_up.weight", pre),
                    self.sc.res_hc, self.sc.block_in, self.sc.block_in_q, b_cnt,
                );
                self.prof_end(rocm, p_hc, 0);

                // 3. Attention or Gated DeltaNet
                let is_recr = cfg.is_recurrent_layer(l);
                if !is_recr {
                    let pt = self.prof_start(rocm);
                    self.launch_full_attn_layer(rocm, cfg, &pre, lkv, pos0, b_cnt, false);
                    self.prof_end(rocm, pt, 3);
                } else {
                    let pt = self.prof_start(rocm);
                    self.launch_deltanet_layer(rocm, cfg, &pre, lkv, snap0, snap1, b_cnt, snap0_b, snap1_b);
                    self.prof_end(rocm, pt, 2);
                }

                let p_hc2 = self.prof_start(rocm);
                self.launch_hc_combine(rocm, cfg, self.sc.res_hc, self.sc.block_out, b_cnt);
                // 4. Pre-FFN HC mix
                self.launch_hc_mix(
                    rocm, cfg,
                    &format!("{}.hc_ffn_norm.weight", pre),
                    &format!("{}.hc_ffn_down_inject.weight", pre),
                    &format!("{}.hc_ffn_up.weight", pre),
                    self.sc.res_hc, self.sc.block_in, self.sc.block_in_q, b_cnt,
                );
                self.prof_end(rocm, p_hc2, 0);

                // 5. MoE FFN
                let p_moe = self.prof_start(rocm);
                let is_pcie = self.launch_moe_layer(rocm, cfg, &pre, b_cnt);
                self.prof_end(rocm, p_moe, if is_pcie { 5 } else { 4 });

                let p_hc3 = self.prof_start(rocm);
                self.launch_hc_combine(rocm, cfg, self.sc.res_hc, self.sc.block_out, b_cnt);
                self.prof_end(rocm, p_hc3, 0);
            }

            // Save hidden states for MTP (last token to slot.h_trunk_ptr + optional batch for prefill/verify)
            if record_h_batch {
                let _ = rocm.raw_d2d_async(self.sc.h_batch_dev, self.sc.res_hc, b_cnt * hc_dim * 4);
            }
            let last_h_src = (self.sc.res_hc as *const u8).add((b_cnt - 1) * hc_dim * 4) as *const _;
            let _ = rocm.raw_d2d_async(sl.h_trunk_ptr, last_h_src, hc_dim * 4);
            if copy_snap0_to_host && snap0_b >= 0 && !self.snap_prefill_host.is_null() && self.snap_total_bytes > 0 {
                let _ = rocm.raw_d2h_async(self.snap_prefill_host, self.snap_bufs[0], self.snap_total_bytes);
                *self.prefill_snap.lock().unwrap() = Some((slot_id, pos0 + snap0_b as usize + 1));
            }

            // Output head (only if requested)
            if !sync_now {
                return Ok((Vec::new(), Vec::new()));
            }
            let p_lm = self.prof_start(rocm);
            let res_head_src = if last_logit_only && b_cnt > 1 {
                (self.sc.res_hc as *mut u8).add((b_cnt - 1) * hc_dim * 4) as *mut _
            } else {
                self.sc.res_hc
            };
            let head_b = if last_logit_only { 1 } else { b_cnt };
            self.launch_hc_mix(
                rocm, cfg,
                "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
                res_head_src, self.sc.block_in, self.sc.block_in_q, head_b,
            );
            if let Some(&wout) = self.weights.get("output.weight") {
                self.launch_gemm(rocm, wout, self.sc.block_in, self.sc.block_in_q, self.sc.logits, head_b, cfg.vocab_size);
            }
            if !need_logits {
                self.launch_argmax(rocm, cfg.vocab_size, head_b, self.sc.argmax_out_dev);
            }
            self.prof_end(rocm, p_lm, 6);
            self.prof.lock().unwrap().calls += 1;

            rocm.raw_stream_sync()?;
            if need_logits {
                let n_el = head_b * cfg.vocab_size;
                let _ = rocm.raw_d2h_async(self.sc.logits_host, self.sc.logits, n_el * 4);
                rocm.raw_stream_sync()?;
                let mut logits = vec![0.0f32; n_el];
                std::ptr::copy_nonoverlapping(self.sc.logits_host as *const f32, logits.as_mut_ptr(), n_el);
                Ok((Vec::new(), logits))
            } else {
                let mut ids = vec![0u32; head_b];
                std::ptr::copy_nonoverlapping(self.sc.argmax_out_host as *const u32, ids.as_mut_ptr(), head_b);
                Ok((ids, Vec::new()))
            }
        }
    }

    /// Run `blk.40` (MTP `nextn`) on 1+ queued `(emb, h_trunk, pos)` entries (e.g. KV refresh)
    /// and optionally chain `n_draft` (1 or 2) greedy draft tokens **100% on GPU with zero
    /// intermediate host syncs**!
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_refresh_and_draft(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        slot_id: usize,
        refresh_embs: &[f32],    // [r_cnt * d]
        refresh_h_idx: &[usize], // indices into `self.sc.h_batch_dev`
        refresh_pos0: usize,
        cur_emb: &[f32],         // [d]
        cur_pos: usize,          // MTP position (`trunk_pos - 1`)
        n_draft: usize,          // 1 or 2
    ) -> Result<Vec<u32>, String> {
        if cfg.n_nextn_layers == 0 || n_draft == 0 {
            return Ok(Vec::new());
        }
        let mtp_l = cfg.n_layers;
        let pre = format!("blk.{}", mtp_l);
        if !self.weights.contains_key(&format!("{}.nextn.eh_proj.weight", pre)) {
            return Ok(Vec::new());
        }
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        let sl = &self.slots[slot_id];
        let lkv = &sl.layers[mtp_l];
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;

        let p_mtp = self.prof_start(rocm);
        unsafe {
            // Optional KV refresh for previously accepted tokens (overwrites tentative h_mtp_0!)
            let r_cnt = refresh_h_idx.len();
            if r_cnt > 0 && refresh_embs.len() == r_cnt * d && refresh_pos0 + r_cnt <= self.slot_ctx {
                std::ptr::copy_nonoverlapping(refresh_embs.as_ptr(), self.sc.emb_host as *mut f32, r_cnt * d);
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                let _ = rocm.raw_h2d_async(self.sc.emb, self.sc.emb_host, r_cnt * d * 4);
                for (bi, &hi) in refresh_h_idx.iter().enumerate() {
                    let dst = (self.sc.mtp_h_in as *mut u8).add(bi * hc_dim * 4) as *mut _;
                    let src = (self.sc.h_batch_dev as *const u8).add(hi * hc_dim * 4) as *const _;
                    let _ = rocm.raw_d2d_async(dst, src, hc_dim * 4);
                }
                self.launch_mtp_block(rocm, cfg, &pre, lkv, self.sc.emb, self.sc.mtp_h_in, refresh_pos0, r_cnt, false, std::ptr::null_mut());
            }

            // Draft 1 using `cur_emb` and `sl.h_trunk_ptr`
            std::ptr::copy_nonoverlapping(cur_emb.as_ptr(), self.sc.emb_host as *mut f32, d);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let _ = rocm.raw_h2d_async(self.sc.emb, self.sc.emb_host, d * 4);
            self.launch_mtp_block(rocm, cfg, &pre, lkv, self.sc.emb, sl.h_trunk_ptr, cur_pos, 1, true, self.sc.draft_out_dev);

            // Draft 2 chained 100% on GPU from `*draft_out_dev` + `mtp_res_hc` (zero host sync!)
            let actual_draft = if n_draft >= 2 && cur_pos + 2 < self.slot_ctx {
                if let Some(&wemb) = self.weights.get("token_embd.weight") {
                    let emb_fn = match wemb.qtype {
                        GgmlType::Q5K => self.k.embed_tok_q5_k,
                        _ => self.k.embed_tok_f32,
                    };
                    let mut wp = wemb.ptr;
                    let mut tp = self.sc.draft_out_dev;
                    let mut ci = d as i32;
                    let mut op = self.sc.emb;
                    let mut ps: [*mut core::ffi::c_void; 4] = [
                        &mut wp as *mut _ as *mut _, &mut tp as *mut _ as *mut _,
                        &mut ci as *mut _ as *mut _, &mut op as *mut _ as *mut _,
                    ];
                    let _ = rocm.raw_launch(emb_fn, 1, 1, 1, 256, 1, 1, 0, &mut ps);
                    let d2_out = (self.sc.draft_out_dev as *mut u8).add(4) as *mut _;
                    self.launch_mtp_block(rocm, cfg, &pre, lkv, self.sc.emb, self.sc.mtp_res_hc, cur_pos + 1, 1, true, d2_out);
                    2usize
                } else {
                    1usize
                }
            } else {
                1usize
            };

            self.prof_end(rocm, p_mtp, 7);
            rocm.raw_stream_sync()?;
            let mut out = vec![0u32; actual_draft];
            std::ptr::copy_nonoverlapping(self.sc.draft_out_host as *const u32, out.as_mut_ptr(), actual_draft);
            Ok(out)
        }
    }

    /// Populate `blk.40` KV cache over prefill positions `pos0 .. pos0 + b_cnt`.
    pub fn mtp_prefill_kv(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        slot_id: usize,
        embs: &[f32], // [b_cnt * d], already shifted (`prompt[p+1]`)
        pos0: usize,
        b_cnt: usize,
    ) -> Result<(), String> {
        if cfg.n_nextn_layers == 0 || b_cnt == 0 || pos0 + b_cnt > self.slot_ctx {
            return Ok(());
        }
        let mtp_l = cfg.n_layers;
        let pre = format!("blk.{}", mtp_l);
        if !self.weights.contains_key(&format!("{}.nextn.eh_proj.weight", pre)) {
            return Ok(());
        }
        let _g = self.mu.lock().unwrap();
        rocm.set_device_active();
        let lkv = &self.slots[slot_id].layers[mtp_l];
        let d = cfg.n_embd;
        unsafe {
            std::ptr::copy_nonoverlapping(embs.as_ptr(), self.sc.emb_host as *mut f32, b_cnt * d);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let _ = rocm.raw_h2d_async(self.sc.emb, self.sc.emb_host, b_cnt * d * 4);
            self.launch_mtp_block(rocm, cfg, &pre, lkv, self.sc.emb, self.sc.h_batch_dev, pos0, b_cnt, false, std::ptr::null_mut());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_mtp_block(
        &self,
        rocm: &RocmBackend,
        cfg: &ModelConfig,
        pre: &str,
        lkv: &LayerKvGpu,
        emb_ptr: *mut core::ffi::c_void,
        h_ptr: *mut core::ffi::c_void,
        pos0: usize,
        b_cnt: usize,
        emit_tok: bool,
        tok_out_dev: *mut core::ffi::c_void,
    ) {
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;
        let enw = self.weights.get(&format!("{}.nextn.enorm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let hnw = self.weights.get(&format!("{}.nextn.hnorm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let Some(&weh) = self.weights.get(&format!("{}.nextn.eh_proj.weight", pre)) else { return };

        self.launch_grouped_norm(rocm, emb_ptr, enw, self.sc.mtp_e_norm, d, 1, cfg.rms_eps, b_cnt);
        self.launch_grouped_norm(rocm, h_ptr, hnw, self.sc.mtp_h_norm, d, hc, cfg.rms_eps, b_cnt);
        {
            let mut ep = self.sc.mtp_e_norm;
            let mut hp = self.sc.mtp_h_norm;
            let mut eh = self.sc.mtp_eh_in;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut ep as *mut _ as *mut _, &mut hp as *mut _ as *mut _, &mut eh as *mut _ as *mut _,
                &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.mtp_concat_eh, hc as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        self.launch_quant(rocm, self.sc.mtp_eh_in, self.sc.mtp_eh_q, b_cnt * hc * d * 2);
        self.launch_gemm(rocm, weh, self.sc.mtp_eh_in, self.sc.mtp_eh_q, self.sc.mtp_res_hc, b_cnt * hc, d);
        self.launch_hc_mix(
            rocm, cfg,
            &format!("{}.hc_attn_norm.weight", pre),
            &format!("{}.hc_attn_down_inject.weight", pre),
            &format!("{}.hc_attn_up.weight", pre),
            self.sc.mtp_res_hc, self.sc.block_in, self.sc.block_in_q, b_cnt,
        );
        self.launch_full_attn_layer(rocm, cfg, pre, lkv, pos0, b_cnt, !emit_tok);
        if !emit_tok {
            return;
        }
        self.launch_hc_combine(rocm, cfg, self.sc.mtp_res_hc, self.sc.block_out, b_cnt);
        self.launch_hc_mix(
            rocm, cfg,
            &format!("{}.hc_ffn_norm.weight", pre),
            &format!("{}.hc_ffn_down_inject.weight", pre),
            &format!("{}.hc_ffn_up.weight", pre),
            self.sc.mtp_res_hc, self.sc.block_in, self.sc.block_in_q, b_cnt,
        );
        let _ = self.launch_moe_layer(rocm, cfg, pre, b_cnt);
        self.launch_hc_combine(rocm, cfg, self.sc.mtp_res_hc, self.sc.block_out, b_cnt);

        {
            let last_res = if b_cnt > 1 {
                (self.sc.mtp_res_hc as *mut u8).add((b_cnt - 1) * hc_dim * 4) as *mut _
            } else {
                self.sc.mtp_res_hc
            };
            self.launch_hc_mix(
                rocm, cfg,
                &format!("{}.nextn.hc_head_norm.weight", pre),
                &format!("{}.nextn.hc_head_down.weight", pre),
                &format!("{}.nextn.hc_head_up.weight", pre),
                last_res, self.sc.block_in, self.sc.block_in_q, 1,
            );
            if let Some(&wout) = self.weights.get("output.weight") {
                self.launch_gemm(rocm, wout, self.sc.block_in, self.sc.block_in_q, self.sc.logits, 1, cfg.vocab_size);
                self.launch_argmax(rocm, cfg.vocab_size, 1, tok_out_dev);
            }
        }
    }

    pub fn free_all(&mut self, rocm: &RocmBackend) {
        rocm.set_device_active();
        for b in self.owned_bufs.drain(..) {
            rocm.free_buffer(b);
        }
        for sl in &self.slots {
            for l in &sl.layers {
                rocm.raw_free_dev(l.k_ptr);
                rocm.raw_free_dev(l.v_ptr);
                rocm.raw_free_dev(l.ssm_ptr);
                rocm.raw_free_dev(l.conv_ptr);
                rocm.raw_free_dev(l.ple_conv_ptr);
            }
            rocm.raw_free_dev(sl.h_trunk_ptr);
        }
        rocm.raw_free_dev(self.snap_bufs[0]);
        rocm.raw_free_dev(self.snap_bufs[1]);
        rocm.raw_free_host(self.snap_prefill_host);
        self.snap_prefill_host = std::ptr::null_mut();
        let s = &self.sc;
        for p in [
            s.emb, s.res_hc, s.arena, s.q_arena, s.xq, s.lo_inj, s.lo_act, s.inject,
            s.block_in, s.block_in_q, s.block_out, s.dn_ba, s.dn_decay, s.dn_beta,
            s.fa_pm, s.fa_pl, s.fa_pa,
            s.router, s.exp_ids, s.exp_w, s.u_eids, s.u_off, s.u_pairs, s.u_cnt_dev,
            s.sh_gate, s.mtp_e_norm, s.mtp_res_hc, s.h_batch_dev, s.logits, s.argmax_pv,
            s.argmax_pi, s.draft_tok_dev,
        ] {
            rocm.raw_free_dev(p);
        }
        for hp in [s.emb_host, s.ple_emb_host, s.logits_host, s.argmax_out_host, s.draft_out_host] {
            rocm.raw_free_host(hp);
        }
        if let Some(a) = self.ev_a { rocm.raw_event_destroy(a); }
        if let Some(b) = self.ev_b { rocm.raw_event_destroy(b); }
        rocm.module_unload(self.module);
        self.module = std::ptr::null_mut();
    }
}
