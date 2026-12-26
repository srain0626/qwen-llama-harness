//! Shared 100% GPU-resident single- & dual-GPU stream engine for `qwen4exp` (`Qwen4-35B-A3B`)
//! and `muse-glimmer` (`Muse-Glimmer-1.5-30B`).
//!
//! Zero external crates: freestanding headerless CUDA/HIP C++17 kernels JIT-compiled via
//! `nvrtc` / `hiprtc` (cached as `.cubin` / `.hsaco`), using:
//! - Hardware `dp4a` (CUDA) / `sudot4` (`__builtin_amdgcn_sudot4`, RDNA3/4)
//!   with portable 4-byte shift-multiply fallback
//! - On-GPU `Q8_1` activation quantization, LDS-cached `Q4_K`/`Q6_K` decode kernels,
//!   fused `Q4_K` gate+up+SwiGLU, and `uint2` coalesced loads
//! - Dedicated VRAM for priority tiers + zero-copy pinned mapped host memory for overflow
//! - Compact GPU Ring-Buffer SWA KV + Paged KV + split-K online-softmax Flash-Decoding
//! - `TP=2` (with `EP=2` fallback) and `PP=2` homogeneous dual-GPU sharding
//! - On-GPU rollback snapshots for batched MTP (`qwen4exp`) and N-gram (`muse-glimmer`) speculative decoding
//! - Optional `FERRUM_PROFILE=1` stage timer via device events

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::gguf::{GgufModelFile, TensorInfo};
use crate::kv_cache::KvQuant;
use crate::model::ModelConfig;
use crate::quant::GgmlType;

#[allow(dead_code)]
pub struct StreamWeightBuf {
    pub ptr: *mut core::ffi::c_void,
    pub host_ptr: *mut core::ffi::c_void,
    pub is_mapped: bool,
    pub len: usize,
}

unsafe impl Send for StreamWeightBuf {}
unsafe impl Sync for StreamWeightBuf {}

pub trait StreamGpuDevice: Send + Sync {
    fn backend_tag(&self) -> &'static str;
    fn set_device_active(&self);
    fn free_vram(&self) -> u64;
    fn total_vram(&self) -> u64;
    fn device_index(&self) -> i32;
    fn raw_ctx_handle(&self) -> *mut core::ffi::c_void;
    fn try_enable_peer_access(&self, peer: &dyn StreamGpuDevice) -> bool;
    fn raw_alloc_mapped_portable(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String>;
    fn raw_host_to_dev_ptr(&self, host_ptr: *mut core::ffi::c_void) -> Result<*mut core::ffi::c_void, String>;
    fn raw_event_create_fast(&self) -> Option<*mut core::ffi::c_void>;
    fn raw_stream_wait_event(&self, ev: *mut core::ffi::c_void) -> i32;
    unsafe fn raw_peer_copy_async(
        &self,
        dst: *mut core::ffi::c_void,
        peer: &dyn StreamGpuDevice,
        src: *const core::ffi::c_void,
        bytes: usize,
    ) -> i32;
    fn compile_module_from_src(&self, src: &str, name: &str) -> Result<*mut core::ffi::c_void, String>;
    fn module_get_fn(&self, module: *mut core::ffi::c_void, fn_name: &str) -> Result<*mut core::ffi::c_void, String>;
    fn module_unload(&self, module: *mut core::ffi::c_void);
    fn upload_weight_auto(
        &self,
        bytes: &[u8],
        prefer_vram: bool,
        vram_remaining: &mut u64,
    ) -> Result<StreamWeightBuf, String>;
    fn free_weight_buf(&self, buf: StreamWeightBuf);
    fn raw_alloc_dev(&self, bytes: usize) -> Result<*mut core::ffi::c_void, String>;
    fn raw_free_dev(&self, ptr: *mut core::ffi::c_void);
    fn raw_alloc_mapped(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String>;
    fn raw_free_host(&self, ptr: *mut core::ffi::c_void);
    unsafe fn raw_h2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32;
    unsafe fn raw_d2h_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32;
    unsafe fn raw_d2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32;
    unsafe fn raw_memset_async(&self, dst: *mut core::ffi::c_void, val: i32, bytes: usize) -> i32;
    fn raw_stream_sync(&self) -> Result<(), String>;
    #[allow(clippy::too_many_arguments)]
    unsafe fn raw_launch(
        &self,
        func: *mut core::ffi::c_void,
        gx: u32, gy: u32, gz: u32,
        bx: u32, by: u32, bz: u32,
        smem: u32,
        params: &mut [*mut core::ffi::c_void],
    ) -> i32;
    fn raw_event_create(&self) -> Option<*mut core::ffi::c_void>;
    fn raw_event_record(&self, ev: *mut core::ffi::c_void);
    fn raw_event_sync(&self, ev: *mut core::ffi::c_void);
    fn raw_event_elapsed_ms(&self, start: *mut core::ffi::c_void, end: *mut core::ffi::c_void) -> f32;
    fn raw_event_destroy(&self, ev: *mut core::ffi::c_void);
}

pub const MAX_BATCH: usize = 256;
pub const MAX_LOGIT_B: usize = 16;
const IN_RING_SLOTS: usize = 4;
pub const MAX_SPLIT_K: usize = 16;
pub const PREFILL_SPLIT_K: usize = 4;
pub const KV_PAGE_SIZE: usize = 256;
pub const MAX_GPU_TOPK: usize = 64;
const TOPK_CHUNK_SZ: usize = 4096;
const MAX_TOPK_BLOCKS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitMode {
    None,
    Argmax,
    TopK(usize),
    Full,
}

#[derive(Default)]
pub struct TrunkBatchOut {
    pub argmax_ids: Vec<u32>,
    pub topk: Vec<Vec<(u32, f32)>>,
    pub logits: Vec<f32>,
}

const GPU_STREAM_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed char int8_t;
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define FERRUM_ALIGN(n) __align__(n)
#define FERRUM_SHFL_DOWN(v, off) __shfl_down_sync(0xffffffffu, (v), (off))
#define FERRUM_SHFL_XOR(v, off)  __shfl_xor_sync(0xffffffffu, (v), (off))
#define FERRUM_SHFL(v, src)      __shfl_sync(0xffffffffu, (v), (src))
#else
typedef __SIZE_TYPE__ size_t;
#define FERRUM_ALIGN(n) __attribute__((aligned(n)))
#define FERRUM_SHFL_DOWN(v, off) __shfl_down((v), (off), 32)
#define FERRUM_SHFL_XOR(v, off)  __shfl_xor((v), (off), 32)
#define FERRUM_SHFL(v, src)      __shfl((v), (src), 32)
#endif

struct FERRUM_ALIGN(8) block_q8_1 {
    float d;
    float s;
    int qs[8];
};

struct FERRUM_ALIGN(8) u32x2 {
    uint32_t x;
    uint32_t y;
};

struct FERRUM_ALIGN(16) f32x4 {
    float x, y, z, w;
};

struct FERRUM_ALIGN(8) f32x2 {
    float x, y;
};

struct FERRUM_ALIGN(16) u32x4 {
    uint32_t x, y, z, w;
};

struct FERRUM_ALIGN(16) i32x4 {
    int x, y, z, w;
};

struct FERRUM_ALIGN(8) u32x2_a {
    uint32_t x, y;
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
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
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
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(u), "r"(s), "r"(c));
    return res;
#else
    return c
        + (int)(uint8_t)(u)       * (int)(int8_t)(s)
        + (int)(uint8_t)(u >> 8)  * (int)(int8_t)(s >> 8)
        + (int)(uint8_t)(u >> 16) * (int)(int8_t)(s >> 16)
        + (int)(uint8_t)(u >> 24) * (int)(int8_t)(s >> 24);
#endif
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    float res;
    asm("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(bits));
    return res;
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__) || defined(__HIP_PLATFORM_AMD__) || FERRUM_HAS_SUDOT4
    _Float16 h;
    __builtin_memcpy(&h, &bits, 2);
    return (float)h;
#else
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
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) < 0x7f800000u) {
        u += 0x7fffu + ((u >> 16) & 1u);
    }
    return (uint16_t)(u >> 16);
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
    return *(const uint16_t*)p;
}

__device__ __forceinline__ uint32_t rd_u32_align2(const uint8_t* p) {
    return (uint32_t)rd_u16(p) | ((uint32_t)rd_u16(p + 2) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += FERRUM_SHFL_DOWN(v, off);
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += FERRUM_SHFL_XOR(v, off);
    return v;
}

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = FERRUM_SHFL_XOR(v, off);
        v = (o > v) ? o : v;
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i_all(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += FERRUM_SHFL_XOR(v, off);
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

__device__ __forceinline__ int iq4_pack4_bytes(uint32_t sel) {
#if FERRUM_HAS_SUDOT4
    // Register-only RDNA v_perm_b32 unpack of KVAL_IQ4NL_U8[0..15] (zero constant-mem loads).
    const uint32_t sel3 = sel & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel3);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel3);
    const uint32_t mask = ((sel >> 3) & 0x01010101u) * 0xffu;
    return (int)((hi & mask) | (lo & ~mask));
#else
    return (int)(
        ((uint32_t)KVAL_IQ4NL_U8[ sel        & 0x0fu])       |
        ((uint32_t)KVAL_IQ4NL_U8[(sel >>  8) & 0x0fu] <<  8) |
        ((uint32_t)KVAL_IQ4NL_U8[(sel >> 16) & 0x0fu] << 16) |
        ((uint32_t)KVAL_IQ4NL_U8[(sel >> 24) & 0x0fu] << 24)
    );
#endif
}

__device__ __forceinline__ int iq4_pack4_lo(uint32_t w) {
    return iq4_pack4_bytes(w & 0x0f0f0f0fu);
}

__device__ __forceinline__ int iq4_pack4_hi(uint32_t w) {
    return iq4_pack4_bytes((w >> 4) & 0x0f0f0f0fu);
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
    int q0 = FERRUM_SHFL(q, g0 + 0);
    int q1 = FERRUM_SHFL(q, g0 + 1);
    int q2 = FERRUM_SHFL(q, g0 + 2);
    int q3 = FERRUM_SHFL(q, g0 + 3);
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

struct sb256_iq4_xs_u {
    float dl;
    int ib, half;
    int p0, p1, p2, p3;
};

__device__ __forceinline__ sb256_iq4_xs_u unpack_iq4_xs_one(const uint8_t* blk, int sub) {
    int ib = sub >> 1;
    int half = sub & 1;
    float d = f16_to_f32(rd_u16(blk));
    uint16_t sh = rd_u16(blk + 2);
    const uint8_t* sl = blk + 4;
    int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (int)(((sh >> (2 * ib)) & 3) << 4);
    u32x2 w = *(const u32x2*)(blk + 8 + ib * 16 + half * 8);
    sb256_iq4_xs_u u;
    u.dl = d * (float)(ls - 32);
    u.ib = ib;
    u.half = half * 2;
    u.p0 = iq4_pack4_lo(w.x);
    u.p1 = iq4_pack4_lo(w.y);
    u.p2 = iq4_pack4_hi(w.x);
    u.p3 = iq4_pack4_hi(w.y);
    return u;
}

__device__ __forceinline__ float dot_iq4_xs_u(const sb256_iq4_xs_u& u, const block_q8_1* xq_sb) {
    const block_q8_1* xqb = xq_sb + u.ib;
    int acc = 0;
    acc = dp4a_s8(u.p0, xqb->qs[u.half + 0], acc);
    acc = dp4a_s8(u.p1, xqb->qs[u.half + 1], acc);
    acc = dp4a_s8(u.p2, xqb->qs[u.half + 4], acc);
    acc = dp4a_s8(u.p3, xqb->qs[u.half + 5], acc);
    return u.dl * xqb->d * (float)acc;
}

__device__ __forceinline__ float dot_iq4_xs_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    return dot_iq4_xs_u(unpack_iq4_xs_one(blk, sub), xq_sb);
}

struct sb256_q45_k_u {
    float ds0, dm0, ds1, dm1;
    int is, k4;
    int lo0, lo1, hi0, hi1;
};

__device__ __forceinline__ sb256_q45_k_u unpack_q4_k_one(const uint8_t* blk, int sub) {
    int j = sub >> 2;
    int k4 = sub & 3;
    int is = j * 2;
    float d = f16_to_f32(rd_u16(blk));
    float dmin = f16_to_f32(rd_u16(blk + 2));
    uint8_t s1, m1, s2, m2;
    get_scale_min_k4(is, blk + 4, &s1, &m1);
    get_scale_min_k4(is + 1, blk + 4, &s2, &m2);
    u32x2 w = *(const u32x2*)(blk + 16 + j * 32 + k4 * 8);
    sb256_q45_k_u u;
    u.ds0 = d * (float)s1;
    u.dm0 = 0.25f * dmin * (float)m1;
    u.ds1 = d * (float)s2;
    u.dm1 = 0.25f * dmin * (float)m2;
    u.is = is;
    u.k4 = k4 * 2;
    u.lo0 = (int)(w.x & 0x0f0f0f0fu);
    u.lo1 = (int)(w.y & 0x0f0f0f0fu);
    u.hi0 = (int)((w.x >> 4) & 0x0f0f0f0fu);
    u.hi1 = (int)((w.y >> 4) & 0x0f0f0f0fu);
    return u;
}

__device__ __forceinline__ float dot_q45_k_u(const sb256_q45_k_u& u, const block_q8_1* xq_sb) {
    const block_q8_1* x0 = xq_sb + u.is;
    const block_q8_1* x1 = xq_sb + u.is + 1;
    int a0 = dp4a_u8s8(u.lo0, x0->qs[u.k4 + 0], 0);
    a0     = dp4a_u8s8(u.lo1, x0->qs[u.k4 + 1], a0);
    int a1 = dp4a_u8s8(u.hi0, x1->qs[u.k4 + 0], 0);
    a1     = dp4a_u8s8(u.hi1, x1->qs[u.k4 + 1], a1);
    float r0 = u.ds0 * x0->d * (float)a0 - u.dm0 * x0->s;
    float r1 = u.ds1 * x1->d * (float)a1 - u.dm1 * x1->s;
    return r0 + r1;
}

__device__ __forceinline__ float dot_q4_k_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    return dot_q45_k_u(unpack_q4_k_one(blk, sub), xq_sb);
}

__device__ __forceinline__ sb256_q45_k_u unpack_q5_k_one(const uint8_t* blk, int sub) {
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
    sb256_q45_k_u u;
    u.ds0 = d * (float)s1;
    u.dm0 = 0.25f * dmin * (float)m1;
    u.ds1 = d * (float)s2;
    u.dm1 = 0.25f * dmin * (float)m2;
    u.is = is;
    u.k4 = k4 * 2;
    u.lo0 = (int)((w.x & 0x0f0f0f0fu) | (((h.x & m_lo) >> is) << 4));
    u.lo1 = (int)((w.y & 0x0f0f0f0fu) | (((h.y & m_lo) >> is) << 4));
    u.hi0 = (int)(((w.x >> 4) & 0x0f0f0f0fu) | (((h.x & m_hi) >> (is + 1)) << 4));
    u.hi1 = (int)(((w.y >> 4) & 0x0f0f0f0fu) | (((h.y & m_hi) >> (is + 1)) << 4));
    return u;
}

__device__ __forceinline__ float dot_q5_k_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    return dot_q45_k_u(unpack_q5_k_one(blk, sub), xq_sb);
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

struct sb256_q6_k_u {
    float s0, s1, s2, s3;
    int h4, k8;
    int p0, p1, p2, p3;
};

__device__ __forceinline__ sb256_q6_k_u unpack_q6_k_one(const uint8_t* blk, int sub) {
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
    sb256_q6_k_u u;
    u.s0 = d * (float)sc_h[is + 0];
    u.s1 = d * (float)sc_h[is + 2];
    u.s2 = d * (float)sc_h[is + 4];
    u.s3 = d * (float)sc_h[is + 6];
    u.h4 = half * 4;
    u.k8 = k8;
    u.p0 = pack_q6_sub4(ql0,      qh0);
    u.p1 = pack_q6_sub4(ql1,      qh0 >> 2);
    u.p2 = pack_q6_sub4(ql0 >> 4, qh0 >> 4);
    u.p3 = pack_q6_sub4(ql1 >> 4, qh0 >> 6);
    return u;
}

__device__ __forceinline__ float dot_q6_k_u(const sb256_q6_k_u& u, const block_q8_1* xq_sb) {
    const block_q8_1* x0 = xq_sb + u.h4;
    int a0 = dp4a_s8(u.p0, x0[0].qs[u.k8], 0);
    int a1 = dp4a_s8(u.p1, x0[1].qs[u.k8], 0);
    int a2 = dp4a_s8(u.p2, x0[2].qs[u.k8], 0);
    int a3 = dp4a_s8(u.p3, x0[3].qs[u.k8], 0);
    return u.s0 * x0[0].d * (float)a0
         + u.s1 * x0[1].d * (float)a1
         + u.s2 * x0[2].d * (float)a2
         + u.s3 * x0[3].d * (float)a3;
}

__device__ __forceinline__ float dot_q6_k_one(const uint8_t* blk, int sub, const block_q8_1* xq_sb) {
    return dot_q6_k_u(unpack_q6_k_one(blk, sub), xq_sb);
}

#define DEFINE_GEMM_SB256(NAME, BLK_BYTES, UNPACK_TY, UNPACK_FN, DOT_U_FN) \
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
        const UNPACK_TY wu = UNPACK_FN(row + bi * BLK_BYTES, sub); \
        s0 += DOT_U_FN(wu, xq + (size_t)(b0 + 0) * nb32 + bi * 8); \
        if (bn > 1) s1 += DOT_U_FN(wu, xq + (size_t)(b0 + 1) * nb32 + bi * 8); \
        if (bn > 2) s2 += DOT_U_FN(wu, xq + (size_t)(b0 + 2) * nb32 + bi * 8); \
        if (bn > 3) s3 += DOT_U_FN(wu, xq + (size_t)(b0 + 3) * nb32 + bi * 8); \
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

DEFINE_GEMM_SB256(q4_gemm_iq4_xs, 136, sb256_iq4_xs_u, unpack_iq4_xs_one, dot_iq4_xs_u)
DEFINE_GEMM_SB256(q4_gemm_q4_k,   144, sb256_q45_k_u,  unpack_q4_k_one,   dot_q45_k_u)
DEFINE_GEMM_SB256(q4_gemm_q5_k,   176, sb256_q45_k_u,  unpack_q5_k_one,   dot_q45_k_u)
DEFINE_GEMM_SB256(q4_gemm_q6_k,   210, sb256_q6_k_u,   unpack_q6_k_one,   dot_q6_k_u)

#define DEFINE_GEMM_SB256_B8(NAME, BLK_BYTES, UNPACK_TY, UNPACK_FN, DOT_U_FN) \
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
        const UNPACK_TY wu = UNPACK_FN(row + bi * BLK_BYTES, sub); \
        s[0] += DOT_U_FN(wu, xq + (size_t)(b0 + 0) * nb32 + bi * 8); \
        if (bn > 1) s[1] += DOT_U_FN(wu, xq + (size_t)(b0 + 1) * nb32 + bi * 8); \
        if (bn > 2) s[2] += DOT_U_FN(wu, xq + (size_t)(b0 + 2) * nb32 + bi * 8); \
        if (bn > 3) s[3] += DOT_U_FN(wu, xq + (size_t)(b0 + 3) * nb32 + bi * 8); \
        if (bn > 4) s[4] += DOT_U_FN(wu, xq + (size_t)(b0 + 4) * nb32 + bi * 8); \
        if (bn > 5) s[5] += DOT_U_FN(wu, xq + (size_t)(b0 + 5) * nb32 + bi * 8); \
        if (bn > 6) s[6] += DOT_U_FN(wu, xq + (size_t)(b0 + 6) * nb32 + bi * 8); \
        if (bn > 7) s[7] += DOT_U_FN(wu, xq + (size_t)(b0 + 7) * nb32 + bi * 8); \
    } \
    _Pragma("unroll") \
    for (int t = 0; t < 8; ++t) { \
        if (t < bn) { \
            float sv = warp_sum(s[t]); \
            if (lane == 0) y[(size_t)(b0 + t) * out_stride + r] = sv; \
        } \
    } \
}

DEFINE_GEMM_SB256_B8(q4_gemm_q5_k_b8,   176, sb256_q45_k_u,  unpack_q5_k_one,   dot_q45_k_u)
DEFINE_GEMM_SB256_B8(q4_gemm_q6_k_b8,   210, sb256_q6_k_u,   unpack_q6_k_one,   dot_q6_k_u)
DEFINE_GEMM_SB256_B8(q4_gemm_iq4_xs_b8, 136, sb256_iq4_xs_u, unpack_iq4_xs_one, dot_iq4_xs_u)

// Fast exact Q4_K header unpack for j in 0..3 using bit ops on the 3 scale/min uint32 words.
__device__ __forceinline__ void unpack_sc_mn_pair(
    uint32_t y, uint32_t z, uint32_t w, int j,
    float d, float dmin,
    float& ds1, float& dm1, float& ds2, float& dm2, float mscale
) {
    uint32_t s1, m1, s2, m2;
    if (j < 2) {
        int sh = j * 16;
        s1 = (y >> sh) & 63u;
        s2 = (y >> (sh + 8)) & 63u;
        m1 = (z >> sh) & 63u;
        m2 = (z >> (sh + 8)) & 63u;
    } else {
        int sh = (j - 2) * 16;
        s1 = ((w >> sh) & 0x0fu) | (((y >> sh) & 0xc0u) >> 2);
        s2 = ((w >> (sh + 8)) & 0x0fu) | (((y >> (sh + 8)) & 0xc0u) >> 2);
        m1 = ((w >> (sh + 4)) & 0x0fu) | (((z >> sh) & 0xc0u) >> 2);
        m2 = ((w >> (sh + 12)) & 0x0fu) | (((z >> (sh + 8)) & 0xc0u) >> 2);
    }
    ds1 = d * (float)s1;
    dm1 = (mscale * dmin) * (float)m1;
    ds2 = d * (float)s2;
    dm2 = (mscale * dmin) * (float)m2;
}

// Coalesced K_LANES=8 Q4_K MMQ (`u32x4` = 16B/lane = 128B exact `qs` transaction, zero sector waste).
// Requires `cols % 256 == 0`; handles arbitrary `rows`, `b_cnt`, and `out_stride`.
template<int WARPS, int N_TILE, int KB, int RG>
__device__ void q4k_k8_opt_impl(
    int tile_bx,
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    constexpr int ROWS_PER_WARP = 4 * RG;
    constexpr int M_TILE = WARPS * ROWS_PER_WARP;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int lane_k = lane & 7;
    int r0 = tile_bx * M_TILE + (tid >> 5) * ROWS_PER_WARP + (lane >> 3) * RG;
    int b0 = (int)blockIdx.y * N_TILE;
    if (b0 >= b_cnt) return;
    int bn = b_cnt - b0;
    if (bn > N_TILE) bn = N_TILE;
    int nb256 = cols >> 8;
    int nb32 = cols >> 5;

    __shared__ i32x4 sq4[KB][N_TILE][16];
    __shared__ f32x2 sds[KB][N_TILE][8];

    float acc[RG][N_TILE];
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        #pragma unroll
        for (int t = 0; t < N_TILE; ++t) acc[g][t] = 0.0f;
    }

    int j = lane_k >> 1;
    int h = lane_k & 1;
    int is = j * 2;
    int li = is * 2 + h;
    int hi = (is + 1) * 2 + h;

    for (int b_base = 0; b_base < nb256; b_base += KB) {
        int kb_act = nb256 - b_base;
        if (kb_act > KB) kb_act = KB;
        int total_q = kb_act * bn * 16;
        for (int idx = tid; idx < total_q; idx += WARPS * 32) {
            int qi = idx & 15;
            int rem = idx >> 4;
            int t = rem % bn;
            int k = rem / bn;
            const int* p = &xq[(size_t)(b0 + t) * nb32 + (b_base + k) * 8 + (qi >> 1)].qs[(qi & 1) * 4];
            i32x4 val;
            val.x = p[0]; val.y = p[1]; val.z = p[2]; val.w = p[3];
            sq4[k][t][qi] = val;
        }
        int total_d = kb_act * bn * 8;
        for (int idx = tid; idx < total_d; idx += WARPS * 32) {
            int sb = idx & 7;
            int rem = idx >> 3;
            int t = rem % bn;
            int k = rem / bn;
            const block_q8_1* xb = xq + (size_t)(b0 + t) * nb32 + (b_base + k) * 8 + sb;
            f32x2 dv;
            dv.x = xb->d; dv.y = xb->s;
            sds[k][t][sb] = dv;
        }
        __syncthreads();

        for (int k = 0; k < kb_act; ++k) {
            u32x4 hdr[RG], q4[RG];
            #pragma unroll
            for (int g = 0; g < RG; ++g) {
                int r = r0 + g;
                if (r < rows) {
                    const uint8_t* blk = w + (size_t)r * nb256 * 144 + (b_base + k) * 144;
                    hdr[g] = *(const u32x4*)blk;
                    q4[g]  = *(const u32x4*)(blk + 16 + lane_k * 16);
                } else {
                    hdr[g].x = 0u; hdr[g].y = 0u; hdr[g].z = 0u; hdr[g].w = 0u;
                    q4[g].x  = 0u; q4[g].y  = 0u; q4[g].z  = 0u; q4[g].w  = 0u;
                }
            }
            float ds1[RG], dm1[RG], ds2[RG], dm2[RG];
            #pragma unroll
            for (int g = 0; g < RG; ++g) {
                float d = f16_to_f32((uint16_t)(hdr[g].x & 0xffffu));
                float dmin = f16_to_f32((uint16_t)(hdr[g].x >> 16));
                unpack_sc_mn_pair(hdr[g].y, hdr[g].z, hdr[g].w, j, d, dmin, ds1[g], dm1[g], ds2[g], dm2[g], 0.5f);
            }
            #pragma unroll
            for (int t = 0; t < N_TILE; ++t) {
                if (t < bn) {
                    i32x4 xl = sq4[k][t][li];
                    i32x4 xh = sq4[k][t][hi];
                    f32x2 dl = sds[k][t][is];
                    f32x2 dh = sds[k][t][is + 1];
                    #pragma unroll
                    for (int g = 0; g < RG; ++g) {
                        int w0 = (int)q4[g].x, w1 = (int)q4[g].y, w2 = (int)q4[g].z, w3 = (int)q4[g].w;
                        int a0 = dp4a_u8s8(w0 & 0x0f0f0f0f, xl.x, 0);
                        a0     = dp4a_u8s8(w1 & 0x0f0f0f0f, xl.y, a0);
                        a0     = dp4a_u8s8(w2 & 0x0f0f0f0f, xl.z, a0);
                        a0     = dp4a_u8s8(w3 & 0x0f0f0f0f, xl.w, a0);
                        int a1 = dp4a_u8s8((w0 >> 4) & 0x0f0f0f0f, xh.x, 0);
                        a1     = dp4a_u8s8((w1 >> 4) & 0x0f0f0f0f, xh.y, a1);
                        a1     = dp4a_u8s8((w2 >> 4) & 0x0f0f0f0f, xh.z, a1);
                        a1     = dp4a_u8s8((w3 >> 4) & 0x0f0f0f0f, xh.w, a1);
                        acc[g][t] += (ds1[g] * dl.x * (float)a0 - dm1[g] * dl.y)
                                   + (ds2[g] * dh.x * (float)a1 - dm2[g] * dh.y);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        int r = r0 + g;
        if (r < rows) {
            #pragma unroll
            for (int t = 0; t < N_TILE; ++t) {
                if (t < bn) {
                    float v = acc[g][t];
                    v += FERRUM_SHFL_DOWN(v, 4);
                    v += FERRUM_SHFL_DOWN(v, 2);
                    v += FERRUM_SHFL_DOWN(v, 1);
                    if (lane_k == 0) y[(size_t)(b0 + t) * out_stride + r] = v;
                }
            }
        }
    }
}

// Coalesced Q4_K MMQ for b_cnt in 2..=4 (`M_TILE=32`, `N_TILE=4`, `KB=2`, `RG=2`, 128 thr/CTA).
extern "C" __global__ void q4_gemm_q4_k_mmq_b4(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    q4k_k8_opt_impl<4, 4, 2, 2>((int)blockIdx.x, w, xq, y, cols, rows, b_cnt, out_stride);
}

// Coalesced Q4_K MMQ for b_cnt in 5..=8 (`M_TILE=64`, `N_TILE=8`, `KB=2`, `RG=4`, 128 thr/CTA).
extern "C" __global__ void q4_gemm_q4_k_b8(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    q4k_k8_opt_impl<4, 8, 2, 4>((int)blockIdx.x, w, xq, y, cols, rows, b_cnt, out_stride);
}

// Coalesced single-pass Q4_K MMQ for b_cnt >= 9 (`M_TILE=64`, `N_TILE=16`, `KB=1`, `RG=4`, 128 thr/CTA).
extern "C" __global__ void q4_gemm_q4_k_b16(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    q4k_k8_opt_impl<4, 16, 1, 4>((int)blockIdx.x, w, xq, y, cols, rows, b_cnt, out_stride);
}

// High-occupancy M_TILE=16 (RG=1) Q4_K MMQ for medium-row matrices (`rows <= 2048`, e.g. `wq`/`wg` -> 128 CTAs on 68 SMs).
extern "C" __global__ void q4_gemm_q4_k_b4_m16(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    q4k_k8_opt_impl<4, 4, 2, 1>((int)blockIdx.x, w, xq, y, cols, rows, b_cnt, out_stride);
}

extern "C" __global__ void q4_gemm_q4_k_b8_m16(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    q4k_k8_opt_impl<4, 8, 2, 1>((int)blockIdx.x, w, xq, y, cols, rows, b_cnt, out_stride);
}

extern "C" __global__ void q4_gemm_q4_k_b16_m16(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    q4k_k8_opt_impl<4, 16, 1, 1>((int)blockIdx.x, w, xq, y, cols, rows, b_cnt, out_stride);
}

// Multi-output Q4_K dispatcher: launches up to 4 matrices (`wq, wg, wk, wv`) sharing `(xq, cols, b_cnt)`
// in ONE grid, saturating all SMs (e.g. 136/68/544 CTAs = exact waves on 68-SM Turing!).
template<int WARPS, int N_TILE, int KB, int RG>
__device__ void q4k_multi4_impl(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3,
    int cols, int r0, int r1, int r2, int r3, int b_cnt
) {
    constexpr int M_TILE = WARPS * 4 * RG;
    int bx = (int)blockIdx.x;
    int t0 = (w0 && r0 > 0) ? ((r0 + M_TILE - 1) / M_TILE) : 0;
    if (bx < t0) { q4k_k8_opt_impl<WARPS, N_TILE, KB, RG>(bx, w0, xq, y0, cols, r0, b_cnt, r0); return; }
    bx -= t0;
    int t1 = (w1 && r1 > 0) ? ((r1 + M_TILE - 1) / M_TILE) : 0;
    if (bx < t1) { q4k_k8_opt_impl<WARPS, N_TILE, KB, RG>(bx, w1, xq, y1, cols, r1, b_cnt, r1); return; }
    bx -= t1;
    int t2 = (w2 && r2 > 0) ? ((r2 + M_TILE - 1) / M_TILE) : 0;
    if (bx < t2) { q4k_k8_opt_impl<WARPS, N_TILE, KB, RG>(bx, w2, xq, y2, cols, r2, b_cnt, r2); return; }
    bx -= t2;
    if (w3 && r3 > 0) { q4k_k8_opt_impl<WARPS, N_TILE, KB, RG>(bx, w3, xq, y3, cols, r3, b_cnt, r3); }
}

extern "C" __global__ void q4_qkvg_q4_k_b1_lds(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3,
    int cols, int r0, int r1, int r2, int r3, int b_cnt
) {
    (void)b_cnt;
    __shared__ block_q8_1 sxq[320];
    int nb32 = cols / 32;
    int* dst_i = (int*)sxq;
    const int* src_i = (const int*)xq;
    for (int i = threadIdx.x; i < nb32 * 10; i += blockDim.x) dst_i[i] = src_i[i];
    __syncthreads();

    int bx = (int)blockIdx.x;
    const uint8_t* w = nullptr;
    float* y = nullptr;
    int rows = 0;
    int t0 = (w0 && r0 > 0) ? ((r0 + 7) / 8) : 0;
    if (bx < t0) { w = w0; y = y0; rows = r0; }
    else {
        bx -= t0;
        int t1 = (w1 && r1 > 0) ? ((r1 + 7) / 8) : 0;
        if (bx < t1) { w = w1; y = y1; rows = r1; }
        else {
            bx -= t1;
            int t2 = (w2 && r2 > 0) ? ((r2 + 7) / 8) : 0;
            if (bx < t2) { w = w2; y = y2; rows = r2; }
            else {
                bx -= t2;
                if (w3 && r3 > 0) { w = w3; y = y3; rows = r3; }
            }
        }
    }
    if (!w) return;
    int r = bx * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    int sub = lane & 15;
    int nb256 = cols / 256;
    const uint8_t* row = w + (size_t)r * nb256 * 144;
    float s = 0.0f;
    for (int bi = (lane >> 4); bi < nb256; bi += 2) {
        s += dot_q4_k_one(row + bi * 144, sub, sxq + bi * 8);
    }
    s = warp_sum(s);
    if (lane == 0) y[r] = s;
}

extern "C" __global__ void q4_qkvg_q4_k_b4(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3,
    int cols, int r0, int r1, int r2, int r3, int b_cnt
) {
    q4k_multi4_impl<4, 4, 2, 2>(w0, w1, w2, w3, xq, y0, y1, y2, y3, cols, r0, r1, r2, r3, b_cnt);
}

extern "C" __global__ void q4_qkvg_q4_k_b8(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3,
    int cols, int r0, int r1, int r2, int r3, int b_cnt
) {
    q4k_multi4_impl<4, 8, 2, 2>(w0, w1, w2, w3, xq, y0, y1, y2, y3, cols, r0, r1, r2, r3, b_cnt);
}

extern "C" __global__ void q4_qkvg_q4_k_b16(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y0, float* __restrict__ y1,
    float* __restrict__ y2, float* __restrict__ y3,
    int cols, int r0, int r1, int r2, int r3, int b_cnt
) {
    q4k_multi4_impl<4, 16, 1, 4>(w0, w1, w2, w3, xq, y0, y1, y2, y3, cols, r0, r1, r2, r3, b_cnt);
}

// Fused coalesced Q4_K FFN gate+up+SwiGLU (+ direct on-SMEM Q8_1 quantization) for b_cnt in 5..=8 (`M_TILE=32`, `N_TILE=8`, `KB=2`, `RG=2`).
// Shares SMEM `sq4`/`sds` across gate & up and eliminates `ff_g`/`ff_u` global round-trips, SwiGLU launch, and `quantize_q8_1`!
extern "C" __global__ void q4_ffn_gate_up_swiglu_q4_k_b8(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ h_out,
    block_q8_1* __restrict__ hq_out,
    int cols, int ff, int b_cnt
) {
    constexpr int WARPS = 4;
    constexpr int N_TILE = 8;
    constexpr int KB = 2;
    constexpr int RG = 2;
    constexpr int RPW = 4 * RG;
    constexpr int MT = WARPS * RPW;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int lk = lane & 7;
    int row_in_tile = wid * RPW + (lane >> 3) * RG;
    int r0 = (int)blockIdx.x * MT + row_in_tile;
    int b0 = (int)blockIdx.y * N_TILE;
    if (b0 >= b_cnt) return;
    int bn = b_cnt - b0;
    if (bn > N_TILE) bn = N_TILE;
    int nb256 = cols >> 8;
    int nb32 = cols >> 5;

    __shared__ i32x4 sq4[KB][N_TILE][16];
    __shared__ f32x2 sds[KB][N_TILE][8];

    float ag[RG][N_TILE], au[RG][N_TILE];
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        #pragma unroll
        for (int t = 0; t < N_TILE; ++t) { ag[g][t] = 0.0f; au[g][t] = 0.0f; }
    }

    int j = lk >> 1, h = lk & 1, is = j * 2;
    int li = is * 2 + h, hi = (is + 1) * 2 + h;

    for (int bb = 0; bb < nb256; bb += KB) {
        int ka = nb256 - bb;
        if (ka > KB) ka = KB;
        for (int idx = tid; idx < ka * bn * 16; idx += WARPS * 32) {
            int qi = idx & 15, rem = idx >> 4, t = rem % bn, k = rem / bn;
            const int* p = &xq[(size_t)(b0 + t) * nb32 + (bb + k) * 8 + (qi >> 1)].qs[(qi & 1) * 4];
            i32x4 v; v.x = p[0]; v.y = p[1]; v.z = p[2]; v.w = p[3];
            sq4[k][t][qi] = v;
        }
        for (int idx = tid; idx < ka * bn * 8; idx += WARPS * 32) {
            int sb = idx & 7, rem = idx >> 3, t = rem % bn, k = rem / bn;
            const block_q8_1* xb = xq + (size_t)(b0 + t) * nb32 + (bb + k) * 8 + sb;
            f32x2 dv; dv.x = xb->d; dv.y = xb->s;
            sds[k][t][sb] = dv;
        }
        __syncthreads();
        for (int k = 0; k < ka; ++k) {
            u32x4 hg[RG], qg[RG], hu[RG], qu[RG];
            #pragma unroll
            for (int g = 0; g < RG; ++g) {
                int r = r0 + g;
                if (r < ff) {
                    const uint8_t* bg = wg + (size_t)r * nb256 * 144 + (bb + k) * 144;
                    const uint8_t* bu = wu + (size_t)r * nb256 * 144 + (bb + k) * 144;
                    hg[g] = *(const u32x4*)bg; qg[g] = *(const u32x4*)(bg + 16 + lk * 16);
                    hu[g] = *(const u32x4*)bu; qu[g] = *(const u32x4*)(bu + 16 + lk * 16);
                } else {
                    hg[g].x = 0u; hg[g].y = 0u; hg[g].z = 0u; hg[g].w = 0u;
                    qg[g].x = 0u; qg[g].y = 0u; qg[g].z = 0u; qg[g].w = 0u;
                    hu[g].x = 0u; hu[g].y = 0u; hu[g].z = 0u; hu[g].w = 0u;
                    qu[g].x = 0u; qu[g].y = 0u; qu[g].z = 0u; qu[g].w = 0u;
                }
            }
            float dsg1[RG], dmg1[RG], dsg2[RG], dmg2[RG];
            float dsu1[RG], dmu1[RG], dsu2[RG], dmu2[RG];
            #pragma unroll
            for (int g = 0; g < RG; ++g) {
                float dg = f16_to_f32((uint16_t)(hg[g].x & 0xffffu));
                float dmg = f16_to_f32((uint16_t)(hg[g].x >> 16));
                unpack_sc_mn_pair(hg[g].y, hg[g].z, hg[g].w, j, dg, dmg, dsg1[g], dmg1[g], dsg2[g], dmg2[g], 0.5f);
                float du = f16_to_f32((uint16_t)(hu[g].x & 0xffffu));
                float dmu = f16_to_f32((uint16_t)(hu[g].x >> 16));
                unpack_sc_mn_pair(hu[g].y, hu[g].z, hu[g].w, j, du, dmu, dsu1[g], dmu1[g], dsu2[g], dmu2[g], 0.5f);
            }
            #pragma unroll
            for (int t = 0; t < N_TILE; ++t) {
                if (t < bn) {
                    i32x4 xl = sq4[k][t][li], xh = sq4[k][t][hi];
                    f32x2 dl = sds[k][t][is], dh = sds[k][t][is + 1];
                    #pragma unroll
                    for (int g = 0; g < RG; ++g) {
                        int w0 = (int)qg[g].x, w1 = (int)qg[g].y, w2 = (int)qg[g].z, w3 = (int)qg[g].w;
                        int a0 = dp4a_u8s8(w0 & 0x0f0f0f0f, xl.x, 0);
                        a0     = dp4a_u8s8(w1 & 0x0f0f0f0f, xl.y, a0);
                        a0     = dp4a_u8s8(w2 & 0x0f0f0f0f, xl.z, a0);
                        a0     = dp4a_u8s8(w3 & 0x0f0f0f0f, xl.w, a0);
                        int a1 = dp4a_u8s8((w0 >> 4) & 0x0f0f0f0f, xh.x, 0);
                        a1     = dp4a_u8s8((w1 >> 4) & 0x0f0f0f0f, xh.y, a1);
                        a1     = dp4a_u8s8((w2 >> 4) & 0x0f0f0f0f, xh.z, a1);
                        a1     = dp4a_u8s8((w3 >> 4) & 0x0f0f0f0f, xh.w, a1);
                        ag[g][t] += (dsg1[g] * dl.x * (float)a0 - dmg1[g] * dl.y)
                                  + (dsg2[g] * dh.x * (float)a1 - dmg2[g] * dh.y);
                        int u0 = (int)qu[g].x, u1 = (int)qu[g].y, u2 = (int)qu[g].z, u3 = (int)qu[g].w;
                        int b0i = dp4a_u8s8(u0 & 0x0f0f0f0f, xl.x, 0);
                        b0i     = dp4a_u8s8(u1 & 0x0f0f0f0f, xl.y, b0i);
                        b0i     = dp4a_u8s8(u2 & 0x0f0f0f0f, xl.z, b0i);
                        b0i     = dp4a_u8s8(u3 & 0x0f0f0f0f, xl.w, b0i);
                        int b1i = dp4a_u8s8((u0 >> 4) & 0x0f0f0f0f, xh.x, 0);
                        b1i     = dp4a_u8s8((u1 >> 4) & 0x0f0f0f0f, xh.y, b1i);
                        b1i     = dp4a_u8s8((u2 >> 4) & 0x0f0f0f0f, xh.z, b1i);
                        b1i     = dp4a_u8s8((u3 >> 4) & 0x0f0f0f0f, xh.w, b1i);
                        au[g][t] += (dsu1[g] * dl.x * (float)b0i - dmu1[g] * dl.y)
                                  + (dsu2[g] * dh.x * (float)b1i - dmu2[g] * dh.y);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (hq_out != nullptr && (ff & 31) == 0) {
        float* sout = (float*)sq4;
        if (tid < N_TILE * 32) sout[tid] = 0.0f;
        __syncthreads();
        #pragma unroll
        for (int g = 0; g < RG; ++g) {
            int r = r0 + g;
            #pragma unroll
            for (int t = 0; t < N_TILE; ++t) {
                if (t < bn) {
                    float vg = ag[g][t], vu = au[g][t];
                    vg += FERRUM_SHFL_DOWN(vg, 4); vg += FERRUM_SHFL_DOWN(vg, 2); vg += FERRUM_SHFL_DOWN(vg, 1);
                    vu += FERRUM_SHFL_DOWN(vu, 4); vu += FERRUM_SHFL_DOWN(vu, 2); vu += FERRUM_SHFL_DOWN(vu, 1);
                    if (lk == 0 && r < ff) sout[t * 32 + row_in_tile + g] = silu_f(vg) * vu;
                }
            }
        }
        __syncthreads();
        int ff_nb32 = ff >> 5;
        for (int t = wid; t < bn; t += WARPS) {
            float v = sout[t * 32 + lane];
            float amax = warp_max_all(v < 0.0f ? -v : v);
            float d = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            int qsum = warp_sum_i_all(q);
            int g0 = lane & ~3;
            int q0 = FERRUM_SHFL(q, g0 + 0), q1 = FERRUM_SHFL(q, g0 + 1), q2 = FERRUM_SHFL(q, g0 + 2), q3 = FERRUM_SHFL(q, g0 + 3);
            block_q8_1* dst = hq_out + (size_t)(b0 + t) * ff_nb32 + (int)blockIdx.x;
            if ((lane & 3) == 0) dst->qs[lane >> 2] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
            if (lane == 0) { dst->d = d; dst->s = d * (float)qsum; }
        }
        return;
    }
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        int r = r0 + g;
        if (r < ff) {
            #pragma unroll
            for (int t = 0; t < N_TILE; ++t) {
                if (t < bn) {
                    float vg = ag[g][t], vu = au[g][t];
                    vg += FERRUM_SHFL_DOWN(vg, 4); vg += FERRUM_SHFL_DOWN(vg, 2); vg += FERRUM_SHFL_DOWN(vg, 1);
                    vu += FERRUM_SHFL_DOWN(vu, 4); vu += FERRUM_SHFL_DOWN(vu, 2); vu += FERRUM_SHFL_DOWN(vu, 1);
                    if (lk == 0) h_out[(size_t)(b0 + t) * ff + r] = silu_f(vg) * vu;
                }
            }
        }
    }
}

// Decode-optimized LDS-cached Q4_K GEMV (`b_cnt == 1`, `cols <= 10240`, `rows >= 512`):
// Loads `nb32` Q8_1 input blocks ONCE per 8 output rows into 12.5 KB shared memory.
extern "C" __global__ void q4_gemm_q4_k_b1_lds(
    const uint8_t* __restrict__ w,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    (void)b_cnt;
    __shared__ block_q8_1 sxq[320];
    int nb32 = cols / 32;
    int* dst_i = (int*)sxq;
    const int* src_i = (const int*)xq;
    for (int i = threadIdx.x; i < nb32 * 10; i += blockDim.x) dst_i[i] = src_i[i];
    __syncthreads();

    int r = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
    if (r >= rows) return;
    int lane = threadIdx.x & 31;
    int sub = lane & 15;
    int nb256 = cols / 256;
    const uint8_t* row = w + (size_t)r * nb256 * 144;
    float s = 0.0f;
    for (int bi = (lane >> 4); bi < nb256; bi += 2) {
        s += dot_q4_k_one(row + bi * 144, sub, sxq + bi * 8);
    }
    s = warp_sum(s);
    if (lane == 0) y[r] = s;
}

// High-occupancy 4-warp/row Q4_K GEMM for small-row matrices (`attn_k`/`attn_v`: 128..256 rows).
extern "C" __global__ void q4_gemm_q4_k_row1(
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
    int sub = lane & 15;
    int nb256 = cols / 256;
    int nb32 = cols / 32;
    const uint8_t* row = w + (size_t)r * nb256 * 144;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int bi = wid * 2 + (lane >> 4); bi < nb256; bi += 8) {
        const uint8_t* blk = row + bi * 144;
        s0 += dot_q4_k_one(blk, sub, xq + (size_t)(b0 + 0) * nb32 + bi * 8);
        if (bn > 1) s1 += dot_q4_k_one(blk, sub, xq + (size_t)(b0 + 1) * nb32 + bi * 8);
        if (bn > 2) s2 += dot_q4_k_one(blk, sub, xq + (size_t)(b0 + 2) * nb32 + bi * 8);
        if (bn > 3) s3 += dot_q4_k_one(blk, sub, xq + (size_t)(b0 + 3) * nb32 + bi * 8);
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

// Fused dense Q4_K FFN gate+up+SwiGLU for decode (`b_cnt == 1`, `cols <= 10240`):
// Loads `block_in_q` ONCE into LDS and eliminates intermediate global `sh_g`/`sh_u` writes!
extern "C" __global__ void q4_ffn_gate_up_swiglu_q4_k_b1_lds(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const block_q8_1* __restrict__ xq,
    float* __restrict__ h_out,
    int cols, int ff
) {
    __shared__ block_q8_1 sxq[320];
    int nb32 = cols / 32;
    int* dst_i = (int*)sxq;
    const int* src_i = (const int*)xq;
    for (int i = threadIdx.x; i < nb32 * 10; i += blockDim.x) dst_i[i] = src_i[i];
    __syncthreads();

    int r = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
    if (r >= ff) return;
    int lane = threadIdx.x & 31;
    int sub = lane & 15;
    int nb256 = cols / 256;
    const uint8_t* rg = wg + (size_t)r * nb256 * 144;
    const uint8_t* ru = wu + (size_t)r * nb256 * 144;
    float sg = 0.0f, su = 0.0f;
    for (int bi = (lane >> 4); bi < nb256; bi += 2) {
        const block_q8_1* xsb = sxq + bi * 8;
        sg += dot_q4_k_one(rg + bi * 144, sub, xsb);
        su += dot_q4_k_one(ru + bi * 144, sub, xsb);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) h_out[r] = silu_f(sg) * su;
}

extern "C" __global__ void logit_scale_softcap_k(
    float* __restrict__ logits,
    int n, float scale, float softcap
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float v = logits[i] * scale;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    logits[i] = v;
}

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
    __shared__ int sm_u[8];
    __shared__ int sm_p[8];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid < 256) cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int eid = exp_ids[p];
        if (eid >= 0 && eid < n_exp) atomicAdd(&cnt[eid], 1);
    }
    __syncthreads();
    int my_c = (tid < n_exp) ? cnt[tid] : 0;
    int u_inc = (my_c > 0) ? 1 : 0;
    int c_inc = my_c;
    _Pragma("unroll")
    for (int off = 1; off < 32; off <<= 1) {
        int src = (lane >= off) ? (lane - off) : 0;
        int tu = FERRUM_SHFL(u_inc, src);
        int tc = FERRUM_SHFL(c_inc, src);
        if (lane >= off) { u_inc += tu; c_inc += tc; }
    }
    if (lane == 31) {
        sm_u[wid] = u_inc;
        sm_p[wid] = c_inc;
    }
    __syncthreads();
    if (tid == 0) {
        int au = 0;
        int ap = 0;
        for (int w = 0; w < 8; ++w) {
            int nu = sm_u[w];
            int np = sm_p[w];
            sm_u[w] = au;
            sm_p[w] = ap;
            au += nu;
            ap += np;
        }
        u_off[au] = ap;
        *u_cnt_out = au;
    }
    __syncthreads();
    if (my_c > 0) {
        int ui = sm_u[wid] + u_inc - 1;
        int pi = sm_p[wid] + c_inc - my_c;
        eid_to_u[tid] = ui;
        u_eids[ui] = tid;
        u_off[ui] = pi;
        cursor[ui] = pi;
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

#define DEFINE_MOE_GU_GROUPED_SB256(NAME, BLK_BYTES, UNPACK_TY, UNPACK_FN, DOT_U_FN) \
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
            const UNPACK_TY ug = UNPACK_FN(rg + bi * BLK_BYTES, sub); \
            const UNPACK_TY uu = UNPACK_FN(ru + bi * BLK_BYTES, sub); \
            _Pragma("unroll") \
            for (int t = 0; t < 8; ++t) { \
                if (t < cnt) { \
                    sg[t] += DOT_U_FN(ug, xbs[t] + bi * 8); \
                    su[t] += DOT_U_FN(uu, xbs[t] + bi * 8); \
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

DEFINE_MOE_GU_GROUPED_SB256(moe_gu_grp_iq4_xs, 136, sb256_iq4_xs_u, unpack_iq4_xs_one, dot_iq4_xs_u)
DEFINE_MOE_GU_GROUPED_SB256(moe_gu_grp_q4_k,   144, sb256_q45_k_u,  unpack_q4_k_one,   dot_q45_k_u)
DEFINE_MOE_GU_GROUPED_SB256(moe_gu_grp_q5_k,   176, sb256_q45_k_u,  unpack_q5_k_one,   dot_q45_k_u)

#define DEFINE_MOE_DOWN_GROUPED_SB256(NAME, BLK_BYTES, UNPACK_TY, UNPACK_FN, DOT_U_FN) \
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
            const UNPACK_TY ud = UNPACK_FN(rd + bi * BLK_BYTES, sub); \
            _Pragma("unroll") \
            for (int t = 0; t < 8; ++t) { \
                if (t < cnt) sd[t] += DOT_U_FN(ud, hbs[t] + bi * 8); \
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

DEFINE_MOE_DOWN_GROUPED_SB256(moe_down_grp_q4_k, 144, sb256_q45_k_u, unpack_q4_k_one, dot_q45_k_u)
DEFINE_MOE_DOWN_GROUPED_SB256(moe_down_grp_q5_k, 176, sb256_q45_k_u, unpack_q5_k_one, dot_q45_k_u)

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

// Coalesced SMEM-staged BF16 GEMM template (`cols % 64 == 0`, zero register spills).
template<int WARPS, int N_TILE, int RG>
__device__ void bf16_smem_impl(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    constexpr int ROWS_PER_WARP = 4 * RG;
    constexpr int M_TILE = WARPS * ROWS_PER_WARP;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int lane_k = lane & 7;
    int r0 = (int)blockIdx.x * M_TILE + (tid >> 5) * ROWS_PER_WARP + (lane >> 3) * RG;
    int b0 = (int)blockIdx.y * N_TILE;
    if (b0 >= b_cnt) return;
    int bn = b_cnt - b0;
    if (bn > N_TILE) bn = N_TILE;

    __shared__ f32x4 sx[N_TILE][16];
    float acc[RG][N_TILE];
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        #pragma unroll
        for (int t = 0; t < N_TILE; ++t) acc[g][t] = 0.0f;
    }

    for (int c0 = 0; c0 < cols; c0 += 64) {
        int tot = bn * 16;
        for (int idx = tid; idx < tot; idx += WARPS * 32) {
            int qi = idx & 15;
            int t = idx >> 4;
            sx[t][qi] = *(const f32x4*)(x + (size_t)(b0 + t) * cols + c0 + qi * 4);
        }
        __syncthreads();
        u32x4 wb[RG];
        #pragma unroll
        for (int g = 0; g < RG; ++g) {
            int r = r0 + g;
            if (r < rows) {
                wb[g] = *(const u32x4*)((const uint16_t*)(w + (size_t)r * cols * 2) + c0 + lane_k * 8);
            } else {
                wb[g].x = 0u; wb[g].y = 0u; wb[g].z = 0u; wb[g].w = 0u;
            }
        }
        #pragma unroll
        for (int t = 0; t < N_TILE; ++t) {
            if (t < bn) {
                f32x4 xa = sx[t][lane_k * 2];
                f32x4 xb = sx[t][lane_k * 2 + 1];
                #pragma unroll
                for (int g = 0; g < RG; ++g) {
                    acc[g][t] += bf16_to_f32((uint16_t)(wb[g].x & 0xffffu)) * xa.x
                               + bf16_to_f32((uint16_t)(wb[g].x >> 16))     * xa.y
                               + bf16_to_f32((uint16_t)(wb[g].y & 0xffffu)) * xa.z
                               + bf16_to_f32((uint16_t)(wb[g].y >> 16))     * xa.w
                               + bf16_to_f32((uint16_t)(wb[g].z & 0xffffu)) * xb.x
                               + bf16_to_f32((uint16_t)(wb[g].z >> 16))     * xb.y
                               + bf16_to_f32((uint16_t)(wb[g].w & 0xffffu)) * xb.z
                               + bf16_to_f32((uint16_t)(wb[g].w >> 16))     * xb.w;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < RG; ++g) {
        int r = r0 + g;
        if (r < rows) {
            #pragma unroll
            for (int t = 0; t < N_TILE; ++t) {
                if (t < bn) {
                    float v = acc[g][t];
                    v += FERRUM_SHFL_DOWN(v, 4);
                    v += FERRUM_SHFL_DOWN(v, 2);
                    v += FERRUM_SHFL_DOWN(v, 1);
                    if (lane_k == 0) y[(size_t)(b0 + t) * out_stride + r] = v;
                }
            }
        }
    }
}

extern "C" __global__ void q4_gemm_bf16_b8(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    if ((cols & 63) == 0) {
        bf16_smem_impl<4, 8, 1>(w, x, y, cols, rows, b_cnt, out_stride);
        return;
    }
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    int b0 = (int)blockIdx.y * 8;
    if (r >= rows || b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 8) bn = 8;
    int lane = threadIdx.x & 31;
    const uint16_t* row = (const uint16_t*)(w + (size_t)r * cols * 2);
    float s[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane; i < cols; i += 32) {
        float wv = bf16_to_f32(row[i]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < bn) s[t] += wv * x[(size_t)(b0 + t) * cols + i];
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

// Coalesced SMEM-staged BF16 GEMM (`M_TILE=32`, `N_TILE=4`, `RG=2`, `cols % 64 == 0`, zero register spills).
extern "C" __global__ void q4_gemm_bf16_b16(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols, int rows, int b_cnt, int out_stride
) {
    bf16_smem_impl<4, 4, 2>(w, x, y, cols, rows, b_cnt, out_stride);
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
            float ov = FERRUM_SHFL_XOR(bv, off);
            int oi = FERRUM_SHFL_XOR(bi, off);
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
    if (eid < 0) return; \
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
    if (eid < 0) return;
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
    if (eid < 0) return; \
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
    if (eid < 0) return;
    int lane = threadIdx.x & 31;
    const float* rd = (const float*)(w_down + ((size_t)eid * rows + r) * cols * 4);
    const float* hb = h + (size_t)(b * top_k + s) * cols;
    float sd = 0.0f;
    for (int i = lane; i < cols; i += 32) sd += rd[i] * hb[i];
    sd = warp_sum(sd);
    if (lane == 0) down_part[(size_t)(b * top_k + s) * rows + r] = sd;
}

// Fused shared-expert gate + up + SwiGLU (Q8_0) + optional sigmoid router gate dot in 1 launch.
// Eliminates 2 kernel launches and 2 intermediate fp32 buffers (sh_g, sh_u) per layer (~80 launches/step).
extern "C" __global__ void moe_shexp_gu_swiglu_q8_0(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const block_q8_1* __restrict__ xq,
    const float* __restrict__ ginp_w,
    const float* __restrict__ x_in,
    float* __restrict__ sh_h,
    float* __restrict__ sh_gate,
    int cols, int sff, int b_cnt
) {
    int b = (int)blockIdx.y;
    if (b >= b_cnt) return;
    int lane = threadIdx.x & 31;
    int sff_blocks = (sff + 3) / 4;
    if ((int)blockIdx.x == sff_blocks) {
        if (ginp_w && sh_gate && threadIdx.x < 32) {
            float dot = 0.0f;
            for (int j = lane; j < cols; j += 32) dot += ginp_w[j] * x_in[(size_t)b * cols + j];
            dot = warp_sum(dot);
            if (lane == 0) sh_gate[b] = sigmoid_f(dot);
        }
        return;
    }
    int r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (r >= sff) return;
    int sub = lane & 7;
    int nb = cols / 32;
    const uint8_t* rg = wg + (size_t)r * nb * 34;
    const uint8_t* ru = wu + (size_t)r * nb * 34;
    const block_q8_1* xb0 = xq + (size_t)b * nb;
    float sg = 0.0f, su = 0.0f;
    for (int bi = (lane >> 3); bi < nb; bi += 4) {
        const block_q8_1* xb = xb0 + bi;
        float xd = xb->d;
        int xq_v = xb->qs[sub];
        const uint8_t* bg = rg + bi * 34;
        const uint8_t* bu = ru + bi * 34;
        float dg = f16_to_f32(rd_u16(bg));
        float du = f16_to_f32(rd_u16(bu));
        int qg = (int)rd_u32_align2(bg + 2 + sub * 4);
        int qu = (int)rd_u32_align2(bu + 2 + sub * 4);
        sg += dg * xd * (float)dp4a_s8(qg, xq_v, 0);
        su += du * xd * (float)dp4a_s8(qu, xq_v, 0);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) sh_h[(size_t)b * sff + r] = silu_f(sg) * su;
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
        float w = exp_w[b * top_k + s];
        if (w != 0.0f) acc += down_part[(size_t)(b * top_k + s) * n_embd + i] * w;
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
        int q0 = FERRUM_SHFL(q, g0 + 0);
        int q1 = FERRUM_SHFL(q, g0 + 1);
        int q2 = FERRUM_SHFL(q, g0 + 2);
        int q3 = FERRUM_SHFL(q, g0 + 3);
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
    int q0 = FERRUM_SHFL(q, g0 + 0);
    int q1 = FERRUM_SHFL(q, g0 + 1);
    int q2 = FERRUM_SHFL(q, g0 + 2);
    int q3 = FERRUM_SHFL(q, g0 + 3);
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
    int q0 = FERRUM_SHFL(q, g0 + 0);
    int q1 = FERRUM_SHFL(q, g0 + 1);
    int q2 = FERRUM_SHFL(q, g0 + 2);
    int q3 = FERRUM_SHFL(q, g0 + 3);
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
    int hc_dim, int ks, int dil, int b_cnt, int snap0_b, int snap1_b,
    float* __restrict__ snap_ring, int snap_stride, int snap_n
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
        if (snap_ring && b < snap_n) {
            float* sr = snap_ring + (size_t)b * snap_stride + (size_t)ch * hist_len;
            for (int h = 0; h < hist_len; ++h) sr[h] = st[h];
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
    int mixed_stride, int conv_dim, int ks, int b_cnt, int snap0_b, int snap1_b,
    float* __restrict__ snap_ring, int snap_stride, int snap_n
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
        if (snap_ring && b < snap_n) {
            float* sr = snap_ring + (size_t)b * snap_stride + (size_t)ch * hist;
            for (int j = 0; j < hist; ++j) sr[j] = st[j];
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
    int conv_dim, int nk, int nv, int hd, int b_cnt, int snap0_b, int snap1_b,
    float* __restrict__ snap_ring, int snap_stride, int snap_n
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
        if (snap_ring && b < snap_n) ((f32x4*)(snap_ring + (size_t)b * snap_stride + row_off))[lane] = m;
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

// ---- Full-Attention Prep (de-interleave, QK-norm, IMRoPE, Paged KV Cache write) ----
extern "C" __global__ void qkv_prep_imrope_kv_k(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ page_table,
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
    int phys_pos = (page_table[pos >> 8] << 8) | (pos & 255);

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
        // K head: RMSNorm + IMRoPE + write paged cache (compact 34B Q8_0 = 2B f16 scale + 32B i8)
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
            size_t row_bytes = (size_t)n_kv_heads * nb_h * 34;
            uint8_t* dst = k_cache + (size_t)phys_pos * row_bytes + kvh * nb_h * 34;
            for (int bi = 0; bi < nb_h; ++bi) {
                float v = kbuf[bi * 32 + lane];
                float amax = warp_max_all(v < 0.0f ? -v : v);
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                uint8_t* blk = dst + bi * 34;
                if (lane == 0) *(uint16_t*)blk = f32_to_f16(d);
                ((int8_t*)(blk + 2))[lane] = (int8_t)q;
            }
        } else {
            uint16_t* dst = ((uint16_t*)k_cache) + (size_t)phys_pos * kv_dim + kvh * hd;
            for (int i = lane; i < hd; i += 32) dst[i] = f32_to_f16(kbuf[i]);
        }
    } else {
        // V head: write paged cache directly
        int kvh = h - n_heads - n_kv_heads;
        int kv_dim = n_kv_heads * hd;
        const float* src = v_in + (size_t)b * kv_dim + kvh * hd;
        if (kv_is_q8) {
            int nb_h = hd / 32;
            size_t row_bytes = (size_t)n_kv_heads * nb_h * 34;
            uint8_t* dst = v_cache + (size_t)phys_pos * row_bytes + kvh * nb_h * 34;
            for (int bi = 0; bi < nb_h; ++bi) {
                float v = src[bi * 32 + lane];
                float amax = warp_max_all(v < 0.0f ? -v : v);
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                uint8_t* blk = dst + bi * 34;
                if (lane == 0) *(uint16_t*)blk = f32_to_f16(d);
                ((int8_t*)(blk + 2))[lane] = (int8_t)q;
            }
        } else {
            uint16_t* dst = ((uint16_t*)v_cache) + (size_t)phys_pos * kv_dim + kvh * hd;
            for (int i = lane; i < hd; i += 32) dst[i] = f32_to_f16(src[i]);
        }
    }
}

// ---- Standard / Muse Glimmer QKV Prep (optional QKV biases, optional QK-norm, NoPE/NeoX/NORM RoPE, Ring-Buffer SWA or Paged KV) ----
extern "C" __global__ void qkv_prep_std_kv_k(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_bias,
    const float* __restrict__ k_bias,
    const float* __restrict__ v_bias,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ page_table,
    float* __restrict__ q_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int n_heads, int n_kv_heads, int hd, int rope_dim, float freq_base, float eps,
    int pos0, int b_cnt, int kv_is_q8, int rope_mode, int ring_cap, int ring_base,
    uint64_t tree_depths_packed, uint64_t tree_anc_packed
) {
    int h = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int total_h = n_heads + 2 * n_kv_heads;
    if (h >= total_h || b >= b_cnt) return;
    int lane = threadIdx.x;
    int cache_pos = pos0 + b;
    int pos = (tree_anc_packed != 0ULL && b < 8)
        ? (pos0 + (int)((tree_depths_packed >> (b * 8)) & 0xffu))
        : cache_pos;
    int phys_pos = (ring_cap > 0)
        ? (ring_base + (cache_pos % ring_cap))
        : ((page_table[cache_pos >> 8] << 8) | (cache_pos & 255));
    __shared__ float sbuf[256];

    if (h < n_heads) {
        int q_dim = n_heads * hd;
        const float* src = q_in + (size_t)b * q_dim + h * hd;
        float* qo = q_out + ((size_t)b * n_heads + h) * hd;
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) {
            float v = src[i] + (q_bias ? q_bias[h * hd + i] : 0.0f);
            sbuf[i] = v;
            ss += v * v;
        }
        if (q_norm_w) {
            ss = warp_sum_all(ss);
            float inv = rsqrtf((ss / (float)hd) + eps);
            for (int i = lane; i < hd; i += 32) {
                sbuf[i] = sbuf[i] * inv * q_norm_w[i];
            }
        }
        __syncthreads();
        int half = rope_dim / 2;
        if (rope_mode == 1) {
            for (int i = lane; i < half; i += 32) {
                float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
                float sn, cs;
                __sincosf(theta, &sn, &cs);
                float x0 = sbuf[i];
                float x1 = sbuf[i + half];
                sbuf[i]        = x0 * cs - x1 * sn;
                sbuf[i + half] = x0 * sn + x1 * cs;
            }
        } else if (rope_mode == 2) {
            for (int i = lane; i < half; i += 32) {
                float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
                float sn, cs;
                __sincosf(theta, &sn, &cs);
                float x0 = sbuf[2 * i];
                float x1 = sbuf[2 * i + 1];
                sbuf[2 * i]     = x0 * cs - x1 * sn;
                sbuf[2 * i + 1] = x0 * sn + x1 * cs;
            }
        }
        __syncthreads();
        for (int i = lane; i < hd; i += 32) qo[i] = sbuf[i];
    } else if (h < n_heads + n_kv_heads) {
        int kvh = h - n_heads;
        int kv_dim = n_kv_heads * hd;
        const float* src = k_in + (size_t)b * kv_dim + kvh * hd;
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) {
            float v = src[i] + (k_bias ? k_bias[kvh * hd + i] : 0.0f);
            sbuf[i] = v;
            ss += v * v;
        }
        if (k_norm_w) {
            ss = warp_sum_all(ss);
            float inv = rsqrtf((ss / (float)hd) + eps);
            for (int i = lane; i < hd; i += 32) {
                sbuf[i] = sbuf[i] * inv * k_norm_w[i];
            }
        }
        __syncthreads();
        int half = rope_dim / 2;
        if (rope_mode == 1) {
            for (int i = lane; i < half; i += 32) {
                float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
                float sn, cs;
                __sincosf(theta, &sn, &cs);
                float x0 = sbuf[i];
                float x1 = sbuf[i + half];
                sbuf[i]        = x0 * cs - x1 * sn;
                sbuf[i + half] = x0 * sn + x1 * cs;
            }
        } else if (rope_mode == 2) {
            for (int i = lane; i < half; i += 32) {
                float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rope_dim);
                float sn, cs;
                __sincosf(theta, &sn, &cs);
                float x0 = sbuf[2 * i];
                float x1 = sbuf[2 * i + 1];
                sbuf[2 * i]     = x0 * cs - x1 * sn;
                sbuf[2 * i + 1] = x0 * sn + x1 * cs;
            }
        }
        __syncthreads();
        if (kv_is_q8) {
            int nb_h = hd / 32;
            size_t row_bytes = (size_t)n_kv_heads * nb_h * 34;
            uint8_t* dst = k_cache + (size_t)phys_pos * row_bytes + kvh * nb_h * 34;
            for (int bi = 0; bi < nb_h; ++bi) {
                float v = sbuf[bi * 32 + lane];
                float amax = warp_max_all(v < 0.0f ? -v : v);
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                uint8_t* blk = dst + bi * 34;
                if (lane == 0) *(uint16_t*)blk = f32_to_f16(d);
                ((int8_t*)(blk + 2))[lane] = (int8_t)q;
            }
        } else {
            uint16_t* dst = ((uint16_t*)k_cache) + (size_t)phys_pos * kv_dim + kvh * hd;
            for (int i = lane; i < hd; i += 32) dst[i] = f32_to_f16(sbuf[i]);
        }
    } else {
        int kvh = h - n_heads - n_kv_heads;
        int kv_dim = n_kv_heads * hd;
        const float* src = v_in + (size_t)b * kv_dim + kvh * hd;
        if (kv_is_q8) {
            int nb_h = hd / 32;
            size_t row_bytes = (size_t)n_kv_heads * nb_h * 34;
            uint8_t* dst = v_cache + (size_t)phys_pos * row_bytes + kvh * nb_h * 34;
            for (int bi = 0; bi < nb_h; ++bi) {
                float v = src[bi * 32 + lane] + (v_bias ? v_bias[kvh * hd + bi * 32 + lane] : 0.0f);
                float amax = warp_max_all(v < 0.0f ? -v : v);
                float d = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(v * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                uint8_t* blk = dst + bi * 34;
                if (lane == 0) *(uint16_t*)blk = f32_to_f16(d);
                ((int8_t*)(blk + 2))[lane] = (int8_t)q;
            }
        } else {
            uint16_t* dst = ((uint16_t*)v_cache) + (size_t)phys_pos * kv_dim + kvh * hd;
            for (int i = lane; i < hd; i += 32) {
                float v = src[i] + (v_bias ? v_bias[kvh * hd + i] : 0.0f);
                dst[i] = f32_to_f16(v);
            }
        }
    }
}

extern "C" __global__ void rms_norm_residual_add_k(
    float* __restrict__ res,
    const float* __restrict__ proj,
    const float* __restrict__ norm_w,
    int d, float eps, int b_cnt
) {
    int b = (int)blockIdx.x;
    if (b >= b_cnt) return;
    int off = b * d;
    if (!norm_w) {
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            res[off + i] += proj[off + i];
        }
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = proj[off + i];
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
        if (lane == 0) sm[0] = rsqrtf((t / (float)d) + eps);
    }
    __syncthreads();
    float sc = sm[0];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        res[off + i] += proj[off + i] * sc * norm_w[i];
    }
}

extern "C" __global__ void swiglu_dense_f32_k(
    const float* __restrict__ g_or_gu,
    const float* __restrict__ up_opt,
    float* __restrict__ h_out,
    int ff, int b_cnt
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (i >= ff || b >= b_cnt) return;
    float g, u;
    if (up_opt) {
        g = g_or_gu[(size_t)b * ff + i];
        u = up_opt[(size_t)b * ff + i];
    } else {
        g = g_or_gu[(size_t)b * 2 * ff + i];
        u = g_or_gu[(size_t)b * 2 * ff + ff + i];
    }
    h_out[(size_t)b * ff + i] = silu_f(g) * u;
}

extern "C" __global__ void swiglu_dense_q8_1_k(
    const float* __restrict__ g_or_gu,
    const float* __restrict__ up_opt,
    float* __restrict__ h_out,
    block_q8_1* __restrict__ hq_out,
    int ff, int b_cnt
) {
    int bi = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int nb_ff = ff / 32;
    if (bi >= nb_ff || b >= b_cnt) return;
    int lane = threadIdx.x;
    int i = bi * 32 + lane;
    float g, u;
    if (up_opt) {
        g = g_or_gu[(size_t)b * ff + i];
        u = up_opt[(size_t)b * ff + i];
    } else {
        g = g_or_gu[(size_t)b * 2 * ff + i];
        u = g_or_gu[(size_t)b * 2 * ff + ff + i];
    }
    float v = silu_f(g) * u;
    h_out[(size_t)b * ff + i] = v;
    float amax = warp_max_all(v < 0.0f ? -v : v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int qsum = warp_sum_i_all(q);
    int g0 = (lane & ~3);
    int q0 = FERRUM_SHFL(q, g0 + 0);
    int q1 = FERRUM_SHFL(q, g0 + 1);
    int q2 = FERRUM_SHFL(q, g0 + 2);
    int q3 = FERRUM_SHFL(q, g0 + 3);
    int qb = b * nb_ff + bi;
    if ((lane & 3) == 0) {
        hq_out[qb].qs[lane >> 2] =
            (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    }
    if (lane == 0) {
        hq_out[qb].d = d;
        hq_out[qb].s = d * (float)qsum;
    }
}

// ---- Qwen4 QSA Lightning Indexer Kernels (kpool=4, top_k=2048 -> O(1) 64K attention!) ----
extern "C" __global__ void qsa_write_raw_k(
    const float* __restrict__ k_raw,
    const int* __restrict__ page_table,
    uint16_t* __restrict__ idx_raw_pool,
    int idx_dim, int pos0, int b_cnt
) {
    int b = (int)blockIdx.y;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= b_cnt || i >= idx_dim) return;
    int pos = pos0 + b;
    int phys_pos = (page_table[pos >> 8] << 8) | (pos & 255);
    idx_raw_pool[(size_t)phys_pos * idx_dim + i] = f32_to_f16(k_raw[(size_t)b * idx_dim + i]);
}

extern "C" __global__ void qsa_pool_blocks_k(
    const float* __restrict__ k_raw_batch,
    const uint16_t* __restrict__ idx_raw_pool,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ page_table,
    uint16_t* __restrict__ idx_pool,
    int idx_dim, int rope_dim, float freq_base, float eps,
    int kpool, int pos0, int b_cnt, int blk_start, int n_complete
) {
    int bi = (int)blockIdx.x;
    if (bi >= n_complete) return;
    int blk = blk_start + bi;
    int lane = threadIdx.x;
    int first_pos = blk * kpool;
    float inv_kp = 1.0f / (float)kpool;
    __shared__ float sbuf[256];

    float ss = 0.0f;
    for (int i = lane; i < idx_dim; i += 32) {
        float acc = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            int tp = first_pos + m;
            if (tp >= pos0 && tp < pos0 + b_cnt) {
                acc += k_raw_batch[(size_t)(tp - pos0) * idx_dim + i];
            } else {
                int phys_tp = (page_table[tp >> 8] << 8) | (tp & 255);
                acc += f16_to_f32(idx_raw_pool[(size_t)phys_tp * idx_dim + i]);
            }
        }
        float avg = acc * inv_kp;
        sbuf[i] = avg;
        ss += avg * avg;
    }
    ss = warp_sum_all(ss);
    float inv = rsqrtf((ss / (float)idx_dim) + eps);
    for (int i = lane; i < idx_dim; i += 32) {
        float w = k_norm_w ? k_norm_w[i] : 1.0f;
        sbuf[i] = sbuf[i] * inv * w;
    }
    __syncwarp();
    int rdim = (rope_dim < idx_dim) ? rope_dim : idx_dim;
    int half = rdim / 2;
    for (int i = lane; i < half; i += 32) {
        float theta = (float)first_pos * powf(freq_base, -2.0f * (float)i / (float)rdim);
        float sn, cs;
        __sincosf(theta, &sn, &cs);
        float x0 = sbuf[i];
        float x1 = sbuf[i + half];
        sbuf[i]        = x0 * cs - x1 * sn;
        sbuf[i + half] = x0 * sn + x1 * cs;
    }
    __syncwarp();
    int blks_per_page = 256 / kpool;
    int phys_blk = page_table[first_pos >> 8] * blks_per_page + ((first_pos & 255) / kpool);
    uint16_t* dst = idx_pool + (size_t)phys_blk * idx_dim;
    for (int i = lane; i < idx_dim; i += 32) {
        dst[i] = f32_to_f16(sbuf[i]);
    }
}

extern "C" __global__ void qsa_q_norm_rope_k(
    float* __restrict__ q_all,
    const float* __restrict__ q_norm_w,
    int idx_heads, int idx_dim, int rope_dim, float freq_base, float eps,
    int pos0, int b_cnt
) {
    int ih = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (ih >= idx_heads || b >= b_cnt) return;
    int lane = threadIdx.x;
    int pos = pos0 + b;
    float* qh = q_all + ((size_t)b * idx_heads + ih) * idx_dim;
    __shared__ float sbuf[256];
    float ss = 0.0f;
    for (int i = lane; i < idx_dim; i += 32) {
        float v = qh[i];
        sbuf[i] = v;
        ss += v * v;
    }
    ss = warp_sum_all(ss);
    float inv = rsqrtf((ss / (float)idx_dim) + eps);
    float q_scale = rsqrtf((float)idx_dim);
    for (int i = lane; i < idx_dim; i += 32) {
        float w = q_norm_w ? q_norm_w[i] : 1.0f;
        sbuf[i] = sbuf[i] * inv * w * q_scale;
    }
    __syncwarp();
    int rdim = (rope_dim < idx_dim) ? rope_dim : idx_dim;
    int half = rdim / 2;
    for (int i = lane; i < half; i += 32) {
        float theta = (float)pos * powf(freq_base, -2.0f * (float)i / (float)rdim);
        float sn, cs;
        __sincosf(theta, &sn, &cs);
        float x0 = sbuf[i];
        float x1 = sbuf[i + half];
        sbuf[i]        = x0 * cs - x1 * sn;
        sbuf[i + half] = x0 * sn + x1 * cs;
    }
    __syncwarp();
    for (int i = lane; i < idx_dim; i += 32) {
        qh[i] = sbuf[i];
    }
}

extern "C" __global__ void qsa_score_pools_tiled_k(
    const float* __restrict__ q_all,
    const uint16_t* __restrict__ idx_pool,
    const int* __restrict__ page_table,
    float* __restrict__ scores_out,
    int idx_heads, int idx_dim, int kpool,
    int pos0, int b_cnt, int max_vis_pools, int score_stride
) {
    __shared__ float sq[8 * 512];
    int b0 = (int)blockIdx.y * 8;
    if (b0 >= b_cnt) return;
    int bn = b_cnt - b0; if (bn > 8) bn = 8;
    int q_tot = idx_heads * idx_dim;
    for (int i = threadIdx.x; i < bn * q_tot; i += 128) {
        sq[i] = q_all[(size_t)b0 * q_tot + i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = (int)blockIdx.x * 4 + wid;
    if (blk >= max_vis_pools) return;

    int first_pos = blk * kpool;
    int blks_per_page = 256 / kpool;
    int phys_blk = page_table[first_pos >> 8] * blks_per_page + ((first_pos & 255) / kpool);
    const uint16_t* kp = idx_pool + (size_t)phys_blk * idx_dim;

    float kreg[8] = {0,0,0,0,0,0,0,0};
    int per_lane = (idx_dim + 31) / 32;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int d = c * 32 + lane;
        if (c < per_lane && d < idx_dim) kreg[c] = f16_to_f32(kp[d]);
    }

    for (int t = 0; t < bn; ++t) {
        int pos_q = pos0 + b0 + t;
        int n_vis = (pos_q + 1) / kpool;
        if (blk >= n_vis) continue;
        const float* qt = sq + t * q_tot;
        float sum_relu = 0.0f;
        for (int ih = 0; ih < idx_heads; ++ih) {
            const float* qh = qt + ih * idx_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int d = c * 32 + lane;
                if (c < per_lane && d < idx_dim) dot += qh[d] * kreg[c];
            }
            dot = warp_sum(dot);
            if (lane == 0 && dot > 0.0f) sum_relu += dot;
        }
        if (lane == 0) {
            scores_out[(size_t)(b0 + t) * score_stride + blk] = sum_relu;
        }
    }
}

__device__ __forceinline__ uint32_t qsa_score_bits(float s) {
    return (s > 0.0f) ? __float_as_uint(s) : 0u;
}

extern "C" __global__ void qsa_select_topk_k(
    const float* __restrict__ scores_all,
    int* __restrict__ sel_pos_all,
    int* __restrict__ sel_len_out,
    int kpool, int idx_top_k, int pos0, int b_cnt, int score_stride, int sel_stride
) {
    int b = (int)blockIdx.x;
    if (b >= b_cnt) return;
    int tid = threadIdx.x;
    int pos_q = pos0 + b;
    int n_vis = (pos_q + 1) / kpool;
    int n_top = idx_top_k / kpool;
    if (n_vis <= n_top) {
        if (tid == 0) sel_len_out[b] = -1;
        return;
    }
    const float* scores = scores_all + (size_t)b * score_stride;
    int* out_pos = sel_pos_all + (size_t)b * sel_stride;

    __shared__ int hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_out_cnt;
    __shared__ uint8_t s_eq[256];

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = n_top;
        s_out_cnt = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - pass * 8;
        hist[tid] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t msk = s_mask;
        for (int blk = tid; blk < n_vis; blk += 256) {
            uint32_t u = qsa_score_bits(scores[blk]);
            if ((u & msk) == pref) {
                atomicAdd(&hist[(u >> shift) & 0xffu], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_rem;
            int chosen = 0;
            for (int d = 255; d >= 0; --d) {
                int c = hist[d];
                if (c >= rem) {
                    chosen = d;
                    break;
                }
                rem -= c;
            }
            s_rem = rem;
            s_prefix = pref | ((uint32_t)chosen << shift);
            s_mask = msk | (0xffu << shift);
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    for (int blk = tid; blk < n_vis; blk += 256) {
        uint32_t u = qsa_score_bits(scores[blk]);
        if (u > thresh) {
            int slot = atomicAdd(&s_out_cnt, 1);
            int base_tok = blk * kpool;
            for (int m = 0; m < kpool; ++m) {
                out_pos[slot * kpool + m] = base_tok + m;
            }
        }
    }
    __syncthreads();

    for (int base = 0; base < n_vis && s_out_cnt < n_top; base += 256) {
        int blk = base + tid;
        uint8_t eq = (blk < n_vis && qsa_score_bits(scores[blk]) == thresh) ? 1u : 0u;
        s_eq[tid] = eq;
        if (__syncthreads_or((int)eq)) {
            if (tid == 0) {
                for (int j = 0; j < 256 && s_out_cnt < n_top; ++j) {
                    if (s_eq[j]) {
                        int slot = s_out_cnt++;
                        int base_tok = (base + j) * kpool;
                        for (int m = 0; m < kpool; ++m) {
                            out_pos[slot * kpool + m] = base_tok + m;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int base_out = n_top * kpool;
        int tail_start = n_vis * kpool;
        int tail_cnt = (pos_q + 1) - tail_start;
        for (int m = 0; m < tail_cnt; ++m) {
            out_pos[base_out + m] = tail_start + m;
        }
        sel_len_out[b] = base_out + tail_cnt;
    }
}

// Shared-KV Split-K Paged + QSA Flash-Attention:
// All Q heads sharing a KV head (8 waves = 256 threads on Qwen4 8:1 GQA) cooperatively load
// and dequantize K & V ONCE into ping-pong LDS (`4 KB`, 1 barrier/token -> 8x fewer KV reads!).
extern "C" __global__ void gqa_paged_shared_decode_k(
    const float* __restrict__ q_all,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ gate_all,
    const int* __restrict__ page_table,
    const int* __restrict__ sel_pos_all,
    const int* __restrict__ sel_len_all,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_acc,
    float* __restrict__ out_direct,
    int n_heads, int n_kv_heads, int hd, int pos0, int split_k, int kv_is_q8, int sel_stride,
    int swa_win, int ring_cap, int ring_base, int non_causal_end,
    uint64_t tree_depths_packed, uint64_t tree_anc_packed
) {
    __shared__ float sk_lds[8][256];
    __shared__ float sv_lds[8][256];

    int group = n_heads / n_kv_heads;
    int g_tile = (group < 16) ? group : 16;
    int n_gtiles = (group + g_tile - 1) / g_tile;
    int kvh = (int)blockIdx.x / n_gtiles;
    int g0 = ((int)blockIdx.x % n_gtiles) * g_tile;
    int sk = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = (int)(blockDim.x >> 5);
    int h = kvh * group + g0 + wid;
    bool valid_h = (wid < g_tile) && ((g0 + wid) < group) && (h < n_heads);

    int sel_n = (sel_pos_all && sel_len_all) ? sel_len_all[b] : -1;
    bool use_sel = (sel_n >= 0);
    bool use_tree = (!use_sel && non_causal_end <= 0 && tree_anc_packed != 0ULL && b < 8);
    uint32_t amask = use_tree ? (uint32_t)((tree_anc_packed >> (b * 8)) & 0xffu) : 0u;
    int tree_anc_pos[8];
    int n_anc = 0;
    if (use_tree) {
        #pragma unroll
        for (int jb = 0; jb < 8; ++jb) {
            if ((amask >> jb) & 1u) tree_anc_pos[n_anc++] = pos0 + jb;
        }
    }
    int depth_b = use_tree ? (int)((tree_depths_packed >> (b * 8)) & 0xffu) : b;
    int end_pos = (non_causal_end > 0) ? non_causal_end : (pos0 + depth_b + 1);
    int start_t = (!use_sel && swa_win > 0 && end_pos > swa_win) ? (end_pos - swa_win) : 0;
    int n_pref = use_tree ? ((pos0 > start_t) ? (pos0 - start_t) : 0) : 0;
    int n_attend = use_sel ? sel_n : (use_tree ? (n_pref + n_anc) : (end_pos - start_t));
    const int* sel_b = use_sel ? (sel_pos_all + (size_t)b * sel_stride) : nullptr;

    int chunk = (n_attend + split_k - 1) / split_k;
    int i0 = sk * chunk;
    int i1 = i0 + chunk; if (i1 > n_attend) i1 = n_attend;

    float scale = rsqrtf((float)hd);
    int per_lane = (hd + 31) / 32;
    float qreg[8] = {0,0,0,0,0,0,0,0};
    float acc[8]  = {0,0,0,0,0,0,0,0};
    if (valid_h) {
        const float* qh = q_all + ((size_t)b * n_heads + h) * hd;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = k * 32 + lane;
            if (k < per_lane && d < hd) qreg[k] = qh[d];
        }
    }
    float m = -1e30f;
    float l = 0.0f;
    int nb_h = hd / 32;
    size_t q8_stride = (size_t)n_kv_heads * nb_h * 34;
    int kv_dim = n_kv_heads * hd;

    for (int base_idx = i0; base_idx < i1; base_idx += 8) {
        int tile_n = i1 - base_idx;
        if (tile_n > 8) tile_n = 8;
        for (int s = wid; s < tile_n; s += n_warps) {
            int idx = base_idx + s;
            int t = use_sel
                ? sel_b[idx]
                : (use_tree ? ((idx < n_pref) ? (start_t + idx) : tree_anc_pos[idx - n_pref]) : (start_t + idx));
            int phys_pos = (ring_cap > 0)
                ? (ring_base + (t % ring_cap))
                : ((page_table[t >> 8] << 8) | (t & 255));
            if (kv_is_q8) {
                const uint8_t* kp = k_cache + (size_t)phys_pos * q8_stride + kvh * nb_h * 34;
                const uint8_t* vp = v_cache + (size_t)phys_pos * q8_stride + kvh * nb_h * 34;
                for (int d = lane; d < hd; d += 32) {
                    int bi = d >> 5;
                    int j = d & 31;
                    const uint8_t* kblk = kp + bi * 34;
                    const uint8_t* vblk = vp + bi * 34;
                    sk_lds[s][d] = f16_to_f32(*(const uint16_t*)kblk) * (float)((const int8_t*)(kblk + 2))[j];
                    sv_lds[s][d] = f16_to_f32(*(const uint16_t*)vblk) * (float)((const int8_t*)(vblk + 2))[j];
                }
            } else {
                const uint16_t* kp = ((const uint16_t*)k_cache) + (size_t)phys_pos * kv_dim + kvh * hd;
                const uint16_t* vp = ((const uint16_t*)v_cache) + (size_t)phys_pos * kv_dim + kvh * hd;
                for (int d = lane; d < hd; d += 32) {
                    sk_lds[s][d] = f16_to_f32(kp[d]);
                    sv_lds[s][d] = f16_to_f32(vp[d]);
                }
            }
        }
        __syncthreads();

        if (valid_h) {
            for (int s = 0; s < tile_n; ++s) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int d = k * 32 + lane;
                    if (k < per_lane && d < hd) dot += qreg[k] * sk_lds[s][d];
                }
                float sc = warp_sum_all(dot) * scale;
                float m_new = (sc > m) ? sc : m;
                float alpha = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
                float p = __expf(sc - m_new);
                l = l * alpha + p;
                m = m_new;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int d = k * 32 + lane;
                    if (k < per_lane && d < hd) acc[k] = acc[k] * alpha + p * sv_lds[s][d];
                }
            }
        }
        __syncthreads();
    }

    if (!valid_h) return;
    if (split_k == 1) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* od = out_direct + ((size_t)b * n_heads + h) * hd;
        const float* gd = gate_all ? (gate_all + ((size_t)b * n_heads + h) * hd) : nullptr;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = k * 32 + lane;
            if (k < per_lane && d < hd) {
                float gm = gd ? sigmoid_f(gd[d]) : 1.0f;
                od[d] = acc[k] * inv_l * gm;
            }
        }
    } else {
        size_t oidx = ((size_t)b * n_heads + h) * split_k + sk;
        if (lane == 0) { part_m[oidx] = m; part_l[oidx] = l; }
        float* pa = part_acc + oidx * hd;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = k * 32 + lane;
            if (k < per_lane && d < hd) pa[d] = acc[k];
        }
    }
}

extern "C" __global__ void gqa_splitk_reduce_gate_k(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_acc,
    const float* __restrict__ gate_all,
    float* __restrict__ out,
    block_q8_1* __restrict__ out_q,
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
    int per_lane = (hd + 31) / 32;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float ls = part_l[base + s];
        if (ls <= 0.0f) continue;
        float w = __expf(part_m[base + s] - m);
        l += ls * w;
        const float* pa = part_acc + (base + s) * hd;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = k * 32 + lane;
            if (k < per_lane && d < hd) acc[k] += pa[d] * w;
        }
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* od = out + ((size_t)b * n_heads + h) * hd;
    const float* gd = gate_all ? (gate_all + ((size_t)b * n_heads + h) * hd) : nullptr;
    if (out_q != nullptr && (hd & 31) == 0 && hd <= 256) {
        int nb_h = hd >> 5;
        block_q8_1* oq_base = out_q + ((size_t)b * n_heads + h) * nb_h;
        for (int k = 0; k < nb_h && k < 8; ++k) {
            int d = k * 32 + lane;
            float gm = gd ? sigmoid_f(gd[d]) : 1.0f;
            float v = acc[k] * inv_l * gm;
            od[d] = v;
            float amax = warp_max_all(v < 0.0f ? -v : v);
            float dq = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            int qsum = warp_sum_i_all(q);
            int g0 = lane & ~3;
            int q0 = FERRUM_SHFL(q, g0 + 0), q1 = FERRUM_SHFL(q, g0 + 1), q2 = FERRUM_SHFL(q, g0 + 2), q3 = FERRUM_SHFL(q, g0 + 3);
            block_q8_1* dst = oq_base + k;
            if ((lane & 3) == 0) dst->qs[lane >> 2] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
            if (lane == 0) { dst->d = dq; dst->s = dq * (float)qsum; }
        }
        return;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int d = k * 32 + lane;
        if (k < per_lane && d < hd) {
            float gm = gd ? sigmoid_f(gd[d]) : 1.0f;
            od[d] = acc[k] * inv_l * gm;
        }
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
        float ov = FERRUM_SHFL_XOR(bv, off);
        uint32_t oi = FERRUM_SHFL_XOR(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { smv[wid] = bv; smi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        bv = (lane < 8) ? smv[lane] : -1e30f;
        bi = (lane < 8) ? smi[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = FERRUM_SHFL_XOR(bv, off);
            uint32_t oi = FERRUM_SHFL_XOR(bi, off);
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
    float* __restrict__ out_margin,
    int n_blocks, int b_cnt
) {
    int b = blockIdx.x;
    if (b >= b_cnt) return;
    int lane = threadIdx.x;
    float bv = -1e30f;
    float sv = -1e30f;
    uint32_t bi = 0;
    for (int i = lane; i < n_blocks; i += 32) {
        float v = part_v[(size_t)b * n_blocks + i];
        uint32_t idx = part_i[(size_t)b * n_blocks + i];
        if (v > bv || (v == bv && idx < bi)) {
            sv = bv;
            bv = v;
            bi = idx;
        } else if (v > sv) {
            sv = v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = FERRUM_SHFL_XOR(bv, off);
        float osv = FERRUM_SHFL_XOR(sv, off);
        uint32_t oi = FERRUM_SHFL_XOR(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            sv = (bv > osv) ? bv : osv;
            bv = ov;
            bi = oi;
        } else {
            float cand = (ov > osv) ? ov : osv;
            if (cand > sv) sv = cand;
        }
    }
    if (lane == 0) {
        out_ids[b] = bi;
        if (out_margin != nullptr) {
            out_margin[b] = bv - sv;
        }
    }
}

// ---- Two-Stage On-GPU Exact Top-K (K <= 64 -> transfers 480 B instead of 3 MB logits!) ----
struct FERRUM_ALIGN(8) topk_pair_t {
    uint32_t id;
    float val;
};

extern "C" __global__ void topk_stage1_k(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_id,
    int vocab, int chunk_sz, int n_blk, int k, int b_cnt
) {
    __shared__ float s_val[4096];
    __shared__ float wv[8];
    __shared__ int wi[8];

    int blk = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (blk >= n_blk || b >= b_cnt) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    int base = blk * chunk_sz;
    int cnt = vocab - base;
    if (cnt > chunk_sz) cnt = chunk_sz;
    if (cnt < 0) cnt = 0;

    const float* row = logits + (size_t)b * vocab;
    for (int j = tid; j < cnt; j += 256) {
        float v = row[base + j];
        s_val[j] = (v == v && v > -1e30f) ? v : -1e30f;
    }
    __syncthreads();

    float* out_v = part_val + ((size_t)b * n_blk + blk) * k;
    uint32_t* out_i = part_id + ((size_t)b * n_blk + blk) * k;

    for (int r = 0; r < k; ++r) {
        if (r >= cnt) {
            if (tid == 0) {
                out_v[r] = -3.4e38f;
                out_i[r] = 0xffffffffu;
            }
            continue;
        }
        float bv = -3.4e38f;
        int bj = -1;
        for (int j = tid; j < cnt; j += 256) {
            float v = s_val[j];
            if (v < -1e35f) continue;
            if (bj < 0 || v > bv || (v == bv && j < bj)) {
                bv = v;
                bj = j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = FERRUM_SHFL_XOR(bv, off);
            int oj = FERRUM_SHFL_XOR(bj, off);
            if (oj >= 0 && (bj < 0 || ov > bv || (ov == bv && oj < bj))) {
                bv = ov;
                bj = oj;
            }
        }
        if (lane == 0) { wv[wid] = bv; wi[wid] = bj; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? wv[lane] : -3.4e38f;
            bj = (lane < 8) ? wi[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = FERRUM_SHFL_XOR(bv, off);
                int oj = FERRUM_SHFL_XOR(bj, off);
                if (oj >= 0 && (bj < 0 || ov > bv || (ov == bv && oj < bj))) {
                    bv = ov;
                    bj = oj;
                }
            }
            if (lane == 0) {
                if (bj >= 0) {
                    out_v[r] = bv;
                    out_i[r] = (uint32_t)(base + bj);
                    s_val[bj] = -3.4e38f;
                } else {
                    out_v[r] = -3.4e38f;
                    out_i[r] = 0xffffffffu;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk_stage2_k(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_id,
    topk_pair_t* __restrict__ out_pairs,
    int total_cands, int k, int b_cnt
) {
    __shared__ float s_val[4096];
    __shared__ uint32_t s_id[4096];
    __shared__ float wv[8];
    __shared__ uint32_t wid_arr[8];
    __shared__ int wpos[8];

    int b = (int)blockIdx.x;
    if (b >= b_cnt) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float* pv = part_val + (size_t)b * total_cands;
    const uint32_t* pi = part_id + (size_t)b * total_cands;
    for (int j = tid; j < total_cands; j += 256) {
        s_val[j] = pv[j];
        s_id[j] = pi[j];
    }
    __syncthreads();

    topk_pair_t* dst = out_pairs + (size_t)b * k;
    for (int r = 0; r < k; ++r) {
        float bv = -3.4e38f;
        uint32_t bid = 0xffffffffu;
        int bj = -1;
        for (int j = tid; j < total_cands; j += 256) {
            uint32_t cid = s_id[j];
            if (cid == 0xffffffffu) continue;
            float v = s_val[j];
            if (bj < 0 || v > bv || (v == bv && cid < bid)) {
                bv = v;
                bid = cid;
                bj = j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = FERRUM_SHFL_XOR(bv, off);
            uint32_t oid = FERRUM_SHFL_XOR(bid, off);
            int oj = FERRUM_SHFL_XOR(bj, off);
            if (oj >= 0 && (bj < 0 || ov > bv || (ov == bv && oid < bid))) {
                bv = ov;
                bid = oid;
                bj = oj;
            }
        }
        if (lane == 0) { wv[wid] = bv; wid_arr[wid] = bid; wpos[wid] = bj; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? wv[lane] : -3.4e38f;
            bid = (lane < 8) ? wid_arr[lane] : 0xffffffffu;
            bj = (lane < 8) ? wpos[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = FERRUM_SHFL_XOR(bv, off);
                uint32_t oid = FERRUM_SHFL_XOR(bid, off);
                int oj = FERRUM_SHFL_XOR(bj, off);
                if (oj >= 0 && (bj < 0 || ov > bv || (ov == bv && oid < bid))) {
                    bv = ov;
                    bid = oid;
                    bj = oj;
                }
            }
            if (lane == 0) {
                dst[r].id = (bid != 0xffffffffu) ? bid : 0u;
                dst[r].val = bv;
                if (bj >= 0) {
                    s_id[bj] = 0xffffffffu;
                    s_val[bj] = -3.4e38f;
                }
            }
        }
        __syncthreads();
    }
}

// ---- Multi-GPU (TP=2 / EP=2) Kernels ----
extern "C" __global__ void vec_add_f32_k(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void moe_remap_ep_k(
    int* __restrict__ exp_ids,
    float* __restrict__ exp_w,
    int total_pairs, int exp_base, int exp_cnt
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= total_pairs) return;
    int eid = exp_ids[i] - exp_base;
    if (eid >= 0 && eid < exp_cnt) {
        exp_ids[i] = eid;
    } else {
        exp_ids[i] = -1;
        exp_w[i] = 0.0f;
    }
}

extern "C" __global__ void argmax_stage2_dual_k(
    const float* __restrict__ pv0,
    const uint32_t* __restrict__ pi0,
    const float* __restrict__ pv1,
    const uint32_t* __restrict__ pi1,
    uint32_t v0_offset,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_margin,
    int n_blocks, int b_cnt
) {
    int b = blockIdx.x;
    if (b >= b_cnt) return;
    int lane = threadIdx.x;
    float bv = -1e30f;
    float sv = -1e30f;
    uint32_t bi = 0;
    for (int i = lane; i < n_blocks; i += 32) {
        float v0 = pv0[(size_t)b * n_blocks + i];
        uint32_t i0 = pi0[(size_t)b * n_blocks + i];
        if (v0 > bv || (v0 == bv && i0 < bi)) {
            sv = bv; bv = v0; bi = i0;
        } else if (v0 > sv) {
            sv = v0;
        }
        float v1 = pv1[(size_t)b * n_blocks + i];
        uint32_t i1 = pi1[(size_t)b * n_blocks + i] + v0_offset;
        if (v1 > bv || (v1 == bv && i1 < bi)) {
            sv = bv; bv = v1; bi = i1;
        } else if (v1 > sv) {
            sv = v1;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = FERRUM_SHFL_XOR(bv, off);
        float osv = FERRUM_SHFL_XOR(sv, off);
        uint32_t oi = FERRUM_SHFL_XOR(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            sv = (bv > osv) ? bv : osv;
            bv = ov;
            bi = oi;
        } else {
            float cand = (ov > osv) ? ov : osv;
            if (cand > sv) sv = cand;
        }
    }
    if (lane == 0) {
        out_ids[b] = bi;
        if (out_margin != nullptr) out_margin[b] = bv - sv;
    }
}

extern "C" __global__ void pack_f32_to_bf16_k(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int n
) {
    if ((n & 3) == 0) {
        int i4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if ((i4 << 2) < n) {
            f32x4 v = ((const f32x4*)src)[i4];
            u32x2_a out;
            out.x = (uint32_t)f32_to_bf16_rn(v.x) | ((uint32_t)f32_to_bf16_rn(v.y) << 16);
            out.y = (uint32_t)f32_to_bf16_rn(v.z) | ((uint32_t)f32_to_bf16_rn(v.w) << 16);
            ((u32x2_a*)dst)[i4] = out;
        }
        return;
    }
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = f32_to_bf16_rn(src[i]);
}

extern "C" __global__ void add_bf16_to_f32_k(
    float* __restrict__ dst,
    const uint16_t* __restrict__ peer,
    int n
) {
    if ((n & 3) == 0) {
        int i4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if ((i4 << 2) < n) {
            f32x4 dv = ((const f32x4*)dst)[i4];
            u32x2_a pv = ((const u32x2_a*)peer)[i4];
            dv.x += bf16_to_f32((uint16_t)(pv.x & 0xffffu));
            dv.y += bf16_to_f32((uint16_t)(pv.x >> 16));
            dv.z += bf16_to_f32((uint16_t)(pv.y & 0xffffu));
            dv.w += bf16_to_f32((uint16_t)(pv.y >> 16));
            ((f32x4*)dst)[i4] = dv;
        }
        return;
    }
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] += bf16_to_f32(peer[i]);
}

// Fused non-P2P BF16 AllReduce receive + post-norm + residual add + next pre-norm + Q8_1 quantize!
// Reads `peer` over PCIe ONCE into dynamic SMEM `sv[d]` and eliminates both post-add and pre-norm launches.
extern "C" __global__ void tp_add_bf16_rms_norm_res_add_k(
    float* __restrict__ res,
    const float* __restrict__ proj,
    const uint16_t* __restrict__ peer,
    const float* __restrict__ post_norm_w,
    int d, float post_eps,
    const float* __restrict__ pre_norm_w,
    float pre_eps,
    float* __restrict__ block_in_f32_opt,
    block_q8_1* __restrict__ block_in_q_out,
    int b_cnt
) {
    int b = (int)blockIdx.x;
    if (b >= b_cnt) return;
    size_t off = (size_t)b * d;
    bool need_pre = (block_in_q_out != nullptr) || (block_in_f32_opt != nullptr);
    if (!post_norm_w && !need_pre) {
        if ((d & 3) == 0) {
            int d4 = d >> 2;
            f32x4* res4 = (f32x4*)(res + off);
            const f32x4* proj4 = (const f32x4*)(proj + off);
            const u32x2_a* peer4 = (const u32x2_a*)(peer + off);
            for (int i = (int)threadIdx.x; i < d4; i += (int)blockDim.x) {
                f32x4 r0 = res4[i], p0 = proj4[i];
                u32x2_a pr = peer4[i];
                r0.x += p0.x + bf16_to_f32((uint16_t)(pr.x & 0xffffu));
                r0.y += p0.y + bf16_to_f32((uint16_t)(pr.x >> 16));
                r0.z += p0.z + bf16_to_f32((uint16_t)(pr.y & 0xffffu));
                r0.w += p0.w + bf16_to_f32((uint16_t)(pr.y >> 16));
                res4[i] = r0;
            }
            return;
        }
        for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
            res[off + i] += proj[off + i] + bf16_to_f32(peer[off + i]);
        }
        return;
    }
    extern __shared__ float sv[];
    __shared__ float sm[16];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = blockDim.x >> 5;

    float ss = 0.0f;
    if ((d & 3) == 0) {
        int d4 = d >> 2;
        const f32x4* proj4 = (const f32x4*)(proj + off);
        const u32x2_a* peer4 = (const u32x2_a*)(peer + off);
        f32x4* sv4 = (f32x4*)sv;
        for (int i = (int)threadIdx.x; i < d4; i += (int)blockDim.x) {
            f32x4 pv = proj4[i];
            u32x2_a rv = peer4[i];
            f32x4 v;
            v.x = pv.x + bf16_to_f32((uint16_t)(rv.x & 0xffffu));
            v.y = pv.y + bf16_to_f32((uint16_t)(rv.x >> 16));
            v.z = pv.z + bf16_to_f32((uint16_t)(rv.y & 0xffffu));
            v.w = pv.w + bf16_to_f32((uint16_t)(rv.y >> 16));
            sv4[i] = v;
            if (post_norm_w) ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
            float v = proj[off + i] + bf16_to_f32(peer[off + i]);
            sv[i] = v;
            if (post_norm_w) ss += v * v;
        }
    }
    float sc_post = 1.0f;
    if (post_norm_w) {
        ss = warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = (lane < nw) ? sm[lane] : 0.0f;
            t = warp_sum_all(t);
            if (lane == 0) sm[0] = rsqrtf((t / (float)d) + post_eps);
        }
        __syncthreads();
        sc_post = sm[0];
    }

    float ss2 = 0.0f;
    if ((d & 3) == 0) {
        int d4 = d >> 2;
        f32x4* res4 = (f32x4*)(res + off);
        f32x4* sv4 = (f32x4*)sv;
        const f32x4* pnw4 = (const f32x4*)post_norm_w;
        for (int i = (int)threadIdx.x; i < d4; i += (int)blockDim.x) {
            f32x4 r0 = res4[i], s0 = sv4[i];
            if (pnw4) {
                f32x4 w = pnw4[i];
                s0.x *= sc_post * w.x;
                s0.y *= sc_post * w.y;
                s0.z *= sc_post * w.z;
                s0.w *= sc_post * w.w;
            }
            r0.x += s0.x; r0.y += s0.y; r0.z += s0.z; r0.w += s0.w;
            res4[i] = r0;
            if (need_pre) {
                sv4[i] = r0;
                ss2 += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
            }
        }
    } else {
        for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
            float add_v = post_norm_w ? (sv[i] * sc_post * post_norm_w[i]) : sv[i];
            float r_v = res[off + i] + add_v;
            res[off + i] = r_v;
            if (need_pre) {
                sv[i] = r_v;
                ss2 += r_v * r_v;
            }
        }
    }
    if (!need_pre) return;

    ss2 = warp_sum(ss2);
    if (lane == 0) sm[wid] = ss2;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nw) ? sm[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) sm[0] = rsqrtf((t / (float)d) + pre_eps);
    }
    __syncthreads();
    float sc2 = sm[0];
    if (block_in_q_out != nullptr && (d & 31) == 0) {
        int nb = d >> 5;
        for (int bi = wid; bi < nb; bi += nw) {
            int idx = bi * 32 + lane;
            float xn = sv[idx] * sc2 * (pre_norm_w ? pre_norm_w[idx] : 1.0f);
            if (block_in_f32_opt != nullptr) block_in_f32_opt[off + idx] = xn;
            float amax = warp_max_all(xn < 0.0f ? -xn : xn);
            float dq = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(xn * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            int qsum = warp_sum_i_all(q);
            int g0 = lane & ~3;
            int q0 = FERRUM_SHFL(q, g0 + 0), q1 = FERRUM_SHFL(q, g0 + 1), q2 = FERRUM_SHFL(q, g0 + 2), q3 = FERRUM_SHFL(q, g0 + 3);
            block_q8_1* dst = block_in_q_out + (size_t)b * nb + bi;
            if ((lane & 3) == 0) dst->qs[lane >> 2] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
            if (lane == 0) { dst->d = dq; dst->s = dq * (float)qsum; }
        }
    } else if (block_in_f32_opt != nullptr) {
        for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
            block_in_f32_opt[off + i] = sv[i] * sc2 * (pre_norm_w ? pre_norm_w[i] : 1.0f);
        }
    }
}

// 36 B per 32 floats (1.125 B/elem vs 2.0 B BF16 -> 43.75% smaller non-P2P PCIe AllReduce payload!).
struct FERRUM_ALIGN(4) q8_ar_blk {
    float d;
    int qs[8];
};

extern "C" __global__ void pack_f32_to_q8_ar_k(
    const float* __restrict__ src,
    q8_ar_blk* __restrict__ dst,
    int total_blocks
) {
    int bi = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (bi >= total_blocks) return;
    int lane = threadIdx.x & 31;
    float v = src[(size_t)bi * 32 + lane];
    float amax = warp_max_all(v < 0.0f ? -v : v);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int g0 = lane & ~3;
    int q0 = FERRUM_SHFL(q, g0 + 0);
    int q1 = FERRUM_SHFL(q, g0 + 1);
    int q2 = FERRUM_SHFL(q, g0 + 2);
    int q3 = FERRUM_SHFL(q, g0 + 3);
    if ((lane & 3) == 0) {
        dst[bi].qs[lane >> 2] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
    }
    if (lane == 0) dst[bi].d = d;
}

extern "C" __global__ void add_q8_ar_to_f32_k(
    float* __restrict__ dst,
    const q8_ar_blk* __restrict__ peer,
    int total_blocks
) {
    int bi = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (bi >= total_blocks) return;
    int lane = threadIdx.x & 31;
    float d = peer[bi].d;
    int word = peer[bi].qs[lane >> 2];
    int q = (int)(int8_t)((word >> ((lane & 3) * 8)) & 0xff);
    dst[(size_t)bi * 32 + lane] += d * (float)q;
}

extern "C" __global__ void copy_strided_f32_k(
    const float* __restrict__ src,
    int src_stride, int src_off,
    float* __restrict__ dst,
    int dst_stride, int dst_off,
    int cols, int b_cnt
) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (c < cols && b < b_cnt) {
        dst[(size_t)b * dst_stride + dst_off + c] = src[(size_t)b * src_stride + src_off + c];
    }
}

// Hyper-Connection `hc_mean` reduction for `qwen4exp` DFlash2 target layer taps:
// collapses `[b, hc, d]` -> `[b, d]` by averaging across the `hc` residual streams.
extern "C" __global__ void copy_hc_mean_f32_k(
    const float* __restrict__ src_hc,
    float* __restrict__ dst,
    int dst_stride, int dst_off,
    int d, int hc, int src_off, int cols, int b_cnt
) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (c < cols && b < b_cnt) {
        int col = src_off + c;
        const float* row = src_hc + (size_t)b * hc * d;
        float acc = 0.0f;
        for (int h = 0; h < hc; ++h) acc += row[(size_t)h * d + col];
        dst[(size_t)b * dst_stride + dst_off + c] = acc * (1.0f / (float)hc);
    }
}

// DFlash2 dynamic grouped depthwise conv (kernel_size=2, side=0 pre / side=1 post).
// Optionally quantizes `out` directly into `block_q8_1` (`out_q != nullptr`, `d % 32 == 0`).
extern "C" __global__ void dflash2_conv_k(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    float* __restrict__ out,
    block_q8_1* __restrict__ out_q,
    int d, int group_size, int b_cnt, int side
) {
    int bi = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int nb_d = d / 32;
    if (bi >= nb_d || t >= b_cnt) return;
    int lane = threadIdx.x;
    int c = bi * 32 + lane;
    int g = c / group_size;
    int n_groups = d / group_size;
    int dyn_off = ((t * 2 + side) * 2) * n_groups + g;
    int base_off = (side * 2) * d + c;
    float w0 = dynamic[dyn_off] + base[base_off];
    float w1 = dynamic[dyn_off + n_groups] + base[base_off + d];
    float h0 = hidden[(size_t)t * d + c];
    float h1 = (t > 0) ? hidden[(size_t)(t - 1) * d + c] : 0.0f;
    float v = w0 * h0 + w1 * h1;
    out[(size_t)t * d + c] = v;
    if (out_q != nullptr) {
        float amax = warp_max_all(v < 0.0f ? -v : v);
        float dq = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = warp_sum_i_all(q);
        int g0 = (lane & ~3);
        int q0 = FERRUM_SHFL(q, g0 + 0);
        int q1 = FERRUM_SHFL(q, g0 + 1);
        int q2 = FERRUM_SHFL(q, g0 + 2);
        int q3 = FERRUM_SHFL(q, g0 + 3);
        int qb = t * nb_d + bi;
        if ((lane & 3) == 0) {
            out_q[qb].qs[lane >> 2] =
                (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
        }
        if (lane == 0) {
            out_q[qb].d = dq;
            out_q[qb].s = dq * (float)qsum;
        }
    }
}

// GPU-resident DFlash2 block input initializer: reads anchor token from mapped host (`26 KB`)
// and repeated mask embeddings directly from VRAM (`mask_emb_dev`), optionally fused with RMSNorm.
extern "C" __global__ void dflash_init_block_input_k(
    float* __restrict__ inp_l,
    const float* __restrict__ cur_emb_mapped,
    const float* __restrict__ mask_emb_dev,
    const float* __restrict__ tok_norm_w,
    int d, float eps, int b_cnt
) {
    int b = (int)blockIdx.x;
    if (b >= b_cnt) return;
    const float* src = (b == 0) ? cur_emb_mapped : mask_emb_dev;
    float* dst = inp_l + (size_t)b * d;
    if (!tok_norm_w) {
        for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) dst[i] = src[i];
        return;
    }
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
        float v = src[i];
        ss += v * v;
    }
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = blockDim.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nw) ? sm[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) sm[0] = rsqrtf((t / (float)d) + eps);
    }
    __syncthreads();
    float sc = sm[0];
    for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) {
        dst[i] = src[i] * sc * tok_norm_w[i];
    }
}

struct FERRUM_ALIGN(8) LayerKvDesc {
    uint8_t* k_pool;
    uint8_t* v_pool;
    int ring_cap;
    int kv_row_bytes;
};

// 1-launch multi-layer KV cache & DFlash2 tap compaction after non-contiguous tree acceptance.
// Grid: `(n_layers + 1, 1, 1)`, block: `128`. `src_map_packed` byte `m` holds source batch index `bm` (`m = 1..n_compact-1`).
extern "C" __global__ void compact_tree_kv_taps_k(
    const LayerKvDesc* __restrict__ layers,
    const int* __restrict__ page_table,
    float* __restrict__ feat_dev,
    int n_layers, int feat_cols, int slot_id, int pos0,
    int n_compact, uint64_t src_map_packed
) {
    int li = (int)blockIdx.x;
    if (li == n_layers) {
        if (!feat_dev || feat_cols <= 0) return;
        for (int m = 1; m < n_compact; ++m) {
            int bm = (int)((src_map_packed >> (m * 8)) & 0xffu);
            if (bm == m) continue;
            float* dst = feat_dev + (size_t)m * feat_cols;
            const float* src = feat_dev + (size_t)bm * feat_cols;
            for (int c = (int)threadIdx.x; c < feat_cols; c += (int)blockDim.x) dst[c] = src[c];
        }
        return;
    }
    if (li > n_layers) return;
    LayerKvDesc ld = layers[li];
    if (!ld.k_pool || !ld.v_pool || ld.kv_row_bytes <= 0) return;
    for (int m = 1; m < n_compact; ++m) {
        int bm = (int)((src_map_packed >> (m * 8)) & 0xffu);
        if (bm == m) continue;
        int src_p = pos0 + bm;
        int dst_p = pos0 + m;
        int phys_s = (ld.ring_cap > 0)
            ? (slot_id * ld.ring_cap + (src_p % ld.ring_cap))
            : ((page_table[src_p >> 8] << 8) | (src_p & 255));
        int phys_d = (ld.ring_cap > 0)
            ? (slot_id * ld.ring_cap + (dst_p % ld.ring_cap))
            : ((page_table[dst_p >> 8] << 8) | (dst_p & 255));
        size_t off_s = (size_t)phys_s * ld.kv_row_bytes;
        size_t off_d = (size_t)phys_d * ld.kv_row_bytes;
        for (int i = (int)threadIdx.x; i < ld.kv_row_bytes; i += (int)blockDim.x) {
            ld.k_pool[off_d + i] = ld.k_pool[off_s + i];
            ld.v_pool[off_d + i] = ld.v_pool[off_s + i];
        }
    }
}
"#;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct LayerKvDesc {
    k_pool: *mut core::ffi::c_void,
    v_pool: *mut core::ffi::c_void,
    ring_cap: i32,
    kv_row_bytes: i32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Default)]
struct TopKPair {
    id: u32,
    val: f32,
}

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

struct SharedLayerPool {
    k_pool_ptr: *mut core::ffi::c_void,
    v_pool_ptr: *mut core::ffi::c_void,
    idx_pool_ptr: *mut core::ffi::c_void,
    idx_raw_host: *mut core::ffi::c_void,
    idx_raw_dev: *mut core::ffi::c_void,
    qsa_kpool: usize,
    swa_win: usize,
    ring_cap: usize,
}

unsafe impl Send for SharedLayerPool {}
unsafe impl Sync for SharedLayerPool {}

struct LayerKvGpu {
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
    h_trunk_ptr: *mut core::ffi::c_void,  // [n_embd * hc] latest trunk residual for MTP
    h_verify_ptr: *mut core::ffi::c_void, // [MAX_LOGIT_B * n_embd * hc] per-slot MTP verify backup (prevents multi-slot clobber!)
    pt_host: *mut core::ffi::c_void,      // [max_pages_per_slot] i32 pinned host staging
    pt_dev: *mut core::ffi::c_void,       // [max_pages_per_slot] i32 in VRAM
}

unsafe impl Send for GpuSlot {}
unsafe impl Sync for GpuSlot {}

pub struct PageAllocState {
    pub total_pages: usize,
    pub max_pages_per_slot: usize,
    pub free_pages: Vec<i32>,
    pub slot_pages: Vec<Vec<i32>>,
    pub slot_busy: Vec<bool>,
    pub slot_last_used: Vec<u64>,
    pub slot_pt_dirty: Vec<bool>,
    pub slot_evicted_cap: Vec<Option<usize>>,
    pub clock: u64,
}

impl PageAllocState {
    pub fn new(n_slots: usize, total_pages: usize, max_pages_per_slot: usize) -> Self {
        Self {
            total_pages,
            max_pages_per_slot,
            free_pages: (0..total_pages as i32).rev().collect(),
            slot_pages: vec![Vec::with_capacity(max_pages_per_slot); n_slots],
            slot_busy: vec![false; n_slots],
            slot_last_used: vec![0; n_slots],
            slot_pt_dirty: vec![true; n_slots],
            slot_evicted_cap: vec![None; n_slots],
            clock: 0,
        }
    }

    pub fn take_evicted_caps(&mut self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (sid, cap_opt) in self.slot_evicted_cap.iter_mut().enumerate() {
            if let Some(cap) = cap_opt.take() {
                out.push((sid, cap));
            }
        }
        out
    }

    pub fn on_slot_acquired(&mut self, sid: usize, reuse_tokens: usize) {
        if sid >= self.slot_pages.len() {
            return;
        }
        self.clock += 1;
        self.slot_last_used[sid] = self.clock;
        self.slot_busy[sid] = true;
        self.slot_evicted_cap[sid] = None;
        let keep_pages = (reuse_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        while self.slot_pages[sid].len() > keep_pages {
            if let Some(p) = self.slot_pages[sid].pop() {
                self.free_pages.push(p);
                self.slot_pt_dirty[sid] = true;
            }
        }
    }

    pub fn on_slot_released(&mut self, sid: usize) {
        if sid >= self.slot_pages.len() {
            return;
        }
        self.clock += 1;
        self.slot_last_used[sid] = self.clock;
        self.slot_busy[sid] = false;
    }

    pub fn release_all_slot_pages(&mut self, sid: usize) {
        if sid >= self.slot_pages.len() {
            return;
        }
        while let Some(p) = self.slot_pages[sid].pop() {
            self.free_pages.push(p);
            self.slot_pt_dirty[sid] = true;
        }
    }

    pub fn ensure_pages(&mut self, sid: usize, needed_tokens: usize) -> Result<bool, String> {
        if sid >= self.slot_pages.len() {
            return Err(format!("invalid slot_id {}", sid));
        }
        self.clock += 1;
        self.slot_last_used[sid] = self.clock;
        let need_pages = (needed_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        if need_pages > self.max_pages_per_slot {
            return Err(format!(
                "slot {} requested {} pages > max_pages_per_slot {}",
                sid, need_pages, self.max_pages_per_slot
            ));
        }
        while self.slot_pages[sid].len() < need_pages {
            let phys = if let Some(p) = self.free_pages.pop() {
                p
            } else {
                let victim = (0..self.slot_pages.len())
                    .filter(|&v| v != sid && !self.slot_busy[v] && !self.slot_pages[v].is_empty())
                    .min_by_key(|&v| self.slot_last_used[v]);
                if let Some(v) = victim {
                    let p = self.slot_pages[v].pop().unwrap();
                    self.slot_pt_dirty[v] = true;
                    let new_cap = self.slot_pages[v].len() * KV_PAGE_SIZE;
                    self.slot_evicted_cap[v] = Some(
                        self.slot_evicted_cap[v].map_or(new_cap, |old| old.min(new_cap)),
                    );
                    p
                } else {
                    return Err(format!(
                        "unified KV pool exhausted: slot {} needs {} pages ({} total pages in pool)",
                        sid, need_pages, self.total_pages
                    ));
                }
            };
            self.slot_pages[sid].push(phys);
            self.slot_pt_dirty[sid] = true;
        }
        Ok(std::mem::replace(&mut self.slot_pt_dirty[sid], false))
    }
}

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
    gemm_q4_k_b1_lds: *mut core::ffi::c_void,
    gemm_q4_k_row1: *mut core::ffi::c_void,
    gemm_q4_k_mmq_b4: *mut core::ffi::c_void,
    gemm_q4_k_b8: *mut core::ffi::c_void,
    gemm_q4_k_b16: *mut core::ffi::c_void,
    gemm_q4_k_b4_m16: *mut core::ffi::c_void,
    gemm_q4_k_b8_m16: *mut core::ffi::c_void,
    gemm_q4_k_b16_m16: *mut core::ffi::c_void,
    qkvg_q4_k_b1_lds: *mut core::ffi::c_void,
    qkvg_q4_k_b4: *mut core::ffi::c_void,
    qkvg_q4_k_b8: *mut core::ffi::c_void,
    qkvg_q4_k_b16: *mut core::ffi::c_void,
    ffn_gu_swiglu_q4_k_b1_lds: *mut core::ffi::c_void,
    ffn_gu_swiglu_q4_k_b8: *mut core::ffi::c_void,
    logit_scale_softcap: *mut core::ffi::c_void,
    gemm_q5_k: *mut core::ffi::c_void,
    gemm_q5_k_b8: *mut core::ffi::c_void,
    gemm_q6_k: *mut core::ffi::c_void,
    gemm_q6_k_b8: *mut core::ffi::c_void,
    lm_head_q6_k_lds: *mut core::ffi::c_void,
    gemm_q8_0: *mut core::ffi::c_void,
    gemm_q8_0_row1: *mut core::ffi::c_void,
    gemm_q8_0_b8: *mut core::ffi::c_void,
    gemm_bf16: *mut core::ffi::c_void,
    gemm_bf16_b16: *mut core::ffi::c_void,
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
    shexp_gu_swiglu_q8_0: *mut core::ffi::c_void,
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
    qkv_prep_std_kv: *mut core::ffi::c_void,
    rms_norm_residual_add: *mut core::ffi::c_void,
    swiglu_dense_f32: *mut core::ffi::c_void,
    swiglu_dense_q8_1: *mut core::ffi::c_void,
    qsa_write_raw: *mut core::ffi::c_void,
    qsa_pool_blocks: *mut core::ffi::c_void,
    qsa_q_norm_rope: *mut core::ffi::c_void,
    qsa_score_pools: *mut core::ffi::c_void,
    qsa_select_topk: *mut core::ffi::c_void,
    gqa_paged_shared_decode: *mut core::ffi::c_void,
    gqa_splitk_reduce: *mut core::ffi::c_void,
    mtp_concat_eh: *mut core::ffi::c_void,
    argmax_stage1: *mut core::ffi::c_void,
    argmax_stage2: *mut core::ffi::c_void,
    argmax_stage2_dual: *mut core::ffi::c_void,
    topk_stage1: *mut core::ffi::c_void,
    topk_stage2: *mut core::ffi::c_void,
    vec_add_f32: *mut core::ffi::c_void,
    moe_remap_ep: *mut core::ffi::c_void,
    pack_f32_to_bf16: *mut core::ffi::c_void,
    add_bf16_to_f32: *mut core::ffi::c_void,
    tp_add_bf16_rms_norm_res_add: *mut core::ffi::c_void,
    pack_f32_to_q8_ar: *mut core::ffi::c_void,
    add_q8_ar_to_f32: *mut core::ffi::c_void,
    copy_strided_f32: *mut core::ffi::c_void,
    copy_hc_mean_f32: *mut core::ffi::c_void,
    dflash2_conv: *mut core::ffi::c_void,
    dflash_init_block_input: *mut core::ffi::c_void,
    compact_tree_kv_taps: *mut core::ffi::c_void,
}

#[derive(Clone, Copy)]
struct DFlashTapEntry {
    layer_idx: usize,
    src_off: usize,
    dst_off: usize,
    cols: usize,
}

#[derive(Clone)]
struct DFlashTapBuf {
    dst_dev: *mut core::ffi::c_void,
    dst_stride: usize,
    entries: Vec<DFlashTapEntry>,
}

unsafe impl Send for DFlashTapBuf {}
unsafe impl Sync for DFlashTapBuf {}

unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

struct ScratchBufs {
    emb: *mut core::ffi::c_void,
    emb_host: *mut core::ffi::c_void,
    emb_slot_bytes: usize,
    ple_emb_host: *mut core::ffi::c_void,
    ple_emb_mapped_dev: *mut core::ffi::c_void,
    ple_slot_bytes: usize,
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
    // Full Attn + QSA Lightning Indexer
    fa_qg: *mut core::ffi::c_void,
    fa_q: *mut core::ffi::c_void,
    fa_gate: *mut core::ffi::c_void,
    fa_k: *mut core::ffi::c_void,
    fa_v: *mut core::ffi::c_void,
    fa_out: *mut core::ffi::c_void,
    fa_out_q: *mut core::ffi::c_void,
    qsa_sel_pos: *mut core::ffi::c_void,
    qsa_sel_len: *mut core::ffi::c_void,
    qsa_k_raw: *mut core::ffi::c_void,
    qsa_q: *mut core::ffi::c_void,
    qsa_scores: *mut core::ffi::c_void,
    qsa_score_stride: usize,
    qsa_sel_stride: usize,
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
    // Logits, argmax & on-GPU Top-K
    logits: *mut core::ffi::c_void,
    logits_host: *mut core::ffi::c_void,
    argmax_pv: *mut core::ffi::c_void,
    argmax_pi: *mut core::ffi::c_void,
    argmax_out_host: *mut core::ffi::c_void,
    argmax_out_dev: *mut core::ffi::c_void,
    topk_pv: *mut core::ffi::c_void,
    topk_pi: *mut core::ffi::c_void,
    topk_out_host: *mut core::ffi::c_void,
    topk_out_dev: *mut core::ffi::c_void,
    draft_tok_dev: *mut core::ffi::c_void,
    draft_out_host: *mut core::ffi::c_void,
    draft_out_dev: *mut core::ffi::c_void,
}

unsafe impl Send for ScratchBufs {}
unsafe impl Sync for ScratchBufs {}

#[derive(Clone, Copy, Debug)]
enum ShardSpec {
    Full,
    TpRank {
        rank: usize,
        n_heads_local: usize,
        n_kv_local: usize,
        kv_replicated: bool,
        nk_local: usize,
        nv_local: usize,
        moe_ep: bool,
        ep_base: usize,
        ep_count: usize,
        shared_enabled: bool,
        shared_split: bool,
        vocab_offset: usize,
        vocab_local: usize,
    },
    PpStage {
        layer_start: usize,
        layer_end: usize,
        has_mtp: bool,
        has_head: bool,
    },
}

pub struct GpuStreamPlan {
    module: *mut core::ffi::c_void,
    k: Kernels,
    weights: HashMap<String, GpuWeight>,
    owned_bufs: Vec<StreamWeightBuf>,
    shared_layers: Vec<SharedLayerPool>,
    slots: Vec<GpuSlot>,
    page_alloc: Mutex<PageAllocState>,
    snap_bufs: [*mut core::ffi::c_void; 2],
    snap_ring_buf: Mutex<(*mut core::ffi::c_void, usize)>,
    snap_prefill_host: *mut core::ffi::c_void,
    prefill_snap: Mutex<Option<(usize, usize)>>,
    snap_total_bytes: usize,
    sc: ScratchBufs,
    ev_a: Option<*mut core::ffi::c_void>,
    ev_b: Option<*mut core::ffi::c_void>,
    ev_in_done: [*mut core::ffi::c_void; IN_RING_SLOTS],
    in_ring_seq: AtomicUsize,
    kv_is_q8: bool,
    slot_ctx: usize,
    hc_dim: usize,
    mtp_p_min: f32,
    mtp_d2_margin: f32,
    local_cfg: ModelConfig,
    layer_start: usize,
    layer_end: usize,
    ep_exp_base: Option<usize>,
    ep_exp_count: usize,
    shared_exp_enabled: bool,
    decode_waiters: AtomicUsize,
    dflash_taps: Mutex<Option<DFlashTapBuf>>,
    layer_kv_descs_dev: *mut core::ffi::c_void,
    std_needs_f32_block_in: bool,
    pub vram_used_bytes: u64,
    pub mapped_used_bytes: u64,
    prof: Mutex<StageProfiler>,
    mu: Mutex<()>,
}

pub struct DecodeStepGuard<'a> {
    plan: &'a GpuStreamPlan,
    _guard: MutexGuard<'a, ()>,
}

pub struct PrefillChunkGuard<'a> {
    plan: &'a GpuStreamPlan,
    _guard: MutexGuard<'a, ()>,
}

#[inline]
fn choose_gqa_split_k(eff_attend: usize, base_ctas: usize, max_sk: usize) -> usize {
    if max_sk <= 1 || eff_attend < 32 {
        return 1;
    }
    let by_len = ((eff_attend + 15) / 16).min(max_sk);
    let need_occ = ((64 + base_ctas.max(1) - 1) / base_ctas.max(1)).min(by_len);
    let base_sk = if eff_attend >= 512 {
        16.min(max_sk)
    } else if eff_attend >= 256 {
        8.min(max_sk)
    } else {
        1
    };
    need_occ.max(base_sk).max(1)
}

unsafe impl Send for GpuStreamPlan {}
unsafe impl Sync for GpuStreamPlan {}

impl GpuStreamPlan {
    #[allow(clippy::too_many_arguments)]
    pub fn try_build(
        rocm: &dyn StreamGpuDevice,
        gguf: &GgufModelFile,
        cfg: &ModelConfig,
        n_slots: usize,
        slot_ctx: usize,
        total_ctx: usize,
        unified_kv: bool,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
        n_cpu_moe: usize,
    ) -> Result<Self, String> {
        Self::try_build_sharded(
            rocm, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
            vram_reserve_mb, n_cpu_moe, ShardSpec::Full,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_build_sharded(
        rocm: &dyn StreamGpuDevice,
        gguf: &GgufModelFile,
        full_cfg: &ModelConfig,
        n_slots: usize,
        slot_ctx: usize,
        total_ctx: usize,
        unified_kv: bool,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
        n_cpu_moe: usize,
        shard: ShardSpec,
    ) -> Result<Self, String> {
        rocm.set_device_active();
        if !full_cfg.arch.is_qwen4() && !full_cfg.arch.is_muse_glimmer() {
            return Err("unsupported stream arch".to_string());
        }
        if full_cfg.head_dim > 256 {
            return Err("head_dim > 256".to_string());
        }
        let mut lcfg_owned = full_cfg.clone();
        let (layer_start, layer_end, has_mtp, ep_exp_base, ep_exp_count, shared_exp_enabled) = match shard {
            ShardSpec::Full => (0, full_cfg.n_layers, full_cfg.n_nextn_layers > 0, None, full_cfg.n_experts, true),
            ShardSpec::TpRank {
                n_heads_local, n_kv_local, nk_local, nv_local,
                moe_ep, ep_base, ep_count, shared_enabled, vocab_local, ..
            } => {
                lcfg_owned.n_heads = n_heads_local;
                lcfg_owned.n_kv_heads = n_kv_local;
                lcfg_owned.ssm_group_count = nk_local;
                lcfg_owned.ssm_time_step_rank = nv_local;
                lcfg_owned.ssm_inner_size = nv_local * full_cfg.ssm_state_size;
                lcfg_owned.vocab_size = vocab_local;
                if full_cfg.n_ff >= 2 && full_cfg.n_ff % 2 == 0 {
                    lcfg_owned.n_ff = full_cfg.n_ff / 2;
                }
                let ep_b = if moe_ep { Some(ep_base) } else { None };
                (0, full_cfg.n_layers, full_cfg.n_nextn_layers > 0, ep_b, ep_count, shared_enabled)
            }
            ShardSpec::PpStage { layer_start, layer_end, has_mtp, .. } => {
                (layer_start, layer_end, has_mtp && full_cfg.n_nextn_layers > 0, None, full_cfg.n_experts, true)
            }
        };
        let cfg = &lcfg_owned;
        let module = rocm.compile_module_from_src(GPU_STREAM_SRC, "ferrum_gpu_stream")?;
        let get_k = |nm: &str| rocm.module_get_fn(module, nm);
        let k = Kernels {
            quantize_q8_1: get_k("quantize_q8_1")?,
            embed_tok_q5_k: get_k("embed_tok_q5_k")?,
            embed_tok_f32: get_k("embed_tok_f32")?,
            gemm_iq4_xs: get_k("q4_gemm_iq4_xs")?,
            gemm_iq4_xs_b8: get_k("q4_gemm_iq4_xs_b8")?,
            gemm_q4_k: get_k("q4_gemm_q4_k")?,
            gemm_q4_k_b1_lds: get_k("q4_gemm_q4_k_b1_lds")?,
            gemm_q4_k_row1: get_k("q4_gemm_q4_k_row1")?,
            gemm_q4_k_mmq_b4: get_k("q4_gemm_q4_k_mmq_b4")?,
            gemm_q4_k_b8: get_k("q4_gemm_q4_k_b8")?,
            gemm_q4_k_b16: get_k("q4_gemm_q4_k_b16")?,
            gemm_q4_k_b4_m16: get_k("q4_gemm_q4_k_b4_m16")?,
            gemm_q4_k_b8_m16: get_k("q4_gemm_q4_k_b8_m16")?,
            gemm_q4_k_b16_m16: get_k("q4_gemm_q4_k_b16_m16")?,
            qkvg_q4_k_b1_lds: get_k("q4_qkvg_q4_k_b1_lds")?,
            qkvg_q4_k_b4: get_k("q4_qkvg_q4_k_b4")?,
            qkvg_q4_k_b8: get_k("q4_qkvg_q4_k_b8")?,
            qkvg_q4_k_b16: get_k("q4_qkvg_q4_k_b16")?,
            ffn_gu_swiglu_q4_k_b1_lds: get_k("q4_ffn_gate_up_swiglu_q4_k_b1_lds")?,
            ffn_gu_swiglu_q4_k_b8: get_k("q4_ffn_gate_up_swiglu_q4_k_b8")?,
            logit_scale_softcap: get_k("logit_scale_softcap_k")?,
            gemm_q5_k: get_k("q4_gemm_q5_k")?,
            gemm_q5_k_b8: get_k("q4_gemm_q5_k_b8")?,
            gemm_q6_k: get_k("q4_gemm_q6_k")?,
            gemm_q6_k_b8: get_k("q4_gemm_q6_k_b8")?,
            lm_head_q6_k_lds: get_k("q4_lm_head_q6_k_lds")?,
            gemm_q8_0: get_k("q4_gemm_q8_0")?,
            gemm_q8_0_row1: get_k("q4_gemm_q8_0_row1")?,
            gemm_q8_0_b8: get_k("q4_gemm_q8_0_b8")?,
            gemm_bf16: get_k("q4_gemm_bf16")?,
            gemm_bf16_b16: get_k("q4_gemm_bf16_b16")?,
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
            shexp_gu_swiglu_q8_0: get_k("moe_shexp_gu_swiglu_q8_0")?,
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
            qkv_prep_std_kv: get_k("qkv_prep_std_kv_k")?,
            rms_norm_residual_add: get_k("rms_norm_residual_add_k")?,
            swiglu_dense_f32: get_k("swiglu_dense_f32_k")?,
            swiglu_dense_q8_1: get_k("swiglu_dense_q8_1_k")?,
            qsa_write_raw: get_k("qsa_write_raw_k")?,
            qsa_pool_blocks: get_k("qsa_pool_blocks_k")?,
            qsa_q_norm_rope: get_k("qsa_q_norm_rope_k")?,
            qsa_score_pools: get_k("qsa_score_pools_tiled_k")?,
            qsa_select_topk: get_k("qsa_select_topk_k")?,
            gqa_paged_shared_decode: get_k("gqa_paged_shared_decode_k")?,
            gqa_splitk_reduce: get_k("gqa_splitk_reduce_gate_k")?,
            mtp_concat_eh: get_k("mtp_concat_eh_k")?,
            argmax_stage1: get_k("argmax_stage1_k")?,
            argmax_stage2: get_k("argmax_stage2_k")?,
            argmax_stage2_dual: get_k("argmax_stage2_dual_k")?,
            topk_stage1: get_k("topk_stage1_k")?,
            topk_stage2: get_k("topk_stage2_k")?,
            vec_add_f32: get_k("vec_add_f32_k")?,
            moe_remap_ep: get_k("moe_remap_ep_k")?,
            pack_f32_to_bf16: get_k("pack_f32_to_bf16_k")?,
            add_bf16_to_f32: get_k("add_bf16_to_f32_k")?,
            tp_add_bf16_rms_norm_res_add: get_k("tp_add_bf16_rms_norm_res_add_k")?,
            pack_f32_to_q8_ar: get_k("pack_f32_to_q8_ar_k")?,
            add_q8_ar_to_f32: get_k("add_q8_ar_to_f32_k")?,
            copy_strided_f32: get_k("copy_strided_f32_k")?,
            copy_hc_mean_f32: get_k("copy_hc_mean_f32_k")?,
            dflash2_conv: get_k("dflash2_conv_k")?,
            dflash_init_block_input: get_k("dflash_init_block_input_k")?,
            compact_tree_kv_taps: get_k("compact_tree_kv_taps_k")?,
        };

        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;
        let kv_is_q8 = ctk == KvQuant::Q8_0
            && ctv == KvQuant::Q8_0
            && cfg.head_dim >= 32
            && cfg.head_dim % 32 == 0;
        let kv_dim = cfg.kv_dim();
        let kv_row_bytes = if kv_is_q8 {
            cfg.n_kv_heads * (cfg.head_dim / 32) * 34
        } else {
            kv_dim * 2
        };

        // 1. Allocate ONE unified paged KV + QSA pool across all slots (`-kvu` reclaims ~792 MiB VRAM!),
        //    per-slot recurrent states, and ONE shared rollback snapshot pair!
        let ns = n_slots.max(1);
        let max_pages_per_slot = ((slot_ctx + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE).max(1);
        let pool_tokens = if unified_kv {
            total_ctx.max(slot_ctx)
        } else {
            max_pages_per_slot * KV_PAGE_SIZE * ns
        };
        let total_pages = ((pool_tokens + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE).max(1);
        let pool_cap_tokens = total_pages * KV_PAGE_SIZE;

        let total_layers = cfg.n_layers + cfg.n_nextn_layers;
        let mut shared_layers = Vec::with_capacity(total_layers);
        let mut state_bytes_total = 0u64;
        let mut mapped_state_bytes = 0u64;
        let idx_dim = cfg.idx_key_length.max(16);

        for l in 0..total_layers {
            let owned_layer = (l >= layer_start && l < layer_end) || (has_mtp && l >= full_cfg.n_layers);
            let is_recr = l < cfg.n_layers && cfg.is_recurrent_layer(l);
            if is_recr || !owned_layer {
                shared_layers.push(SharedLayerPool {
                    k_pool_ptr: std::ptr::null_mut(),
                    v_pool_ptr: std::ptr::null_mut(),
                    idx_pool_ptr: std::ptr::null_mut(),
                    idx_raw_host: std::ptr::null_mut(),
                    idx_raw_dev: std::ptr::null_mut(),
                    qsa_kpool: 0,
                    swa_win: 0,
                    ring_cap: 0,
                });
                continue;
            }
            let swa_win = if l < cfg.n_layers { cfg.layer_sliding_window(l) } else { 0 };
            let ring_cap = if swa_win > 0 && swa_win < slot_ctx {
                swa_win.saturating_mul(2).min(slot_ctx)
            } else {
                0
            };
            let kv_cap_tokens = if ring_cap > 0 { ns * ring_cap } else { pool_cap_tokens };
            let k_bytes = kv_cap_tokens * kv_row_bytes;
            let kp = rocm.raw_alloc_dev(k_bytes)?;
            let vp = rocm.raw_alloc_dev(k_bytes)?;
            unsafe {
                let _ = rocm.raw_memset_async(kp, 0, k_bytes);
                let _ = rocm.raw_memset_async(vp, 0, k_bytes);
            }
            state_bytes_total += (k_bytes * 2) as u64;

            let raw_kpool = cfg.layer_qsa_kpool(l);
            let has_idx_tensors = gguf.tensors.contains_key(&format!("blk.{}.indexer.k_proj.weight", l))
                && gguf.tensors.contains_key(&format!("blk.{}.indexer.q_proj.weight", l));
            let qsa_kpool = if raw_kpool >= 2
                && KV_PAGE_SIZE % raw_kpool == 0
                && has_idx_tensors
                && cfg.idx_key_length <= 256
                && cfg.idx_head_count * cfg.idx_key_length <= 512
            {
                raw_kpool
            } else {
                0
            };
            let (idx_pool_ptr, idx_raw_host, idx_raw_dev) = if qsa_kpool > 0 {
                let pool_blks = total_pages * (KV_PAGE_SIZE / qsa_kpool);
                let ip_bytes = pool_blks * idx_dim * 2;
                let ip = rocm.raw_alloc_dev(ip_bytes)?;
                unsafe { let _ = rocm.raw_memset_async(ip, 0, ip_bytes); }
                state_bytes_total += ip_bytes as u64;

                let ir_bytes = pool_cap_tokens * idx_dim * 2;
                let (ir_h, ir_d) = rocm.raw_alloc_mapped(ir_bytes)?;
                unsafe { std::ptr::write_bytes(ir_h as *mut u8, 0, ir_bytes); }
                mapped_state_bytes += ir_bytes as u64;
                (ip, ir_h, ir_d)
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
            };
            shared_layers.push(SharedLayerPool {
                k_pool_ptr: kp,
                v_pool_ptr: vp,
                idx_pool_ptr,
                idx_raw_host,
                idx_raw_dev,
                qsa_kpool,
                swa_win,
                ring_cap,
            });
        }

        let mut slots = Vec::with_capacity(ns);
        let mut shared_snap_total = 0usize;
        let pt_bytes = (max_pages_per_slot * 4).max(16);
        for _ in 0..ns {
            let mut layers_gpu = Vec::with_capacity(total_layers);
            let mut snap_total = 0usize;
            for l in 0..total_layers {
                let owned_layer = l >= layer_start && l < layer_end;
                let is_recr = owned_layer && l < cfg.n_layers && cfg.is_recurrent_layer(l);
                let has_ple = owned_layer
                    && l < cfg.n_layers
                    && (cfg.is_ple_layer(l) || gguf.tensors.contains_key(&format!("blk.{}.ple_key.weight", l)));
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
                    ssm_ptr, ssm_bytes, conv_ptr, conv_bytes,
                    ple_conv_ptr, ple_conv_bytes, snap_ssm_off, snap_conv_off, snap_ple_off,
                });
            }
            shared_snap_total = shared_snap_total.max(snap_total);
            let h_trunk_ptr = rocm.raw_alloc_dev(hc_dim * 4)?;
            let h_verify_bytes = if full_cfg.n_nextn_layers > 0 { MAX_LOGIT_B * hc_dim * 4 } else { 0 };
            let h_verify_ptr = if h_verify_bytes > 0 {
                let p = rocm.raw_alloc_dev(h_verify_bytes)?;
                unsafe { let _ = rocm.raw_memset_async(p, 0, h_verify_bytes); }
                p
            } else {
                std::ptr::null_mut()
            };
            let (pt_host, _) = rocm.raw_alloc_mapped(pt_bytes)?;
            let pt_dev = rocm.raw_alloc_dev(pt_bytes)?;
            unsafe {
                std::ptr::write_bytes(pt_host as *mut u8, 0, pt_bytes);
                let _ = rocm.raw_memset_async(pt_dev, 0, pt_bytes);
            }
            state_bytes_total += (hc_dim * 4 + h_verify_bytes + pt_bytes) as u64;
            slots.push(GpuSlot {
                layers: layers_gpu,
                h_trunk_ptr,
                h_verify_ptr,
                pt_host,
                pt_dev,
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
            mapped_state_bytes += shared_snap_total as u64;
            hp
        } else {
            std::ptr::null_mut()
        };

        // 2. Allocate reusable scratch buffers in VRAM for up to MAX_BATCH tokens.
        let mb = MAX_BATCH;
        let max_ff = cfg.n_ff.max(cfg.n_ff_exp).max(cfg.n_ff_shexp).max(512);
        let qk_dim = cfg.ssm_group_count * cfg.ssm_state_size;
        let v_dim = cfg.ssm_inner_size;
        let conv_dim = qk_dim * 2 + v_dim;
        let max_lr = cfg.hc_low_rank.max(256) + hc;
        let ple_in_dim = cfg.ple_n_heads * cfg.ple_head_dim;
        let max_q_dim = (cfg.n_heads * cfg.head_dim * 2).max(conv_dim + v_dim);
        let top_k = cfg.n_experts_used.max(1);
        let max_q8_blocks = mb * ((hc_dim.max(max_ff * top_k).max(d * 2) + 31) / 32).max(1);
        let q8_blk_bytes = 40usize;
        let scratch_vram_bytes = std::cell::Cell::new(0u64);
        let mut scratch_mapped_bytes = 0u64;
        let alloc_dev_tracked = |bytes: usize| -> Result<*mut core::ffi::c_void, String> {
            let sz = bytes.max(16);
            let p = rocm.raw_alloc_dev(sz)?;
            scratch_vram_bytes.set(scratch_vram_bytes.get() + sz as u64);
            Ok(p)
        };
        let mut alloc_mapped_tracked = |bytes: usize| -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String> {
            let sz = bytes.max(16);
            let pair = rocm.raw_alloc_mapped(sz)?;
            scratch_mapped_bytes += sz as u64;
            Ok(pair)
        };
        let alloc_f = |n: usize| alloc_dev_tracked(n.max(4) * 4);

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

        let min_kpool = shared_layers
            .iter()
            .filter_map(|lp| if lp.qsa_kpool > 0 { Some(lp.qsa_kpool) } else { None })
            .min()
            .unwrap_or(4);
        let qsa_score_stride = ((slot_ctx + min_kpool - 1) / min_kpool).max(16);
        let qsa_sel_stride = (cfg.idx_top_k + min_kpool + 8).max(32);
        let idx_heads = cfg.idx_head_count.max(1);
        let b_qsa_sel = align256(mb * qsa_sel_stride * 4);
        let b_qsa_len = align256(mb * 4);
        let b_qsa_k = align256(mb * idx_dim * 4);
        let b_qsa_q = align256(mb * idx_heads * idx_dim * 4);
        let b_qsa_scores = align256(mb * qsa_score_stride * 4);
        let max_sk_slots = (MAX_LOGIT_B * MAX_SPLIT_K).max(mb * PREFILL_SPLIT_K);
        let b_sk_m = align256(max_sk_slots * cfg.n_heads * 4);
        let b_sk_a = align256(max_sk_slots * cfg.n_heads * cfg.head_dim * 4);

        let hc_need = 2 * b_hc;
        let ple_need = 4 * b_hc + b_d;
        let dn_need = b_max_q + b_conv + 2 * b_v;
        let fa_base = 5 * b_q + 2 * b_kv;
        let fa_union_off = fa_base + b_qsa_sel + b_qsa_len;
        let qsa_union = b_qsa_k + b_qsa_q + b_qsa_scores;
        let sk_union = 2 * b_sk_m + b_sk_a;
        let fa_need = fa_union_off + qsa_union.max(sk_union);
        let moe_need = b_moe_h + b_down + 3 * b_sh + b_d;
        let mtp_need = 2 * b_hc + b_mtp_eh;
        let arena_bytes = hc_need.max(ple_need).max(dn_need).max(fa_need).max(moe_need).max(mtp_need);
        let arena = alloc_dev_tracked(arena_bytes)?;
        let q_dn = align256(mb * (v_dim / 32).max(1) * q8_blk_bytes);
        let q_fa = align256(mb * ((q_dim + 31) / 32).max(1) * q8_blk_bytes);
        let q_moe = align256(mb * top_k * (max_ff / 32).max(1) * q8_blk_bytes);
        let q_sh = align256(mb * ((max_ff + 31) / 32).max(1) * q8_blk_bytes);
        let q_mtp = align256(mb * hc * ((d * 2) / 32).max(1) * q8_blk_bytes);
        let q_arena_bytes = q_dn.max(q_fa).max(q_moe).max(q_sh).max(q_mtp);
        let q_arena = alloc_dev_tracked(q_arena_bytes)?;
        let at = |base: *mut core::ffi::c_void, off: usize| unsafe { (base as *mut u8).add(off) as *mut core::ffi::c_void };

        let emb_slot_bytes = align256(mb * d * 4);
        let ple_slot_bytes = align256(mb * ple_in_dim.max(16) * 4);
        let (emb_host, _emb_mapped_dev) = alloc_mapped_tracked(IN_RING_SLOTS * emb_slot_bytes)?;
        let (ple_emb_host, ple_emb_mapped_dev) = alloc_mapped_tracked(IN_RING_SLOTS * ple_slot_bytes)?;
        let (logits_host, _) = alloc_mapped_tracked(MAX_LOGIT_B * cfg.vocab_size * 4)?;
        let (argmax_out_host, argmax_out_dev) = alloc_mapped_tracked(mb * 4)?;
        let (topk_out_host, topk_out_dev) = alloc_mapped_tracked(MAX_LOGIT_B * MAX_GPU_TOPK * std::mem::size_of::<TopKPair>())?;
        let (draft_out_host, draft_out_dev) = alloc_mapped_tracked(4 * 4)?;
        let sc = ScratchBufs {
            emb: alloc_f(mb * d)?,
            emb_host,
            emb_slot_bytes,
            ple_emb_host, ple_emb_mapped_dev,
            ple_slot_bytes,
            res_hc: alloc_f(mb * hc_dim)?,
            xn: at(arena, 0),
            xq: alloc_dev_tracked(max_q8_blocks * q8_blk_bytes)?,
            lo_inj: alloc_f(mb * max_lr)?,
            lo_act: alloc_f(mb * max_lr)?,
            inject: alloc_f(mb * hc)?,
            hc_gate: at(arena, b_hc),
            block_in: alloc_f(mb * d)?,
            block_in_q: alloc_dev_tracked(mb * (d / 32).max(1) * q8_blk_bytes)?,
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
            qsa_sel_pos: at(arena, fa_base),
            qsa_sel_len: at(arena, fa_base + b_qsa_sel),
            qsa_k_raw: at(arena, fa_union_off),
            qsa_q: at(arena, fa_union_off + b_qsa_k),
            qsa_scores: at(arena, fa_union_off + b_qsa_k + b_qsa_q),
            qsa_score_stride,
            qsa_sel_stride,
            fa_pm: at(arena, fa_union_off),
            fa_pl: at(arena, fa_union_off + b_sk_m),
            fa_pa: at(arena, fa_union_off + 2 * b_sk_m),
            router: alloc_f(mb * cfg.n_experts.max(4))?,
            exp_ids: alloc_dev_tracked(mb * top_k * 4)?,
            exp_w: alloc_f(mb * top_k)?,
            u_eids: alloc_dev_tracked(cfg.n_experts.max(4) * 4)?,
            u_off: alloc_dev_tracked((cfg.n_experts.max(4) + 1) * 4)?,
            u_pairs: alloc_dev_tracked(mb * top_k * 4)?,
            u_cnt_dev: alloc_dev_tracked(16)?,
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
            argmax_pi: alloc_dev_tracked(MAX_LOGIT_B * 256 * 4)?,
            argmax_out_host, argmax_out_dev,
            topk_pv: alloc_f(MAX_LOGIT_B * MAX_TOPK_BLOCKS * MAX_GPU_TOPK)?,
            topk_pi: alloc_dev_tracked(MAX_LOGIT_B * MAX_TOPK_BLOCKS * MAX_GPU_TOPK * 4)?,
            topk_out_host, topk_out_dev,
            draft_tok_dev: alloc_dev_tracked(16)?,
            draft_out_host, draft_out_dev,
        };
        let _ = rocm.raw_stream_sync();
        state_bytes_total += scratch_vram_bytes.get();
        mapped_state_bytes += scratch_mapped_bytes;

        // 3. Priority-tiered weight upload: VRAM first (output -> dense trunk -> nextn dense -> trunk MoE),
        //    then zero-copy `HIP_HOST_MALLOC_MAPPED` for overflow MoE + nextn_exps + token_embd!
        let exact_override = std::env::var("FERRUM_VRAM_RESERVE_EXACT").ok().as_deref() == Some("1");
        let ext_wddm_bytes = if cfg!(windows) {
            crate::os::windows_external_gpu_dedicated_bytes()
        } else {
            0
        };
        let total_vram = rocm.total_vram();
        let free_vram = rocm.free_vram();
        let eff_reserve = crate::model::compute_effective_vram_reserve_bytes(
            total_vram,
            vram_reserve_mb,
            ext_wddm_bytes,
            exact_override,
        );
        let req_reserve = vram_reserve_mb.saturating_mul(1024 * 1024);
        let already_hip = total_vram.saturating_sub(free_vram).max(state_bytes_total);
        let phys_budget_rem = total_vram.saturating_sub(already_hip.saturating_add(eff_reserve));
        let driver_free_rem = free_vram.saturating_sub(req_reserve);
        let mut vram_rem = phys_budget_rem.min(driver_free_rem);
        let tied_output = !gguf.tensors.contains_key("output.weight");
        let mut names: Vec<(u8, usize, String)> = gguf
            .tensors
            .keys()
            .filter(|nm| !nm.contains("per_layer_token_embd") && tensor_needed_for_shard(nm, full_cfg.n_layers, full_cfg.n_nextn_layers, shard, tied_output))
            .map(|nm| (crate::model::priority_tier_with_tied(nm, tied_output), crate::model::layer_index_of(nm), nm.clone()))
            .collect();
        names.sort();

        let mut weights = HashMap::with_capacity(names.len());
        let mut owned_bufs = Vec::with_capacity(names.len());
        let mut vram_used_bytes = state_bytes_total;
        let mut mapped_used_bytes = mapped_state_bytes;
        let mut vram_moe_set = std::collections::HashSet::new();
        let mut pcie_moe_set = std::collections::HashSet::new();

        for (tier, lidx, name) in names {
            let ti: &TensorInfo = &gguf.tensors[&name];
            let raw = gguf.tensor_bytes(ti);
            let is_exps = name.contains("_exps");
            // Prefer keeping critical tiers 0..3 (including `blk.40` MTP dense & MoE!) + trunk MoE layers (>= n_cpu_moe) in VRAM!
            let prefer_vram = tier <= 3 || (tier == 4 && lidx >= n_cpu_moe);
            let (sharded_opt, sh_cols, sh_rows, sh_qt) = shard_tensor_bytes(
                &name, raw, ti, full_cfg, shard, tied_output,
            );
            let base_bytes = sharded_opt.as_deref().unwrap_or(raw);
            // Convert small 1D F16/BF16 tensors or 2D conv1d weights directly to F32 on GPU.
            let conv_or_1d = (ti.dims.len() == 1 && (sh_rows * sh_cols) <= 65536)
                || (name.ends_with("conv1d.weight") && (sh_rows * sh_cols) <= 131072);
            let (upload_bytes_owned, effective_qt) = if conv_or_1d && sh_qt != GgmlType::F32 {
                let mut fbuf = vec![0.0f32; sh_rows * sh_cols];
                crate::quant::dequantize_row(sh_qt, base_bytes, &mut fbuf);
                let b: Vec<u8> = fbuf.iter().flat_map(|v| v.to_le_bytes()).collect();
                (Some(b), GgmlType::F32)
            } else {
                (None, sh_qt)
            };
            let slice = upload_bytes_owned.as_deref().unwrap_or(base_bytes);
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
                cols: sh_cols,
                rows: sh_rows,
                is_mapped: wbuf.is_mapped,
            });
            owned_bufs.push(wbuf);
        }

        let ev_a = rocm.raw_event_create();
        let ev_b = rocm.raw_event_create();
        let ev_in_done = [
            rocm.raw_event_create_fast().unwrap_or(std::ptr::null_mut()),
            rocm.raw_event_create_fast().unwrap_or(std::ptr::null_mut()),
            rocm.raw_event_create_fast().unwrap_or(std::ptr::null_mut()),
            rocm.raw_event_create_fast().unwrap_or(std::ptr::null_mut()),
        ];
        let qsa_layers = shared_layers.iter().filter(|lp| lp.qsa_kpool > 0).count();
        let mtp_p_min = std::env::var("FERRUM_MTP_PMIN")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        let mtp_d2_margin = std::env::var("FERRUM_MTP_D2_MARGIN")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.45);
        eprintln!(
            "ferrum-{}-stream: ready (vram={:.1} MiB, mapped_pcie={:.1} MiB, reserve_mib={:.1}, ext_wddm_mib={:.1}, moe_layers={} vram / {} pcie, kv={} paged={}x{}tok, qsa_layers={})",
            rocm.backend_tag(),
            vram_used_bytes as f64 / (1024.0 * 1024.0),
            mapped_used_bytes as f64 / (1024.0 * 1024.0),
            eff_reserve as f64 / (1024.0 * 1024.0),
            ext_wddm_bytes as f64 / (1024.0 * 1024.0),
            vram_moe_set.len(),
            pcie_moe_set.len(),
            if kv_is_q8 { "q8_0" } else { "f16" },
            total_pages,
            KV_PAGE_SIZE,
            qsa_layers,
        );

        let kv_descs: Vec<LayerKvDesc> = shared_layers
            .iter()
            .map(|lp| LayerKvDesc {
                k_pool: lp.k_pool_ptr,
                v_pool: lp.v_pool_ptr,
                ring_cap: lp.ring_cap as i32,
                kv_row_bytes: kv_row_bytes as i32,
            })
            .collect();
        let desc_bytes = (kv_descs.len() * std::mem::size_of::<LayerKvDesc>()).max(24);
        let layer_kv_descs_dev = rocm.raw_alloc_dev(desc_bytes)?;
        if !kv_descs.is_empty() {
            unsafe {
                let _ = rocm.raw_h2d_async(
                    layer_kv_descs_dev,
                    kv_descs.as_ptr() as *const core::ffi::c_void,
                    kv_descs.len() * std::mem::size_of::<LayerKvDesc>(),
                );
            }
        }
        vram_used_bytes += desc_bytes as u64;

        let std_needs_f32_block_in = if cfg.arch.is_qwen4() || cfg.n_experts > 0 || d % 32 != 0 {
            true
        } else {
            let mut need_f32 = false;
            for l in layer_start..layer_end {
                let pre = format!("blk.{}", l);
                for suf in [
                    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                    "ffn_gate.weight", "ffn_up.weight", "ffn_gate_up.weight",
                ] {
                    if let Some(w) = weights.get(&format!("{}.{}", pre, suf)) {
                        let uses_q8 = matches!(
                            w.qtype,
                            GgmlType::IQ4XS | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0
                        );
                        if !uses_q8 {
                            need_f32 = true;
                        }
                    }
                }
            }
            need_f32
        };

        let plan = Self {
            module, k, weights, owned_bufs, shared_layers, slots,
            page_alloc: Mutex::new(PageAllocState::new(ns, total_pages, max_pages_per_slot)),
            snap_bufs,
            snap_ring_buf: Mutex::new((std::ptr::null_mut(), 0)),
            snap_prefill_host,
            prefill_snap: Mutex::new(None),
            snap_total_bytes: shared_snap_total, sc, ev_a, ev_b, ev_in_done,
            in_ring_seq: AtomicUsize::new(0),
            kv_is_q8,
            slot_ctx, hc_dim, mtp_p_min, mtp_d2_margin,
            local_cfg: lcfg_owned,
            layer_start,
            layer_end,
            ep_exp_base,
            ep_exp_count,
            shared_exp_enabled,
            decode_waiters: AtomicUsize::new(0),
            dflash_taps: Mutex::new(None),
            layer_kv_descs_dev,
            std_needs_f32_block_in,
            vram_used_bytes, mapped_used_bytes,
            prof: Mutex::new(StageProfiler::new()),
            mu: Mutex::new(()),
        };
        // Warm up GPU residency & HIP command buffers on real large single-GPU models.
        if matches!(shard, ShardSpec::Full) && plan.vram_used_bytes > 512 * 1024 * 1024 {
            let emb0 = vec![0.0f32; d];
            let ple0 = vec![0.0f32; ple_in_dim];
            let _ = plan.forward_trunk_batch(rocm, &plan.local_cfg, 0, 0, 1, &emb0, &ple0, -1, -1, false, LogitMode::Argmax, true, false, true);
            plan.reset_slot_state(rocm, 0);
        }
        Ok(plan)
    }

    #[inline]
    pub fn mtp_d2_margin(&self) -> f32 {
        self.mtp_d2_margin
    }

    pub fn min_swa_chunk_limit(&self) -> usize {
        self.shared_layers
            .iter()
            .filter(|lp| lp.ring_cap > 0)
            .map(|lp| (lp.ring_cap.saturating_sub(lp.swa_win) + 1).max(1))
            .min()
            .unwrap_or(MAX_BATCH)
            .min(MAX_BATCH)
    }

    pub fn lock_decode_step(&self) -> DecodeStepGuard<'_> {
        struct WaiterDrop<'a>(&'a AtomicUsize);
        impl Drop for WaiterDrop<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.decode_waiters.fetch_add(1, Ordering::AcqRel);
        let wd = WaiterDrop(&self.decode_waiters);
        let g = self.mu.lock().unwrap();
        drop(wd);
        DecodeStepGuard { plan: self, _guard: g }
    }

    pub fn lock_prefill_chunk(&self) -> PrefillChunkGuard<'_> {
        let g = self.mu.lock().unwrap();
        PrefillChunkGuard { plan: self, _guard: g }
    }

    /// Yield briefly between 64-token prefill chunks when another slot is waiting to run a ~14ms decode step.
    pub fn yield_to_decode_waiters(&self) {
        if self.decode_waiters.load(Ordering::Acquire) > 0 {
            std::thread::yield_now();
            if self.decode_waiters.load(Ordering::Acquire) > 0 {
                std::thread::sleep(std::time::Duration::from_micros(250));
            }
        }
    }

    pub fn take_evicted_caps(&self) -> Vec<(usize, usize)> {
        self.page_alloc.lock().unwrap().take_evicted_caps()
    }

    pub fn on_slot_acquired(&self, sid: usize, reuse_tokens: usize) {
        self.page_alloc.lock().unwrap().on_slot_acquired(sid, reuse_tokens);
    }

    pub fn on_slot_released(&self, sid: usize) {
        self.page_alloc.lock().unwrap().on_slot_released(sid);
    }

    unsafe fn ensure_and_sync_slot_pt(&self, rocm: &dyn StreamGpuDevice, sid: usize, needed_tokens: usize) -> Result<(), String> {
        let sl = &self.slots[sid];
        let mut pa = self.page_alloc.lock().unwrap();
        let dirty = pa.ensure_pages(sid, needed_tokens)?;
        if dirty && !pa.slot_pages[sid].is_empty() {
            let pages = &pa.slot_pages[sid];
            std::ptr::copy_nonoverlapping(pages.as_ptr(), sl.pt_host as *mut i32, pages.len());
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let _ = rocm.raw_h2d_async(sl.pt_dev, sl.pt_host, pages.len() * 4);
        }
        Ok(())
    }

    unsafe fn stage_chunk_inputs(
        &self,
        dev: &dyn StreamGpuDevice,
        b_cnt: usize,
        d: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
    ) -> (usize, *mut core::ffi::c_void) {
        let rslot = self.in_ring_seq.fetch_add(1, Ordering::Relaxed) % IN_RING_SLOTS;
        let ev = self.ev_in_done[rslot];
        if !ev.is_null() {
            dev.raw_event_sync(ev);
        } else {
            let _ = dev.raw_stream_sync();
        }
        let emb_dst_host = (self.sc.emb_host as *mut u8).add(rslot * self.sc.emb_slot_bytes);
        let ple_dst_host = (self.sc.ple_emb_host as *mut u8).add(rslot * self.sc.ple_slot_bytes);
        let ple_dst_dev = (self.sc.ple_emb_mapped_dev as *mut u8).add(rslot * self.sc.ple_slot_bytes) as *mut core::ffi::c_void;
        if !emb_batch.is_empty() {
            let n_el = (b_cnt * d).min(emb_batch.len());
            std::ptr::copy_nonoverlapping(emb_batch.as_ptr(), emb_dst_host as *mut f32, n_el);
        }
        if !ple_batch.is_empty() {
            std::ptr::copy_nonoverlapping(ple_batch.as_ptr(), ple_dst_host as *mut f32, ple_batch.len());
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if !emb_batch.is_empty() {
            let n_el = (b_cnt * d).min(emb_batch.len());
            let _ = dev.raw_h2d_async(self.sc.emb, emb_dst_host as *const _, n_el * 4);
        }
        if ple_batch.is_empty() && !ev.is_null() {
            dev.raw_event_record(ev);
        }
        (rslot, ple_dst_dev)
    }

    unsafe fn finish_chunk_inputs(&self, dev: &dyn StreamGpuDevice, rslot: usize, ple_used: bool) {
        if ple_used {
            let ev = self.ev_in_done[rslot];
            if !ev.is_null() {
                dev.raw_event_record(ev);
            }
        }
    }

    pub fn reset_slot_state(&self, rocm: &dyn StreamGpuDevice, sid: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        let _g = self.mu.lock().unwrap();
        self.page_alloc.lock().unwrap().release_all_slot_pages(sid);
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

    pub fn save_slot_recurrent_to_host(&self, rocm: &dyn StreamGpuDevice, slot: &mut crate::kv_cache::Slot) {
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

    pub fn restore_slot_recurrent_from_host(&self, rocm: &dyn StreamGpuDevice, slot: &crate::kv_cache::Slot) {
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

    pub fn ensure_dflash_snap_ring(&self, rocm: &dyn StreamGpuDevice, n_snaps: usize) -> Result<u64, String> {
        if self.snap_total_bytes == 0 || n_snaps == 0 {
            return Ok(0);
        }
        let mut g = self.snap_ring_buf.lock().unwrap();
        if !g.0.is_null() && g.1 >= n_snaps {
            return Ok(0);
        }
        if !g.0.is_null() {
            rocm.set_device_active();
            rocm.raw_free_dev(g.0);
            *g = (std::ptr::null_mut(), 0);
        }
        let bytes = n_snaps
            .checked_mul(self.snap_total_bytes)
            .ok_or("snap_ring size overflow")?;
        rocm.set_device_active();
        let ptr = rocm.raw_alloc_dev(bytes)?;
        unsafe {
            let _ = rocm.raw_memset_async(ptr, 0, bytes);
        }
        *g = (ptr, n_snaps);
        Ok(bytes as u64)
    }

    fn snap_ring_snapshot(&self) -> (*mut core::ffi::c_void, i32, i32) {
        let g = self.snap_ring_buf.lock().unwrap();
        if g.0.is_null() || g.1 == 0 || self.snap_total_bytes == 0 {
            (std::ptr::null_mut(), 0, 0)
        } else {
            (g.0, (self.snap_total_bytes / 4) as i32, g.1 as i32)
        }
    }

    fn restore_gpu_snap_ring_unlocked(&self, rocm: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        let (base, _, n_snaps) = self.snap_ring_snapshot();
        if base.is_null() || snap_idx >= n_snaps as usize || self.snap_total_bytes == 0 {
            return;
        }
        rocm.set_device_active();
        unsafe {
            let snap = (base as *const u8).add(snap_idx * self.snap_total_bytes);
            for l in &sl.layers {
                if l.ssm_bytes > 0 {
                    let _ = rocm.raw_d2d_async(l.ssm_ptr, snap.add(l.snap_ssm_off) as *const _, l.ssm_bytes);
                }
                if l.conv_bytes > 0 {
                    let _ = rocm.raw_d2d_async(l.conv_ptr, snap.add(l.snap_conv_off) as *const _, l.conv_bytes);
                }
                if l.ple_conv_bytes > 0 {
                    let _ = rocm.raw_d2d_async(l.ple_conv_ptr, snap.add(l.snap_ple_off) as *const _, l.ple_conv_bytes);
                }
            }
        }
    }

    #[allow(dead_code)]
    pub fn restore_gpu_snap(&self, rocm: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        let _g = self.mu.lock().unwrap();
        self.restore_gpu_snap_unlocked(rocm, sid, snap_idx);
    }

    fn restore_gpu_snap_unlocked(&self, rocm: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        if snap_idx >= 2 || self.snap_total_bytes == 0 { return; }
        let snap = self.snap_bufs[snap_idx];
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

    #[allow(dead_code)]
    pub fn set_last_h_from_batch(&self, rocm: &dyn StreamGpuDevice, sid: usize, batch_idx: usize) {
        let _g = self.mu.lock().unwrap();
        self.set_last_h_from_batch_unlocked(rocm, sid, batch_idx);
    }

    fn set_last_h_from_batch_unlocked(&self, rocm: &dyn StreamGpuDevice, sid: usize, batch_idx: usize) {
        let Some(sl) = self.slots.get(sid) else { return };
        rocm.set_device_active();
        unsafe {
            let base = if batch_idx < MAX_LOGIT_B && !sl.h_verify_ptr.is_null() {
                sl.h_verify_ptr as *const u8
            } else {
                self.sc.h_batch_dev as *const u8
            };
            let src = base.add(batch_idx * self.hc_dim * 4) as *const _;
            let _ = rocm.raw_d2d_async(sl.h_trunk_ptr, src, self.hc_dim * 4);
        }
    }

    fn take_prefill_snap_layers(&self, slot: &crate::kv_cache::Slot) -> Option<(usize, Vec<crate::kv_cache::RecurrentLayerSnap>)> {
        let sl = self.slots.get(slot.id)?;
        if self.snap_prefill_host.is_null() || self.snap_total_bytes == 0 {
            return None;
        }
        let _g = self.mu.lock().unwrap();
        let meta = *self.prefill_snap.lock().unwrap();
        let (sid, pos) = meta?;
        if sid != slot.id {
            return None;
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
        Some((pos, layers))
    }

    pub fn take_prefill_snap_to_slot(&self, slot: &mut crate::kv_cache::Slot) {
        if let Some((pos, layers)) = self.take_prefill_snap_layers(slot) {
            slot.save_checkpoint_at(pos, vec![0.0f32; self.hc_dim], layers);
        }
    }

    pub fn clear_prefill_snap(&self, slot_id: usize) {
        let mut g = self.prefill_snap.lock().unwrap();
        if let Some((sid, _)) = *g {
            if sid == slot_id {
                *g = None;
            }
        }
    }

    unsafe fn maybe_capture_dflash_tap(
        &self,
        dev: &dyn StreamGpuDevice,
        layer_idx: usize,
        src_dev: *mut core::ffi::c_void,
        src_stride: usize,
        b_cnt: usize,
    ) {
        let g = self.dflash_taps.lock().unwrap();
        let Some(ref taps) = *g else { return };
        if taps.dst_dev.is_null() {
            return;
        }
        for e in &taps.entries {
            if e.layer_idx == layer_idx && e.cols > 0 {
                let mut sp = src_dev;
                let mut ss = src_stride as i32;
                let mut so = e.src_off as i32;
                let mut dp = taps.dst_dev;
                let mut ds = taps.dst_stride as i32;
                let mut doff = e.dst_off as i32;
                let mut ci = e.cols as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 8] = [
                    &mut sp as *mut _ as *mut _, &mut ss as *mut _ as *mut _, &mut so as *mut _ as *mut _,
                    &mut dp as *mut _ as *mut _, &mut ds as *mut _ as *mut _, &mut doff as *mut _ as *mut _,
                    &mut ci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let gx = ((e.cols as u32) + 255) / 256;
                let _ = dev.raw_launch(self.k.copy_strided_f32, gx, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            }
        }
    }

    unsafe fn maybe_capture_dflash_tap_hc(
        &self,
        dev: &dyn StreamGpuDevice,
        layer_idx: usize,
        src_hc_dev: *mut core::ffi::c_void,
        d: usize,
        hc: usize,
        b_cnt: usize,
    ) {
        let g = self.dflash_taps.lock().unwrap();
        let Some(ref taps) = *g else { return };
        if taps.dst_dev.is_null() {
            return;
        }
        for e in &taps.entries {
            if e.layer_idx == layer_idx && e.cols > 0 {
                let mut sp = src_hc_dev;
                let mut dp = taps.dst_dev;
                let mut ds = taps.dst_stride as i32;
                let mut doff = e.dst_off as i32;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut soff = e.src_off as i32;
                let mut ci = e.cols as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 9] = [
                    &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _,
                    &mut ds as *mut _ as *mut _, &mut doff as *mut _ as *mut _,
                    &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _,
                    &mut soff as *mut _ as *mut _, &mut ci as *mut _ as *mut _,
                    &mut bc as *mut _ as *mut _,
                ];
                let gx = ((e.cols as u32) + 255) / 256;
                let _ = dev.raw_launch(self.k.copy_hc_mean_f32, gx, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            }
        }
    }

    pub fn set_dflash_taps(&self, dst_dev: *mut core::ffi::c_void, dst_stride: usize, entries: Vec<(usize, usize, usize, usize)>) {
        let es = entries
            .into_iter()
            .map(|(layer_idx, src_off, dst_off, cols)| DFlashTapEntry { layer_idx, src_off, dst_off, cols })
            .collect();
        *self.dflash_taps.lock().unwrap() = Some(DFlashTapBuf { dst_dev, dst_stride, entries: es });
    }

    pub fn clear_dflash_taps(&self) {
        *self.dflash_taps.lock().unwrap() = None;
    }

    fn compact_tree_kv_and_taps_unlocked(&self, rocm: &dyn StreamGpuDevice, slot_id: usize, pos0: usize, accepted_b: &[usize]) {
        let n_compact = accepted_b.len().min(8);
        if n_compact <= 1 {
            return;
        }
        let mut src_map = 0u64;
        for (m, &bm) in accepted_b.iter().take(n_compact).enumerate() {
            src_map |= ((bm & 0xff) as u64) << (m * 8);
        }
        let (feat_dev, feat_cols) = {
            let g = self.dflash_taps.lock().unwrap();
            match *g {
                Some(ref t) => (t.dst_dev, t.dst_stride),
                None => (std::ptr::null_mut(), 0usize),
            }
        };
        let n_layers = self.shared_layers.len();
        rocm.set_device_active();
        unsafe {
            let mut lp = self.layer_kv_descs_dev;
            let mut ptp = self.slots[slot_id].pt_dev;
            let mut fp = feat_dev;
            let mut nl = n_layers as i32;
            let mut fc = feat_cols as i32;
            let mut sid = slot_id as i32;
            let mut p0 = pos0 as i32;
            let mut nc = n_compact as i32;
            let mut sm = src_map;
            let mut ps: [*mut core::ffi::c_void; 9] = [
                &mut lp as *mut _ as *mut _, &mut ptp as *mut _ as *mut _, &mut fp as *mut _ as *mut _,
                &mut nl as *mut _ as *mut _, &mut fc as *mut _ as *mut _,
                &mut sid as *mut _ as *mut _, &mut p0 as *mut _ as *mut _,
                &mut nc as *mut _ as *mut _, &mut sm as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.compact_tree_kv_taps, (n_layers + 1) as u32, 1, 1, 128, 1, 1, 0, &mut ps);
        }
    }

    pub fn reset_profiler(&self) {
        self.prof.lock().unwrap().reset();
    }

    pub fn print_profiler(&self, tag: &str) {
        self.prof.lock().unwrap().print_if_enabled(tag);
    }

    #[inline]
    fn prof_start(&self, rocm: &dyn StreamGpuDevice) -> bool {
        let en = self.prof.lock().unwrap().enabled;
        if en {
            if let Some(a) = self.ev_a { rocm.raw_event_record(a); return true; }
        }
        false
    }

    #[inline]
    fn prof_end(&self, rocm: &dyn StreamGpuDevice, started: bool, slot: u8) {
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
    unsafe fn launch_quant(&self, rocm: &dyn StreamGpuDevice, x_dev: *mut core::ffi::c_void, xq_dev: *mut core::ffi::c_void, total_elems: usize) {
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
        rocm: &dyn StreamGpuDevice,
        w: GpuWeight,
        x_f32: *mut core::ffi::c_void,
        x_q8: *mut core::ffi::c_void,
        y: *mut core::ffi::c_void,
        b_cnt: usize,
        out_stride: usize,
    ) {
        let use_b8 = b_cnt >= 5;
        let use_b16 = b_cnt >= 9;
        let (fn_ptr, use_q8, gx, gy, bx) = match w.qtype {
            GgmlType::IQ4XS => {
                if use_b8 { (self.k.gemm_iq4_xs_b8, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 7) / 8) as u32, 128u32) }
                else { (self.k.gemm_iq4_xs, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32) }
            }
            GgmlType::Q4K => {
                if b_cnt == 1 && w.cols <= 10240 && w.cols % 256 == 0 && w.rows > 512 {
                    (self.k.gemm_q4_k_b1_lds, true, ((w.rows + 7) / 8) as u32, 1u32, 256u32)
                } else if !use_b8 && w.rows <= 512 && w.cols >= 512 && w.cols % 256 == 0 {
                    (self.k.gemm_q4_k_row1, true, w.rows as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                } else if use_b16 && w.cols % 256 == 0 && w.rows <= 2048 {
                    (self.k.gemm_q4_k_b16_m16, true, ((w.rows + 15) / 16) as u32, ((b_cnt + 15) / 16) as u32, 128u32)
                } else if use_b16 && w.rows > 2048 && w.cols % 256 == 0 {
                    (self.k.gemm_q4_k_b16, true, ((w.rows + 63) / 64) as u32, ((b_cnt + 15) / 16) as u32, 128u32)
                } else if use_b8 && w.cols % 256 == 0 && w.rows <= 2048 {
                    (self.k.gemm_q4_k_b8_m16, true, ((w.rows + 15) / 16) as u32, ((b_cnt + 7) / 8) as u32, 128u32)
                } else if use_b8 && w.rows > 2048 && w.cols % 256 == 0 {
                    (self.k.gemm_q4_k_b8, true, ((w.rows + 63) / 64) as u32, ((b_cnt + 7) / 8) as u32, 128u32)
                } else if b_cnt >= 2 && w.cols % 256 == 0 && w.rows <= 2048 {
                    (self.k.gemm_q4_k_b4_m16, true, ((w.rows + 15) / 16) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                } else if b_cnt >= 2 && w.rows > 2048 && w.cols % 256 == 0 {
                    (self.k.gemm_q4_k_mmq_b4, true, ((w.rows + 31) / 32) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                } else {
                    (self.k.gemm_q4_k, true, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                }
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
            GgmlType::BF16 => {
                if use_b16 && w.cols % 64 == 0 {
                    (self.k.gemm_bf16_b16, false, ((w.rows + 31) / 32) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                } else {
                    (self.k.gemm_bf16, false, ((w.rows + 3) / 4) as u32, ((b_cnt + 3) / 4) as u32, 128u32)
                }
            }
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

    unsafe fn try_launch_multi4_q4k(
        &self,
        rocm: &dyn StreamGpuDevice,
        entries: [(Option<GpuWeight>, *mut core::ffi::c_void); 4],
        xq_dev: *mut core::ffi::c_void,
        b_cnt: usize,
    ) -> bool {
        let mut present = 0usize;
        let mut cols = 0usize;
        for (wo, _) in entries {
            if let Some(w) = wo {
                if w.qtype != GgmlType::Q4K || w.cols == 0 || w.cols % 256 != 0 {
                    return false;
                }
                if cols == 0 {
                    cols = w.cols;
                } else if w.cols != cols {
                    return false;
                }
                present += 1;
            }
        }
        if present < 2 || b_cnt == 0 {
            return false;
        }
        let (fn_ptr, m_tile, gy, bx) = if b_cnt == 1 && cols <= 10240 {
            (self.k.qkvg_q4_k_b1_lds, 8usize, 1u32, 256u32)
        } else if b_cnt >= 9 {
            (self.k.qkvg_q4_k_b16, 64usize, ((b_cnt + 15) / 16) as u32, 128u32)
        } else if b_cnt >= 5 {
            (self.k.qkvg_q4_k_b8, 32usize, ((b_cnt + 7) / 8) as u32, 128u32)
        } else {
            (self.k.qkvg_q4_k_b4, 32usize, ((b_cnt + 3) / 4) as u32, 128u32)
        };
        let mut gx = 0usize;
        let mut wp = [std::ptr::null_mut(); 4];
        let mut yp = [std::ptr::null_mut(); 4];
        let mut rs = [0i32; 4];
        for i in 0..4 {
            if let Some(w) = entries[i].0 {
                wp[i] = w.ptr;
                yp[i] = entries[i].1;
                rs[i] = w.rows as i32;
                gx += (w.rows + m_tile - 1) / m_tile;
            }
        }
        if gx == 0 {
            return false;
        }
        let mut w0 = wp[0]; let mut w1 = wp[1]; let mut w2 = wp[2]; let mut w3 = wp[3];
        let mut xp = xq_dev;
        let mut y0 = yp[0]; let mut y1 = yp[1]; let mut y2 = yp[2]; let mut y3 = yp[3];
        let mut ci = cols as i32;
        let mut r0 = rs[0]; let mut r1 = rs[1]; let mut r2 = rs[2]; let mut r3 = rs[3];
        let mut bc = b_cnt as i32;
        let mut ps: [*mut core::ffi::c_void; 15] = [
            &mut w0 as *mut _ as *mut _, &mut w1 as *mut _ as *mut _,
            &mut w2 as *mut _ as *mut _, &mut w3 as *mut _ as *mut _,
            &mut xp as *mut _ as *mut _,
            &mut y0 as *mut _ as *mut _, &mut y1 as *mut _ as *mut _,
            &mut y2 as *mut _ as *mut _, &mut y3 as *mut _ as *mut _,
            &mut ci as *mut _ as *mut _,
            &mut r0 as *mut _ as *mut _, &mut r1 as *mut _ as *mut _,
            &mut r2 as *mut _ as *mut _, &mut r3 as *mut _ as *mut _,
            &mut bc as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(fn_ptr, gx as u32, gy, 1, bx, 1, 1, 0, &mut ps);
        true
    }

    #[inline]
    unsafe fn launch_grouped_norm(
        &self,
        rocm: &dyn StreamGpuDevice,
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
        rocm: &dyn StreamGpuDevice,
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
    unsafe fn launch_hc_combine(&self, rocm: &dyn StreamGpuDevice, cfg: &ModelConfig, res_hc: *mut core::ffi::c_void, block_out: *mut core::ffi::c_void, b_cnt: usize) {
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

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_full_attn_layer(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        layer_idx: usize,
        pre: &str,
        pt_dev: *mut core::ffi::c_void,
        pos0: usize,
        b_cnt: usize,
        kv_only: bool,
    ) {
        let slp = &self.shared_layers[layer_idx];
        if slp.k_pool_ptr.is_null() {
            return;
        }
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
            let mut ptp = pt_dev;
            let mut qo = self.sc.fa_q;
            let mut go = self.sc.fa_gate;
            let mut kc = slp.k_pool_ptr;
            let mut vc = slp.v_pool_ptr;
            let mut nh = cfg.n_heads as i32;
            let mut nkv = cfg.n_kv_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut rd = cfg.rope_dim as i32;
            let mut fb = cfg.layer_rope_freq_base(layer_idx);
            let mut ep = cfg.rms_eps;
            let mut p0 = pos0 as i32;
            let mut bc = b_cnt as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut qhg = q_has_gate;
            let mut kvo = if kv_only { 1i32 } else { 0i32 };
            let mut ps: [*mut core::ffi::c_void; 21] = [
                &mut qg as *mut _ as *mut _, &mut ki as *mut _ as *mut _, &mut vi as *mut _ as *mut _,
                &mut qnp as *mut _ as *mut _, &mut knp as *mut _ as *mut _, &mut ptp as *mut _ as *mut _,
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

        // QSA Lightning Indexer Step 1: project `index_k`, store raw key, and pool completed 4-token blocks
        // (runs even when `kv_only == true` so `blk.40` MTP prefill/refresh populates `idx_pool_ptr`!).
        let kpool = slp.qsa_kpool;
        if kpool > 0 {
            if let Some(&wk_idx) = self.weights.get(&format!("{}.indexer.k_proj.weight", pre)) {
                let idx_dim = cfg.idx_key_length;
                self.launch_gemm(rocm, wk_idx, self.sc.block_in, self.sc.block_in_q, self.sc.qsa_k_raw, b_cnt, idx_dim);
                {
                    let mut kr = self.sc.qsa_k_raw;
                    let mut ptp = pt_dev;
                    let mut irp = slp.idx_raw_dev;
                    let mut idi = idx_dim as i32;
                    let mut p0 = pos0 as i32;
                    let mut bc = b_cnt as i32;
                    let mut ps: [*mut core::ffi::c_void; 6] = [
                        &mut kr as *mut _ as *mut _, &mut ptp as *mut _ as *mut _, &mut irp as *mut _ as *mut _,
                        &mut idi as *mut _ as *mut _, &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                    ];
                    let _ = rocm.raw_launch(self.k.qsa_write_raw, ((idx_dim as u32) + 127) / 128, b_cnt as u32, 1, 128, 1, 1, 0, &mut ps);
                }
                let blk_start = pos0 / kpool;
                let blk_end = (pos0 + b_cnt) / kpool;
                let n_complete = blk_end.saturating_sub(blk_start);
                if n_complete > 0 {
                    let knw_idx = self.weights.get(&format!("{}.indexer.k_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                    let mut kr = self.sc.qsa_k_raw;
                    let mut irp = slp.idx_raw_dev;
                    let mut knp = knw_idx;
                    let mut ptp = pt_dev;
                    let mut ipp = slp.idx_pool_ptr;
                    let mut idi = idx_dim as i32;
                    let mut rd = cfg.rope_dim as i32;
                    let mut fb = cfg.rope_freq_base;
                    let mut ep = cfg.rms_eps;
                    let mut kpi = kpool as i32;
                    let mut p0 = pos0 as i32;
                    let mut bc = b_cnt as i32;
                    let mut bs = blk_start as i32;
                    let mut nc = n_complete as i32;
                    let mut ps: [*mut core::ffi::c_void; 14] = [
                        &mut kr as *mut _ as *mut _, &mut irp as *mut _ as *mut _, &mut knp as *mut _ as *mut _,
                        &mut ptp as *mut _ as *mut _, &mut ipp as *mut _ as *mut _,
                        &mut idi as *mut _ as *mut _, &mut rd as *mut _ as *mut _,
                        &mut fb as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                        &mut kpi as *mut _ as *mut _, &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                        &mut bs as *mut _ as *mut _, &mut nc as *mut _ as *mut _,
                    ];
                    let _ = rocm.raw_launch(self.k.qsa_pool_blocks, n_complete as u32, 1, 1, 32, 1, 1, 0, &mut ps);
                }
            }
        }

        if kv_only {
            return;
        }
        let Some(&wo) = self.weights.get(&format!("{}.attn_output.weight", pre)) else { return };

        // QSA Lightning Indexer Step 2: when `pos0 + b_cnt >= idx_top_k + kpool`, select top-512 blocks (`<= 2051` tokens)!
        let max_pos = pos0 + b_cnt;
        let mut use_qsa_sel = false;
        if kpool > 0 && max_pos >= cfg.idx_top_k + kpool {
            if let Some(&wq_idx) = self.weights.get(&format!("{}.indexer.q_proj.weight", pre)) {
                let idx_heads = cfg.idx_head_count;
                let idx_dim = cfg.idx_key_length;
                self.launch_gemm(rocm, wq_idx, self.sc.block_in, self.sc.block_in_q, self.sc.qsa_q, b_cnt, idx_heads * idx_dim);
                let qnw_idx = self.weights.get(&format!("{}.indexer.q_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                {
                    let mut qp = self.sc.qsa_q;
                    let mut qnp = qnw_idx;
                    let mut ihi = idx_heads as i32;
                    let mut idi = idx_dim as i32;
                    let mut rd = cfg.rope_dim as i32;
                    let mut fb = cfg.rope_freq_base;
                    let mut ep = cfg.rms_eps;
                    let mut p0 = pos0 as i32;
                    let mut bc = b_cnt as i32;
                    let mut ps: [*mut core::ffi::c_void; 9] = [
                        &mut qp as *mut _ as *mut _, &mut qnp as *mut _ as *mut _,
                        &mut ihi as *mut _ as *mut _, &mut idi as *mut _ as *mut _, &mut rd as *mut _ as *mut _,
                        &mut fb as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                        &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                    ];
                    let _ = rocm.raw_launch(self.k.qsa_q_norm_rope, idx_heads as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
                }
                let max_vis_pools = max_pos / kpool;
                {
                    let mut qp = self.sc.qsa_q;
                    let mut ipp = slp.idx_pool_ptr;
                    let mut ptp = pt_dev;
                    let mut scp = self.sc.qsa_scores;
                    let mut ihi = idx_heads as i32;
                    let mut idi = idx_dim as i32;
                    let mut kpi = kpool as i32;
                    let mut p0 = pos0 as i32;
                    let mut bc = b_cnt as i32;
                    let mut mvp = max_vis_pools as i32;
                    let mut sst = self.sc.qsa_score_stride as i32;
                    let mut ps: [*mut core::ffi::c_void; 11] = [
                        &mut qp as *mut _ as *mut _, &mut ipp as *mut _ as *mut _,
                        &mut ptp as *mut _ as *mut _, &mut scp as *mut _ as *mut _,
                        &mut ihi as *mut _ as *mut _, &mut idi as *mut _ as *mut _, &mut kpi as *mut _ as *mut _,
                        &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                        &mut mvp as *mut _ as *mut _, &mut sst as *mut _ as *mut _,
                    ];
                    let _ = rocm.raw_launch(
                        self.k.qsa_score_pools,
                        ((max_vis_pools as u32) + 3) / 4,
                        ((b_cnt as u32) + 7) / 8,
                        1,
                        128,
                        1,
                        1,
                        0,
                        &mut ps,
                    );
                }
                {
                    let mut scp = self.sc.qsa_scores;
                    let mut spp = self.sc.qsa_sel_pos;
                    let mut slp_out = self.sc.qsa_sel_len;
                    let mut kpi = kpool as i32;
                    let mut tk = cfg.idx_top_k as i32;
                    let mut p0 = pos0 as i32;
                    let mut bc = b_cnt as i32;
                    let mut sst = self.sc.qsa_score_stride as i32;
                    let mut sel_st = self.sc.qsa_sel_stride as i32;
                    let mut ps: [*mut core::ffi::c_void; 9] = [
                        &mut scp as *mut _ as *mut _, &mut spp as *mut _ as *mut _, &mut slp_out as *mut _ as *mut _,
                        &mut kpi as *mut _ as *mut _, &mut tk as *mut _ as *mut _,
                        &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                        &mut sst as *mut _ as *mut _, &mut sel_st as *mut _ as *mut _,
                    ];
                    let _ = rocm.raw_launch(self.k.qsa_select_topk, b_cnt as u32, 1, 1, 256, 1, 1, 0, &mut ps);
                }
                use_qsa_sel = true;
            }
        }

        let eff_attend = if use_qsa_sel { cfg.idx_top_k + kpool } else { max_pos };
        let group = (cfg.n_heads / cfg.n_kv_heads).max(1);
        let g_tile = group.min(16);
        let n_gtiles = (group + g_tile - 1) / g_tile;
        let max_sk_b = if b_cnt <= MAX_LOGIT_B { MAX_SPLIT_K } else { PREFILL_SPLIT_K };
        let split_k = choose_gqa_split_k(eff_attend, cfg.n_kv_heads * n_gtiles * b_cnt, max_sk_b);
        {
            let mut qp = self.sc.fa_q;
            let mut kc = slp.k_pool_ptr;
            let mut vc = slp.v_pool_ptr;
            let mut gp = self.sc.fa_gate;
            let mut ptp = pt_dev;
            let mut spp = if use_qsa_sel { self.sc.qsa_sel_pos } else { std::ptr::null_mut() };
            let mut slen = if use_qsa_sel { self.sc.qsa_sel_len } else { std::ptr::null_mut() };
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
            let mut sel_st = self.sc.qsa_sel_stride as i32;
            let mut swa0 = 0i32;
            let mut rcap0 = 0i32;
            let mut rbase0 = 0i32;
            let mut nce0 = 0i32;
            let mut td0 = 0u64;
            let mut ta0 = 0u64;
            let mut ps: [*mut core::ffi::c_void; 24] = [
                &mut qp as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut gp as *mut _ as *mut _, &mut ptp as *mut _ as *mut _,
                &mut spp as *mut _ as *mut _, &mut slen as *mut _ as *mut _,
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _,
                &mut pa as *mut _ as *mut _, &mut od as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut ski as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut sel_st as *mut _ as *mut _, &mut swa0 as *mut _ as *mut _,
                &mut rcap0 as *mut _ as *mut _, &mut rbase0 as *mut _ as *mut _, &mut nce0 as *mut _ as *mut _,
                &mut td0 as *mut _ as *mut _, &mut ta0 as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(
                self.k.gqa_paged_shared_decode,
                (cfg.n_kv_heads * n_gtiles) as u32,
                split_k as u32,
                b_cnt as u32,
                (g_tile.max(8) * 32) as u32,
                1,
                1,
                0,
                &mut ps,
            );
        }
        let fuse_oq = split_k > 1 && cfg.head_dim % 32 == 0 && cfg.head_dim <= 256;
        if split_k > 1 {
            let mut pm = self.sc.fa_pm;
            let mut pl = self.sc.fa_pl;
            let mut pa = self.sc.fa_pa;
            let mut gp = self.sc.fa_gate;
            let mut od = self.sc.fa_out;
            let mut oqp = if fuse_oq { self.sc.fa_out_q } else { std::ptr::null_mut() };
            let mut nh = cfg.n_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut ski = split_k as i32;
            let mut ps: [*mut core::ffi::c_void; 9] = [
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _, &mut pa as *mut _ as *mut _,
                &mut gp as *mut _ as *mut _, &mut od as *mut _ as *mut _, &mut oqp as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut ski as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.gqa_splitk_reduce, cfg.n_heads as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        if !fuse_oq {
            self.launch_quant(rocm, self.sc.fa_out, self.sc.fa_out_q, b_cnt * q_dim);
        }
        self.launch_gemm(rocm, wo, self.sc.fa_out, self.sc.fa_out_q, self.sc.block_out, b_cnt, cfg.n_embd);
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_std_rms_norm(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        norm_name: &str,
        x_in: *mut core::ffi::c_void,
        out: *mut core::ffi::c_void,
        out_q: *mut core::ffi::c_void,
        b_cnt: usize,
    ) {
        let d = cfg.n_embd;
        let Some(nw) = self.weights.get(norm_name) else {
            let _ = rocm.raw_d2d_async(out, x_in, b_cnt * d * 4);
            if !out_q.is_null() {
                self.launch_quant(rocm, out, out_q, b_cnt * d);
            }
            return;
        };
        if !out_q.is_null() && d % 32 == 0 {
            let mut xp = x_in;
            let mut wp = nw.ptr;
            let mut op = out;
            let mut oq = out_q;
            let mut gs = d as i32;
            let mut ng = 1i32;
            let mut ep = cfg.rms_eps;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut xp as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut oq as *mut _ as *mut _,
                &mut gs as *mut _ as *mut _, &mut ng as *mut _ as *mut _,
                &mut ep as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.grouped_rms_norm_q8_1, 1, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        } else {
            self.launch_grouped_norm(rocm, x_in, nw.ptr, out, d, 1, cfg.rms_eps, b_cnt);
            if !out_q.is_null() {
                self.launch_quant(rocm, out, out_q, b_cnt * d);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_std_attn_layer(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        layer_idx: usize,
        pre: &str,
        slot_id: usize,
        pt_dev: *mut core::ffi::c_void,
        pos0: usize,
        b_cnt: usize,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) {
        let slp = &self.shared_layers[layer_idx];
        if slp.k_pool_ptr.is_null() {
            return;
        }
        let (Some(&wq), Some(&wk), Some(&wv)) = (
            self.weights.get(&format!("{}.attn_q.weight", pre)),
            self.weights.get(&format!("{}.attn_k.weight", pre)),
            self.weights.get(&format!("{}.attn_v.weight", pre)),
        ) else {
            let _ = rocm.raw_memset_async(self.sc.block_out, 0, b_cnt * cfg.n_embd * 4);
            return;
        };
        let Some(&wo) = self
            .weights
            .get(&format!("{}.attn_output.weight", pre))
            .or_else(|| self.weights.get(&format!("{}.attn_out.weight", pre)))
        else {
            let _ = rocm.raw_memset_async(self.sc.block_out, 0, b_cnt * cfg.n_embd * 4);
            return;
        };
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.kv_dim();
        let wg_opt = self.weights.get(&format!("{}.attn_gate.weight", pre)).copied();
        let gate_ptr = if wg_opt.is_some() { self.sc.fa_gate } else { std::ptr::null_mut() };
        let fused_qkvg = self.try_launch_multi4_q4k(
            rocm,
            [
                (Some(wq), self.sc.fa_qg),
                (wg_opt, self.sc.fa_gate),
                (Some(wk), self.sc.fa_k),
                (Some(wv), self.sc.fa_v),
            ],
            self.sc.block_in_q,
            b_cnt,
        );
        if !fused_qkvg {
            self.launch_gemm(rocm, wq, self.sc.block_in, self.sc.block_in_q, self.sc.fa_qg, b_cnt, q_dim);
            self.launch_gemm(rocm, wk, self.sc.block_in, self.sc.block_in_q, self.sc.fa_k, b_cnt, kv_dim);
            self.launch_gemm(rocm, wv, self.sc.block_in, self.sc.block_in_q, self.sc.fa_v, b_cnt, kv_dim);
            if let Some(wg) = wg_opt {
                self.launch_gemm(rocm, wg, self.sc.block_in, self.sc.block_in_q, self.sc.fa_gate, b_cnt, q_dim);
            }
        }

        let qb = self.weights.get(&format!("{}.attn_q.bias", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let kb = self.weights.get(&format!("{}.attn_k.bias", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let vb = self.weights.get(&format!("{}.attn_v.bias", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let qnw = self.weights.get(&format!("{}.attn_q_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let knw = self.weights.get(&format!("{}.attn_k_norm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let rope_mode: i32 = if !cfg.layer_uses_rope(layer_idx) {
            0
        } else if cfg.rope_is_norm {
            2
        } else {
            1
        };
        let ring_cap = slp.ring_cap as i32;
        let ring_base = (slot_id * slp.ring_cap) as i32;
        {
            let mut qin = self.sc.fa_qg;
            let mut kin = self.sc.fa_k;
            let mut vin = self.sc.fa_v;
            let mut qbp = qb;
            let mut kbp = kb;
            let mut vbp = vb;
            let mut qnp = qnw;
            let mut knp = knw;
            let mut ptp = pt_dev;
            let mut qo = self.sc.fa_q;
            let mut kc = slp.k_pool_ptr;
            let mut vc = slp.v_pool_ptr;
            let mut nh = cfg.n_heads as i32;
            let mut nkv = cfg.n_kv_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut rd = cfg.rope_dim as i32;
            let mut fb = cfg.layer_rope_freq_base(layer_idx);
            let mut ep = cfg.rms_eps;
            let mut p0 = pos0 as i32;
            let mut bc = b_cnt as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut rm = rope_mode;
            let mut rcap = ring_cap;
            let mut rbase = ring_base;
            let mut td = tree_depths_packed;
            let mut ta = tree_anc_packed;
            let mut ps: [*mut core::ffi::c_void; 26] = [
                &mut qin as *mut _ as *mut _, &mut kin as *mut _ as *mut _, &mut vin as *mut _ as *mut _,
                &mut qbp as *mut _ as *mut _, &mut kbp as *mut _ as *mut _, &mut vbp as *mut _ as *mut _,
                &mut qnp as *mut _ as *mut _, &mut knp as *mut _ as *mut _, &mut ptp as *mut _ as *mut _,
                &mut qo as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut rd as *mut _ as *mut _, &mut fb as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut rm as *mut _ as *mut _, &mut rcap as *mut _ as *mut _, &mut rbase as *mut _ as *mut _,
                &mut td as *mut _ as *mut _, &mut ta as *mut _ as *mut _,
            ];
            let gx = (cfg.n_heads + 2 * cfg.n_kv_heads) as u32;
            let _ = rocm.raw_launch(self.k.qkv_prep_std_kv, gx, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }

        let max_pos = pos0 + b_cnt;
        let eff_attend = if slp.swa_win > 0 { max_pos.min(slp.swa_win) } else { max_pos };
        let group = (cfg.n_heads / cfg.n_kv_heads).max(1);
        let g_tile = group.min(16);
        let n_gtiles = (group + g_tile - 1) / g_tile;
        let max_sk_b = if b_cnt <= MAX_LOGIT_B { MAX_SPLIT_K } else { PREFILL_SPLIT_K };
        let split_k = choose_gqa_split_k(eff_attend, cfg.n_kv_heads * n_gtiles * b_cnt, max_sk_b);
        {
            let mut qp = self.sc.fa_q;
            let mut kc = slp.k_pool_ptr;
            let mut vc = slp.v_pool_ptr;
            let mut gp: *mut core::ffi::c_void = gate_ptr;
            let mut ptp = pt_dev;
            let mut spp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut slen: *mut core::ffi::c_void = std::ptr::null_mut();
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
            let mut sel_st = 0i32;
            let mut swa = slp.swa_win as i32;
            let mut rcap = ring_cap;
            let mut rbase = ring_base;
            let mut nce = 0i32;
            let mut td = tree_depths_packed;
            let mut ta = tree_anc_packed;
            let mut ps: [*mut core::ffi::c_void; 24] = [
                &mut qp as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut gp as *mut _ as *mut _, &mut ptp as *mut _ as *mut _,
                &mut spp as *mut _ as *mut _, &mut slen as *mut _ as *mut _,
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _,
                &mut pa as *mut _ as *mut _, &mut od as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut ski as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut sel_st as *mut _ as *mut _, &mut swa as *mut _ as *mut _,
                &mut rcap as *mut _ as *mut _, &mut rbase as *mut _ as *mut _, &mut nce as *mut _ as *mut _,
                &mut td as *mut _ as *mut _, &mut ta as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(
                self.k.gqa_paged_shared_decode,
                (cfg.n_kv_heads * n_gtiles) as u32,
                split_k as u32,
                b_cnt as u32,
                (g_tile.max(8) * 32) as u32,
                1,
                1,
                0,
                &mut ps,
            );
        }
        let fuse_oq = split_k > 1 && cfg.head_dim % 32 == 0 && cfg.head_dim <= 256;
        if split_k > 1 {
            let mut pm = self.sc.fa_pm;
            let mut pl = self.sc.fa_pl;
            let mut pa = self.sc.fa_pa;
            let mut gp: *mut core::ffi::c_void = gate_ptr;
            let mut od = self.sc.fa_out;
            let mut oqp = if fuse_oq { self.sc.fa_out_q } else { std::ptr::null_mut() };
            let mut nh = cfg.n_heads as i32;
            let mut hd = cfg.head_dim as i32;
            let mut ski = split_k as i32;
            let mut ps: [*mut core::ffi::c_void; 9] = [
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _, &mut pa as *mut _ as *mut _,
                &mut gp as *mut _ as *mut _, &mut od as *mut _ as *mut _, &mut oqp as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut ski as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.gqa_splitk_reduce, cfg.n_heads as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        if !fuse_oq {
            self.launch_quant(rocm, self.sc.fa_out, self.sc.fa_out_q, b_cnt * q_dim);
        }
        self.launch_gemm(rocm, wo, self.sc.fa_out, self.sc.fa_out_q, self.sc.block_out, b_cnt, cfg.n_embd);
    }

    fn std_post_attn_norm_ptr(&self, pre: &str) -> *mut core::ffi::c_void {
        let has_explicit_ffn_norm = self.weights.contains_key(&format!("{}.ffn_norm.weight", pre));
        self.weights
            .get(&format!("{}.attn_post_norm.weight", pre))
            .or_else(|| {
                if has_explicit_ffn_norm {
                    self.weights.get(&format!("{}.post_attention_norm.weight", pre))
                } else {
                    None
                }
            })
            .map(|w| w.ptr)
            .unwrap_or(std::ptr::null_mut())
    }

    fn std_post_ffn_norm_ptr(&self, pre: &str) -> *mut core::ffi::c_void {
        self.weights
            .get(&format!("{}.ffn_post_norm.weight", pre))
            .or_else(|| self.weights.get(&format!("{}.post_ffw_norm.weight", pre)))
            .map(|w| w.ptr)
            .unwrap_or(std::ptr::null_mut())
    }

    unsafe fn launch_std_post_attn_add(&self, rocm: &dyn StreamGpuDevice, cfg: &ModelConfig, pre: &str, b_cnt: usize) {
        let paw = self.std_post_attn_norm_ptr(pre);
        let mut rp = self.sc.res_hc;
        let mut pp = self.sc.block_out;
        let mut wp = paw;
        let mut di = cfg.n_embd as i32;
        let mut ep = cfg.post_norm_eps;
        let mut bc = b_cnt as i32;
        let mut ps: [*mut core::ffi::c_void; 6] = [
            &mut rp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
            &mut di as *mut _ as *mut _, &mut ep as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(self.k.rms_norm_residual_add, b_cnt as u32, 1, 1, 256, 1, 1, 0, &mut ps);
    }

    unsafe fn launch_std_pre_ffn_norm_and_ffn(&self, rocm: &dyn StreamGpuDevice, cfg: &ModelConfig, pre: &str, b_cnt: usize) -> bool {
        let ffn_n = format!("{}.ffn_norm.weight", pre);
        let alt_n = format!("{}.post_attention_norm.weight", pre);
        let norm_name = if self.weights.contains_key(&ffn_n) { ffn_n.as_str() } else { alt_n.as_str() };
        self.launch_std_rms_norm(rocm, cfg, norm_name, self.sc.res_hc, self.sc.block_in, self.sc.block_in_q, b_cnt);
        self.launch_std_ffn_body_only(rocm, cfg, pre, b_cnt)
    }

    unsafe fn launch_std_ffn_body_only(&self, rocm: &dyn StreamGpuDevice, cfg: &ModelConfig, pre: &str, b_cnt: usize) -> bool {
        if cfg.n_experts > 0 && self.weights.contains_key(&format!("{}.ffn_gate_inp.weight", pre)) {
            return self.launch_moe_layer(rocm, cfg, pre, b_cnt);
        }
        let Some(&wdn) = self.weights.get(&format!("{}.ffn_down.weight", pre)) else {
            let _ = rocm.raw_memset_async(self.sc.block_out, 0, b_cnt * cfg.n_embd * 4);
            return false;
        };
        let (g_ptr, u_ptr, ff, is_pcie) = if let (Some(&wg), Some(&wu)) = (
            self.weights.get(&format!("{}.ffn_gate.weight", pre)),
            self.weights.get(&format!("{}.ffn_up.weight", pre)),
        ) {
            let ff = wg.rows;
            if b_cnt == 1
                && wg.qtype == GgmlType::Q4K
                && wu.qtype == GgmlType::Q4K
                && wg.cols == wu.cols
                && wg.cols <= 10240
                && wg.cols % 256 == 0
                && ff >= 256
            {
                let mut wgp = wg.ptr;
                let mut wup = wu.ptr;
                let mut xp = self.sc.block_in_q;
                let mut hp = self.sc.sh_h;
                let mut ci = wg.cols as i32;
                let mut ffi = ff as i32;
                let mut ps: [*mut core::ffi::c_void; 6] = [
                    &mut wgp as *mut _ as *mut _, &mut wup as *mut _ as *mut _,
                    &mut xp as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                    &mut ci as *mut _ as *mut _, &mut ffi as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(
                    self.k.ffn_gu_swiglu_q4_k_b1_lds,
                    ((ff + 7) / 8) as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    &mut ps,
                );
                self.launch_quant(rocm, self.sc.sh_h, self.sc.sh_hq, ff);
                self.launch_gemm(rocm, wdn, self.sc.sh_h, self.sc.sh_hq, self.sc.block_out, 1, cfg.n_embd);
                return wg.is_mapped || wu.is_mapped || wdn.is_mapped;
            }
            if (5..=8).contains(&b_cnt)
                && wg.qtype == GgmlType::Q4K
                && wu.qtype == GgmlType::Q4K
                && wg.cols == wu.cols
                && wg.cols % 256 == 0
                && ff >= 256
            {
                let fused_q8 = ff % 32 == 0;
                let mut wgp = wg.ptr;
                let mut wup = wu.ptr;
                let mut xp = self.sc.block_in_q;
                let mut hp = self.sc.sh_h;
                let mut hqp = if fused_q8 { self.sc.sh_hq } else { std::ptr::null_mut() };
                let mut ci = wg.cols as i32;
                let mut ffi = ff as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 8] = [
                    &mut wgp as *mut _ as *mut _, &mut wup as *mut _ as *mut _,
                    &mut xp as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                    &mut hqp as *mut _ as *mut _,
                    &mut ci as *mut _ as *mut _, &mut ffi as *mut _ as *mut _,
                    &mut bc as *mut _ as *mut _,
                ];
                let _ = rocm.raw_launch(
                    self.k.ffn_gu_swiglu_q4_k_b8,
                    ((ff + 31) / 32) as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    &mut ps,
                );
                if !fused_q8 {
                    self.launch_quant(rocm, self.sc.sh_h, self.sc.sh_hq, b_cnt * ff);
                }
                self.launch_gemm(rocm, wdn, self.sc.sh_h, self.sc.sh_hq, self.sc.block_out, b_cnt, cfg.n_embd);
                return wg.is_mapped || wu.is_mapped || wdn.is_mapped;
            }
            self.launch_gemm(rocm, wg, self.sc.block_in, self.sc.block_in_q, self.sc.sh_g, b_cnt, ff);
            self.launch_gemm(rocm, wu, self.sc.block_in, self.sc.block_in_q, self.sc.sh_u, b_cnt, ff);
            (self.sc.sh_g, self.sc.sh_u, ff, wg.is_mapped || wu.is_mapped || wdn.is_mapped)
        } else if let Some(&wgu) = self.weights.get(&format!("{}.ffn_gate_up.weight", pre)) {
            let ff = wgu.rows / 2;
            // `sh_g` through `sh_h` spans `2 * b_sh >= 2 * mb * max_ff * 4` contiguous bytes.
            self.launch_gemm(rocm, wgu, self.sc.block_in, self.sc.block_in_q, self.sc.sh_g, b_cnt, 2 * ff);
            (self.sc.sh_g, std::ptr::null_mut(), ff, wgu.is_mapped || wdn.is_mapped)
        } else {
            let _ = rocm.raw_memset_async(self.sc.block_out, 0, b_cnt * cfg.n_embd * 4);
            return false;
        };
        if ff > 0 && ff % 32 == 0 {
            let mut gp = g_ptr;
            let mut up = u_ptr;
            let mut hp = self.sc.sh_h;
            let mut hqp = self.sc.sh_hq;
            let mut ffi = ff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _,
                &mut hp as *mut _ as *mut _, &mut hqp as *mut _ as *mut _,
                &mut ffi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.swiglu_dense_q8_1, (ff / 32) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        } else if ff > 0 {
            let mut gp = g_ptr;
            let mut up = u_ptr;
            let mut hp = self.sc.sh_h;
            let mut ffi = ff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 5] = [
                &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _,
                &mut hp as *mut _ as *mut _, &mut ffi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.swiglu_dense_f32, ((ff as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            self.launch_quant(rocm, self.sc.sh_h, self.sc.sh_hq, b_cnt * ff);
        }
        self.launch_gemm(rocm, wdn, self.sc.sh_h, self.sc.sh_hq, self.sc.block_out, b_cnt, cfg.n_embd);
        is_pcie
    }

    unsafe fn launch_std_post_ffn_add(&self, rocm: &dyn StreamGpuDevice, cfg: &ModelConfig, pre: &str, b_cnt: usize) {
        let fpw = self.std_post_ffn_norm_ptr(pre);
        let mut rp = self.sc.res_hc;
        let mut pp = self.sc.block_out;
        let mut wp = fpw;
        let mut di = cfg.n_embd as i32;
        let mut ep = cfg.post_norm_eps;
        let mut bc = b_cnt as i32;
        let mut ps: [*mut core::ffi::c_void; 6] = [
            &mut rp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
            &mut di as *mut _ as *mut _, &mut ep as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
        ];
        let _ = rocm.raw_launch(self.k.rms_norm_residual_add, b_cnt as u32, 1, 1, 256, 1, 1, 0, &mut ps);
    }

    unsafe fn launch_output_head_proj(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        res_head_src: *mut core::ffi::c_void,
        head_b: usize,
    ) {
        if cfg.arch.is_qwen4() {
            self.launch_hc_mix(
                rocm, cfg,
                "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
                res_head_src, self.sc.block_in, self.sc.block_in_q, head_b,
            );
            if let Some(&wout) = self.weights.get("output.weight") {
                self.launch_gemm(rocm, wout, self.sc.block_in, self.sc.block_in_q, self.sc.logits, head_b, cfg.vocab_size);
            }
        } else {
            self.launch_std_rms_norm(rocm, cfg, "output_norm.weight", res_head_src, self.sc.block_in, self.sc.block_in_q, head_b);
            if let Some(&wout) = self.weights.get("output.weight").or_else(|| self.weights.get("token_embd.weight")) {
                self.launch_gemm(rocm, wout, self.sc.block_in, self.sc.block_in_q, self.sc.logits, head_b, cfg.vocab_size);
            }
        }
        if (cfg.logit_scale - 1.0).abs() > 1e-7 || cfg.final_logit_softcap > 0.0 {
            let n = head_b * cfg.vocab_size;
            let mut lp = self.sc.logits;
            let mut ni = n as i32;
            let mut sc = cfg.logit_scale;
            let mut cap = cfg.final_logit_softcap;
            let mut ps: [*mut core::ffi::c_void; 4] = [
                &mut lp as *mut _ as *mut _,
                &mut ni as *mut _ as *mut _,
                &mut sc as *mut _ as *mut _,
                &mut cap as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.logit_scale_softcap, ((n as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
        }
    }

    unsafe fn launch_deltanet_layer(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        pre: &str,
        lkv: &LayerKvGpu,
        snap0: *mut core::ffi::c_void,
        snap1: *mut core::ffi::c_void,
        b_cnt: usize,
        snap0_b: i32,
        snap1_b: i32,
        snap_ring: *mut core::ffi::c_void,
        snap_ring_stride: i32,
        snap_ring_n: i32,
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
        let sr_c = if !snap_ring.is_null() { (snap_ring as *mut u8).add(lkv.snap_conv_off) as *mut _ } else { std::ptr::null_mut() };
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
            let mut srp = sr_c;
            let mut srs = snap_ring_stride;
            let mut srn = snap_ring_n;
            let mut ps: [*mut core::ffi::c_void; 15] = [
                &mut mp as *mut _ as *mut _, &mut cw as *mut _ as *mut _, &mut st as *mut _ as *mut _,
                &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _, &mut co as *mut _ as *mut _,
                &mut ms as *mut _ as *mut _, &mut cd as *mut _ as *mut _, &mut ks as *mut _ as *mut _,
                &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _, &mut s1b as *mut _ as *mut _,
                &mut srp as *mut _ as *mut _, &mut srs as *mut _ as *mut _, &mut srn as *mut _ as *mut _,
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
        let sr_s = if !snap_ring.is_null() { (snap_ring as *mut u8).add(lkv.snap_ssm_off) as *mut _ } else { std::ptr::null_mut() };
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
            let mut srp = sr_s;
            let mut srs = snap_ring_stride;
            let mut srn = snap_ring_n;
            let mut ps: [*mut core::ffi::c_void; 17] = [
                &mut co as *mut _ as *mut _, &mut dec as *mut _ as *mut _, &mut bet as *mut _ as *mut _,
                &mut st as *mut _ as *mut _, &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _,
                &mut out as *mut _ as *mut _,
                &mut cd as *mut _ as *mut _, &mut nki as *mut _ as *mut _, &mut nvi as *mut _ as *mut _,
                &mut hdi as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _,
                &mut s1b as *mut _ as *mut _,
                &mut srp as *mut _ as *mut _, &mut srs as *mut _ as *mut _, &mut srn as *mut _ as *mut _,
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

    unsafe fn launch_moe_layer(&self, rocm: &dyn StreamGpuDevice, cfg: &ModelConfig, pre: &str, b_cnt: usize) -> bool {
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
        let local_n_exp = if let Some(ep_base) = self.ep_exp_base {
            let total_pairs = (b_cnt * top_k) as i32;
            let mut ip = self.sc.exp_ids;
            let mut wp = self.sc.exp_w;
            let mut tp = total_pairs;
            let mut eb = ep_base as i32;
            let mut ec = self.ep_exp_count as i32;
            let mut ps: [*mut core::ffi::c_void; 5] = [
                &mut ip as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut tp as *mut _ as *mut _, &mut eb as *mut _ as *mut _, &mut ec as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.moe_remap_ep, ((total_pairs as u32) + 127) / 128, 1, 1, 128, 1, 1, 0, &mut ps);
            self.ep_exp_count
        } else {
            cfg.n_experts
        };
        // When b_cnt >= 2 and quantized, deduplicate active experts so EVERY unique expert
        // weight row is read ONCE (huge win on BOTH PCIe overflow layers and B=64 prefill!).
        let use_grouped = b_cnt >= 2
            && local_n_exp <= 256
            && matches!(wg.qtype, GgmlType::IQ4XS | GgmlType::Q4K | GgmlType::Q5K)
            && matches!(wd.qtype, GgmlType::Q4K | GgmlType::Q5K);
        if use_grouped {
            let total_pairs = (b_cnt * top_k) as i32;
            let max_u = (b_cnt * top_k).min(local_n_exp) as u32;
            {
                let mut ep = self.sc.exp_ids;
                let mut ue = self.sc.u_eids;
                let mut uo = self.sc.u_off;
                let mut up = self.sc.u_pairs;
                let mut uc = self.sc.u_cnt_dev;
                let mut ne = local_n_exp as i32;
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
        if self.shared_exp_enabled {
            if let (Some(&sg), Some(&su), Some(&sd)) = (
                self.weights.get(&format!("{}.ffn_gate_shexp.weight", pre)),
                self.weights.get(&format!("{}.ffn_up_shexp.weight", pre)),
                self.weights.get(&format!("{}.ffn_down_shexp.weight", pre)),
            ) {
                let sff = sg.rows;
                let ginp = self.weights.get(&format!("{}.ffn_gate_inp_shexp.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                if sg.qtype == GgmlType::Q8_0 && su.qtype == GgmlType::Q8_0 && sg.cols % 32 == 0 {
                    let mut gp = sg.ptr;
                    let mut up = su.ptr;
                    let mut xq = self.sc.block_in_q;
                    let mut gw = ginp;
                    let mut xi = self.sc.block_in;
                    let mut hp = self.sc.sh_h;
                    let mut gt = self.sc.sh_gate;
                    let mut ci = sg.cols as i32;
                    let mut ffi = sff as i32;
                    let mut bc = b_cnt as i32;
                    let mut ps: [*mut core::ffi::c_void; 10] = [
                        &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _, &mut xq as *mut _ as *mut _,
                        &mut gw as *mut _ as *mut _, &mut xi as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                        &mut gt as *mut _ as *mut _, &mut ci as *mut _ as *mut _, &mut ffi as *mut _ as *mut _,
                        &mut bc as *mut _ as *mut _,
                    ];
                    let gx = ((sff as u32) + 3) / 4 + if !ginp.is_null() { 1 } else { 0 };
                    let _ = rocm.raw_launch(self.k.shexp_gu_swiglu_q8_0, gx, b_cnt as u32, 1, 128, 1, 1, 0, &mut ps);
                    if !ginp.is_null() {
                        sh_gate_ptr = self.sc.sh_gate;
                    }
                } else {
                    self.launch_gemm(rocm, sg, self.sc.block_in, self.sc.block_in_q, self.sc.sh_g, b_cnt, sff);
                    self.launch_gemm(rocm, su, self.sc.block_in, self.sc.block_in_q, self.sc.sh_u, b_cnt, sff);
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
                }
                self.launch_quant(rocm, self.sc.sh_h, self.sc.sh_hq, b_cnt * sff);
                self.launch_gemm(rocm, sd, self.sc.sh_h, self.sc.sh_hq, self.sc.sh_out, b_cnt, cfg.n_embd);
                sh_out_ptr = self.sc.sh_out;
            }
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

    unsafe fn launch_argmax(&self, rocm: &dyn StreamGpuDevice, vocab: usize, b_cnt: usize, out_dev: *mut core::ffi::c_void) {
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
            let mut om: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut nbi = n_blk as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _,
                &mut oi as *mut _ as *mut _, &mut om as *mut _ as *mut _,
                &mut nbi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.argmax_stage2, b_cnt as u32, 1, 1, 32, 1, 1, 0, &mut ps);
        }
    }

    unsafe fn launch_argmax_with_margin(
        &self,
        rocm: &dyn StreamGpuDevice,
        vocab: usize,
        b_cnt: usize,
        out_dev: *mut core::ffi::c_void,
        margin_dev: *mut core::ffi::c_void,
    ) {
        let n_blk = ((vocab as u32) + 255) / 256;
        let n_blk = n_blk.min(256).max(1);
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
            let mut om = margin_dev;
            let mut nbi = n_blk as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _,
                &mut oi as *mut _ as *mut _, &mut om as *mut _ as *mut _,
                &mut nbi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.argmax_stage2, b_cnt as u32, 1, 1, 32, 1, 1, 0, &mut ps);
        }
    }

    unsafe fn launch_topk(
        &self,
        rocm: &dyn StreamGpuDevice,
        vocab: usize,
        b_cnt: usize,
        k: usize,
        out_dev: *mut core::ffi::c_void,
    ) -> Option<usize> {
        let n_blk = (vocab + TOPK_CHUNK_SZ - 1) / TOPK_CHUNK_SZ;
        if k == 0 || k > MAX_GPU_TOPK || n_blk == 0 || n_blk > MAX_TOPK_BLOCKS || b_cnt > MAX_LOGIT_B {
            return None;
        }
        let k_eff = k.min(vocab);
        let total_cands = n_blk * k_eff;
        {
            let mut lp = self.sc.logits;
            let mut pv = self.sc.topk_pv;
            let mut pi = self.sc.topk_pi;
            let mut vi = vocab as i32;
            let mut csz = TOPK_CHUNK_SZ as i32;
            let mut nbi = n_blk as i32;
            let mut ki = k_eff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut lp as *mut _ as *mut _, &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _,
                &mut vi as *mut _ as *mut _, &mut csz as *mut _ as *mut _, &mut nbi as *mut _ as *mut _,
                &mut ki as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.topk_stage1, n_blk as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        {
            let mut pv = self.sc.topk_pv;
            let mut pi = self.sc.topk_pi;
            let mut op = out_dev;
            let mut tc = total_cands as i32;
            let mut ki = k_eff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _, &mut op as *mut _ as *mut _,
                &mut tc as *mut _ as *mut _, &mut ki as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = rocm.raw_launch(self.k.topk_stage2, b_cnt as u32, 1, 1, 256, 1, 1, 0, &mut ps);
        }
        Some(k_eff)
    }

    /// Execute a trunk batch `[0..b_cnt)` starting at `pos0` inside `slot_id`.
    /// `emb_batch`: `[b_cnt * n_embd]`, `ple_batch`: `[b_cnt * ple_in_dim]` (empty if no PLE layer).
    /// Supports 1-sync `LogitMode::Argmax` (12B), `LogitMode::TopK(k)` (480B), and `LogitMode::Full`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_batch(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
    ) -> Result<TrunkBatchOut, String> {
        let _g = self.mu.lock().unwrap();
        self.forward_trunk_batch_unlocked(
            rocm, cfg, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now, 0, 0,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn forward_trunk_batch_tree(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        let _g = self.mu.lock().unwrap();
        self.forward_trunk_batch_unlocked(
            rocm, cfg, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now,
            tree_depths_packed, tree_anc_packed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_batch_unlocked(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        if b_cnt == 0 || b_cnt > MAX_BATCH || pos0 + b_cnt > self.slot_ctx {
            return Err(format!("invalid batch b_cnt={} pos0={} ctx={}", b_cnt, pos0, self.slot_ctx));
        }
        rocm.set_device_active();
        let sl = &self.slots[slot_id];
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;

        unsafe {
            self.ensure_and_sync_slot_pt(rocm, slot_id, pos0 + b_cnt)?;
            let (in_rslot, ple_dev) = self.stage_chunk_inputs(rocm, b_cnt, d, emb_batch, ple_batch);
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
            if cfg.embd_norm {
                self.launch_grouped_norm(rocm, self.sc.res_hc, std::ptr::null_mut(), self.sc.res_hc, d, 1, cfg.rms_eps, b_cnt);
            }

            let snap0 = if snap0_b >= 0 { self.snap_bufs[0] } else { std::ptr::null_mut() };
            let snap1 = if snap1_b >= 0 { self.snap_bufs[1] } else { std::ptr::null_mut() };
            // `snap1_b == -2` signals DFlash2 recurrent verification: capture snapshots `0..b_cnt-2` into `snap_ring_buf`.
            let (snap_ring, snap_ring_stride, snap_ring_n) = if snap1_b == -2 && b_cnt >= 2 {
                let (sr_p, sr_s, sr_cap) = self.snap_ring_snapshot();
                (sr_p, sr_s, sr_cap.min((b_cnt - 1) as i32))
            } else {
                (std::ptr::null_mut(), 0, 0)
            };

            for l in 0..cfg.n_layers {
                let pre = format!("blk.{}", l);
                if !cfg.arch.is_qwen4() {
                    self.launch_std_rms_norm(
                        rocm, cfg, &format!("{}.attn_norm.weight", pre),
                        self.sc.res_hc, self.sc.block_in, self.sc.block_in_q, b_cnt,
                    );
                    let pt = self.prof_start(rocm);
                    self.launch_std_attn_layer(rocm, cfg, l, &pre, slot_id, sl.pt_dev, pos0, b_cnt, tree_depths_packed, tree_anc_packed);
                    self.prof_end(rocm, pt, 3);
                    self.launch_std_post_attn_add(rocm, cfg, &pre, b_cnt);

                    let pf = self.prof_start(rocm);
                    let is_pcie = self.launch_std_pre_ffn_norm_and_ffn(rocm, cfg, &pre, b_cnt);
                    self.prof_end(rocm, pf, if is_pcie { 5 } else { 4 });
                    self.launch_std_post_ffn_add(rocm, cfg, &pre, b_cnt);
                    self.maybe_capture_dflash_tap(rocm, l, self.sc.res_hc, d, b_cnt);
                    continue;
                }
                let lkv = &sl.layers[l];

                // 1. Engram PLE
                if lkv.ple_conv_bytes > 0 && !ple_batch.is_empty() {
                    if let (Some(&wk), Some(&wv)) = (
                        self.weights.get(&format!("{}.ple_key.weight", pre)),
                        self.weights.get(&format!("{}.ple_value.weight", pre)),
                    ) {
                        let ps_t = self.prof_start(rocm);
                        let ple_in_dim = wk.cols;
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
                            let sr_p = if !snap_ring.is_null() { (snap_ring as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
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
                            let mut srp = sr_p;
                            let mut srs = snap_ring_stride;
                            let mut srn = snap_ring_n;
                            let mut ps: [*mut core::ffi::c_void; 16] = [
                                &mut gp as *mut _ as *mut _, &mut np as *mut _ as *mut _, &mut cwp as *mut _ as *mut _,
                                &mut st as *mut _ as *mut _, &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _,
                                &mut rhc as *mut _ as *mut _, &mut hcd as *mut _ as *mut _, &mut ks as *mut _ as *mut _,
                                &mut dil as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _,
                                &mut s1b as *mut _ as *mut _,
                                &mut srp as *mut _ as *mut _, &mut srs as *mut _ as *mut _, &mut srn as *mut _ as *mut _,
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
                    self.launch_full_attn_layer(rocm, cfg, l, &pre, sl.pt_dev, pos0, b_cnt, false);
                    self.prof_end(rocm, pt, 3);
                } else {
                    let pt = self.prof_start(rocm);
                    self.launch_deltanet_layer(rocm, cfg, &pre, lkv, snap0, snap1, b_cnt, snap0_b, snap1_b, snap_ring, snap_ring_stride, snap_ring_n);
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
                self.maybe_capture_dflash_tap_hc(rocm, l, self.sc.res_hc, d, hc, b_cnt);
            }
            self.finish_chunk_inputs(rocm, in_rslot, !ple_batch.is_empty());

            // Save hidden states for MTP (per-slot `h_verify_ptr` for decode verification so concurrent
            // slots never overwrite each other's pending MTP refresh states, plus `h_batch_dev` for prefill!)
            if record_h_batch {
                if b_cnt <= MAX_LOGIT_B && !sl.h_verify_ptr.is_null() {
                    let _ = rocm.raw_d2d_async(sl.h_verify_ptr, self.sc.res_hc, b_cnt * hc_dim * 4);
                } else {
                    let _ = rocm.raw_d2d_async(self.sc.h_batch_dev, self.sc.res_hc, b_cnt * hc_dim * 4);
                }
            }
            let last_h_src = (self.sc.res_hc as *const u8).add((b_cnt - 1) * hc_dim * 4) as *const _;
            let _ = rocm.raw_d2d_async(sl.h_trunk_ptr, last_h_src, hc_dim * 4);
            if copy_snap0_to_host && snap0_b >= 0 && !self.snap_prefill_host.is_null() && self.snap_total_bytes > 0 {
                let _ = rocm.raw_d2h_async(self.snap_prefill_host, self.snap_bufs[0], self.snap_total_bytes);
                *self.prefill_snap.lock().unwrap() = Some((slot_id, pos0 + snap0_b as usize + 1));
            }

            // Output head (only if requested)
            if logit_mode == LogitMode::None {
                if sync_now {
                    rocm.raw_stream_sync()?;
                }
                return Ok(TrunkBatchOut::default());
            }
            if !sync_now {
                return Ok(TrunkBatchOut::default());
            }
            let p_lm = self.prof_start(rocm);
            let res_head_src = if last_logit_only && b_cnt > 1 {
                (self.sc.res_hc as *mut u8).add((b_cnt - 1) * hc_dim * 4) as *mut _
            } else {
                self.sc.res_hc
            };
            let head_b = if last_logit_only { 1 } else { b_cnt };
            self.launch_output_head_proj(rocm, cfg, res_head_src, head_b);
            let eff_mode = match logit_mode {
                LogitMode::None => LogitMode::None,
                LogitMode::Argmax => {
                    self.launch_argmax(rocm, cfg.vocab_size, head_b, self.sc.argmax_out_dev);
                    LogitMode::Argmax
                }
                LogitMode::TopK(req_k) => {
                    if let Some(k_eff) = self.launch_topk(rocm, cfg.vocab_size, head_b, req_k, self.sc.topk_out_dev) {
                        LogitMode::TopK(k_eff)
                    } else {
                        let _ = rocm.raw_d2h_async(self.sc.logits_host, self.sc.logits, head_b * cfg.vocab_size * 4);
                        LogitMode::Full
                    }
                }
                LogitMode::Full => {
                    let _ = rocm.raw_d2h_async(self.sc.logits_host, self.sc.logits, head_b * cfg.vocab_size * 4);
                    LogitMode::Full
                }
            };
            self.prof_end(rocm, p_lm, 6);
            self.prof.lock().unwrap().calls += 1;

            rocm.raw_stream_sync()?;
            match eff_mode {
                LogitMode::None => Ok(TrunkBatchOut::default()),
                LogitMode::Argmax => {
                    let mut ids = vec![0u32; head_b];
                    std::ptr::copy_nonoverlapping(self.sc.argmax_out_host as *const u32, ids.as_mut_ptr(), head_b);
                    Ok(TrunkBatchOut { argmax_ids: ids, topk: Vec::new(), logits: Vec::new() })
                }
                LogitMode::TopK(k_eff) => {
                    let total_pairs = head_b * k_eff;
                    let src = std::slice::from_raw_parts(self.sc.topk_out_host as *const TopKPair, total_pairs);
                    let mut topk = Vec::with_capacity(head_b);
                    for b in 0..head_b {
                        let row = &src[b * k_eff..(b + 1) * k_eff];
                        topk.push(row.iter().map(|p| (p.id, p.val)).collect());
                    }
                    Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk, logits: Vec::new() })
                }
                LogitMode::Full => {
                    let n_el = head_b * cfg.vocab_size;
                    let mut logits = vec![0.0f32; n_el];
                    std::ptr::copy_nonoverlapping(self.sc.logits_host as *const f32, logits.as_mut_ptr(), n_el);
                    Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk: Vec::new(), logits })
                }
            }
        }
    }

    /// Run `blk.40` (MTP `nextn`) on 1+ queued `(emb, h_trunk, pos)` entries (e.g. KV refresh)
    /// and chain `n_draft` (1 or 2) greedy draft tokens + Draft-1 logit margin on GPU!
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn mtp_refresh_and_draft<F: FnOnce()>(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        refresh_embs: &[f32],    // [r_cnt * d]
        refresh_h_idx: &[usize], // indices into `sl.h_verify_ptr`
        refresh_pos0: usize,
        cur_emb: &[f32],         // [d]
        cur_pos: usize,          // MTP position (`trunk_pos - 1`)
        n_draft: usize,          // 1 or 2
        on_before_sync: F,
    ) -> Result<(Vec<u32>, f32), String> {
        let _g = self.mu.lock().unwrap();
        self.mtp_refresh_and_draft_unlocked(rocm, cfg, slot_id, refresh_embs, refresh_h_idx, refresh_pos0, cur_emb, cur_pos, n_draft, on_before_sync)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_refresh_and_draft_unlocked<F: FnOnce()>(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        refresh_embs: &[f32],
        refresh_h_idx: &[usize],
        refresh_pos0: usize,
        cur_emb: &[f32],
        cur_pos: usize,
        n_draft: usize,
        on_before_sync: F,
    ) -> Result<(Vec<u32>, f32), String> {
        let mut on_before_sync = Some(on_before_sync);
        if cfg.n_nextn_layers == 0 || n_draft == 0 {
            if let Some(cb) = on_before_sync.take() { cb(); }
            return Ok((Vec::new(), 0.0));
        }
        let mtp_l = cfg.n_layers;
        let pre = format!("blk.{}", mtp_l);
        if !self.weights.contains_key(&format!("{}.nextn.eh_proj.weight", pre)) {
            if let Some(cb) = on_before_sync.take() { cb(); }
            return Ok((Vec::new(), 0.0));
        }
        rocm.set_device_active();
        let sl = &self.slots[slot_id];
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;

        let p_mtp = self.prof_start(rocm);
        unsafe {
            let r_cnt = refresh_h_idx.len();
            let max_mtp_tok = (if r_cnt > 0 { refresh_pos0 + r_cnt } else { 0 })
                .max(cur_pos + n_draft.min(2))
                .min(self.slot_ctx);
            self.ensure_and_sync_slot_pt(rocm, slot_id, max_mtp_tok)?;

            // Optional KV refresh for previously accepted tokens (reads per-slot `sl.h_verify_ptr`!)
            if r_cnt > 0 && refresh_embs.len() == r_cnt * d && refresh_pos0 + r_cnt <= self.slot_ctx {
                let _ = self.stage_chunk_inputs(rocm, r_cnt, d, refresh_embs, &[]);
                let h_src_base = if !sl.h_verify_ptr.is_null() {
                    sl.h_verify_ptr as *const u8
                } else {
                    self.sc.h_batch_dev as *const u8
                };
                for (bi, &hi) in refresh_h_idx.iter().enumerate() {
                    let dst = (self.sc.mtp_h_in as *mut u8).add(bi * hc_dim * 4) as *mut _;
                    let src = h_src_base.add(hi * hc_dim * 4) as *const _;
                    let _ = rocm.raw_d2d_async(dst, src, hc_dim * 4);
                }
                self.launch_mtp_block(rocm, cfg, mtp_l, &pre, sl.pt_dev, self.sc.emb, self.sc.mtp_h_in, refresh_pos0, r_cnt, false, std::ptr::null_mut(), std::ptr::null_mut());
            }

            // Draft 1 using `cur_emb` and `sl.h_trunk_ptr` + zero-sync Draft-1 logit margin at `draft_out_dev + 8`!
            let _ = self.stage_chunk_inputs(rocm, 1, d, cur_emb, &[]);
            let gate_d2 = self.mtp_p_min > 0.0 && n_draft >= 2 && cur_pos + 2 < self.slot_ctx;
            let d1_margin_dev = (self.sc.draft_out_dev as *mut u8).add(8) as *mut _;
            self.launch_mtp_block(rocm, cfg, mtp_l, &pre, sl.pt_dev, self.sc.emb, sl.h_trunk_ptr, cur_pos, 1, true, self.sc.draft_out_dev, d1_margin_dev);

            let want_d2 = if n_draft >= 2 && cur_pos + 2 < self.slot_ctx {
                if gate_d2 {
                    if let Some(k_eff) = self.launch_topk(rocm, cfg.vocab_size, 1, 16, self.sc.topk_out_dev) {
                        if let Some(cb) = on_before_sync.take() { cb(); }
                        rocm.raw_stream_sync()?;
                        let pairs = std::slice::from_raw_parts(self.sc.topk_out_host as *const TopKPair, k_eff);
                        let mx = pairs[0].val;
                        let sum: f32 = pairs.iter().map(|p| (p.val - mx).exp()).sum();
                        let p0 = if sum > 0.0 { 1.0 / sum } else { 1.0 };
                        p0 >= self.mtp_p_min
                    } else {
                        true
                    }
                } else {
                    true
                }
            } else {
                false
            };

            // Draft 2 chained 100% on GPU from `*draft_out_dev` + `mtp_res_hc` (zero host sync!)
            let actual_draft = if want_d2 {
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
                    self.launch_mtp_block(rocm, cfg, mtp_l, &pre, sl.pt_dev, self.sc.emb, self.sc.mtp_res_hc, cur_pos + 1, 1, true, d2_out, std::ptr::null_mut());
                    2usize
                } else {
                    1usize
                }
            } else {
                1usize
            };

            self.prof_end(rocm, p_mtp, 7);
            if let Some(cb) = on_before_sync.take() { cb(); }
            rocm.raw_stream_sync()?;
            let mut out = vec![0u32; actual_draft];
            std::ptr::copy_nonoverlapping(self.sc.draft_out_host as *const u32, out.as_mut_ptr(), actual_draft);
            let d1_margin = *((self.sc.draft_out_host as *const u8).add(8) as *const f32);
            Ok((out, if d1_margin.is_finite() { d1_margin } else { 10.0 }))
        }
    }

    /// Populate `blk.40` KV + QSA cache over prefill positions `pos0 .. pos0 + b_cnt`.
    #[allow(dead_code)]
    pub fn mtp_prefill_kv(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        embs: &[f32], // [b_cnt * d], already shifted (`prompt[p+1]`)
        pos0: usize,
        b_cnt: usize,
    ) -> Result<(), String> {
        let _g = self.mu.lock().unwrap();
        self.mtp_prefill_kv_unlocked(rocm, cfg, slot_id, embs, pos0, b_cnt)
    }

    fn mtp_prefill_kv_unlocked(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        embs: &[f32],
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
        rocm.set_device_active();
        let sl = &self.slots[slot_id];
        let d = cfg.n_embd;
        unsafe {
            self.ensure_and_sync_slot_pt(rocm, slot_id, pos0 + b_cnt)?;
            let _ = self.stage_chunk_inputs(rocm, b_cnt, d, embs, &[]);
            self.launch_mtp_block(rocm, cfg, mtp_l, &pre, sl.pt_dev, self.sc.emb, self.sc.h_batch_dev, pos0, b_cnt, false, std::ptr::null_mut(), std::ptr::null_mut());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_mtp_block(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        layer_idx: usize,
        pre: &str,
        pt_dev: *mut core::ffi::c_void,
        emb_ptr: *mut core::ffi::c_void,
        h_ptr: *mut core::ffi::c_void,
        pos0: usize,
        b_cnt: usize,
        emit_tok: bool,
        tok_out_dev: *mut core::ffi::c_void,
        margin_out_dev: *mut core::ffi::c_void,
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
        self.launch_full_attn_layer(rocm, cfg, layer_idx, pre, pt_dev, pos0, b_cnt, !emit_tok);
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
                self.launch_argmax_with_margin(rocm, cfg.vocab_size, 1, tok_out_dev, margin_out_dev);
            }
        }
    }

    pub fn free_all(&mut self, rocm: &dyn StreamGpuDevice) {
        rocm.set_device_active();
        for b in self.owned_bufs.drain(..) {
            rocm.free_weight_buf(b);
        }
        for lp in &self.shared_layers {
            rocm.raw_free_dev(lp.k_pool_ptr);
            rocm.raw_free_dev(lp.v_pool_ptr);
            rocm.raw_free_dev(lp.idx_pool_ptr);
            rocm.raw_free_host(lp.idx_raw_host);
        }
        for sl in &self.slots {
            for l in &sl.layers {
                rocm.raw_free_dev(l.ssm_ptr);
                rocm.raw_free_dev(l.conv_ptr);
                rocm.raw_free_dev(l.ple_conv_ptr);
            }
            rocm.raw_free_dev(sl.h_trunk_ptr);
            rocm.raw_free_dev(sl.h_verify_ptr);
            rocm.raw_free_dev(sl.pt_dev);
            rocm.raw_free_host(sl.pt_host);
        }
        rocm.raw_free_dev(self.snap_bufs[0]);
        rocm.raw_free_dev(self.snap_bufs[1]);
        {
            let mut sg = self.snap_ring_buf.lock().unwrap();
            if !sg.0.is_null() {
                rocm.raw_free_dev(sg.0);
                *sg = (std::ptr::null_mut(), 0);
            }
        }
        rocm.raw_free_dev(self.layer_kv_descs_dev);
        rocm.raw_free_host(self.snap_prefill_host);
        self.snap_prefill_host = std::ptr::null_mut();
        let s = &self.sc;
        for p in [
            s.emb, s.res_hc, s.arena, s.q_arena, s.xq, s.lo_inj, s.lo_act, s.inject,
            s.block_in, s.block_in_q, s.block_out, s.dn_ba, s.dn_decay, s.dn_beta,
            s.router, s.exp_ids, s.exp_w, s.u_eids, s.u_off, s.u_pairs, s.u_cnt_dev,
            s.sh_gate, s.mtp_e_norm, s.mtp_res_hc, s.h_batch_dev, s.logits, s.argmax_pv,
            s.argmax_pi, s.topk_pv, s.topk_pi, s.draft_tok_dev,
        ] {
            rocm.raw_free_dev(p);
        }
        for hp in [
            s.emb_host, s.ple_emb_host, s.logits_host,
            s.argmax_out_host, s.topk_out_host, s.draft_out_host,
        ] {
            rocm.raw_free_host(hp);
        }
        if let Some(a) = self.ev_a { rocm.raw_event_destroy(a); }
        if let Some(b) = self.ev_b { rocm.raw_event_destroy(b); }
        for ev in self.ev_in_done {
            if !ev.is_null() { rocm.raw_event_destroy(ev); }
        }
        rocm.module_unload(self.module);
        self.module = std::ptr::null_mut();
    }
}

impl<'a> DecodeStepGuard<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_refresh_and_draft<F: FnOnce()>(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        refresh_embs: &[f32],
        refresh_h_idx: &[usize],
        refresh_pos0: usize,
        cur_emb: &[f32],
        cur_pos: usize,
        n_draft: usize,
        on_before_sync: F,
    ) -> Result<(Vec<u32>, f32), String> {
        self.plan.mtp_refresh_and_draft_unlocked(
            rocm, cfg, slot_id, refresh_embs, refresh_h_idx, refresh_pos0, cur_emb, cur_pos, n_draft, on_before_sync,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_batch(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
    ) -> Result<TrunkBatchOut, String> {
        self.plan.forward_trunk_batch_unlocked(
            rocm, cfg, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now, 0, 0,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn forward_trunk_batch_tree(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        self.plan.forward_trunk_batch_unlocked(
            rocm, cfg, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now,
            tree_depths_packed, tree_anc_packed,
        )
    }

    #[allow(dead_code)]
    pub fn compact_tree_kv_and_taps(&self, rocm: &dyn StreamGpuDevice, slot_id: usize, pos0: usize, accepted_b: &[usize]) {
        self.plan.compact_tree_kv_and_taps_unlocked(rocm, slot_id, pos0, accepted_b);
    }

    #[allow(dead_code)]
    pub fn restore_gpu_snap_ring(&self, rocm: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        self.plan.restore_gpu_snap_ring_unlocked(rocm, sid, snap_idx);
    }

    #[allow(dead_code)]
    pub fn restore_gpu_snap(&self, rocm: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        self.plan.restore_gpu_snap_unlocked(rocm, sid, snap_idx);
    }

    #[allow(dead_code)]
    pub fn set_last_h_from_batch(&self, rocm: &dyn StreamGpuDevice, sid: usize, batch_idx: usize) {
        self.plan.set_last_h_from_batch_unlocked(rocm, sid, batch_idx);
    }
}

impl<'a> PrefillChunkGuard<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_batch(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
    ) -> Result<TrunkBatchOut, String> {
        self.plan.forward_trunk_batch_unlocked(
            rocm, cfg, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now, 0, 0,
        )
    }

    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn forward_trunk_batch_tree(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        self.plan.forward_trunk_batch_unlocked(
            rocm, cfg, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now,
            tree_depths_packed, tree_anc_packed,
        )
    }

    #[allow(dead_code)]
    pub fn compact_tree_kv_and_taps(&self, rocm: &dyn StreamGpuDevice, slot_id: usize, pos0: usize, accepted_b: &[usize]) {
        self.plan.compact_tree_kv_and_taps_unlocked(rocm, slot_id, pos0, accepted_b);
    }

    pub fn mtp_prefill_kv(
        &self,
        rocm: &dyn StreamGpuDevice,
        cfg: &ModelConfig,
        slot_id: usize,
        embs: &[f32],
        pos0: usize,
        b_cnt: usize,
    ) -> Result<(), String> {
        self.plan.mtp_prefill_kv_unlocked(rocm, cfg, slot_id, embs, pos0, b_cnt)
    }
}

// ===========================================================================
// Dual-GPU Homogeneous Engine: `Tp2StreamPlan` (Intra-Layer TP=2 / EP=2) +
// `Pp2StreamPlan` (Balanced 2-Stage Pipeline) + `Auto` Interconnect Micro-Probe
// ===========================================================================

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

pub fn quant_col_split_align(qtype: GgmlType) -> usize {
    match qtype {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 1,
        _ => {
            let be = qtype.block_elements().max(1);
            (be / gcd_usize(be, 32)) * 32
        }
    }
}

fn slice_row_ranges(raw: &[u8], qtype: GgmlType, cols: usize, ranges: &[(usize, usize)]) -> Vec<u8> {
    let rb = qtype.row_bytes(cols);
    let total_rows: usize = ranges.iter().map(|&(_, len)| len).sum();
    let mut out = Vec::with_capacity(total_rows * rb);
    for &(start, len) in ranges {
        let s = start * rb;
        let e = (start + len) * rb;
        out.extend_from_slice(&raw[s..e]);
    }
    out
}

fn slice_col_ranges(
    raw: &[u8],
    qtype: GgmlType,
    cols: usize,
    rows: usize,
    col_ranges: &[(usize, usize)],
) -> Vec<u8> {
    let rb_full = qtype.row_bytes(cols);
    let be = qtype.block_elements().max(1);
    let bb = qtype.block_bytes().max(1);
    let new_cols: usize = col_ranges.iter().map(|&(_, len)| len).sum();
    let rb_new = qtype.row_bytes(new_cols);
    let mut out = Vec::with_capacity(rows * rb_new);
    for r in 0..rows {
        let row_src = &raw[r * rb_full..(r + 1) * rb_full];
        for &(c_start, c_len) in col_ranges {
            let bs = (c_start / be) * bb;
            let bl = (c_len / be) * bb;
            out.extend_from_slice(&row_src[bs..bs + bl]);
        }
    }
    out
}

fn deltanet_rank_hv_ranges(nk: usize, nv: usize, rank: usize) -> Vec<(usize, usize)> {
    let nk_h = nk / 2;
    let groups = nv / nk;
    (0..groups).map(|g| (g * nk + rank * nk_h, nk_h)).collect()
}

fn split_deltanet_ssm_state(full: &[f32], nk: usize, nv: usize, hd: usize, rank: usize) -> Vec<f32> {
    let h_elems = hd * hd;
    let mut out = Vec::with_capacity((nv / 2) * h_elems);
    for (start, len) in deltanet_rank_hv_ranges(nk, nv, rank) {
        for hv in start..start + len {
            let off = hv * h_elems;
            out.extend_from_slice(&full[off..off + h_elems]);
        }
    }
    out
}

fn merge_deltanet_ssm_state(dst: &mut [f32], part: &[f32], nk: usize, nv: usize, hd: usize, rank: usize) {
    let h_elems = hd * hd;
    let mut src_off = 0usize;
    for (start, len) in deltanet_rank_hv_ranges(nk, nv, rank) {
        for hv in start..start + len {
            let dst_off = hv * h_elems;
            if dst_off + h_elems <= dst.len() && src_off + h_elems <= part.len() {
                dst[dst_off..dst_off + h_elems].copy_from_slice(&part[src_off..src_off + h_elems]);
            }
            src_off += h_elems;
        }
    }
}

fn split_deltanet_conv_state(
    full: &[f32],
    nk: usize,
    nv: usize,
    hd: usize,
    ks: usize,
    rank: usize,
) -> Vec<f32> {
    let hist = ks.saturating_sub(1);
    let qk_dim = nk * hd;
    let nk_h = nk / 2;
    let mut out = Vec::with_capacity(((nk_h * 2 + nv / 2) * hd) * hist);
    let mut push_ch = |c0: usize, clen: usize| {
        let s = c0 * hist;
        let e = (c0 + clen) * hist;
        out.extend_from_slice(&full[s..e]);
    };
    push_ch(rank * nk_h * hd, nk_h * hd);
    push_ch(qk_dim + rank * nk_h * hd, nk_h * hd);
    for (start, len) in deltanet_rank_hv_ranges(nk, nv, rank) {
        push_ch(2 * qk_dim + start * hd, len * hd);
    }
    out
}

fn merge_deltanet_conv_state(
    dst: &mut [f32],
    part: &[f32],
    nk: usize,
    nv: usize,
    hd: usize,
    ks: usize,
    rank: usize,
) {
    let hist = ks.saturating_sub(1);
    let qk_dim = nk * hd;
    let nk_h = nk / 2;
    let mut src_off = 0usize;
    let mut pull_ch = |c0: usize, clen: usize| {
        let s = c0 * hist;
        let n = clen * hist;
        if s + n <= dst.len() && src_off + n <= part.len() {
            dst[s..s + n].copy_from_slice(&part[src_off..src_off + n]);
        }
        src_off += n;
    };
    pull_ch(rank * nk_h * hd, nk_h * hd);
    pull_ch(qk_dim + rank * nk_h * hd, nk_h * hd);
    for (start, len) in deltanet_rank_hv_ranges(nk, nv, rank) {
        pull_ch(2 * qk_dim + start * hd, len * hd);
    }
}

fn tensor_needed_for_shard(name: &str, n_layers: usize, n_nextn_layers: usize, shard: ShardSpec, tied_output: bool) -> bool {
    if name == "token_embd.weight" && n_nextn_layers == 0 && !tied_output {
        return false;
    }
    match shard {
        ShardSpec::Full => true,
        ShardSpec::TpRank { shared_enabled, .. } => {
            if !shared_enabled && name.contains("shexp") {
                return false;
            }
            true
        }
        ShardSpec::PpStage { layer_start, layer_end, has_mtp, has_head } => {
            if let Some(rest) = name.strip_prefix("blk.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(idx) = rest[..dot].parse::<usize>() {
                        if idx >= n_layers {
                            return has_mtp;
                        }
                        return idx >= layer_start && idx < layer_end;
                    }
                }
            }
            if name == "token_embd.weight" {
                return has_mtp || (tied_output && has_head);
            }
            has_head
        }
    }
}

fn shard_tensor_bytes(
    name: &str,
    raw: &[u8],
    ti: &TensorInfo,
    full_cfg: &ModelConfig,
    shard: ShardSpec,
    tied_output: bool,
) -> (Option<Vec<u8>>, usize, usize, GgmlType) {
    let ShardSpec::TpRank {
        rank,
        n_heads_local,
        n_kv_local,
        kv_replicated,
        nk_local,
        nv_local,
        moe_ep,
        ep_base,
        ep_count,
        shared_enabled,
        shared_split,
        vocab_offset,
        vocab_local,
    } = shard else {
        return (None, ti.cols(), ti.rows(), ti.qtype);
    };
    let _ = (n_heads_local, n_kv_local, nk_local, nv_local);
    let cols = ti.cols();
    let rows = ti.rows();
    let qt = ti.qtype;

    if name == "output.weight" || (tied_output && full_cfg.n_nextn_layers == 0 && name == "token_embd.weight") {
        let out = slice_row_ranges(raw, qt, cols, &[(vocab_offset, vocab_local)]);
        return (Some(out), cols, vocab_local, qt);
    }
    if !name.starts_with("blk.") {
        return (None, cols, rows, qt);
    }

    let suffix = name.split_once('.').and_then(|(_, r)| r.split_once('.')).map(|(_, s)| s).unwrap_or("");
    let nk = full_cfg.ssm_group_count;
    let nv = full_cfg.ssm_time_step_rank;
    let hd_s = full_cfg.ssm_state_size;
    let qk_dim = nk * hd_s;
    let v_dim = nv * hd_s;
    let conv_dim = 2 * qk_dim + v_dim;

    match suffix {
        "attn_q.weight" | "attn_gate.weight" => {
            let half = rows / 2;
            let out = slice_row_ranges(raw, qt, cols, &[(rank * half, half)]);
            (Some(out), cols, half, qt)
        }
        "attn_q.bias" => {
            let total = cols * rows;
            let half = total / 2;
            let eb = qt.row_bytes(1).max(2);
            let s = rank * half * eb;
            let e = s + half * eb;
            if e <= raw.len() {
                (Some(raw[s..e].to_vec()), half, 1, qt)
            } else {
                (None, cols, rows, qt)
            }
        }
        "attn_k.weight" | "attn_v.weight" => {
            if kv_replicated {
                (None, cols, rows, qt)
            } else {
                let half = rows / 2;
                let out = slice_row_ranges(raw, qt, cols, &[(rank * half, half)]);
                (Some(out), cols, half, qt)
            }
        }
        "attn_k.bias" | "attn_v.bias" => {
            if kv_replicated {
                (None, cols, rows, qt)
            } else {
                let total = cols * rows;
                let half = total / 2;
                let eb = qt.row_bytes(1).max(2);
                let s = rank * half * eb;
                let e = s + half * eb;
                if e <= raw.len() {
                    (Some(raw[s..e].to_vec()), half, 1, qt)
                } else {
                    (None, cols, rows, qt)
                }
            }
        }
        "attn_output.weight" | "attn_out.weight" => {
            let half = cols / 2;
            let out = slice_col_ranges(raw, qt, cols, rows, &[(rank * half, half)]);
            (Some(out), half, rows, qt)
        }
        "ffn_gate_up.weight" => {
            let full_ff = rows / 2;
            let half_ff = full_ff / 2;
            let out = slice_row_ranges(raw, qt, cols, &[(rank * half_ff, half_ff), (full_ff + rank * half_ff, half_ff)]);
            (Some(out), cols, 2 * half_ff, qt)
        }
        "ffn_gate.weight" | "ffn_up.weight" => {
            let half_ff = rows / 2;
            let out = slice_row_ranges(raw, qt, cols, &[(rank * half_ff, half_ff)]);
            (Some(out), cols, half_ff, qt)
        }
        "ffn_down.weight" => {
            let half_ff = cols / 2;
            let out = slice_col_ranges(raw, qt, cols, rows, &[(rank * half_ff, half_ff)]);
            (Some(out), half_ff, rows, qt)
        }
        "attn_qkv_gate.weight" | "attn_qkv_z.weight" => {
            let nk_h = nk / 2;
            let mut ranges = Vec::with_capacity(2 + 2 * (nv / nk));
            ranges.push((rank * nk_h * hd_s, nk_h * hd_s));
            ranges.push((qk_dim + rank * nk_h * hd_s, nk_h * hd_s));
            let hv_rs = deltanet_rank_hv_ranges(nk, nv, rank);
            for &(s, l) in &hv_rs {
                ranges.push((2 * qk_dim + s * hd_s, l * hd_s));
            }
            for &(s, l) in &hv_rs {
                ranges.push((conv_dim + s * hd_s, l * hd_s));
            }
            let new_rows: usize = ranges.iter().map(|&(_, l)| l).sum();
            let out = slice_row_ranges(raw, qt, cols, &ranges);
            (Some(out), cols, new_rows, qt)
        }
        "ssm_conv1d.weight" => {
            let nk_h = nk / 2;
            let mut ranges = Vec::with_capacity(2 + (nv / nk));
            ranges.push((rank * nk_h * hd_s, nk_h * hd_s));
            ranges.push((qk_dim + rank * nk_h * hd_s, nk_h * hd_s));
            for (s, l) in deltanet_rank_hv_ranges(nk, nv, rank) {
                ranges.push((2 * qk_dim + s * hd_s, l * hd_s));
            }
            let new_rows: usize = ranges.iter().map(|&(_, l)| l).sum();
            let out = slice_row_ranges(raw, qt, cols, &ranges);
            (Some(out), cols, new_rows, qt)
        }
        "ssm_beta_alpha.weight" | "ssm_ba.weight" => {
            let hv_rs = deltanet_rank_hv_ranges(nk, nv, rank);
            let mut ranges = Vec::with_capacity(2 * hv_rs.len());
            for &(s, l) in &hv_rs {
                ranges.push((s, l));
            }
            for &(s, l) in &hv_rs {
                ranges.push((nv + s, l));
            }
            let new_rows: usize = ranges.iter().map(|&(_, l)| l).sum();
            let out = slice_row_ranges(raw, qt, cols, &ranges);
            (Some(out), cols, new_rows, qt)
        }
        "ssm_a" | "ssm_dt.bias" => {
            let elem_b = qt.row_bytes(1).max(4);
            let hv_rs = deltanet_rank_hv_ranges(nk, nv, rank);
            let new_cols: usize = hv_rs.iter().map(|&(_, l)| l).sum();
            let mut out = Vec::with_capacity(new_cols * elem_b);
            for (s, l) in hv_rs {
                out.extend_from_slice(&raw[s * elem_b..(s + l) * elem_b]);
            }
            (Some(out), new_cols, rows, qt)
        }
        "ssm_out.weight" => {
            let col_rs: Vec<(usize, usize)> = deltanet_rank_hv_ranges(nk, nv, rank)
                .into_iter()
                .map(|(s, l)| (s * hd_s, l * hd_s))
                .collect();
            let new_cols: usize = col_rs.iter().map(|&(_, l)| l).sum();
            let out = slice_col_ranges(raw, qt, cols, rows, &col_rs);
            (Some(out), new_cols, rows, qt)
        }
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
            let n_exp = ti.dims.get(2).copied().unwrap_or(1);
            let exp_bytes = rows * qt.row_bytes(cols);
            if moe_ep {
                let s = ep_base * exp_bytes;
                let e = (ep_base + ep_count) * exp_bytes;
                (Some(raw[s..e].to_vec()), cols, rows, qt)
            } else {
                let half_ff = rows / 2;
                let rb = qt.row_bytes(cols);
                let mut out = Vec::with_capacity(n_exp * half_ff * rb);
                for ex in 0..n_exp {
                    let base = ex * exp_bytes + rank * half_ff * rb;
                    out.extend_from_slice(&raw[base..base + half_ff * rb]);
                }
                (Some(out), cols, half_ff, qt)
            }
        }
        "ffn_down_exps.weight" => {
            let n_exp = ti.dims.get(2).copied().unwrap_or(1);
            let exp_bytes = rows * qt.row_bytes(cols);
            if moe_ep {
                let s = ep_base * exp_bytes;
                let e = (ep_base + ep_count) * exp_bytes;
                (Some(raw[s..e].to_vec()), cols, rows, qt)
            } else {
                let half_ff = cols / 2;
                let mut out = Vec::with_capacity(n_exp * rows * qt.row_bytes(half_ff));
                for ex in 0..n_exp {
                    let es = &raw[ex * exp_bytes..(ex + 1) * exp_bytes];
                    let part = slice_col_ranges(es, qt, cols, rows, &[(rank * half_ff, half_ff)]);
                    out.extend_from_slice(&part);
                }
                (Some(out), half_ff, rows, qt)
            }
        }
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => {
            if !moe_ep && shared_enabled && shared_split && rows >= 2 && rows % 2 == 0 {
                let half_ff = rows / 2;
                let out = slice_row_ranges(raw, qt, cols, &[(rank * half_ff, half_ff)]);
                (Some(out), cols, half_ff, qt)
            } else {
                (None, cols, rows, qt)
            }
        }
        "ffn_down_shexp.weight" => {
            if !moe_ep && shared_enabled && shared_split && cols >= 2 && cols % 2 == 0 && (cols / 2) % quant_col_split_align(qt) == 0 {
                let half_ff = cols / 2;
                let out = slice_col_ranges(raw, qt, cols, rows, &[(rank * half_ff, half_ff)]);
                (Some(out), half_ff, rows, qt)
            } else {
                (None, cols, rows, qt)
            }
        }
        _ => (None, cols, rows, qt),
    }
}

const TP_RING_SLOTS: usize = 16;
const TP_EV_RING: usize = 192;

pub struct Tp2StreamPlan {
    ranks: [GpuStreamPlan; 2],
    full_cfg: ModelConfig,
    p2p_ok: bool,
    ring_bytes: usize,
    ring_slot_bytes: usize,
    // Portable host-mapped fallback ring OR P2P peer-DMA staging buffers
    ring_host: [*mut core::ffi::c_void; 2],
    ring_own_dev: [*mut core::ffi::c_void; 2],
    ring_peer_view: [*mut core::ffi::c_void; 2], // dev[r] pointer to ring[1-r] (for !p2p) OR local DMA recv buf (for p2p)
    // Events for deadlock-free single-sync pipelined All-Reduce
    ev_ready: [[*mut core::ffi::c_void; TP_EV_RING]; 2],
    ev_done: [[*mut core::ffi::c_void; TP_EV_RING]; 2],
    // MTP Draft-1 token bridge (4B) + argmax partial merge buffers
    mtp_tok_host: *mut core::ffi::c_void,
    mtp_tok_d0: *mut core::ffi::c_void,
    mtp_tok_d1: *mut core::ffi::c_void,
    ev_mtp_tok: *mut core::ffi::c_void,
    pv1_host: *mut core::ffi::c_void,
    pv1_d0: *mut core::ffi::c_void,
    pv1_d1: *mut core::ffi::c_void,
    pi1_host: *mut core::ffi::c_void,
    pi1_d0: *mut core::ffi::c_void,
    pi1_d1: *mut core::ffi::c_void,
    ev_logits: *mut core::ffi::c_void,
    v0_count: usize,
    moe_ep: bool,
    bf16_ar: bool,
    q8_ar: bool,
    ar_seq: std::cell::Cell<usize>,
    decode_waiters: AtomicUsize,
    pub vram_used_bytes: u64,
    pub mapped_used_bytes: u64,
    mu: Mutex<()>,
}

unsafe impl Send for Tp2StreamPlan {}
unsafe impl Sync for Tp2StreamPlan {}

pub struct Pp2StreamPlan {
    stage0: GpuStreamPlan,
    stage1: GpuStreamPlan,
    p2p_ok: bool,
    handoff_bytes: usize,
    handoff_host: *mut core::ffi::c_void,
    handoff_d0: *mut core::ffi::c_void,
    handoff_d1: *mut core::ffi::c_void,
    ev_handoff: *mut core::ffi::c_void,
    ev_handoff_done: *mut core::ffi::c_void,
    decode_waiters: AtomicUsize,
    pub vram_used_bytes: u64,
    pub mapped_used_bytes: u64,
}

unsafe impl Send for Pp2StreamPlan {}
unsafe impl Sync for Pp2StreamPlan {}

pub enum DualStreamPlan {
    Tp2(Box<Tp2StreamPlan>),
    Pp2(Box<Pp2StreamPlan>),
}

impl DualStreamPlan {
    pub fn mode_tag(&self) -> &'static str {
        match self {
            Self::Tp2(_) => "tp2",
            Self::Pp2(_) => "pp2",
        }
    }

    pub fn vram_used_bytes(&self) -> u64 {
        match self {
            Self::Tp2(t) => t.vram_used_bytes,
            Self::Pp2(p) => p.vram_used_bytes,
        }
    }

    pub fn mapped_used_bytes(&self) -> u64 {
        match self {
            Self::Tp2(t) => t.mapped_used_bytes,
            Self::Pp2(p) => p.mapped_used_bytes,
        }
    }

    pub fn mtp_d2_margin(&self) -> f32 {
        match self {
            Self::Tp2(t) => t.ranks[0].mtp_d2_margin,
            Self::Pp2(p) => p.stage1.mtp_d2_margin,
        }
    }

    pub fn min_swa_chunk_limit(&self) -> usize {
        match self {
            Self::Tp2(t) => t.ranks[0].min_swa_chunk_limit(),
            Self::Pp2(p) => p.stage0.min_swa_chunk_limit().min(p.stage1.min_swa_chunk_limit()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_build(
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        gguf: &GgufModelFile,
        cfg: &ModelConfig,
        n_slots: usize,
        slot_ctx: usize,
        total_ctx: usize,
        unified_kv: bool,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
        n_cpu_moe: usize,
        requested_mode: crate::hybrid::MultiGpuMode,
    ) -> Result<Self, String> {
        if !cfg.arch.is_qwen4() && !cfg.arch.is_muse_glimmer() {
            return Err("unsupported dual-gpu stream arch".to_string());
        }
        let p2p_01 = dev0.try_enable_peer_access(dev1);
        let p2p_10 = dev1.try_enable_peer_access(dev0);
        let p2p_ok = p2p_01 && p2p_10;

        let chosen_tp = match requested_mode {
            crate::hybrid::MultiGpuMode::Tp => can_run_tp2(gguf, cfg),
            crate::hybrid::MultiGpuMode::Pp | crate::hybrid::MultiGpuMode::Off => false,
            crate::hybrid::MultiGpuMode::Auto => {
                if !can_run_tp2(gguf, cfg) {
                    false
                } else {
                    let ar80_ms = probe_dual_allreduce_ms(dev0, dev1, p2p_ok, cfg.n_embd);
                    let est_token_ar_ms = ar80_ms * ((cfg.n_layers * 2) as f64 / 80.0).max(0.5);
                    eprintln!(
                        "ferrum-multi-gpu: auto interconnect probe p2p={} ar80={:.2}ms est_token_ar({}x)={:.2}ms",
                        p2p_ok,
                        ar80_ms,
                        cfg.n_layers * 2,
                        est_token_ar_ms
                    );
                    est_token_ar_ms < 12.0
                }
            }
        };

        if chosen_tp {
            match Tp2StreamPlan::try_build(
                dev0, dev1, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
                vram_reserve_mb, n_cpu_moe, p2p_ok,
            ) {
                Ok(tp) => return Ok(Self::Tp2(Box::new(tp))),
                Err(e) => {
                    if requested_mode == crate::hybrid::MultiGpuMode::Tp {
                        eprintln!("ferrum-multi-gpu: TP=2 fallback to PP=2 ({})", e);
                    }
                }
            }
        }
        let pp = Pp2StreamPlan::try_build(
            dev0, dev1, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
            vram_reserve_mb, n_cpu_moe, p2p_ok,
        )?;
        Ok(Self::Pp2(Box::new(pp)))
    }

    pub fn free_all(&mut self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice) {
        match self {
            Self::Tp2(t) => t.free_all(dev0, dev1),
            Self::Pp2(p) => p.free_all(dev0, dev1),
        }
    }

    pub fn take_evicted_caps(&self) -> Vec<(usize, usize)> {
        match self {
            Self::Tp2(t) => t.ranks[0].take_evicted_caps(),
            Self::Pp2(p) => {
                let mut v = p.stage0.take_evicted_caps();
                for (sid, cap) in p.stage1.take_evicted_caps() {
                    if let Some(ex) = v.iter_mut().find(|x| x.0 == sid) {
                        ex.1 = ex.1.min(cap);
                    } else {
                        v.push((sid, cap));
                    }
                }
                v
            }
        }
    }

    pub fn on_slot_acquired(&self, sid: usize, reuse_tokens: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].on_slot_acquired(sid, reuse_tokens);
                t.ranks[1].on_slot_acquired(sid, reuse_tokens);
            }
            Self::Pp2(p) => {
                p.stage0.on_slot_acquired(sid, reuse_tokens);
                p.stage1.on_slot_acquired(sid, reuse_tokens);
            }
        }
    }

    pub fn on_slot_released(&self, sid: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].on_slot_released(sid);
                t.ranks[1].on_slot_released(sid);
            }
            Self::Pp2(p) => {
                p.stage0.on_slot_released(sid);
                p.stage1.on_slot_released(sid);
            }
        }
    }

    pub fn yield_to_decode_waiters(&self) {
        let w = match self {
            Self::Tp2(t) => t.decode_waiters.load(Ordering::Acquire),
            Self::Pp2(p) => p.decode_waiters.load(Ordering::Acquire),
        };
        if w > 0 {
            std::thread::yield_now();
            std::thread::sleep(std::time::Duration::from_micros(250));
        }
    }

    pub fn reset_slot_state(&self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice, sid: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].reset_slot_state(dev0, sid);
                t.ranks[1].reset_slot_state(dev1, sid);
            }
            Self::Pp2(p) => {
                p.stage0.reset_slot_state(dev0, sid);
                p.stage1.reset_slot_state(dev1, sid);
            }
        }
    }

    pub fn save_slot_recurrent_to_host(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot: &mut crate::kv_cache::Slot,
    ) {
        match self {
            Self::Tp2(t) => t.save_slot_recurrent_to_host(dev0, dev1, slot),
            Self::Pp2(p) => {
                p.stage0.save_slot_recurrent_to_host(dev0, slot);
                p.stage1.save_slot_recurrent_to_host(dev1, slot);
            }
        }
    }

    pub fn restore_slot_recurrent_from_host(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot: &crate::kv_cache::Slot,
    ) {
        match self {
            Self::Tp2(t) => t.restore_slot_recurrent_from_host(dev0, dev1, slot),
            Self::Pp2(p) => {
                p.stage0.restore_slot_recurrent_from_host(dev0, slot);
                p.stage1.restore_slot_recurrent_from_host(dev1, slot);
            }
        }
    }

    pub fn restore_gpu_snap_ring(&self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].restore_gpu_snap_ring_unlocked(dev0, sid, snap_idx);
                t.ranks[1].restore_gpu_snap_ring_unlocked(dev1, sid, snap_idx);
            }
            Self::Pp2(p) => {
                p.stage0.restore_gpu_snap_ring_unlocked(dev0, sid, snap_idx);
                p.stage1.restore_gpu_snap_ring_unlocked(dev1, sid, snap_idx);
            }
        }
    }

    pub fn restore_gpu_snap(&self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice, sid: usize, snap_idx: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].restore_gpu_snap_unlocked(dev0, sid, snap_idx);
                t.ranks[1].restore_gpu_snap_unlocked(dev1, sid, snap_idx);
            }
            Self::Pp2(p) => {
                p.stage0.restore_gpu_snap_unlocked(dev0, sid, snap_idx);
                p.stage1.restore_gpu_snap_unlocked(dev1, sid, snap_idx);
            }
        }
    }

    pub fn set_last_h_from_batch(&self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice, sid: usize, batch_idx: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].set_last_h_from_batch_unlocked(dev0, sid, batch_idx);
                t.ranks[1].set_last_h_from_batch_unlocked(dev1, sid, batch_idx);
            }
            Self::Pp2(p) => {
                p.stage1.set_last_h_from_batch_unlocked(dev1, sid, batch_idx);
            }
        }
    }

    pub fn clear_prefill_snap(&self, slot_id: usize) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].clear_prefill_snap(slot_id);
                t.ranks[1].clear_prefill_snap(slot_id);
            }
            Self::Pp2(p) => {
                p.stage0.clear_prefill_snap(slot_id);
                p.stage1.clear_prefill_snap(slot_id);
            }
        }
    }

    pub fn take_prefill_snap_to_slot(&self, slot: &mut crate::kv_cache::Slot) {
        match self {
            Self::Tp2(t) => t.take_prefill_snap_to_slot(slot),
            Self::Pp2(p) => {
                let mut merged = slot.layers.iter().map(|lh| crate::kv_cache::RecurrentLayerSnap {
                    ssm_state: lh.ssm_state.clone(),
                    conv_state: lh.conv_state.clone(),
                    ple_conv_state: lh.ple_conv_state.clone(),
                }).collect::<Vec<_>>();
                let mut snap_pos = None;
                if let Some((pos, ls0)) = p.stage0.take_prefill_snap_layers(slot) {
                    if !ls0.is_empty() && slot.checkpoints.last().map(|c| c.pos) != Some(pos) {
                        snap_pos = Some(pos);
                        for (l, rs) in ls0.into_iter().enumerate() {
                            if l < p.stage0.layer_end && l < merged.len() {
                                merged[l] = rs;
                            }
                        }
                    }
                }
                if let Some((pos, ls1)) = p.stage1.take_prefill_snap_layers(slot) {
                    if snap_pos.is_none() && slot.checkpoints.last().map(|c| c.pos) != Some(pos) {
                        snap_pos = Some(pos);
                    }
                    for (l, rs) in ls1.into_iter().enumerate() {
                        if l >= p.stage1.layer_start && l < p.stage1.layer_end && l < merged.len() {
                            merged[l] = rs;
                        }
                    }
                }
                if let Some(pos) = snap_pos {
                    slot.save_checkpoint_at(pos, vec![0.0f32; p.stage1.hc_dim], merged);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_batch(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
    ) -> Result<TrunkBatchOut, String> {
        self.forward_trunk_batch_tree(
            dev0, dev1, slot_id, pos0, b_cnt, emb_batch, ple_batch,
            snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_batch_tree(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        match self {
            Self::Tp2(t) => t.forward_trunk_batch_tree(
                dev0, dev1, slot_id, pos0, b_cnt, emb_batch, ple_batch,
                snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now,
                tree_depths_packed, tree_anc_packed,
            ),
            Self::Pp2(p) => p.forward_trunk_batch_tree(
                dev0, dev1, slot_id, pos0, b_cnt, emb_batch, ple_batch,
                snap0_b, snap1_b, copy_snap0_to_host, logit_mode, last_logit_only, record_h_batch, sync_now,
                tree_depths_packed, tree_anc_packed,
            ),
        }
    }

    pub fn compact_tree_kv_and_taps(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        pos0: usize,
        accepted_b: &[usize],
    ) {
        match self {
            Self::Tp2(t) => {
                t.ranks[0].compact_tree_kv_and_taps_unlocked(dev0, slot_id, pos0, accepted_b);
                t.ranks[1].compact_tree_kv_and_taps_unlocked(dev1, slot_id, pos0, accepted_b);
            }
            Self::Pp2(p) => {
                p.stage0.compact_tree_kv_and_taps_unlocked(dev0, slot_id, pos0, accepted_b);
                p.stage1.compact_tree_kv_and_taps_unlocked(dev1, slot_id, pos0, accepted_b);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mtp_refresh_and_draft<F: FnOnce()>(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        refresh_embs: &[f32],
        refresh_h_idx: &[usize],
        refresh_pos0: usize,
        cur_emb: &[f32],
        cur_pos: usize,
        n_draft: usize,
        on_before_sync: F,
    ) -> Result<(Vec<u32>, f32), String> {
        match self {
            Self::Tp2(t) => t.mtp_refresh_and_draft(
                dev0, dev1, slot_id, refresh_embs, refresh_h_idx, refresh_pos0, cur_emb, cur_pos, n_draft, on_before_sync,
            ),
            Self::Pp2(p) => p.stage1.mtp_refresh_and_draft(
                dev1, &p.stage1.local_cfg, slot_id, refresh_embs, refresh_h_idx, refresh_pos0, cur_emb, cur_pos, n_draft, on_before_sync,
            ),
        }
    }

    pub fn mtp_prefill_kv(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        embs: &[f32],
        pos0: usize,
        b_cnt: usize,
    ) -> Result<(), String> {
        match self {
            Self::Tp2(t) => t.mtp_prefill_kv(dev0, dev1, slot_id, embs, pos0, b_cnt),
            Self::Pp2(p) => p.stage1.mtp_prefill_kv(dev1, &p.stage1.local_cfg, slot_id, embs, pos0, b_cnt),
        }
    }
}

fn can_run_tp2(gguf: &GgufModelFile, cfg: &ModelConfig) -> bool {
    if cfg.n_heads < 2 || cfg.n_heads % 2 != 0 {
        return false;
    }
    if cfg.n_kv_heads > 1 && cfg.n_kv_heads % 2 != 0 {
        return false;
    }
    if cfg.vocab_size < 2 {
        return false;
    }
    for l in 0..(cfg.n_layers + cfg.n_nextn_layers) {
        let pre = format!("blk.{}", l);
        if let Some(wo) = gguf
            .tensors
            .get(&format!("{}.attn_output.weight", pre))
            .or_else(|| gguf.tensors.get(&format!("{}.attn_out.weight", pre)))
        {
            let align = quant_col_split_align(wo.qtype);
            if wo.cols() < 2 || wo.cols() % 2 != 0 || (wo.cols() / 2) % align != 0 {
                return false;
            }
        }
        if let Some(wdn) = gguf.tensors.get(&format!("{}.ffn_down.weight", pre)) {
            let align = quant_col_split_align(wdn.qtype);
            if wdn.cols() < 2 || wdn.cols() % 2 != 0 || (wdn.cols() / 2) % align != 0 {
                return false;
            }
        }
        if let Some(wgu) = gguf.tensors.get(&format!("{}.ffn_gate_up.weight", pre)) {
            if wgu.rows() < 4 || wgu.rows() % 4 != 0 {
                return false;
            }
        }
        if let Some(wg) = gguf.tensors.get(&format!("{}.ffn_gate.weight", pre)) {
            if wg.rows() < 2 || wg.rows() % 2 != 0 {
                return false;
            }
        }
        if l < cfg.n_layers && cfg.is_recurrent_layer(l) {
            let nk = cfg.ssm_group_count;
            let nv = cfg.ssm_time_step_rank;
            if nk < 2 || nk % 2 != 0 || nv < nk || nv % nk != 0 {
                return false;
            }
            if let Some(wout) = gguf.tensors.get(&format!("{}.ssm_out.weight", pre)) {
                let align = quant_col_split_align(wout.qtype);
                let chunk_cols = (nk / 2) * cfg.ssm_state_size;
                if chunk_cols % align != 0 {
                    return false;
                }
            }
        }
    }
    true
}

fn probe_dual_allreduce_ms(
    dev0: &dyn StreamGpuDevice,
    dev1: &dyn StreamGpuDevice,
    p2p_ok: bool,
    d: usize,
) -> f64 {
    let bytes = (3 * d * 4).max(16);
    let (Some(ev0), Some(ev1)) = (dev0.raw_event_create_fast(), dev1.raw_event_create_fast()) else {
        return 999.0;
    };
    let res = if p2p_ok {
        let (Ok(b0), Ok(b1)) = (dev0.raw_alloc_dev(bytes), dev1.raw_alloc_dev(bytes)) else {
            dev0.raw_event_destroy(ev0);
            dev1.raw_event_destroy(ev1);
            return 999.0;
        };
        let t0 = std::time::Instant::now();
        unsafe {
            for _ in 0..80 {
                dev0.raw_event_record(ev0);
                dev1.raw_stream_wait_event(ev0);
                let _ = dev1.raw_peer_copy_async(b1, dev0, b0, bytes);
                dev1.raw_event_record(ev1);
                dev0.raw_stream_wait_event(ev1);
                let _ = dev0.raw_peer_copy_async(b0, dev1, b1, bytes);
            }
        }
        let _ = dev0.raw_stream_sync();
        let _ = dev1.raw_stream_sync();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        dev0.raw_free_dev(b0);
        dev1.raw_free_dev(b1);
        ms
    } else {
        let Ok((h0, d0)) = dev0.raw_alloc_mapped_portable(bytes) else {
            dev0.raw_event_destroy(ev0);
            dev1.raw_event_destroy(ev1);
            return 999.0;
        };
        let Ok(d1) = dev1.raw_host_to_dev_ptr(h0) else {
            dev0.raw_free_host(h0);
            dev0.raw_event_destroy(ev0);
            dev1.raw_event_destroy(ev1);
            return 999.0;
        };
        let (Ok(s0), Ok(s1)) = (dev0.raw_alloc_dev(bytes), dev1.raw_alloc_dev(bytes)) else {
            dev0.raw_free_host(h0);
            dev0.raw_event_destroy(ev0);
            dev1.raw_event_destroy(ev1);
            return 999.0;
        };
        let t0 = std::time::Instant::now();
        unsafe {
            for _ in 0..80 {
                let _ = dev0.raw_d2d_async(d0, s0, bytes);
                dev0.raw_event_record(ev0);
                dev1.raw_stream_wait_event(ev0);
                let _ = dev1.raw_d2d_async(s1, d1, bytes);
                dev1.raw_event_record(ev1);
                dev0.raw_stream_wait_event(ev1);
            }
        }
        let _ = dev0.raw_stream_sync();
        let _ = dev1.raw_stream_sync();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        dev0.raw_free_dev(s0);
        dev1.raw_free_dev(s1);
        dev0.raw_free_host(h0);
        ms
    };
    dev0.raw_event_destroy(ev0);
    dev1.raw_event_destroy(ev1);
    res
}

impl Tp2StreamPlan {
    #[allow(clippy::too_many_arguments)]
    fn try_build(
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        gguf: &GgufModelFile,
        cfg: &ModelConfig,
        n_slots: usize,
        slot_ctx: usize,
        total_ctx: usize,
        unified_kv: bool,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
        n_cpu_moe: usize,
        p2p_ok: bool,
    ) -> Result<Self, String> {
        if !can_run_tp2(gguf, cfg) {
            return Err("model dims not divisible for TP=2".to_string());
        }
        let kv_replicated = cfg.n_kv_heads == 1;
        let n_kv_local = if kv_replicated { 1 } else { cfg.n_kv_heads / 2 };
        let nk_local = if cfg.ssm_group_count >= 2 && cfg.ssm_group_count % 2 == 0 {
            cfg.ssm_group_count / 2
        } else {
            cfg.ssm_group_count
        };
        let nv_local = if cfg.ssm_time_step_rank >= 2 && cfg.ssm_time_step_rank % 2 == 0 {
            cfg.ssm_time_step_rank / 2
        } else {
            cfg.ssm_time_step_rank
        };
        // Decide TP-MoE (split ff_exp 50/50) vs EP-MoE (split experts 50/50)
        let mut moe_ep = false;
        if cfg.n_experts > 0 {
            for l in 0..(cfg.n_layers + cfg.n_nextn_layers) {
                if let Some(wd) = gguf.tensors.get(&format!("blk.{}.ffn_down_exps.weight", l)) {
                    let align = quant_col_split_align(wd.qtype);
                    let ff = wd.cols();
                    if ff < 2 || ff % 2 != 0 || (ff / 2) % align != 0 {
                        moe_ep = true;
                        break;
                    }
                }
            }
        }
        let e0_cnt = (cfg.n_experts + 1) / 2;
        let e1_cnt = cfg.n_experts - e0_cnt;
        let v0_count = if cfg.vocab_size >= 512 {
            ((cfg.vocab_size / 2) + 255) & !255
        } else if cfg.vocab_size >= 64 {
            ((cfg.vocab_size / 2) + 31) & !31
        } else {
            cfg.vocab_size / 2
        };
        let v1_count = cfg.vocab_size - v0_count;

        // Decide whether shared expert can be TP-split cleanly on BOTH ranks:
        // If not eligible (e.g. EP mode or unaligned down-proj), Rank 0 keeps full shexp and Rank 1 omits it
        // so outputs are never halved or mismatched.
        let mut shared_split = !moe_ep && cfg.n_ff_shexp >= 2 && cfg.n_ff_shexp % 2 == 0;
        if shared_split {
            for l in 0..(cfg.n_layers + cfg.n_nextn_layers) {
                if let Some(sd) = gguf.tensors.get(&format!("blk.{}.ffn_down_shexp.weight", l)) {
                    let align = quant_col_split_align(sd.qtype);
                    if sd.cols() < 2 || sd.cols() % 2 != 0 || (sd.cols() / 2) % align != 0 {
                        shared_split = false;
                        break;
                    }
                }
                for nm in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"] {
                    if let Some(sg) = gguf.tensors.get(&format!("blk.{}.{}", l, nm)) {
                        if sg.rows() < 2 || sg.rows() % 2 != 0 {
                            shared_split = false;
                            break;
                        }
                    }
                }
                if !shared_split {
                    break;
                }
            }
        }

        let s0 = ShardSpec::TpRank {
            rank: 0,
            n_heads_local: cfg.n_heads / 2,
            n_kv_local,
            kv_replicated,
            nk_local,
            nv_local,
            moe_ep,
            ep_base: 0,
            ep_count: if moe_ep { e0_cnt } else { cfg.n_experts },
            shared_enabled: true,
            shared_split,
            vocab_offset: 0,
            vocab_local: v0_count,
        };
        let s1_adj = ShardSpec::TpRank {
            rank: 1,
            n_heads_local: cfg.n_heads / 2,
            n_kv_local,
            kv_replicated,
            nk_local,
            nv_local,
            moe_ep,
            ep_base: e0_cnt,
            ep_count: if moe_ep { e1_cnt } else { cfg.n_experts },
            shared_enabled: shared_split,
            shared_split,
            vocab_offset: v0_count,
            vocab_local: v1_count,
        };

        let r0 = GpuStreamPlan::try_build_sharded(
            dev0, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
            vram_reserve_mb, n_cpu_moe, s0,
        )?;
        let r1 = GpuStreamPlan::try_build_sharded(
            dev1, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
            vram_reserve_mb, n_cpu_moe, s1_adj,
        )?;

        let ring_slot_bytes = (MAX_BATCH * cfg.n_embd * 4).max(16);
        let ring_bytes = ring_slot_bytes * TP_RING_SLOTS;
        let (ring_host, ring_own_dev, ring_peer_view) = if p2p_ok && dev0.device_index() != dev1.device_index() {
            let own0 = dev0.raw_alloc_dev(ring_bytes)?;
            let own1 = dev1.raw_alloc_dev(ring_bytes)?;
            let recv0 = dev0.raw_alloc_dev(ring_slot_bytes)?;
            let recv1 = dev1.raw_alloc_dev(ring_slot_bytes)?;
            ([std::ptr::null_mut(); 2], [own0, own1], [recv0, recv1])
        } else {
            let (h0, d0_own) = dev0.raw_alloc_mapped_portable(ring_slot_bytes * TP_RING_SLOTS)?;
            let d1_view_of_0 = dev1.raw_host_to_dev_ptr(h0)?;
            let (h1, d1_own) = dev1.raw_alloc_mapped_portable(ring_slot_bytes * TP_RING_SLOTS)?;
            let d0_view_of_1 = dev0.raw_host_to_dev_ptr(h1)?;
            ([h0, h1], [d0_own, d1_own], [d0_view_of_1, d1_view_of_0])
        };

        let mut ev_ready = [[std::ptr::null_mut(); TP_EV_RING]; 2];
        let mut ev_done = [[std::ptr::null_mut(); TP_EV_RING]; 2];
        for i in 0..TP_EV_RING {
            ev_ready[0][i] = dev0.raw_event_create_fast().ok_or_else(|| "event create failed".to_string())?;
            ev_ready[1][i] = dev1.raw_event_create_fast().ok_or_else(|| "event create failed".to_string())?;
            ev_done[0][i] = dev0.raw_event_create_fast().ok_or_else(|| "event create failed".to_string())?;
            ev_done[1][i] = dev1.raw_event_create_fast().ok_or_else(|| "event create failed".to_string())?;
        }
        let (mtp_tok_host, mtp_tok_d0) = dev0.raw_alloc_mapped_portable(16)?;
        let mtp_tok_d1 = dev1.raw_host_to_dev_ptr(mtp_tok_host)?;
        let ev_mtp_tok = dev0.raw_event_create_fast().ok_or_else(|| "ev_mtp_tok failed".to_string())?;
        let arg_bytes = MAX_LOGIT_B * 256 * 4;
        let (pv1_host, pv1_d1) = dev1.raw_alloc_mapped_portable(arg_bytes)?;
        let pv1_d0 = dev0.raw_host_to_dev_ptr(pv1_host)?;
        let (pi1_host, pi1_d1) = dev1.raw_alloc_mapped_portable(arg_bytes)?;
        let pi1_d0 = dev0.raw_host_to_dev_ptr(pi1_host)?;
        let ev_logits = dev1.raw_event_create_fast().ok_or_else(|| "ev_logits failed".to_string())?;

        let ar_env = std::env::var("FERRUM_TP_AR").ok().map(|s| s.to_ascii_lowercase());
        let q8_ar = matches!(ar_env.as_deref(), Some("q8") | Some("q8_0"));
        let bf16_ar = if q8_ar {
            false
        } else {
            match ar_env.as_deref() {
                Some("bf16") => true,
                Some("fp32") => false,
                _ => match std::env::var("FERRUM_TP_FP32_AR").ok().as_deref() {
                    Some("1") => false,
                    Some("0") => true,
                    _ => !cfg.arch.is_qwen4(),
                },
            }
        };
        let use_p2p_dma = p2p_ok && dev0.device_index() != dev1.device_index();
        let vram_used_bytes = r0.vram_used_bytes + r1.vram_used_bytes;
        let mapped_used_bytes = r0.mapped_used_bytes + r1.mapped_used_bytes;
        eprintln!(
            "ferrum-multi-gpu: TP=2 ready (p2p={}, ar={}, moe={}, vram={:.1}+{:.1} MiB, mapped={:.1}+{:.1} MiB, v0={}/{})",
            p2p_ok,
            if use_p2p_dma { "p2p-fp32" } else if q8_ar { "q8-sm" } else if bf16_ar { "bf16-sm" } else { "fp32-dma" },
            if moe_ep { "ep2" } else { "tp2" },
            r0.vram_used_bytes as f64 / (1024.0 * 1024.0),
            r1.vram_used_bytes as f64 / (1024.0 * 1024.0),
            r0.mapped_used_bytes as f64 / (1024.0 * 1024.0),
            r1.mapped_used_bytes as f64 / (1024.0 * 1024.0),
            v0_count,
            cfg.vocab_size,
        );

        Ok(Self {
            ranks: [r0, r1],
            full_cfg: cfg.clone(),
            p2p_ok,
            ring_bytes,
            ring_slot_bytes,
            ring_host,
            ring_own_dev,
            ring_peer_view,
            ev_ready,
            ev_done,
            mtp_tok_host,
            mtp_tok_d0,
            mtp_tok_d1,
            ev_mtp_tok,
            pv1_host,
            pv1_d0,
            pv1_d1,
            pi1_host,
            pi1_d0,
            pi1_d1,
            ev_logits,
            v0_count,
            moe_ep,
            bf16_ar,
            q8_ar,
            ar_seq: std::cell::Cell::new(0),
            decode_waiters: AtomicUsize::new(0),
            vram_used_bytes,
            mapped_used_bytes,
            mu: Mutex::new(()),
        })
    }

    unsafe fn all_reduce_block_out(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        b_cnt: usize,
        d: usize,
    ) {
        self.all_reduce_buf(
            dev0,
            dev1,
            self.ranks[0].sc.block_out,
            self.ranks[1].sc.block_out,
            b_cnt * d,
        );
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn all_reduce_block_out_and_postnorm(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        b_cnt: usize,
        d: usize,
        eps: f32,
        pre: &str,
        is_attn: bool,
        next_pre_norm: Option<&str>,
        pre_eps: f32,
    ) {
        let use_p2p_dma = self.p2p_ok && dev0.device_index() != dev1.device_index();
        let use_bf16 = !use_p2p_dma && !self.q8_ar && self.bf16_ar;
        if !use_bf16 || d > 10240 {
            self.all_reduce_block_out(dev0, dev1, b_cnt, d);
            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                let r = &self.ranks[idx];
                if is_attn {
                    r.launch_std_post_attn_add(dev, &r.local_cfg, pre, b_cnt);
                } else {
                    r.launch_std_post_ffn_add(dev, &r.local_cfg, pre, b_cnt);
                }
                if let Some(nn) = next_pre_norm {
                    r.launch_std_rms_norm(dev, &r.local_cfg, nn, r.sc.res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt);
                }
            }
            return;
        }
        let total_elems = b_cnt * d;
        let count = self.ar_seq.get();
        let seq = count % TP_EV_RING;
        let slot = count % TP_RING_SLOTS;
        self.ar_seq.set(count.wrapping_add(1));

        let off = slot * self.ring_slot_bytes;
        let w0 = (self.ring_own_dev[0] as *mut u8).add(off) as *mut core::ffi::c_void;
        let w1 = (self.ring_own_dev[1] as *mut u8).add(off) as *mut core::ffi::c_void;

        if count >= TP_RING_SLOTS {
            let prev_seq = (count - TP_RING_SLOTS) % TP_EV_RING;
            dev0.set_device_active();
            let _ = dev0.raw_stream_wait_event(self.ev_done[1][prev_seq]);
            dev1.set_device_active();
            let _ = dev1.raw_stream_wait_event(self.ev_done[0][prev_seq]);
        }

        let pack_elems = if total_elems % 4 == 0 { total_elems / 4 } else { total_elems };
        let gx = ((pack_elems as u32) + 255) / 256;
        dev0.set_device_active();
        {
            let mut sp = self.ranks[0].sc.block_out;
            let mut dp = w0;
            let mut n = total_elems as i32;
            let mut ps: [*mut core::ffi::c_void; 3] = [
                &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
            ];
            let _ = dev0.raw_launch(self.ranks[0].k.pack_f32_to_bf16, gx, 1, 1, 256, 1, 1, 0, &mut ps);
            dev0.raw_event_record(self.ev_ready[0][seq]);
        }
        dev1.set_device_active();
        {
            let mut sp = self.ranks[1].sc.block_out;
            let mut dp = w1;
            let mut n = total_elems as i32;
            let mut ps: [*mut core::ffi::c_void; 3] = [
                &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
            ];
            let _ = dev1.raw_launch(self.ranks[1].k.pack_f32_to_bf16, gx, 1, 1, 256, 1, 1, 0, &mut ps);
            dev1.raw_event_record(self.ev_ready[1][seq]);
        }

        let peer0 = (self.ring_peer_view[0] as *mut u8).add(off) as *mut core::ffi::c_void;
        let peer1 = (self.ring_peer_view[1] as *mut u8).add(off) as *mut core::ffi::c_void;
        for (idx, dev, ev_peer, peer_ptr) in [
            (0usize, dev0, self.ev_ready[1][seq], peer0),
            (1usize, dev1, self.ev_ready[0][seq], peer1),
        ] {
            dev.set_device_active();
            let _ = dev.raw_stream_wait_event(ev_peer);
            let r = &self.ranks[idx];
            let nw = if is_attn {
                r.std_post_attn_norm_ptr(pre)
            } else {
                r.std_post_ffn_norm_ptr(pre)
            };
            let (pre_nw, bi_f32, bi_q8) = if let Some(nn) = next_pre_norm {
                let pnw = r.weights.get(nn).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
                let f32p = if r.std_needs_f32_block_in { r.sc.block_in } else { std::ptr::null_mut() };
                (pnw, f32p, r.sc.block_in_q)
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
            };
            let need_smem = !nw.is_null() || !bi_f32.is_null() || !bi_q8.is_null();
            let smem = if need_smem { (d * 4) as u32 } else { 0u32 };
            let mut rp = r.sc.res_hc;
            let mut pp = r.sc.block_out;
            let mut pr = peer_ptr;
            let mut wp = nw;
            let mut di = d as i32;
            let mut ep = eps;
            let mut pwp = pre_nw;
            let mut pep = pre_eps;
            let mut bf = bi_f32;
            let mut bq = bi_q8;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 11] = [
                &mut rp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut pr as *mut _ as *mut _,
                &mut wp as *mut _ as *mut _, &mut di as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut pwp as *mut _ as *mut _, &mut pep as *mut _ as *mut _,
                &mut bf as *mut _ as *mut _, &mut bq as *mut _ as *mut _,
                &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(r.k.tp_add_bf16_rms_norm_res_add, b_cnt as u32, 1, 1, 512, 1, 1, smem, &mut ps);
            dev.raw_event_record(self.ev_done[idx][seq]);
        }
    }

    unsafe fn all_reduce_buf(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        buf0: *mut core::ffi::c_void,
        buf1: *mut core::ffi::c_void,
        total_elems: usize,
    ) {
        let bytes = total_elems * 4;
        let count = self.ar_seq.get();
        let seq = count % TP_EV_RING;
        let slot = count % TP_RING_SLOTS;
        self.ar_seq.set(count.wrapping_add(1));

        let use_p2p_dma = self.p2p_ok && dev0.device_index() != dev1.device_index();
        let use_q8 = !use_p2p_dma && self.q8_ar && total_elems % 32 == 0;
        let use_bf16 = !use_p2p_dma && !use_q8 && (self.bf16_ar || (self.q8_ar && total_elems % 32 != 0));
        let off = slot * self.ring_slot_bytes;
        let w0 = (self.ring_own_dev[0] as *mut u8).add(off) as *mut core::ffi::c_void;
        let w1 = (self.ring_own_dev[1] as *mut u8).add(off) as *mut core::ffi::c_void;

        if count >= TP_RING_SLOTS {
            let prev_seq = (count - TP_RING_SLOTS) % TP_EV_RING;
            dev0.set_device_active();
            let _ = dev0.raw_stream_wait_event(self.ev_done[1][prev_seq]);
            dev1.set_device_active();
            let _ = dev1.raw_stream_wait_event(self.ev_done[0][prev_seq]);
        }

        if use_q8 {
            // Zero-DMA SM-stream Q8_0 pack (36 B / 32 floats = 1.125 B/elem vs 2.0 B BF16!).
            let tb = total_elems / 32;
            let qgx = ((tb as u32) + 3) / 4;
            dev0.set_device_active();
            {
                let mut sp = buf0;
                let mut dp = w0;
                let mut n = tb as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev0.raw_launch(self.ranks[0].k.pack_f32_to_q8_ar, qgx, 1, 1, 128, 1, 1, 0, &mut ps);
                dev0.raw_event_record(self.ev_ready[0][seq]);
            }
            dev1.set_device_active();
            {
                let mut sp = buf1;
                let mut dp = w1;
                let mut n = tb as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev1.raw_launch(self.ranks[1].k.pack_f32_to_q8_ar, qgx, 1, 1, 128, 1, 1, 0, &mut ps);
                dev1.raw_event_record(self.ev_ready[1][seq]);
            }
            let r0 = (self.ring_peer_view[0] as *mut u8).add(off) as *mut core::ffi::c_void;
            let r1 = (self.ring_peer_view[1] as *mut u8).add(off) as *mut core::ffi::c_void;
            dev0.set_device_active();
            {
                let _ = dev0.raw_stream_wait_event(self.ev_ready[1][seq]);
                let mut dp = buf0;
                let mut pp = r0;
                let mut n = tb as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut dp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev0.raw_launch(self.ranks[0].k.add_q8_ar_to_f32, qgx, 1, 1, 128, 1, 1, 0, &mut ps);
                dev0.raw_event_record(self.ev_done[0][seq]);
            }
            dev1.set_device_active();
            {
                let _ = dev1.raw_stream_wait_event(self.ev_ready[0][seq]);
                let mut dp = buf1;
                let mut pp = r1;
                let mut n = tb as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut dp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev1.raw_launch(self.ranks[1].k.add_q8_ar_to_f32, qgx, 1, 1, 128, 1, 1, 0, &mut ps);
                dev1.raw_event_record(self.ev_done[1][seq]);
            }
            return;
        }

        let gx = ((total_elems as u32) + 255) / 256;
        if use_bf16 {
            let pack_elems = if total_elems % 4 == 0 { total_elems / 4 } else { total_elems };
            let bgx = ((pack_elems as u32) + 255) / 256;
            // Zero-DMA SM-stream BF16 pack directly into portable mapped ring (halves PCIe Gen3 x4 bytes!)
            dev0.set_device_active();
            {
                let mut sp = buf0;
                let mut dp = w0;
                let mut n = total_elems as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev0.raw_launch(self.ranks[0].k.pack_f32_to_bf16, bgx, 1, 1, 256, 1, 1, 0, &mut ps);
                dev0.raw_event_record(self.ev_ready[0][seq]);
            }
            dev1.set_device_active();
            {
                let mut sp = buf1;
                let mut dp = w1;
                let mut n = total_elems as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev1.raw_launch(self.ranks[1].k.pack_f32_to_bf16, bgx, 1, 1, 256, 1, 1, 0, &mut ps);
                dev1.raw_event_record(self.ev_ready[1][seq]);
            }

            let r0 = (self.ring_peer_view[0] as *mut u8).add(off) as *mut core::ffi::c_void;
            let r1 = (self.ring_peer_view[1] as *mut u8).add(off) as *mut core::ffi::c_void;
            dev0.set_device_active();
            {
                let _ = dev0.raw_stream_wait_event(self.ev_ready[1][seq]);
                let mut dp = buf0;
                let mut pp = r0;
                let mut n = total_elems as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut dp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev0.raw_launch(self.ranks[0].k.add_bf16_to_f32, bgx, 1, 1, 256, 1, 1, 0, &mut ps);
                dev0.raw_event_record(self.ev_done[0][seq]);
            }
            dev1.set_device_active();
            {
                let _ = dev1.raw_stream_wait_event(self.ev_ready[0][seq]);
                let mut dp = buf1;
                let mut pp = r1;
                let mut n = total_elems as i32;
                let mut ps: [*mut core::ffi::c_void; 3] = [
                    &mut dp as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut n as *mut _ as *mut _,
                ];
                let _ = dev1.raw_launch(self.ranks[1].k.add_bf16_to_f32, bgx, 1, 1, 256, 1, 1, 0, &mut ps);
                dev1.raw_event_record(self.ev_done[1][seq]);
            }
            return;
        }

        // 1. Both ranks copy partial buffer to their ring slot & record `ev_ready`.
        dev0.set_device_active();
        let _ = dev0.raw_d2d_async(w0, buf0, bytes);
        dev0.raw_event_record(self.ev_ready[0][seq]);
        dev1.set_device_active();
        let _ = dev1.raw_d2d_async(w1, buf1, bytes);
        dev1.raw_event_record(self.ev_ready[1][seq]);

        // 2. Both ranks wait for peer's `ev_ready` and add peer partial directly on-stream!
        let (peer_src0, peer_src1) = if use_p2p_dma {
            dev0.set_device_active();
            let _ = dev0.raw_stream_wait_event(self.ev_ready[1][seq]);
            let _ = dev0.raw_peer_copy_async(self.ring_peer_view[0], dev1, w1, bytes);
            dev1.set_device_active();
            let _ = dev1.raw_stream_wait_event(self.ev_ready[0][seq]);
            let _ = dev1.raw_peer_copy_async(self.ring_peer_view[1], dev0, w0, bytes);
            (self.ring_peer_view[0], self.ring_peer_view[1])
        } else {
            let r0 = (self.ring_peer_view[0] as *mut u8).add(off) as *mut core::ffi::c_void;
            let r1 = (self.ring_peer_view[1] as *mut u8).add(off) as *mut core::ffi::c_void;
            dev0.set_device_active();
            let _ = dev0.raw_stream_wait_event(self.ev_ready[1][seq]);
            dev1.set_device_active();
            let _ = dev1.raw_stream_wait_event(self.ev_ready[0][seq]);
            (r0, r1)
        };

        dev0.set_device_active();
        {
            let mut a = buf0;
            let mut b = peer_src0;
            let mut o = buf0;
            let mut n = total_elems as i32;
            let mut ps: [*mut core::ffi::c_void; 4] = [
                &mut a as *mut _ as *mut _, &mut b as *mut _ as *mut _,
                &mut o as *mut _ as *mut _, &mut n as *mut _ as *mut _,
            ];
            let _ = dev0.raw_launch(self.ranks[0].k.vec_add_f32, gx, 1, 1, 256, 1, 1, 0, &mut ps);
            dev0.raw_event_record(self.ev_done[0][seq]);
        }
        dev1.set_device_active();
        {
            let mut a = buf1;
            let mut b = peer_src1;
            let mut o = buf1;
            let mut n = total_elems as i32;
            let mut ps: [*mut core::ffi::c_void; 4] = [
                &mut a as *mut _ as *mut _, &mut b as *mut _ as *mut _,
                &mut o as *mut _ as *mut _, &mut n as *mut _ as *mut _,
            ];
            let _ = dev1.raw_launch(self.ranks[1].k.vec_add_f32, gx, 1, 1, 256, 1, 1, 0, &mut ps);
            dev1.raw_event_record(self.ev_done[1][seq]);
        }
    }

    unsafe fn run_ple_on_rank(
        &self,
        r: &GpuStreamPlan,
        dev: &dyn StreamGpuDevice,
        l: usize,
        pre: &str,
        lkv: &LayerKvGpu,
        ple_dev: *mut core::ffi::c_void,
        snap0: *mut core::ffi::c_void,
        snap1: *mut core::ffi::c_void,
        b_cnt: usize,
        snap0_b: i32,
        snap1_b: i32,
    ) {
        let cfg = &r.local_cfg;
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;
        if let (Some(&wk), Some(&wv)) = (
            r.weights.get(&format!("{}.ple_key.weight", pre)),
            r.weights.get(&format!("{}.ple_value.weight", pre)),
        ) {
            r.launch_gemm(dev, wk, ple_dev, std::ptr::null_mut(), r.sc.ple_key, b_cnt, hc_dim);
            r.launch_gemm(dev, wv, ple_dev, std::ptr::null_mut(), r.sc.ple_val, b_cnt, d);
            let knw = r.weights.get(&format!("{}.ple_norm_key.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let qnw = r.weights.get(&format!("{}.ple_norm_query.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let cnw = r.weights.get(&format!("{}.ple_norm_conv.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            r.launch_grouped_norm(dev, r.sc.ple_key, knw, r.sc.ple_key_n, d, hc, cfg.rms_eps, b_cnt);
            r.launch_grouped_norm(dev, r.sc.res_hc, qnw, r.sc.ple_qry_n, d, hc, cfg.rms_eps, b_cnt);
            {
                let mut kp = r.sc.ple_key_n;
                let mut qp = r.sc.ple_qry_n;
                let mut vp = r.sc.ple_val;
                let mut gp = r.sc.ple_gated;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 7] = [
                    &mut kp as *mut _ as *mut _, &mut qp as *mut _ as *mut _,
                    &mut vp as *mut _ as *mut _, &mut gp as *mut _ as *mut _,
                    &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(r.k.ple_gate, hc as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            }
            r.launch_grouped_norm(dev, r.sc.ple_gated, cnw, r.sc.ple_normed, d, hc, cfg.rms_eps, b_cnt);
            if let Some(&cw) = r.weights.get(&format!("{}.ple_conv1d.weight", pre)) {
                let s0_p = if !snap0.is_null() { (snap0 as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
                let s1_p = if !snap1.is_null() { (snap1 as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
                let mut gp = r.sc.ple_gated;
                let mut np = r.sc.ple_normed;
                let mut cwp = cw.ptr;
                let mut st = lkv.ple_conv_ptr;
                let mut sn0 = s0_p;
                let mut sn1 = s1_p;
                let mut rhc = r.sc.res_hc;
                let mut hcd = hc_dim as i32;
                let mut ks = cfg.ple_conv_kernel as i32;
                let mut dil = cfg.ple_ngram_size as i32;
                let mut bc = b_cnt as i32;
                let mut s0b = snap0_b;
                let mut s1b = snap1_b;
                let (sr_base, sr_s, sr_cap) = if snap1_b == -2 && b_cnt >= 2 {
                    let (p, s, cap) = r.snap_ring_snapshot();
                    (p, s, cap.min((b_cnt - 1) as i32))
                } else {
                    (std::ptr::null_mut(), 0, 0)
                };
                let mut srp = if !sr_base.is_null() { (sr_base as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
                let mut srs = sr_s;
                let mut srn = sr_cap;
                let mut ps: [*mut core::ffi::c_void; 16] = [
                    &mut gp as *mut _ as *mut _, &mut np as *mut _ as *mut _, &mut cwp as *mut _ as *mut _,
                    &mut st as *mut _ as *mut _, &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _,
                    &mut rhc as *mut _ as *mut _, &mut hcd as *mut _ as *mut _, &mut ks as *mut _ as *mut _,
                    &mut dil as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _,
                    &mut s1b as *mut _ as *mut _,
                    &mut srp as *mut _ as *mut _, &mut srs as *mut _ as *mut _, &mut srn as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(r.k.ple_conv_add, ((hc_dim as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
            }
        }
        let _ = l;
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_dual_argmax_with_margin(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        b_cnt: usize,
        out_dev0: *mut core::ffi::c_void,
        margin_dev0: *mut core::ffi::c_void,
    ) {
        let n_blk = 256u32;
        for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
            dev.set_device_active();
            let r = &self.ranks[idx];
            let mut lp = r.sc.logits;
            let mut pv = r.sc.argmax_pv;
            let mut pi = r.sc.argmax_pi;
            let mut vi = r.local_cfg.vocab_size as i32;
            let mut nbi = n_blk as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut lp as *mut _ as *mut _, &mut pv as *mut _ as *mut _, &mut pi as *mut _ as *mut _,
                &mut vi as *mut _ as *mut _, &mut nbi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(r.k.argmax_stage1, n_blk, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        let copy_bytes = b_cnt * (n_blk as usize) * 4;
        dev1.set_device_active();
        let _ = dev1.raw_d2d_async(self.pv1_d1, self.ranks[1].sc.argmax_pv, copy_bytes);
        let _ = dev1.raw_d2d_async(self.pi1_d1, self.ranks[1].sc.argmax_pi, copy_bytes);
        dev1.raw_event_record(self.ev_logits);
        dev0.set_device_active();
        let _ = dev0.raw_stream_wait_event(self.ev_logits);
        {
            let mut pv0 = self.ranks[0].sc.argmax_pv;
            let mut pi0 = self.ranks[0].sc.argmax_pi;
            let mut pv1 = self.pv1_d0;
            let mut pi1 = self.pi1_d0;
            let mut v0 = self.v0_count as u32;
            let mut oi = out_dev0;
            let mut om = margin_dev0;
            let mut nbi = n_blk as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 9] = [
                &mut pv0 as *mut _ as *mut _, &mut pi0 as *mut _ as *mut _,
                &mut pv1 as *mut _ as *mut _, &mut pi1 as *mut _ as *mut _,
                &mut v0 as *mut _ as *mut _,
                &mut oi as *mut _ as *mut _, &mut om as *mut _ as *mut _,
                &mut nbi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev0.raw_launch(self.ranks[0].k.argmax_stage2_dual, b_cnt as u32, 1, 1, 32, 1, 1, 0, &mut ps);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_batch_tree(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        let _g = self.mu.lock().unwrap();
        let cfg = &self.full_cfg;
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;
        if b_cnt == 0 || b_cnt > MAX_BATCH || pos0 + b_cnt > self.ranks[0].slot_ctx {
            return Err(format!("invalid TP2 batch b_cnt={} pos0={}", b_cnt, pos0));
        }

        unsafe {
            let mut in_rslots = [0usize; 2];
            let mut ple_devs = [std::ptr::null_mut(); 2];
            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                let r = &self.ranks[idx];
                r.ensure_and_sync_slot_pt(dev, slot_id, pos0 + b_cnt)?;
                let (rs, pd) = r.stage_chunk_inputs(dev, b_cnt, d, emb_batch, ple_batch);
                in_rslots[idx] = rs;
                ple_devs[idx] = pd;
                let mut ep = r.sc.emb;
                let mut rp = r.sc.res_hc;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 5] = [
                    &mut ep as *mut _ as *mut _, &mut rp as *mut _ as *mut _,
                    &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(r.k.hc_broadcast_emb, ((d as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
                if cfg.embd_norm {
                    r.launch_grouped_norm(dev, r.sc.res_hc, std::ptr::null_mut(), r.sc.res_hc, d, 1, cfg.rms_eps, b_cnt);
                }
            }

            let snap0_0 = if snap0_b >= 0 { self.ranks[0].snap_bufs[0] } else { std::ptr::null_mut() };
            let snap1_0 = if snap1_b >= 0 { self.ranks[0].snap_bufs[1] } else { std::ptr::null_mut() };
            let snap0_1 = if snap0_b >= 0 { self.ranks[1].snap_bufs[0] } else { std::ptr::null_mut() };
            let snap1_1 = if snap1_b >= 0 { self.ranks[1].snap_bufs[1] } else { std::ptr::null_mut() };

            let stream_prof = {
                static SP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *SP.get_or_init(|| std::env::var("FERRUM_STREAM_PROF").ok().as_deref() == Some("1"))
            };
            let mut sp_attn_ns = 0u64;
            let mut sp_ar_ns = 0u64;
            let mut sp_ffn_ns = 0u64;
            let sp_sync = |d0: &dyn StreamGpuDevice, d1: &dyn StreamGpuDevice| {
                if stream_prof {
                    let _ = d0.raw_stream_sync();
                    let _ = d1.raw_stream_sync();
                }
            };
            let fuse_std_norm = !cfg.arch.is_qwen4()
                && cfg.n_layers > 0
                && self.bf16_ar
                && !self.q8_ar
                && !(self.p2p_ok && dev0.device_index() != dev1.device_index())
                && d <= 10240
                && d % 32 == 0;
            if fuse_std_norm {
                for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                    dev.set_device_active();
                    let r = &self.ranks[idx];
                    r.launch_std_rms_norm(
                        dev, &r.local_cfg, "blk.0.attn_norm.weight",
                        r.sc.res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt,
                    );
                }
            }
            for l in 0..cfg.n_layers {
                let pre = format!("blk.{}", l);
                if !cfg.arch.is_qwen4() {
                    let tp0 = if stream_prof { Some(std::time::Instant::now()) } else { None };
                    for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                        dev.set_device_active();
                        let r = &self.ranks[idx];
                        if !fuse_std_norm {
                            r.launch_std_rms_norm(
                                dev, &r.local_cfg, &format!("{}.attn_norm.weight", pre),
                                r.sc.res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt,
                            );
                        }
                        r.launch_std_attn_layer(
                            dev, &r.local_cfg, l, &pre, slot_id, r.slots[slot_id].pt_dev, pos0, b_cnt,
                            tree_depths_packed, tree_anc_packed,
                        );
                    }
                    sp_sync(dev0, dev1);
                    let tp1 = tp0.map(|_| std::time::Instant::now());
                    let ffn_n = format!("{}.ffn_norm.weight", pre);
                    let alt_n = format!("{}.post_attention_norm.weight", pre);
                    let ffn_norm_name = if self.ranks[0].weights.contains_key(&ffn_n) { ffn_n } else { alt_n };
                    self.all_reduce_block_out_and_postnorm(
                        dev0, dev1, b_cnt, d, cfg.post_norm_eps, &pre, true,
                        if fuse_std_norm { Some(ffn_norm_name.as_str()) } else { None },
                        cfg.rms_eps,
                    );
                    sp_sync(dev0, dev1);
                    let tp2 = tp1.map(|_| std::time::Instant::now());

                    for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                        dev.set_device_active();
                        let r = &self.ranks[idx];
                        if fuse_std_norm {
                            let _ = r.launch_std_ffn_body_only(dev, &r.local_cfg, &pre, b_cnt);
                        } else {
                            let _ = r.launch_std_pre_ffn_norm_and_ffn(dev, &r.local_cfg, &pre, b_cnt);
                        }
                    }
                    sp_sync(dev0, dev1);
                    let tp3 = tp2.map(|_| std::time::Instant::now());
                    let next_attn_n = if fuse_std_norm && l + 1 < cfg.n_layers {
                        Some(format!("blk.{}.attn_norm.weight", l + 1))
                    } else {
                        None
                    };
                    self.all_reduce_block_out_and_postnorm(
                        dev0, dev1, b_cnt, d, cfg.post_norm_eps, &pre, false,
                        next_attn_n.as_deref(),
                        cfg.rms_eps,
                    );
                    sp_sync(dev0, dev1);
                    let tp4 = tp3.map(|_| std::time::Instant::now());
                    if let (Some(a), Some(b), Some(c), Some(dd), Some(e)) = (tp0, tp1, tp2, tp3, tp4) {
                        sp_attn_ns += b.duration_since(a).as_nanos() as u64;
                        sp_ar_ns += c.duration_since(b).as_nanos() as u64 + e.duration_since(dd).as_nanos() as u64;
                        sp_ffn_ns += dd.duration_since(c).as_nanos() as u64;
                    }

                    for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                        dev.set_device_active();
                        let r = &self.ranks[idx];
                        r.maybe_capture_dflash_tap(dev, l, r.sc.res_hc, d, b_cnt);
                    }
                    continue;
                }
                let is_recr = cfg.is_recurrent_layer(l);
                for (idx, dev, sn0, sn1) in [
                    (0usize, dev0, snap0_0, snap1_0),
                    (1usize, dev1, snap0_1, snap1_1),
                ] {
                    dev.set_device_active();
                    let r = &self.ranks[idx];
                    let lkv = &r.slots[slot_id].layers[l];
                    if lkv.ple_conv_bytes > 0 && !ple_batch.is_empty() {
                        self.run_ple_on_rank(r, dev, l, &pre, lkv, ple_devs[idx], sn0, sn1, b_cnt, snap0_b, snap1_b);
                    }
                    r.launch_hc_mix(
                        dev, &r.local_cfg,
                        &format!("{}.hc_attn_norm.weight", pre),
                        &format!("{}.hc_attn_down_inject.weight", pre),
                        &format!("{}.hc_attn_up.weight", pre),
                        r.sc.res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt,
                    );
                    if !is_recr {
                        r.launch_full_attn_layer(dev, &r.local_cfg, l, &pre, r.slots[slot_id].pt_dev, pos0, b_cnt, false);
                    } else {
                        let (sr_p, sr_s, sr_n) = if snap1_b == -2 && b_cnt >= 2 {
                            let (p, s, cap) = r.snap_ring_snapshot();
                            (p, s, cap.min((b_cnt - 1) as i32))
                        } else {
                            (std::ptr::null_mut(), 0, 0)
                        };
                        r.launch_deltanet_layer(dev, &r.local_cfg, &pre, lkv, sn0, sn1, b_cnt, snap0_b, snap1_b, sr_p, sr_s, sr_n);
                    }
                }
                self.all_reduce_block_out(dev0, dev1, b_cnt, d);

                for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                    dev.set_device_active();
                    let r = &self.ranks[idx];
                    r.launch_hc_combine(dev, &r.local_cfg, r.sc.res_hc, r.sc.block_out, b_cnt);
                    r.launch_hc_mix(
                        dev, &r.local_cfg,
                        &format!("{}.hc_ffn_norm.weight", pre),
                        &format!("{}.hc_ffn_down_inject.weight", pre),
                        &format!("{}.hc_ffn_up.weight", pre),
                        r.sc.res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt,
                    );
                    let _ = r.launch_moe_layer(dev, &r.local_cfg, &pre, b_cnt);
                }
                self.all_reduce_block_out(dev0, dev1, b_cnt, d);

                for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                    dev.set_device_active();
                    let r = &self.ranks[idx];
                    r.launch_hc_combine(dev, &r.local_cfg, r.sc.res_hc, r.sc.block_out, b_cnt);
                    r.maybe_capture_dflash_tap_hc(dev, l, r.sc.res_hc, d, hc, b_cnt);
                }
            }

            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                let r = &self.ranks[idx];
                r.finish_chunk_inputs(dev, in_rslots[idx], !ple_batch.is_empty());
                let sl = &r.slots[slot_id];
                if record_h_batch {
                    if b_cnt <= MAX_LOGIT_B && !sl.h_verify_ptr.is_null() {
                        let _ = dev.raw_d2d_async(sl.h_verify_ptr, r.sc.res_hc, b_cnt * hc_dim * 4);
                    } else {
                        let _ = dev.raw_d2d_async(r.sc.h_batch_dev, r.sc.res_hc, b_cnt * hc_dim * 4);
                    }
                }
                let last_h_src = (r.sc.res_hc as *const u8).add((b_cnt - 1) * hc_dim * 4) as *const _;
                let _ = dev.raw_d2d_async(sl.h_trunk_ptr, last_h_src, hc_dim * 4);
                if copy_snap0_to_host && snap0_b >= 0 && !r.snap_prefill_host.is_null() && r.snap_total_bytes > 0 {
                    let _ = dev.raw_d2h_async(r.snap_prefill_host, r.snap_bufs[0], r.snap_total_bytes);
                    *r.prefill_snap.lock().unwrap() = Some((slot_id, pos0 + snap0_b as usize + 1));
                }
            }

            if logit_mode == LogitMode::None {
                if sync_now {
                    dev0.set_device_active();
                    dev0.raw_stream_sync()?;
                    dev1.set_device_active();
                    dev1.raw_stream_sync()?;
                }
                return Ok(TrunkBatchOut::default());
            }
            if !sync_now {
                return Ok(TrunkBatchOut::default());
            }

            let tp_lm0 = if stream_prof { Some(std::time::Instant::now()) } else { None };
            let head_b = if last_logit_only { 1 } else { b_cnt };
            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                let r = &self.ranks[idx];
                let res_head_src = if last_logit_only && b_cnt > 1 {
                    (r.sc.res_hc as *mut u8).add((b_cnt - 1) * hc_dim * 4) as *mut _
                } else {
                    r.sc.res_hc
                };
                r.launch_output_head_proj(dev, &r.local_cfg, res_head_src, head_b);
            }

            let res = match logit_mode {
                LogitMode::None => Ok(TrunkBatchOut::default()),
                LogitMode::Argmax => {
                    self.launch_dual_argmax_with_margin(dev0, dev1, head_b, self.ranks[0].sc.argmax_out_dev, std::ptr::null_mut());
                    dev0.raw_stream_sync()?;
                    dev1.raw_stream_sync()?;
                    let mut ids = vec![0u32; head_b];
                    std::ptr::copy_nonoverlapping(self.ranks[0].sc.argmax_out_host as *const u32, ids.as_mut_ptr(), head_b);
                    Ok(TrunkBatchOut { argmax_ids: ids, topk: Vec::new(), logits: Vec::new() })
                }
                LogitMode::TopK(req_k) => {
                    let k0 = self.ranks[0].launch_topk(dev0, self.ranks[0].local_cfg.vocab_size, head_b, req_k, self.ranks[0].sc.topk_out_dev);
                    let k1 = self.ranks[1].launch_topk(dev1, self.ranks[1].local_cfg.vocab_size, head_b, req_k, self.ranks[1].sc.topk_out_dev);
                    if let (Some(ke0), Some(ke1)) = (k0, k1) {
                        dev0.raw_stream_sync()?;
                        dev1.raw_stream_sync()?;
                        let s0 = std::slice::from_raw_parts(self.ranks[0].sc.topk_out_host as *const TopKPair, head_b * ke0);
                        let s1 = std::slice::from_raw_parts(self.ranks[1].sc.topk_out_host as *const TopKPair, head_b * ke1);
                        let mut rows = Vec::with_capacity(head_b);
                        for b in 0..head_b {
                            let mut merged: Vec<(u32, f32)> = Vec::with_capacity(ke0 + ke1);
                            for p in &s0[b * ke0..(b + 1) * ke0] {
                                merged.push((p.id, p.val));
                            }
                            for p in &s1[b * ke1..(b + 1) * ke1] {
                                merged.push((p.id + self.v0_count as u32, p.val));
                            }
                            merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
                            merged.truncate(req_k.min(self.full_cfg.vocab_size));
                            rows.push(merged);
                        }
                        Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk: rows, logits: Vec::new() })
                    } else {
                        let v0 = self.ranks[0].local_cfg.vocab_size;
                        let v1 = self.ranks[1].local_cfg.vocab_size;
                        dev0.set_device_active();
                        let _ = dev0.raw_d2h_async(self.ranks[0].sc.logits_host, self.ranks[0].sc.logits, head_b * v0 * 4);
                        dev1.set_device_active();
                        let _ = dev1.raw_d2h_async(self.ranks[1].sc.logits_host, self.ranks[1].sc.logits, head_b * v1 * 4);
                        dev0.raw_stream_sync()?;
                        dev1.raw_stream_sync()?;
                        let mut logits = vec![0.0f32; head_b * self.full_cfg.vocab_size];
                        for b in 0..head_b {
                            let dst = &mut logits[b * self.full_cfg.vocab_size..(b + 1) * self.full_cfg.vocab_size];
                            std::ptr::copy_nonoverlapping((self.ranks[0].sc.logits_host as *const f32).add(b * v0), dst.as_mut_ptr(), v0);
                            std::ptr::copy_nonoverlapping((self.ranks[1].sc.logits_host as *const f32).add(b * v1), dst[v0..].as_mut_ptr(), v1);
                        }
                        Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk: Vec::new(), logits })
                    }
                }
                LogitMode::Full => {
                    let v0 = self.ranks[0].local_cfg.vocab_size;
                    let v1 = self.ranks[1].local_cfg.vocab_size;
                    dev0.set_device_active();
                    let _ = dev0.raw_d2h_async(self.ranks[0].sc.logits_host, self.ranks[0].sc.logits, head_b * v0 * 4);
                    dev1.set_device_active();
                    let _ = dev1.raw_d2h_async(self.ranks[1].sc.logits_host, self.ranks[1].sc.logits, head_b * v1 * 4);
                    dev0.raw_stream_sync()?;
                    dev1.raw_stream_sync()?;
                    let mut logits = vec![0.0f32; head_b * self.full_cfg.vocab_size];
                    for b in 0..head_b {
                        let dst = &mut logits[b * self.full_cfg.vocab_size..(b + 1) * self.full_cfg.vocab_size];
                        std::ptr::copy_nonoverlapping((self.ranks[0].sc.logits_host as *const f32).add(b * v0), dst.as_mut_ptr(), v0);
                        std::ptr::copy_nonoverlapping((self.ranks[1].sc.logits_host as *const f32).add(b * v1), dst[v0..].as_mut_ptr(), v1);
                    }
                    Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk: Vec::new(), logits })
                }
            };
            if stream_prof && !cfg.arch.is_qwen4() {
                if let Some(lm0) = tp_lm0 {
                    let lm_ns = lm0.elapsed().as_nanos() as u64;
                    eprintln!(
                        "ferrum-stream-prof: b={} attn={:.2}ms ffn={:.2}ms ar+post={:.2}ms lm={:.2}ms sum={:.2}ms",
                        b_cnt,
                        sp_attn_ns as f64 / 1e6,
                        sp_ffn_ns as f64 / 1e6,
                        sp_ar_ns as f64 / 1e6,
                        lm_ns as f64 / 1e6,
                        (sp_attn_ns + sp_ffn_ns + sp_ar_ns + lm_ns) as f64 / 1e6,
                    );
                }
            }
            res
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_dual_mtp_block(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        layer_idx: usize,
        pre: &str,
        slot_id: usize,
        emb_ptrs: [*mut core::ffi::c_void; 2],
        h_ptrs: [*mut core::ffi::c_void; 2],
        pos0: usize,
        b_cnt: usize,
        emit_tok: bool,
        tok_out_dev0: *mut core::ffi::c_void,
        margin_out_dev0: *mut core::ffi::c_void,
    ) {
        let d = self.full_cfg.n_embd;
        let hc = self.full_cfg.hc_count;
        let hc_dim = d * hc;

        for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
            dev.set_device_active();
            let r = &self.ranks[idx];
            let enw = r.weights.get(&format!("{}.nextn.enorm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let hnw = r.weights.get(&format!("{}.nextn.hnorm.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let Some(&weh) = r.weights.get(&format!("{}.nextn.eh_proj.weight", pre)) else { return };
            r.launch_grouped_norm(dev, emb_ptrs[idx], enw, r.sc.mtp_e_norm, d, 1, r.local_cfg.rms_eps, b_cnt);
            r.launch_grouped_norm(dev, h_ptrs[idx], hnw, r.sc.mtp_h_norm, d, hc, r.local_cfg.rms_eps, b_cnt);
            {
                let mut ep = r.sc.mtp_e_norm;
                let mut hp = r.sc.mtp_h_norm;
                let mut eh = r.sc.mtp_eh_in;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 6] = [
                    &mut ep as *mut _ as *mut _, &mut hp as *mut _ as *mut _, &mut eh as *mut _ as *mut _,
                    &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(r.k.mtp_concat_eh, hc as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            }
            r.launch_quant(dev, r.sc.mtp_eh_in, r.sc.mtp_eh_q, b_cnt * hc * d * 2);
            r.launch_gemm(dev, weh, r.sc.mtp_eh_in, r.sc.mtp_eh_q, r.sc.mtp_res_hc, b_cnt * hc, d);
            r.launch_hc_mix(
                dev, &r.local_cfg,
                &format!("{}.hc_attn_norm.weight", pre),
                &format!("{}.hc_attn_down_inject.weight", pre),
                &format!("{}.hc_attn_up.weight", pre),
                r.sc.mtp_res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt,
            );
            r.launch_full_attn_layer(dev, &r.local_cfg, layer_idx, pre, r.slots[slot_id].pt_dev, pos0, b_cnt, !emit_tok);
        }
        if !emit_tok {
            return;
        }
        self.all_reduce_block_out(dev0, dev1, b_cnt, d);
        for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
            dev.set_device_active();
            let r = &self.ranks[idx];
            r.launch_hc_combine(dev, &r.local_cfg, r.sc.mtp_res_hc, r.sc.block_out, b_cnt);
            r.launch_hc_mix(
                dev, &r.local_cfg,
                &format!("{}.hc_ffn_norm.weight", pre),
                &format!("{}.hc_ffn_down_inject.weight", pre),
                &format!("{}.hc_ffn_up.weight", pre),
                r.sc.mtp_res_hc, r.sc.block_in, r.sc.block_in_q, b_cnt,
            );
            let _ = r.launch_moe_layer(dev, &r.local_cfg, pre, b_cnt);
        }
        self.all_reduce_block_out(dev0, dev1, b_cnt, d);
        for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
            dev.set_device_active();
            let r = &self.ranks[idx];
            r.launch_hc_combine(dev, &r.local_cfg, r.sc.mtp_res_hc, r.sc.block_out, b_cnt);
            let last_res = if b_cnt > 1 {
                (r.sc.mtp_res_hc as *mut u8).add((b_cnt - 1) * hc_dim * 4) as *mut _
            } else {
                r.sc.mtp_res_hc
            };
            r.launch_hc_mix(
                dev, &r.local_cfg,
                &format!("{}.nextn.hc_head_norm.weight", pre),
                &format!("{}.nextn.hc_head_down.weight", pre),
                &format!("{}.nextn.hc_head_up.weight", pre),
                last_res, r.sc.block_in, r.sc.block_in_q, 1,
            );
            if let Some(&wout) = r.weights.get("output.weight") {
                r.launch_gemm(dev, wout, r.sc.block_in, r.sc.block_in_q, r.sc.logits, 1, r.local_cfg.vocab_size);
            }
        }
        self.launch_dual_argmax_with_margin(dev0, dev1, 1, tok_out_dev0, margin_out_dev0);
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_refresh_and_draft<F: FnOnce()>(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        refresh_embs: &[f32],
        refresh_h_idx: &[usize],
        refresh_pos0: usize,
        cur_emb: &[f32],
        cur_pos: usize,
        n_draft: usize,
        on_before_sync: F,
    ) -> Result<(Vec<u32>, f32), String> {
        let mut cb_opt = Some(on_before_sync);
        if self.full_cfg.n_nextn_layers == 0 || n_draft == 0 {
            if let Some(cb) = cb_opt.take() { cb(); }
            return Ok((Vec::new(), 0.0));
        }
        let mtp_l = self.full_cfg.n_layers;
        let pre = format!("blk.{}", mtp_l);
        if !self.ranks[0].weights.contains_key(&format!("{}.nextn.eh_proj.weight", pre)) {
            if let Some(cb) = cb_opt.take() { cb(); }
            return Ok((Vec::new(), 0.0));
        }
        let _g = self.mu.lock().unwrap();
        let d = self.full_cfg.n_embd;
        let hc_dim = d * self.full_cfg.hc_count;
        let r_cnt = refresh_h_idx.len();
        let max_mtp_tok = (if r_cnt > 0 { refresh_pos0 + r_cnt } else { 0 })
            .max(cur_pos + n_draft.min(2))
            .min(self.ranks[0].slot_ctx);

        unsafe {
            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                self.ranks[idx].ensure_and_sync_slot_pt(dev, slot_id, max_mtp_tok)?;
            }
            if r_cnt > 0 && refresh_embs.len() == r_cnt * d && refresh_pos0 + r_cnt <= self.ranks[0].slot_ctx {
                for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                    dev.set_device_active();
                    let r = &self.ranks[idx];
                    let sl = &r.slots[slot_id];
                    let _ = r.stage_chunk_inputs(dev, r_cnt, d, refresh_embs, &[]);
                    let h_src_base = if !sl.h_verify_ptr.is_null() { sl.h_verify_ptr as *const u8 } else { r.sc.h_batch_dev as *const u8 };
                    for (bi, &hi) in refresh_h_idx.iter().enumerate() {
                        let dst = (r.sc.mtp_h_in as *mut u8).add(bi * hc_dim * 4) as *mut _;
                        let src = h_src_base.add(hi * hc_dim * 4) as *const _;
                        let _ = dev.raw_d2d_async(dst, src, hc_dim * 4);
                    }
                }
                self.launch_dual_mtp_block(
                    dev0, dev1, mtp_l, &pre, slot_id,
                    [self.ranks[0].sc.emb, self.ranks[1].sc.emb],
                    [self.ranks[0].sc.mtp_h_in, self.ranks[1].sc.mtp_h_in],
                    refresh_pos0, r_cnt, false, std::ptr::null_mut(), std::ptr::null_mut(),
                );
            }

            // Draft 1
            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                let r = &self.ranks[idx];
                let _ = r.stage_chunk_inputs(dev, 1, d, cur_emb, &[]);
            }
            let d1_margin_dev = (self.ranks[0].sc.draft_out_dev as *mut u8).add(8) as *mut _;
            self.launch_dual_mtp_block(
                dev0, dev1, mtp_l, &pre, slot_id,
                [self.ranks[0].sc.emb, self.ranks[1].sc.emb],
                [self.ranks[0].slots[slot_id].h_trunk_ptr, self.ranks[1].slots[slot_id].h_trunk_ptr],
                cur_pos, 1, true, self.ranks[0].sc.draft_out_dev, d1_margin_dev,
            );

            // Draft 2 chained 100% on-GPU across BOTH ranks via portable 4B token bridge!
            let actual_draft = if n_draft >= 2
                && cur_pos + 2 < self.ranks[0].slot_ctx
                && self.ranks[0].weights.contains_key("token_embd.weight")
                && self.ranks[1].weights.contains_key("token_embd.weight")
            {
                dev0.set_device_active();
                let _ = dev0.raw_d2d_async(self.mtp_tok_d0, self.ranks[0].sc.draft_out_dev, 4);
                dev0.raw_event_record(self.ev_mtp_tok);
                dev1.set_device_active();
                let _ = dev1.raw_stream_wait_event(self.ev_mtp_tok);
                for (idx, dev, tok_p) in [
                    (0usize, dev0, self.ranks[0].sc.draft_out_dev),
                    (1usize, dev1, self.mtp_tok_d1),
                ] {
                    dev.set_device_active();
                    let r = &self.ranks[idx];
                    let wemb = r.weights["token_embd.weight"];
                    let emb_fn = match wemb.qtype {
                        GgmlType::Q5K => r.k.embed_tok_q5_k,
                        _ => r.k.embed_tok_f32,
                    };
                    let mut wp = wemb.ptr;
                    let mut tp = tok_p;
                    let mut ci = d as i32;
                    let mut op = r.sc.emb;
                    let mut ps: [*mut core::ffi::c_void; 4] = [
                        &mut wp as *mut _ as *mut _, &mut tp as *mut _ as *mut _,
                        &mut ci as *mut _ as *mut _, &mut op as *mut _ as *mut _,
                    ];
                    let _ = dev.raw_launch(emb_fn, 1, 1, 1, 256, 1, 1, 0, &mut ps);
                }
                let d2_out = (self.ranks[0].sc.draft_out_dev as *mut u8).add(4) as *mut _;
                self.launch_dual_mtp_block(
                    dev0, dev1, mtp_l, &pre, slot_id,
                    [self.ranks[0].sc.emb, self.ranks[1].sc.emb],
                    [self.ranks[0].sc.mtp_res_hc, self.ranks[1].sc.mtp_res_hc],
                    cur_pos + 1, 1, true, d2_out, std::ptr::null_mut(),
                );
                2usize
            } else {
                1usize
            };

            if let Some(cb) = cb_opt.take() { cb(); }
            dev0.raw_stream_sync()?;
            dev1.raw_stream_sync()?;
            let mut out = vec![0u32; actual_draft];
            std::ptr::copy_nonoverlapping(self.ranks[0].sc.draft_out_host as *const u32, out.as_mut_ptr(), actual_draft);
            let d1_margin = *((self.ranks[0].sc.draft_out_host as *const u8).add(8) as *const f32);
            Ok((out, if d1_margin.is_finite() { d1_margin } else { 10.0 }))
        }
    }

    fn mtp_prefill_kv(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        embs: &[f32],
        pos0: usize,
        b_cnt: usize,
    ) -> Result<(), String> {
        if self.full_cfg.n_nextn_layers == 0 || b_cnt == 0 || pos0 + b_cnt > self.ranks[0].slot_ctx {
            return Ok(());
        }
        let mtp_l = self.full_cfg.n_layers;
        let pre = format!("blk.{}", mtp_l);
        if !self.ranks[0].weights.contains_key(&format!("{}.nextn.eh_proj.weight", pre)) {
            return Ok(());
        }
        let _g = self.mu.lock().unwrap();
        let d = self.full_cfg.n_embd;
        unsafe {
            for (idx, dev) in [(0usize, dev0), (1usize, dev1)] {
                dev.set_device_active();
                let r = &self.ranks[idx];
                r.ensure_and_sync_slot_pt(dev, slot_id, pos0 + b_cnt)?;
                let _ = r.stage_chunk_inputs(dev, b_cnt, d, embs, &[]);
            }
            self.launch_dual_mtp_block(
                dev0, dev1, mtp_l, &pre, slot_id,
                [self.ranks[0].sc.emb, self.ranks[1].sc.emb],
                [self.ranks[0].sc.h_batch_dev, self.ranks[1].sc.h_batch_dev],
                pos0, b_cnt, false, std::ptr::null_mut(), std::ptr::null_mut(),
            );
        }
        Ok(())
    }

    fn save_slot_recurrent_to_host(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot: &mut crate::kv_cache::Slot,
    ) {
        let _g = self.mu.lock().unwrap();
        let nk = self.full_cfg.ssm_group_count;
        let nv = self.full_cfg.ssm_time_step_rank;
        let hd = self.full_cfg.ssm_state_size;
        let ks = self.full_cfg.ssm_conv_kernel;
        for (rank_idx, dev) in [(0usize, dev0), (1usize, dev1)] {
            let r = &self.ranks[rank_idx];
            let sl = &r.slots[slot.id];
            dev.set_device_active();
            for (l, (lg, lh)) in sl.layers.iter().zip(slot.layers.iter_mut()).enumerate() {
                let _ = l;
                if lg.ssm_bytes > 0 {
                    let mut part = vec![0.0f32; lg.ssm_bytes / 4];
                    unsafe { let _ = dev.raw_d2h_async(part.as_mut_ptr() as *mut _, lg.ssm_ptr, lg.ssm_bytes); }
                    let _ = dev.raw_stream_sync();
                    merge_deltanet_ssm_state(&mut lh.ssm_state, &part, nk, nv, hd, rank_idx);
                }
                if lg.conv_bytes > 0 {
                    let mut part = vec![0.0f32; lg.conv_bytes / 4];
                    unsafe { let _ = dev.raw_d2h_async(part.as_mut_ptr() as *mut _, lg.conv_ptr, lg.conv_bytes); }
                    let _ = dev.raw_stream_sync();
                    merge_deltanet_conv_state(&mut lh.conv_state, &part, nk, nv, hd, ks, rank_idx);
                }
                if rank_idx == 0 && lg.ple_conv_bytes > 0 && lh.ple_conv_state.len() * 4 == lg.ple_conv_bytes {
                    unsafe { let _ = dev.raw_d2h_async(lh.ple_conv_state.as_mut_ptr() as *mut _, lg.ple_conv_ptr, lg.ple_conv_bytes); }
                }
            }
            if rank_idx == 0 && !sl.h_trunk_ptr.is_null() && slot.last_h_nextn.len() == r.hc_dim {
                unsafe { let _ = dev.raw_d2h_async(slot.last_h_nextn.as_mut_ptr() as *mut _, sl.h_trunk_ptr, r.hc_dim * 4); }
            }
            let _ = dev.raw_stream_sync();
        }
    }

    fn restore_slot_recurrent_from_host(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot: &crate::kv_cache::Slot,
    ) {
        let _g = self.mu.lock().unwrap();
        let nk = self.full_cfg.ssm_group_count;
        let nv = self.full_cfg.ssm_time_step_rank;
        let hd = self.full_cfg.ssm_state_size;
        let ks = self.full_cfg.ssm_conv_kernel;
        for (rank_idx, dev) in [(0usize, dev0), (1usize, dev1)] {
            let r = &self.ranks[rank_idx];
            let sl = &r.slots[slot.id];
            dev.set_device_active();
            for (lg, lh) in sl.layers.iter().zip(slot.layers.iter()) {
                if lg.ssm_bytes > 0 && !lh.ssm_state.is_empty() {
                    let part = split_deltanet_ssm_state(&lh.ssm_state, nk, nv, hd, rank_idx);
                    if part.len() * 4 == lg.ssm_bytes {
                        unsafe { let _ = dev.raw_h2d_async(lg.ssm_ptr, part.as_ptr() as *const _, lg.ssm_bytes); }
                        let _ = dev.raw_stream_sync();
                    }
                }
                if lg.conv_bytes > 0 && !lh.conv_state.is_empty() {
                    let part = split_deltanet_conv_state(&lh.conv_state, nk, nv, hd, ks, rank_idx);
                    if part.len() * 4 == lg.conv_bytes {
                        unsafe { let _ = dev.raw_h2d_async(lg.conv_ptr, part.as_ptr() as *const _, lg.conv_bytes); }
                        let _ = dev.raw_stream_sync();
                    }
                }
                if lg.ple_conv_bytes > 0 && lh.ple_conv_state.len() * 4 == lg.ple_conv_bytes {
                    unsafe { let _ = dev.raw_h2d_async(lg.ple_conv_ptr, lh.ple_conv_state.as_ptr() as *const _, lg.ple_conv_bytes); }
                }
            }
            if !sl.h_trunk_ptr.is_null() && slot.last_h_nextn.len() == r.hc_dim {
                unsafe { let _ = dev.raw_h2d_async(sl.h_trunk_ptr, slot.last_h_nextn.as_ptr() as *const _, r.hc_dim * 4); }
            }
            let _ = dev.raw_stream_sync();
        }
    }

    fn take_prefill_snap_to_slot(&self, slot: &mut crate::kv_cache::Slot) {
        let m0 = *self.ranks[0].prefill_snap.lock().unwrap();
        let m1 = *self.ranks[1].prefill_snap.lock().unwrap();
        let (Some((s0, pos)), Some((s1, _))) = (m0, m1) else { return };
        if s0 != slot.id || s1 != slot.id {
            return;
        }
        *self.ranks[0].prefill_snap.lock().unwrap() = None;
        *self.ranks[1].prefill_snap.lock().unwrap() = None;
        let nk = self.full_cfg.ssm_group_count;
        let nv = self.full_cfg.ssm_time_step_rank;
        let hd = self.full_cfg.ssm_state_size;
        let ks = self.full_cfg.ssm_conv_kernel;
        let mut layers = Vec::with_capacity(slot.layers.len());
        for (l, lh) in slot.layers.iter().enumerate() {
            let mut ssm_state = vec![0.0f32; lh.ssm_state.len()];
            let mut conv_state = vec![0.0f32; lh.conv_state.len()];
            let mut ple_conv_state = vec![0.0f32; lh.ple_conv_state.len()];
            for rank_idx in 0..2 {
                let r = &self.ranks[rank_idx];
                let lg = &r.slots[slot.id].layers[l];
                if r.snap_prefill_host.is_null() { continue; }
                let base = r.snap_prefill_host as *const u8;
                unsafe {
                    if lg.ssm_bytes > 0 && !ssm_state.is_empty() {
                        let part = std::slice::from_raw_parts(base.add(lg.snap_ssm_off) as *const f32, lg.ssm_bytes / 4);
                        merge_deltanet_ssm_state(&mut ssm_state, part, nk, nv, hd, rank_idx);
                    }
                    if lg.conv_bytes > 0 && !conv_state.is_empty() {
                        let part = std::slice::from_raw_parts(base.add(lg.snap_conv_off) as *const f32, lg.conv_bytes / 4);
                        merge_deltanet_conv_state(&mut conv_state, part, nk, nv, hd, ks, rank_idx);
                    }
                    if rank_idx == 0 && lg.ple_conv_bytes > 0 && ple_conv_state.len() * 4 == lg.ple_conv_bytes {
                        std::ptr::copy_nonoverlapping(base.add(lg.snap_ple_off) as *const f32, ple_conv_state.as_mut_ptr(), ple_conv_state.len());
                    }
                }
            }
            layers.push(crate::kv_cache::RecurrentLayerSnap { ssm_state, conv_state, ple_conv_state });
        }
        slot.save_checkpoint_at(pos, vec![0.0f32; self.ranks[0].hc_dim], layers);
    }

    fn free_all(&mut self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice) {
        let _ = (self.ring_bytes, self.moe_ep, self.pv1_host, self.pi1_host);
        self.ranks[0].free_all(dev0);
        self.ranks[1].free_all(dev1);
        if self.p2p_ok && dev0.device_index() != dev1.device_index() {
            dev0.raw_free_dev(self.ring_own_dev[0]);
            dev0.raw_free_dev(self.ring_peer_view[0]);
            dev1.raw_free_dev(self.ring_own_dev[1]);
            dev1.raw_free_dev(self.ring_peer_view[1]);
        } else {
            dev0.raw_free_host(self.ring_host[0]);
            dev1.raw_free_host(self.ring_host[1]);
        }
        for i in 0..TP_EV_RING {
            dev0.raw_event_destroy(self.ev_ready[0][i]);
            dev0.raw_event_destroy(self.ev_done[0][i]);
            dev1.raw_event_destroy(self.ev_ready[1][i]);
            dev1.raw_event_destroy(self.ev_done[1][i]);
        }
        dev0.raw_free_host(self.mtp_tok_host);
        dev0.raw_event_destroy(self.ev_mtp_tok);
        dev1.raw_free_host(self.pv1_host);
        dev1.raw_free_host(self.pi1_host);
        dev1.raw_event_destroy(self.ev_logits);
    }
}

impl Pp2StreamPlan {
    #[allow(clippy::too_many_arguments)]
    fn try_build(
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        gguf: &GgufModelFile,
        cfg: &ModelConfig,
        n_slots: usize,
        slot_ctx: usize,
        total_ctx: usize,
        unified_kv: bool,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
        n_cpu_moe: usize,
        p2p_ok: bool,
    ) -> Result<Self, String> {
        if cfg.n_layers < 2 {
            return Err("need >= 2 layers for PP=2".to_string());
        }
        // Balance VRAM bytes across Stage 0 (`0..mid`) and Stage 1 (`mid..N + MTP + output`)
        let mut layer_bytes = vec![0u64; cfg.n_layers];
        let mut tail_bytes = 0u64;
        let tied_output = !gguf.tensors.contains_key("output.weight");
        for (nm, ti) in &gguf.tensors {
            if nm.contains("per_layer_token_embd") { continue; }
            if nm == "token_embd.weight" && cfg.n_nextn_layers == 0 && !tied_output { continue; }
            if let Some(rest) = nm.strip_prefix("blk.") {
                if let Some(dot) = rest.find('.') {
                    if let Ok(idx) = rest[..dot].parse::<usize>() {
                        if idx < cfg.n_layers {
                            layer_bytes[idx] += ti.byte_len as u64;
                        } else {
                            tail_bytes += ti.byte_len as u64;
                        }
                        continue;
                    }
                }
            }
            tail_bytes += ti.byte_len as u64;
        }
        let total_b: u64 = layer_bytes.iter().sum::<u64>() + tail_bytes;
        let target0 = total_b / 2;
        let mut acc = 0u64;
        let mut best_mid = cfg.n_layers / 2;
        let mut best_diff = u64::MAX;
        for (i, &lb) in layer_bytes.iter().enumerate().take(cfg.n_layers - 1) {
            acc += lb;
            let diff = acc.abs_diff(target0);
            if diff < best_diff {
                best_diff = diff;
                best_mid = i + 1;
            }
        }
        let mid_layer = best_mid.clamp(1, cfg.n_layers - 1);

        let stage0 = GpuStreamPlan::try_build_sharded(
            dev0, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
            vram_reserve_mb, n_cpu_moe,
            ShardSpec::PpStage { layer_start: 0, layer_end: mid_layer, has_mtp: false, has_head: false },
        )?;
        let stage1 = GpuStreamPlan::try_build_sharded(
            dev1, gguf, cfg, n_slots, slot_ctx, total_ctx, unified_kv, ctk, ctv,
            vram_reserve_mb, n_cpu_moe,
            ShardSpec::PpStage { layer_start: mid_layer, layer_end: cfg.n_layers, has_mtp: cfg.n_nextn_layers > 0, has_head: true },
        )?;

        let handoff_bytes = (MAX_BATCH * cfg.n_embd * cfg.hc_count * 4).max(16);
        let (handoff_host, handoff_d0, handoff_d1) = if p2p_ok && dev0.device_index() != dev1.device_index() {
            let d0 = dev0.raw_alloc_dev(handoff_bytes)?;
            let d1 = dev1.raw_alloc_dev(handoff_bytes)?;
            (std::ptr::null_mut(), d0, d1)
        } else {
            let (h, d0) = dev0.raw_alloc_mapped_portable(handoff_bytes)?;
            let d1 = dev1.raw_host_to_dev_ptr(h)?;
            (h, d0, d1)
        };
        let ev_handoff = dev0.raw_event_create_fast().ok_or_else(|| "ev_handoff failed".to_string())?;
        let ev_handoff_done = dev1.raw_event_create_fast().ok_or_else(|| "ev_handoff_done failed".to_string())?;
        let vram_used_bytes = stage0.vram_used_bytes + stage1.vram_used_bytes;
        let mapped_used_bytes = stage0.mapped_used_bytes + stage1.mapped_used_bytes;
        eprintln!(
            "ferrum-multi-gpu: PP=2 ready (p2p={}, layers=0..{} | {}..{}, vram={:.1}+{:.1} MiB, mapped={:.1}+{:.1} MiB)",
            p2p_ok,
            mid_layer,
            mid_layer,
            cfg.n_layers,
            stage0.vram_used_bytes as f64 / (1024.0 * 1024.0),
            stage1.vram_used_bytes as f64 / (1024.0 * 1024.0),
            stage0.mapped_used_bytes as f64 / (1024.0 * 1024.0),
            stage1.mapped_used_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(Self {
            stage0, stage1, p2p_ok, handoff_bytes, handoff_host, handoff_d0, handoff_d1,
            ev_handoff, ev_handoff_done, decode_waiters: AtomicUsize::new(0), vram_used_bytes, mapped_used_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_batch_tree(
        &self,
        dev0: &dyn StreamGpuDevice,
        dev1: &dyn StreamGpuDevice,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
        emb_batch: &[f32],
        ple_batch: &[f32],
        snap0_b: i32,
        snap1_b: i32,
        copy_snap0_to_host: bool,
        logit_mode: LogitMode,
        last_logit_only: bool,
        record_h_batch: bool,
        sync_now: bool,
        tree_depths_packed: u64,
        tree_anc_packed: u64,
    ) -> Result<TrunkBatchOut, String> {
        let s0 = &self.stage0;
        let s1 = &self.stage1;
        let cfg = &s1.local_cfg;
        let d = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = d * hc;
        let xfer_bytes = b_cnt * hc_dim * 4;

        // Stage 0 executes layers `0..mid_layer` on `dev0` under its own independent lock!
        {
            let _g0 = s0.mu.lock().unwrap();
            dev0.set_device_active();
            unsafe {
                s0.ensure_and_sync_slot_pt(dev0, slot_id, pos0 + b_cnt)?;
                let (in_rslot0, ple_dev0) = s0.stage_chunk_inputs(dev0, b_cnt, d, emb_batch, ple_batch);
                let mut ep = s0.sc.emb;
                let mut rp = s0.sc.res_hc;
                let mut di = d as i32;
                let mut hci = hc as i32;
                let mut bc = b_cnt as i32;
                let mut ps: [*mut core::ffi::c_void; 5] = [
                    &mut ep as *mut _ as *mut _, &mut rp as *mut _ as *mut _,
                    &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
                ];
                let _ = dev0.raw_launch(s0.k.hc_broadcast_emb, ((d as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
                if cfg.embd_norm {
                    s0.launch_grouped_norm(dev0, s0.sc.res_hc, std::ptr::null_mut(), s0.sc.res_hc, d, 1, cfg.rms_eps, b_cnt);
                }

                let snap0 = if snap0_b >= 0 { s0.snap_bufs[0] } else { std::ptr::null_mut() };
                let snap1 = if snap1_b >= 0 { s0.snap_bufs[1] } else { std::ptr::null_mut() };
                let sl = &s0.slots[slot_id];
                for l in s0.layer_start..s0.layer_end {
                    let pre = format!("blk.{}", l);
                    if !cfg.arch.is_qwen4() {
                        s0.launch_std_rms_norm(
                            dev0, &s0.local_cfg, &format!("{}.attn_norm.weight", pre),
                            s0.sc.res_hc, s0.sc.block_in, s0.sc.block_in_q, b_cnt,
                        );
                        s0.launch_std_attn_layer(
                            dev0, &s0.local_cfg, l, &pre, slot_id, sl.pt_dev, pos0, b_cnt,
                            tree_depths_packed, tree_anc_packed,
                        );
                        s0.launch_std_post_attn_add(dev0, &s0.local_cfg, &pre, b_cnt);
                        let _ = s0.launch_std_pre_ffn_norm_and_ffn(dev0, &s0.local_cfg, &pre, b_cnt);
                        s0.launch_std_post_ffn_add(dev0, &s0.local_cfg, &pre, b_cnt);
                        continue;
                    }
                    let lkv = &sl.layers[l];
                    if lkv.ple_conv_bytes > 0 && !ple_batch.is_empty() {
                        run_ple_helper(s0, dev0, &pre, lkv, ple_dev0, snap0, snap1, b_cnt, snap0_b, snap1_b);
                    }
                    s0.launch_hc_mix(
                        dev0, &s0.local_cfg,
                        &format!("{}.hc_attn_norm.weight", pre),
                        &format!("{}.hc_attn_down_inject.weight", pre),
                        &format!("{}.hc_attn_up.weight", pre),
                        s0.sc.res_hc, s0.sc.block_in, s0.sc.block_in_q, b_cnt,
                    );
                    if !cfg.is_recurrent_layer(l) {
                        s0.launch_full_attn_layer(dev0, &s0.local_cfg, l, &pre, sl.pt_dev, pos0, b_cnt, false);
                    } else {
                        s0.launch_deltanet_layer(dev0, &s0.local_cfg, &pre, lkv, snap0, snap1, b_cnt, snap0_b, snap1_b, std::ptr::null_mut(), 0, 0);
                    }
                    s0.launch_hc_combine(dev0, &s0.local_cfg, s0.sc.res_hc, s0.sc.block_out, b_cnt);
                    s0.launch_hc_mix(
                        dev0, &s0.local_cfg,
                        &format!("{}.hc_ffn_norm.weight", pre),
                        &format!("{}.hc_ffn_down_inject.weight", pre),
                        &format!("{}.hc_ffn_up.weight", pre),
                        s0.sc.res_hc, s0.sc.block_in, s0.sc.block_in_q, b_cnt,
                    );
                    let _ = s0.launch_moe_layer(dev0, &s0.local_cfg, &pre, b_cnt);
                    s0.launch_hc_combine(dev0, &s0.local_cfg, s0.sc.res_hc, s0.sc.block_out, b_cnt);
                }
                s0.finish_chunk_inputs(dev0, in_rslot0, !ple_batch.is_empty());
                if copy_snap0_to_host && snap0_b >= 0 && !s0.snap_prefill_host.is_null() && s0.snap_total_bytes > 0 {
                    let _ = dev0.raw_d2h_async(s0.snap_prefill_host, s0.snap_bufs[0], s0.snap_total_bytes);
                    *s0.prefill_snap.lock().unwrap() = Some((slot_id, pos0 + snap0_b as usize + 1));
                }
                let _ = dev0.raw_stream_wait_event(self.ev_handoff_done);
                let _ = dev0.raw_d2d_async(self.handoff_d0, s0.sc.res_hc, xfer_bytes);
                dev0.raw_event_record(self.ev_handoff);
            }
        }

        // Stage 1 executes layers `mid_layer..N` + output head on `dev1`!
        let _g1 = s1.mu.lock().unwrap();
        dev1.set_device_active();
        unsafe {
            s1.ensure_and_sync_slot_pt(dev1, slot_id, pos0 + b_cnt)?;
            let (in_rslot1, ple_dev1) = if !ple_batch.is_empty() {
                s1.stage_chunk_inputs(dev1, b_cnt, d, &[], ple_batch)
            } else {
                (0usize, s1.sc.ple_emb_mapped_dev)
            };
            let _ = dev1.raw_stream_wait_event(self.ev_handoff);
            if self.p2p_ok && dev0.device_index() != dev1.device_index() {
                let _ = dev1.raw_peer_copy_async(s1.sc.res_hc, dev0, self.handoff_d0, xfer_bytes);
            } else {
                let _ = dev1.raw_d2d_async(s1.sc.res_hc, self.handoff_d1, xfer_bytes);
            }
            dev1.raw_event_record(self.ev_handoff_done);
            let snap0 = if snap0_b >= 0 { s1.snap_bufs[0] } else { std::ptr::null_mut() };
            let snap1 = if snap1_b >= 0 { s1.snap_bufs[1] } else { std::ptr::null_mut() };
            let sl = &s1.slots[slot_id];
            for l in s1.layer_start..s1.layer_end {
                let pre = format!("blk.{}", l);
                if !cfg.arch.is_qwen4() {
                    s1.launch_std_rms_norm(
                        dev1, &s1.local_cfg, &format!("{}.attn_norm.weight", pre),
                        s1.sc.res_hc, s1.sc.block_in, s1.sc.block_in_q, b_cnt,
                    );
                    s1.launch_std_attn_layer(
                        dev1, &s1.local_cfg, l, &pre, slot_id, sl.pt_dev, pos0, b_cnt,
                        tree_depths_packed, tree_anc_packed,
                    );
                    s1.launch_std_post_attn_add(dev1, &s1.local_cfg, &pre, b_cnt);
                    let _ = s1.launch_std_pre_ffn_norm_and_ffn(dev1, &s1.local_cfg, &pre, b_cnt);
                    s1.launch_std_post_ffn_add(dev1, &s1.local_cfg, &pre, b_cnt);
                    continue;
                }
                let lkv = &sl.layers[l];
                if lkv.ple_conv_bytes > 0 && !ple_batch.is_empty() {
                    run_ple_helper(s1, dev1, &pre, lkv, ple_dev1, snap0, snap1, b_cnt, snap0_b, snap1_b);
                }
                s1.launch_hc_mix(
                    dev1, &s1.local_cfg,
                    &format!("{}.hc_attn_norm.weight", pre),
                    &format!("{}.hc_attn_down_inject.weight", pre),
                    &format!("{}.hc_attn_up.weight", pre),
                    s1.sc.res_hc, s1.sc.block_in, s1.sc.block_in_q, b_cnt,
                );
                if !cfg.is_recurrent_layer(l) {
                    s1.launch_full_attn_layer(dev1, &s1.local_cfg, l, &pre, sl.pt_dev, pos0, b_cnt, false);
                } else {
                    s1.launch_deltanet_layer(dev1, &s1.local_cfg, &pre, lkv, snap0, snap1, b_cnt, snap0_b, snap1_b, std::ptr::null_mut(), 0, 0);
                }
                s1.launch_hc_combine(dev1, &s1.local_cfg, s1.sc.res_hc, s1.sc.block_out, b_cnt);
                s1.launch_hc_mix(
                    dev1, &s1.local_cfg,
                    &format!("{}.hc_ffn_norm.weight", pre),
                    &format!("{}.hc_ffn_down_inject.weight", pre),
                    &format!("{}.hc_ffn_up.weight", pre),
                    s1.sc.res_hc, s1.sc.block_in, s1.sc.block_in_q, b_cnt,
                );
                let _ = s1.launch_moe_layer(dev1, &s1.local_cfg, &pre, b_cnt);
                s1.launch_hc_combine(dev1, &s1.local_cfg, s1.sc.res_hc, s1.sc.block_out, b_cnt);
            }
            s1.finish_chunk_inputs(dev1, in_rslot1, !ple_batch.is_empty());
            if record_h_batch {
                if b_cnt <= MAX_LOGIT_B && !sl.h_verify_ptr.is_null() {
                    let _ = dev1.raw_d2d_async(sl.h_verify_ptr, s1.sc.res_hc, b_cnt * hc_dim * 4);
                } else {
                    let _ = dev1.raw_d2d_async(s1.sc.h_batch_dev, s1.sc.res_hc, b_cnt * hc_dim * 4);
                }
            }
            let last_h_src = (s1.sc.res_hc as *const u8).add((b_cnt - 1) * hc_dim * 4) as *const _;
            let _ = dev1.raw_d2d_async(sl.h_trunk_ptr, last_h_src, hc_dim * 4);
            if copy_snap0_to_host && snap0_b >= 0 && !s1.snap_prefill_host.is_null() && s1.snap_total_bytes > 0 {
                let _ = dev1.raw_d2h_async(s1.snap_prefill_host, s1.snap_bufs[0], s1.snap_total_bytes);
                *s1.prefill_snap.lock().unwrap() = Some((slot_id, pos0 + snap0_b as usize + 1));
            }
            if logit_mode == LogitMode::None {
                if sync_now {
                    dev1.raw_stream_sync()?;
                }
                return Ok(TrunkBatchOut::default());
            }
            if !sync_now {
                return Ok(TrunkBatchOut::default());
            }
            let res_head_src = if last_logit_only && b_cnt > 1 {
                (s1.sc.res_hc as *mut u8).add((b_cnt - 1) * hc_dim * 4) as *mut _
            } else {
                s1.sc.res_hc
            };
            let head_b = if last_logit_only { 1 } else { b_cnt };
            s1.launch_output_head_proj(dev1, &s1.local_cfg, res_head_src, head_b);
            let eff_mode = match logit_mode {
                LogitMode::None => LogitMode::None,
                LogitMode::Argmax => {
                    s1.launch_argmax(dev1, cfg.vocab_size, head_b, s1.sc.argmax_out_dev);
                    LogitMode::Argmax
                }
                LogitMode::TopK(req_k) => {
                    if let Some(ke) = s1.launch_topk(dev1, cfg.vocab_size, head_b, req_k, s1.sc.topk_out_dev) {
                        LogitMode::TopK(ke)
                    } else {
                        let _ = dev1.raw_d2h_async(s1.sc.logits_host, s1.sc.logits, head_b * cfg.vocab_size * 4);
                        LogitMode::Full
                    }
                }
                LogitMode::Full => {
                    let _ = dev1.raw_d2h_async(s1.sc.logits_host, s1.sc.logits, head_b * cfg.vocab_size * 4);
                    LogitMode::Full
                }
            };
            dev1.raw_stream_sync()?;
            match eff_mode {
                LogitMode::None => Ok(TrunkBatchOut::default()),
                LogitMode::Argmax => {
                    let mut ids = vec![0u32; head_b];
                    std::ptr::copy_nonoverlapping(s1.sc.argmax_out_host as *const u32, ids.as_mut_ptr(), head_b);
                    Ok(TrunkBatchOut { argmax_ids: ids, topk: Vec::new(), logits: Vec::new() })
                }
                LogitMode::TopK(ke) => {
                    let src = std::slice::from_raw_parts(s1.sc.topk_out_host as *const TopKPair, head_b * ke);
                    let mut rows = Vec::with_capacity(head_b);
                    for b in 0..head_b {
                        rows.push(src[b * ke..(b + 1) * ke].iter().map(|p| (p.id, p.val)).collect());
                    }
                    Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk: rows, logits: Vec::new() })
                }
                LogitMode::Full => {
                    let mut logits = vec![0.0f32; head_b * cfg.vocab_size];
                    std::ptr::copy_nonoverlapping(s1.sc.logits_host as *const f32, logits.as_mut_ptr(), logits.len());
                    Ok(TrunkBatchOut { argmax_ids: Vec::new(), topk: Vec::new(), logits })
                }
            }
        }
    }

    fn free_all(&mut self, dev0: &dyn StreamGpuDevice, dev1: &dyn StreamGpuDevice) {
        let _ = self.handoff_bytes;
        self.stage0.free_all(dev0);
        self.stage1.free_all(dev1);
        if self.p2p_ok && dev0.device_index() != dev1.device_index() {
            dev0.raw_free_dev(self.handoff_d0);
            dev1.raw_free_dev(self.handoff_d1);
        } else {
            dev0.raw_free_host(self.handoff_host);
        }
        dev0.raw_event_destroy(self.ev_handoff);
        dev1.raw_event_destroy(self.ev_handoff_done);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_ple_helper(
    r: &GpuStreamPlan,
    dev: &dyn StreamGpuDevice,
    pre: &str,
    lkv: &LayerKvGpu,
    ple_dev: *mut core::ffi::c_void,
    snap0: *mut core::ffi::c_void,
    snap1: *mut core::ffi::c_void,
    b_cnt: usize,
    snap0_b: i32,
    snap1_b: i32,
) {
    let cfg = &r.local_cfg;
    let d = cfg.n_embd;
    let hc = cfg.hc_count;
    let hc_dim = d * hc;
    if let (Some(&wk), Some(&wv)) = (
        r.weights.get(&format!("{}.ple_key.weight", pre)),
        r.weights.get(&format!("{}.ple_value.weight", pre)),
    ) {
        r.launch_gemm(dev, wk, ple_dev, std::ptr::null_mut(), r.sc.ple_key, b_cnt, hc_dim);
        r.launch_gemm(dev, wv, ple_dev, std::ptr::null_mut(), r.sc.ple_val, b_cnt, d);
        let knw = r.weights.get(&format!("{}.ple_norm_key.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let qnw = r.weights.get(&format!("{}.ple_norm_query.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let cnw = r.weights.get(&format!("{}.ple_norm_conv.weight", pre)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        r.launch_grouped_norm(dev, r.sc.ple_key, knw, r.sc.ple_key_n, d, hc, cfg.rms_eps, b_cnt);
        r.launch_grouped_norm(dev, r.sc.res_hc, qnw, r.sc.ple_qry_n, d, hc, cfg.rms_eps, b_cnt);
        {
            let mut kp = r.sc.ple_key_n;
            let mut qp = r.sc.ple_qry_n;
            let mut vp = r.sc.ple_val;
            let mut gp = r.sc.ple_gated;
            let mut di = d as i32;
            let mut hci = hc as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 7] = [
                &mut kp as *mut _ as *mut _, &mut qp as *mut _ as *mut _,
                &mut vp as *mut _ as *mut _, &mut gp as *mut _ as *mut _,
                &mut di as *mut _ as *mut _, &mut hci as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(r.k.ple_gate, hc as u32, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        r.launch_grouped_norm(dev, r.sc.ple_gated, cnw, r.sc.ple_normed, d, hc, cfg.rms_eps, b_cnt);
        if let Some(&cw) = r.weights.get(&format!("{}.ple_conv1d.weight", pre)) {
            let s0_p = if !snap0.is_null() { (snap0 as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
            let s1_p = if !snap1.is_null() { (snap1 as *mut u8).add(lkv.snap_ple_off) as *mut _ } else { std::ptr::null_mut() };
            let mut gp = r.sc.ple_gated;
            let mut np = r.sc.ple_normed;
            let mut cwp = cw.ptr;
            let mut st = lkv.ple_conv_ptr;
            let mut sn0 = s0_p;
            let mut sn1 = s1_p;
            let mut rhc = r.sc.res_hc;
            let mut hcd = hc_dim as i32;
            let mut ks = cfg.ple_conv_kernel as i32;
            let mut dil = cfg.ple_ngram_size as i32;
            let mut bc = b_cnt as i32;
            let mut s0b = snap0_b;
            let mut s1b = snap1_b;
            let mut srp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut srs = 0i32;
            let mut srn = 0i32;
            let mut ps: [*mut core::ffi::c_void; 16] = [
                &mut gp as *mut _ as *mut _, &mut np as *mut _ as *mut _, &mut cwp as *mut _ as *mut _,
                &mut st as *mut _ as *mut _, &mut sn0 as *mut _ as *mut _, &mut sn1 as *mut _ as *mut _,
                &mut rhc as *mut _ as *mut _, &mut hcd as *mut _ as *mut _, &mut ks as *mut _ as *mut _,
                &mut dil as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut s0b as *mut _ as *mut _,
                &mut s1b as *mut _ as *mut _,
                &mut srp as *mut _ as *mut _, &mut srs as *mut _ as *mut _, &mut srn as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(r.k.ple_conv_add, ((hc_dim as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
        }
    }
}

// ---- Native 100% GPU-Resident DFlash2 Block-Diffusion Speculative Drafter ----

#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub swa_win: usize,
    pub ring_cap: usize,
    #[allow(dead_code)]
    pub mask_token_id: u32,
    pub target_layers: Vec<usize>,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub softcap_post: bool,
    pub causal: bool,
}

impl DFlash2Config {
    pub fn from_gguf(gguf: &GgufModelFile, target_cfg: &ModelConfig) -> Result<Self, String> {
        let arch = gguf.arch();
        if !arch.eq_ignore_ascii_case("dflash") {
            return Err(format!("draft model arch '{}' is not 'dflash'", arch));
        }
        let get_u = |k: &str| gguf.get_u32(&format!("dflash.{}", k)).map(|v| v as usize);
        let get_f = |k: &str| gguf.get_f32(&format!("dflash.{}", k));
        let n_layers = get_u("block_count").ok_or("missing dflash.block_count")?;
        let n_embd = get_u("embedding_length").unwrap_or(target_cfg.n_embd);
        if n_embd != target_cfg.n_embd {
            return Err(format!("dflash n_embd={} != target n_embd={}", n_embd, target_cfg.n_embd));
        }
        if n_embd % 32 != 0 {
            return Err(format!("dflash n_embd={} must be multiple of 32", n_embd));
        }
        let n_ff = get_u("feed_forward_length").unwrap_or(n_embd * 3);
        let n_heads = get_u("attention.head_count").ok_or("missing dflash.attention.head_count")?;
        let n_kv_heads = get_u("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = get_u("attention.key_length").unwrap_or(n_embd / n_heads.max(1));
        if head_dim == 0 || head_dim > 256 || head_dim % 32 != 0 {
            return Err(format!("unsupported dflash head_dim={}", head_dim));
        }
        let rope_freq_base = get_f("rope.freq_base").unwrap_or(target_cfg.rope_freq_base);
        let rms_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let block_size = get_u("block_size").unwrap_or(16).clamp(2, MAX_LOGIT_B);
        let conv_kernel_size = get_u("conv_kernel_size").unwrap_or(2);
        if conv_kernel_size != 2 {
            return Err(format!("unsupported dflash conv_kernel_size={} (only 2)", conv_kernel_size));
        }
        let conv_group_size = get_u("conv_group_size").unwrap_or(16);
        if conv_group_size == 0 || n_embd % conv_group_size != 0 {
            return Err(format!("dflash conv_group_size={} does not divide n_embd={}", conv_group_size, n_embd));
        }
        let selector_rank = get_u("selector_rank").ok_or("missing dflash.selector_rank")?;
        let selector_top_k = get_u("selector_top_k").unwrap_or(16).clamp(1, MAX_GPU_TOPK);
        let swa_win = get_u("attention.sliding_window").unwrap_or(2048);
        if swa_win == 0 {
            return Err("dflash requires positive attention.sliding_window for ring KV".to_string());
        }
        let ring_cap = swa_win.saturating_mul(2).max(swa_win + block_size + MAX_BATCH);
        let mask_token_id = gguf
            .get_u32("tokenizer.ggml.mask_token_id")
            .ok_or("missing tokenizer.ggml.mask_token_id in dflash GGUF")?;
        let is_qwen4 = target_cfg.arch.is_qwen4();
        let target_layers: Vec<usize> = gguf
            .metadata
            .get("dflash.target_layers")
            .and_then(|v| v.as_i32_array())
            .ok_or("missing dflash.target_layers")?
            .into_iter()
            .map(|id| {
                // `qwen4exp` DFlash2 GGUF metadata stores 1-based layer indices (e.g. [20,24,28,32,36] -> 0-based [19,23,27,31,35]).
                let eff = if is_qwen4 { id - 1 } else { id };
                if eff < 0 || (eff as usize) >= target_cfg.n_layers {
                    Err(format!("dflash target_layer {} out of bounds", id))
                } else {
                    Ok(eff as usize)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if target_layers.is_empty() {
            return Err("dflash.target_layers is empty".to_string());
        }
        let logit_scale = get_f("logit_scale").unwrap_or(0.0);
        let final_logit_softcap = get_f("final_logit_softcapping").unwrap_or(0.0);
        let softcap_post = gguf
            .metadata
            .get("dflash.selector_softcap_after_correction")
            .and_then(|v| match v {
                crate::gguf::GgufValue::Bool(b) => Some(*b),
                crate::gguf::GgufValue::U32(u) => Some(*u != 0),
                _ => None,
            })
            .unwrap_or(false);
        let causal = gguf
            .metadata
            .get("dflash.attention.causal")
            .and_then(|v| match v {
                crate::gguf::GgufValue::Bool(b) => Some(*b),
                crate::gguf::GgufValue::U32(u) => Some(*u != 0),
                _ => None,
            })
            .unwrap_or(false);
        Ok(Self {
            n_layers,
            n_embd,
            n_ff,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_freq_base,
            rms_eps,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            swa_win,
            ring_cap,
            mask_token_id,
            target_layers,
            logit_scale,
            final_logit_softcap,
            softcap_post,
            causal,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DraftTreeNode {
    pub tok: u32,
    pub parent: usize, // index into batch: 0 = cur_tok anchor, 1..=nodes.len() = prior DraftTreeNode
    pub depth: usize,  // 1..=7
    pub is_primary_sample: bool,
    pub q_dist: Vec<(u32, f32)>,
}

struct DFlash2CpuData {
    gguf: std::sync::Arc<GgufModelFile>,
    prev_ti: TensorInfo,
    next_ti: TensorInfo,
    mask_emb: Vec<f32>,
    cfg: DFlash2Config,
}

impl DFlash2CpuData {
    fn read_selector_row(&self, ti: &TensorInfo, tok_id: u32, dst: &mut [f32]) {
        let cols = ti.cols();
        let row_idx = (tok_id as usize).min(ti.rows().saturating_sub(1));
        let rb = ti.qtype.row_bytes(cols);
        let raw = self.gguf.tensor_bytes(ti);
        let n = dst.len().min(cols);
        crate::quant::dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut dst[..n]);
    }

    fn walk_selector_lattice(
        &self,
        cur_tok: u32,
        cands: &[Vec<(u32, f32)>],
        gates: &[f32],
        p_min: f32,
        temp: f32,
        rng_seed: u64,
    ) -> (Vec<u32>, Vec<Vec<(u32, f32)>>) {
        let rank = self.cfg.selector_rank;
        let stochastic = temp > 1e-5;
        let eff_temp = if stochastic { temp } else { 1.0 };
        let mut rng = if rng_seed == 0 { 0x85eb_ca6b_c2b2_ae35 } else { rng_seed ^ 0x85eb_ca6b };
        let mut next_f64 = || -> f64 {
            let mut x = rng;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            rng = x;
            let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((v >> 11) as f64) / ((1u64 << 53) as f64)
        };

        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut cond = vec![0.0f32; rank];
        let mut scores = Vec::with_capacity(self.cfg.selector_top_k);
        let mut probs = Vec::with_capacity(self.cfg.selector_top_k);
        let mut sorted_idx = Vec::with_capacity(self.cfg.selector_top_k);

        let mut drafts = Vec::with_capacity(cands.len());
        let mut q_rows = if stochastic { Vec::with_capacity(cands.len()) } else { Vec::new() };
        let mut prev_id = cur_tok;

        for (p, row_cands) in cands.iter().enumerate() {
            let k_len = row_cands.len();
            if k_len == 0 {
                break;
            }
            self.read_selector_row(&self.prev_ti, prev_id, &mut pred_vec);
            let gate = &gates[p * rank..(p + 1) * rank];
            for r in 0..rank {
                cond[r] = pred_vec[r] * gate[r];
            }
            scores.clear();
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            let cap = if self.cfg.softcap_post && self.cfg.final_logit_softcap > 0.0 {
                self.cfg.final_logit_softcap
            } else {
                0.0
            };
            let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
            for (k, &(cid, unary)) in row_cands.iter().enumerate() {
                self.read_selector_row(&self.next_ti, cid, &mut succ_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += succ_vec[r] * cond[r];
                }
                let mut s = unary + dot;
                if cap > 0.0 {
                    s = cap * (s * inv_cap).tanh();
                }
                scores.push(s);
                if s > best_s {
                    best_s = s;
                    best_k = k;
                }
            }

            let mut chosen_k = best_k;
            if p_min > 0.0 || stochastic {
                probs.clear();
                let mut sum = 0.0f32;
                for &s in &scores {
                    let e = ((s - best_s) / eff_temp).exp();
                    probs.push(e);
                    sum += e;
                }
                if !sum.is_finite() || sum <= 0.0 {
                    break;
                }
                if p_min > 0.0 {
                    // Hardware-tile-aware continuation: target Q4_K MMQ reads weights once per
                    // N_TILE in {4, 8, 16}. Require full `p_min` when crossing into a costlier
                    // tile (`p == 3` -> b_cnt 4->5, `p == 7` -> b_cnt 8->9), and fill already-paid
                    // tile lanes down to a lower threshold. Target verification stays 100% lossless!
                    let tile_aware = {
                        static TA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *TA.get_or_init(|| std::env::var("FERRUM_DFLASH_TILE_AWARE").ok().as_deref() == Some("1"))
                    };
                    let eff_p_min = if tile_aware {
                        match p {
                            0..=2 => p_min * 0.85,
                            _ => p_min,
                        }
                    } else {
                        p_min
                    };
                    if (1.0 / sum) < eff_p_min {
                        break;
                    }
                }
                let inv_s = 1.0 / sum;
                for pr in &mut probs {
                    *pr *= inv_s;
                }
            }
            if stochastic {
                sorted_idx.clear();
                sorted_idx.extend(0..k_len);
                sorted_idx.sort_by_key(|&k| row_cands[k].0);
                let mut u = next_f64();
                for &k in &sorted_idx {
                    u -= probs[k] as f64;
                    if u < 0.0 {
                        chosen_k = k;
                        break;
                    }
                }
                let mut q_row = Vec::with_capacity(k_len);
                for k in 0..k_len {
                    q_row.push((row_cands[k].0, probs[k]));
                }
                q_rows.push(q_row);
            }
            let tok = row_cands[chosen_k].0;
            drafts.push(tok);
            prev_id = tok;
        }
        (drafts, q_rows)
    }

    fn score_selector_step(
        &self,
        prev_id: u32,
        row_cands: &[(u32, f32)],
        gate: &[f32],
        eff_temp: f32,
        pred_vec: &mut [f32],
        succ_vec: &mut [f32],
        cond: &mut [f32],
        probs: &mut Vec<f32>,
    ) -> (usize, f32) {
        let rank = self.cfg.selector_rank;
        let k_len = row_cands.len();
        self.read_selector_row(&self.prev_ti, prev_id, pred_vec);
        for r in 0..rank {
            cond[r] = pred_vec[r] * gate[r];
        }
        let cap = if self.cfg.softcap_post && self.cfg.final_logit_softcap > 0.0 {
            self.cfg.final_logit_softcap
        } else {
            0.0
        };
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        probs.clear();
        let mut best_k = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (k, &(cid, unary)) in row_cands.iter().enumerate() {
            self.read_selector_row(&self.next_ti, cid, succ_vec);
            let mut dot = 0.0f32;
            for r in 0..rank {
                dot += succ_vec[r] * cond[r];
            }
            let mut s = unary + dot;
            if cap > 0.0 {
                s = cap * (s * inv_cap).tanh();
            }
            probs.push(s);
            if s > best_s {
                best_s = s;
                best_k = k;
            }
        }
        let mut sum = 0.0f32;
        for s in probs.iter_mut() {
            let e = ((*s - best_s) / eff_temp).exp();
            *s = e;
            sum += e;
        }
        if !sum.is_finite() || sum <= 0.0 {
            probs.fill(0.0);
            return (best_k, 0.0);
        }
        let inv_s = 1.0 / sum;
        for pr in probs.iter_mut() {
            *pr *= inv_s;
        }
        let _ = k_len;
        (best_k, probs[best_k])
    }

    fn build_draft_tree(
        &self,
        cur_tok: u32,
        cands: &[Vec<(u32, f32)>],
        gates: &[f32],
        p_min: f32,
        temp: f32,
        rng_seed: u64,
        linear_only: bool,
    ) -> Vec<DraftTreeNode> {
        let tree_on = !linear_only && {
            static TO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *TO.get_or_init(|| std::env::var("FERRUM_DFLASH_TREE").ok().as_deref() != Some("0"))
        };
        if !tree_on {
            let (drafts, q_rows) = self.walk_selector_lattice(cur_tok, cands, gates, p_min, temp, rng_seed);
            return drafts
                .into_iter()
                .enumerate()
                .map(|(i, tok)| DraftTreeNode {
                    tok,
                    parent: i,
                    depth: i + 1,
                    is_primary_sample: !q_rows.is_empty(),
                    q_dist: q_rows.get(i).cloned().unwrap_or_default(),
                })
                .collect();
        }
        let max_d = cands.len().min(7);
        if max_d == 0 {
            return Vec::new();
        }
        let rank = self.cfg.selector_rank;
        let stochastic = temp > 1e-5;
        let eff_temp = if stochastic { temp } else { 1.0 };
        let mut rng = if rng_seed == 0 { 0x85eb_ca6b_c2b2_ae35 } else { rng_seed ^ 0x85eb_ca6b };
        let mut next_f64 = || -> f64 {
            let mut x = rng;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            rng = x;
            let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((v >> 11) as f64) / ((1u64 << 53) as f64)
        };

        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut cond = vec![0.0f32; rank];
        let mut probs = Vec::with_capacity(self.cfg.selector_top_k);
        let mut sorted_idx = Vec::with_capacity(self.cfg.selector_top_k);

        let mut nodes: Vec<DraftTreeNode> = Vec::with_capacity(7);
        // Save full child probability tables for expansion: `(parent_b, depth, parent_cum_p, dist)`
        let mut expanded_tables: Vec<(usize, usize, f32, Vec<(u32, f32)>)> = Vec::with_capacity(8);

        if stochastic {
            let mut prev_id = cur_tok;
            let mut parent_b = 0usize;
            let mut cum_p = 1.0f32;
            let mut prim_probs: Vec<f32> = Vec::with_capacity(max_d);
            for p in 0..max_d {
                let row_cands = &cands[p];
                if row_cands.is_empty() {
                    break;
                }
                let gate = &gates[p * rank..(p + 1) * rank];
                let (best_k, best_p) = self.score_selector_step(
                    prev_id, row_cands, gate, eff_temp,
                    &mut pred_vec, &mut succ_vec, &mut cond, &mut probs,
                );
                let eff_p_min = if p < 3 { (p_min * 0.45).min(0.22) } else { p_min };
                if p_min > 0.0 && best_p < eff_p_min {
                    break;
                }
                if best_p <= 0.0 {
                    break;
                }
                sorted_idx.clear();
                sorted_idx.extend(0..row_cands.len());
                sorted_idx.sort_by_key(|&k| row_cands[k].0);
                let mut chosen_k = best_k;
                let mut u = next_f64();
                for &k in &sorted_idx {
                    u -= probs[k] as f64;
                    if u < 0.0 {
                        chosen_k = k;
                        break;
                    }
                }
                let mut q_row = Vec::with_capacity(row_cands.len());
                for k in 0..row_cands.len() {
                    q_row.push((row_cands[k].0, probs[k]));
                }
                let tok = row_cands[chosen_k].0;
                if p <= 3 {
                    expanded_tables.push((parent_b, p + 1, cum_p, q_row.clone()));
                }
                cum_p *= probs[chosen_k];
                prim_probs.push(cum_p);
                nodes.push(DraftTreeNode {
                    tok,
                    parent: parent_b,
                    depth: p + 1,
                    is_primary_sample: true,
                    q_dist: q_row,
                });
                parent_b = nodes.len();
                prev_id = tok;
            }
            if nodes.len() == 4 {
                let e3: f32 = 1.0 + prim_probs[..3].iter().sum::<f32>();
                let e4: f32 = 1.0 + prim_probs.iter().sum::<f32>();
                if e4 / e3 < 1.18 {
                    nodes.truncate(3);
                }
            }
            let target_fill = if nodes.len() <= 3 { 3usize.min(max_d) } else { 7usize.min(max_d) };
            while nodes.len() < target_fill {
                let mut best_cand: Option<(f32, usize, usize, u32)> = None;
                for &(pb, dep, cp, ref dist) in &expanded_tables {
                    if pb > nodes.len() {
                        continue;
                    }
                    for &(cid, pr) in dist {
                        if pr < 0.05 {
                            continue;
                        }
                        let score = cp * pr;
                        if score < 0.04 {
                            continue;
                        }
                        if nodes.iter().any(|n| n.parent == pb && n.tok == cid) {
                            continue;
                        }
                        if best_cand.map_or(true, |b| score > b.0) {
                            best_cand = Some((score, pb, dep, cid));
                        }
                    }
                }
                let Some((_, pb, dep, cid)) = best_cand else { break };
                nodes.push(DraftTreeNode {
                    tok: cid,
                    parent: pb,
                    depth: dep,
                    is_primary_sample: false,
                    q_dist: Vec::new(),
                });
            }
            return nodes;
        }

        // Greedy EAGLE-2 best-first expected-acceptance expansion with tile-ratio cost gate (`N_TILE=4` vs `N_TILE=8`).
        if cands[0].is_empty() {
            return nodes;
        }
        {
            let gate0 = &gates[..rank];
            let (_, best_p0) = self.score_selector_step(
                cur_tok, &cands[0], gate0, eff_temp,
                &mut pred_vec, &mut succ_vec, &mut cond, &mut probs,
            );
            if best_p0 <= 0.0 {
                return nodes;
            }
            let mut dist = Vec::with_capacity(cands[0].len());
            for k in 0..cands[0].len() {
                dist.push((cands[0][k].0, probs[k]));
            }
            expanded_tables.push((0usize, 1usize, 1.0f32, dist));
        }

        let target_cap = 7usize.min(max_d);
        let first_thresh = if p_min > 0.0 { (p_min * 0.35).min(0.18) } else { 0.0f32 };
        let mut node_probs: Vec<f32> = Vec::with_capacity(target_cap);
        for _ in 0..target_cap {
            let min_thresh = if nodes.is_empty() { first_thresh } else { 0.04f32 };
            let mut best_cand: Option<(f32, usize, usize, u32)> = None;
            for &(pb, dep, cp, ref dist) in &expanded_tables {
                if dep > max_d {
                    continue;
                }
                for &(cid, pr) in dist {
                    let score = cp * pr;
                    if score <= 0.0 || score < min_thresh {
                        continue;
                    }
                    if nodes.iter().any(|n| n.parent == pb && n.tok == cid) {
                        continue;
                    }
                    if best_cand.map_or(true, |b| score > b.0) {
                        best_cand = Some((score, pb, dep, cid));
                    }
                }
            }
            let Some((best_score, pb, dep, cid)) = best_cand else { break };
            nodes.push(DraftTreeNode {
                tok: cid,
                parent: pb,
                depth: dep,
                is_primary_sample: false,
                q_dist: Vec::new(),
            });
            node_probs.push(best_score);
            let new_b = nodes.len();
            if dep < max_d && nodes.len() < target_cap {
                let gate = &gates[dep * rank..(dep + 1) * rank];
                let row_cands = &cands[dep];
                if !row_cands.is_empty() {
                    let (_, _) = self.score_selector_step(
                        cid, row_cands, gate, eff_temp,
                        &mut pred_vec, &mut succ_vec, &mut cond, &mut probs,
                    );
                    let mut dist = Vec::with_capacity(row_cands.len());
                    for k in 0..row_cands.len() {
                        dist.push((row_cands[k].0, probs[k]));
                    }
                    expanded_tables.push((new_b, dep + 1, best_score, dist));
                }
            }
        }
        if nodes.len() > 3 {
            let e3: f32 = 1.0 + node_probs[..3].iter().sum::<f32>();
            let en: f32 = 1.0 + node_probs.iter().sum::<f32>();
            if nodes.len() < 6 || en / e3 < 1.22 {
                nodes.truncate(3);
            }
        }
        nodes
    }
}

struct DFlash2Rank {
    weights: HashMap<String, GpuWeight>,
    owned_bufs: Vec<StreamWeightBuf>,
    k_pools: Vec<*mut core::ffi::c_void>,
    v_pools: Vec<*mut core::ffi::c_void>,
    dflash_feat_dev: *mut core::ffi::c_void,
    in_cols_local: usize,
    fc_in_q: *mut core::ffi::c_void,
    inp_g: *mut core::ffi::c_void,
    inp_g_q: *mut core::ffi::c_void,
    inp_l: *mut core::ffi::c_void,
    norm_buf: *mut core::ffi::c_void,
    norm_buf_q: *mut core::ffi::c_void,
    conv_dyn: *mut core::ffi::c_void,
    conv_in: *mut core::ffi::c_void,
    conv_in_q: *mut core::ffi::c_void,
    conv_out: *mut core::ffi::c_void,
    block_out: *mut core::ffi::c_void,
    fa_q: *mut core::ffi::c_void,
    fa_k: *mut core::ffi::c_void,
    fa_v: *mut core::ffi::c_void,
    fa_out: *mut core::ffi::c_void,
    fa_out_q: *mut core::ffi::c_void,
    fa_pm: *mut core::ffi::c_void,
    fa_pl: *mut core::ffi::c_void,
    fa_pa: *mut core::ffi::c_void,
    ff_g: *mut core::ffi::c_void,
    ff_u: *mut core::ffi::c_void,
    ff_h: *mut core::ffi::c_void,
    ff_hq: *mut core::ffi::c_void,
    emb_host: *mut core::ffi::c_void,
    emb_mapped_dev: *mut core::ffi::c_void,
    mask_emb_dev: *mut core::ffi::c_void,
    gate_host: *mut core::ffi::c_void,
    gate_dev: *mut core::ffi::c_void,
    n_heads_local: usize,
    n_kv_local: usize,
    n_ff_local: usize,
    kv_is_q8: bool,
    n_slots: usize,
    ring_cap: usize,
    pub vram_used_bytes: u64,
    pub mapped_used_bytes: u64,
}

unsafe impl Send for DFlash2Rank {}
unsafe impl Sync for DFlash2Rank {}

impl DFlash2Rank {
    #[allow(clippy::too_many_arguments)]
    fn try_build(
        dev: &dyn StreamGpuDevice,
        gguf: &GgufModelFile,
        cfg: &DFlash2Config,
        mask_emb: &[f32],
        n_slots: usize,
        kv_is_q8: bool,
        vram_reserve_mb: u64,
        tp_rank: Option<usize>,
    ) -> Result<(Self, Vec<(usize, usize, usize, usize)>), String> {
        dev.set_device_active();
        let d = cfg.n_embd;
        let total_in = cfg.target_layers.len() * d;
        let fc_ti = gguf.tensors.get("fc.weight").ok_or("missing fc.weight in dflash GGUF")?;
        let (col_off, in_cols_local, n_heads_local, n_kv_local, n_ff_local, is_rank0) = match tp_rank {
            None => (0usize, total_in, cfg.n_heads, cfg.n_kv_heads, cfg.n_ff, true),
            Some(r) => {
                let align = quant_col_split_align(fc_ti.qtype);
                let half_in = ((total_in / 2) / align) * align;
                if half_in == 0 || half_in >= total_in {
                    return Err("dflash fc.weight not aligned for TP=2 column split".to_string());
                }
                let (co, cl) = if r == 0 { (0, half_in) } else { (half_in, total_in - half_in) };
                if cfg.n_heads < 2 || cfg.n_heads % 2 != 0 || cfg.n_kv_heads < 2 || cfg.n_kv_heads % 2 != 0 {
                    return Err("dflash heads not divisible for TP=2".to_string());
                }
                if cfg.n_ff < 2 || cfg.n_ff % 2 != 0 {
                    return Err("dflash n_ff not divisible for TP=2".to_string());
                }
                (co, cl, cfg.n_heads / 2, cfg.n_kv_heads / 2, cfg.n_ff / 2, r == 0)
            }
        };

        let mut tap_entries = Vec::new();
        for (tap_idx, &layer_idx) in cfg.target_layers.iter().enumerate() {
            let g0 = tap_idx * d;
            let g1 = g0 + d;
            let s0 = col_off;
            let s1 = col_off + in_cols_local;
            let ov0 = g0.max(s0);
            let ov1 = g1.min(s1);
            if ov0 < ov1 {
                tap_entries.push((layer_idx, ov0 - g0, ov0 - s0, ov1 - ov0));
            }
        }

        let total_vram = dev.total_vram();
        let free_vram = dev.free_vram();
        let reserve = vram_reserve_mb.saturating_mul(1024 * 1024);
        let mut vram_rem = free_vram.saturating_sub(reserve).min(total_vram);
        let mut vram_used_bytes = 0u64;
        let mut mapped_used_bytes = 0u64;
        let mut weights = HashMap::new();
        let mut owned_bufs = Vec::new();

        let mut upload_tensor = |name: &str, shard_mode: u8| -> Result<(), String> {
            let Some(ti) = gguf.tensors.get(name) else {
                return Ok(());
            };
            let raw = gguf.tensor_bytes(ti);
            let cols = ti.cols();
            let rows = ti.rows();
            let qt = ti.qtype;
            let (sh_opt, scols, srows, sqt) = match (tp_rank, shard_mode) {
                (Some(r), 1) => {
                    // Row shard 50/50 (`q, k, v, gate, up`)
                    let hr = rows / 2;
                    (Some(slice_row_ranges(raw, qt, cols, &[(r * hr, hr)])), cols, hr, qt)
                }
                (Some(r), 2) => {
                    // Col shard 50/50 (`o, down`)
                    let hc = cols / 2;
                    if hc % quant_col_split_align(qt) != 0 {
                        return Err(format!("dflash {} cols={} not aligned for TP=2", name, cols));
                    }
                    (Some(slice_col_ranges(raw, qt, cols, rows, &[(r * hc, hc)])), hc, rows, qt)
                }
                (Some(_), 3) => {
                    // `fc.weight` col shard using `[col_off, in_cols_local)`
                    (Some(slice_col_ranges(raw, qt, cols, rows, &[(col_off, in_cols_local)])), in_cols_local, rows, qt)
                }
                _ => (None, cols, rows, qt),
            };
            let base = sh_opt.as_deref().unwrap_or(raw);
            let conv_1d = ti.dims.len() == 1 && sqt != GgmlType::F32 && scols * srows <= 65536;
            let (f32_opt, eff_qt) = if conv_1d {
                let mut fb = vec![0.0f32; scols * srows];
                crate::quant::dequantize_row(sqt, base, &mut fb);
                let bs: Vec<u8> = fb.iter().flat_map(|v| v.to_le_bytes()).collect();
                (Some(bs), GgmlType::F32)
            } else {
                (None, sqt)
            };
            let slice = f32_opt.as_deref().unwrap_or(base);
            let buf = dev.upload_weight_auto(slice, true, &mut vram_rem)?;
            if buf.is_mapped {
                mapped_used_bytes += buf.len as u64;
            } else {
                vram_used_bytes += buf.len as u64;
            }
            weights.insert(name.to_string(), GpuWeight {
                ptr: buf.ptr,
                qtype: eff_qt,
                cols: scols,
                rows: srows,
                is_mapped: buf.is_mapped,
            });
            owned_bufs.push(buf);
            Ok(())
        };

        upload_tensor("fc.weight", 3)?;
        upload_tensor("fc_norm.weight", 0)?;
        upload_tensor("enc.output_norm.weight", 0)?;
        upload_tensor("token_embd_norm.weight", 0)?;
        upload_tensor("output_norm.weight", 0)?;
        if is_rank0 {
            upload_tensor("selector_hidden.weight", 0)?;
        }
        for l in 0..cfg.n_layers {
            let p = format!("blk.{}", l);
            upload_tensor(&format!("{}.attn_norm.weight", p), 0)?;
            upload_tensor(&format!("{}.attn_conv_proj.weight", p), 0)?;
            upload_tensor(&format!("{}.attn_conv_base", p), 0)?;
            upload_tensor(&format!("{}.attn_q.weight", p), 1)?;
            upload_tensor(&format!("{}.attn_k.weight", p), 1)?;
            upload_tensor(&format!("{}.attn_v.weight", p), 1)?;
            upload_tensor(&format!("{}.attn_q_norm.weight", p), 0)?;
            upload_tensor(&format!("{}.attn_k_norm.weight", p), 0)?;
            upload_tensor(&format!("{}.attn_output.weight", p), 2)?;
            upload_tensor(&format!("{}.ffn_norm.weight", p), 0)?;
            upload_tensor(&format!("{}.ffn_conv_proj.weight", p), 0)?;
            upload_tensor(&format!("{}.ffn_conv_base", p), 0)?;
            upload_tensor(&format!("{}.ffn_gate.weight", p), 1)?;
            upload_tensor(&format!("{}.ffn_up.weight", p), 1)?;
            upload_tensor(&format!("{}.ffn_down.weight", p), 2)?;
        }

        let kv_row_bytes = if kv_is_q8 {
            n_kv_local * (cfg.head_dim / 32) * 34
        } else {
            n_kv_local * cfg.head_dim * 2
        };
        let kv_cap_tokens = n_slots.max(1) * cfg.ring_cap;
        let k_bytes = kv_cap_tokens * kv_row_bytes;
        let mut k_pools = Vec::with_capacity(cfg.n_layers);
        let mut v_pools = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let kp = dev.raw_alloc_dev(k_bytes)?;
            let vp = dev.raw_alloc_dev(k_bytes)?;
            unsafe {
                let _ = dev.raw_memset_async(kp, 0, k_bytes);
                let _ = dev.raw_memset_async(vp, 0, k_bytes);
            }
            vram_used_bytes += (k_bytes * 2) as u64;
            k_pools.push(kp);
            v_pools.push(vp);
        }

        let alloc_d = |bytes: usize, vu: &mut u64| -> Result<*mut core::ffi::c_void, String> {
            let sz = bytes.max(16);
            let p = dev.raw_alloc_dev(sz)?;
            *vu += sz as u64;
            Ok(p)
        };
        let mb_inj = MAX_BATCH;
        let mb_blk = cfg.block_size.max(2);
        let q_dim_l = n_heads_local * cfg.head_dim;
        let kv_dim_l = n_kv_local * cfg.head_dim;
        let conv_dyn_cols = 2 * cfg.conv_kernel_size * (d / cfg.conv_group_size);
        let q8_blk = 40usize;
        let max_sk = mb_blk * MAX_SPLIT_K;

        let dflash_feat_dev = alloc_d(mb_inj * in_cols_local * 4, &mut vram_used_bytes)?;
        let fc_in_q = alloc_d(mb_inj * ((in_cols_local + 31) / 32) * q8_blk, &mut vram_used_bytes)?;
        let inp_g = alloc_d(mb_inj * d * 4, &mut vram_used_bytes)?;
        let inp_g_q = alloc_d(mb_inj * (d / 32) * q8_blk, &mut vram_used_bytes)?;
        let inp_l = alloc_d(mb_blk * d * 4, &mut vram_used_bytes)?;
        let norm_buf = alloc_d(mb_blk * d * 4, &mut vram_used_bytes)?;
        let norm_buf_q = alloc_d(mb_blk * (d / 32) * q8_blk, &mut vram_used_bytes)?;
        let conv_dyn = alloc_d(mb_blk * conv_dyn_cols * 4, &mut vram_used_bytes)?;
        let conv_in = alloc_d(mb_blk * d * 4, &mut vram_used_bytes)?;
        let conv_in_q = alloc_d(mb_blk * (d / 32) * q8_blk, &mut vram_used_bytes)?;
        let conv_out = alloc_d(mb_blk * d * 4, &mut vram_used_bytes)?;
        let block_out = alloc_d(mb_inj * d * 4, &mut vram_used_bytes)?;
        let fa_q = alloc_d(mb_blk * q_dim_l * 4, &mut vram_used_bytes)?;
        let fa_k = alloc_d(mb_inj * kv_dim_l * 4, &mut vram_used_bytes)?;
        let fa_v = alloc_d(mb_inj * kv_dim_l * 4, &mut vram_used_bytes)?;
        let fa_out = alloc_d(mb_blk * q_dim_l * 4, &mut vram_used_bytes)?;
        let fa_out_q = alloc_d(mb_blk * ((q_dim_l + 31) / 32) * q8_blk, &mut vram_used_bytes)?;
        let fa_pm = alloc_d(max_sk * n_heads_local * 4, &mut vram_used_bytes)?;
        let fa_pl = alloc_d(max_sk * n_heads_local * 4, &mut vram_used_bytes)?;
        let fa_pa = alloc_d(max_sk * n_heads_local * cfg.head_dim * 4, &mut vram_used_bytes)?;
        let ff_g = alloc_d(mb_blk * n_ff_local * 4, &mut vram_used_bytes)?;
        let ff_u = alloc_d(mb_blk * n_ff_local * 4, &mut vram_used_bytes)?;
        let ff_h = alloc_d(mb_blk * n_ff_local * 4, &mut vram_used_bytes)?;
        let ff_hq = alloc_d(mb_blk * ((n_ff_local + 31) / 32) * q8_blk, &mut vram_used_bytes)?;

        let mask_emb_dev = alloc_d(d * 4, &mut vram_used_bytes)?;
        unsafe {
            let n_copy = mask_emb.len().min(d);
            if n_copy > 0 {
                let _ = dev.raw_h2d_async(mask_emb_dev, mask_emb.as_ptr() as *const core::ffi::c_void, n_copy * 4);
            }
        }
        let (emb_host, emb_mapped_dev) = dev.raw_alloc_mapped(mb_blk * d * 4)?;
        let (gate_host, gate_dev) = if is_rank0 {
            dev.raw_alloc_mapped(mb_blk * cfg.selector_rank * 4)?
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };
        let _ = dev.raw_stream_sync();

        Ok((Self {
            weights,
            owned_bufs,
            k_pools,
            v_pools,
            dflash_feat_dev,
            in_cols_local,
            fc_in_q,
            inp_g,
            inp_g_q,
            inp_l,
            norm_buf,
            norm_buf_q,
            conv_dyn,
            conv_in,
            conv_in_q,
            conv_out,
            block_out,
            fa_q,
            fa_k,
            fa_v,
            fa_out,
            fa_out_q,
            fa_pm,
            fa_pl,
            fa_pa,
            ff_g,
            ff_u,
            ff_h,
            ff_hq,
            emb_host,
            emb_mapped_dev,
            mask_emb_dev,
            gate_host,
            gate_dev,
            n_heads_local,
            n_kv_local,
            n_ff_local,
            kv_is_q8,
            n_slots: n_slots.max(1),
            ring_cap: cfg.ring_cap,
            vram_used_bytes,
            mapped_used_bytes,
        }, tap_entries))
    }

    fn reset_slot_state(&self, dev: &dyn StreamGpuDevice, slot_id: usize) {
        if slot_id >= self.n_slots {
            return;
        }
        dev.set_device_active();
        let kv_row_bytes = if self.kv_is_q8 {
            // Note: ring bytes per slot = ring_cap * kv_row_bytes
            self.n_kv_local * 4 // unused; compute via pool size in caller if needed
        } else {
            self.n_kv_local * 2
        };
        let _ = kv_row_bytes;
    }

    unsafe fn launch_inject_pre_ar(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        b_cnt: usize,
    ) {
        target.launch_quant(dev, self.dflash_feat_dev, self.fc_in_q, b_cnt * self.in_cols_local);
        if let Some(&wfc) = self.weights.get("fc.weight") {
            target.launch_gemm(dev, wfc, self.dflash_feat_dev, self.fc_in_q, self.block_out, b_cnt, cfg.n_embd);
        }
    }

    unsafe fn launch_inject_post_ar(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
    ) {
        let d = cfg.n_embd;
        let nw = self.weights.get("enc.output_norm.weight").map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        {
            let mut xp = self.block_out;
            let mut wp = nw;
            let mut op = self.inp_g;
            let mut oq = self.inp_g_q;
            let mut gs = d as i32;
            let mut ng = 1i32;
            let mut ep = cfg.rms_eps;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut xp as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut oq as *mut _ as *mut _,
                &mut gs as *mut _ as *mut _, &mut ng as *mut _ as *mut _,
                &mut ep as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.grouped_rms_norm_q8_1, 1, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        let kv_dim_l = self.n_kv_local * cfg.head_dim;
        let ring_base = (slot_id * self.ring_cap) as i32;
        for l in 0..cfg.n_layers {
            let p = format!("blk.{}", l);
            let (Some(&wk), Some(&wv)) = (
                self.weights.get(&format!("{}.attn_k.weight", p)),
                self.weights.get(&format!("{}.attn_v.weight", p)),
            ) else { continue };
            let fused_kv = target.try_launch_multi4_q4k(
                dev,
                [(Some(wk), self.fa_k), (Some(wv), self.fa_v), (None, std::ptr::null_mut()), (None, std::ptr::null_mut())],
                self.inp_g_q,
                b_cnt,
            );
            if !fused_kv {
                target.launch_gemm(dev, wk, self.inp_g, self.inp_g_q, self.fa_k, b_cnt, kv_dim_l);
                target.launch_gemm(dev, wv, self.inp_g, self.inp_g_q, self.fa_v, b_cnt, kv_dim_l);
            }
            let knw = self.weights.get(&format!("{}.attn_k_norm.weight", p)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let mut qin: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut kin = self.fa_k;
            let mut vin = self.fa_v;
            let mut nullp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut knp = knw;
            let mut ptp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut qo: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut kc = self.k_pools[l];
            let mut vc = self.v_pools[l];
            let mut nh = 0i32;
            let mut nkv = self.n_kv_local as i32;
            let mut hd = cfg.head_dim as i32;
            let mut rd = cfg.head_dim as i32;
            let mut fb = cfg.rope_freq_base;
            let mut ep = cfg.rms_eps;
            let mut p0 = pos0 as i32;
            let mut bc = b_cnt as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut rm = 1i32; // NeoX RoPE (verified llama-model.cpp:3610)
            let mut rcap = self.ring_cap as i32;
            let mut rbase = ring_base;
            let mut td0 = 0u64;
            let mut ta0 = 0u64;
            let mut ps: [*mut core::ffi::c_void; 26] = [
                &mut qin as *mut _ as *mut _, &mut kin as *mut _ as *mut _, &mut vin as *mut _ as *mut _,
                &mut nullp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _,
                &mut nullp as *mut _ as *mut _, &mut knp as *mut _ as *mut _, &mut ptp as *mut _ as *mut _,
                &mut qo as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut rd as *mut _ as *mut _, &mut fb as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut rm as *mut _ as *mut _, &mut rcap as *mut _ as *mut _, &mut rbase as *mut _ as *mut _,
                &mut td0 as *mut _ as *mut _, &mut ta0 as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.qkv_prep_std_kv, (2 * self.n_kv_local) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_dflash_conv(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        hidden: *mut core::ffi::c_void,
        base_ptr: *mut core::ffi::c_void,
        out: *mut core::ffi::c_void,
        out_q: *mut core::ffi::c_void,
        b_cnt: usize,
        side: i32,
    ) {
        let mut hp = hidden;
        let mut dp = self.conv_dyn;
        let mut bp = base_ptr;
        let mut op = out;
        let mut oq = out_q;
        let mut di = cfg.n_embd as i32;
        let mut gs = cfg.conv_group_size as i32;
        let mut bc = b_cnt as i32;
        let mut sd = side;
        let mut ps: [*mut core::ffi::c_void; 9] = [
            &mut hp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut bp as *mut _ as *mut _,
            &mut op as *mut _ as *mut _, &mut oq as *mut _ as *mut _,
            &mut di as *mut _ as *mut _, &mut gs as *mut _ as *mut _,
            &mut bc as *mut _ as *mut _, &mut sd as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(target.k.dflash2_conv, (cfg.n_embd / 32) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_draft_layer_attn(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        l: usize,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
    ) {
        let p = format!("blk.{}", l);
        let d = cfg.n_embd;
        let q_dim_l = self.n_heads_local * cfg.head_dim;
        let kv_dim_l = self.n_kv_local * cfg.head_dim;
        let anw = self.weights.get(&format!("{}.attn_norm.weight", p)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        target.launch_grouped_norm(dev, self.inp_l, anw, self.norm_buf, d, 1, cfg.rms_eps, b_cnt);

        let mut act_f = self.norm_buf;
        let act_q = self.conv_in_q;
        if let (Some(&wcp), Some(&wcb)) = (
            self.weights.get(&format!("{}.attn_conv_proj.weight", p)),
            self.weights.get(&format!("{}.attn_conv_base", p)),
        ) {
            target.launch_gemm(dev, wcp, self.norm_buf, std::ptr::null_mut(), self.conv_dyn, b_cnt, wcp.rows);
            self.launch_dflash_conv(dev, target, cfg, self.norm_buf, wcb.ptr, self.conv_in, self.conv_in_q, b_cnt, 0);
            act_f = self.conv_in;
        } else {
            target.launch_quant(dev, self.norm_buf, self.conv_in_q, b_cnt * d);
        }

        let (Some(&wq), Some(&wk), Some(&wv), Some(&wo)) = (
            self.weights.get(&format!("{}.attn_q.weight", p)),
            self.weights.get(&format!("{}.attn_k.weight", p)),
            self.weights.get(&format!("{}.attn_v.weight", p)),
            self.weights.get(&format!("{}.attn_output.weight", p)),
        ) else { return };
        let fused_qkv = target.try_launch_multi4_q4k(
            dev,
            [(Some(wq), self.fa_q), (Some(wk), self.fa_k), (Some(wv), self.fa_v), (None, std::ptr::null_mut())],
            act_q,
            b_cnt,
        );
        if !fused_qkv {
            target.launch_gemm(dev, wq, act_f, act_q, self.fa_q, b_cnt, q_dim_l);
            target.launch_gemm(dev, wk, act_f, act_q, self.fa_k, b_cnt, kv_dim_l);
            target.launch_gemm(dev, wv, act_f, act_q, self.fa_v, b_cnt, kv_dim_l);
        }

        let qnw = self.weights.get(&format!("{}.attn_q_norm.weight", p)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let knw = self.weights.get(&format!("{}.attn_k_norm.weight", p)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let ring_base = (slot_id * self.ring_cap) as i32;
        {
            let mut qin = self.fa_q;
            let mut kin = self.fa_k;
            let mut vin = self.fa_v;
            let mut nullp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut qnp = qnw;
            let mut knp = knw;
            let mut qo = self.fa_q;
            let mut kc = self.k_pools[l];
            let mut vc = self.v_pools[l];
            let mut nh = self.n_heads_local as i32;
            let mut nkv = self.n_kv_local as i32;
            let mut hd = cfg.head_dim as i32;
            let mut rd = cfg.head_dim as i32;
            let mut fb = cfg.rope_freq_base;
            let mut ep = cfg.rms_eps;
            let mut p0 = pos0 as i32;
            let mut bc = b_cnt as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut rm = 1i32;
            let mut rcap = self.ring_cap as i32;
            let mut rbase = ring_base;
            let mut td0 = 0u64;
            let mut ta0 = 0u64;
            let mut ps: [*mut core::ffi::c_void; 26] = [
                &mut qin as *mut _ as *mut _, &mut kin as *mut _ as *mut _, &mut vin as *mut _ as *mut _,
                &mut nullp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _,
                &mut qnp as *mut _ as *mut _, &mut knp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _,
                &mut qo as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut rd as *mut _ as *mut _, &mut fb as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut bc as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut rm as *mut _ as *mut _, &mut rcap as *mut _ as *mut _, &mut rbase as *mut _ as *mut _,
                &mut td0 as *mut _ as *mut _, &mut ta0 as *mut _ as *mut _,
            ];
            let gx = (self.n_heads_local + 2 * self.n_kv_local) as u32;
            let _ = dev.raw_launch(target.k.qkv_prep_std_kv, gx, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }

        let end_pos = pos0 + b_cnt;
        let eff_attend = end_pos.min(cfg.swa_win);
        let group = (self.n_heads_local / self.n_kv_local).max(1);
        let g_tile = group.min(16);
        let n_gtiles = (group + g_tile - 1) / g_tile;
        let split_k = choose_gqa_split_k(eff_attend, self.n_kv_local * n_gtiles * b_cnt, MAX_SPLIT_K);
        {
            let mut qp = self.fa_q;
            let mut kc = self.k_pools[l];
            let mut vc = self.v_pools[l];
            let mut nullp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut pm = self.fa_pm;
            let mut pl = self.fa_pl;
            let mut pa = self.fa_pa;
            let mut od = self.fa_out;
            let mut nh = self.n_heads_local as i32;
            let mut nkv = self.n_kv_local as i32;
            let mut hd = cfg.head_dim as i32;
            let mut p0 = pos0 as i32;
            let mut ski = split_k as i32;
            let mut q8f = if self.kv_is_q8 { 1i32 } else { 0i32 };
            let mut sel_st = 0i32;
            let mut swa = cfg.swa_win as i32;
            let mut rcap = self.ring_cap as i32;
            let mut rbase = ring_base;
            let mut nce = if cfg.causal { 0i32 } else { end_pos as i32 };
            let mut td0 = 0u64;
            let mut ta0 = 0u64;
            let mut ps: [*mut core::ffi::c_void; 24] = [
                &mut qp as *mut _ as *mut _, &mut kc as *mut _ as *mut _, &mut vc as *mut _ as *mut _,
                &mut nullp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _,
                &mut nullp as *mut _ as *mut _, &mut nullp as *mut _ as *mut _,
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _,
                &mut pa as *mut _ as *mut _, &mut od as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut nkv as *mut _ as *mut _, &mut hd as *mut _ as *mut _,
                &mut p0 as *mut _ as *mut _, &mut ski as *mut _ as *mut _, &mut q8f as *mut _ as *mut _,
                &mut sel_st as *mut _ as *mut _, &mut swa as *mut _ as *mut _,
                &mut rcap as *mut _ as *mut _, &mut rbase as *mut _ as *mut _, &mut nce as *mut _ as *mut _,
                &mut td0 as *mut _ as *mut _, &mut ta0 as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(
                target.k.gqa_paged_shared_decode,
                (self.n_kv_local * n_gtiles) as u32,
                split_k as u32,
                b_cnt as u32,
                (g_tile.max(8) * 32) as u32,
                1, 1, 0, &mut ps,
            );
        }
        let fuse_oq = split_k > 1 && cfg.head_dim % 32 == 0 && cfg.head_dim <= 256;
        if split_k > 1 {
            let mut pm = self.fa_pm;
            let mut pl = self.fa_pl;
            let mut pa = self.fa_pa;
            let mut nullp: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut od = self.fa_out;
            let mut oqp = if fuse_oq { self.fa_out_q } else { std::ptr::null_mut() };
            let mut nh = self.n_heads_local as i32;
            let mut hd = cfg.head_dim as i32;
            let mut ski = split_k as i32;
            let mut ps: [*mut core::ffi::c_void; 9] = [
                &mut pm as *mut _ as *mut _, &mut pl as *mut _ as *mut _, &mut pa as *mut _ as *mut _,
                &mut nullp as *mut _ as *mut _, &mut od as *mut _ as *mut _, &mut oqp as *mut _ as *mut _,
                &mut nh as *mut _ as *mut _, &mut hd as *mut _ as *mut _, &mut ski as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.gqa_splitk_reduce, self.n_heads_local as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        }
        if !fuse_oq {
            target.launch_quant(dev, self.fa_out, self.fa_out_q, b_cnt * q_dim_l);
        }
        target.launch_gemm(dev, wo, self.fa_out, self.fa_out_q, self.block_out, b_cnt, d);
    }

    unsafe fn launch_draft_layer_post_add(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        l: usize,
        suffix: &str,
        b_cnt: usize,
    ) {
        let base_key = format!("blk.{}.{}_conv_base", l, suffix);
        let src_ptr = if let Some(&wcb) = self.weights.get(&base_key) {
            self.launch_dflash_conv(dev, target, cfg, self.block_out, wcb.ptr, self.conv_out, std::ptr::null_mut(), b_cnt, 1);
            self.conv_out
        } else {
            self.block_out
        };
        let n = b_cnt * cfg.n_embd;
        let mut a = self.inp_l;
        let mut b = src_ptr;
        let mut o = self.inp_l;
        let mut ni = n as i32;
        let mut ps: [*mut core::ffi::c_void; 4] = [
            &mut a as *mut _ as *mut _, &mut b as *mut _ as *mut _,
            &mut o as *mut _ as *mut _, &mut ni as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(target.k.vec_add_f32, ((n as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
    }

    unsafe fn launch_draft_layer_ffn(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        l: usize,
        b_cnt: usize,
    ) {
        let p = format!("blk.{}", l);
        let d = cfg.n_embd;
        let fnw = self.weights.get(&format!("{}.ffn_norm.weight", p)).map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        target.launch_grouped_norm(dev, self.inp_l, fnw, self.norm_buf, d, 1, cfg.rms_eps, b_cnt);

        let mut act_f = self.norm_buf;
        let act_q = self.conv_in_q;
        if let (Some(&wcp), Some(&wcb)) = (
            self.weights.get(&format!("{}.ffn_conv_proj.weight", p)),
            self.weights.get(&format!("{}.ffn_conv_base", p)),
        ) {
            target.launch_gemm(dev, wcp, self.norm_buf, std::ptr::null_mut(), self.conv_dyn, b_cnt, wcp.rows);
            self.launch_dflash_conv(dev, target, cfg, self.norm_buf, wcb.ptr, self.conv_in, self.conv_in_q, b_cnt, 0);
            act_f = self.conv_in;
        } else {
            target.launch_quant(dev, self.norm_buf, self.conv_in_q, b_cnt * d);
        }

        let (Some(&wg), Some(&wu), Some(&wdn)) = (
            self.weights.get(&format!("{}.ffn_gate.weight", p)),
            self.weights.get(&format!("{}.ffn_up.weight", p)),
            self.weights.get(&format!("{}.ffn_down.weight", p)),
        ) else { return };
        let ff = self.n_ff_local;
        if b_cnt == 1
            && wg.qtype == GgmlType::Q4K
            && wu.qtype == GgmlType::Q4K
            && wg.cols == wu.cols
            && wg.cols <= 10240
            && wg.cols % 256 == 0
            && ff >= 256
        {
            let mut wgp = wg.ptr;
            let mut wup = wu.ptr;
            let mut xp = act_q;
            let mut hp = self.ff_h;
            let mut ci = wg.cols as i32;
            let mut ffi = ff as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut wgp as *mut _ as *mut _, &mut wup as *mut _ as *mut _,
                &mut xp as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                &mut ci as *mut _ as *mut _, &mut ffi as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.ffn_gu_swiglu_q4_k_b1_lds, ((ff + 7) / 8) as u32, 1, 1, 256, 1, 1, 0, &mut ps);
            target.launch_quant(dev, self.ff_h, self.ff_hq, ff);
            target.launch_gemm(dev, wdn, self.ff_h, self.ff_hq, self.block_out, 1, d);
            return;
        }
        if (5..=8).contains(&b_cnt)
            && wg.qtype == GgmlType::Q4K
            && wu.qtype == GgmlType::Q4K
            && wg.cols == wu.cols
            && wg.cols % 256 == 0
            && ff >= 256
        {
            let fused_q8 = ff % 32 == 0;
            let mut wgp = wg.ptr;
            let mut wup = wu.ptr;
            let mut xp = act_q;
            let mut hp = self.ff_h;
            let mut hqp = if fused_q8 { self.ff_hq } else { std::ptr::null_mut() };
            let mut ci = wg.cols as i32;
            let mut ffi = ff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut wgp as *mut _ as *mut _, &mut wup as *mut _ as *mut _,
                &mut xp as *mut _ as *mut _, &mut hp as *mut _ as *mut _,
                &mut hqp as *mut _ as *mut _,
                &mut ci as *mut _ as *mut _, &mut ffi as *mut _ as *mut _,
                &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.ffn_gu_swiglu_q4_k_b8, ((ff + 31) / 32) as u32, 1, 1, 128, 1, 1, 0, &mut ps);
            if !fused_q8 {
                target.launch_quant(dev, self.ff_h, self.ff_hq, b_cnt * ff);
            }
            target.launch_gemm(dev, wdn, self.ff_h, self.ff_hq, self.block_out, b_cnt, d);
            return;
        }
        target.launch_gemm(dev, wg, act_f, act_q, self.ff_g, b_cnt, ff);
        target.launch_gemm(dev, wu, act_f, act_q, self.ff_u, b_cnt, ff);
        if ff % 32 == 0 {
            let mut gp = self.ff_g;
            let mut up = self.ff_u;
            let mut hp = self.ff_h;
            let mut hqp = self.ff_hq;
            let mut ffi = ff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 6] = [
                &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _,
                &mut hp as *mut _ as *mut _, &mut hqp as *mut _ as *mut _,
                &mut ffi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.swiglu_dense_q8_1, (ff / 32) as u32, b_cnt as u32, 1, 32, 1, 1, 0, &mut ps);
        } else {
            let mut gp = self.ff_g;
            let mut up = self.ff_u;
            let mut hp = self.ff_h;
            let mut ffi = ff as i32;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 5] = [
                &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _,
                &mut hp as *mut _ as *mut _, &mut ffi as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.swiglu_dense_f32, ((ff as u32) + 255) / 256, b_cnt as u32, 1, 256, 1, 1, 0, &mut ps);
            target.launch_quant(dev, self.ff_h, self.ff_hq, b_cnt * ff);
        }
        target.launch_gemm(dev, wdn, self.ff_h, self.ff_hq, self.block_out, b_cnt, d);
    }

    unsafe fn launch_head_and_topk(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        n_out: usize,
        emit_gate: bool,
    ) -> Option<usize> {
        let d = cfg.n_embd;
        let onw = self.weights.get("output_norm.weight").map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
        let src_pos1 = (self.inp_l as *mut u8).add(d * 4) as *mut core::ffi::c_void;
        {
            let mut xp = src_pos1;
            let mut wp = onw;
            let mut op = self.norm_buf;
            let mut oq = self.norm_buf_q;
            let mut gs = d as i32;
            let mut ng = 1i32;
            let mut ep = cfg.rms_eps;
            let mut bc = n_out as i32;
            let mut ps: [*mut core::ffi::c_void; 8] = [
                &mut xp as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut op as *mut _ as *mut _, &mut oq as *mut _ as *mut _,
                &mut gs as *mut _ as *mut _, &mut ng as *mut _ as *mut _,
                &mut ep as *mut _ as *mut _, &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.grouped_rms_norm_q8_1, 1, n_out as u32, 1, 256, 1, 1, 0, &mut ps);
        }
        if emit_gate && !self.gate_dev.is_null() {
            if let Some(&wsh) = self.weights.get("selector_hidden.weight") {
                target.launch_gemm(dev, wsh, self.norm_buf, self.norm_buf_q, self.gate_dev, n_out, cfg.selector_rank);
            }
        }
        let v_local = target.local_cfg.vocab_size;
        if let Some(&wout) = target.weights.get("output.weight").or_else(|| target.weights.get("token_embd.weight")) {
            target.launch_gemm(dev, wout, self.norm_buf, self.norm_buf_q, target.sc.logits, n_out, v_local);
        }
        let apply_scale = cfg.logit_scale != 0.0;
        let apply_cap = !cfg.softcap_post && cfg.final_logit_softcap > 0.0;
        if apply_scale || apply_cap {
            let n = n_out * v_local;
            let mut lp = target.sc.logits;
            let mut ni = n as i32;
            let mut sc = if apply_scale { cfg.logit_scale } else { 1.0 };
            let mut cap = if apply_cap { cfg.final_logit_softcap } else { 0.0 };
            let mut ps: [*mut core::ffi::c_void; 4] = [
                &mut lp as *mut _ as *mut _, &mut ni as *mut _ as *mut _,
                &mut sc as *mut _ as *mut _, &mut cap as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.logit_scale_softcap, ((n as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
        }
        target.launch_topk(dev, v_local, n_out, cfg.selector_top_k, target.sc.topk_out_dev)
    }

    fn stage_block_input(
        &self,
        dev: &dyn StreamGpuDevice,
        target: &GpuStreamPlan,
        cfg: &DFlash2Config,
        cur_tok_emb: &[f32],
        n_draft: usize,
    ) {
        let d = cfg.n_embd;
        let b_cnt = 1 + n_draft;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.emb_host as *mut f32, d);
            dst.copy_from_slice(&cur_tok_emb[..d]);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let tnw = self.weights.get("token_embd_norm.weight").map(|w| w.ptr).unwrap_or(std::ptr::null_mut());
            let mut out_p = self.inp_l;
            let mut cur_p = self.emb_mapped_dev;
            let mut mask_p = self.mask_emb_dev;
            let mut wp = tnw;
            let mut di = d as i32;
            let mut ep = cfg.rms_eps;
            let mut bc = b_cnt as i32;
            let mut ps: [*mut core::ffi::c_void; 7] = [
                &mut out_p as *mut _ as *mut _, &mut cur_p as *mut _ as *mut _,
                &mut mask_p as *mut _ as *mut _, &mut wp as *mut _ as *mut _,
                &mut di as *mut _ as *mut _, &mut ep as *mut _ as *mut _,
                &mut bc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(target.k.dflash_init_block_input, b_cnt as u32, 1, 1, 256, 1, 1, 0, &mut ps);
        }
    }

    fn free_all(&mut self, dev: &dyn StreamGpuDevice) {
        dev.set_device_active();
        for b in self.owned_bufs.drain(..) {
            dev.free_weight_buf(b);
        }
        for p in self.k_pools.drain(..) { dev.raw_free_dev(p); }
        for p in self.v_pools.drain(..) { dev.raw_free_dev(p); }
        for p in [
            self.dflash_feat_dev, self.fc_in_q, self.inp_g, self.inp_g_q,
            self.inp_l, self.norm_buf, self.norm_buf_q, self.conv_dyn,
            self.conv_in, self.conv_in_q, self.conv_out, self.block_out,
            self.fa_q, self.fa_k, self.fa_v, self.fa_out, self.fa_out_q,
            self.fa_pm, self.fa_pl, self.fa_pa, self.ff_g, self.ff_u,
            self.ff_h, self.ff_hq, self.mask_emb_dev,
        ] {
            dev.raw_free_dev(p);
        }
        if !self.emb_host.is_null() {
            dev.raw_free_host(self.emb_host);
            self.emb_host = std::ptr::null_mut();
        }
        if !self.gate_host.is_null() {
            dev.raw_free_host(self.gate_host);
            self.gate_host = std::ptr::null_mut();
        }
    }
}

pub struct DFlash2Engine {
    inner: DFlash2Inner,
    linear_only: bool,
    extra_vram_bytes: u64,
}

enum DFlash2Inner {
    Single {
        cpu: DFlash2CpuData,
        rank0: DFlash2Rank,
    },
    DualTp2 {
        cpu: DFlash2CpuData,
        ranks: [DFlash2Rank; 2],
    },
}

impl DFlash2Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn try_build(
        draft_gguf: std::sync::Arc<GgufModelFile>,
        target_cfg: &ModelConfig,
        mask_emb: Vec<f32>,
        target_single: Option<(&GpuStreamPlan, &dyn StreamGpuDevice)>,
        target_dual: Option<(&DualStreamPlan, &dyn StreamGpuDevice, &dyn StreamGpuDevice)>,
        n_slots: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        vram_reserve_mb: u64,
    ) -> Result<Self, String> {
        let is_qwen4 = target_cfg.arch.is_qwen4();
        let cfg = DFlash2Config::from_gguf(&draft_gguf, target_cfg)?;
        let prev_ti = draft_gguf
            .tensors
            .get("selector_predecessor.weight")
            .cloned()
            .ok_or("missing selector_predecessor.weight in dflash GGUF")?;
        let next_ti = draft_gguf
            .tensors
            .get("selector_successor.weight")
            .cloned()
            .ok_or("missing selector_successor.weight in dflash GGUF")?;
        let kv_is_q8 = ctk == KvQuant::Q8_0 && ctv == KvQuant::Q8_0 && cfg.head_dim % 32 == 0;
        let cpu = DFlash2CpuData { gguf: draft_gguf.clone(), prev_ti, next_ti, mask_emb, cfg: cfg.clone() };
        let need_snaps = if is_qwen4 { cfg.block_size.saturating_sub(1) } else { 0 };

        if let Some((dual, dev0, dev1)) = target_dual {
            match dual {
                DualStreamPlan::Tp2(tp) => {
                    let (mut r0, taps0) = DFlash2Rank::try_build(dev0, &draft_gguf, &cfg, &cpu.mask_emb, n_slots, kv_is_q8, vram_reserve_mb, Some(0))?;
                    let (r1, taps1) = match DFlash2Rank::try_build(dev1, &draft_gguf, &cfg, &cpu.mask_emb, n_slots, kv_is_q8, vram_reserve_mb, Some(1)) {
                        Ok(pair) => pair,
                        Err(e) => {
                            r0.free_all(dev0);
                            return Err(e);
                        }
                    };
                    let mut extra_vram_bytes = 0u64;
                    if need_snaps > 0 {
                        extra_vram_bytes += tp.ranks[0].ensure_dflash_snap_ring(dev0, need_snaps)?;
                        extra_vram_bytes += tp.ranks[1].ensure_dflash_snap_ring(dev1, need_snaps)?;
                    }
                    tp.ranks[0].set_dflash_taps(r0.dflash_feat_dev, r0.in_cols_local, taps0);
                    tp.ranks[1].set_dflash_taps(r1.dflash_feat_dev, r1.in_cols_local, taps1);
                    eprintln!(
                        "ferrum-dflash2: TP=2 ready (layers={}, block={}, top_k={}, swa={}, causal={}, linear={}, snaps={}, vram={:.1}+{:.1} MiB, mapped={:.1}+{:.1} MiB, extra_snap={:.1} MiB)",
                        cfg.n_layers, cfg.block_size, cfg.selector_top_k, cfg.swa_win, cfg.causal, is_qwen4, need_snaps,
                        r0.vram_used_bytes as f64 / (1024.0 * 1024.0),
                        r1.vram_used_bytes as f64 / (1024.0 * 1024.0),
                        r0.mapped_used_bytes as f64 / (1024.0 * 1024.0),
                        r1.mapped_used_bytes as f64 / (1024.0 * 1024.0),
                        extra_vram_bytes as f64 / (1024.0 * 1024.0),
                    );
                    return Ok(Self { inner: DFlash2Inner::DualTp2 { cpu, ranks: [r0, r1] }, linear_only: is_qwen4, extra_vram_bytes });
                }
                DualStreamPlan::Pp2(_) => {
                    return Err("DFlash2 requires TP=2 or single-GPU stream target (PP=2 unsupported)".to_string());
                }
            }
        }
        if let Some((plan, dev)) = target_single {
            let (r0, taps0) = DFlash2Rank::try_build(dev, &draft_gguf, &cfg, &cpu.mask_emb, n_slots, kv_is_q8, vram_reserve_mb, None)?;
            let extra_vram_bytes = if need_snaps > 0 {
                plan.ensure_dflash_snap_ring(dev, need_snaps)?
            } else {
                0
            };
            plan.set_dflash_taps(r0.dflash_feat_dev, r0.in_cols_local, taps0);
            eprintln!(
                "ferrum-dflash2: single-GPU ready (layers={}, block={}, top_k={}, swa={}, causal={}, linear={}, snaps={}, vram={:.1} MiB, mapped={:.1} MiB, extra_snap={:.1} MiB)",
                cfg.n_layers, cfg.block_size, cfg.selector_top_k, cfg.swa_win, cfg.causal, is_qwen4, need_snaps,
                r0.vram_used_bytes as f64 / (1024.0 * 1024.0),
                r0.mapped_used_bytes as f64 / (1024.0 * 1024.0),
                extra_vram_bytes as f64 / (1024.0 * 1024.0),
            );
            return Ok(Self { inner: DFlash2Inner::Single { cpu, rank0: r0 }, linear_only: is_qwen4, extra_vram_bytes });
        }
        Err("no GPU stream plan available for DFlash2".to_string())
    }

    pub fn swa_win(&self) -> usize {
        match &self.inner {
            DFlash2Inner::Single { cpu, .. } | DFlash2Inner::DualTp2 { cpu, .. } => cpu.cfg.swa_win,
        }
    }

    pub fn block_size(&self) -> usize {
        match &self.inner {
            DFlash2Inner::Single { cpu, .. } | DFlash2Inner::DualTp2 { cpu, .. } => cpu.cfg.block_size,
        }
    }

    pub fn vram_used_bytes(&self) -> u64 {
        let base = match &self.inner {
            DFlash2Inner::Single { rank0, .. } => rank0.vram_used_bytes,
            DFlash2Inner::DualTp2 { ranks, .. } => ranks[0].vram_used_bytes + ranks[1].vram_used_bytes,
        };
        base + self.extra_vram_bytes
    }

    pub fn reset_slot_state(&self, dev0: &dyn StreamGpuDevice, dev1: Option<&dyn StreamGpuDevice>, slot_id: usize) {
        match &self.inner {
            DFlash2Inner::Single { rank0, .. } => rank0.reset_slot_state(dev0, slot_id),
            DFlash2Inner::DualTp2 { ranks, .. } => {
                ranks[0].reset_slot_state(dev0, slot_id);
                if let Some(d1) = dev1 {
                    ranks[1].reset_slot_state(d1, slot_id);
                }
            }
        }
    }

    pub fn inject_kv(
        &self,
        target_single: Option<(&GpuStreamPlan, &dyn StreamGpuDevice)>,
        target_dual: Option<(&DualStreamPlan, &dyn StreamGpuDevice, &dyn StreamGpuDevice)>,
        slot_id: usize,
        pos0: usize,
        b_cnt: usize,
    ) -> Result<(), String> {
        if b_cnt == 0 {
            return Ok(());
        }
        match &self.inner {
            DFlash2Inner::Single { cpu, rank0 } => {
                let (plan, dev) = target_single.ok_or("missing single target for DFlash2 inject")?;
                dev.set_device_active();
                unsafe {
                    rank0.launch_inject_pre_ar(dev, plan, &cpu.cfg, b_cnt);
                    rank0.launch_inject_post_ar(dev, plan, &cpu.cfg, slot_id, pos0, b_cnt);
                }
                Ok(())
            }
            DFlash2Inner::DualTp2 { cpu, ranks } => {
                let (dual, dev0, dev1) = target_dual.ok_or("missing dual target for DFlash2 inject")?;
                let DualStreamPlan::Tp2(tp) = dual else {
                    return Err("DFlash2 DualTp2 requires Tp2 target".to_string());
                };
                unsafe {
                    dev0.set_device_active();
                    ranks[0].launch_inject_pre_ar(dev0, &tp.ranks[0], &cpu.cfg, b_cnt);
                    dev1.set_device_active();
                    ranks[1].launch_inject_pre_ar(dev1, &tp.ranks[1], &cpu.cfg, b_cnt);
                    tp.all_reduce_buf(dev0, dev1, ranks[0].block_out, ranks[1].block_out, b_cnt * cpu.cfg.n_embd);
                    dev0.set_device_active();
                    ranks[0].launch_inject_post_ar(dev0, &tp.ranks[0], &cpu.cfg, slot_id, pos0, b_cnt);
                    dev1.set_device_active();
                    ranks[1].launch_inject_post_ar(dev1, &tp.ranks[1], &cpu.cfg, slot_id, pos0, b_cnt);
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        target_single: Option<(&GpuStreamPlan, &dyn StreamGpuDevice)>,
        target_dual: Option<(&DualStreamPlan, &dyn StreamGpuDevice, &dyn StreamGpuDevice)>,
        slot_id: usize,
        cur_tok: u32,
        cur_tok_emb: &[f32],
        cur_pos: usize,
        n_draft: usize,
        p_min: f32,
        temp: f32,
        rng_seed: u64,
    ) -> Result<Vec<DraftTreeNode>, String> {
        if n_draft == 0 {
            return Ok(Vec::new());
        }
        let max_d = self.block_size().saturating_sub(1).min(MAX_LOGIT_B - 1);
        let eff_d = n_draft.min(max_d);
        if eff_d == 0 {
            return Ok(Vec::new());
        }
        let b_cnt = 1 + eff_d;

        match &self.inner {
            DFlash2Inner::Single { cpu, rank0 } => {
                let (plan, dev) = target_single.ok_or("missing single target for DFlash2 draft")?;
                dev.set_device_active();
                rank0.stage_block_input(dev, plan, &cpu.cfg, cur_tok_emb, eff_d);
                unsafe {
                    for l in 0..cpu.cfg.n_layers {
                        rank0.launch_draft_layer_attn(dev, plan, &cpu.cfg, l, slot_id, cur_pos, b_cnt);
                        rank0.launch_draft_layer_post_add(dev, plan, &cpu.cfg, l, "attn", b_cnt);
                        rank0.launch_draft_layer_ffn(dev, plan, &cpu.cfg, l, b_cnt);
                        rank0.launch_draft_layer_post_add(dev, plan, &cpu.cfg, l, "ffn", b_cnt);
                    }
                    let ke = rank0
                        .launch_head_and_topk(dev, plan, &cpu.cfg, eff_d, true)
                        .ok_or("DFlash2 launch_topk unsupported for vocab/k")?;
                    dev.raw_stream_sync()?;
                    let pairs = std::slice::from_raw_parts(plan.sc.topk_out_host as *const TopKPair, eff_d * ke);
                    let mut cands = Vec::with_capacity(eff_d);
                    for p in 0..eff_d {
                        cands.push(pairs[p * ke..(p + 1) * ke].iter().map(|it| (it.id, it.val)).collect());
                    }
                    let gates = std::slice::from_raw_parts(rank0.gate_host as *const f32, eff_d * cpu.cfg.selector_rank);
                    Ok(cpu.build_draft_tree(cur_tok, &cands, gates, p_min, temp, rng_seed, self.linear_only))
                }
            }
            DFlash2Inner::DualTp2 { cpu, ranks } => {
                let (dual, dev0, dev1) = target_dual.ok_or("missing dual target for DFlash2 draft")?;
                let DualStreamPlan::Tp2(tp) = dual else {
                    return Err("DFlash2 DualTp2 requires Tp2 target".to_string());
                };
                dev0.set_device_active();
                ranks[0].stage_block_input(dev0, &tp.ranks[0], &cpu.cfg, cur_tok_emb, eff_d);
                dev1.set_device_active();
                ranks[1].stage_block_input(dev1, &tp.ranks[1], &cpu.cfg, cur_tok_emb, eff_d);
                unsafe {
                    for l in 0..cpu.cfg.n_layers {
                        dev0.set_device_active();
                        ranks[0].launch_draft_layer_attn(dev0, &tp.ranks[0], &cpu.cfg, l, slot_id, cur_pos, b_cnt);
                        dev1.set_device_active();
                        ranks[1].launch_draft_layer_attn(dev1, &tp.ranks[1], &cpu.cfg, l, slot_id, cur_pos, b_cnt);
                        tp.all_reduce_buf(dev0, dev1, ranks[0].block_out, ranks[1].block_out, b_cnt * cpu.cfg.n_embd);
                        dev0.set_device_active();
                        ranks[0].launch_draft_layer_post_add(dev0, &tp.ranks[0], &cpu.cfg, l, "attn", b_cnt);
                        ranks[0].launch_draft_layer_ffn(dev0, &tp.ranks[0], &cpu.cfg, l, b_cnt);
                        dev1.set_device_active();
                        ranks[1].launch_draft_layer_post_add(dev1, &tp.ranks[1], &cpu.cfg, l, "attn", b_cnt);
                        ranks[1].launch_draft_layer_ffn(dev1, &tp.ranks[1], &cpu.cfg, l, b_cnt);
                        tp.all_reduce_buf(dev0, dev1, ranks[0].block_out, ranks[1].block_out, b_cnt * cpu.cfg.n_embd);
                        dev0.set_device_active();
                        ranks[0].launch_draft_layer_post_add(dev0, &tp.ranks[0], &cpu.cfg, l, "ffn", b_cnt);
                        dev1.set_device_active();
                        ranks[1].launch_draft_layer_post_add(dev1, &tp.ranks[1], &cpu.cfg, l, "ffn", b_cnt);
                    }
                    dev0.set_device_active();
                    let ke0 = ranks[0]
                        .launch_head_and_topk(dev0, &tp.ranks[0], &cpu.cfg, eff_d, true)
                        .ok_or("DFlash2 rank0 launch_topk unsupported")?;
                    dev1.set_device_active();
                    let ke1 = ranks[1]
                        .launch_head_and_topk(dev1, &tp.ranks[1], &cpu.cfg, eff_d, false)
                        .ok_or("DFlash2 rank1 launch_topk unsupported")?;
                    dev0.raw_stream_sync()?;
                    dev1.raw_stream_sync()?;

                    let s0 = std::slice::from_raw_parts(tp.ranks[0].sc.topk_out_host as *const TopKPair, eff_d * ke0);
                    let s1 = std::slice::from_raw_parts(tp.ranks[1].sc.topk_out_host as *const TopKPair, eff_d * ke1);
                    let mut cands = Vec::with_capacity(eff_d);
                    for p in 0..eff_d {
                        let mut merged = Vec::with_capacity(ke0 + ke1);
                        for it in &s0[p * ke0..(p + 1) * ke0] {
                            merged.push((it.id, it.val));
                        }
                        for it in &s1[p * ke1..(p + 1) * ke1] {
                            merged.push((it.id + tp.v0_count as u32, it.val));
                        }
                        merged.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&b.0))
                        });
                        merged.truncate(cpu.cfg.selector_top_k);
                        cands.push(merged);
                    }
                    let gates = std::slice::from_raw_parts(ranks[0].gate_host as *const f32, eff_d * cpu.cfg.selector_rank);
                    Ok(cpu.build_draft_tree(cur_tok, &cands, gates, p_min, temp, rng_seed, self.linear_only))
                }
            }
        }
    }

    pub fn free_all(
        &mut self,
        target_single: Option<(&GpuStreamPlan, &dyn StreamGpuDevice)>,
        target_dual: Option<(&DualStreamPlan, &dyn StreamGpuDevice, &dyn StreamGpuDevice)>,
    ) {
        if let Some((plan, _)) = target_single {
            plan.clear_dflash_taps();
        }
        if let Some((DualStreamPlan::Tp2(tp), _, _)) = target_dual {
            tp.ranks[0].clear_dflash_taps();
            tp.ranks[1].clear_dflash_taps();
        }
        match &mut self.inner {
            DFlash2Inner::Single { rank0, .. } => {
                if let Some((_, dev)) = target_single {
                    rank0.free_all(dev);
                }
            }
            DFlash2Inner::DualTp2 { ranks, .. } => {
                if let Some((_, dev0, dev1)) = target_dual {
                    ranks[0].free_all(dev0);
                    ranks[1].free_all(dev1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_paged_kv_allocator_evicts_lru_idle_tail_and_guards_busy() {
        // 4 total pages (1024 unified tokens), 2 slots each allowed up to 4 pages
        let mut pa = PageAllocState::new(2, 4, 4);
        pa.on_slot_acquired(0, 0);
        assert!(pa.ensure_pages(0, 700).unwrap()); // allocates 3 pages (0, 1, 2)
        assert_eq!(pa.slot_pages[0], vec![0, 1, 2]);
        assert_eq!(pa.free_pages.len(), 1);

        // While slot 0 is still busy, slot 1 can take the 1 free page (256 tok),
        // but asking for 2 pages (512 tok) fails cleanly without touching busy slot 0!
        pa.on_slot_acquired(1, 0);
        assert!(pa.ensure_pages(1, 256).unwrap());
        assert!(pa.ensure_pages(1, 512).is_err());
        assert_eq!(pa.slot_pages[0].len(), 3);

        // Once slot 0 releases, slot 1 can evict 2 tail pages from idle slot 0 (leaving 1 page = 256 tok cap)!
        pa.on_slot_released(0);
        assert!(pa.ensure_pages(1, 768).unwrap());
        assert_eq!(pa.slot_pages[1].len(), 3);
        assert_eq!(pa.slot_pages[0], vec![0]);
        assert_eq!(pa.take_evicted_caps(), vec![(0, KV_PAGE_SIZE)]);
        pa.on_slot_released(1);

        // Re-acquiring slot 1 with reuse=200 immediately returns excess pages (>1) to free pool!
        pa.on_slot_acquired(1, 200);
        assert_eq!(pa.slot_pages[1].len(), 1);
        assert_eq!(pa.free_pages.len(), 2);
    }

    #[test]
    fn gpu_stream_full_kernel_suite_compiles_and_runs_dp4a_on_cuda_or_rocm() {
        let eng = crate::hybrid::HybridEngine::init(crate::hybrid::BackendChoice::Auto, None, 2, None);
        let Some(dev) = eng.gpu.as_ref().and_then(|g| g.as_stream_device()) else {
            return;
        };
        dev.set_device_active();
        let module = dev
            .compile_module_from_src(GPU_STREAM_SRC, "ferrum_gpu_stream")
            .expect("compile full 60-kernel Qwen4 GPU suite");

        for kname in [
            "quantize_q8_1", "embed_tok_q5_k", "embed_tok_f32",
            "q4_gemm_iq4_xs", "q4_gemm_iq4_xs_b8", "q4_gemm_q4_k", "q4_gemm_q4_k_b1_lds", "q4_gemm_q4_k_row1", "q4_gemm_q4_k_mmq_b4", "q4_gemm_q4_k_b8", "q4_gemm_q4_k_b16", "q4_gemm_q4_k_b4_m16", "q4_gemm_q4_k_b8_m16", "q4_gemm_q4_k_b16_m16",
            "q4_qkvg_q4_k_b1_lds", "q4_qkvg_q4_k_b4", "q4_qkvg_q4_k_b8", "q4_qkvg_q4_k_b16",
            "q4_ffn_gate_up_swiglu_q4_k_b1_lds", "q4_ffn_gate_up_swiglu_q4_k_b8", "logit_scale_softcap_k",
            "q4_gemm_q5_k", "q4_gemm_q5_k_b8", "q4_gemm_q6_k", "q4_gemm_q6_k_b8",
            "q4_lm_head_q6_k_lds", "q4_gemm_q8_0", "q4_gemm_q8_0_row1", "q4_gemm_q8_0_b8",
            "q4_gemm_bf16", "q4_gemm_bf16_b8", "q4_gemm_bf16_b16", "q4_gemm_f16", "q4_gemm_f32", "q4_gemm_f32_row1",
            "moe_topk_softmax", "moe_build_unique_k",
            "moe_gu_iq4_xs", "moe_gu_q4_k", "moe_gu_q5_k", "moe_gu_f32",
            "moe_gu_grp_iq4_xs", "moe_gu_grp_q4_k", "moe_gu_grp_q5_k",
            "moe_down_q4_k", "moe_down_q5_k", "moe_down_f32",
            "moe_down_grp_q4_k", "moe_down_grp_q5_k",
            "moe_shexp_gu_swiglu_q8_0", "shexp_swiglu_dot", "moe_combine_shexp",
            "grouped_rms_norm_k", "grouped_rms_norm_q8_1_k",
            "hc_post_down_k", "hc_post_down_q8_1_k",
            "hc_apply_gate_k", "hc_apply_gate_q8_1_k",
            "hc_combine_k", "hc_broadcast_emb_k",
            "ple_gate_k", "ple_conv_add_k",
            "deltanet_conv_silu_k", "deltanet_l2norm_qk_k", "deltanet_ba_prep_k",
            "gated_deltanet_step_vgpr", "ssm_norm_gate_k",
            "qkv_prep_imrope_kv_k",
            "qkv_prep_std_kv_k",
            "rms_norm_residual_add_k",
            "swiglu_dense_f32_k",
            "swiglu_dense_q8_1_k",
            "qsa_write_raw_k", "qsa_pool_blocks_k", "qsa_q_norm_rope_k",
            "qsa_score_pools_tiled_k", "qsa_select_topk_k",
            "gqa_paged_shared_decode_k", "gqa_splitk_reduce_gate_k",
            "mtp_concat_eh_k",
            "argmax_stage1_k", "argmax_stage2_k",
            "topk_stage1_k", "topk_stage2_k",
            "pack_f32_to_bf16_k", "add_bf16_to_f32_k", "tp_add_bf16_rms_norm_res_add_k", "pack_f32_to_q8_ar_k", "add_q8_ar_to_f32_k", "copy_strided_f32_k", "copy_hc_mean_f32_k", "dflash2_conv_k", "dflash_init_block_input_k", "compact_tree_kv_taps_k",
        ] {
            let f = dev.module_get_fn(module, kname).unwrap_or_else(|e| panic!("missing kernel {}: {}", kname, e));
            assert!(!f.is_null(), "null kernel {}", kname);
        }

        // Execute live On-GPU Q8_1 quantizer + hardware `dp4a`/`sudot4` Q8_0 GEMV on the real GPU!
        let fn_q = dev.module_get_fn(module, "quantize_q8_1").unwrap();
        let fn_gemm = dev.module_get_fn(module, "q4_gemm_q8_0").unwrap();
        let cols = 256usize;
        let rows = 16usize;
        let nb = cols / 32;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).sin() * 0.8).collect();
        let mut w_raw = vec![0u8; rows * nb * 34];
        let d_bits = crate::quant::f32_to_f16(0.05);
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                w_raw[off] = d_bits as u8;
                w_raw[off + 1] = (d_bits >> 8) as u8;
                for j in 0..32 {
                    w_raw[off + 2 + j] = (((r * 13 + b * 7 + j * 3) % 100) as i32 - 50) as i8 as u8;
                }
            }
        }
        let mut xq_ref = Vec::new();
        crate::quant::quantize_f32_to_q8_0(&x, &mut xq_ref);
        let mut x_qdeq = Vec::with_capacity(cols);
        for blk in &xq_ref {
            for &q in &blk.qs {
                x_qdeq.push((q as f32) * blk.d);
            }
        }
        let mut y_ref = vec![0.0f32; rows];
        let mut row_f = vec![0.0f32; cols];
        for r in 0..rows {
            crate::quant::dequantize_row(GgmlType::Q8_0, &w_raw[r * nb * 34..(r + 1) * nb * 34], &mut row_f);
            y_ref[r] = row_f.iter().zip(x_qdeq.iter()).map(|(a, b)| a * b).sum();
        }

        unsafe {
            let x_dev = dev.raw_alloc_dev(cols * 4).unwrap();
            let xq_dev = dev.raw_alloc_dev(nb * 40).unwrap();
            let mut vram_rem = u64::MAX;
            let w_buf = dev.upload_weight_auto(&w_raw, true, &mut vram_rem).unwrap();
            let (y_host, y_dev) = dev.raw_alloc_mapped(rows * 4).unwrap();

            assert_eq!(dev.raw_h2d_async(x_dev, x.as_ptr() as *const _, cols * 4), 0);
            let mut p_x = x_dev;
            let mut p_xq = xq_dev;
            let mut p_nb = nb as i32;
            let mut q_params = [
                &mut p_x as *mut _ as *mut core::ffi::c_void,
                &mut p_xq as *mut _ as *mut core::ffi::c_void,
                &mut p_nb as *mut _ as *mut core::ffi::c_void,
            ];
            assert_eq!(dev.raw_launch(fn_q, ((nb as u32) + 3) / 4, 1, 1, 128, 1, 1, 0, &mut q_params), 0);

            let mut p_w = w_buf.ptr;
            let mut p_y = y_dev;
            let mut p_c = cols as i32;
            let mut p_r = rows as i32;
            let mut p_b = 1i32;
            let mut p_os = rows as i32;
            let mut g_params = [
                &mut p_w as *mut _ as *mut core::ffi::c_void,
                &mut p_xq as *mut _ as *mut core::ffi::c_void,
                &mut p_y as *mut _ as *mut core::ffi::c_void,
                &mut p_c as *mut _ as *mut core::ffi::c_void,
                &mut p_r as *mut _ as *mut core::ffi::c_void,
                &mut p_b as *mut _ as *mut core::ffi::c_void,
                &mut p_os as *mut _ as *mut core::ffi::c_void,
            ];
            assert_eq!(dev.raw_launch(fn_gemm, ((rows as u32) + 3) / 4, 1, 1, 128, 1, 1, 0, &mut g_params), 0);
            dev.raw_stream_sync().unwrap();

            let y_gpu = std::slice::from_raw_parts(y_host as *const f32, rows);
            for r in 0..rows {
                let err = (y_gpu[r] - y_ref[r]).abs();
                assert!(err < 1e-3, "dp4a row {} gpu={} ref={} err={}", r, y_gpu[r], y_ref[r], err);
            }

            dev.raw_free_host(y_host);
            dev.free_weight_buf(w_buf);
            dev.raw_free_dev(xq_dev);
            dev.raw_free_dev(x_dev);
        }
        dev.module_unload(module);
    }

    fn build_mini_qwen4_dual_gpu_gguf(ff: usize) -> Vec<u8> {
        use crate::gguf::{GgufBuilder, GgufValue};
        let (vocab, embd, n_exp, hc, lr) = (1024usize, 64usize, 4usize, 2usize, 16usize);
        let (nk, nv, hd_s, conv_k) = (4usize, 8usize, 128usize, 4usize);
        let qk_dim = nk * hd_s; // 512
        let v_dim = nv * hd_s; // 1024
        let conv_dim = 2 * qk_dim + v_dim; // 2048
        let (n_heads, n_kv, head_dim) = (4usize, 2usize, 16usize);
        let mut rng = 0x1357_9bdfu32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.06
        };
        let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let ones_hd = vec![1.0f32; head_dim];
        let ones_ssm_hd = vec![1.0f32; hd_s];
        let neg_a = vec![-0.4f32; nv];
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        let mut out_head = rv(vocab * embd);
        for j in 0..embd {
            let v = ((j as f32) * 0.37 + 0.2).sin() * 3.0;
            out_head[600 * embd + j] = v;
            out_head[601 * embd + j] = -v;
        }
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4-dual-gpu")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.embedding_length_per_layer_input", 16)
            .kv_u32("qwen4exp.block_count", 5)
            .kv_u32("qwen4exp.nextn_predict_layers", 1)
            .kv_u32("qwen4exp.full_attention_interval", 4)
            .kv_arr(
                "qwen4exp.attention.recurrent_layers",
                vec![true, true, true, false, false].into_iter().map(GgufValue::Bool).collect(),
            )
            .kv_arr(
                "qwen4exp.attention.compress_ratios",
                vec![0, 0, 0, 4, 0].into_iter().map(GgufValue::I32).collect(),
            )
            .kv_u32("qwen4exp.attention.indexer.head_count", 2)
            .kv_u32("qwen4exp.attention.indexer.key_length", 16)
            .kv_u32("qwen4exp.attention.indexer.top_k", 8)
            .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
            .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
            .kv_u32("qwen4exp.ssm.conv_kernel", conv_k as u32)
            .kv_u32("qwen4exp.ssm.state_size", hd_s as u32)
            .kv_u32("qwen4exp.ssm.group_count", nk as u32)
            .kv_u32("qwen4exp.ssm.time_step_rank", nv as u32)
            .kv_u32("qwen4exp.ssm.inner_size", v_dim as u32)
            .kv_u32("qwen4exp.expert_count", n_exp as u32)
            .kv_u32("qwen4exp.expert_used_count", 2)
            .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
            .kv_u32("qwen4exp.expert_shared_feed_forward_length", ff as u32)
            .kv_u32("qwen4exp.ple.ngram_size", 3)
            .kv_u32("qwen4exp.ple.heads_per_ngram", 2)
            .kv_arr("qwen4exp.ple.layers", vec![GgufValue::U32(0)])
            .kv_arr("qwen4exp.ple.head_offsets", vec![0, 8, 16, 24].into_iter().map(GgufValue::U64).collect())
            .kv_arr("qwen4exp.ple.head_vocab_sizes", vec![8, 8, 8, 8].into_iter().map(GgufValue::U64).collect())
            .kv_u32("qwen4exp.ple.conv_kernel", 4)
            .kv_u32("qwen4exp.ple.eos_token_id", 4)
            .kv_u32("qwen4exp.attention.head_count", n_heads as u32)
            .kv_u32("qwen4exp.attention.head_count_kv", n_kv as u32)
            .kv_u32("qwen4exp.attention.key_length", head_dim as u32)
            .kv_u32("qwen4exp.rope.dimension_count", head_dim as u32)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output.weight", vec![embd, vocab], &out_head)
            .tensor_f32("per_layer_token_embd.weight", vec![16, 32], &rv(16 * 32))
            .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &rv(embd * hc * lr))
            .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &rv(lr * embd * hc));

        for l in 0..5usize {
            let p = format!("blk.{}", l);
            if l == 0 {
                b = b
                    .tensor_f32(&format!("{}.ple_key.weight", p), vec![64, embd * hc], &rv(64 * embd * hc))
                    .tensor_f32(&format!("{}.ple_value.weight", p), vec![64, embd], &rv(64 * embd))
                    .tensor_f32(&format!("{}.ple_norm_key.weight", p), vec![embd * hc], &ones_hc)
                    .tensor_f32(&format!("{}.ple_norm_query.weight", p), vec![embd * hc], &ones_hc)
                    .tensor_f32(&format!("{}.ple_norm_conv.weight", p), vec![embd * hc], &ones_hc)
                    .tensor_f32(&format!("{}.ple_conv1d.weight", p), vec![4, embd * hc], &rv(4 * embd * hc));
            }
            if l == 4 {
                b = b
                    .tensor_f32(&format!("{}.nextn.enorm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.nextn.hnorm.weight", p), vec![embd * hc], &ones_hc)
                    .tensor_f32(&format!("{}.nextn.eh_proj.weight", p), vec![embd * 2, embd], &rv(embd * 2 * embd))
                    .tensor_f32(&format!("{}.nextn.hc_head_norm.weight", p), vec![embd * hc], &ones_hc)
                    .tensor_f32(&format!("{}.nextn.hc_head_down.weight", p), vec![embd * hc, lr], &rv(embd * hc * lr))
                    .tensor_f32(&format!("{}.nextn.hc_head_up.weight", p), vec![lr, embd * hc], &rv(lr * embd * hc));
            }
            b = b
                .tensor_f32(&format!("{}.hc_attn_norm.weight", p), vec![embd * hc], &ones_hc)
                .tensor_f32(&format!("{}.hc_attn_down_inject.weight", p), vec![embd * hc, lr + hc], &rv(embd * hc * (lr + hc)))
                .tensor_f32(&format!("{}.hc_attn_up.weight", p), vec![lr, embd * hc], &rv(lr * embd * hc));
            if l < 3 {
                b = b
                    .tensor_f32(&format!("{}.attn_qkv_gate.weight", p), vec![embd, conv_dim + v_dim], &rv(embd * (conv_dim + v_dim)))
                    .tensor_f32(&format!("{}.ssm_beta_alpha.weight", p), vec![embd, nv * 2], &rv(embd * nv * 2))
                    .tensor_f32(&format!("{}.ssm_a", p), vec![nv], &neg_a)
                    .tensor_f32(&format!("{}.ssm_conv1d.weight", p), vec![conv_k, conv_dim], &rv(conv_k * conv_dim))
                    .tensor_f32(&format!("{}.ssm_norm.weight", p), vec![hd_s], &ones_ssm_hd)
                    .tensor_f32(&format!("{}.ssm_out.weight", p), vec![v_dim, embd], &rv(v_dim * embd));
            } else {
                b = b
                    .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, embd * 2], &rv(embd * embd * 2))
                    .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, n_kv * head_dim], &rv(embd * n_kv * head_dim))
                    .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, n_kv * head_dim], &rv(embd * n_kv * head_dim))
                    .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![head_dim], &ones_hd)
                    .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![head_dim], &ones_hd)
                    .tensor_f32(&format!("{}.attn_output.weight", p), vec![embd, embd], &rv(embd * embd));
                if l == 3 {
                    b = b
                        .tensor_f32(&format!("{}.indexer.k_proj.weight", p), vec![embd, 16], &rv(embd * 16))
                        .tensor_f32(&format!("{}.indexer.k_norm.weight", p), vec![16], &ones_hd)
                        .tensor_f32(&format!("{}.indexer.q_proj.weight", p), vec![embd, 32], &rv(embd * 32))
                        .tensor_f32(&format!("{}.indexer.q_norm.weight", p), vec![16], &ones_hd);
                }
            }
            b = b
                .tensor_f32(&format!("{}.hc_ffn_norm.weight", p), vec![embd * hc], &ones_hc)
                .tensor_f32(&format!("{}.hc_ffn_down_inject.weight", p), vec![embd * hc, lr + hc], &rv(embd * hc * (lr + hc)))
                .tensor_f32(&format!("{}.hc_ffn_up.weight", p), vec![lr, embd * hc], &rv(lr * embd * hc))
                .tensor_f32(&format!("{}.ffn_gate_inp.weight", p), vec![embd, n_exp], &rv(embd * n_exp))
                .tensor_f32(&format!("{}.ffn_gate_inp_shexp.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_gate_shexp.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_up_shexp.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_down_shexp.weight", p), vec![ff, embd], &rv(ff * embd))
                .tensor_f32(&format!("{}.ffn_gate_exps.weight", p), vec![embd, ff, n_exp], &rv(embd * ff * n_exp))
                .tensor_f32(&format!("{}.ffn_up_exps.weight", p), vec![embd, ff, n_exp], &rv(embd * ff * n_exp))
                .tensor_f32(&format!("{}.ffn_down_exps.weight", p), vec![ff, embd, n_exp], &rv(ff * embd * n_exp));
        }
        b.build()
    }

    #[test]
    fn dual_gpu_tp2_and_pp2_match_single_gpu_qwen4_prefill_decode_and_mtp() {
        use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
        use crate::model::{LoadOptions, Model};

        let probe = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        if probe.gpu.as_ref().and_then(|g| g.as_stream_device()).is_none() {
            return;
        }
        drop(probe);

        let path = std::env::temp_dir().join("ferrum_dual_gpu_qwen4_parity.gguf");
        std::fs::write(&path, build_mini_qwen4_dual_gpu_gguf(64)).unwrap();

        let make_opts = || {
            let mut opts = LoadOptions::default();
            opts.n_slots = 2;
            opts.unified_kv = true;
            opts.n_ctx = 512;
            opts
        };
        let seq: Vec<u32> = (0..18).map(|i| ((i * 7 + 3) % 64) as u32).collect();

        // Reference: single-GPU GpuStreamPlan
        let eng_s = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        let m_s = Model::load(&path, eng_s, make_opts(), None).unwrap();
        assert_eq!(m_s.multi_gpu_mode_tag(), "single");
        assert!(m_s.has_gpu_stream());
        let mut pool_s = m_s.new_kv_pool();
        let (ss, r0, _) = pool_s.acquire_slot(&seq[..16]).unwrap();
        m_s.notify_slot_acquired(ss, r0);
        let (arg_s, _, logits_s) = m_s.eval_tokens_prefill_with_params(&mut pool_s.slots[ss], &seq[..16], None, true, true);
        let _ = arg_s;
        assert_eq!(logits_s.len(), 1024);
        let l_s_step = m_s.forward_token(&mut pool_s.slots[ss], seq[16], 16);
        pool_s.slots[ss].tokens.push(seq[16]);
        pool_s.slots[ss].n_past = 17;
        m_s.save_slot_checkpoint_gpu(&mut pool_s.slots[ss]);
        let (dp_s, da_s, mtp_s) = m_s.gpu_mtp_step(&mut pool_s.slots[ss], seq[17], 2).unwrap();
        assert_eq!(dp_s, 2, "single-gpu expected 2 proposed MTP drafts");
        let _ = da_s;

        for mode in [MultiGpuMode::Tp, MultiGpuMode::Pp] {
            let eng_d = HybridEngine::init_multi(
                BackendChoice::Auto,
                DeviceSpec::Pair(0, 0),
                mode,
                None,
                2,
                None,
            );
            assert!(eng_d.gpu_peer.is_some(), "pair(0,0) must initialize dual stream backends");
            let m_d = Model::load(&path, eng_d, make_opts(), None).unwrap();
            let expected_tag = if mode == MultiGpuMode::Tp { "tp2" } else { "pp2" };
            assert_eq!(m_d.multi_gpu_mode_tag(), expected_tag);
            assert!(m_d.has_gpu_stream());

            let mut pool_d = m_d.new_kv_pool();
            assert_eq!(pool_d.slots[0].layers[0].kv_dim, 0);
            let (sd, rd, _) = pool_d.acquire_slot(&seq[..16]).unwrap();
            m_d.notify_slot_acquired(sd, rd);
            let (_, _, logits_d) = m_d.eval_tokens_prefill_with_params(&mut pool_d.slots[sd], &seq[..16], None, true, true);
            assert_eq!(logits_d.len(), 1024);
            let tol = if mode == MultiGpuMode::Tp && std::env::var("FERRUM_TP_FP32_AR").ok().as_deref() == Some("0") {
                1.5e-2
            } else {
                5e-3
            };
            let prefill_diff = logits_s.iter().zip(logits_d.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                prefill_diff < tol,
                "mode={} prefill logits diff={} (s[0..4]={:?} d[0..4]={:?})",
                expected_tag, prefill_diff, &logits_s[..4], &logits_d[..4]
            );

            // Decode step parity + checkpoint save/restore round-trip!
            let l_d_step = m_d.forward_token(&mut pool_d.slots[sd], seq[16], 16);
            pool_d.slots[sd].tokens.push(seq[16]);
            pool_d.slots[sd].n_past = 17;
            let step_diff = l_s_step.iter().zip(l_d_step.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(step_diff < tol, "mode={} decode step diff={}", expected_tag, step_diff);

            m_d.save_slot_checkpoint_gpu(&mut pool_d.slots[sd]);
            let saved_cp = pool_d.slots[sd].checkpoints.last().unwrap().clone();
            let (dp_d, da_d, mtp_d) = m_d.gpu_mtp_step(&mut pool_d.slots[sd], seq[17], 2).unwrap();
            assert_eq!(dp_d, 2, "mode={} expected 2 proposed MTP drafts, got {} (s={})", expected_tag, dp_d, dp_s);
            assert!(!mtp_d.is_empty() && mtp_d[0] == mtp_s[0], "mode={} mtp_d={:?} mtp_s={:?}", expected_tag, mtp_d, mtp_s);
            let _ = da_d;

            // Reset slot, restore saved checkpoint from host back to both GPUs, and verify exact step replay!
            m_d.sync_gpu_slot_after_acquire(&pool_d.slots[sd], 0);
            pool_d.slots[sd].checkpoints = vec![saved_cp];
            pool_d.slots[sd].restore_checkpoint(17);
            m_d.sync_gpu_slot_after_acquire(&pool_d.slots[sd], 17);
            let l_d_replay = m_d.forward_token(&mut pool_d.slots[sd], seq[17], 17);
            assert!(l_d_replay.iter().all(|v| v.is_finite()), "mode={} restored replay non-finite", expected_tag);
            let am_d = l_d_replay
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32);
            assert_eq!(am_d, Some(mtp_s[0]), "mode={} checkpoint replay argmax mismatch: {:?} vs {}", expected_tag, am_d, mtp_s[0]);
            drop(m_d);
        }
        drop(m_s);

        let _ = std::fs::remove_file(&path);

        // EP=2 + Rank-0-only shared expert parity check (odd ff=33 forces moe_ep=true, shared_split=false)
        let ep_path = std::env::temp_dir().join("ferrum_dual_gpu_qwen4_ep_parity.gguf");
        std::fs::write(&ep_path, build_mini_qwen4_dual_gpu_gguf(33)).unwrap();
        let m_es = Model::load(&ep_path, HybridEngine::init(BackendChoice::Auto, None, 2, None), make_opts(), None).unwrap();
        let mut p_es = m_es.new_kv_pool();
        let (ses, res0, _) = p_es.acquire_slot(&seq[..16]).unwrap();
        m_es.notify_slot_acquired(ses, res0);
        let (_, _, l_es) = m_es.eval_tokens_prefill_with_params(&mut p_es.slots[ses], &seq[..16], None, true, true);
        let (dp_es, _, mtp_es) = m_es.gpu_mtp_step(&mut p_es.slots[ses], seq[16], 2).unwrap();
        assert_eq!(dp_es, 2, "EP single-gpu expected 2 proposed MTP drafts");

        let eng_ep = HybridEngine::init_multi(
            BackendChoice::Auto,
            DeviceSpec::Pair(0, 0),
            MultiGpuMode::Tp,
            None,
            2,
            None,
        );
        let m_ed = Model::load(&ep_path, eng_ep, make_opts(), None).unwrap();
        assert_eq!(m_ed.multi_gpu_mode_tag(), "tp2");
        let mut p_ed = m_ed.new_kv_pool();
        let (sed, red0, _) = p_ed.acquire_slot(&seq[..16]).unwrap();
        m_ed.notify_slot_acquired(sed, red0);
        let (_, _, l_ed) = m_ed.eval_tokens_prefill_with_params(&mut p_ed.slots[sed], &seq[..16], None, true, true);
        let ep_diff = l_es.iter().zip(l_ed.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(ep_diff < 5e-3, "EP=2 prefill logits diff={}", ep_diff);
        let (dp_ed, _, mtp_ed) = m_ed.gpu_mtp_step(&mut p_ed.slots[sed], seq[16], 2).unwrap();
        assert_eq!(dp_ed, 2, "EP=2 expected 2 proposed MTP drafts, got {} (s={})", dp_ed, dp_es);
        assert!(!mtp_ed.is_empty() && mtp_ed[0] == mtp_es[0], "EP=2 mtp_ed={:?} mtp_es={:?}", mtp_ed, mtp_es);
        drop(m_ed);
        drop(m_es);
        let _ = std::fs::remove_file(&ep_path);
    }

    fn build_mini_muse_glimmer_dual_gpu_gguf() -> Vec<u8> {
        use crate::gguf::{GgufBuilder, GgufValue};
        let (vocab, embd, ff) = (1024usize, 64usize, 128usize);
        let (n_heads, n_kv, head_dim) = (8usize, 2usize, 32usize);
        let q_dim = n_heads * head_dim; // 256
        let kv_dim = n_kv * head_dim;   // 64
        let mut rng = 0x9e37_79b9u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = vec![1.0f32; embd];
        let ones_hd = vec![1.0f32; head_dim];
        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::Str(match i {
                    0 => "<|begin_of_text|>".to_string(),
                    1 => "<|start|>".to_string(),
                    2 => "<|message|>".to_string(),
                    3 => "<|eom|>".to_string(),
                    4 => "<|eot|>".to_string(),
                    _ => format!("g{}", i),
                })
            })
            .collect();

        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "muse-glimmer")
            .kv_str("general.name", "mini-muse-glimmer-dual-gpu")
            .kv_u32("muse-glimmer.embedding_length", embd as u32)
            .kv_u32("muse-glimmer.block_count", 4)
            .kv_u32("muse-glimmer.full_attention_interval", 4)
            .kv_arr(
                "muse-glimmer.attention.sliding_window_pattern",
                vec![true, true, true, false].into_iter().map(GgufValue::Bool).collect(),
            )
            .kv_u32("muse-glimmer.attention.sliding_window", 8)
            .kv_f32("muse-glimmer.logit_scale", 0.25)
            .kv_f32("muse-glimmer.final_logit_softcapping", 20.0)
            .kv_u32("muse-glimmer.attention.head_count", n_heads as u32)
            .kv_u32("muse-glimmer.attention.head_count_kv", n_kv as u32)
            .kv_u32("muse-glimmer.attention.key_length", head_dim as u32)
            .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
            .kv_u32("muse-glimmer.context_length", 128)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            // Tied LM head (no `output.weight` -> exercises Tier-0 upload & TP-rank vocab slicing of `token_embd.weight`!)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output_norm.weight", vec![embd], &ones);

        for l in 0..4usize {
            let p = format!("blk.{}", l);
            b = b
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_gate.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &rv(ff * embd));
            if l < 2 {
                // Fused `ffn_gate_up` + `.attn_out.weight` + `attn_post_norm`/`ffn_post_norm`
                b = b
                    .tensor_f32(&format!("{}.attn_post_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.ffn_post_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.attn_out.weight", p), vec![q_dim, embd], &rv(q_dim * embd))
                    .tensor_f32(&format!("{}.ffn_gate_up.weight", p), vec![embd, ff * 2], &rv(embd * ff * 2));
            } else {
                // Separate `ffn_gate`/`ffn_up` + `.attn_output.weight` + QKV biases + `post_attention_norm`/`post_ffw_norm`
                b = b
                    .tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.attn_q.bias", p), vec![q_dim], &rv(q_dim))
                    .tensor_f32(&format!("{}.attn_k.bias", p), vec![kv_dim], &rv(kv_dim))
                    .tensor_f32(&format!("{}.attn_v.bias", p), vec![kv_dim], &rv(kv_dim))
                    .tensor_f32(&format!("{}.attn_output.weight", p), vec![q_dim, embd], &rv(q_dim * embd))
                    .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, ff], &rv(embd * ff))
                    .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, ff], &rv(embd * ff));
            }
        }
        b.build()
    }

    #[test]
    fn dual_gpu_tp2_and_pp2_match_single_gpu_muse_glimmer_swa_nope_and_ngram() {
        use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
        use crate::model::{LoadOptions, Model};

        let probe = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        if probe.gpu.as_ref().and_then(|g| g.as_stream_device()).is_none() {
            return;
        }
        drop(probe);

        let path = std::env::temp_dir().join("ferrum_dual_gpu_muse_glimmer.gguf");
        std::fs::write(&path, build_mini_muse_glimmer_dual_gpu_gguf()).unwrap();

        let make_opts = || {
            let mut opts = LoadOptions::default();
            opts.n_slots = 2;
            opts.unified_kv = true;
            opts.n_ctx = 128;
            opts
        };
        let seq24: Vec<u32> = vec![
            5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 5, 6, 7, 8, 9,
        ];

        // Reference: CPU `forward_standard`
        let m_cpu = Model::load(&path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), make_opts(), None).unwrap();
        let mut p_cpu = m_cpu.new_kv_pool();
        let (sc, _, _) = p_cpu.acquire_slot(&seq24[..22]).unwrap();
        let l_cpu_pre = m_cpu.eval_tokens(&mut p_cpu.slots[sc], &seq24[..22]);
        let l_cpu_step = m_cpu.forward_token(&mut p_cpu.slots[sc], seq24[22], 22);
        p_cpu.slots[sc].tokens.push(seq24[22]);
        p_cpu.slots[sc].n_past = 23;
        let greedy_step0 = l_cpu_step
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap();
        let l_cpu_next = m_cpu.forward_token(&mut p_cpu.slots[sc], greedy_step0, 23);
        drop(m_cpu);

        let mut greedy = crate::sampler::SamplingParams::default();
        greedy.temperature = 0.0;
        let mut sampler = crate::sampler::Sampler::new(1);

        // Single-GPU, TP=2, and PP=2 parity + GPU-batched N-gram verification (`b_cnt=4`)
        for (mode_opt, expected_tag) in [
            (None, "single"),
            (Some(MultiGpuMode::Tp), "tp2"),
            (Some(MultiGpuMode::Pp), "pp2"),
        ] {
            let eng = match mode_opt {
                None => HybridEngine::init(BackendChoice::Auto, None, 2, None),
                Some(mode) => HybridEngine::init_multi(
                    BackendChoice::Auto,
                    DeviceSpec::Pair(0, 0),
                    mode,
                    None,
                    2,
                    None,
                ),
            };
            let m = Model::load(&path, eng, make_opts(), None).unwrap();
            assert!(m.has_gpu_stream(), "expected stream engine for muse-glimmer mode={}", expected_tag);
            assert_eq!(m.multi_gpu_mode_tag(), expected_tag);
            let mut pool = m.new_kv_pool();
            assert_eq!(pool.slots[0].layers[0].kv_dim, 0, "GPU must own KV (zero CPU KvVec)");
            assert_eq!(pool.slots[0].layers[0].ring_cap, 16);
            assert_eq!(pool.slots[0].layers[3].ring_cap, 0);

            let (sd, rd, _) = pool.acquire_slot(&seq24[..22]).unwrap();
            m.notify_slot_acquired(sd, rd);
            let (_, _, l_pre) = m.eval_tokens_prefill_with_params(&mut pool.slots[sd], &seq24[..22], None, true, false);
            let pre_diff = l_cpu_pre.iter().zip(l_pre.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(pre_diff < 5e-3, "muse {} prefill logits diff={}", expected_tag, pre_diff);

            // Check GPU-batched N-gram step (`cur_tok=8` proposes `[9, 10, 11]` -> `b_cnt=4`)
            let (dp, da, toks_ng) = m
                .gpu_ngram_step_with_sampler(&mut pool.slots[sd], seq24[22], 3, &mut sampler, &seq24[..22], &greedy)
                .unwrap();
            assert_eq!(dp, 3, "muse {} expected 3 N-gram drafts", expected_tag);
            assert!(!toks_ng.is_empty() && toks_ng[0] == greedy_step0, "muse {} ngram tok0={:?} expected {}", expected_tag, toks_ng, greedy_step0);

            // Compare subsequent token logits directly when draft[0] was rejected (`da == 0`), or
            // verify step-by-step exact equivalence on a fresh slot.
            if da == 0 {
                let pos_after = pool.slots[sd].n_past;
                let l_after = m.forward_token(&mut pool.slots[sd], toks_ng[0], pos_after);
                let after_diff = l_cpu_next.iter().zip(l_after.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(after_diff < 5e-3, "muse {} post-ngram logits diff={}", expected_tag, after_diff);
            } else {
                // Re-run single-token decode on the same prefill state to confirm every emitted token matches exact greedy.
                let mut ref_pool = m.new_kv_pool();
                let (sr, rr, _) = ref_pool.acquire_slot(&seq24[..22]).unwrap();
                m.notify_slot_acquired(sr, rr);
                let _ = m.eval_tokens_prefill_with_params(&mut ref_pool.slots[sr], &seq24[..22], None, false, false);
                let mut t = seq24[22];
                for (i, &em) in toks_ng.iter().enumerate() {
                    let (am, _) = m.eval_single_argmax(&mut ref_pool.slots[sr], t);
                    assert_eq!(am, Some(em), "muse {} ngram token[{}] mismatch", expected_tag, i);
                    t = em;
                }
            }

            // Fresh slot single-token decode parity vs CPU at `pos = 22`
            let mut p2 = m.new_kv_pool();
            let (s2, r2, _) = p2.acquire_slot(&seq24[..22]).unwrap();
            m.notify_slot_acquired(s2, r2);
            let _ = m.eval_tokens_prefill_with_params(&mut p2.slots[s2], &seq24[..22], None, false, false);
            let l_step = m.forward_token(&mut p2.slots[s2], seq24[22], 22);
            let step_diff = l_cpu_step.iter().zip(l_step.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(step_diff < 5e-3, "muse {} decode step diff={}", expected_tag, step_diff);

            drop(m);
        }

        let _ = std::fs::remove_file(&path);
    }

    fn build_mini_dflash2_gguf(embd: usize, vocab: usize) -> Vec<u8> {
        build_mini_dflash2_gguf_ex(embd, vocab, false)
    }

    fn build_mini_dflash2_gguf_ex(embd: usize, vocab: usize, causal: bool) -> Vec<u8> {
        use crate::gguf::{GgufBuilder, GgufValue};
        let (n_layers, n_heads, n_kv, head_dim, ff) = (2usize, 4usize, 2usize, 64usize, 512usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let n_taps = 2usize;
        let in_dim = n_taps * embd;
        let group_size = 16usize;
        let kernel_size = 2usize;
        let conv_proj_rows = 2 * kernel_size * (embd / group_size);
        let rank = 16usize;
        let top_k = 4usize;

        let mut rng = 0x2468_ace1u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.05
        };
        let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = vec![1.0f32; embd];
        let ones_hd = vec![1.0f32; head_dim];
        let mut conv_base = vec![0.0f32; embd * kernel_size * 2];
        for side in 0..2 {
            for c in 0..embd {
                conv_base[(side * kernel_size) * embd + c] = 1.0;
                conv_base[(side * kernel_size + 1) * embd + c] = 0.05;
            }
        }
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "dflash")
            .kv_str("general.name", "mini-dflash2-test")
            .kv_u32("dflash.block_count", n_layers as u32)
            .kv_u32("dflash.embedding_length", embd as u32)
            .kv_u32("dflash.feed_forward_length", ff as u32)
            .kv_u32("dflash.attention.head_count", n_heads as u32)
            .kv_u32("dflash.attention.head_count_kv", n_kv as u32)
            .kv_u32("dflash.attention.key_length", head_dim as u32)
            .kv_f32("dflash.rope.freq_base", 500000.0)
            .kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("dflash.block_size", 8)
            .kv_u32("dflash.conv_kernel_size", kernel_size as u32)
            .kv_u32("dflash.conv_group_size", group_size as u32)
            .kv_u32("dflash.selector_rank", rank as u32)
            .kv_u32("dflash.selector_top_k", top_k as u32)
            .kv_u32("dflash.attention.sliding_window", 64)
            .kv_u32("dflash.attention.causal", if causal { 1 } else { 0 })
            .kv_arr("dflash.target_layers", vec![GgufValue::I32(1), GgufValue::I32(3)])
            .kv_u32("tokenizer.ggml.mask_token_id", 3)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .tensor_f32("fc.weight", vec![in_dim, embd], &rv(in_dim * embd))
            .tensor_f32("enc.output_norm.weight", vec![embd], &ones)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("selector_hidden.weight", vec![embd, rank], &rv(embd * rank))
            .tensor_f32("selector_predecessor.weight", vec![rank, vocab], &rv(rank * vocab))
            .tensor_f32("selector_successor.weight", vec![rank, vocab], &rv(rank * vocab));

        for l in 0..n_layers {
            let p = format!("blk.{}", l);
            b = b
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_conv_proj.weight", p), vec![embd, conv_proj_rows], &rv(embd * conv_proj_rows))
                .tensor_f32(&format!("{}.attn_conv_base", p), vec![embd, kernel_size, 2], &conv_base)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_output.weight", p), vec![q_dim, embd], &rv(q_dim * embd))
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_conv_proj.weight", p), vec![embd, conv_proj_rows], &rv(embd * conv_proj_rows))
                .tensor_f32(&format!("{}.ffn_conv_base", p), vec![embd, kernel_size, 2], &conv_base)
                .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &rv(ff * embd));
        }
        b.build()
    }

    #[test]
    fn mini_muse_dflash2_single_and_tp2_exact_greedy_parity() {
        use crate::gguf::{GgufBuilder, GgufValue};
        use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
        use crate::model::{LoadOptions, Model, SpecType};

        let probe = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        if probe.gpu.as_ref().and_then(|g| g.as_stream_device()).is_none() {
            return;
        }
        drop(probe);

        // Build target Muse-Glimmer with d=256 (multiple of 32 & Q4K col alignment 256)
        let (vocab, embd, n_heads, n_kv, head_dim, ff) = (128usize, 256usize, 4usize, 2usize, 64usize, 512usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let mut rng = 0x9988_7766u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.05
        };
        let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = vec![1.0f32; embd];
        let ones_hd = vec![1.0f32; head_dim];
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();
        let mut tb = GgufBuilder::new()
            .kv_str("general.architecture", "muse-glimmer")
            .kv_str("general.name", "mini-muse-df2-target")
            .kv_u32("muse-glimmer.embedding_length", embd as u32)
            .kv_u32("muse-glimmer.block_count", 4)
            .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
            .kv_u32("muse-glimmer.attention.head_count", n_heads as u32)
            .kv_u32("muse-glimmer.attention.head_count_kv", n_kv as u32)
            .kv_u32("muse-glimmer.attention.key_length", head_dim as u32)
            .kv_u32("muse-glimmer.rope.dimension_count", head_dim as u32)
            .kv_f32("muse-glimmer.rope.freq_base", 500000.0)
            .kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("muse-glimmer.logit_scale", 0.25)
            .kv_f32("muse-glimmer.final_logit_softcapping", 20.0)
            .kv_u32("muse-glimmer.attention.sliding_window", 32)
            .kv_arr("muse-glimmer.attention.sliding_window_pattern", vec![true, true, true, false].into_iter().map(GgufValue::Bool).collect())
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 2)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output_norm.weight", vec![embd], &ones);
        for l in 0..4usize {
            let p = format!("blk.{}", l);
            tb = tb
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_gate.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_output.weight", p), vec![q_dim, embd], &rv(q_dim * embd))
                .tensor_f32(&format!("{}.attn_post_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &rv(ff * embd))
                .tensor_f32(&format!("{}.ffn_post_norm.weight", p), vec![embd], &ones);
        }

        let t_path = std::env::temp_dir().join("ferrum_df2_target.gguf");
        let d_path = std::env::temp_dir().join("ferrum_df2_draft.gguf");
        std::fs::write(&t_path, tb.build()).unwrap();
        std::fs::write(&d_path, build_mini_dflash2_gguf(embd, vocab)).unwrap();

        let prompt: Vec<u32> = vec![5, 6, 7, 8, 9, 10, 11, 12];
        let mut greedy = crate::sampler::SamplingParams::default();
        greedy.temperature = 0.0;
        let mut sampler = crate::sampler::Sampler::new(1);

        for p_min in [0.0f32, 0.5f32] {
            for (mode_opt, expected_tag) in [(None, "single"), (Some(MultiGpuMode::Tp), "tp2")] {
                let eng = match mode_opt {
                    None => HybridEngine::init(BackendChoice::Auto, None, 2, None),
                    Some(mode) => HybridEngine::init_multi(
                        BackendChoice::Auto,
                        DeviceSpec::Pair(0, 0),
                        mode,
                        None,
                        2,
                        None,
                    ),
                };
                let mut opts = LoadOptions::default();
                opts.n_slots = 1;
                opts.n_ctx = 128;
                opts.unified_kv = true;
                opts.draft_model_path = Some(d_path.clone());
                opts.spec_type = SpecType::DraftDFlash;
                opts.spec_draft_n_max = 7;
                opts.spec_draft_p_min = p_min;

                let m = Model::load(&t_path, eng, opts, None).unwrap();
                assert_eq!(m.multi_gpu_mode_tag(), expected_tag);
                assert!(m.has_gpu_dflash(), "expected DFlash2 attached for mode={}", expected_tag);

                // Reference: non-speculative step-by-step greedy on the same model
                let mut p_ref = m.new_kv_pool();
                let (sr, rr, _) = p_ref.acquire_slot(&prompt).unwrap();
                m.notify_slot_acquired(sr, rr);
                let (first_ref, _, _) = m.eval_tokens_prefill_with_params(&mut p_ref.slots[sr], &prompt, None, false, false);
                let mut ref_gen = vec![first_ref.unwrap()];
                let mut cur = ref_gen[0];
                while ref_gen.len() < 16 {
                    let (nx, _) = m.eval_single_argmax(&mut p_ref.slots[sr], cur);
                    let tid = nx.unwrap();
                    ref_gen.push(tid);
                    cur = tid;
                }

                // Speculative DFlash2 tree generation must match EVERY SINGLE token identically!
                let mut p_df = m.new_kv_pool();
                let (sd, rd, _) = p_df.acquire_slot(&prompt).unwrap();
                m.notify_slot_acquired(sd, rd);
                let (first_df, _, _) = m.eval_tokens_prefill_with_params(&mut p_df.slots[sd], &prompt, None, false, false);
                assert_eq!(first_df, first_ref, "dflash2 {} p_min={} first token mismatch", expected_tag, p_min);
                let mut df_gen = vec![first_df.unwrap()];
                let mut cur_df = df_gen[0];
                let mut dp_total = 0usize;
                while df_gen.len() < 16 {
                    let (dp, _da, toks) = m
                        .gpu_dflash_step_with_sampler(&mut p_df.slots[sd], cur_df, 7, &mut sampler, &prompt, &greedy)
                        .unwrap();
                    dp_total += dp;
                    assert!(!toks.is_empty());
                    for &tid in &toks {
                        df_gen.push(tid);
                        cur_df = tid;
                        if df_gen.len() >= 16 {
                            break;
                        }
                    }
                }
                assert!(dp_total > 0, "dflash2 {} p_min={} proposed 0 drafts", expected_tag, p_min);
                assert_eq!(df_gen, ref_gen, "dflash2 {} p_min={} greedy output diverged from target!", expected_tag, p_min);
                drop(m);
            }
        }

        let _ = std::fs::remove_file(&t_path);
        let _ = std::fs::remove_file(&d_path);
    }

    #[test]
    fn mini_qwen4exp_dflash2_single_and_tp2_exact_greedy_parity() {
        use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
        use crate::model::{LoadOptions, Model, SpecType};

        let probe = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        if probe.gpu.as_ref().and_then(|g| g.as_stream_device()).is_none() {
            return;
        }
        drop(probe);

        let t_path = std::env::temp_dir().join("ferrum_q4_df2_target.gguf");
        let d_path = std::env::temp_dir().join("ferrum_q4_df2_draft.gguf");
        std::fs::write(&t_path, build_mini_qwen4_dual_gpu_gguf(64)).unwrap();
        std::fs::write(&d_path, build_mini_dflash2_gguf_ex(64, 1024, true)).unwrap();

        let prompt: Vec<u32> = (0..12).map(|i| ((i * 11 + 5) % 1024) as u32).collect();
        let mut greedy = crate::sampler::SamplingParams::default();
        greedy.temperature = 0.0;
        let mut sampler = crate::sampler::Sampler::new(1);

        for (mode_opt, expected_tag) in [(None, "single"), (Some(MultiGpuMode::Tp), "tp2")] {
            let eng = match mode_opt {
                None => HybridEngine::init(BackendChoice::Auto, None, 2, None),
                Some(mode) => HybridEngine::init_multi(
                    BackendChoice::Auto,
                    DeviceSpec::Pair(0, 0),
                    mode,
                    None,
                    2,
                    None,
                ),
            };
            let mut opts = LoadOptions::default();
            opts.n_slots = 1;
            opts.n_ctx = 128;
            opts.unified_kv = true;
            opts.draft_model_path = Some(d_path.clone());
            opts.spec_type = SpecType::DraftDFlash;
            opts.spec_draft_n_max = 7;
            opts.spec_draft_p_min = 0.0;

            let m = Model::load(&t_path, eng, opts, None).unwrap();
            assert_eq!(m.multi_gpu_mode_tag(), expected_tag);
            assert!(m.has_gpu_dflash(), "expected DFlash2 attached for qwen4exp mode={}", expected_tag);

            // Reference: non-speculative step-by-step greedy decode on the exact same model.
            let mut p_ref = m.new_kv_pool();
            let (sr, rr, _) = p_ref.acquire_slot(&prompt).unwrap();
            m.sync_gpu_slot_after_acquire(&p_ref.slots[sr], rr);
            let (first_ref, _, _) = m.eval_tokens_prefill_with_params(&mut p_ref.slots[sr], &prompt, None, false, false);
            let mut ref_gen = vec![first_ref.unwrap()];
            let mut cur = ref_gen[0];
            while ref_gen.len() < 16 {
                let (nx, _) = m.eval_single_argmax(&mut p_ref.slots[sr], cur);
                let tid = nx.unwrap();
                ref_gen.push(tid);
                cur = tid;
            }
            m.save_slot_checkpoint_gpu(&mut p_ref.slots[sr]);
            let ref_cp_at = |target_pos: usize| {
                let mut pr = m.new_kv_pool();
                let (s, r, _) = pr.acquire_slot(&prompt).unwrap();
                m.sync_gpu_slot_after_acquire(&pr.slots[s], r);
                let _ = m.eval_tokens_prefill_with_params(&mut pr.slots[s], &prompt, None, false, false);
                for &tk in &ref_gen[..target_pos - prompt.len()] {
                    let np = pr.slots[s].n_past;
                    let _ = m.forward_token(&mut pr.slots[s], tk, np);
                    pr.slots[s].tokens.push(tk);
                    pr.slots[s].n_past += 1;
                }
                m.save_slot_checkpoint_gpu(&mut pr.slots[s]);
                pr.slots[s].checkpoints.last().unwrap().clone()
            };

            // DFlash2 linear-chain speculative decode with hc_mean taps, causal=true & snap_ring DeltaNet rollback.
            let mut p_df = m.new_kv_pool();
            let (sd, rd, _) = p_df.acquire_slot(&prompt).unwrap();
            m.sync_gpu_slot_after_acquire(&p_df.slots[sd], rd);
            let (first_df, _, _) = m.eval_tokens_prefill_with_params(&mut p_df.slots[sd], &prompt, None, false, false);
            assert_eq!(first_df, first_ref, "qwen4exp dflash2 {} first token mismatch", expected_tag);
            let mut df_gen = vec![first_df.unwrap()];
            let mut cur_df = df_gen[0];
            let mut dp_total = 0usize;
            while df_gen.len() < 16 {
                let (dp, _da, toks) = m
                    .gpu_dflash_step_with_sampler(&mut p_df.slots[sd], cur_df, 7, &mut sampler, &prompt, &greedy)
                    .unwrap();
                dp_total += dp;
                assert!(!toks.is_empty());
                let prev_matched = df_gen == ref_gen[..df_gen.len()];
                for &tid in &toks {
                    df_gen.push(tid);
                    cur_df = tid;
                    if df_gen.len() >= 16 {
                        break;
                    }
                }
                // Check exact recurrent state parity (ssm, conv, ple_conv) right after the first rollback step
                // before any razor-thin random-fixture MoE router tie amplifies FP32 order-of-ops noise!
                if prev_matched && df_gen.len() == ref_gen.len().min(df_gen.len()) && df_gen.len() <= 8 {
                    let df_pos = p_df.slots[sd].n_past;
                    m.save_slot_checkpoint_gpu(&mut p_df.slots[sd]);
                    let cp_df = p_df.slots[sd].checkpoints.last().unwrap().clone();
                    let cp_ref = ref_cp_at(df_pos);
                    assert_eq!(cp_df.ple_token_hist, cp_ref.ple_token_hist, "qwen4exp dflash2 {} ple_token_hist mismatch", expected_tag);
                    for (li, (la, lb)) in cp_df.layers.iter().zip(&cp_ref.layers).enumerate() {
                        let ds = la.ssm_state.iter().zip(&lb.ssm_state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        let dc = la.conv_state.iter().zip(&lb.conv_state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        let dp_c = la.ple_conv_state.iter().zip(&lb.ple_conv_state).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        assert!(ds < 1e-5, "mode={} l={} ssm_state diff={:.3e}", expected_tag, li, ds);
                        assert!(dc < 1e-5, "mode={} l={} conv_state diff={:.3e}", expected_tag, li, dc);
                        assert!(dp_c < 1e-5, "mode={} l={} ple_conv_state diff={:.3e}", expected_tag, li, dp_c);
                    }
                    // Restore `p_df` back onto GPU slot after `ref_cp_at` used it.
                    m.sync_gpu_slot_after_acquire(&p_df.slots[sd], 0);
                    p_df.slots[sd].checkpoints = vec![cp_df];
                    p_df.slots[sd].restore_checkpoint(df_pos);
                    m.sync_gpu_slot_after_acquire(&p_df.slots[sd], df_pos);
                }
            }
            assert!(dp_total > 0, "qwen4exp dflash2 {} proposed 0 drafts", expected_tag);
            assert_eq!(df_gen, ref_gen, "qwen4exp dflash2 {} greedy output diverged!", expected_tag);
            drop(m);
        }

        let _ = std::fs::remove_file(&t_path);
        let _ = std::fs::remove_file(&d_path);
    }
}
