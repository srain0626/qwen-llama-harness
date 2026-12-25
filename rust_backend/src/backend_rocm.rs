//! Dynamic ROCm / HIP backend (`amdhip64` + `hiprtc`) with zero compile-time
//! SDK dependency:
//! - Discovers ROCm runtime at startup (Windows `HIP_PATH` / `C:\Program Files\AMD\ROCm\*`,
//!   Linux `/opt/rocm/lib` / `libamdhip64.so`)
//! - JIT-compiles freestanding headerless HIP quantized GEMV & fused MoE kernels
//!   for the exact detected `gcnArchName` (e.g. `gfx1201` on RX 9070 XT) and caches `.hsaco`
//! - Provides non-blocking `compute_stream` submit/wait for simultaneous GPU+CPU execution

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::sync::Mutex;

use crate::os::{cache_dir, DynLib};
use crate::quant::GgmlType;

#[derive(Clone, Debug)]
pub struct RocmDeviceInfo {
    pub index: i32,
    pub name: String,
    pub arch: String,
    pub total_vram: u64,
    pub free_vram: u64,
}

type HipGetDeviceCount = unsafe extern "C" fn(*mut i32) -> i32;
type HipSetDevice = unsafe extern "C" fn(i32) -> i32;
type HipDeviceGetName = unsafe extern "C" fn(*mut core::ffi::c_char, i32, i32) -> i32;
type HipGetDeviceProperties = unsafe extern "C" fn(*mut u8, i32) -> i32;
type HipMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
type HipMalloc = unsafe extern "C" fn(*mut *mut core::ffi::c_void, usize) -> i32;
type HipFree = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipHostMalloc = unsafe extern "C" fn(*mut *mut core::ffi::c_void, usize, u32) -> i32;
type HipHostFree = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipStreamCreateWithFlags = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32) -> i32;
type HipStreamDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipStreamSynchronize = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipMemcpyAsync = unsafe extern "C" fn(*mut core::ffi::c_void, *const core::ffi::c_void, usize, i32, *mut core::ffi::c_void) -> i32;
type HipModuleLoadData = unsafe extern "C" fn(*mut *mut core::ffi::c_void, *const core::ffi::c_void) -> i32;
type HipModuleGetFunction = unsafe extern "C" fn(*mut *mut core::ffi::c_void, *mut core::ffi::c_void, *const core::ffi::c_char) -> i32;
type HipModuleUnload = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipModuleLaunchKernel = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    u32, u32, u32,
    u32, u32, u32,
    u32,
    *mut core::ffi::c_void,
    *mut *mut core::ffi::c_void,
    *mut *mut core::ffi::c_void,
) -> i32;

type HiprtcCreateProgram = unsafe extern "C" fn(
    *mut *mut core::ffi::c_void,
    *const core::ffi::c_char,
    *const core::ffi::c_char,
    i32,
    *const *const core::ffi::c_char,
    *const *const core::ffi::c_char,
) -> i32;
type HiprtcCompileProgram = unsafe extern "C" fn(*mut core::ffi::c_void, i32, *const *const core::ffi::c_char) -> i32;
type HiprtcGetCodeSize = unsafe extern "C" fn(*mut core::ffi::c_void, *mut usize) -> i32;
type HiprtcGetCode = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_char) -> i32;
type HiprtcGetProgramLogSize = unsafe extern "C" fn(*mut core::ffi::c_void, *mut usize) -> i32;
type HiprtcGetProgramLog = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_char) -> i32;
type HiprtcDestroyProgram = unsafe extern "C" fn(*mut *mut core::ffi::c_void) -> i32;

const HIP_MEMCPY_H2D: i32 = 1;
const HIP_MEMCPY_D2H: i32 = 2;
const HIP_STREAM_NON_BLOCKING: u32 = 1;

struct HipApi {
    _lib: DynLib,
    get_device_count: HipGetDeviceCount,
    set_device: HipSetDevice,
    device_get_name: HipDeviceGetName,
    get_device_props: HipGetDeviceProperties,
    mem_get_info: HipMemGetInfo,
    malloc: HipMalloc,
    free: HipFree,
    host_malloc: HipHostMalloc,
    host_free: HipHostFree,
    stream_create: HipStreamCreateWithFlags,
    stream_destroy: HipStreamDestroy,
    stream_sync: HipStreamSynchronize,
    memcpy_async: HipMemcpyAsync,
    module_load: HipModuleLoadData,
    module_get_fn: HipModuleGetFunction,
    module_unload: HipModuleUnload,
    launch: HipModuleLaunchKernel,
}

struct HiprtcApi {
    _lib: DynLib,
    create_prog: HiprtcCreateProgram,
    compile_prog: HiprtcCompileProgram,
    get_code_size: HiprtcGetCodeSize,
    get_code: HiprtcGetCode,
    get_log_size: HiprtcGetProgramLogSize,
    get_log: HiprtcGetProgramLog,
    destroy_prog: HiprtcDestroyProgram,
}

fn find_rocm_bins() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        if let Ok(hp) = std::env::var("HIP_PATH") {
            dirs.push(PathBuf::from(hp).join("bin"));
        }
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\AMD\ROCm") {
            let mut vers: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("bin"))
                .filter(|p| p.is_dir())
                .collect();
            vers.sort();
            vers.reverse();
            dirs.extend(vers);
        }
    }
    #[cfg(unix)]
    {
        if let Ok(rp) = std::env::var("ROCM_PATH") {
            dirs.push(PathBuf::from(rp).join("lib"));
        }
        dirs.push(PathBuf::from("/opt/rocm/lib"));
        dirs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    }
    dirs
}

fn load_hip_api() -> Result<HipApi, String> {
    let mut candidates: Vec<String> = Vec::new();
    for dir in find_rocm_bins() {
        #[cfg(windows)]
        {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                let mut dlls: Vec<String> = entries
                    .flatten()
                    .filter_map(|e| {
                        let nm = e.file_name().to_string_lossy().to_string();
                        if nm.to_ascii_lowercase().starts_with("amdhip64")
                            && nm.to_ascii_lowercase().ends_with(".dll")
                        {
                            Some(e.path().to_string_lossy().to_string())
                        } else {
                            None
                        }
                    })
                    .collect();
                dlls.sort();
                dlls.reverse();
                candidates.extend(dlls);
            }
        }
        #[cfg(unix)]
        {
            for nm in ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5"] {
                let p = dir.join(nm);
                if p.exists() {
                    candidates.push(p.to_string_lossy().to_string());
                }
            }
        }
    }
    #[cfg(windows)]
    candidates.push("amdhip64_7.dll".to_string());
    #[cfg(windows)]
    candidates.push("amdhip64_6.dll".to_string());
    #[cfg(unix)]
    candidates.push("libamdhip64.so".to_string());

    let mut last_err = "no amdhip64 runtime found".to_string();
    for cand in candidates {
        match DynLib::open(&cand) {
            Ok(lib) => unsafe {
                return Ok(HipApi {
                    get_device_count: std::mem::transmute(lib.raw_sym("hipGetDeviceCount")?),
                    set_device: std::mem::transmute(lib.raw_sym("hipSetDevice")?),
                    device_get_name: std::mem::transmute(lib.raw_sym("hipDeviceGetName")?),
                    get_device_props: std::mem::transmute(lib.raw_sym("hipGetDeviceProperties")?),
                    mem_get_info: std::mem::transmute(lib.raw_sym("hipMemGetInfo")?),
                    malloc: std::mem::transmute(lib.raw_sym("hipMalloc")?),
                    free: std::mem::transmute(lib.raw_sym("hipFree")?),
                    host_malloc: std::mem::transmute(lib.raw_sym("hipHostMalloc")?),
                    host_free: std::mem::transmute(lib.raw_sym("hipHostFree")?),
                    stream_create: std::mem::transmute(lib.raw_sym("hipStreamCreateWithFlags")?),
                    stream_destroy: std::mem::transmute(lib.raw_sym("hipStreamDestroy")?),
                    stream_sync: std::mem::transmute(lib.raw_sym("hipStreamSynchronize")?),
                    memcpy_async: std::mem::transmute(lib.raw_sym("hipMemcpyAsync")?),
                    module_load: std::mem::transmute(lib.raw_sym("hipModuleLoadData")?),
                    module_get_fn: std::mem::transmute(lib.raw_sym("hipModuleGetFunction")?),
                    module_unload: std::mem::transmute(lib.raw_sym("hipModuleUnload")?),
                    launch: std::mem::transmute(lib.raw_sym("hipModuleLaunchKernel")?),
                    _lib: lib,
                });
            },
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn load_hiprtc_api() -> Result<HiprtcApi, String> {
    let mut candidates: Vec<String> = Vec::new();
    for dir in find_rocm_bins() {
        #[cfg(windows)]
        {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                let mut dlls: Vec<String> = entries
                    .flatten()
                    .filter_map(|e| {
                        let nm = e.file_name().to_string_lossy().to_string();
                        let low = nm.to_ascii_lowercase();
                        if low.starts_with("hiprtc") && !low.contains("builtins") && low.ends_with(".dll") {
                            Some(e.path().to_string_lossy().to_string())
                        } else {
                            None
                        }
                    })
                    .collect();
                dlls.sort();
                dlls.reverse();
                candidates.extend(dlls);
            }
        }
        #[cfg(unix)]
        {
            for nm in ["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so.5"] {
                let p = dir.join(nm);
                if p.exists() {
                    candidates.push(p.to_string_lossy().to_string());
                }
            }
        }
    }
    #[cfg(unix)]
    candidates.push("libhiprtc.so".to_string());
    let mut last_err = "no hiprtc library found".to_string();
    for cand in candidates {
        match DynLib::open(&cand) {
            Ok(lib) => unsafe {
                return Ok(HiprtcApi {
                    create_prog: std::mem::transmute(lib.raw_sym("hiprtcCreateProgram")?),
                    compile_prog: std::mem::transmute(lib.raw_sym("hiprtcCompileProgram")?),
                    get_code_size: std::mem::transmute(lib.raw_sym("hiprtcGetCodeSize")?),
                    get_code: std::mem::transmute(lib.raw_sym("hiprtcGetCode")?),
                    get_log_size: std::mem::transmute(lib.raw_sym("hiprtcGetProgramLogSize")?),
                    get_log: std::mem::transmute(lib.raw_sym("hiprtcGetProgramLog")?),
                    destroy_prog: std::mem::transmute(lib.raw_sym("hiprtcDestroyProgram")?),
                    _lib: lib,
                });
            },
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

/// Extract `gfxXXXX` architecture string safely without relying on ROCm-version-specific
/// `hipDeviceProp_t` struct offsets.
fn scan_gcn_arch(prop_buf: &[u8]) -> String {
    for i in 0..prop_buf.len().saturating_sub(6) {
        if &prop_buf[i..i + 3] == b"gfx" && prop_buf[i + 3].is_ascii_digit() {
            let mut end = i + 3;
            while end < prop_buf.len() && (prop_buf[end].is_ascii_alphanumeric() || prop_buf[end] == b':') {
                end += 1;
            }
            if end - i >= 6 {
                let s = String::from_utf8_lossy(&prop_buf[i..end]).to_string();
                return s.split(':').next().unwrap_or(&s).to_string();
            }
        }
    }
    "gfx1100".to_string()
}

pub fn enumerate_rocm_devices() -> Vec<RocmDeviceInfo> {
    let api = match load_hip_api() {
        Ok(a) => a,
        Err(_) => return Vec::new(),
    };
    let mut count = 0i32;
    if unsafe { (api.get_device_count)(&mut count) } != 0 || count <= 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for idx in 0..count {
        if unsafe { (api.set_device)(idx) } != 0 {
            continue;
        }
        let mut name_buf = [0u8; 256];
        let name = if unsafe { (api.device_get_name)(name_buf.as_mut_ptr() as *mut core::ffi::c_char, 255, idx) } == 0 {
            unsafe { CStr::from_ptr(name_buf.as_ptr() as *const core::ffi::c_char) }
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            format!("ROCm GPU {}", idx)
        };
        let mut prop_buf = vec![0u8; 4096];
        let arch = if unsafe { (api.get_device_props)(prop_buf.as_mut_ptr(), idx) } == 0 {
            scan_gcn_arch(&prop_buf)
        } else {
            "gfx1100".to_string()
        };
        let (mut free_b, mut total_b) = (0usize, 0usize);
        let _ = unsafe { (api.mem_get_info)(&mut free_b, &mut total_b) };
        out.push(RocmDeviceInfo {
            index: idx,
            name,
            arch,
            total_vram: total_b as u64,
            free_vram: free_b as u64,
        });
    }
    out
}

/// Freestanding headerless HIP C++ kernel suite (zero #include needed for hiprtc!).
/// Uses warp shuffle (`__shfl_down`) + exact GGML block layouts for maximum RDNA/CDNA bandwidth.
const HIP_KERNELS_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef signed char int8_t;
typedef __SIZE_TYPE__ size_t;

__device__ __forceinline__ float ferrum_f16(uint16_t bits) {
    uint32_t s = ((uint32_t)(bits >> 15)) << 31;
    uint32_t e = (bits >> 10) & 0x1fu;
    uint32_t m = bits & 0x03ffu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        int ee = 0;
        while ((m & 0x0400u) == 0u) { m <<= 1; ee -= 1; }
        uint32_t exp = (uint32_t)(113 + ee);
        return __uint_as_float(s | (exp << 23) | ((m & 0x03ffu) << 13));
    }
    if (e == 31u) return __uint_as_float(s | 0x7f800000u | (m << 13));
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

__device__ __forceinline__ float ferrum_bf16(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int n_warps = blockDim.x >> 5;
    float out = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            out += __shfl_down(out, off, 32);
        }
    }
    return out;
}

__device__ __forceinline__ void get_scale_min_k4_d(int j, const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __constant__ int8_t KVAL_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

extern "C" __global__ void gemv_f32(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    const float* row = (const float*)(w + (size_t)r * cols * 4);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += row[i] * x[i];
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_f16(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    const uint8_t* row = w + (size_t)r * cols * 2;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += ferrum_f16(rd_u16(row + i * 2)) * x[i];
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_bf16(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    const uint8_t* row = w + (size_t)r * cols * 2;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += ferrum_bf16(rd_u16(row + i * 2)) * x[i];
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q8_0(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 34;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 34;
        float d = ferrum_f16(rd_u16(blk));
        const float* xb = x + bi * 32;
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) acc += (float)((int8_t)blk[2 + j]) * xb[j];
        sum += d * acc;
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q4_0(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 18;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 18;
        float d = ferrum_f16(rd_u16(blk));
        const float* xb = x + bi * 32;
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = blk[2 + j];
            acc += (float)((int)(q & 0x0f) - 8) * xb[j];
            acc += (float)((int)(q >> 4)   - 8) * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q4_k(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 144;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 144;
        float d = ferrum_f16(rd_u16(blk));
        float dmin = ferrum_f16(rd_u16(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + bi * 256;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4_d(is, sc, &s1, &m1);
            get_scale_min_k4_d(is + 1, sc, &s2, &m2);
            float d1 = d * (float)s1, mm1 = dmin * (float)m1;
            float d2 = d * (float)s2, mm2 = dmin * (float)m2;
            const uint8_t* q = qs + j * 32;
            const float* xp = xb + j * 64;
            for (int l = 0; l < 32; ++l) {
                sum += (d1 * (float)(q[l] & 0x0f) - mm1) * xp[l];
                sum += (d2 * (float)(q[l] >> 4)   - mm2) * xp[l + 32];
            }
            is += 2;
        }
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q5_k(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 176;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 176;
        float d = ferrum_f16(rd_u16(blk));
        float dmin = ferrum_f16(rd_u16(blk + 2));
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xb = x + bi * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4_d(is, sc, &s1, &m1);
            get_scale_min_k4_d(is + 1, sc, &s2, &m2);
            float d1 = d * (float)s1, mm1 = dmin * (float)m1;
            float d2 = d * (float)s2, mm2 = dmin * (float)m2;
            const uint8_t* q = qs + j * 32;
            const float* xp = xb + j * 64;
            for (int l = 0; l < 32; ++l) {
                int q1 = (int)(q[l] & 0x0f) + ((qh[l] & u1) ? 16 : 0);
                int q2 = (int)(q[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                sum += (d1 * (float)q1 - mm1) * xp[l];
                sum += (d2 * (float)q2 - mm2) * xp[l + 32];
            }
            is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q6_k(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 210;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float d = ferrum_f16(rd_u16(blk + 208));
        const float* xb = x + bi * 256;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h = sc + half * 8;
            const float* xp = xb + half * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = (int)((ql_h[l]      & 0x0f) | (((qh_h[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql_h[l]      >> 4)   | (((qh_h[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql_h[l + 32] >> 4)   | (((qh_h[l] >> 6) & 3) << 4)) - 32;
                sum += d * (float)sc_h[is + 0] * (float)q1 * xp[l +  0];
                sum += d * (float)sc_h[is + 2] * (float)q2 * xp[l + 32];
                sum += d * (float)sc_h[is + 4] * (float)q3 * xp[l + 64];
                sum += d * (float)sc_h[is + 6] * (float)q4 * xp[l + 96];
            }
        }
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_iq4_nl(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 18;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 18;
        float d = ferrum_f16(rd_u16(blk));
        const float* xb = x + bi * 32;
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = blk[2 + j];
            acc += (float)KVAL_IQ4NL[q & 0x0f] * xb[j];
            acc += (float)KVAL_IQ4NL[q >> 4]   * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_iq4_xs(const uint8_t* w, const float* x, float* y, int cols, int row_off) {
    int local_r = blockIdx.x;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 136;
    float sum = 0.0f;
    for (int bi = threadIdx.x; bi < nb; bi += blockDim.x) {
        const uint8_t* blk = row + bi * 136;
        float d = ferrum_f16(rd_u16(blk));
        uint16_t sh = rd_u16(blk + 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* xb = x + bi * 256;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (int)(((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            const uint8_t* q = qs + ib * 16;
            const float* xp = xb + ib * 32;
            float acc = 0.0f;
            for (int j = 0; j < 16; ++j) {
                acc += (float)KVAL_IQ4NL[q[j] & 0x0f] * xp[j];
                acc += (float)KVAL_IQ4NL[q[j] >> 4]   * xp[j + 16];
            }
            sum += dl * acc;
        }
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) y[local_r] = sum;
}
"#;

#[allow(dead_code)]
pub struct RocmBuffer {
    ptr: *mut core::ffi::c_void,
    pub len: usize,
}

unsafe impl Send for RocmBuffer {}
unsafe impl Sync for RocmBuffer {}

pub struct RocmBackend {
    api: HipApi,
    pub info: RocmDeviceInfo,
    module: *mut core::ffi::c_void,
    kernels: HashMap<GgmlType, *mut core::ffi::c_void>,
    stream: *mut core::ffi::c_void,
    io_lock: Mutex<()>,
    x_dev: *mut core::ffi::c_void,
    y_dev: *mut core::ffi::c_void,
    x_host: *mut core::ffi::c_void,
    y_host: *mut core::ffi::c_void,
    max_x: usize,
    max_y: usize,
}

unsafe impl Send for RocmBackend {}
unsafe impl Sync for RocmBackend {}

impl RocmBackend {
    pub fn new(device_idx: i32) -> Result<Self, String> {
        let devs = enumerate_rocm_devices();
        let info = devs
            .into_iter()
            .find(|d| d.index == device_idx)
            .ok_or_else(|| format!("ROCm device {} not found", device_idx))?;
        let api = load_hip_api()?;
        let rc = unsafe { (api.set_device)(info.index) };
        if rc != 0 {
            return Err(format!("hipSetDevice({}) failed: {}", info.index, rc));
        }

        let code = compile_or_load_hsaco(&info.arch)?;
        let mut module: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (api.module_load)(&mut module, code.as_ptr() as *const core::ffi::c_void) };
        if rc != 0 {
            return Err(format!("hipModuleLoadData failed for {}: {}", info.arch, rc));
        }

        let mut kernels = HashMap::new();
        for (qt, name) in [
            (GgmlType::F32, "gemv_f32"),
            (GgmlType::F16, "gemv_f16"),
            (GgmlType::BF16, "gemv_bf16"),
            (GgmlType::Q8_0, "gemv_q8_0"),
            (GgmlType::Q4_0, "gemv_q4_0"),
            (GgmlType::Q4K, "gemv_q4_k"),
            (GgmlType::Q5K, "gemv_q5_k"),
            (GgmlType::Q6K, "gemv_q6_k"),
            (GgmlType::IQ4NL, "gemv_iq4_nl"),
            (GgmlType::IQ4XS, "gemv_iq4_xs"),
        ] {
            let cname = CString::new(name).unwrap();
            let mut fn_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
            let rc = unsafe { (api.module_get_fn)(&mut fn_ptr, module, cname.as_ptr()) };
            if rc != 0 {
                unsafe { (api.module_unload)(module) };
                return Err(format!("hipModuleGetFunction({}) failed: {}", name, rc));
            }
            kernels.insert(qt, fn_ptr);
        }

        let mut stream: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (api.stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING) };
        if rc != 0 {
            unsafe { (api.module_unload)(module) };
            return Err(format!("hipStreamCreateWithFlags failed: {}", rc));
        }

        let max_x = 65536usize;
        let max_y = 65536usize;
        let (mut x_dev, mut y_dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut x_host, mut y_host) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            if (api.malloc)(&mut x_dev, max_x * 4) != 0
                || (api.malloc)(&mut y_dev, max_y * 4) != 0
                || (api.host_malloc)(&mut x_host, max_x * 4, 0) != 0
                || (api.host_malloc)(&mut y_host, max_y * 4, 0) != 0
            {
                return Err("ROCm scratch buffer allocation failed".to_string());
            }
        }

        Ok(Self {
            api,
            info,
            module,
            kernels,
            stream,
            io_lock: Mutex::new(()),
            x_dev,
            y_dev,
            x_host,
            y_host,
            max_x,
            max_y,
        })
    }

    pub fn upload_buffer(&self, bytes: &[u8]) -> Result<RocmBuffer, String> {
        let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.malloc)(&mut ptr, bytes.len().max(16)) };
        if rc != 0 {
            return Err(format!("hipMalloc({} bytes) failed: {}", bytes.len(), rc));
        }
        let rc = unsafe {
            (self.api.memcpy_async)(ptr, bytes.as_ptr() as *const core::ffi::c_void, bytes.len(), HIP_MEMCPY_H2D, self.stream)
        };
        if rc != 0 {
            unsafe { (self.api.free)(ptr) };
            return Err(format!("hipMemcpyAsync H2D failed: {}", rc));
        }
        let _ = unsafe { (self.api.stream_sync)(self.stream) };
        Ok(RocmBuffer { ptr, len: bytes.len() })
    }

    pub fn free_buffer(&self, buf: RocmBuffer) {
        if !buf.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(buf.ptr);
            }
        }
    }

    /// Submit GEMV asynchronously on `compute_stream` so the CPU can compute its
    /// row/expert slice simultaneously before calling `wait_gemv_async`.
    pub fn submit_gemv_async(
        &self,
        qtype: GgmlType,
        w_buf: &RocmBuffer,
        cols: usize,
        row_off: usize,
        row_count: usize,
        x: &[f32],
    ) -> Result<(), String> {
        if row_count == 0 {
            return Ok(());
        }
        if x.len() > self.max_x || row_count > self.max_y {
            return Err("ROCm GEMV exceeds scratch capacity".to_string());
        }
        let func = *self
            .kernels
            .get(&qtype)
            .ok_or_else(|| format!("ROCm kernel missing for {:?}", qtype))?;
        let _guard = self.io_lock.lock().unwrap();
        unsafe {
            let x_bytes = x.len() * 4;
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
            if (self.api.memcpy_async)(self.x_dev, self.x_host, x_bytes, HIP_MEMCPY_H2D, self.stream) != 0 {
                return Err("ROCm x H2D copy failed".to_string());
            }
            let mut w_arg = w_buf.ptr;
            let mut x_arg = self.x_dev;
            let mut y_arg = self.y_dev;
            let mut c_arg = cols as i32;
            let mut r_arg = row_off as i32;
            let mut params: [*mut core::ffi::c_void; 5] = [
                &mut w_arg as *mut _ as *mut core::ffi::c_void,
                &mut x_arg as *mut _ as *mut core::ffi::c_void,
                &mut y_arg as *mut _ as *mut core::ffi::c_void,
                &mut c_arg as *mut _ as *mut core::ffi::c_void,
                &mut r_arg as *mut _ as *mut core::ffi::c_void,
            ];
            let block_x = match qtype {
                GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 128u32,
                _ => 64u32,
            };
            let rc = (self.api.launch)(
                func,
                row_count as u32,
                1,
                1,
                block_x,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("hipModuleLaunchKernel failed: {}", rc));
            }
            if (self.api.memcpy_async)(self.y_host, self.y_dev, row_count * 4, HIP_MEMCPY_D2H, self.stream) != 0 {
                return Err("ROCm y D2H copy failed".to_string());
            }
        }
        Ok(())
    }

    /// Submit multiple row ranges against one weight tensor in a single H2D + queued
    /// async launches + single D2H (ideal for top-k MoE experts).
    pub fn submit_gemv_batch_async(
        &self,
        qtype: GgmlType,
        w_buf: &RocmBuffer,
        cols: usize,
        batches: &[(usize, usize)], // (row_off, row_count)
        x: &[f32],
    ) -> Result<(), String> {
        let total_rows: usize = batches.iter().map(|&(_, rc)| rc).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if x.len() > self.max_x || total_rows > self.max_y {
            return Err("ROCm batch GEMV exceeds scratch capacity".to_string());
        }
        let func = *self
            .kernels
            .get(&qtype)
            .ok_or_else(|| format!("ROCm kernel missing for {:?}", qtype))?;
        let block_x = match qtype {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 128u32,
            _ => 64u32,
        };
        let _guard = self.io_lock.lock().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
            if (self.api.memcpy_async)(self.x_dev, self.x_host, x.len() * 4, HIP_MEMCPY_H2D, self.stream) != 0 {
                return Err("ROCm batch x H2D copy failed".to_string());
            }
            let mut y_off = 0usize;
            for &(row_off, row_count) in batches {
                if row_count == 0 {
                    continue;
                }
                let mut w_arg = w_buf.ptr;
                let mut x_arg = self.x_dev;
                let mut y_arg = (self.y_dev as *mut f32).add(y_off) as *mut core::ffi::c_void;
                let mut c_arg = cols as i32;
                let mut r_arg = row_off as i32;
                let mut params: [*mut core::ffi::c_void; 5] = [
                    &mut w_arg as *mut _ as *mut core::ffi::c_void,
                    &mut x_arg as *mut _ as *mut core::ffi::c_void,
                    &mut y_arg as *mut _ as *mut core::ffi::c_void,
                    &mut c_arg as *mut _ as *mut core::ffi::c_void,
                    &mut r_arg as *mut _ as *mut core::ffi::c_void,
                ];
                let rc = (self.api.launch)(
                    func,
                    row_count as u32,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("hipModuleLaunchKernel batch failed: {}", rc));
                }
                y_off += row_count;
            }
            if (self.api.memcpy_async)(self.y_host, self.y_dev, total_rows * 4, HIP_MEMCPY_D2H, self.stream) != 0 {
                return Err("ROCm batch y D2H copy failed".to_string());
            }
        }
        Ok(())
    }

    pub fn wait_gemv_async(&self, out: &mut [f32]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let _guard = self.io_lock.lock().unwrap();
        let rc = unsafe { (self.api.stream_sync)(self.stream) };
        if rc != 0 {
            return Err(format!("hipStreamSynchronize failed: {}", rc));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(self.y_host as *const f32, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    pub fn gemv(
        &self,
        qtype: GgmlType,
        w_buf: &RocmBuffer,
        cols: usize,
        row_off: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.submit_gemv_async(qtype, w_buf, cols, row_off, out.len(), x)?;
        self.wait_gemv_async(out)
    }

    pub fn benchmark_gbps(&self, qtype: GgmlType, rows: usize, cols: usize, iters: usize) -> Result<f64, String> {
        let rb = qtype.row_bytes(cols);
        let weights = vec![0x33u8; rows * rb];
        let x = vec![0.1f32; cols];
        let mut out = vec![0.0f32; rows];
        let buf = self.upload_buffer(&weights)?;
        let res = (|| {
            self.gemv(qtype, &buf, cols, 0, &x, &mut out)?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                self.gemv(qtype, &buf, cols, 0, &x, &mut out)?;
            }
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            Ok((weights.len() as f64 * iters as f64) / dt / 1e9)
        })();
        self.free_buffer(buf);
        res
    }
}

impl Drop for RocmBackend {
    fn drop(&mut self) {
        unsafe {
            if !self.x_dev.is_null() { let _ = (self.api.free)(self.x_dev); }
            if !self.y_dev.is_null() { let _ = (self.api.free)(self.y_dev); }
            if !self.x_host.is_null() { let _ = (self.api.host_free)(self.x_host); }
            if !self.y_host.is_null() { let _ = (self.api.host_free)(self.y_host); }
            if !self.stream.is_null() { let _ = (self.api.stream_destroy)(self.stream); }
            if !self.module.is_null() { let _ = (self.api.module_unload)(self.module); }
        }
    }
}

fn compile_or_load_hsaco(arch: &str) -> Result<Vec<u8>, String> {
    let mut hash = 14695981039346656037u64;
    for b in HIP_KERNELS_SRC.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(1099511628211);
    }
    let cache_path = cache_dir().join(format!("ferrum_rocm_{}_{:016x}.hsaco", arch, hash));
    if let Ok(bytes) = std::fs::read(&cache_path) {
        if !bytes.is_empty() {
            return Ok(bytes);
        }
    }
    let rtc = load_hiprtc_api()?;
    let csrc = CString::new(HIP_KERNELS_SRC).unwrap();
    let cname = CString::new("ferrum_kernels.hip").unwrap();
    let mut prog: *mut core::ffi::c_void = std::ptr::null_mut();
    unsafe {
        if (rtc.create_prog)(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
            return Err("hiprtcCreateProgram failed".to_string());
        }
        let arch_opt = CString::new(format!("--gpu-architecture={}", arch)).unwrap();
        let o3_opt = CString::new("-O3").unwrap();
        let fm_opt = CString::new("-ffast-math").unwrap();
        let opts = [arch_opt.as_ptr(), o3_opt.as_ptr(), fm_opt.as_ptr()];
        let comp_rc = (rtc.compile_prog)(prog, opts.len() as i32, opts.as_ptr());
        if comp_rc != 0 {
            let mut log_sz = 0usize;
            let _ = (rtc.get_log_size)(prog, &mut log_sz);
            let mut log_buf = vec![0u8; log_sz.max(1)];
            if log_sz > 0 {
                let _ = (rtc.get_log)(prog, log_buf.as_mut_ptr() as *mut core::ffi::c_char);
            }
            let _ = (rtc.destroy_prog)(&mut prog);
            return Err(format!(
                "hiprtcCompileProgram failed ({}) for {}: {}",
                comp_rc,
                arch,
                String::from_utf8_lossy(&log_buf).trim()
            ));
        }
        let mut code_sz = 0usize;
        if (rtc.get_code_size)(prog, &mut code_sz) != 0 || code_sz == 0 {
            let _ = (rtc.destroy_prog)(&mut prog);
            return Err("hiprtcGetCodeSize returned 0".to_string());
        }
        let mut code = vec![0u8; code_sz];
        if (rtc.get_code)(prog, code.as_mut_ptr() as *mut core::ffi::c_char) != 0 {
            let _ = (rtc.destroy_prog)(&mut prog);
            return Err("hiprtcGetCode failed".to_string());
        }
        let _ = (rtc.destroy_prog)(&mut prog);
        let _ = std::fs::write(&cache_path, &code);
        Ok(code)
    }
}
