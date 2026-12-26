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
use crate::gpu_stream::{StreamGpuDevice, StreamWeightBuf};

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
type HipHostGetDevicePointer = unsafe extern "C" fn(*mut *mut core::ffi::c_void, *mut core::ffi::c_void, u32) -> i32;
type HipHostFree = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipStreamCreateWithFlags = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32) -> i32;
type HipStreamDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipStreamSynchronize = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipMemcpyAsync = unsafe extern "C" fn(*mut core::ffi::c_void, *const core::ffi::c_void, usize, i32, *mut core::ffi::c_void) -> i32;
type HipMemsetAsync = unsafe extern "C" fn(*mut core::ffi::c_void, i32, usize, *mut core::ffi::c_void) -> i32;
type HipEventCreate = unsafe extern "C" fn(*mut *mut core::ffi::c_void) -> i32;
type HipEventCreateWithFlags = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32) -> i32;
type HipEventRecord = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void) -> i32;
type HipEventSynchronize = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipEventElapsedTime = unsafe extern "C" fn(*mut f32, *mut core::ffi::c_void, *mut core::ffi::c_void) -> i32;
type HipEventDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type HipStreamWaitEvent = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void, u32) -> i32;
type HipDeviceCanAccessPeer = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type HipDeviceEnablePeerAccess = unsafe extern "C" fn(i32, u32) -> i32;
type HipMemcpyPeerAsync = unsafe extern "C" fn(
    *mut core::ffi::c_void, i32,
    *const core::ffi::c_void, i32,
    usize, *mut core::ffi::c_void,
) -> i32;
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
const HIP_MEMCPY_D2D: i32 = 3;
const HIP_STREAM_NON_BLOCKING: u32 = 1;
const HIP_HOST_MALLOC_PORTABLE: u32 = 0x01;
const HIP_HOST_MALLOC_MAPPED: u32 = 0x02;
const HIP_EVENT_DISABLE_TIMING: u32 = 0x02;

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
    host_get_dev_ptr: Option<HipHostGetDevicePointer>,
    host_free: HipHostFree,
    stream_create: HipStreamCreateWithFlags,
    stream_destroy: HipStreamDestroy,
    stream_sync: HipStreamSynchronize,
    memcpy_async: HipMemcpyAsync,
    memset_async: Option<HipMemsetAsync>,
    event_create: Option<HipEventCreate>,
    event_create_flags: Option<HipEventCreateWithFlags>,
    event_record: Option<HipEventRecord>,
    event_sync: Option<HipEventSynchronize>,
    event_elapsed: Option<HipEventElapsedTime>,
    event_destroy: Option<HipEventDestroy>,
    stream_wait_event: Option<HipStreamWaitEvent>,
    can_access_peer: Option<HipDeviceCanAccessPeer>,
    enable_peer_access: Option<HipDeviceEnablePeerAccess>,
    memcpy_peer_async: Option<HipMemcpyPeerAsync>,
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
                    host_get_dev_ptr: lib.raw_sym("hipHostGetDevicePointer").ok().map(|p| std::mem::transmute(p)),
                    host_free: std::mem::transmute(lib.raw_sym("hipHostFree")?),
                    stream_create: std::mem::transmute(lib.raw_sym("hipStreamCreateWithFlags")?),
                    stream_destroy: std::mem::transmute(lib.raw_sym("hipStreamDestroy")?),
                    stream_sync: std::mem::transmute(lib.raw_sym("hipStreamSynchronize")?),
                    memcpy_async: std::mem::transmute(lib.raw_sym("hipMemcpyAsync")?),
                    memset_async: lib.raw_sym("hipMemsetAsync").ok().map(|p| std::mem::transmute(p)),
                    event_create: lib.raw_sym("hipEventCreate").ok().map(|p| std::mem::transmute(p)),
                    event_create_flags: lib.raw_sym("hipEventCreateWithFlags").ok().map(|p| std::mem::transmute(p)),
                    event_record: lib.raw_sym("hipEventRecord").ok().map(|p| std::mem::transmute(p)),
                    event_sync: lib.raw_sym("hipEventSynchronize").ok().map(|p| std::mem::transmute(p)),
                    event_elapsed: lib.raw_sym("hipEventElapsedTime").ok().map(|p| std::mem::transmute(p)),
                    event_destroy: lib.raw_sym("hipEventDestroy").ok().map(|p| std::mem::transmute(p)),
                    stream_wait_event: lib.raw_sym("hipStreamWaitEvent").ok().map(|p| std::mem::transmute(p)),
                    can_access_peer: lib.raw_sym("hipDeviceCanAccessPeer").ok().map(|p| std::mem::transmute(p)),
                    enable_peer_access: lib.raw_sym("hipDeviceEnablePeerAccess").ok().map(|p| std::mem::transmute(p)),
                    memcpy_peer_async: lib.raw_sym("hipMemcpyPeerAsync").ok().map(|p| std::mem::transmute(p)),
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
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

extern "C" __global__ void gemv_f32(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    const float* row = (const float*)(w + (size_t)r * cols * 4);
    float sum = 0.0f;
    for (int i = lane; i < cols; i += 32) sum += row[i] * x[i];
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_f16(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    const uint8_t* row = w + (size_t)r * cols * 2;
    float sum = 0.0f;
    for (int i = lane; i < cols; i += 32) sum += ferrum_f16(rd_u16(row + i * 2)) * x[i];
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_bf16(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    const uint8_t* row = w + (size_t)r * cols * 2;
    float sum = 0.0f;
    for (int i = lane; i < cols; i += 32) sum += ferrum_bf16(rd_u16(row + i * 2)) * x[i];
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q8_0(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 34;
    int sub = lane & 3;
    int j0 = sub * 8;
    float sum = 0.0f;
    for (int bi = (lane >> 2); bi < nb; bi += 8) {
        const uint8_t* blk = row + bi * 34;
        float d = ferrum_f16(rd_u16(blk));
        const float* xb = x + bi * 32 + j0;
        const int8_t* qb = (const int8_t*)(blk + 2 + j0);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc += (float)qb[j] * xb[j];
        sum += d * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q4_0(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 18;
    int sub = lane & 3;
    int j0 = sub * 4;
    float sum = 0.0f;
    for (int bi = (lane >> 2); bi < nb; bi += 8) {
        const uint8_t* blk = row + bi * 18;
        float d = ferrum_f16(rd_u16(blk));
        const float* xb = x + bi * 32;
        float acc = 0.0f;
        #pragma unroll
        for (int j = j0; j < j0 + 4; ++j) {
            uint8_t q = blk[2 + j];
            acc += (float)((int)(q & 0x0f) - 8) * xb[j];
            acc += (float)((int)(q >> 4)   - 8) * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q4_1(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 20;
    int sub = lane & 3;
    int j0 = sub * 4;
    float sum = 0.0f;
    for (int bi = (lane >> 2); bi < nb; bi += 8) {
        const uint8_t* blk = row + bi * 20;
        float d = ferrum_f16(rd_u16(blk));
        float m = ferrum_f16(rd_u16(blk + 2));
        const float* xb = x + bi * 32;
        float acc = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int j = j0; j < j0 + 4; ++j) {
            uint8_t q = blk[4 + j];
            acc += (float)(q & 0x0f) * xb[j] + (float)(q >> 4) * xb[j + 16];
            xsum += xb[j] + xb[j + 16];
        }
        sum += d * acc + m * xsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q4_k(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 144;
    int sub = lane & 15;
    int j = sub >> 2;
    int l0 = (sub & 3) * 8;
    int is = j * 2;
    float sum = 0.0f;
    for (int bi = (lane >> 4); bi < nb; bi += 2) {
        const uint8_t* blk = row + bi * 144;
        float d = ferrum_f16(rd_u16(blk));
        float dmin = ferrum_f16(rd_u16(blk + 2));
        const uint8_t* sc = blk + 4;
        uint8_t s1, m1, s2, m2;
        get_scale_min_k4_d(is, sc, &s1, &m1);
        get_scale_min_k4_d(is + 1, sc, &s2, &m2);
        float d1 = d * (float)s1, mm1 = dmin * (float)m1;
        float d2 = d * (float)s2, mm2 = dmin * (float)m2;
        const uint8_t* q = blk + 16 + j * 32 + l0;
        const float* xp = x + bi * 256 + j * 64 + l0;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            uint8_t ql = q[l];
            sum += (d1 * (float)(ql & 0x0f) - mm1) * xp[l];
            sum += (d2 * (float)(ql >> 4)   - mm2) * xp[l + 32];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q5_k(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 176;
    int sub = lane & 15;
    int j = sub >> 2;
    int l0 = (sub & 3) * 8;
    int is = j * 2;
    uint8_t u1 = (uint8_t)(1u << is), u2 = (uint8_t)(1u << (is + 1));
    float sum = 0.0f;
    for (int bi = (lane >> 4); bi < nb; bi += 2) {
        const uint8_t* blk = row + bi * 176;
        float d = ferrum_f16(rd_u16(blk));
        float dmin = ferrum_f16(rd_u16(blk + 2));
        const uint8_t* sc = blk + 4;
        uint8_t s1, m1, s2, m2;
        get_scale_min_k4_d(is, sc, &s1, &m1);
        get_scale_min_k4_d(is + 1, sc, &s2, &m2);
        float d1 = d * (float)s1, mm1 = dmin * (float)m1;
        float d2 = d * (float)s2, mm2 = dmin * (float)m2;
        const uint8_t* qh = blk + 16 + l0;
        const uint8_t* q = blk + 48 + j * 32 + l0;
        const float* xp = x + bi * 256 + j * 64 + l0;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            uint8_t ql = q[l];
            uint8_t h = qh[l];
            int q1 = (int)(ql & 0x0f) + ((h & u1) ? 16 : 0);
            int q2 = (int)(ql >> 4)   + ((h & u2) ? 16 : 0);
            sum += (d1 * (float)q1 - mm1) * xp[l];
            sum += (d2 * (float)q2 - mm2) * xp[l + 32];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_q6_k(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 210;
    int sub = lane & 15;
    int half = sub >> 3;
    int l0 = (sub & 7) * 4;
    int is = l0 >> 4;
    float sum = 0.0f;
    for (int bi = (lane >> 4); bi < nb; bi += 2) {
        const uint8_t* blk = row + bi * 210;
        const uint8_t* ql_h = blk + half * 64;
        const uint8_t* qh_h = blk + 128 + half * 32;
        const int8_t* sc_h = (const int8_t*)(blk + 192 + half * 8);
        float d = ferrum_f16(rd_u16(blk + 208));
        const float* xp = x + bi * 256 + half * 128;
        float s0 = d * (float)sc_h[is + 0];
        float s2 = d * (float)sc_h[is + 2];
        float s4 = d * (float)sc_h[is + 4];
        float s6 = d * (float)sc_h[is + 6];
        #pragma unroll
        for (int l = l0; l < l0 + 4; ++l) {
            uint8_t ql0 = ql_h[l];
            uint8_t ql1 = ql_h[l + 32];
            uint8_t qh0 = qh_h[l];
            int q1 = (int)((ql0 & 0x0f) | (((qh0 >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0f) | (((qh0 >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)   | (((qh0 >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)   | (((qh0 >> 6) & 3) << 4)) - 32;
            sum += s0 * (float)q1 * xp[l +  0];
            sum += s2 * (float)q2 * xp[l + 32];
            sum += s4 * (float)q3 * xp[l + 64];
            sum += s6 * (float)q4 * xp[l + 96];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_iq4_nl(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 32;
    const uint8_t* row = w + (size_t)r * nb * 18;
    int sub = lane & 3;
    int j0 = sub * 4;
    float sum = 0.0f;
    for (int bi = (lane >> 2); bi < nb; bi += 8) {
        const uint8_t* blk = row + bi * 18;
        float d = ferrum_f16(rd_u16(blk));
        const float* xb = x + bi * 32;
        float acc = 0.0f;
        #pragma unroll
        for (int j = j0; j < j0 + 4; ++j) {
            uint8_t q = blk[2 + j];
            acc += (float)KVAL_IQ4NL[q & 0x0f] * xb[j];
            acc += (float)KVAL_IQ4NL[q >> 4]   * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_iq4_xs(const uint8_t* w, const float* x, float* y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    int nb = cols / 256;
    const uint8_t* row = w + (size_t)r * nb * 136;
    int sub = lane & 15;
    int ib = sub >> 1;
    int j0 = (sub & 1) * 8;
    float sum = 0.0f;
    for (int bi = (lane >> 4); bi < nb; bi += 2) {
        const uint8_t* blk = row + bi * 136;
        float d = ferrum_f16(rd_u16(blk));
        uint16_t sh = rd_u16(blk + 2);
        const uint8_t* sl = blk + 4;
        int ls = (int)((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0f) | (int)(((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* q = blk + 8 + ib * 16 + j0;
        const float* xp = x + bi * 256 + ib * 32 + j0;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t qv = q[j];
            acc += (float)KVAL_IQ4NL[qv & 0x0f] * xp[j];
            acc += (float)KVAL_IQ4NL[qv >> 4]   * xp[j + 16];
        }
        sum += dl * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}
"#;

#[allow(dead_code)]
pub struct RocmBuffer {
    pub ptr: *mut core::ffi::c_void,
    pub host_ptr: *mut core::ffi::c_void,
    pub is_mapped: bool,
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
    x_mapped_dev: *mut core::ffi::c_void,
    y_mapped_dev: *mut core::ffi::c_void,
    use_mapped: bool,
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
            (GgmlType::Q4_1, "gemv_q4_1"),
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
        let max_y = 262144usize;
        let (mut x_dev, mut y_dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut x_host, mut y_host) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut x_mapped_dev, mut y_mapped_dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        let mut use_mapped = false;
        // On RDNA/CDNA with wave-per-row kernels, zero-copy mapped host staging avoids
        // two WDDM/HIP H2D+D2H round-trips per launch (nearly 2x faster on RX 9070 XT).
        // Set FERRUM_ROCM_MAPPED=0 to force explicit VRAM async DMA staging instead.
        let want_mapped = std::env::var("FERRUM_ROCM_MAPPED").ok().as_deref() != Some("0");
        unsafe {
            if want_mapped {
                let xh_rc = (api.host_malloc)(&mut x_host, max_x * 4, HIP_HOST_MALLOC_MAPPED);
                let yh_rc = (api.host_malloc)(&mut y_host, max_y * 4, HIP_HOST_MALLOC_MAPPED);
                if xh_rc == 0 && yh_rc == 0 {
                    if let Some(get_dp) = api.host_get_dev_ptr {
                        if (get_dp)(&mut x_mapped_dev, x_host, 0) == 0
                            && (get_dp)(&mut y_mapped_dev, y_host, 0) == 0
                            && !x_mapped_dev.is_null()
                            && !y_mapped_dev.is_null()
                        {
                            use_mapped = true;
                        }
                    }
                }
            }
            if x_host.is_null() && (api.host_malloc)(&mut x_host, max_x * 4, 0) != 0 {
                return Err("ROCm x host staging allocation failed".to_string());
            }
            if y_host.is_null() && (api.host_malloc)(&mut y_host, max_y * 4, 0) != 0 {
                return Err("ROCm y host staging allocation failed".to_string());
            }
            if !use_mapped
                && ((api.malloc)(&mut x_dev, max_x * 4) != 0
                    || (api.malloc)(&mut y_dev, max_y * 4) != 0)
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
            x_mapped_dev,
            y_mapped_dev,
            use_mapped,
            max_x,
            max_y,
        })
    }

    pub fn free_vram(&self) -> u64 {
        let (mut free_b, mut total_b) = (0usize, 0usize);
        if unsafe { (self.api.mem_get_info)(&mut free_b, &mut total_b) } == 0 && free_b > 0 {
            free_b as u64
        } else {
            self.info.free_vram
        }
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
        Ok(RocmBuffer { ptr, host_ptr: std::ptr::null_mut(), is_mapped: false, len: bytes.len() })
    }

    /// Allocate weight either in Dedicated VRAM (`hipMalloc`) when `prefer_vram` and
    /// `bytes.len() <= *vram_remaining`, else in zero-copy pinned host memory
    /// (`HIP_HOST_MALLOC_MAPPED` + `hipHostGetDevicePointer`) so single-stream HIP
    /// kernels can read overflow weights directly over PCIe at ~52 GB/s without CPU sync.
    pub fn upload_weight_auto(
        &self,
        bytes: &[u8],
        prefer_vram: bool,
        vram_remaining: &mut u64,
    ) -> Result<RocmBuffer, String> {
        let sz = bytes.len().max(16);
        if prefer_vram && (sz as u64) <= *vram_remaining {
            if let Ok(b) = self.upload_buffer(bytes) {
                *vram_remaining = vram_remaining.saturating_sub(sz as u64);
                return Ok(b);
            }
        }
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "hipHostGetDevicePointer unavailable".to_string())?;
        let mut h_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.host_malloc)(&mut h_ptr, sz, HIP_HOST_MALLOC_MAPPED) };
        if rc != 0 || h_ptr.is_null() {
            return Err(format!("hipHostMalloc(mapped, {} bytes) failed: {}", sz, rc));
        }
        let mut d_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc2 = unsafe { get_dp(&mut d_ptr, h_ptr, 0) };
        if rc2 != 0 || d_ptr.is_null() {
            unsafe { let _ = (self.api.host_free)(h_ptr); }
            return Err(format!("hipHostGetDevicePointer failed: {}", rc2));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), h_ptr as *mut u8, bytes.len());
            if sz > bytes.len() {
                std::ptr::write_bytes((h_ptr as *mut u8).add(bytes.len()), 0, sz - bytes.len());
            }
        }
        Ok(RocmBuffer { ptr: d_ptr, host_ptr: h_ptr, is_mapped: true, len: bytes.len() })
    }

    pub fn free_buffer(&self, buf: RocmBuffer) {
        if buf.is_mapped {
            if !buf.host_ptr.is_null() {
                unsafe { let _ = (self.api.host_free)(buf.host_ptr); }
            }
        } else if !buf.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(buf.ptr);
            }
        }
    }

    // ---- Low-level raw helpers used by shared `gpu_stream` engine ----

    pub fn compile_module_from_src(&self, src: &str, name: &str) -> Result<*mut core::ffi::c_void, String> {
        let code = compile_or_load_hsaco_src(&self.info.arch, src, name)?;
        let mut module: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.module_load)(&mut module, code.as_ptr() as *const core::ffi::c_void) };
        if rc != 0 {
            return Err(format!("hipModuleLoadData({}) failed for {}: {}", name, self.info.arch, rc));
        }
        Ok(module)
    }

    pub fn module_get_fn(&self, module: *mut core::ffi::c_void, fn_name: &str) -> Result<*mut core::ffi::c_void, String> {
        let cname = CString::new(fn_name).unwrap();
        let mut fn_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.module_get_fn)(&mut fn_ptr, module, cname.as_ptr()) };
        if rc != 0 {
            return Err(format!("hipModuleGetFunction({}) failed: {}", fn_name, rc));
        }
        Ok(fn_ptr)
    }

    pub fn module_unload(&self, module: *mut core::ffi::c_void) {
        if !module.is_null() {
            unsafe { let _ = (self.api.module_unload)(module); }
        }
    }

    pub fn raw_alloc_dev(&self, bytes: usize) -> Result<*mut core::ffi::c_void, String> {
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.malloc)(&mut p, bytes.max(16)) };
        if rc != 0 || p.is_null() {
            return Err(format!("hipMalloc({}) failed: {}", bytes, rc));
        }
        Ok(p)
    }

    pub fn raw_free_dev(&self, ptr: *mut core::ffi::c_void) {
        if !ptr.is_null() {
            unsafe { let _ = (self.api.free)(ptr); }
        }
    }

    pub fn raw_alloc_mapped(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String> {
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "hipHostGetDevicePointer unavailable".to_string())?;
        let mut h: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.host_malloc)(&mut h, bytes.max(16), HIP_HOST_MALLOC_MAPPED) };
        if rc != 0 || h.is_null() {
            return Err(format!("hipHostMalloc(mapped, {}) failed: {}", bytes, rc));
        }
        let mut d: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc2 = unsafe { get_dp(&mut d, h, 0) };
        if rc2 != 0 || d.is_null() {
            unsafe { let _ = (self.api.host_free)(h); }
            return Err(format!("hipHostGetDevicePointer failed: {}", rc2));
        }
        Ok((h, d))
    }

    pub fn raw_free_host(&self, ptr: *mut core::ffi::c_void) {
        if !ptr.is_null() {
            unsafe { let _ = (self.api.host_free)(ptr); }
        }
    }

    #[inline]
    pub unsafe fn raw_h2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        (self.api.memcpy_async)(dst, src, bytes, HIP_MEMCPY_H2D, self.stream)
    }

    #[inline]
    pub unsafe fn raw_d2h_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        (self.api.memcpy_async)(dst, src, bytes, HIP_MEMCPY_D2H, self.stream)
    }

    #[inline]
    pub unsafe fn raw_d2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        (self.api.memcpy_async)(dst, src, bytes, HIP_MEMCPY_D2D, self.stream)
    }

    #[inline]
    pub unsafe fn raw_memset_async(&self, dst: *mut core::ffi::c_void, val: i32, bytes: usize) -> i32 {
        if let Some(ms) = self.api.memset_async {
            ms(dst, val, bytes, self.stream)
        } else {
            0
        }
    }

    #[inline]
    pub fn raw_stream_sync(&self) -> Result<(), String> {
        let rc = unsafe { (self.api.stream_sync)(self.stream) };
        if rc != 0 {
            Err(format!("hipStreamSynchronize failed: {}", rc))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub unsafe fn raw_launch(
        &self,
        func: *mut core::ffi::c_void,
        gx: u32, gy: u32, gz: u32,
        bx: u32, by: u32, bz: u32,
        smem: u32,
        params: &mut [*mut core::ffi::c_void],
    ) -> i32 {
        (self.api.launch)(func, gx, gy, gz, bx, by, bz, smem, self.stream, params.as_mut_ptr(), std::ptr::null_mut())
    }

    pub fn raw_event_create(&self) -> Option<*mut core::ffi::c_void> {
        let f = self.api.event_create?;
        let mut ev: *mut core::ffi::c_void = std::ptr::null_mut();
        if unsafe { f(&mut ev) } == 0 && !ev.is_null() { Some(ev) } else { None }
    }

    pub fn raw_event_record(&self, ev: *mut core::ffi::c_void) {
        if let Some(f) = self.api.event_record {
            unsafe { let _ = f(ev, self.stream); }
        }
    }

    pub fn raw_event_elapsed_ms(&self, start: *mut core::ffi::c_void, end: *mut core::ffi::c_void) -> f32 {
        if let (Some(sync), Some(el)) = (self.api.event_sync, self.api.event_elapsed) {
            let mut ms = 0.0f32;
            unsafe {
                let _ = sync(end);
                if el(&mut ms, start, end) == 0 { ms } else { 0.0 }
            }
        } else {
            0.0
        }
    }

    pub fn raw_event_destroy(&self, ev: *mut core::ffi::c_void) {
        if let Some(f) = self.api.event_destroy {
            unsafe { let _ = f(ev); }
        }
    }

    pub fn set_device_active(&self) {
        unsafe { let _ = (self.api.set_device)(self.info.index); }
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
            let (x_ptr, y_ptr) = if self.use_mapped {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                (self.x_mapped_dev, self.y_mapped_dev)
            } else {
                if (self.api.memcpy_async)(self.x_dev, self.x_host, x_bytes, HIP_MEMCPY_H2D, self.stream) != 0 {
                    return Err("ROCm x H2D copy failed".to_string());
                }
                (self.x_dev, self.y_dev)
            };
            let mut w_arg = w_buf.ptr;
            let mut x_arg = x_ptr;
            let mut y_arg = y_ptr;
            let mut c_arg = cols as i32;
            let mut r_arg = row_off as i32;
            let mut rc_arg = row_count as i32;
            let mut params: [*mut core::ffi::c_void; 6] = [
                &mut w_arg as *mut _ as *mut core::ffi::c_void,
                &mut x_arg as *mut _ as *mut core::ffi::c_void,
                &mut y_arg as *mut _ as *mut core::ffi::c_void,
                &mut c_arg as *mut _ as *mut core::ffi::c_void,
                &mut r_arg as *mut _ as *mut core::ffi::c_void,
                &mut rc_arg as *mut _ as *mut core::ffi::c_void,
            ];
            let grid_x = ((row_count + 3) / 4) as u32;
            let rc = (self.api.launch)(
                func,
                grid_x,
                1,
                1,
                128u32,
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
            if !self.use_mapped
                && (self.api.memcpy_async)(self.y_host, self.y_dev, row_count * 4, HIP_MEMCPY_D2H, self.stream) != 0
            {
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
        let _guard = self.io_lock.lock().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
            let (x_ptr, y_base) = if self.use_mapped {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                (self.x_mapped_dev, self.y_mapped_dev)
            } else {
                if (self.api.memcpy_async)(self.x_dev, self.x_host, x.len() * 4, HIP_MEMCPY_H2D, self.stream) != 0 {
                    return Err("ROCm batch x H2D copy failed".to_string());
                }
                (self.x_dev, self.y_dev)
            };
            let mut y_off = 0usize;
            for &(row_off, row_count) in batches {
                if row_count == 0 {
                    continue;
                }
                let mut w_arg = w_buf.ptr;
                let mut x_arg = x_ptr;
                let mut y_arg = (y_base as *mut f32).add(y_off) as *mut core::ffi::c_void;
                let mut c_arg = cols as i32;
                let mut r_arg = row_off as i32;
                let mut rc_arg = row_count as i32;
                let mut params: [*mut core::ffi::c_void; 6] = [
                    &mut w_arg as *mut _ as *mut core::ffi::c_void,
                    &mut x_arg as *mut _ as *mut core::ffi::c_void,
                    &mut y_arg as *mut _ as *mut core::ffi::c_void,
                    &mut c_arg as *mut _ as *mut core::ffi::c_void,
                    &mut r_arg as *mut _ as *mut core::ffi::c_void,
                    &mut rc_arg as *mut _ as *mut core::ffi::c_void,
                ];
                let grid_x = ((row_count + 3) / 4) as u32;
                let rc = (self.api.launch)(
                    func,
                    grid_x,
                    1,
                    1,
                    128u32,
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
            if !self.use_mapped
                && (self.api.memcpy_async)(self.y_host, self.y_dev, total_rows * 4, HIP_MEMCPY_D2H, self.stream) != 0
            {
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
        let func = *self
            .kernels
            .get(&qtype)
            .ok_or_else(|| format!("ROCm kernel missing for {:?}", qtype))?;
        let res = (|| {
            // Warmup once
            self.gemv(qtype, &buf, cols, 0, &x, &mut out)?;
            // Measure sustained single-stream async throughput (matches multi-layer GPU execution!)
            let _guard = self.io_lock.lock().unwrap();
            let grid_x = ((rows + 3) / 4) as u32;
            let t0 = std::time::Instant::now();
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
                let (x_ptr, y_ptr) = if self.use_mapped {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    (self.x_mapped_dev, self.y_mapped_dev)
                } else {
                    let _ = (self.api.memcpy_async)(self.x_dev, self.x_host, x.len() * 4, HIP_MEMCPY_H2D, self.stream);
                    (self.x_dev, self.y_dev)
                };
                for _ in 0..iters {
                    let mut w_arg = buf.ptr;
                    let mut x_arg = x_ptr;
                    let mut y_arg = y_ptr;
                    let mut c_arg = cols as i32;
                    let mut r_arg = 0i32;
                    let mut rc_arg = rows as i32;
                    let mut params: [*mut core::ffi::c_void; 6] = [
                        &mut w_arg as *mut _ as *mut core::ffi::c_void,
                        &mut x_arg as *mut _ as *mut core::ffi::c_void,
                        &mut y_arg as *mut _ as *mut core::ffi::c_void,
                        &mut c_arg as *mut _ as *mut core::ffi::c_void,
                        &mut r_arg as *mut _ as *mut core::ffi::c_void,
                        &mut rc_arg as *mut _ as *mut core::ffi::c_void,
                    ];
                    let rc = (self.api.launch)(func, grid_x, 1, 1, 128u32, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut());
                    if rc != 0 {
                        return Err(format!("hipModuleLaunchKernel bench failed: {}", rc));
                    }
                }
                if !self.use_mapped {
                    let _ = (self.api.memcpy_async)(self.y_host, self.y_dev, rows * 4, HIP_MEMCPY_D2H, self.stream);
                }
                let rc = (self.api.stream_sync)(self.stream);
                if rc != 0 {
                    return Err(format!("hipStreamSynchronize bench failed: {}", rc));
                }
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

impl StreamGpuDevice for RocmBackend {
    fn backend_tag(&self) -> &'static str {
        "rocm"
    }
    fn set_device_active(&self) {
        RocmBackend::set_device_active(self);
    }
    fn free_vram(&self) -> u64 {
        RocmBackend::free_vram(self)
    }
    fn total_vram(&self) -> u64 {
        self.info.total_vram
    }
    fn device_index(&self) -> i32 {
        self.info.index
    }
    fn raw_ctx_handle(&self) -> *mut core::ffi::c_void {
        std::ptr::null_mut()
    }
    fn try_enable_peer_access(&self, peer: &dyn StreamGpuDevice) -> bool {
        let p_idx = peer.device_index();
        if self.info.index == p_idx {
            return true;
        }
        let (Some(can_fn), Some(en_fn)) = (self.api.can_access_peer, self.api.enable_peer_access) else {
            return false;
        };
        let mut can = 0i32;
        if unsafe { can_fn(&mut can, self.info.index, p_idx) } != 0 || can == 0 {
            return false;
        }
        self.set_device_active();
        let rc = unsafe { en_fn(p_idx, 0) };
        rc == 0 || rc == 704
    }
    fn raw_alloc_mapped_portable(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String> {
        self.set_device_active();
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "hipHostGetDevicePointer unavailable".to_string())?;
        let mut h: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.api.host_malloc)(
                &mut h,
                bytes.max(16),
                HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED,
            )
        };
        if rc != 0 || h.is_null() {
            return Err(format!("hipHostMalloc(portable|mapped, {}) failed: {}", bytes, rc));
        }
        let mut d: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc2 = unsafe { get_dp(&mut d, h, 0) };
        if rc2 != 0 || d.is_null() {
            unsafe { let _ = (self.api.host_free)(h); }
            return Err(format!("hipHostGetDevicePointer(portable) failed: {}", rc2));
        }
        Ok((h, d))
    }
    fn raw_host_to_dev_ptr(&self, host_ptr: *mut core::ffi::c_void) -> Result<*mut core::ffi::c_void, String> {
        self.set_device_active();
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "hipHostGetDevicePointer unavailable".to_string())?;
        let mut d: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { get_dp(&mut d, host_ptr, 0) };
        if rc != 0 || d.is_null() {
            return Err(format!("hipHostGetDevicePointer(peer) failed: {}", rc));
        }
        Ok(d)
    }
    fn raw_event_create_fast(&self) -> Option<*mut core::ffi::c_void> {
        self.set_device_active();
        if let Some(f) = self.api.event_create_flags {
            let mut ev: *mut core::ffi::c_void = std::ptr::null_mut();
            if unsafe { f(&mut ev, HIP_EVENT_DISABLE_TIMING) } == 0 && !ev.is_null() {
                return Some(ev);
            }
        }
        RocmBackend::raw_event_create(self)
    }
    fn raw_stream_wait_event(&self, ev: *mut core::ffi::c_void) -> i32 {
        if ev.is_null() {
            return 0;
        }
        if let Some(f) = self.api.stream_wait_event {
            self.set_device_active();
            unsafe { f(self.stream, ev, 0) }
        } else {
            -1
        }
    }
    unsafe fn raw_peer_copy_async(
        &self,
        dst: *mut core::ffi::c_void,
        peer: &dyn StreamGpuDevice,
        src: *const core::ffi::c_void,
        bytes: usize,
    ) -> i32 {
        if bytes == 0 {
            return 0;
        }
        let p_idx = peer.device_index();
        if p_idx == self.info.index {
            return RocmBackend::raw_d2d_async(self, dst, src, bytes);
        }
        if let Some(f) = self.api.memcpy_peer_async {
            self.set_device_active();
            f(dst, self.info.index, src, p_idx, bytes, self.stream)
        } else {
            -1
        }
    }
    fn compile_module_from_src(&self, src: &str, name: &str) -> Result<*mut core::ffi::c_void, String> {
        RocmBackend::compile_module_from_src(self, src, name)
    }
    fn module_get_fn(&self, module: *mut core::ffi::c_void, fn_name: &str) -> Result<*mut core::ffi::c_void, String> {
        RocmBackend::module_get_fn(self, module, fn_name)
    }
    fn module_unload(&self, module: *mut core::ffi::c_void) {
        RocmBackend::module_unload(self, module);
    }
    fn upload_weight_auto(
        &self,
        bytes: &[u8],
        prefer_vram: bool,
        vram_remaining: &mut u64,
    ) -> Result<StreamWeightBuf, String> {
        let b = RocmBackend::upload_weight_auto(self, bytes, prefer_vram, vram_remaining)?;
        Ok(StreamWeightBuf {
            ptr: b.ptr,
            host_ptr: b.host_ptr,
            is_mapped: b.is_mapped,
            len: b.len,
        })
    }
    fn free_weight_buf(&self, buf: StreamWeightBuf) {
        RocmBackend::free_buffer(
            self,
            RocmBuffer {
                ptr: buf.ptr,
                host_ptr: buf.host_ptr,
                is_mapped: buf.is_mapped,
                len: buf.len,
            },
        );
    }
    fn raw_alloc_dev(&self, bytes: usize) -> Result<*mut core::ffi::c_void, String> {
        RocmBackend::raw_alloc_dev(self, bytes)
    }
    fn raw_free_dev(&self, ptr: *mut core::ffi::c_void) {
        RocmBackend::raw_free_dev(self, ptr);
    }
    fn raw_alloc_mapped(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String> {
        RocmBackend::raw_alloc_mapped(self, bytes)
    }
    fn raw_free_host(&self, ptr: *mut core::ffi::c_void) {
        RocmBackend::raw_free_host(self, ptr);
    }
    unsafe fn raw_h2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        RocmBackend::raw_h2d_async(self, dst, src, bytes)
    }
    unsafe fn raw_d2h_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        RocmBackend::raw_d2h_async(self, dst, src, bytes)
    }
    unsafe fn raw_d2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        RocmBackend::raw_d2d_async(self, dst, src, bytes)
    }
    unsafe fn raw_memset_async(&self, dst: *mut core::ffi::c_void, val: i32, bytes: usize) -> i32 {
        RocmBackend::raw_memset_async(self, dst, val, bytes)
    }
    fn raw_stream_sync(&self) -> Result<(), String> {
        RocmBackend::raw_stream_sync(self)
    }
    unsafe fn raw_launch(
        &self,
        func: *mut core::ffi::c_void,
        gx: u32, gy: u32, gz: u32,
        bx: u32, by: u32, bz: u32,
        smem: u32,
        params: &mut [*mut core::ffi::c_void],
    ) -> i32 {
        RocmBackend::raw_launch(self, func, gx, gy, gz, bx, by, bz, smem, params)
    }
    fn raw_event_create(&self) -> Option<*mut core::ffi::c_void> {
        RocmBackend::raw_event_create(self)
    }
    fn raw_event_record(&self, ev: *mut core::ffi::c_void) {
        RocmBackend::raw_event_record(self, ev);
    }
    fn raw_event_elapsed_ms(&self, start: *mut core::ffi::c_void, end: *mut core::ffi::c_void) -> f32 {
        RocmBackend::raw_event_elapsed_ms(self, start, end)
    }
    fn raw_event_destroy(&self, ev: *mut core::ffi::c_void) {
        RocmBackend::raw_event_destroy(self, ev);
    }
    fn raw_event_sync(&self, ev: *mut core::ffi::c_void) {
        if !ev.is_null() {
            if let Some(sync) = self.api.event_sync {
                self.set_device_active();
                unsafe { let _ = sync(ev); }
            }
        }
    }
}

fn compile_or_load_hsaco(arch: &str) -> Result<Vec<u8>, String> {
    compile_or_load_hsaco_src(arch, HIP_KERNELS_SRC, "ferrum_rocm")
}

pub fn compile_or_load_hsaco_src(arch: &str, src: &str, tag: &str) -> Result<Vec<u8>, String> {
    let mut hash = 14695981039346656037u64;
    for b in src.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(1099511628211);
    }
    let cache_path = cache_dir().join(format!("{}_{}_{:016x}.hsaco", tag, arch, hash));
    if let Ok(bytes) = std::fs::read(&cache_path) {
        if !bytes.is_empty() {
            return Ok(bytes);
        }
    }
    let rtc = load_hiprtc_api()?;
    let csrc = CString::new(src).unwrap();
    let cname = CString::new(format!("{}.hip", tag)).unwrap();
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
