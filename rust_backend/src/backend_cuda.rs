//! Dynamic NVIDIA CUDA backend (`nvcuda` / `libcuda` + `nvrtc` / `nvcc`) with zero
//! compile-time SDK or crate dependency:
//! - Discovers CUDA Driver API at runtime (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux/WSL2)
//! - Discovers NVRTC (`nvrtc64_*.dll` / `libnvrtc.so*` + sibling `nvrtc-builtins*`) across
//!   `CUDA_PATH`, system CUDA installations (including CUDA 13+ `bin\x64`), Conda, and Python
//!   `site-packages/nvidia/cuda_nvrtc` wheels, with headless `nvcc --ptx` CLI fallback
//! - JIT-compiles freestanding headerless CUDA C++ kernels for the detected `sm_XX` compute
//!   capability (with forward-compatible PTX step-down for newer GPUs) and caches `.cubin`/`.ptx`
//! - Implements both concurrent Hybrid CPU+CUDA GEMV and `StreamGpuDevice` for the 100%
//!   GPU-resident single-stream `qwen4exp` engine (hardware `dp4a`, Unified Paged KV, QSA, MTP).

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::agent_tools::headless_command;
use crate::os::{cache_dir, DynLib};
use crate::quant::GgmlType;
use crate::gpu_stream::{StreamGpuDevice, StreamWeightBuf};

#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub index: i32,
    pub cu_dev: i32,
    pub name: String,
    pub arch: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub total_vram: u64,
    pub free_vram: u64,
}

type CuInit = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> i32;
type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetName = unsafe extern "C" fn(*mut core::ffi::c_char, i32, i32) -> i32;
type CuDeviceGetAttribute = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuDeviceComputeCapability = unsafe extern "C" fn(*mut i32, *mut i32, i32) -> i32;
type CuDeviceTotalMem = unsafe extern "C" fn(*mut usize, i32) -> i32;
type CuDevicePrimaryCtxSetFlags = unsafe extern "C" fn(i32, u32) -> i32;
type CuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut *mut core::ffi::c_void, i32) -> i32;
type CuDevicePrimaryCtxRelease = unsafe extern "C" fn(i32) -> i32;
type CuCtxCreate = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32, i32) -> i32;
type CuCtxDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuCtxSetCurrent = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
type CuMemAlloc = unsafe extern "C" fn(*mut *mut core::ffi::c_void, usize) -> i32;
type CuMemFree = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuMemHostAlloc = unsafe extern "C" fn(*mut *mut core::ffi::c_void, usize, u32) -> i32;
type CuMemHostGetDevicePointer =
    unsafe extern "C" fn(*mut *mut core::ffi::c_void, *mut core::ffi::c_void, u32) -> i32;
type CuMemFreeHost = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuStreamCreate = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32) -> i32;
type CuStreamDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuStreamSynchronize = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuMemcpyHtoDAsync =
    unsafe extern "C" fn(*mut core::ffi::c_void, *const core::ffi::c_void, usize, *mut core::ffi::c_void) -> i32;
type CuMemcpyDtoHAsync =
    unsafe extern "C" fn(*mut core::ffi::c_void, *const core::ffi::c_void, usize, *mut core::ffi::c_void) -> i32;
type CuMemcpyDtoDAsync =
    unsafe extern "C" fn(*mut core::ffi::c_void, *const core::ffi::c_void, usize, *mut core::ffi::c_void) -> i32;
type CuMemsetD8Async =
    unsafe extern "C" fn(*mut core::ffi::c_void, u8, usize, *mut core::ffi::c_void) -> i32;
type CuEventCreate = unsafe extern "C" fn(*mut *mut core::ffi::c_void, u32) -> i32;
type CuEventRecord = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void) -> i32;
type CuEventSynchronize = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuEventElapsedTime =
    unsafe extern "C" fn(*mut f32, *mut core::ffi::c_void, *mut core::ffi::c_void) -> i32;
type CuEventDestroy = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuStreamWaitEvent =
    unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void, u32) -> i32;
type CuDeviceCanAccessPeer = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuCtxEnablePeerAccess = unsafe extern "C" fn(*mut core::ffi::c_void, u32) -> i32;
type CuMemcpyPeerAsync = unsafe extern "C" fn(
    *mut core::ffi::c_void, *mut core::ffi::c_void,
    *const core::ffi::c_void, *mut core::ffi::c_void,
    usize, *mut core::ffi::c_void,
) -> i32;
type CuModuleLoadData = unsafe extern "C" fn(*mut *mut core::ffi::c_void, *const core::ffi::c_void) -> i32;
type CuModuleGetFunction =
    unsafe extern "C" fn(*mut *mut core::ffi::c_void, *mut core::ffi::c_void, *const core::ffi::c_char) -> i32;
type CuModuleUnload = unsafe extern "C" fn(*mut core::ffi::c_void) -> i32;
type CuLaunchKernel = unsafe extern "C" fn(
    *mut core::ffi::c_void,
    u32, u32, u32,
    u32, u32, u32,
    u32,
    *mut core::ffi::c_void,
    *mut *mut core::ffi::c_void,
    *mut *mut core::ffi::c_void,
) -> i32;

type NvrtcCreateProgram = unsafe extern "C" fn(
    *mut *mut core::ffi::c_void,
    *const core::ffi::c_char,
    *const core::ffi::c_char,
    i32,
    *const *const core::ffi::c_char,
    *const *const core::ffi::c_char,
) -> i32;
type NvrtcCompileProgram =
    unsafe extern "C" fn(*mut core::ffi::c_void, i32, *const *const core::ffi::c_char) -> i32;
type NvrtcGetSize = unsafe extern "C" fn(*mut core::ffi::c_void, *mut usize) -> i32;
type NvrtcGetBytes = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_char) -> i32;
type NvrtcDestroyProgram = unsafe extern "C" fn(*mut *mut core::ffi::c_void) -> i32;

const CU_CTX_MAP_HOST: u32 = 0x08;
const CU_STREAM_NON_BLOCKING: u32 = 0x01;
const CU_MEMHOSTALLOC_PORTABLE: u32 = 0x01;
const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
const CU_EVENT_DISABLE_TIMING: u32 = 0x02;
const CU_DEVICE_ATTRIBUTE_CC_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_CC_MINOR: i32 = 76;

struct CudaApi {
    _lib: DynLib,
    get_device_count: CuDeviceGetCount,
    device_get: CuDeviceGet,
    device_get_name: CuDeviceGetName,
    device_get_attr: Option<CuDeviceGetAttribute>,
    device_cc: Option<CuDeviceComputeCapability>,
    device_total_mem: Option<CuDeviceTotalMem>,
    primary_ctx_set_flags: Option<CuDevicePrimaryCtxSetFlags>,
    primary_ctx_retain: Option<CuDevicePrimaryCtxRetain>,
    primary_ctx_release: Option<CuDevicePrimaryCtxRelease>,
    ctx_create: Option<CuCtxCreate>,
    ctx_destroy: Option<CuCtxDestroy>,
    ctx_set_current: CuCtxSetCurrent,
    mem_get_info: CuMemGetInfo,
    malloc: CuMemAlloc,
    free: CuMemFree,
    host_malloc: CuMemHostAlloc,
    host_get_dev_ptr: Option<CuMemHostGetDevicePointer>,
    host_free: CuMemFreeHost,
    stream_create: CuStreamCreate,
    stream_destroy: CuStreamDestroy,
    stream_sync: CuStreamSynchronize,
    memcpy_h2d_async: CuMemcpyHtoDAsync,
    memcpy_d2h_async: CuMemcpyDtoHAsync,
    memcpy_d2d_async: CuMemcpyDtoDAsync,
    memset_d8_async: Option<CuMemsetD8Async>,
    event_create: Option<CuEventCreate>,
    event_record: Option<CuEventRecord>,
    event_sync: Option<CuEventSynchronize>,
    event_elapsed: Option<CuEventElapsedTime>,
    event_destroy: Option<CuEventDestroy>,
    stream_wait_event: Option<CuStreamWaitEvent>,
    can_access_peer: Option<CuDeviceCanAccessPeer>,
    ctx_enable_peer: Option<CuCtxEnablePeerAccess>,
    memcpy_peer_async: Option<CuMemcpyPeerAsync>,
    module_load: CuModuleLoadData,
    module_get_fn: CuModuleGetFunction,
    module_unload: CuModuleUnload,
    launch: CuLaunchKernel,
}

struct NvrtcApi {
    _builtins_lib: Option<DynLib>,
    _lib: DynLib,
    create_prog: NvrtcCreateProgram,
    compile_prog: NvrtcCompileProgram,
    get_ptx_size: NvrtcGetSize,
    get_ptx: NvrtcGetBytes,
    get_cubin_size: Option<NvrtcGetSize>,
    get_cubin: Option<NvrtcGetBytes>,
    get_log_size: NvrtcGetSize,
    get_log: NvrtcGetBytes,
    destroy_prog: NvrtcDestroyProgram,
}

fn sym_v2(lib: &DynLib, v2: &str, v1: &str) -> Result<*mut core::ffi::c_void, String> {
    lib.raw_sym(v2).or_else(|_| lib.raw_sym(v1))
}

fn load_cuda_api() -> Result<CudaApi, String> {
    #[cfg(target_pointer_width = "32")]
    {
        return Err("64-bit target required for CUDA backend".to_string());
    }
    let mut candidates: Vec<String> = Vec::new();
    #[cfg(windows)]
    {
        if let Ok(sys_root) = std::env::var("SystemRoot") {
            let p = PathBuf::from(sys_root).join("System32").join("nvcuda.dll");
            if p.exists() {
                candidates.push(p.to_string_lossy().to_string());
            }
        }
        candidates.push("nvcuda.dll".to_string());
    }
    #[cfg(unix)]
    {
        for p in [
            "/usr/lib/wsl/lib/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so.1",
        ] {
            if Path::new(p).exists() {
                candidates.push(p.to_string());
            }
        }
        candidates.push("libcuda.so.1".to_string());
        candidates.push("libcuda.so".to_string());
    }

    let mut last_err = "no CUDA driver library (nvcuda / libcuda) found".to_string();
    for cand in candidates {
        match DynLib::open(&cand) {
            Ok(lib) => unsafe {
                let cu_init: CuInit = std::mem::transmute(lib.raw_sym("cuInit")?);
                let rc = cu_init(0);
                if rc != 0 {
                    last_err = format!("cuInit(0) returned {}", rc);
                    continue;
                }
                return Ok(CudaApi {
                    get_device_count: std::mem::transmute(lib.raw_sym("cuDeviceGetCount")?),
                    device_get: std::mem::transmute(lib.raw_sym("cuDeviceGet")?),
                    device_get_name: std::mem::transmute(lib.raw_sym("cuDeviceGetName")?),
                    device_get_attr: lib.raw_sym("cuDeviceGetAttribute").ok().map(|p| std::mem::transmute(p)),
                    device_cc: lib.raw_sym("cuDeviceComputeCapability").ok().map(|p| std::mem::transmute(p)),
                    device_total_mem: sym_v2(&lib, "cuDeviceTotalMem_v2", "cuDeviceTotalMem")
                        .ok()
                        .map(|p| std::mem::transmute(p)),
                    primary_ctx_set_flags: sym_v2(&lib, "cuDevicePrimaryCtxSetFlags_v2", "cuDevicePrimaryCtxSetFlags")
                        .ok()
                        .map(|p| std::mem::transmute(p)),
                    primary_ctx_retain: lib.raw_sym("cuDevicePrimaryCtxRetain").ok().map(|p| std::mem::transmute(p)),
                    primary_ctx_release: sym_v2(&lib, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease")
                        .ok()
                        .map(|p| std::mem::transmute(p)),
                    ctx_create: sym_v2(&lib, "cuCtxCreate_v2", "cuCtxCreate").ok().map(|p| std::mem::transmute(p)),
                    ctx_destroy: sym_v2(&lib, "cuCtxDestroy_v2", "cuCtxDestroy").ok().map(|p| std::mem::transmute(p)),
                    ctx_set_current: std::mem::transmute(lib.raw_sym("cuCtxSetCurrent")?),
                    mem_get_info: std::mem::transmute(sym_v2(&lib, "cuMemGetInfo_v2", "cuMemGetInfo")?),
                    malloc: std::mem::transmute(sym_v2(&lib, "cuMemAlloc_v2", "cuMemAlloc")?),
                    free: std::mem::transmute(sym_v2(&lib, "cuMemFree_v2", "cuMemFree")?),
                    host_malloc: std::mem::transmute(lib.raw_sym("cuMemHostAlloc")?),
                    host_get_dev_ptr: sym_v2(&lib, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer")
                        .ok()
                        .map(|p| std::mem::transmute(p)),
                    host_free: std::mem::transmute(lib.raw_sym("cuMemFreeHost")?),
                    stream_create: std::mem::transmute(lib.raw_sym("cuStreamCreate")?),
                    stream_destroy: std::mem::transmute(sym_v2(&lib, "cuStreamDestroy_v2", "cuStreamDestroy")?),
                    stream_sync: std::mem::transmute(lib.raw_sym("cuStreamSynchronize")?),
                    memcpy_h2d_async: std::mem::transmute(sym_v2(&lib, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync")?),
                    memcpy_d2h_async: std::mem::transmute(sym_v2(&lib, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync")?),
                    memcpy_d2d_async: std::mem::transmute(sym_v2(&lib, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync")?),
                    memset_d8_async: sym_v2(&lib, "cuMemsetD8Async", "cuMemsetD8Async")
                        .ok()
                        .map(|p| std::mem::transmute(p)),
                    event_create: lib.raw_sym("cuEventCreate").ok().map(|p| std::mem::transmute(p)),
                    event_record: lib.raw_sym("cuEventRecord").ok().map(|p| std::mem::transmute(p)),
                    event_sync: lib.raw_sym("cuEventSynchronize").ok().map(|p| std::mem::transmute(p)),
                    event_elapsed: lib.raw_sym("cuEventElapsedTime").ok().map(|p| std::mem::transmute(p)),
                    event_destroy: sym_v2(&lib, "cuEventDestroy_v2", "cuEventDestroy")
                        .ok()
                        .map(|p| std::mem::transmute(p)),
                    stream_wait_event: lib.raw_sym("cuStreamWaitEvent").ok().map(|p| std::mem::transmute(p)),
                    can_access_peer: lib.raw_sym("cuDeviceCanAccessPeer").ok().map(|p| std::mem::transmute(p)),
                    ctx_enable_peer: lib.raw_sym("cuCtxEnablePeerAccess").ok().map(|p| std::mem::transmute(p)),
                    memcpy_peer_async: lib.raw_sym("cuMemcpyPeerAsync").ok().map(|p| std::mem::transmute(p)),
                    module_load: std::mem::transmute(lib.raw_sym("cuModuleLoadData")?),
                    module_get_fn: std::mem::transmute(lib.raw_sym("cuModuleGetFunction")?),
                    module_unload: std::mem::transmute(lib.raw_sym("cuModuleUnload")?),
                    launch: std::mem::transmute(lib.raw_sym("cuLaunchKernel")?),
                    _lib: lib,
                });
            },
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn push_cuda_bin_subdirs(dirs: &mut Vec<PathBuf>, root: &Path) {
    #[cfg(windows)]
    {
        #[cfg(target_arch = "x86_64")]
        {
            let bx = root.join("bin").join("x64");
            if bx.is_dir() {
                dirs.push(bx);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let ba = root.join("bin").join("arm64");
            if ba.is_dir() {
                dirs.push(ba);
            }
        }
        let b = root.join("bin");
        if b.is_dir() {
            dirs.push(b);
        }
    }
    #[cfg(unix)]
    {
        for sub in ["lib64", "targets/x86_64-linux/lib", "targets/sbsa-linux/lib", "lib"] {
            let p = root.join(sub);
            if p.is_dir() {
                dirs.push(p);
            }
        }
    }
}

fn find_nvrtc_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(explicit) = std::env::var("FERRUM_NVRTC_PATH") {
        let p = PathBuf::from(&explicit);
        if p.is_dir() {
            dirs.push(p);
        } else if let Some(parent) = p.parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(cp) = std::env::var(var) {
            push_cuda_bin_subdirs(&mut dirs, Path::new(&cp));
        }
    }
    #[cfg(windows)]
    {
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA") {
            let mut roots: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            roots.sort();
            roots.reverse();
            for r in roots {
                push_cuda_bin_subdirs(&mut dirs, &r);
            }
        }
        if let Ok(conda) = std::env::var("CONDA_PREFIX") {
            let p = PathBuf::from(&conda).join("Library").join("bin");
            if p.is_dir() {
                dirs.push(p);
            }
            let sp = PathBuf::from(&conda).join("Lib").join("site-packages").join("nvidia").join("cuda_nvrtc").join("bin");
            if sp.is_dir() {
                dirs.push(sp);
            }
        }
        if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
            let sp = PathBuf::from(venv).join("Lib").join("site-packages").join("nvidia").join("cuda_nvrtc").join("bin");
            if sp.is_dir() {
                dirs.push(sp);
            }
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let py_base = PathBuf::from(local).join("Programs").join("Python");
            if let Ok(entries) = std::fs::read_dir(py_base) {
                let mut pys: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
                pys.sort();
                pys.reverse();
                for py in pys {
                    let sp = py.join("Lib").join("site-packages").join("nvidia").join("cuda_nvrtc").join("bin");
                    if sp.is_dir() {
                        dirs.push(sp);
                    }
                }
            }
        }
    }
    #[cfg(unix)]
    {
        if let Ok(entries) = std::fs::read_dir("/usr/local") {
            let mut roots: Vec<PathBuf> = entries
                .flatten()
                .filter_map(|e| {
                    let nm = e.file_name().to_string_lossy().to_string();
                    if nm.starts_with("cuda") { Some(e.path()) } else { None }
                })
                .collect();
            roots.sort();
            roots.reverse();
            for r in roots {
                push_cuda_bin_subdirs(&mut dirs, &r);
            }
        }
        push_cuda_bin_subdirs(&mut dirs, Path::new("/opt/cuda"));
        for sys_dir in ["/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64"] {
            let p = PathBuf::from(sys_dir);
            if p.is_dir() {
                dirs.push(p);
            }
        }
        for env_root in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
            if let Ok(root) = std::env::var(env_root) {
                let lib = PathBuf::from(&root).join("lib");
                if lib.is_dir() {
                    dirs.push(lib.clone());
                    if let Ok(entries) = std::fs::read_dir(&lib) {
                        for e in entries.flatten() {
                            if e.file_name().to_string_lossy().starts_with("python") {
                                let sp = e.path().join("site-packages/nvidia/cuda_nvrtc/lib");
                                if sp.is_dir() {
                                    dirs.push(sp);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let local_lib = PathBuf::from(home).join(".local/lib");
            if let Ok(entries) = std::fs::read_dir(local_lib) {
                for e in entries.flatten() {
                    if e.file_name().to_string_lossy().starts_with("python") {
                        let sp = e.path().join("site-packages/nvidia/cuda_nvrtc/lib");
                        if sp.is_dir() {
                            dirs.push(sp);
                        }
                    }
                }
            }
        }
    }
    dirs
}

fn preload_sibling_builtins(nvrtc_path: &Path) -> Option<DynLib> {
    let dir = nvrtc_path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;
    let mut cands: Vec<PathBuf> = entries
        .flatten()
        .filter_map(|e| {
            let nm = e.file_name().to_string_lossy().to_ascii_lowercase();
            #[cfg(windows)]
            let ok = nm.starts_with("nvrtc-builtins") && nm.ends_with(".dll");
            #[cfg(unix)]
            let ok = nm.starts_with("libnvrtc-builtins.so");
            if ok { Some(e.path()) } else { None }
        })
        .collect();
    cands.sort();
    cands.reverse();
    for c in cands {
        if let Ok(lib) = DynLib::open(&c.to_string_lossy()) {
            return Some(lib);
        }
    }
    None
}

fn load_nvrtc_api() -> Result<NvrtcApi, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = std::env::var("FERRUM_NVRTC_PATH") {
        let p = PathBuf::from(&explicit);
        if p.is_file() {
            candidates.push(p);
        }
    }
    for dir in find_nvrtc_dirs() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut libs: Vec<PathBuf> = entries
                .flatten()
                .filter_map(|e| {
                    let nm = e.file_name().to_string_lossy().to_ascii_lowercase();
                    #[cfg(windows)]
                    let ok = nm.starts_with("nvrtc64") && !nm.contains("builtins") && nm.ends_with(".dll");
                    #[cfg(unix)]
                    let ok = nm.starts_with("libnvrtc.so") && !nm.contains("builtins");
                    if ok { Some(e.path()) } else { None }
                })
                .collect();
            libs.sort();
            libs.reverse();
            candidates.extend(libs);
        }
    }
    #[cfg(windows)]
    for fallback in ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"] {
        candidates.push(PathBuf::from(fallback));
    }
    #[cfg(unix)]
    for fallback in ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"] {
        candidates.push(PathBuf::from(fallback));
    }

    let mut last_err = "no NVRTC runtime library found".to_string();
    for cand in candidates {
        let builtins = preload_sibling_builtins(&cand);
        match DynLib::open(&cand.to_string_lossy()) {
            Ok(lib) => unsafe {
                return Ok(NvrtcApi {
                    create_prog: std::mem::transmute(lib.raw_sym("nvrtcCreateProgram")?),
                    compile_prog: std::mem::transmute(lib.raw_sym("nvrtcCompileProgram")?),
                    get_ptx_size: std::mem::transmute(lib.raw_sym("nvrtcGetPTXSize")?),
                    get_ptx: std::mem::transmute(lib.raw_sym("nvrtcGetPTX")?),
                    get_cubin_size: lib.raw_sym("nvrtcGetCUBINSize").ok().map(|p| std::mem::transmute(p)),
                    get_cubin: lib.raw_sym("nvrtcGetCUBIN").ok().map(|p| std::mem::transmute(p)),
                    get_log_size: std::mem::transmute(lib.raw_sym("nvrtcGetProgramLogSize")?),
                    get_log: std::mem::transmute(lib.raw_sym("nvrtcGetProgramLog")?),
                    destroy_prog: std::mem::transmute(lib.raw_sym("nvrtcDestroyProgram")?),
                    _builtins_lib: builtins,
                    _lib: lib,
                });
            },
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

pub fn enumerate_cuda_devices() -> Vec<CudaDeviceInfo> {
    let api = match load_cuda_api() {
        Ok(a) => a,
        Err(_) => return Vec::new(),
    };
    let mut count = 0i32;
    if unsafe { (api.get_device_count)(&mut count) } != 0 || count <= 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for idx in 0..count {
        let mut dev = 0i32;
        if unsafe { (api.device_get)(&mut dev, idx) } != 0 {
            continue;
        }
        let mut name_buf = [0u8; 256];
        let name = if unsafe {
            (api.device_get_name)(name_buf.as_mut_ptr() as *mut core::ffi::c_char, 255, dev)
        } == 0
        {
            unsafe { CStr::from_ptr(name_buf.as_ptr() as *const core::ffi::c_char) }
                .to_string_lossy()
                .trim()
                .to_string()
        } else {
            format!("CUDA GPU {}", idx)
        };
        let (mut major, mut minor) = (0i32, 0i32);
        if let Some(attr) = api.device_get_attr {
            let _ = unsafe { attr(&mut major, CU_DEVICE_ATTRIBUTE_CC_MAJOR, dev) };
            let _ = unsafe { attr(&mut minor, CU_DEVICE_ATTRIBUTE_CC_MINOR, dev) };
        } else if let Some(cc_fn) = api.device_cc {
            let _ = unsafe { cc_fn(&mut major, &mut minor, dev) };
        }
        if major <= 0 {
            major = 7;
            minor = 5;
        }
        let arch = format!("sm_{}{}", major, minor);

        let mut total_b = 0usize;
        let mut free_b = 0usize;
        if let Some(tot_fn) = api.device_total_mem {
            let _ = unsafe { tot_fn(&mut total_b, dev) };
        }
        if let Some(retain) = api.primary_ctx_retain {
            let mut ctx: *mut core::ffi::c_void = std::ptr::null_mut();
            if unsafe { retain(&mut ctx, dev) } == 0 && !ctx.is_null() {
                if unsafe { (api.ctx_set_current)(ctx) } == 0 {
                    let (mut fb, mut tb) = (0usize, 0usize);
                    if unsafe { (api.mem_get_info)(&mut fb, &mut tb) } == 0 {
                        free_b = fb;
                        if tb > 0 {
                            total_b = tb;
                        }
                    }
                }
                if let Some(rel) = api.primary_ctx_release {
                    unsafe { let _ = rel(dev); }
                }
            }
        }
        if free_b == 0 && total_b > 0 {
            free_b = total_b;
        }
        out.push(CudaDeviceInfo {
            index: idx,
            cu_dev: dev,
            name,
            arch,
            cc_major: major,
            cc_minor: minor,
            total_vram: total_b as u64,
            free_vram: free_b as u64,
        });
    }
    out
}

/// Freestanding headerless CUDA C++ kernel suite (zero `#include` required for NVRTC!).
/// Supports all 11 GGML quantization formats (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`,
/// `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) using warp-level `__shfl_down_sync`.
const CUDA_KERNELS_SRC: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef signed char int8_t;
#ifdef __SIZE_TYPE__
typedef __SIZE_TYPE__ size_t;
#else
typedef unsigned long long size_t;
#endif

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
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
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

struct __align__(8) cu_u32x2 { uint32_t x; uint32_t y; };
struct __align__(16) cu_f32x4 { float x, y, z, w; };

extern "C" __global__ void gemv_f32(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    const float* row = (const float*)(w + (size_t)r * cols * 4);
    float sum = 0.0f;
    if ((cols & 3) == 0) {
        int c4 = cols >> 2;
        const cu_f32x4* r4 = (const cu_f32x4*)row;
        const cu_f32x4* x4 = (const cu_f32x4*)x;
        for (int i = lane; i < c4; i += 32) {
            cu_f32x4 rv = r4[i];
            cu_f32x4 xv = x4[i];
            sum += rv.x * xv.x + rv.y * xv.y + rv.z * xv.z + rv.w * xv.w;
        }
    } else {
        for (int i = lane; i < cols; i += 32) sum += row[i] * x[i];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_f16(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    const uint8_t* row = w + (size_t)r * cols * 2;
    float sum = 0.0f;
    if ((cols & 3) == 0) {
        int c4 = cols >> 2;
        const cu_u32x2* r4 = (const cu_u32x2*)row;
        const cu_f32x4* x4 = (const cu_f32x4*)x;
        for (int i = lane; i < c4; i += 32) {
            cu_u32x2 hb = r4[i];
            cu_f32x4 xv = x4[i];
            sum += ferrum_f16((uint16_t)(hb.x & 0xffffu)) * xv.x
                 + ferrum_f16((uint16_t)(hb.x >> 16))     * xv.y
                 + ferrum_f16((uint16_t)(hb.y & 0xffffu)) * xv.z
                 + ferrum_f16((uint16_t)(hb.y >> 16))     * xv.w;
        }
    } else {
        for (int i = lane; i < cols; i += 32) sum += ferrum_f16(rd_u16(row + i * 2)) * x[i];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_bf16(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int cols, int row_off, int row_count) {
    int local_r = (int)(blockIdx.x * 4 + (threadIdx.x >> 5));
    if (local_r >= row_count) return;
    int lane = threadIdx.x & 31;
    int r = row_off + local_r;
    const uint8_t* row = w + (size_t)r * cols * 2;
    float sum = 0.0f;
    if ((cols & 3) == 0) {
        int c4 = cols >> 2;
        const cu_u32x2* r4 = (const cu_u32x2*)row;
        const cu_f32x4* x4 = (const cu_f32x4*)x;
        for (int i = lane; i < c4; i += 32) {
            cu_u32x2 hb = r4[i];
            cu_f32x4 xv = x4[i];
            sum += ferrum_bf16((uint16_t)(hb.x & 0xffffu)) * xv.x
                 + ferrum_bf16((uint16_t)(hb.x >> 16))     * xv.y
                 + ferrum_bf16((uint16_t)(hb.y & 0xffffu)) * xv.z
                 + ferrum_bf16((uint16_t)(hb.y >> 16))     * xv.w;
        }
    } else {
        for (int i = lane; i < cols; i += 32) sum += ferrum_bf16(rd_u16(row + i * 2)) * x[i];
    }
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

extern "C" __global__ void gemv_q4_k(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int cols, int row_off, int row_count) {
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
        cu_u32x2 q8 = *(const cu_u32x2*)(blk + 16 + j * 32 + l0);
        const cu_f32x4* xp4 = (const cu_f32x4*)(x + bi * 256 + j * 64 + l0);
        cu_f32x4 x0 = xp4[0], x1 = xp4[1], x8 = xp4[8], x9 = xp4[9];
        float a1 = (float)( q8.x        & 0x0fu) * x0.x + (float)((q8.x >>  8) & 0x0fu) * x0.y
                 + (float)((q8.x >> 16) & 0x0fu) * x0.z + (float)((q8.x >> 24) & 0x0fu) * x0.w
                 + (float)( q8.y        & 0x0fu) * x1.x + (float)((q8.y >>  8) & 0x0fu) * x1.y
                 + (float)((q8.y >> 16) & 0x0fu) * x1.z + (float)((q8.y >> 24) & 0x0fu) * x1.w;
        float a2 = (float)((q8.x >>  4) & 0x0fu) * x8.x + (float)((q8.x >> 12) & 0x0fu) * x8.y
                 + (float)((q8.x >> 20) & 0x0fu) * x8.z + (float)((q8.x >> 28) & 0x0fu) * x8.w
                 + (float)((q8.y >>  4) & 0x0fu) * x9.x + (float)((q8.y >> 12) & 0x0fu) * x9.y
                 + (float)((q8.y >> 20) & 0x0fu) * x9.z + (float)((q8.y >> 28) & 0x0fu) * x9.w;
        float s_x0 = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        float s_x1 = x8.x + x8.y + x8.z + x8.w + x9.x + x9.y + x9.z + x9.w;
        sum += d1 * a1 - mm1 * s_x0 + d2 * a2 - mm2 * s_x1;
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

extern "C" __global__ void gemv_iq4_nl(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int cols, int row_off, int row_count) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = (float)KVAL_IQ4NL[threadIdx.x];
    __syncthreads();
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
            acc += s_lut[q & 0x0f] * xb[j];
            acc += s_lut[q >> 4]   * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}

extern "C" __global__ void gemv_iq4_xs(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int cols, int row_off, int row_count) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = (float)KVAL_IQ4NL[threadIdx.x];
    __syncthreads();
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
        cu_u32x2 q8 = *(const cu_u32x2*)(blk + 8 + ib * 16 + j0);
        const cu_f32x4* xp4 = (const cu_f32x4*)(x + bi * 256 + ib * 32 + j0);
        cu_f32x4 x0 = xp4[0], x1 = xp4[1], x4 = xp4[4], x5 = xp4[5];
        float acc = s_lut[ q8.x        & 0x0fu] * x0.x + s_lut[(q8.x >>  4) & 0x0fu] * x4.x
                  + s_lut[(q8.x >>  8) & 0x0fu] * x0.y + s_lut[(q8.x >> 12) & 0x0fu] * x4.y
                  + s_lut[(q8.x >> 16) & 0x0fu] * x0.z + s_lut[(q8.x >> 20) & 0x0fu] * x4.z
                  + s_lut[(q8.x >> 24) & 0x0fu] * x0.w + s_lut[(q8.x >> 28) & 0x0fu] * x4.w
                  + s_lut[ q8.y        & 0x0fu] * x1.x + s_lut[(q8.y >>  4) & 0x0fu] * x5.x
                  + s_lut[(q8.y >>  8) & 0x0fu] * x1.y + s_lut[(q8.y >> 12) & 0x0fu] * x5.y
                  + s_lut[(q8.y >> 16) & 0x0fu] * x1.z + s_lut[(q8.y >> 20) & 0x0fu] * x5.z
                  + s_lut[(q8.y >> 24) & 0x0fu] * x1.w + s_lut[(q8.y >> 28) & 0x0fu] * x5.w;
        sum += dl * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[local_r] = sum;
}
"#;

#[allow(dead_code)]
pub struct CudaBuffer {
    pub ptr: *mut core::ffi::c_void,
    pub host_ptr: *mut core::ffi::c_void,
    pub is_mapped: bool,
    pub len: usize,
}

unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

pub struct CudaBackend {
    api: CudaApi,
    pub info: CudaDeviceInfo,
    ctx: *mut core::ffi::c_void,
    is_primary_ctx: bool,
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

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    pub fn new(device_idx: i32) -> Result<Self, String> {
        let devs = enumerate_cuda_devices();
        let info = devs
            .into_iter()
            .find(|d| d.index == device_idx)
            .ok_or_else(|| format!("CUDA device {} not found", device_idx))?;
        let api = load_cuda_api()?;

        let mut ctx: *mut core::ffi::c_void = std::ptr::null_mut();
        let mut is_primary_ctx = false;
        unsafe {
            if let Some(set_flags) = api.primary_ctx_set_flags {
                let _ = set_flags(info.cu_dev, CU_CTX_MAP_HOST);
            }
            if let Some(retain) = api.primary_ctx_retain {
                if retain(&mut ctx, info.cu_dev) == 0 && !ctx.is_null() {
                    is_primary_ctx = true;
                }
            }
            if ctx.is_null() {
                if let Some(create) = api.ctx_create {
                    let rc = create(&mut ctx, CU_CTX_MAP_HOST, info.cu_dev);
                    if rc != 0 || ctx.is_null() {
                        return Err(format!("cuCtxCreate({}) failed: {}", info.cu_dev, rc));
                    }
                } else {
                    return Err("neither cuDevicePrimaryCtxRetain nor cuCtxCreate available".to_string());
                }
            }
            let rc = (api.ctx_set_current)(ctx);
            if rc != 0 {
                return Err(format!("cuCtxSetCurrent failed: {}", rc));
            }
        }

        let code = compile_or_load_cuda_src(info.cc_major, info.cc_minor, CUDA_KERNELS_SRC, "ferrum_cuda")?;
        let mut module: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (api.module_load)(&mut module, code.as_ptr() as *const core::ffi::c_void) };
        if rc != 0 {
            unsafe {
                if is_primary_ctx {
                    if let Some(rel) = api.primary_ctx_release { let _ = rel(info.cu_dev); }
                } else if let Some(dest) = api.ctx_destroy {
                    let _ = dest(ctx);
                }
            }
            return Err(format!("cuModuleLoadData failed for {}: {}", info.arch, rc));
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
                unsafe {
                    let _ = (api.module_unload)(module);
                    if is_primary_ctx {
                        if let Some(rel) = api.primary_ctx_release { let _ = rel(info.cu_dev); }
                    } else if let Some(dest) = api.ctx_destroy {
                        let _ = dest(ctx);
                    }
                }
                return Err(format!("cuModuleGetFunction({}) failed: {}", name, rc));
            }
            kernels.insert(qt, fn_ptr);
        }

        let mut stream: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (api.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING) };
        if rc != 0 {
            unsafe {
                let _ = (api.module_unload)(module);
                if is_primary_ctx {
                    if let Some(rel) = api.primary_ctx_release { let _ = rel(info.cu_dev); }
                } else if let Some(dest) = api.ctx_destroy {
                    let _ = dest(ctx);
                }
            }
            return Err(format!("cuStreamCreate failed: {}", rc));
        }

        let max_x = 65536usize;
        let max_y = 262144usize;
        let (mut x_dev, mut y_dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut x_host, mut y_host) = (std::ptr::null_mut(), std::ptr::null_mut());
        let (mut x_mapped_dev, mut y_mapped_dev) = (std::ptr::null_mut(), std::ptr::null_mut());
        let mut use_mapped = false;
        // On NVIDIA CUDA discrete GPUs, dedicated VRAM staging (`cuMemcpyHtoDAsync` on the
        // non-blocking stream) keeps `x` in on-die L2 / GDDR6 (~300..1000+ GB/s) instead of
        // fetching `x` across PCIe. Set FERRUM_CUDA_MAPPED=1 to opt into mapped host staging.
        let want_mapped = std::env::var("FERRUM_CUDA_MAPPED").ok().as_deref() == Some("1");
        let map_flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
        unsafe {
            if want_mapped {
                let xh_rc = (api.host_malloc)(&mut x_host, max_x * 4, map_flags);
                let yh_rc = (api.host_malloc)(&mut y_host, max_y * 4, map_flags);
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
            if x_host.is_null() && (api.host_malloc)(&mut x_host, max_x * 4, CU_MEMHOSTALLOC_PORTABLE) != 0 {
                return Err("CUDA x host staging allocation failed".to_string());
            }
            if y_host.is_null() && (api.host_malloc)(&mut y_host, max_y * 4, CU_MEMHOSTALLOC_PORTABLE) != 0 {
                return Err("CUDA y host staging allocation failed".to_string());
            }
            if !use_mapped
                && ((api.malloc)(&mut x_dev, max_x * 4) != 0
                    || (api.malloc)(&mut y_dev, max_y * 4) != 0)
            {
                return Err("CUDA scratch buffer allocation failed".to_string());
            }
        }

        Ok(Self {
            api,
            info,
            ctx,
            is_primary_ctx,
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

    #[inline]
    pub fn ensure_ctx(&self) {
        unsafe {
            let _ = (self.api.ctx_set_current)(self.ctx);
        }
    }

    pub fn free_vram(&self) -> u64 {
        self.ensure_ctx();
        let (mut free_b, mut total_b) = (0usize, 0usize);
        if unsafe { (self.api.mem_get_info)(&mut free_b, &mut total_b) } == 0 && free_b > 0 {
            free_b as u64
        } else {
            self.info.free_vram
        }
    }

    pub fn upload_buffer(&self, bytes: &[u8]) -> Result<CudaBuffer, String> {
        self.ensure_ctx();
        let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.malloc)(&mut ptr, bytes.len().max(16)) };
        if rc != 0 {
            return Err(format!("cuMemAlloc({} bytes) failed: {}", bytes.len(), rc));
        }
        if !bytes.is_empty() {
            let rc = unsafe {
                (self.api.memcpy_h2d_async)(
                    ptr,
                    bytes.as_ptr() as *const core::ffi::c_void,
                    bytes.len(),
                    self.stream,
                )
            };
            if rc != 0 {
                unsafe { let _ = (self.api.free)(ptr); }
                return Err(format!("cuMemcpyHtoDAsync failed: {}", rc));
            }
            let _ = unsafe { (self.api.stream_sync)(self.stream) };
        }
        Ok(CudaBuffer {
            ptr,
            host_ptr: std::ptr::null_mut(),
            is_mapped: false,
            len: bytes.len(),
        })
    }

    pub fn free_buffer(&self, buf: CudaBuffer) {
        self.ensure_ctx();
        if buf.is_mapped {
            if !buf.host_ptr.is_null() {
                unsafe { let _ = (self.api.host_free)(buf.host_ptr); }
            }
        } else if !buf.ptr.is_null() {
            unsafe { let _ = (self.api.free)(buf.ptr); }
        }
    }

    pub fn submit_gemv_async(
        &self,
        qtype: GgmlType,
        w_buf: &CudaBuffer,
        cols: usize,
        row_off: usize,
        row_count: usize,
        x: &[f32],
    ) -> Result<(), String> {
        if row_count == 0 {
            return Ok(());
        }
        if x.len() > self.max_x || row_count > self.max_y {
            return Err("CUDA GEMV exceeds scratch capacity".to_string());
        }
        let func = *self
            .kernels
            .get(&qtype)
            .ok_or_else(|| format!("CUDA kernel missing for {:?}", qtype))?;
        let _guard = self.io_lock.lock().unwrap();
        self.ensure_ctx();
        unsafe {
            let x_bytes = x.len() * 4;
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
            let (x_ptr, y_ptr) = if self.use_mapped {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                (self.x_mapped_dev, self.y_mapped_dev)
            } else {
                if (self.api.memcpy_h2d_async)(self.x_dev, self.x_host, x_bytes, self.stream) != 0 {
                    return Err("CUDA x H2D copy failed".to_string());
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
                grid_x, 1, 1,
                128u32, 1, 1,
                0,
                self.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != 0 {
                return Err(format!("cuLaunchKernel failed: {}", rc));
            }
            if !self.use_mapped
                && (self.api.memcpy_d2h_async)(self.y_host, self.y_dev, row_count * 4, self.stream) != 0
            {
                return Err("CUDA y D2H copy failed".to_string());
            }
        }
        Ok(())
    }

    pub fn submit_gemv_batch_async(
        &self,
        qtype: GgmlType,
        w_buf: &CudaBuffer,
        cols: usize,
        batches: &[(usize, usize)],
        x: &[f32],
    ) -> Result<(), String> {
        let total_rows: usize = batches.iter().map(|&(_, rc)| rc).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if x.len() > self.max_x || total_rows > self.max_y {
            return Err("CUDA batch GEMV exceeds scratch capacity".to_string());
        }
        let func = *self
            .kernels
            .get(&qtype)
            .ok_or_else(|| format!("CUDA kernel missing for {:?}", qtype))?;
        let _guard = self.io_lock.lock().unwrap();
        self.ensure_ctx();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
            let (x_ptr, y_base) = if self.use_mapped {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                (self.x_mapped_dev, self.y_mapped_dev)
            } else {
                if (self.api.memcpy_h2d_async)(self.x_dev, self.x_host, x.len() * 4, self.stream) != 0 {
                    return Err("CUDA batch x H2D copy failed".to_string());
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
                    grid_x, 1, 1,
                    128u32, 1, 1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                if rc != 0 {
                    return Err(format!("cuLaunchKernel batch failed: {}", rc));
                }
                y_off += row_count;
            }
            if !self.use_mapped
                && (self.api.memcpy_d2h_async)(self.y_host, self.y_dev, total_rows * 4, self.stream) != 0
            {
                return Err("CUDA batch y D2H copy failed".to_string());
            }
        }
        Ok(())
    }

    pub fn wait_gemv_async(&self, out: &mut [f32]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let _guard = self.io_lock.lock().unwrap();
        self.ensure_ctx();
        let rc = unsafe { (self.api.stream_sync)(self.stream) };
        if rc != 0 {
            return Err(format!("cuStreamSynchronize failed: {}", rc));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(self.y_host as *const f32, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    pub fn gemv(
        &self,
        qtype: GgmlType,
        w_buf: &CudaBuffer,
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
            .ok_or_else(|| format!("CUDA kernel missing for {:?}", qtype))?;
        let res = (|| {
            self.gemv(qtype, &buf, cols, 0, &x, &mut out)?;
            let _guard = self.io_lock.lock().unwrap();
            self.ensure_ctx();
            let grid_x = ((rows + 3) / 4) as u32;
            let t0 = std::time::Instant::now();
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), self.x_host as *mut f32, x.len());
                let (x_ptr, y_ptr) = if self.use_mapped {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    (self.x_mapped_dev, self.y_mapped_dev)
                } else {
                    let _ = (self.api.memcpy_h2d_async)(self.x_dev, self.x_host, x.len() * 4, self.stream);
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
                    let rc = (self.api.launch)(
                        func, grid_x, 1, 1, 128u32, 1, 1, 0, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
                    );
                    if rc != 0 {
                        return Err(format!("cuLaunchKernel bench failed: {}", rc));
                    }
                }
                if !self.use_mapped {
                    let _ = (self.api.memcpy_d2h_async)(self.y_host, self.y_dev, rows * 4, self.stream);
                }
                let rc = (self.api.stream_sync)(self.stream);
                if rc != 0 {
                    return Err(format!("cuStreamSynchronize bench failed: {}", rc));
                }
            }
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            Ok((weights.len() as f64 * iters as f64) / dt / 1e9)
        })();
        self.free_buffer(buf);
        res
    }
}

impl StreamGpuDevice for CudaBackend {
    fn backend_tag(&self) -> &'static str {
        "cuda"
    }

    fn set_device_active(&self) {
        self.ensure_ctx();
    }

    fn free_vram(&self) -> u64 {
        CudaBackend::free_vram(self)
    }

    fn total_vram(&self) -> u64 {
        self.info.total_vram
    }

    fn device_index(&self) -> i32 {
        self.info.index
    }

    fn raw_ctx_handle(&self) -> *mut core::ffi::c_void {
        self.ctx
    }

    fn try_enable_peer_access(&self, peer: &dyn StreamGpuDevice) -> bool {
        let p_idx = peer.device_index();
        if self.info.index == p_idx {
            return true;
        }
        let (Some(can_fn), Some(en_fn)) = (self.api.can_access_peer, self.api.ctx_enable_peer) else {
            return false;
        };
        let mut p_cu_dev = 0i32;
        if unsafe { (self.api.device_get)(&mut p_cu_dev, p_idx) } != 0 {
            return false;
        }
        let mut can = 0i32;
        if unsafe { can_fn(&mut can, self.info.cu_dev, p_cu_dev) } != 0 || can == 0 {
            return false;
        }
        let p_ctx = peer.raw_ctx_handle();
        if p_ctx.is_null() {
            return false;
        }
        self.ensure_ctx();
        let rc = unsafe { en_fn(p_ctx, 0) };
        rc == 0 || rc == 704
    }

    fn raw_alloc_mapped_portable(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String> {
        self.raw_alloc_mapped(bytes)
    }

    fn raw_host_to_dev_ptr(&self, host_ptr: *mut core::ffi::c_void) -> Result<*mut core::ffi::c_void, String> {
        self.ensure_ctx();
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "cuMemHostGetDevicePointer unavailable".to_string())?;
        let mut d: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { get_dp(&mut d, host_ptr, 0) };
        if rc != 0 || d.is_null() {
            return Err(format!("cuMemHostGetDevicePointer(peer) failed: {}", rc));
        }
        Ok(d)
    }

    fn raw_event_create_fast(&self) -> Option<*mut core::ffi::c_void> {
        self.ensure_ctx();
        let f = self.api.event_create?;
        let mut ev: *mut core::ffi::c_void = std::ptr::null_mut();
        if unsafe { f(&mut ev, CU_EVENT_DISABLE_TIMING) } == 0 && !ev.is_null() {
            Some(ev)
        } else {
            None
        }
    }

    fn raw_stream_wait_event(&self, ev: *mut core::ffi::c_void) -> i32 {
        if ev.is_null() {
            return 0;
        }
        if let Some(f) = self.api.stream_wait_event {
            self.ensure_ctx();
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
            return self.raw_d2d_async(dst, src, bytes);
        }
        if let Some(f) = self.api.memcpy_peer_async {
            let p_ctx = peer.raw_ctx_handle();
            if p_ctx.is_null() {
                return -1;
            }
            self.ensure_ctx();
            f(dst, self.ctx, src, p_ctx, bytes, self.stream)
        } else {
            -1
        }
    }

    fn compile_module_from_src(&self, src: &str, name: &str) -> Result<*mut core::ffi::c_void, String> {
        self.ensure_ctx();
        let code = compile_or_load_cuda_src(self.info.cc_major, self.info.cc_minor, src, name)?;
        let mut module: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.module_load)(&mut module, code.as_ptr() as *const core::ffi::c_void) };
        if rc != 0 {
            return Err(format!("cuModuleLoadData({}) failed for {}: {}", name, self.info.arch, rc));
        }
        Ok(module)
    }

    fn module_get_fn(&self, module: *mut core::ffi::c_void, fn_name: &str) -> Result<*mut core::ffi::c_void, String> {
        self.ensure_ctx();
        let cname = CString::new(fn_name).unwrap();
        let mut fn_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.module_get_fn)(&mut fn_ptr, module, cname.as_ptr()) };
        if rc != 0 {
            return Err(format!("cuModuleGetFunction({}) failed: {}", fn_name, rc));
        }
        Ok(fn_ptr)
    }

    fn module_unload(&self, module: *mut core::ffi::c_void) {
        if !module.is_null() {
            self.ensure_ctx();
            unsafe { let _ = (self.api.module_unload)(module); }
        }
    }

    fn upload_weight_auto(
        &self,
        bytes: &[u8],
        prefer_vram: bool,
        vram_remaining: &mut u64,
    ) -> Result<StreamWeightBuf, String> {
        self.ensure_ctx();
        let sz = bytes.len().max(16);
        if prefer_vram && (sz as u64) <= *vram_remaining {
            if let Ok(b) = self.upload_buffer(bytes) {
                *vram_remaining = vram_remaining.saturating_sub(sz as u64);
                return Ok(StreamWeightBuf {
                    ptr: b.ptr,
                    host_ptr: b.host_ptr,
                    is_mapped: b.is_mapped,
                    len: b.len,
                });
            }
        }
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "cuMemHostGetDevicePointer unavailable".to_string())?;
        let mut h_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
        let rc = unsafe { (self.api.host_malloc)(&mut h_ptr, sz, flags) };
        if rc != 0 || h_ptr.is_null() {
            return Err(format!("cuMemHostAlloc(mapped, {} bytes) failed: {}", sz, rc));
        }
        let mut d_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc2 = unsafe { get_dp(&mut d_ptr, h_ptr, 0) };
        if rc2 != 0 || d_ptr.is_null() {
            unsafe { let _ = (self.api.host_free)(h_ptr); }
            return Err(format!("cuMemHostGetDevicePointer failed: {}", rc2));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), h_ptr as *mut u8, bytes.len());
            if sz > bytes.len() {
                std::ptr::write_bytes((h_ptr as *mut u8).add(bytes.len()), 0, sz - bytes.len());
            }
        }
        Ok(StreamWeightBuf {
            ptr: d_ptr,
            host_ptr: h_ptr,
            is_mapped: true,
            len: bytes.len(),
        })
    }

    fn free_weight_buf(&self, buf: StreamWeightBuf) {
        self.ensure_ctx();
        if buf.is_mapped {
            if !buf.host_ptr.is_null() {
                unsafe { let _ = (self.api.host_free)(buf.host_ptr); }
            }
        } else if !buf.ptr.is_null() {
            unsafe { let _ = (self.api.free)(buf.ptr); }
        }
    }

    fn raw_alloc_dev(&self, bytes: usize) -> Result<*mut core::ffi::c_void, String> {
        self.ensure_ctx();
        let mut p: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (self.api.malloc)(&mut p, bytes.max(16)) };
        if rc != 0 || p.is_null() {
            return Err(format!("cuMemAlloc({}) failed: {}", bytes, rc));
        }
        Ok(p)
    }

    fn raw_free_dev(&self, ptr: *mut core::ffi::c_void) {
        if !ptr.is_null() {
            self.ensure_ctx();
            unsafe { let _ = (self.api.free)(ptr); }
        }
    }

    fn raw_alloc_mapped(&self, bytes: usize) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), String> {
        self.ensure_ctx();
        let get_dp = self
            .api
            .host_get_dev_ptr
            .ok_or_else(|| "cuMemHostGetDevicePointer unavailable".to_string())?;
        let mut h: *mut core::ffi::c_void = std::ptr::null_mut();
        let flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
        let rc = unsafe { (self.api.host_malloc)(&mut h, bytes.max(16), flags) };
        if rc != 0 || h.is_null() {
            return Err(format!("cuMemHostAlloc(mapped, {}) failed: {}", bytes, rc));
        }
        let mut d: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc2 = unsafe { get_dp(&mut d, h, 0) };
        if rc2 != 0 || d.is_null() {
            unsafe { let _ = (self.api.host_free)(h); }
            return Err(format!("cuMemHostGetDevicePointer failed: {}", rc2));
        }
        Ok((h, d))
    }

    fn raw_free_host(&self, ptr: *mut core::ffi::c_void) {
        if !ptr.is_null() {
            self.ensure_ctx();
            unsafe { let _ = (self.api.host_free)(ptr); }
        }
    }

    unsafe fn raw_h2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        if bytes == 0 {
            return 0;
        }
        (self.api.memcpy_h2d_async)(dst, src, bytes, self.stream)
    }

    unsafe fn raw_d2h_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        if bytes == 0 {
            return 0;
        }
        (self.api.memcpy_d2h_async)(dst, src, bytes, self.stream)
    }

    unsafe fn raw_d2d_async(&self, dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, bytes: usize) -> i32 {
        if bytes == 0 {
            return 0;
        }
        (self.api.memcpy_d2d_async)(dst, src, bytes, self.stream)
    }

    unsafe fn raw_memset_async(&self, dst: *mut core::ffi::c_void, val: i32, bytes: usize) -> i32 {
        if bytes == 0 {
            return 0;
        }
        if let Some(ms) = self.api.memset_d8_async {
            ms(dst, (val & 0xff) as u8, bytes, self.stream)
        } else {
            0
        }
    }

    fn raw_stream_sync(&self) -> Result<(), String> {
        self.ensure_ctx();
        let rc = unsafe { (self.api.stream_sync)(self.stream) };
        if rc != 0 {
            Err(format!("cuStreamSynchronize failed: {}", rc))
        } else {
            Ok(())
        }
    }

    unsafe fn raw_launch(
        &self,
        func: *mut core::ffi::c_void,
        gx: u32, gy: u32, gz: u32,
        bx: u32, by: u32, bz: u32,
        smem: u32,
        params: &mut [*mut core::ffi::c_void],
    ) -> i32 {
        (self.api.launch)(
            func, gx, gy, gz, bx, by, bz, smem, self.stream, params.as_mut_ptr(), std::ptr::null_mut(),
        )
    }

    fn raw_event_create(&self) -> Option<*mut core::ffi::c_void> {
        self.ensure_ctx();
        let f = self.api.event_create?;
        let mut ev: *mut core::ffi::c_void = std::ptr::null_mut();
        if unsafe { f(&mut ev, 0) } == 0 && !ev.is_null() {
            Some(ev)
        } else {
            None
        }
    }

    fn raw_event_record(&self, ev: *mut core::ffi::c_void) {
        if let Some(f) = self.api.event_record {
            unsafe { let _ = f(ev, self.stream); }
        }
    }

    fn raw_event_sync(&self, ev: *mut core::ffi::c_void) {
        if !ev.is_null() {
            if let Some(sync) = self.api.event_sync {
                self.ensure_ctx();
                unsafe { let _ = sync(ev); }
            }
        }
    }

    fn raw_event_elapsed_ms(&self, start: *mut core::ffi::c_void, end: *mut core::ffi::c_void) -> f32 {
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

    fn raw_event_destroy(&self, ev: *mut core::ffi::c_void) {
        if let Some(f) = self.api.event_destroy {
            self.ensure_ctx();
            unsafe { let _ = f(ev); }
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        self.ensure_ctx();
        unsafe {
            if !self.x_dev.is_null() { let _ = (self.api.free)(self.x_dev); }
            if !self.y_dev.is_null() { let _ = (self.api.free)(self.y_dev); }
            if !self.x_host.is_null() { let _ = (self.api.host_free)(self.x_host); }
            if !self.y_host.is_null() { let _ = (self.api.host_free)(self.y_host); }
            if !self.stream.is_null() { let _ = (self.api.stream_destroy)(self.stream); }
            if !self.module.is_null() { let _ = (self.api.module_unload)(self.module); }
            if self.is_primary_ctx {
                if let Some(rel) = self.api.primary_ctx_release {
                    let _ = rel(self.info.cu_dev);
                }
            } else if !self.ctx.is_null() {
                if let Some(dest) = self.api.ctx_destroy {
                    let _ = dest(self.ctx);
                }
            }
        }
    }
}

fn ensure_nul_terminated_ptx(mut bytes: Vec<u8>) -> Vec<u8> {
    if !bytes.starts_with(b"\x7fELF") && bytes.last() != Some(&0u8) {
        bytes.push(0u8);
    }
    bytes
}

fn arch_stepdown_list(cc: i32) -> Vec<(bool, i32)> {
    // First attempt native SASS CUBIN (`sm_XX`), then forward-compatible PTX (`compute_XX`)
    // stepping down if NVRTC is older than the installed GPU driver.
    let mut out = vec![(true, cc), (false, cc)];
    for fallback in [120, 100, 90, 89, 86, 80, 75, 70, 61, 52] {
        if fallback < cc {
            out.push((false, fallback));
        }
    }
    out
}

fn compile_via_nvcc_cli(cc: i32, src: &str, tag: &str, ptx_cache: &Path) -> Result<Vec<u8>, String> {
    let mut nvcc_cands: Vec<PathBuf> = Vec::new();
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(cp) = std::env::var(var) {
            #[cfg(windows)]
            nvcc_cands.push(PathBuf::from(cp).join("bin").join("nvcc.exe"));
            #[cfg(unix)]
            nvcc_cands.push(PathBuf::from(cp).join("bin").join("nvcc"));
        }
    }
    #[cfg(windows)]
    nvcc_cands.push(PathBuf::from("nvcc.exe"));
    #[cfg(unix)]
    {
        nvcc_cands.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
        nvcc_cands.push(PathBuf::from("nvcc"));
    }

    let tmp_cu = cache_dir().join(format!("{}_tmp_{}.cu", tag, std::process::id()));
    let tmp_ptx = cache_dir().join(format!("{}_tmp_{}.ptx", tag, std::process::id()));
    std::fs::write(&tmp_cu, src).map_err(|e| format!("failed to stage .cu for nvcc: {}", e))?;

    let mut last_err = "nvcc not found".to_string();
    for nvcc in &nvcc_cands {
        for &(_, arch_cc) in arch_stepdown_list(cc).iter().filter(|(is_sm, _)| !*is_sm) {
            let mut cmd = headless_command(nvcc.to_string_lossy().as_ref());
            cmd.arg("--ptx")
                .arg("-O3")
                .arg("--use_fast_math")
                .arg(format!("-arch=compute_{}", arch_cc))
                .arg(&tmp_cu)
                .arg("-o")
                .arg(&tmp_ptx);
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    if let Ok(bytes) = std::fs::read(&tmp_ptx) {
                        if !bytes.is_empty() {
                            let _ = std::fs::remove_file(&tmp_cu);
                            let _ = std::fs::remove_file(&tmp_ptx);
                            let ptx = ensure_nul_terminated_ptx(bytes);
                            let _ = std::fs::write(ptx_cache, &ptx);
                            return Ok(ptx);
                        }
                    }
                } else {
                    last_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                }
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_cu);
    let _ = std::fs::remove_file(&tmp_ptx);
    Err(last_err)
}

pub fn compile_or_load_cuda_src(cc_major: i32, cc_minor: i32, src: &str, tag: &str) -> Result<Vec<u8>, String> {
    let cc = (cc_major.max(5) * 10 + cc_minor.max(0)).max(52);
    let mut hash = 14695981039346656037u64;
    for b in src.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(1099511628211);
    }
    let cubin_cache = cache_dir().join(format!("{}_sm_{}_{:016x}.cubin", tag, cc, hash));
    if let Ok(bytes) = std::fs::read(&cubin_cache) {
        if bytes.len() > 4 && bytes.starts_with(b"\x7fELF") {
            return Ok(bytes);
        }
    }
    let ptx_cache = cache_dir().join(format!("{}_sm_{}_{:016x}.ptx", tag, cc, hash));
    if let Ok(bytes) = std::fs::read(&ptx_cache) {
        if !bytes.is_empty() {
            return Ok(ensure_nul_terminated_ptx(bytes));
        }
    }

    let rtc = match load_nvrtc_api() {
        Ok(r) => r,
        Err(nvrtc_err) => {
            return compile_via_nvcc_cli(cc, src, tag, &ptx_cache).map_err(|nvcc_err| {
                format!("CUDA JIT unavailable (NVRTC: {}; nvcc: {})", nvrtc_err, nvcc_err)
            });
        }
    };

    let csrc = CString::new(src).unwrap();
    let cname = CString::new(format!("{}.cu", tag)).unwrap();
    let fm_opt = CString::new("--use_fast_math").unwrap();
    let mut last_log = String::new();

    for (use_sm, target_cc) in arch_stepdown_list(cc) {
        if use_sm && (rtc.get_cubin_size.is_none() || rtc.get_cubin.is_none()) {
            continue;
        }
        unsafe {
            let mut prog: *mut core::ffi::c_void = std::ptr::null_mut();
            if (rtc.create_prog)(
                &mut prog,
                csrc.as_ptr(),
                cname.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            ) != 0
            {
                return Err("nvrtcCreateProgram failed".to_string());
            }
            let arch_str = if use_sm {
                format!("--gpu-architecture=sm_{}", target_cc)
            } else {
                format!("--gpu-architecture=compute_{}", target_cc)
            };
            let arch_opt = CString::new(arch_str).unwrap();
            let opts = [arch_opt.as_ptr(), fm_opt.as_ptr()];
            let comp_rc = (rtc.compile_prog)(prog, opts.len() as i32, opts.as_ptr());
            if comp_rc != 0 {
                let mut log_sz = 0usize;
                let _ = (rtc.get_log_size)(prog, &mut log_sz);
                if log_sz > 1 {
                    let mut log_buf = vec![0u8; log_sz];
                    let _ = (rtc.get_log)(prog, log_buf.as_mut_ptr() as *mut core::ffi::c_char);
                    last_log = String::from_utf8_lossy(&log_buf).trim_end_matches('\0').trim().to_string();
                } else {
                    last_log = format!("rc={}", comp_rc);
                }
                let _ = (rtc.destroy_prog)(&mut prog);
                continue;
            }

            if use_sm {
                if let (Some(sz_fn), Some(get_fn)) = (rtc.get_cubin_size, rtc.get_cubin) {
                    let mut cubin_sz = 0usize;
                    if sz_fn(prog, &mut cubin_sz) == 0 && cubin_sz > 4 {
                        let mut cubin = vec![0u8; cubin_sz];
                        if get_fn(prog, cubin.as_mut_ptr() as *mut core::ffi::c_char) == 0
                            && cubin.starts_with(b"\x7fELF")
                        {
                            let _ = (rtc.destroy_prog)(&mut prog);
                            let _ = std::fs::write(&cubin_cache, &cubin);
                            return Ok(cubin);
                        }
                    }
                }
            }

            let mut ptx_sz = 0usize;
            if (rtc.get_ptx_size)(prog, &mut ptx_sz) == 0 && ptx_sz > 1 {
                let mut ptx = vec![0u8; ptx_sz];
                if (rtc.get_ptx)(prog, ptx.as_mut_ptr() as *mut core::ffi::c_char) == 0 {
                    let _ = (rtc.destroy_prog)(&mut prog);
                    let ptx = ensure_nul_terminated_ptx(ptx);
                    let _ = std::fs::write(&ptx_cache, &ptx);
                    return Ok(ptx);
                }
            }
            let _ = (rtc.destroy_prog)(&mut prog);
        }
    }

    Err(format!(
        "nvrtcCompileProgram failed for sm_{}: {}",
        cc,
        if last_log.is_empty() { "no PTX/CUBIN emitted" } else { &last_log }
    ))
}
