//! Cross-platform OS primitives (zero external crates):
//! - Read-only memory-mapped files (`MmapFile`) with OS prefetch hints
//! - Dynamic shared library loading (`DynLib`) with altered DLL search path on Windows
//! - Safe helpers for CPU parallelism and cache directories

use std::ffi::CString;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::OnceLock;

pub fn cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1)
}

pub fn cache_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(p) = std::env::var("LOCALAPPDATA") {
            let d = PathBuf::from(p).join("ferrum").join("cache");
            let _ = std::fs::create_dir_all(&d);
            return d;
        }
    }
    #[cfg(unix)]
    {
        if let Ok(p) = std::env::var("XDG_CACHE_HOME") {
            let d = PathBuf::from(p).join("ferrum");
            let _ = std::fs::create_dir_all(&d);
            return d;
        }
        if let Ok(p) = std::env::var("HOME") {
            let d = PathBuf::from(p).join(".cache").join("ferrum");
            let _ = std::fs::create_dir_all(&d);
            return d;
        }
    }
    let d = std::env::temp_dir().join("ferrum-cache");
    let _ = std::fs::create_dir_all(&d);
    d
}

// ---------------------------------------------------------------------------
// Read-only memory-mapped file
// ---------------------------------------------------------------------------

pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    file_handle: *mut core::ffi::c_void,
    #[cfg(windows)]
    map_handle: *mut core::ffi::c_void,
    #[cfg(unix)]
    _fd: i32,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        #[cfg(windows)]
        {
            Self::open_win(p)
        }
        #[cfg(unix)]
        {
            Self::open_unix(p)
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[allow(dead_code)]
    pub fn prefetch_range(&self, offset: usize, len: usize) {
        self.prefetch_ranges(&[(offset, len)]);
    }

    pub fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
        if ranges.is_empty() || self.ptr.is_null() || self.len == 0 {
            return;
        }
        #[cfg(unix)]
        unsafe {
            let page = 4096usize;
            for &(offset, len) in ranges {
                if len == 0 || offset >= self.len {
                    continue;
                }
                let clamped = len.min(self.len - offset);
                let aligned_off = offset & !(page - 1);
                let adj_len = clamped + (offset - aligned_off);
                let addr = self.ptr.add(aligned_off) as *mut core::ffi::c_void;
                // MADV_WILLNEED = 3 on Linux/BSD/macOS
                let _ = madvise(addr, adj_len, 3);
            }
        }
        #[cfg(windows)]
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Win32MemoryRangeEntry {
                virtual_address: *mut core::ffi::c_void,
                number_of_bytes: usize,
            }
            type FnPrefetchVirtualMemory = unsafe extern "system" fn(
                *mut core::ffi::c_void,
                usize,
                *const Win32MemoryRangeEntry,
                u32,
            ) -> i32;
            static PREFETCH_FN: OnceLock<Option<FnPrefetchVirtualMemory>> = OnceLock::new();
            let Some(func) = *PREFETCH_FN.get_or_init(|| {
                DynLib::open("kernel32.dll").ok().and_then(|lib| {
                    // Keep kernel32 resident for process lifetime.
                    let sym = lib.raw_sym("PrefetchVirtualMemory").ok()?;
                    std::mem::forget(lib);
                    Some(unsafe { std::mem::transmute::<_, FnPrefetchVirtualMemory>(sym) })
                })
            }) else {
                return;
            };
            let mut entries = [Win32MemoryRangeEntry {
                virtual_address: std::ptr::null_mut(),
                number_of_bytes: 0,
            }; 64];
            let mut count = 0usize;
            for &(offset, len) in ranges {
                if len == 0 || offset >= self.len {
                    continue;
                }
                let clamped = len.min(self.len - offset);
                entries[count] = Win32MemoryRangeEntry {
                    virtual_address: unsafe { self.ptr.add(offset) as *mut core::ffi::c_void },
                    number_of_bytes: clamped,
                };
                count += 1;
                if count == entries.len() {
                    unsafe {
                        let _ = func(GetCurrentProcess(), count, entries.as_ptr(), 0);
                    }
                    count = 0;
                }
            }
            if count > 0 {
                unsafe {
                    let _ = func(GetCurrentProcess(), count, entries.as_ptr(), 0);
                }
            }
        }
    }

    #[cfg(windows)]
    fn open_win(path: &Path) -> Result<Self, String> {
        use std::os::windows::ffi::OsStrExt;
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        const FILE_SHARE_WRITE: u32 = 0x0000_0002;
        const OPEN_EXISTING: u32 = 3;
        const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
        const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x04;
        let invalid = (-1isize) as *mut core::ffi::c_void;

        unsafe {
            let fh = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
                std::ptr::null_mut(),
            );
            if fh.is_null() || fh == invalid {
                return Err(format!("CreateFileW failed for {}: os err {}", path.display(), GetLastError()));
            }
            let mut size: i64 = 0;
            if GetFileSizeEx(fh, &mut size) == 0 || size < 0 {
                let err = GetLastError();
                CloseHandle(fh);
                return Err(format!("GetFileSizeEx failed for {}: os err {}", path.display(), err));
            }
            if size == 0 {
                return Ok(Self {
                    ptr: std::ptr::null(),
                    len: 0,
                    file_handle: fh,
                    map_handle: std::ptr::null_mut(),
                });
            }
            let mh = CreateFileMappingW(fh, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null());
            if mh.is_null() {
                let err = GetLastError();
                CloseHandle(fh);
                return Err(format!("CreateFileMappingW failed for {}: os err {}", path.display(), err));
            }
            let ptr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
            if ptr.is_null() {
                let err = GetLastError();
                CloseHandle(mh);
                CloseHandle(fh);
                return Err(format!("MapViewOfFile failed for {}: os err {}", path.display(), err));
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len: size as usize,
                file_handle: fh,
                map_handle: mh,
            })
        }
    }

    #[cfg(unix)]
    fn open_unix(path: &Path) -> Result<Self, String> {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::io::IntoRawFd;
        let file = std::fs::File::open(path)
            .map_err(|e| format!("open {} failed: {}", path.display(), e))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("stat {} failed: {}", path.display(), e))?;
        let len = meta.len() as usize;
        let _ = path.as_os_str().as_bytes();
        let fd = file.into_raw_fd();
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null(),
                len: 0,
                _fd: fd,
            });
        }
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MAP_FAILED: *mut core::ffi::c_void = (!0usize) as *mut core::ffi::c_void;
        unsafe {
            let ptr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0);
            if ptr == MAP_FAILED || ptr.is_null() {
                close(fd);
                return Err(format!("mmap failed for {} ({} bytes)", path.display(), len));
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
                _fd: fd,
            })
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            if !self.ptr.is_null() {
                UnmapViewOfFile(self.ptr as *const core::ffi::c_void);
            }
            if !self.map_handle.is_null() {
                CloseHandle(self.map_handle);
            }
            if !self.file_handle.is_null() {
                CloseHandle(self.file_handle);
            }
        }
        #[cfg(unix)]
        unsafe {
            if !self.ptr.is_null() && self.len > 0 {
                munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
            if self._fd >= 0 {
                close(self._fd);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic shared library loader
// ---------------------------------------------------------------------------

pub struct DynLib {
    handle: *mut core::ffi::c_void,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    pub fn open(name_or_path: &str) -> Result<Self, String> {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let p = Path::new(name_or_path);
            let mut wide: Vec<u16> = p.as_os_str().encode_wide().collect();
            wide.push(0);
            const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
            unsafe {
                let h = if p.is_absolute() {
                    if let Some(parent) = p.parent() {
                        let mut dir_w: Vec<u16> = parent.as_os_str().encode_wide().collect();
                        dir_w.push(0);
                        SetDllDirectoryW(dir_w.as_ptr());
                    }
                    LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH)
                } else {
                    LoadLibraryW(wide.as_ptr())
                };
                if h.is_null() {
                    return Err(format!("LoadLibrary({}) failed: err {}", name_or_path, GetLastError()));
                }
                Ok(Self { handle: h })
            }
        }
        #[cfg(unix)]
        {
            let c = CString::new(name_or_path).map_err(|_| "invalid library name".to_string())?;
            const RTLD_NOW: i32 = 2;
            const RTLD_LOCAL: i32 = 0;
            unsafe {
                let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
                if h.is_null() {
                    let err_p = dlerror();
                    let msg = if err_p.is_null() {
                        "unknown dlopen error".to_string()
                    } else {
                        std::ffi::CStr::from_ptr(err_p).to_string_lossy().into_owned()
                    };
                    return Err(format!("dlopen({}) failed: {}", name_or_path, msg));
                }
                Ok(Self { handle: h })
            }
        }
    }

    pub fn raw_sym(&self, name: &str) -> Result<*mut core::ffi::c_void, String> {
        let c = CString::new(name).map_err(|_| format!("invalid symbol {}", name))?;
        #[cfg(windows)]
        unsafe {
            let p = GetProcAddress(self.handle, c.as_ptr());
            if p.is_null() {
                return Err(format!("missing symbol {}", name));
            }
            Ok(p)
        }
        #[cfg(unix)]
        unsafe {
            let p = dlsym(self.handle, c.as_ptr());
            if p.is_null() {
                return Err(format!("missing symbol {}", name));
            }
            Ok(p)
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        #[cfg(windows)]
        unsafe {
            let _ = FreeLibrary(self.handle);
        }
        #[cfg(unix)]
        unsafe {
            let _ = dlclose(self.handle);
        }
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *const core::ffi::c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut core::ffi::c_void,
    ) -> *mut core::ffi::c_void;
    fn GetFileSizeEx(h_file: *mut core::ffi::c_void, lp_file_size: *mut i64) -> i32;
    fn CreateFileMappingW(
        h_file: *mut core::ffi::c_void,
        lp_attributes: *const core::ffi::c_void,
        fl_protect: u32,
        dw_max_high: u32,
        dw_max_low: u32,
        lp_name: *const u16,
    ) -> *mut core::ffi::c_void;
    fn MapViewOfFile(
        h_mapping: *mut core::ffi::c_void,
        dw_desired_access: u32,
        dw_off_high: u32,
        dw_off_low: u32,
        dw_bytes: usize,
    ) -> *mut core::ffi::c_void;
    fn UnmapViewOfFile(lp_base_address: *const core::ffi::c_void) -> i32;
    fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
    fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut core::ffi::c_void;
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut core::ffi::c_void,
        dw_flags: u32,
    ) -> *mut core::ffi::c_void;
    fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
    fn GetProcAddress(
        h_module: *mut core::ffi::c_void,
        lp_proc_name: *const core::ffi::c_char,
    ) -> *mut core::ffi::c_void;
    fn FreeLibrary(h_lib_module: *mut core::ffi::c_void) -> i32;
    fn GetCurrentProcess() -> *mut core::ffi::c_void;
    fn GetLastError() -> u32;
}

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
    fn close(fd: i32) -> i32;
    fn dlopen(filename: *const core::ffi::c_char, flags: i32) -> *mut core::ffi::c_void;
    fn dlsym(handle: *mut core::ffi::c_void, symbol: *const core::ffi::c_char) -> *mut core::ffi::c_void;
    fn dlclose(handle: *mut core::ffi::c_void) -> i32;
    fn dlerror() -> *const core::ffi::c_char;
}

// ---------------------------------------------------------------------------
// Zero-crate OS CSPRNG (Windows BCryptGenRandom / Unix /dev/urandom)
// ---------------------------------------------------------------------------

pub fn fill_csprng(buf: &mut [u8]) -> Result<(), String> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        type BCryptGenRandomFn = unsafe extern "system" fn(
            *mut core::ffi::c_void,
            *mut u8,
            u32,
            u32,
        ) -> i32;
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let lib = DynLib::open("bcrypt.dll")?;
        let sym = lib.raw_sym("BCryptGenRandom")?;
        let func: BCryptGenRandomFn = unsafe { std::mem::transmute(sym) };
        let status = unsafe {
            func(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len().min(u32::MAX as usize) as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(format!("BCryptGenRandom failed: NTSTATUS 0x{:08x}", status as u32));
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("open /dev/urandom failed: {}", e))?;
        f.read_exact(buf)
            .map_err(|e| format!("read /dev/urandom failed: {}", e))
    }
}

/// Generate a 160-bit CSPRNG API key formatted as `fk-<40 lowercase hex chars>`.
pub fn generate_api_key() -> Result<String, String> {
    let mut raw = [0u8; 20];
    fill_csprng(&mut raw)?;
    let mut out = String::with_capacity(43);
    out.push_str("fk-");
    for b in raw {
        out.push_str(&format!("{:02x}", b));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Zero-dependency OS host metrics & non-blocking console input for `ferrum tui`
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct HostMetrics {
    pub cpu_pct: Option<f64>,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub proc_rss_mb: u64,
    pub drm_gpu_pct: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct SysSnapshot {
    pub cpu_total: Option<f64>,
    pub cores: Vec<f64>,
    pub ram_total: Option<f64>,
    pub ram_avail: Option<f64>,
    pub ram_load: Option<f64>,
    pub committed_pct: Option<f64>,
    pub ferrum_pid: Option<u32>,
    pub ferrum_ws: Option<f64>,
    pub ferrum_private: Option<f64>,
    pub ferrum_cpu: Option<f64>,
    pub ferrum_elapsed: Option<f64>,
    pub gpu_util: Option<f64>,
    pub vram_ded: Option<f64>,
    pub vram_shared: Option<f64>,
    pub vram_total: Option<f64>,
    pub disk_r: Option<f64>,
    pub disk_w: Option<f64>,
    pub net_bps: Option<f64>,
    pub cpu_temp: Option<f64>,
    pub gpu_temp: Option<f64>,
    pub gpu_power: Option<f64>,
    pub gpu_fan: Option<f64>,
    pub temp_note: String,
    pub self_rss_mb: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleKey {
    Char(char),
    Enter,
    Esc,
    Backspace,
    Tab,
    Up,
    Down,
    PageUp,
    PageDown,
    CtrlC,
}

#[derive(Default)]
#[allow(dead_code)]
pub struct CpuTracker {
    prev_idle: u64,
    prev_total: u64,
    primed: bool,
}

#[allow(dead_code)]
impl CpuTracker {
    pub fn sample(&mut self) -> HostMetrics {
        let mut hm = HostMetrics::default();
        #[cfg(windows)]
        unsafe {
            #[repr(C)]
            struct MemoryStatusEx {
                dw_length: u32,
                dw_memory_load: u32,
                ull_total_phys: u64,
                ull_avail_phys: u64,
                ull_total_page_file: u64,
                ull_avail_page_file: u64,
                ull_total_virtual: u64,
                ull_avail_virtual: u64,
                ull_avail_extended_virtual: u64,
            }
            #[repr(C)]
            struct FileTime {
                dw_low: u32,
                dw_high: u32,
            }
            #[repr(C)]
            struct ProcessMemoryCounters {
                cb: u32,
                page_fault_count: u32,
                peak_working_set_size: usize,
                working_set_size: usize,
                quota_peak_paged_pool_usage: usize,
                quota_paged_pool_usage: usize,
                quota_peak_non_paged_pool_usage: usize,
                quota_non_paged_pool_usage: usize,
                pagefile_usage: usize,
                peak_pagefile_usage: usize,
            }
            #[link(name = "kernel32")]
            extern "system" {
                fn GlobalMemoryStatusEx(lp: *mut MemoryStatusEx) -> i32;
                fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn K32GetProcessMemoryInfo(
                    proc_h: *mut core::ffi::c_void,
                    counters: *mut ProcessMemoryCounters,
                    cb: u32,
                ) -> i32;
            }
            let mut ms = MemoryStatusEx {
                dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
                dw_memory_load: 0,
                ull_total_phys: 0,
                ull_avail_phys: 0,
                ull_total_page_file: 0,
                ull_avail_page_file: 0,
                ull_total_virtual: 0,
                ull_avail_virtual: 0,
                ull_avail_extended_virtual: 0,
            };
            if GlobalMemoryStatusEx(&mut ms) != 0 {
                hm.ram_total_mb = ms.ull_total_phys / (1024 * 1024);
                hm.ram_used_mb = ms.ull_total_phys.saturating_sub(ms.ull_avail_phys) / (1024 * 1024);
            }
            let mut ft_i = FileTime { dw_low: 0, dw_high: 0 };
            let mut ft_k = FileTime { dw_low: 0, dw_high: 0 };
            let mut ft_u = FileTime { dw_low: 0, dw_high: 0 };
            if GetSystemTimes(&mut ft_i, &mut ft_k, &mut ft_u) != 0 {
                let idle = ((ft_i.dw_high as u64) << 32) | (ft_i.dw_low as u64);
                let kern = ((ft_k.dw_high as u64) << 32) | (ft_k.dw_low as u64);
                let user = ((ft_u.dw_high as u64) << 32) | (ft_u.dw_low as u64);
                let total = kern.saturating_add(user);
                if self.primed && total > self.prev_total {
                    let dt = (total - self.prev_total) as f64;
                    let di = idle.saturating_sub(self.prev_idle) as f64;
                    hm.cpu_pct = Some(((dt - di).max(0.0) * 100.0 / dt).clamp(0.0, 100.0));
                }
                self.prev_idle = idle;
                self.prev_total = total;
                self.primed = true;
            }
            let mut pmc: ProcessMemoryCounters = std::mem::zeroed();
            pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
            if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
                hm.proc_rss_mb = (pmc.working_set_size as u64) / (1024 * 1024);
            }
        }
        #[cfg(unix)]
        {
            if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
                let mut tot_kb = 0u64;
                let mut avail_kb = 0u64;
                for ln in txt.lines() {
                    if let Some(rest) = ln.strip_prefix("MemTotal:") {
                        tot_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    } else if let Some(rest) = ln.strip_prefix("MemAvailable:") {
                        avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                    }
                }
                hm.ram_total_mb = tot_kb / 1024;
                hm.ram_used_mb = tot_kb.saturating_sub(avail_kb) / 1024;
            }
            if let Ok(txt) = std::fs::read_to_string("/proc/stat") {
                if let Some(first) = txt.lines().next() {
                    let vals: Vec<u64> = first
                        .split_whitespace()
                        .skip(1)
                        .filter_map(|s| s.parse::<u64>().ok())
                        .collect();
                    if vals.len() >= 4 {
                        let idle = vals[3].saturating_add(vals.get(4).copied().unwrap_or(0));
                        let total: u64 = vals.iter().sum();
                        if self.primed && total > self.prev_total {
                            let dt = (total - self.prev_total) as f64;
                            let di = idle.saturating_sub(self.prev_idle) as f64;
                            hm.cpu_pct = Some(((dt - di).max(0.0) * 100.0 / dt).clamp(0.0, 100.0));
                        }
                        self.prev_idle = idle;
                        self.prev_total = total;
                        self.primed = true;
                    }
                }
            }
            if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
                for ln in txt.lines() {
                    if let Some(rest) = ln.strip_prefix("VmRSS:") {
                        let kb = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                        hm.proc_rss_mb = kb / 1024;
                        break;
                    }
                }
            }
            if let Ok(rd) = std::fs::read_dir("/sys/class/drm") {
                for ent in rd.flatten() {
                    let name = ent.file_name().to_string_lossy().into_owned();
                    if name.starts_with("card") && !name.contains('-') {
                        let bp = ent.path().join("device").join("gpu_busy_percent");
                        if let Ok(s) = std::fs::read_to_string(bp) {
                            if let Ok(v) = s.trim().parse::<f64>() {
                                hm.drm_gpu_pct = Some(v.clamp(0.0, 100.0));
                                break;
                            }
                        }
                    }
                }
            }
        }
        hm
    }
}

// ---------- Zero-subprocess full OS hardware collector ----------

#[cfg(windows)]
mod win_pdh {
    use super::{DynLib, SysSnapshot};
    use std::collections::HashMap;
    use std::os::windows::ffi::OsStrExt;

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        double_value: f64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *const u16,
        fmt_value: PdhFmtCounterValue,
    }

    type FnOpenQuery = unsafe extern "system" fn(*const u16, usize, *mut *mut core::ffi::c_void) -> i32;
    type FnAddCounter = unsafe extern "system" fn(
        *mut core::ffi::c_void,
        *const u16,
        usize,
        *mut *mut core::ffi::c_void,
    ) -> i32;
    type FnCollect = unsafe extern "system" fn(*mut core::ffi::c_void) -> i32;
    type FnGetValue = unsafe extern "system" fn(
        *mut core::ffi::c_void,
        u32,
        *mut u32,
        *mut PdhFmtCounterValue,
    ) -> i32;
    type FnGetArray = unsafe extern "system" fn(
        *mut core::ffi::c_void,
        u32,
        *mut u32,
        *mut u32,
        *mut u8,
    ) -> i32;
    type FnCloseQuery = unsafe extern "system" fn(*mut core::ffi::c_void) -> i32;

    fn wide_z(s: &str) -> Vec<u16> {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    unsafe fn ptr_to_string(p: *const u16) -> String {
        if p.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        while *p.add(len) != 0 {
            len += 1;
            if len > 512 {
                break;
            }
        }
        let slice = std::slice::from_raw_parts(p, len);
        String::from_utf16_lossy(slice)
    }

    pub struct PdhCollector {
        _lib: Option<DynLib>,
        fn_open: Option<FnOpenQuery>,
        fn_add: Option<FnAddCounter>,
        fn_collect: Option<FnCollect>,
        fn_val: Option<FnGetValue>,
        fn_arr: Option<FnGetArray>,
        fn_close: Option<FnCloseQuery>,
        query: *mut core::ffi::c_void,
        gpu_pid: Option<u32>,
        singles: HashMap<&'static str, *mut core::ffi::c_void>,
        arrays: HashMap<&'static str, *mut core::ffi::c_void>,
        fallback_cpu: super::CpuTracker,
        n_cpu: f64,
        last_heavy_instant: Option<std::time::Instant>,
        cached_heavy: Option<SysSnapshot>,
    }

    unsafe impl Send for PdhCollector {}

    impl Default for PdhCollector {
        fn default() -> Self {
            let n_cpu = super::cpu_threads().max(1) as f64;
            let (lib, fo, fa, fc, fv, far, fcl) = match DynLib::open("pdh.dll") {
                Ok(l) => unsafe {
                    let fo = l.raw_sym("PdhOpenQueryW").ok().map(|p| std::mem::transmute(p));
                    let fa = l.raw_sym("PdhAddEnglishCounterW").ok().map(|p| std::mem::transmute(p));
                    let fc = l.raw_sym("PdhCollectQueryData").ok().map(|p| std::mem::transmute(p));
                    let fv = l.raw_sym("PdhGetFormattedCounterValue").ok().map(|p| std::mem::transmute(p));
                    let far = l.raw_sym("PdhGetFormattedCounterArrayW").ok().map(|p| std::mem::transmute(p));
                    let fcl = l.raw_sym("PdhCloseQuery").ok().map(|p| std::mem::transmute(p));
                    (Some(l), fo, fa, fc, fv, far, fcl)
                },
                Err(_) => (None, None, None, None, None, None, None),
            };
            Self {
                _lib: lib,
                fn_open: fo,
                fn_add: fa,
                fn_collect: fc,
                fn_val: fv,
                fn_arr: far,
                fn_close: fcl,
                query: std::ptr::null_mut(),
                gpu_pid: None,
                singles: HashMap::new(),
                arrays: HashMap::new(),
                fallback_cpu: super::CpuTracker::default(),
                n_cpu,
                last_heavy_instant: None,
                cached_heavy: None,
            }
        }
    }

    impl PdhCollector {
        fn close_query(&mut self) {
            if !self.query.is_null() {
                if let Some(fcl) = self.fn_close {
                    unsafe {
                        let _ = fcl(self.query);
                    }
                }
                self.query = std::ptr::null_mut();
            }
            self.singles.clear();
            self.arrays.clear();
        }

        fn open_query(&mut self, gpu_pid: Option<u32>) {
            self.close_query();
            let (Some(fo), Some(fa), Some(fc)) = (self.fn_open, self.fn_add, self.fn_collect) else {
                return;
            };
            let mut q: *mut core::ffi::c_void = std::ptr::null_mut();
            if unsafe { fo(std::ptr::null(), 0, &mut q) } != 0 || q.is_null() {
                return;
            }
            self.query = q;
            self.gpu_pid = gpu_pid;

            let single_defs: [(&'static str, &str); 4] = [
                ("cpu_total", r"\Processor(_Total)\% Processor Time"),
                ("committed_pct", r"\Memory\% Committed Bytes In Use"),
                ("disk_r", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"),
                ("disk_w", r"\PhysicalDisk(_Total)\Disk Write Bytes/sec"),
            ];
            for (k, path) in single_defs {
                let w = wide_z(path);
                let mut h: *mut core::ffi::c_void = std::ptr::null_mut();
                if unsafe { fa(q, w.as_ptr(), 0, &mut h) } == 0 && !h.is_null() {
                    self.singles.insert(k, h);
                }
            }
            let gpu_path = if let Some(pid) = gpu_pid {
                format!(r"\GPU Engine(pid_{}_*)\Utilization Percentage", pid)
            } else {
                r"\GPU Engine(*)\Utilization Percentage".to_string()
            };
            let array_defs: [(&'static str, String); 10] = [
                ("cores", r"\Processor(*)\% Processor Time".to_string()),
                ("vram_ded", r"\GPU Adapter Memory(*)\Dedicated Usage".to_string()),
                ("vram_shared", r"\GPU Adapter Memory(*)\Shared Usage".to_string()),
                ("net", r"\Network Interface(*)\Bytes Total/sec".to_string()),
                ("gpu", gpu_path),
                ("proc_pid", r"\Process(ferrum*)\ID Process".to_string()),
                ("proc_ws", r"\Process(ferrum*)\Working Set".to_string()),
                ("proc_priv", r"\Process(ferrum*)\Private Bytes".to_string()),
                ("proc_elapsed", r"\Process(ferrum*)\Elapsed Time".to_string()),
                ("proc_cpu", r"\Process(ferrum*)\% Processor Time".to_string()),
            ];
            for (k, path) in array_defs {
                let w = wide_z(&path);
                let mut h: *mut core::ffi::c_void = std::ptr::null_mut();
                if unsafe { fa(q, w.as_ptr(), 0, &mut h) } == 0 && !h.is_null() {
                    self.arrays.insert(k, h);
                }
            }
            unsafe {
                let _ = fc(q);
            }
        }

        fn read_single(&self, key: &str) -> Option<f64> {
            let fv = self.fn_val?;
            let &h = self.singles.get(key)?;
            let mut out = PdhFmtCounterValue { c_status: 1, double_value: 0.0 };
            let rc = unsafe { fv(h, PDH_FMT_DOUBLE, std::ptr::null_mut(), &mut out) };
            if rc == 0 && out.c_status == 0 && out.double_value.is_finite() {
                Some(out.double_value)
            } else {
                None
            }
        }

        fn read_array(&self, key: &str) -> Vec<(String, f64)> {
            let (Some(far), Some(&h)) = (self.fn_arr, self.arrays.get(key)) else {
                return Vec::new();
            };
            let mut buf_sz: u32 = 0;
            let mut count: u32 = 0;
            unsafe {
                let _ = far(h, PDH_FMT_DOUBLE, &mut buf_sz, &mut count, std::ptr::null_mut());
            }
            if buf_sz == 0 || buf_sz > 8 * 1024 * 1024 {
                return Vec::new();
            }
            // Align to 8 bytes so PdhFmtCounterValueItemW reads stay aligned.
            let words = (buf_sz as usize + 7) / 8;
            let mut backing = vec![0u64; words];
            let mut out_sz = (words * 8) as u32;
            let rc = unsafe { far(h, PDH_FMT_DOUBLE, &mut out_sz, &mut count, backing.as_mut_ptr() as *mut u8) };
            if rc != 0 || count == 0 {
                return Vec::new();
            }
            let item_sz = std::mem::size_of::<PdhFmtCounterValueItemW>();
            if (count as usize).saturating_mul(item_sz) > words * 8 {
                return Vec::new();
            }
            let ptr = backing.as_ptr() as *const PdhFmtCounterValueItemW;
            let mut out = Vec::with_capacity(count as usize);
            for i in 0..(count as usize) {
                let it = unsafe { &*ptr.add(i) };
                if it.fmt_value.c_status == 0 && it.fmt_value.double_value.is_finite() {
                    let name = unsafe { ptr_to_string(it.sz_name) };
                    out.push((name, it.fmt_value.double_value));
                }
            }
            out
        }

        pub fn sample(&mut self) -> SysSnapshot {
            let mut snap = SysSnapshot::default();
            snap.temp_note = "no sensor".to_string();

            // Always fill RAM + self RSS + fallback CPU via kernel32
            let fb = self.fallback_cpu.sample();
            snap.self_rss_mb = fb.proc_rss_mb as f64;
            unsafe {
                #[repr(C)]
                struct MemoryStatusEx {
                    dw_length: u32,
                    dw_memory_load: u32,
                    ull_total_phys: u64,
                    ull_avail_phys: u64,
                    ull_total_page_file: u64,
                    ull_avail_page_file: u64,
                    ull_total_virtual: u64,
                    ull_avail_virtual: u64,
                    ull_avail_extended_virtual: u64,
                }
                #[link(name = "kernel32")]
                extern "system" {
                    fn GlobalMemoryStatusEx(lp: *mut MemoryStatusEx) -> i32;
                }
                let mut ms = MemoryStatusEx {
                    dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
                    dw_memory_load: 0,
                    ull_total_phys: 0,
                    ull_avail_phys: 0,
                    ull_total_page_file: 0,
                    ull_avail_page_file: 0,
                    ull_total_virtual: 0,
                    ull_avail_virtual: 0,
                    ull_avail_extended_virtual: 0,
                };
                if GlobalMemoryStatusEx(&mut ms) != 0 {
                    snap.ram_total = Some(ms.ull_total_phys as f64);
                    snap.ram_avail = Some(ms.ull_avail_phys as f64);
                    snap.ram_load = Some(ms.dw_memory_load as f64);
                }
            }

            if self.fn_collect.is_some() {
                if self.query.is_null() {
                    self.open_query(self.gpu_pid);
                }
                if !self.query.is_null() {
                    let refresh_heavy = self
                        .last_heavy_instant
                        .map(|t| t.elapsed() >= std::time::Duration::from_millis(2000))
                        .unwrap_or(true);
                    if refresh_heavy {
                        if let Some(fc) = self.fn_collect {
                            let _ = unsafe { fc(self.query) };
                        }
                        // Pick the largest-WS `ferrum` process != self (so TUI tracks ferrum-server!)
                        let self_pid = std::process::id();
                        let pids: HashMap<String, u32> = self
                            .read_array("proc_pid")
                            .into_iter()
                            .filter(|(n, _)| {
                                let low = n.to_ascii_lowercase();
                                low == "ferrum" || low.starts_with("ferrum#")
                            })
                            .map(|(n, v)| (n, v as u32))
                            .collect();
                        let wss: HashMap<String, f64> = self.read_array("proc_ws").into_iter().collect();
                        let privs: HashMap<String, f64> = self.read_array("proc_priv").into_iter().collect();
                        let elaps: HashMap<String, f64> = self.read_array("proc_elapsed").into_iter().collect();
                        let pcpus: HashMap<String, f64> = self.read_array("proc_cpu").into_iter().collect();

                        let mut best: Option<(String, u32, f64)> = None;
                        for (inst, pid) in &pids {
                            if *pid == self_pid || *pid == 0 {
                                continue;
                            }
                            let ws = wss.get(inst).copied().unwrap_or(0.0);
                            if best.as_ref().map(|b| ws > b.2).unwrap_or(true) {
                                best = Some((inst.clone(), *pid, ws));
                            }
                        }
                        let target_pid = best.as_ref().map(|b| b.1);
                        if target_pid != self.gpu_pid {
                            self.open_query(target_pid);
                            if !self.query.is_null() {
                                if let Some(fc) = self.fn_collect {
                                    let _ = unsafe { fc(self.query) };
                                }
                            }
                        }

                        let mut heavy = SysSnapshot::default();
                        if let Some((inst, pid, ws)) = best {
                            heavy.ferrum_pid = Some(pid);
                            heavy.ferrum_ws = Some(ws);
                            heavy.ferrum_private = privs.get(&inst).copied();
                            heavy.ferrum_elapsed = elaps.get(&inst).copied();
                            heavy.ferrum_cpu = pcpus.get(&inst).map(|c| (c / self.n_cpu).clamp(0.0, 100.0));
                        }
                        let mut cores: Vec<(usize, f64)> = self
                            .read_array("cores")
                            .into_iter()
                            .filter_map(|(n, v)| n.parse::<usize>().ok().map(|idx| (idx, v.clamp(0.0, 100.0))))
                            .collect();
                        cores.sort_by_key(|x| x.0);
                        heavy.cores = cores.into_iter().map(|x| x.1).collect();

                        heavy.vram_ded = self
                            .read_array("vram_ded")
                            .into_iter()
                            .map(|(_, v)| v)
                            .reduce(f64::max);
                        heavy.vram_shared = self
                            .read_array("vram_shared")
                            .into_iter()
                            .map(|(_, v)| v)
                            .reduce(f64::max);
                        let gpu_vals: Vec<f64> = self.read_array("gpu").into_iter().map(|(_, v)| v).collect();
                        if !gpu_vals.is_empty() {
                            heavy.gpu_util = Some(gpu_vals.iter().sum::<f64>().clamp(0.0, 100.0));
                        } else if target_pid.is_some() {
                            heavy.gpu_util = Some(0.0);
                        }
                        let net_sum: f64 = self
                            .read_array("net")
                            .into_iter()
                            .filter(|(n, _)| {
                                let low = n.to_ascii_lowercase();
                                !low.contains("loopback") && !low.contains("isatap")
                            })
                            .map(|(_, v)| v)
                            .sum();
                        heavy.net_bps = Some(net_sum);

                        self.cached_heavy = Some(heavy);
                        self.last_heavy_instant = Some(std::time::Instant::now());
                    }

                    if let Some(ref heavy) = self.cached_heavy {
                        snap.ferrum_pid = heavy.ferrum_pid;
                        snap.ferrum_ws = heavy.ferrum_ws;
                        snap.ferrum_private = heavy.ferrum_private;
                        snap.ferrum_elapsed = heavy.ferrum_elapsed;
                        snap.ferrum_cpu = heavy.ferrum_cpu;
                        snap.cores = heavy.cores.clone();
                        snap.vram_ded = heavy.vram_ded;
                        snap.vram_shared = heavy.vram_shared;
                        snap.gpu_util = heavy.gpu_util;
                        snap.net_bps = heavy.net_bps;
                    }

                    snap.cpu_total = self.read_single("cpu_total").or(fb.cpu_pct);
                    snap.committed_pct = self.read_single("committed_pct");
                    snap.disk_r = self.read_single("disk_r");
                    snap.disk_w = self.read_single("disk_w");
                }
            }
            if snap.cpu_total.is_none() {
                snap.cpu_total = fb.cpu_pct;
            }
            snap
        }
    }

    pub fn external_gpu_dedicated_bytes() -> u64 {
        let Ok(lib) = DynLib::open("pdh.dll") else {
            return 0;
        };
        let (fo, fa, fc, far, fcl) = unsafe {
            let (Some(fo), Some(fa), Some(fc), Some(far), Some(fcl)) = (
                lib.raw_sym("PdhOpenQueryW").ok().map(|p| std::mem::transmute::<_, FnOpenQuery>(p)),
                lib.raw_sym("PdhAddEnglishCounterW").ok().map(|p| std::mem::transmute::<_, FnAddCounter>(p)),
                lib.raw_sym("PdhCollectQueryData").ok().map(|p| std::mem::transmute::<_, FnCollect>(p)),
                lib.raw_sym("PdhGetFormattedCounterArrayW").ok().map(|p| std::mem::transmute::<_, FnGetArray>(p)),
                lib.raw_sym("PdhCloseQuery").ok().map(|p| std::mem::transmute::<_, FnCloseQuery>(p)),
            ) else {
                return 0;
            };
            (fo, fa, fc, far, fcl)
        };
        let mut q: *mut core::ffi::c_void = std::ptr::null_mut();
        if unsafe { fo(std::ptr::null(), 0, &mut q) } != 0 || q.is_null() {
            return 0;
        }
        let mut h_proc: *mut core::ffi::c_void = std::ptr::null_mut();
        let mut h_adap: *mut core::ffi::c_void = std::ptr::null_mut();
        let w_proc = wide_z(r"\GPU Process Memory(*)\Dedicated Usage");
        let w_adap = wide_z(r"\GPU Adapter Memory(*)\Dedicated Usage");
        let ok_p = unsafe { fa(q, w_proc.as_ptr(), 0, &mut h_proc) } == 0 && !h_proc.is_null();
        let ok_a = unsafe { fa(q, w_adap.as_ptr(), 0, &mut h_adap) } == 0 && !h_adap.is_null();
        if !ok_p && !ok_a {
            unsafe { let _ = fcl(q); }
            return 0;
        }
        let _ = unsafe { fc(q) };

        let read_arr = |h: *mut core::ffi::c_void| -> Vec<(String, f64)> {
            let mut buf_sz: u32 = 0;
            let mut count: u32 = 0;
            unsafe {
                let _ = far(h, PDH_FMT_DOUBLE, &mut buf_sz, &mut count, std::ptr::null_mut());
            }
            if buf_sz == 0 || buf_sz > 8 * 1024 * 1024 {
                return Vec::new();
            }
            let words = (buf_sz as usize + 7) / 8;
            let mut backing = vec![0u64; words];
            let mut out_sz = (words * 8) as u32;
            let rc = unsafe { far(h, PDH_FMT_DOUBLE, &mut out_sz, &mut count, backing.as_mut_ptr() as *mut u8) };
            if rc != 0 || count == 0 {
                return Vec::new();
            }
            let item_sz = std::mem::size_of::<PdhFmtCounterValueItemW>();
            if (count as usize).saturating_mul(item_sz) > words * 8 {
                return Vec::new();
            }
            let ptr = backing.as_ptr() as *const PdhFmtCounterValueItemW;
            let mut out = Vec::with_capacity(count as usize);
            for i in 0..(count as usize) {
                let it = unsafe { &*ptr.add(i) };
                if it.fmt_value.c_status == 0 && it.fmt_value.double_value.is_finite() {
                    let name = unsafe { ptr_to_string(it.sz_name) };
                    out.push((name, it.fmt_value.double_value));
                }
            }
            out
        };

        let self_pid = std::process::id();
        let mut self_sum = 0.0f64;
        if ok_p {
            for (name, val) in read_arr(h_proc) {
                if val <= 0.0 {
                    continue;
                }
                let pid = name
                    .strip_prefix("pid_")
                    .and_then(|r| r.split('_').next())
                    .and_then(|s| s.parse::<u32>().ok());
                if pid == Some(self_pid) {
                    self_sum += val;
                }
            }
        }
        let adap_max = if ok_a {
            read_arr(h_adap)
                .into_iter()
                .map(|(_, v)| v.max(0.0))
                .fold(0.0f64, f64::max)
        } else {
            0.0
        };
        unsafe { let _ = fcl(q); }

        // Use adapter-level Dedicated Usage minus our own PID: `\GPU Process Memory(*)`
        // severely double-counts `dwm.exe` shared compositor surfaces on Windows WDDM.
        if ok_a && adap_max > 0.0 {
            (adap_max - self_sum).max(0.0) as u64
        } else {
            0
        }
    }

    impl Drop for PdhCollector {
        fn drop(&mut self) {
            self.close_query();
        }
    }
}

#[cfg(unix)]
mod unix_sys {
    use super::SysSnapshot;
    use std::collections::HashMap;
    use std::time::Instant;

    #[derive(Default)]
    pub struct UnixCollector {
        prev_cpu: HashMap<String, Vec<u64>>,
        prev_net: Option<u64>,
        prev_disk: Option<(u64, u64)>,
        prev_t: Option<Instant>,
        prev_pid_ticks: Option<(u32, u64, Instant)>,
    }

    fn cpu_pct(prev: &[u64], cur: &[u64]) -> Option<f64> {
        if prev.len() < 4 || cur.len() < 4 {
            return None;
        }
        let p_idle = prev[3].saturating_add(prev.get(4).copied().unwrap_or(0));
        let c_idle = cur[3].saturating_add(cur.get(4).copied().unwrap_or(0));
        let p_tot: u64 = prev.iter().sum();
        let c_tot: u64 = cur.iter().sum();
        let dt = c_tot.saturating_sub(p_tot);
        if dt == 0 {
            return None;
        }
        let di = c_idle.saturating_sub(p_idle);
        Some((100.0 * (1.0 - (di as f64 / dt as f64))).clamp(0.0, 100.0))
    }

    impl UnixCollector {
        pub fn sample(&mut self) -> SysSnapshot {
            let mut snap = SysSnapshot::default();
            snap.temp_note = "no sensor".to_string();
            let now = Instant::now();
            let dt = self.prev_t.map(|p| now.duration_since(p).as_secs_f64()).filter(|&d| d > 0.05);

            if let Ok(txt) = std::fs::read_to_string("/proc/stat") {
                let mut rows: HashMap<String, Vec<u64>> = HashMap::new();
                for ln in txt.lines() {
                    if ln.starts_with("cpu") {
                        let mut it = ln.split_whitespace();
                        if let Some(k) = it.next() {
                            let vals: Vec<u64> = it.filter_map(|s| s.parse().ok()).collect();
                            rows.insert(k.to_string(), vals);
                        }
                    }
                }
                if !self.prev_cpu.is_empty() {
                    if let (Some(p), Some(c)) = (self.prev_cpu.get("cpu"), rows.get("cpu")) {
                        snap.cpu_total = cpu_pct(p, c);
                    }
                    let mut core_keys: Vec<String> = rows.keys().filter(|k| *k != "cpu").cloned().collect();
                    core_keys.sort_by_key(|k| (k.len(), k.clone()));
                    for k in core_keys {
                        if let (Some(p), Some(c)) = (self.prev_cpu.get(&k), rows.get(&k)) {
                            if let Some(v) = cpu_pct(p, c) {
                                snap.cores.push(v);
                            }
                        }
                    }
                }
                self.prev_cpu = rows;
            }

            if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
                let mut tot = 0.0_f64;
                let mut avail = 0.0_f64;
                let mut c_lim = 0.0_f64;
                let mut c_as = 0.0_f64;
                for ln in txt.lines() {
                    let mut parts = ln.split_whitespace();
                    let Some(k) = parts.next() else { continue };
                    let v = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) * 1024.0;
                    match k {
                        "MemTotal:" => tot = v,
                        "MemAvailable:" => avail = v,
                        "CommitLimit:" => c_lim = v,
                        "Committed_AS:" => c_as = v,
                        _ => {}
                    }
                }
                if tot > 0.0 {
                    snap.ram_total = Some(tot);
                    snap.ram_avail = Some(avail);
                    snap.ram_load = Some((100.0 * (1.0 - avail / tot)).clamp(0.0, 100.0));
                }
                if c_lim > 0.0 {
                    snap.committed_pct = Some((100.0 * c_as / c_lim).clamp(0.0, 999.0));
                }
            }

            if let Ok(txt) = std::fs::read_to_string("/proc/net/dev") {
                let mut net = 0u64;
                for ln in txt.lines().skip(2) {
                    if let Some((name, rest)) = ln.split_once(':') {
                        if name.trim() != "lo" {
                            let p: Vec<u64> = rest.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                            if p.len() >= 9 {
                                net = net.saturating_add(p[0]).saturating_add(p[8]);
                            }
                        }
                    }
                }
                if let (Some(prev), Some(d)) = (self.prev_net, dt) {
                    snap.net_bps = Some(net.saturating_sub(prev) as f64 / d);
                }
                self.prev_net = Some(net);
            }

            if let Ok(txt) = std::fs::read_to_string("/proc/diskstats") {
                let mut rs = 0u64;
                let mut ws = 0u64;
                for ln in txt.lines() {
                    let p: Vec<&str> = ln.split_whitespace().collect();
                    if p.len() < 10 {
                        continue;
                    }
                    let dev = p[2];
                    let is_disk = (dev.starts_with("sd") && dev.len() == 3)
                        || (dev.starts_with("vd") && dev.len() == 3)
                        || (dev.starts_with("nvme") && !dev.contains('p'));
                    if is_disk {
                        rs = rs.saturating_add(p[5].parse::<u64>().unwrap_or(0));
                        ws = ws.saturating_add(p[9].parse::<u64>().unwrap_or(0));
                    }
                }
                if let (Some((pr, pw)), Some(d)) = (self.prev_disk, dt) {
                    snap.disk_r = Some(rs.saturating_sub(pr) as f64 * 512.0 / d);
                    snap.disk_w = Some(ws.saturating_sub(pw) as f64 * 512.0 / d);
                }
                self.prev_disk = Some((rs, ws));
            }

            // Self RSS
            if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
                for ln in txt.lines() {
                    if let Some(rest) = ln.strip_prefix("VmRSS:") {
                        let kb = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                        snap.self_rss_mb = kb / 1024.0;
                        break;
                    }
                }
            }

            // Largest-RSS `ferrum` process != self
            let self_pid = std::process::id();
            let mut best: Option<(u32, f64, f64)> = None;
            if let Ok(rd) = std::fs::read_dir("/proc") {
                for ent in rd.flatten() {
                    let Ok(pid) = ent.file_name().to_string_lossy().parse::<u32>() else { continue };
                    if pid == self_pid {
                        continue;
                    }
                    let comm = std::fs::read_to_string(ent.path().join("comm")).unwrap_or_default();
                    if comm.trim().to_ascii_lowercase() != "ferrum" {
                        continue;
                    }
                    let mut rss_b = 0.0_f64;
                    let mut vsize_b = 0.0_f64;
                    if let Ok(st) = std::fs::read_to_string(ent.path().join("status")) {
                        for ln in st.lines() {
                            if let Some(r) = ln.strip_prefix("VmRSS:") {
                                rss_b = r.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) * 1024.0;
                            } else if let Some(r) = ln.strip_prefix("VmSize:") {
                                vsize_b = r.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) * 1024.0;
                            }
                        }
                    }
                    if best.map(|b| rss_b > b.1).unwrap_or(true) {
                        best = Some((pid, rss_b, vsize_b));
                    }
                }
            }
            if let Some((pid, rss_b, vsize_b)) = best {
                snap.ferrum_pid = Some(pid);
                snap.ferrum_ws = Some(rss_b);
                snap.ferrum_private = Some(vsize_b);
                if let Ok(raw) = std::fs::read_to_string(format!("/proc/{}/stat", pid)) {
                    if let Some(rp) = raw.rfind(')') {
                        let f: Vec<&str> = raw[rp + 2..].split_whitespace().collect();
                        if f.len() > 19 {
                            let ut = f[11].parse::<u64>().unwrap_or(0);
                            let st = f[12].parse::<u64>().unwrap_or(0);
                            let start_t = f[19].parse::<f64>().unwrap_or(0.0);
                            let ticks = ut.saturating_add(st);
                            let clk = 100.0_f64;
                            if let Some((ppid, pticks, pt)) = self.prev_pid_ticks {
                                let pdt = now.duration_since(pt).as_secs_f64();
                                if ppid == pid && pdt > 0.1 {
                                    let nc = super::cpu_threads().max(1) as f64;
                                    snap.ferrum_cpu = Some(((ticks.saturating_sub(pticks) as f64 / clk) / pdt * 100.0 / nc).clamp(0.0, 100.0));
                                }
                            }
                            self.prev_pid_ticks = Some((pid, ticks, now));
                            if let Ok(up) = std::fs::read_to_string("/proc/uptime") {
                                if let Some(us) = up.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                                    snap.ferrum_elapsed = Some((us - start_t / clk).max(0.0));
                                }
                            }
                        }
                    }
                }
            }

            if let Ok(rd) = std::fs::read_dir("/sys/class/drm") {
                for ent in rd.flatten() {
                    let name = ent.file_name().to_string_lossy().into_owned();
                    if name.starts_with("card") && !name.contains('-') {
                        let dev = ent.path().join("device");
                        if let Ok(s) = std::fs::read_to_string(dev.join("gpu_busy_percent")) {
                            snap.gpu_util = s.trim().parse::<f64>().ok().map(|v| v.clamp(0.0, 100.0));
                        }
                        if let Ok(s) = std::fs::read_to_string(dev.join("mem_info_vram_used")) {
                            snap.vram_ded = s.trim().parse::<f64>().ok();
                        }
                        if let Ok(s) = std::fs::read_to_string(dev.join("mem_info_vram_total")) {
                            snap.vram_total = s.trim().parse::<f64>().ok();
                        }
                        if snap.gpu_util.is_some() || snap.vram_ded.is_some() {
                            break;
                        }
                    }
                }
            }
            if let Ok(rd) = std::fs::read_dir("/sys/class/hwmon") {
                for ent in rd.flatten() {
                    let nm = std::fs::read_to_string(ent.path().join("name"))
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    if let Ok(ts) = std::fs::read_to_string(ent.path().join("temp1_input")) {
                        if let Ok(mc) = ts.trim().parse::<f64>() {
                            let c = mc / 1000.0;
                            if (nm.contains("k10temp") || nm.contains("coretemp") || nm.contains("zenpower") || nm.contains("cpu")) && snap.cpu_temp.is_none() {
                                snap.cpu_temp = Some(c);
                                snap.temp_note = "hwmon".to_string();
                            } else if (nm.contains("amdgpu") || nm.contains("radeon") || nm.contains("nouveau") || nm.contains("gpu")) && snap.gpu_temp.is_none() {
                                snap.gpu_temp = Some(c);
                                snap.temp_note = "hwmon".to_string();
                            }
                        }
                    }
                }
            }
            self.prev_t = Some(now);
            snap
        }
    }
}

#[derive(Default)]
pub struct SysCollector {
    #[cfg(windows)]
    inner: win_pdh::PdhCollector,
    #[cfg(unix)]
    inner: unix_sys::UnixCollector,
}

impl SysCollector {
    pub fn sample(&mut self) -> SysSnapshot {
        #[cfg(any(windows, unix))]
        {
            self.inner.sample()
        }
        #[cfg(not(any(windows, unix)))]
        {
            SysSnapshot::default()
        }
    }
}

pub fn enable_console_vt() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleMode(h: *mut core::ffi::c_void, mode: *mut u32) -> i32;
            fn SetConsoleMode(h: *mut core::ffi::c_void, mode: u32) -> i32;
            fn SetConsoleOutputCP(w_code_page_id: u32) -> i32;
            fn SetConsoleCP(w_code_page_id: u32) -> i32;
        }
        let _ = SetConsoleOutputCP(65001);
        let _ = SetConsoleCP(65001);
        let h = GetStdHandle((-11i32) as u32);
        let mut mode = 0u32;
        if GetConsoleMode(h, &mut mode) != 0 {
            let _ = SetConsoleMode(h, mode | 0x0004);
        }
    }
}

pub fn terminal_size() -> (usize, usize) {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        struct Coord {
            x: i16,
            y: i16,
        }
        #[repr(C)]
        struct SmallRect {
            left: i16,
            top: i16,
            right: i16,
            bottom: i16,
        }
        #[repr(C)]
        struct ConsoleScreenBufferInfo {
            dw_size: Coord,
            dw_cursor_position: Coord,
            w_attributes: u16,
            sr_window: SmallRect,
            dw_maximum_window_size: Coord,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleScreenBufferInfo(
                h: *mut core::ffi::c_void,
                info: *mut ConsoleScreenBufferInfo,
            ) -> i32;
        }
        let mut info: ConsoleScreenBufferInfo = std::mem::zeroed();
        let h = GetStdHandle((-11i32) as u32);
        if GetConsoleScreenBufferInfo(h, &mut info) != 0 {
            let cols = (info.sr_window.right - info.sr_window.left + 1) as isize;
            let rows = (info.sr_window.bottom - info.sr_window.top + 1) as isize;
            if cols > 10 && rows > 10 {
                return (cols as usize, rows as usize);
            }
        }
    }
    #[cfg(unix)]
    unsafe {
        #[repr(C)]
        struct WinSize {
            ws_row: u16,
            ws_col: u16,
            ws_xpixel: u16,
            ws_ypixel: u16,
        }
        extern "C" {
            fn ioctl(fd: i32, req: usize, ...) -> i32;
        }
        #[cfg(target_os = "linux")]
        const TIOCGWINSZ: usize = 0x5413;
        #[cfg(not(target_os = "linux"))]
        const TIOCGWINSZ: usize = 0x4008_7468;
        let mut ws = WinSize { ws_row: 0, ws_col: 0, ws_xpixel: 0, ws_ypixel: 0 };
        if ioctl(1, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 10 && ws.ws_row > 10 {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    let cols = std::env::var("COLUMNS").ok().and_then(|s| s.parse().ok()).filter(|&v| v > 10).unwrap_or(120);
    let rows = std::env::var("LINES").ok().and_then(|s| s.parse().ok()).filter(|&v| v > 10).unwrap_or(36);
    (cols, rows)
}

#[cfg(unix)]
pub struct TtyRawGuard {
    active: bool,
    orig: [u8; 64],
}

#[cfg(unix)]
impl TtyRawGuard {
    pub fn enter() -> Self {
        let mut orig = [0u8; 64];
        #[cfg(target_os = "linux")]
        const TCGETS: usize = 0x5401;
        #[cfg(target_os = "linux")]
        const TCSETS: usize = 0x5402;
        #[cfg(not(target_os = "linux"))]
        const TCGETS: usize = 0x4048_7413;
        #[cfg(not(target_os = "linux"))]
        const TCSETS: usize = 0x8048_7414;
        extern "C" {
            fn isatty(fd: i32) -> i32;
            fn ioctl(fd: i32, req: usize, ...) -> i32;
        }
        unsafe {
            if isatty(0) != 1 || ioctl(0, TCGETS, orig.as_mut_ptr()) != 0 {
                return Self { active: false, orig };
            }
            let mut raw = orig;
            // Clear ICANON (0x2) and ECHO (0x8) in c_lflag (offset 12 on Linux glibc/musl x86_64/arm64)
            #[cfg(target_os = "linux")]
            {
                let mut lflag = u32::from_ne_bytes([raw[12], raw[13], raw[14], raw[15]]);
                lflag &= !(0x0002 | 0x0008);
                raw[12..16].copy_from_slice(&lflag.to_ne_bytes());
                // c_cc[VMIN=6]=0, c_cc[VTIME=5]=0 (offset 17)
                raw[17 + 6] = 0;
                raw[17 + 5] = 0;
            }
            let _ = ioctl(0, TCSETS, raw.as_ptr());
            Self { active: true, orig }
        }
    }
}

#[cfg(unix)]
impl Drop for TtyRawGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        #[cfg(target_os = "linux")]
        const TCSETS: usize = 0x5402;
        #[cfg(not(target_os = "linux"))]
        const TCSETS: usize = 0x8048_7414;
        extern "C" {
            fn ioctl(fd: i32, req: usize, ...) -> i32;
        }
        unsafe {
            let _ = ioctl(0, TCSETS, self.orig.as_ptr());
        }
    }
}

#[cfg(not(unix))]
pub struct TtyRawGuard;

#[cfg(not(unix))]
impl TtyRawGuard {
    pub fn enter() -> Self {
        Self
    }
}

pub fn poll_console_key(timeout_ms: u64) -> Option<ConsoleKey> {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        struct KeyEventRecord {
            b_key_down: i32,
            w_repeat_count: u16,
            w_virtual_key_code: u16,
            w_virtual_scan_code: u16,
            unicode_char: u16,
            dw_control_key_state: u32,
        }
        #[repr(C)]
        struct InputRecord {
            event_type: u16,
            _pad: u16,
            key_event: KeyEventRecord,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn WaitForSingleObject(h: *mut core::ffi::c_void, ms: u32) -> u32;
            fn GetNumberOfConsoleInputEvents(h: *mut core::ffi::c_void, count: *mut u32) -> i32;
            fn ReadConsoleInputW(h: *mut core::ffi::c_void, buf: *mut InputRecord, len: u32, read: *mut u32) -> i32;
        }
        let h = GetStdHandle((-10i32) as u32);
        if WaitForSingleObject(h, timeout_ms.min(5000) as u32) != 0 {
            return None;
        }
        let mut count = 0u32;
        if GetNumberOfConsoleInputEvents(h, &mut count) == 0 || count == 0 {
            return None;
        }
        let mut rec: InputRecord = std::mem::zeroed();
        let mut read = 0u32;
        let mut pending_hi: Option<u16> = None;
        while count > 0 {
            if ReadConsoleInputW(h, &mut rec, 1, &mut read) == 0 || read == 0 {
                return None;
            }
            count -= 1;
            if rec.event_type == 1 && rec.key_event.b_key_down != 0 {
                let vk = rec.key_event.w_virtual_key_code;
                let ch = rec.key_event.unicode_char;
                if ch == 3 {
                    return Some(ConsoleKey::CtrlC);
                }
                if vk == 0x0D {
                    return Some(ConsoleKey::Enter);
                }
                if vk == 0x1B {
                    return Some(ConsoleKey::Esc);
                }
                if vk == 0x08 {
                    return Some(ConsoleKey::Backspace);
                }
                if vk == 0x09 {
                    return Some(ConsoleKey::Tab);
                }
                if vk == 0x26 {
                    return Some(ConsoleKey::Up);
                }
                if vk == 0x28 {
                    return Some(ConsoleKey::Down);
                }
                if vk == 0x21 {
                    return Some(ConsoleKey::PageUp);
                }
                if vk == 0x22 {
                    return Some(ConsoleKey::PageDown);
                }
                if (0xD800..=0xDBFF).contains(&ch) {
                    pending_hi = Some(ch);
                    continue;
                }
                if (0xDC00..=0xDFFF).contains(&ch) {
                    if let Some(hi) = pending_hi.take() {
                        let cp = 0x10000 + (((hi - 0xD800) as u32) << 10) + ((ch - 0xDC00) as u32);
                        if let Some(c) = char::from_u32(cp) {
                            return Some(ConsoleKey::Char(c));
                        }
                    }
                    continue;
                }
                if ch >= 0x20 {
                    if let Some(c) = char::from_u32(ch as u32) {
                        return Some(ConsoleKey::Char(c));
                    }
                }
            }
        }
        None
    }
    #[cfg(unix)]
    unsafe {
        #[repr(C)]
        struct PollFd {
            fd: i32,
            events: i16,
            revents: i16,
        }
        extern "C" {
            fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
            fn read(fd: i32, buf: *mut core::ffi::c_void, count: usize) -> isize;
        }
        let mut pfd = PollFd { fd: 0, events: 1, revents: 0 };
        if poll(&mut pfd, 1, timeout_ms.min(5000) as i32) <= 0 || (pfd.revents & 1) == 0 {
            return None;
        }
        let mut b = [0u8; 1];
        if read(0, b.as_mut_ptr().cast(), 1) != 1 {
            return None;
        }
        match b[0] {
            0x03 => Some(ConsoleKey::CtrlC),
            b'\r' | b'\n' => Some(ConsoleKey::Enter),
            b'\t' => Some(ConsoleKey::Tab),
            0x7F | 0x08 => Some(ConsoleKey::Backspace),
            0x1B => {
                let mut p2 = PollFd { fd: 0, events: 1, revents: 0 };
                if poll(&mut p2, 1, 25) <= 0 || (p2.revents & 1) == 0 {
                    return Some(ConsoleKey::Esc);
                }
                let mut seq = [0u8; 4];
                let n = read(0, seq.as_mut_ptr().cast(), seq.len());
                if n <= 0 {
                    return Some(ConsoleKey::Esc);
                }
                match &seq[..n as usize] {
                    b"[A" => Some(ConsoleKey::Up),
                    b"[B" => Some(ConsoleKey::Down),
                    b"[5~" => Some(ConsoleKey::PageUp),
                    b"[6~" => Some(ConsoleKey::PageDown),
                    _ => Some(ConsoleKey::Esc),
                }
            }
            first if first >= 0x20 => {
                let need = if first < 0x80 {
                    1
                } else if first & 0xE0 == 0xC0 {
                    2
                } else if first & 0xF0 == 0xE0 {
                    3
                } else if first & 0xF8 == 0xF0 {
                    4
                } else {
                    1
                };
                let mut buf = [first, 0, 0, 0];
                if need > 1 {
                    let _ = read(0, buf[1..].as_mut_ptr().cast(), need - 1);
                }
                std::str::from_utf8(&buf[..need]).ok().and_then(|s| s.chars().next()).map(ConsoleKey::Char)
            }
            _ => None,
        }
    }
    #[cfg(not(any(windows, unix)))]
    {
        if timeout_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(timeout_ms));
        }
        None
    }
}

pub fn windows_external_gpu_dedicated_bytes() -> u64 {
    #[cfg(windows)]
    {
        win_pdh::external_gpu_dedicated_bytes()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csprng_generates_unique_160bit_api_keys() {
        let k1 = generate_api_key().expect("k1");
        let k2 = generate_api_key().expect("k2");
        assert!(k1.starts_with("fk-") && k1.len() == 43, "bad k1 len={}", k1.len());
        assert!(k2.starts_with("fk-") && k2.len() == 43, "bad k2 len={}", k2.len());
        assert!(k1[3..].bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(k2[3..].bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(k1, k2);
    }

    #[test]
    fn host_metrics_reports_ram_and_rss() {
        let mut ct = CpuTracker::default();
        let m = ct.sample();
        assert!(m.ram_total_mb > 0);
        assert!(m.ram_used_mb <= m.ram_total_mb);
    }

    #[test]
    fn mmap_prefetch_ranges_and_external_gpu_probe_are_safe() {
        let tmp = std::env::temp_dir().join(format!("ferrum_mmap_pf_{}.bin", std::process::id()));
        std::fs::write(&tmp, vec![7u8; 64 * 1024]).unwrap();
        let mm = MmapFile::open(&tmp).unwrap();
        mm.prefetch_ranges(&[(0, 4096), (32 * 1024, 256), (999_999, 1024), (1024, 0)]);
        mm.prefetch_range(4096, 4096);
        let _ = std::fs::remove_file(&tmp);
        let _ext = windows_external_gpu_dedicated_bytes();
    }
}
