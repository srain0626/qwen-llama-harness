//! Cross-platform OS primitives (zero external crates):
//! - Read-only memory-mapped files (`MmapFile`) with OS prefetch hints
//! - Dynamic shared library loading (`DynLib`) with altered DLL search path on Windows
//! - Safe helpers for CPU parallelism and cache directories

use std::ffi::CString;
use std::path::{Path, PathBuf};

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
        if len == 0 || offset >= self.len {
            return;
        }
        let clamped = len.min(self.len - offset);
        #[cfg(unix)]
        unsafe {
            let page = 4096usize;
            let aligned_off = offset & !(page - 1);
            let adj_len = clamped + (offset - aligned_off);
            let addr = self.ptr.add(aligned_off) as *mut core::ffi::c_void;
            // MADV_WILLNEED = 3 on Linux/BSD/macOS
            let _ = madvise(addr, adj_len, 3);
        }
        #[cfg(windows)]
        {
            let _ = clamped;
            // Touch-free hint via PrefetchVirtualMemory is optional on Windows 8+.
            // For small reads OS file cache handles paging automatically.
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
                FILE_ATTRIBUTE_NORMAL,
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

#[derive(Clone, Debug, Default)]
pub struct HostMetrics {
    pub cpu_pct: Option<f64>,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub proc_rss_mb: u64,
    pub drm_gpu_pct: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleKey {
    Char(char),
    Tab,
    Up,
    Down,
    CtrlC,
}

#[derive(Default)]
pub struct CpuTracker {
    prev_idle: u64,
    prev_total: u64,
    primed: bool,
}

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

pub fn enable_console_vt() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(n_std_handle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleMode(h: *mut core::ffi::c_void, mode: *mut u32) -> i32;
            fn SetConsoleMode(h: *mut core::ffi::c_void, mode: u32) -> i32;
        }
        let h = GetStdHandle((-11i32) as u32);
        let mut mode = 0u32;
        if GetConsoleMode(h, &mut mode) != 0 {
            let _ = SetConsoleMode(h, mode | 0x0004);
        }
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
                if vk == 0x09 {
                    return Some(ConsoleKey::Tab);
                }
                if vk == 0x26 {
                    return Some(ConsoleKey::Up);
                }
                if vk == 0x28 {
                    return Some(ConsoleKey::Down);
                }
                if ch >= 0x20 && ch < 0x7f {
                    return Some(ConsoleKey::Char((ch as u8) as char));
                }
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        if timeout_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(timeout_ms));
        }
        None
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
}
