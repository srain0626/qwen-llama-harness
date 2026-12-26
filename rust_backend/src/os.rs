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
}
