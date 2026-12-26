//! Release-based zero-downtime OTA updater: `ferrum ota check|apply|daemon|status|gateway`.
//!
//! * Release discovery: GitHub Releases API (`/releases/latest`; drafts/prereleases skipped).
//! * Artifact: platform asset `ferrum-<ver>-<triple>[.exe]`, verified against the release
//!   `SHA256SUMS` and its own `--version` output. Falls back to a source build at the tag
//!   when the release carries no asset for this platform.
//! * Install: same-directory rename swap with timestamped backups and automatic rollback.
//!   Renaming works even while the old binary is running (Windows and Unix).
//! * `daemon`: request-aware gateway in front of the model backend. During a backend swap
//!   new requests are held (never refused), in-flight requests drain first, and the
//!   gateway upgrades itself by handing its listening socket to the next process.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::agent_tools::{
    atomic_write_str, expand_tilde, headless_command, http_request, iso_timestamp_now,
    run_process_with_timeout, unix_now_secs,
};
use crate::chat::json;
use crate::llm_shell::sha256_hex;
use crate::FERRUM_VERSION;

const DEFAULT_REPO: &str = "srain0626/ferrum";
const DEFAULT_API: &str = "https://api.github.com";
const ENV_INHERIT: &str = "FERRUM_OTA_INHERIT_LISTENER";
const ENV_HANDOFF_FROM: &str = "FERRUM_OTA_HANDOFF_FROM";

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------

static LOG_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

fn set_log_path(p: Option<PathBuf>) {
    if let Ok(mut g) = LOG_PATH.lock() {
        *g = p;
    }
}

fn olog(msg: &str) {
    let line = format!("{} [ferrum-ota pid={}] {}", iso_timestamp_now(), std::process::id(), msg);
    eprintln!("{}", line);
    let path = LOG_PATH.lock().ok().and_then(|g| g.clone());
    if let Some(p) = path {
        if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(dir);
        }
        if fs::metadata(&p).map(|m| m.len() > 4 * 1024 * 1024).unwrap_or(false) {
            let _ = fs::rename(&p, with_suffix(&p, ".1"));
        }
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&p) {
            let _ = writeln!(f, "{}", line);
        }
    }
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

fn tail_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.trim().lines().collect();
    lines[lines.len().saturating_sub(n)..].join(" / ")
}

// ---------------------------------------------------------------------------
// Versions, platform triples, release metadata
// ---------------------------------------------------------------------------

/// Minimal semantic version: `major.minor.patch`, prereleases (`-rc1`) sort below releases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub stable: bool,
}

impl SemVer {
    pub fn parse(s: &str) -> Option<SemVer> {
        let t = s.trim().trim_start_matches(['v', 'V']);
        let (core, pre) = match t.find(['-', '+']) {
            Some(i) => (&t[..i], t[i..].starts_with('-')),
            None => (t, false),
        };
        let mut it = core.split('.');
        let major = it.next()?.trim().parse().ok()?;
        let minor = it.next().unwrap_or("0").trim().parse().ok()?;
        let patch = it.next().unwrap_or("0").trim().parse().ok()?;
        Some(SemVer { major, minor, patch, stable: !pre })
    }
}

impl std::fmt::Display for SemVer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Release asset target triple for the running platform (e.g. `x86_64-pc-windows-msvc`).
pub fn platform_triple() -> String {
    let os = match std::env::consts::OS {
        "windows" => "pc-windows-msvc",
        "linux" => "unknown-linux-gnu",
        "macos" => "apple-darwin",
        other => other,
    };
    format!("{}-{}", std::env::consts::ARCH, os)
}

/// Canonical release asset name: `ferrum-<ver>-<triple>[.exe]`.
pub fn asset_name_for(version: &str, triple: &str) -> String {
    let ext = if triple.contains("windows") { ".exe" } else { "" };
    format!("ferrum-{}-{}{}", version, triple, ext)
}

#[derive(Clone, Debug)]
pub struct ReleaseAsset {
    pub name: String,
    pub url: String,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct ReleaseInfo {
    pub tag: String,
    pub version: SemVer,
    pub version_str: String,
    pub assets: Vec<ReleaseAsset>,
    pub prerelease: bool,
    pub draft: bool,
    pub html_url: String,
}

fn parse_release(v: &json::Val) -> Option<ReleaseInfo> {
    let tag = v.get("tag_name")?.as_str()?.to_string();
    let version = SemVer::parse(&tag)?;
    let version_str = tag.trim().trim_start_matches(['v', 'V']).to_string();
    let assets = v
        .get("assets")
        .and_then(|a| a.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|a| {
                    Some(ReleaseAsset {
                        name: a.get("name")?.as_str()?.to_string(),
                        url: a.get("browser_download_url")?.as_str()?.to_string(),
                        size: a.get("size").and_then(|s| s.as_f64()).unwrap_or(0.0) as u64,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Some(ReleaseInfo {
        tag,
        version,
        version_str,
        assets,
        prerelease: v.get("prerelease").and_then(|x| x.as_bool()).unwrap_or(false),
        draft: v.get("draft").and_then(|x| x.as_bool()).unwrap_or(false),
        html_url: v.get("html_url").and_then(|x| x.as_str()).unwrap_or("").to_string(),
    })
}

pub fn pick_asset<'a>(rel: &'a ReleaseInfo, triple: &str) -> Option<&'a ReleaseAsset> {
    let exact = asset_name_for(&rel.version_str, triple);
    rel.assets.iter().find(|a| a.name == exact).or_else(|| {
        rel.assets.iter().find(|a| {
            a.name.starts_with("ferrum-") && a.name.contains(triple) && !a.name.ends_with(".sha256")
        })
    })
}

/// Parses `sha256sum`-style lines (`<hex>  <name>` / `<hex> *<name>`) into `name -> hex`.
pub fn parse_sha256sums(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let mut parts = l.splitn(2, char::is_whitespace);
        let hex = parts.next().unwrap_or("");
        let name = parts.next().unwrap_or("").trim().trim_start_matches('*').trim_start_matches("./");
        if hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()) && !name.is_empty() {
            out.insert(name.to_string(), hex.to_ascii_lowercase());
        }
    }
    out
}

/// Extracts `X.Y.Z` from `ferrum X.Y.Z (...)` style `--version` output.
pub fn parse_version_output(out: &str) -> Option<String> {
    let toks: Vec<&str> = out.split_whitespace().collect();
    for w in toks.windows(2) {
        if w[0].eq_ignore_ascii_case("ferrum") {
            let v = w[1].trim_start_matches(['v', 'V']);
            if SemVer::parse(v).is_some() {
                return Some(v.to_string());
            }
        }
    }
    None
}

pub fn binary_version(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let mut cmd = headless_command(&path.to_string_lossy());
    cmd.arg("--version");
    let (code, out, _) = run_process_with_timeout(cmd, None, 30).ok()?;
    if code != 0 {
        return None;
    }
    parse_version_output(&out)
}

fn needs_update(target: &Path, rel: &ReleaseInfo) -> bool {
    match binary_version(target).and_then(|v| SemVer::parse(&v)) {
        Some(v) => v < rel.version,
        None => true,
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
    let ca = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let cb = fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    if cfg!(windows) {
        ca.to_string_lossy().to_ascii_lowercase() == cb.to_string_lossy().to_ascii_lowercase()
    } else {
        ca == cb
    }
}

// ---------------------------------------------------------------------------
// Configuration & persisted state
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct OtaConfig {
    pub repo: String,
    pub api_base: String,
    pub allow_prerelease: bool,
    pub pin_tag: Option<String>,
    pub poll_interval_s: u64,
    /// Backend binary managed (and restarted) by `daemon`; a plain target for `apply`.
    pub binary: Option<PathBuf>,
    /// Extra binaries swapped in place (e.g. an agent copy). Never restarted.
    pub extra_binaries: Vec<PathBuf>,
    /// Also update the running `ferrum` (updater) binary itself.
    pub self_update: bool,
    /// Git checkouts fast-forwarded to the release tag (Python companions, docs).
    pub repo_dirs: Vec<PathBuf>,
    pub listen: Option<String>,
    pub backend_host: String,
    pub backend_port: u16,
    pub backend_args: Vec<String>,
    pub backend_args_alt: Vec<Vec<String>>,
    pub backend_stdout: Option<PathBuf>,
    pub backend_stderr: Option<PathBuf>,
    pub health_path: String,
    pub load_timeout_s: u64,
    pub hold_timeout_s: u64,
    pub drain_window_s: u64,
    pub max_defer_s: u64,
    pub respect_agent_status: bool,
    pub idle_cmd: Vec<String>,
    pub post_update_cmds: Vec<Vec<String>>,
    pub keep_backups: usize,
    pub allow_source_build: bool,
    pub verify_version: bool,
    pub require_checksum: bool,
    pub takeover: bool,
    pub state_file: PathBuf,
    pub log_file: Option<PathBuf>,
    pub work_dir: PathBuf,
}

impl OtaConfig {
    pub fn defaults(base: &Path) -> OtaConfig {
        OtaConfig {
            repo: DEFAULT_REPO.to_string(),
            api_base: DEFAULT_API.to_string(),
            allow_prerelease: false,
            pin_tag: None,
            poll_interval_s: 1800,
            binary: None,
            extra_binaries: Vec::new(),
            self_update: true,
            repo_dirs: Vec::new(),
            listen: None,
            backend_host: "127.0.0.1".to_string(),
            backend_port: 18080,
            backend_args: Vec::new(),
            backend_args_alt: Vec::new(),
            backend_stdout: None,
            backend_stderr: None,
            health_path: "/health".to_string(),
            load_timeout_s: 900,
            hold_timeout_s: 1800,
            drain_window_s: 1800,
            max_defer_s: 21600,
            respect_agent_status: true,
            idle_cmd: Vec::new(),
            post_update_cmds: Vec::new(),
            keep_backups: 3,
            allow_source_build: true,
            verify_version: true,
            require_checksum: true,
            takeover: true,
            state_file: base.join("ota-state.json"),
            log_file: Some(base.join("ota.log")),
            work_dir: base.join("ota-work"),
        }
    }

    fn backend_base(&self) -> String {
        format!("http://{}:{}", self.backend_host, self.backend_port)
    }

    /// Targets for one-shot `apply`: backend binary + extras + the running binary (deduplicated).
    fn apply_targets(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::new();
        let mut push = |p: PathBuf| {
            if !out.iter().any(|q| same_path(q, &p)) {
                out.push(p);
            }
        };
        if let Some(b) = &self.binary {
            push(b.clone());
        }
        for e in &self.extra_binaries {
            push(e.clone());
        }
        if self.self_update {
            if let Ok(exe) = std::env::current_exe() {
                push(exe);
            }
        }
        out
    }
}

fn resolve_path(base: &Path, s: &str) -> PathBuf {
    let p = expand_tilde(s.trim());
    if p.is_absolute() {
        p
    } else {
        base.join(p)
    }
}

fn jstrs(v: &json::Val, k: &str) -> Vec<String> {
    v.get(k)
        .and_then(|x| x.as_arr())
        .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

fn jstrss(v: &json::Val, k: &str) -> Vec<Vec<String>> {
    v.get(k)
        .and_then(|x| x.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|row| row.as_arr().map(|r| r.iter().filter_map(|s| s.as_str().map(String::from)).collect()))
                .filter(|r: &Vec<String>| !r.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub fn parse_config(v: &json::Val, base: &Path) -> OtaConfig {
    let mut c = OtaConfig::defaults(base);
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(|x| x.to_string());
    let n = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let b = |k: &str| v.get(k).and_then(|x| x.as_bool());
    if let Some(x) = s("repo") {
        c.repo = x;
    }
    if let Some(x) = s("api_base") {
        c.api_base = x;
    }
    if let Some(x) = b("allow_prerelease") {
        c.allow_prerelease = x;
    }
    c.pin_tag = s("pin_tag").filter(|t| !t.trim().is_empty());
    if let Some(x) = n("poll_interval_s") {
        c.poll_interval_s = x.max(60.0) as u64;
    }
    c.binary = s("binary").filter(|x| !x.trim().is_empty()).map(|x| resolve_path(base, &x));
    c.extra_binaries = jstrs(v, "extra_binaries").iter().map(|x| resolve_path(base, x)).collect();
    if let Some(x) = b("self_update") {
        c.self_update = x;
    }
    c.repo_dirs = jstrs(v, "repo_dirs").iter().map(|x| resolve_path(base, x)).collect();
    c.listen = s("listen").filter(|x| !x.trim().is_empty());
    if let Some(x) = s("backend_host") {
        c.backend_host = x;
    }
    if let Some(x) = n("backend_port") {
        c.backend_port = x as u16;
    }
    c.backend_args = jstrs(v, "backend_args");
    c.backend_args_alt = jstrss(v, "backend_args_alt");
    c.backend_stdout = s("backend_stdout").map(|x| resolve_path(base, &x));
    c.backend_stderr = s("backend_stderr").map(|x| resolve_path(base, &x));
    if let Some(x) = s("health_path") {
        c.health_path = x;
    }
    if let Some(x) = n("load_timeout_s") {
        c.load_timeout_s = x.max(10.0) as u64;
    }
    if let Some(x) = n("hold_timeout_s") {
        c.hold_timeout_s = x.max(10.0) as u64;
    }
    if let Some(x) = n("drain_window_s") {
        c.drain_window_s = x.max(0.0) as u64;
    }
    if let Some(x) = n("max_defer_s") {
        c.max_defer_s = x.max(0.0) as u64;
    }
    if let Some(x) = b("respect_agent_status") {
        c.respect_agent_status = x;
    }
    c.idle_cmd = jstrs(v, "idle_cmd");
    c.post_update_cmds = jstrss(v, "post_update_cmds");
    if let Some(x) = n("keep_backups") {
        c.keep_backups = (x.max(1.0)) as usize;
    }
    if let Some(x) = b("allow_source_build") {
        c.allow_source_build = x;
    }
    if let Some(x) = b("verify_version") {
        c.verify_version = x;
    }
    if let Some(x) = b("require_checksum") {
        c.require_checksum = x;
    }
    if let Some(x) = b("takeover") {
        c.takeover = x;
    }
    if let Some(x) = s("state_file") {
        c.state_file = resolve_path(base, &x);
    }
    if let Some(x) = s("log_file") {
        c.log_file = if x.trim().is_empty() { None } else { Some(resolve_path(base, &x)) };
    }
    if let Some(x) = s("work_dir") {
        c.work_dir = resolve_path(base, &x);
    }
    c
}

pub fn load_config(explicit: Option<&Path>) -> Result<OtaConfig, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    } else {
        candidates.push(PathBuf::from("ferrum-ota.json"));
        if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())) {
            candidates.push(dir.join("ota.json"));
        }
        candidates.push(expand_tilde("~/.ferrum/ota.json"));
    }
    for p in &candidates {
        if p.is_file() {
            let txt = fs::read_to_string(p).map_err(|e| format!("read {}: {}", p.display(), e))?;
            let v = json::parse(&txt).map_err(|e| format!("parse {}: {}", p.display(), e))?;
            let abs = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            let base = abs.parent().map(|d| d.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
            return Ok(parse_config(&v, &base));
        }
    }
    if let Some(p) = explicit {
        return Err(format!("config not found: {}", p.display()));
    }
    let base = expand_tilde("~/.ferrum");
    Ok(OtaConfig::defaults(&base))
}

type State = BTreeMap<String, json::Val>;

fn read_state(p: &Path) -> State {
    fs::read_to_string(p)
        .ok()
        .and_then(|t| json::parse(&t).ok())
        .and_then(|v| if let json::Val::Obj(m) = v { Some(m) } else { None })
        .unwrap_or_default()
}

fn write_state(p: &Path, st: &State) {
    if let Err(e) = atomic_write_str(p, &json::Val::Obj(st.clone()).to_json()) {
        olog(&format!("state write failed: {}", e));
    }
}

fn sset(st: &mut State, k: &str, v: json::Val) {
    st.insert(k.to_string(), v);
}

fn jsv(s: &str) -> json::Val {
    json::Val::Str(s.to_string())
}

fn jnv(n: f64) -> json::Val {
    json::Val::Num(n)
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 client (plain http:// for loopback probes & tests) with framing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Framing {
    None,
    Length(usize),
    Chunked,
    UntilClose,
}

impl Framing {
    fn from_head(head: &str, head_only: bool, status: u16) -> Framing {
        if head_only || status == 204 || status == 304 || (100..200).contains(&status) {
            return Framing::None;
        }
        let mut cl = None;
        let mut chunked = false;
        for line in head.split("\r\n").skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim();
                if k.eq_ignore_ascii_case("content-length") {
                    cl = v.trim().parse().ok();
                } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                    chunked = true;
                }
            }
        }
        if chunked {
            Framing::Chunked
        } else if let Some(n) = cl {
            Framing::Length(n)
        } else {
            Framing::UntilClose
        }
    }
}

/// Incremental chunked-transfer framing tracker (detects the terminal chunk + trailers).
#[derive(Default)]
struct ChunkTracker {
    state: u8,
    remaining: usize,
    line: Vec<u8>,
    crlf_left: u8,
    done: bool,
}

impl ChunkTracker {
    fn feed(&mut self, data: &[u8]) {
        let mut i = 0usize;
        while i < data.len() && !self.done {
            match self.state {
                0 => {
                    let b = data[i];
                    i += 1;
                    if b == b'\n' {
                        let line = String::from_utf8_lossy(&self.line).to_string();
                        self.line.clear();
                        let hex = line.split(';').next().unwrap_or("").trim();
                        let n = usize::from_str_radix(hex, 16).unwrap_or(0);
                        if n == 0 {
                            self.state = 3;
                        } else {
                            self.remaining = n;
                            self.state = 1;
                        }
                    } else if b != b'\r' {
                        self.line.push(b);
                    }
                }
                1 => {
                    let take = (data.len() - i).min(self.remaining);
                    i += take;
                    self.remaining -= take;
                    if self.remaining == 0 {
                        self.state = 2;
                        self.crlf_left = 2;
                    }
                }
                2 => {
                    i += 1;
                    self.crlf_left = self.crlf_left.saturating_sub(1);
                    if self.crlf_left == 0 {
                        self.state = 0;
                    }
                }
                _ => {
                    let b = data[i];
                    i += 1;
                    if b == b'\n' {
                        if self.line.is_empty() {
                            self.done = true;
                        }
                        self.line.clear();
                    } else if b != b'\r' {
                        self.line.push(b);
                    }
                }
            }
        }
    }
}

fn dechunk(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let Some(nl) = raw[i..].windows(2).position(|w| w == b"\r\n") else { break };
        let hdr = String::from_utf8_lossy(&raw[i..i + nl]).to_string();
        let n = usize::from_str_radix(hdr.split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
        i += nl + 2;
        if n == 0 || i + n > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[i..i + n]);
        i += n + 2;
    }
    out
}

/// Reads until the end of an HTTP head (`\r\n\r\n`). Returns the index of the separator.
fn read_head(s: &mut TcpStream, buf: &mut Vec<u8>, max: usize) -> Option<usize> {
    let mut chunk = [0u8; 8192];
    let mut scanned = 0usize;
    loop {
        if buf.len() >= 4 {
            let from = scanned.saturating_sub(3);
            if let Some(p) = buf[from..].windows(4).position(|w| w == b"\r\n\r\n") {
                return Some(from + p);
            }
            scanned = buf.len();
        }
        if buf.len() > max {
            return None;
        }
        match s.read(&mut chunk) {
            Ok(0) => return None,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

fn read_http_message(s: &mut TcpStream, head_only: bool) -> Result<(u16, Vec<u8>), String> {
    let mut buf = Vec::with_capacity(4096);
    let he = read_head(s, &mut buf, 256 * 1024).ok_or("no HTTP response head")?;
    let head = String::from_utf8_lossy(&buf[..he]).to_string();
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .ok_or("bad HTTP status line")?;
    let mut body = buf[he + 4..].to_vec();
    let mut chunk = [0u8; 16384];
    match Framing::from_head(&head, head_only, status) {
        Framing::None => body.clear(),
        Framing::Length(n) => {
            while body.len() < n {
                match s.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(k) => body.extend_from_slice(&chunk[..k]),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("read body: {}", e)),
                }
            }
            body.truncate(n);
        }
        Framing::Chunked => {
            let mut tr = ChunkTracker::default();
            tr.feed(&body);
            while !tr.done {
                match s.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(k) => {
                        tr.feed(&chunk[..k]);
                        body.extend_from_slice(&chunk[..k]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("read chunked body: {}", e)),
                }
            }
            body = dechunk(&body);
        }
        Framing::UntilClose => loop {
            match s.read(&mut chunk) {
                Ok(0) => break,
                Ok(k) => body.extend_from_slice(&chunk[..k]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        },
    }
    Ok((status, body))
}

fn http_plain(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<(u16, Vec<u8>), String> {
    let rest = url.strip_prefix("http://").ok_or_else(|| format!("not an http:// URL: {}", url))?;
    let (hp, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let addr = hp
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}: {}", hp, e))?
        .next()
        .ok_or_else(|| format!("resolve {}: no address", hp))?;
    let mut s = TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("connect {}: {}", hp, e))?;
    let _ = s.set_read_timeout(Some(timeout));
    let _ = s.set_write_timeout(Some(timeout));
    let _ = s.set_nodelay(true);
    let b = body.unwrap_or(&[]);
    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nUser-Agent: ferrum-ota/{}\r\nContent-Length: {}\r\n",
        method,
        path,
        hp,
        FERRUM_VERSION,
        b.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{}: {}\r\n", k, v));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes())
        .and_then(|_| s.write_all(b))
        .map_err(|e| format!("send {}: {}", url, e))?;
    read_http_message(&mut s, method == "HEAD")
}

fn health_at(base: &str, path: &str) -> bool {
    matches!(http_plain("GET", &format!("{}{}", base, path), &[], None, Duration::from_secs(3)), Ok((200, _)))
}

// ---------------------------------------------------------------------------
// Release discovery, download & verification
// ---------------------------------------------------------------------------

fn github_headers() -> Vec<(String, String)> {
    let mut h = vec![
        ("Accept".to_string(), "application/vnd.github+json".to_string()),
        ("X-GitHub-Api-Version".to_string(), "2022-11-28".to_string()),
    ];
    if let Ok(t) = std::env::var("FERRUM_OTA_GITHUB_TOKEN").or_else(|_| std::env::var("GITHUB_TOKEN")) {
        if !t.trim().is_empty() {
            h.push(("Authorization".to_string(), format!("Bearer {}", t.trim())));
        }
    }
    h
}

fn api_get(url: &str) -> Result<(u16, Vec<u8>), String> {
    if url.starts_with("http://") {
        http_plain("GET", url, &github_headers(), None, Duration::from_secs(30))
    } else {
        http_request("GET", url, &github_headers(), None, 30).map(|r| (r.status, r.body))
    }
}

pub fn fetch_release(cfg: &OtaConfig) -> Result<ReleaseInfo, String> {
    let base = cfg.api_base.trim_end_matches('/');
    let url = if let Some(tag) = &cfg.pin_tag {
        format!("{}/repos/{}/releases/tags/{}", base, cfg.repo, tag)
    } else if cfg.allow_prerelease {
        format!("{}/repos/{}/releases?per_page=20", base, cfg.repo)
    } else {
        format!("{}/repos/{}/releases/latest", base, cfg.repo)
    };
    let (status, body) = api_get(&url)?;
    if status != 200 {
        return Err(format!("release API HTTP {} for {}", status, url));
    }
    let v = json::parse(&String::from_utf8_lossy(&body)).map_err(|e| format!("release JSON: {}", e))?;
    if let Some(arr) = v.as_arr() {
        return arr
            .iter()
            .filter_map(parse_release)
            .filter(|r| !r.draft)
            .max_by(|a, b| a.version.cmp(&b.version))
            .ok_or_else(|| "no published releases".to_string());
    }
    let r = parse_release(&v).ok_or("release JSON has no tag_name")?;
    if r.draft {
        return Err(format!("release {} is a draft", r.tag));
    }
    Ok(r)
}

fn download_to(url: &str, dest: &Path, timeout_s: u64) -> Result<(), String> {
    let part = with_suffix(dest, ".part");
    let _ = fs::remove_file(&part);
    if url.starts_with("http://") {
        let (st, body) = http_plain("GET", url, &[], None, Duration::from_secs(timeout_s))?;
        if st != 200 {
            return Err(format!("download {}: HTTP {}", url, st));
        }
        fs::write(&part, body).map_err(|e| format!("write {}: {}", part.display(), e))?;
    } else {
        let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
        let mut cmd = headless_command(curl);
        cmd.args(["-fsSL", "--retry", "3", "--retry-delay", "2", "--max-time", &timeout_s.to_string(), "-o"]);
        cmd.arg(&part);
        cmd.args(["--config", "-"]);
        let esc = url.replace('\\', "\\\\").replace('"', "\\\"");
        let cfg_txt = format!("url = \"{}\"\nuser-agent = \"ferrum-ota/{}\"\n", esc, FERRUM_VERSION);
        let (code, _out, err) = run_process_with_timeout(cmd, Some(cfg_txt.as_bytes()), timeout_s + 30)?;
        if code != 0 {
            let _ = fs::remove_file(&part);
            return Err(format!("download failed (curl exit {}): {}", code, err.trim()));
        }
    }
    let _ = fs::remove_file(dest);
    fs::rename(&part, dest).map_err(|e| format!("rename {}: {}", dest.display(), e))
}

#[cfg(unix)]
fn set_executable(p: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o755));
}

#[cfg(not(unix))]
fn set_executable(_p: &Path) {}

enum ArtErr {
    Transient(String),
    Fatal(String),
}

impl ArtErr {
    fn msg(&self) -> &str {
        match self {
            ArtErr::Transient(s) | ArtErr::Fatal(s) => s.as_str(),
        }
    }
}

fn verify_artifact_version(cfg: &OtaConfig, path: &Path, rel: &ReleaseInfo) -> Result<(), ArtErr> {
    if !cfg.verify_version {
        return Ok(());
    }
    match binary_version(path) {
        Some(v) if v == rel.version_str => Ok(()),
        other => Err(ArtErr::Fatal(format!(
            "{} reports version {:?}, expected {}",
            path.display(),
            other,
            rel.version_str
        ))),
    }
}

/// Downloads + verifies the platform asset of `rel` (or builds it from source at the tag).
fn obtain_artifact(cfg: &OtaConfig, rel: &ReleaseInfo) -> Result<PathBuf, ArtErr> {
    let triple = platform_triple();
    let dl_dir = cfg.work_dir.join("downloads").join(sanitize(&rel.tag));
    fs::create_dir_all(&dl_dir).map_err(|e| ArtErr::Transient(format!("mkdir {}: {}", dl_dir.display(), e)))?;
    let Some(asset) = pick_asset(rel, &triple) else {
        if cfg.allow_source_build {
            return source_build(cfg, rel, &dl_dir);
        }
        return Err(ArtErr::Fatal(format!("release {} has no asset for {}", rel.tag, triple)));
    };
    let dest = dl_dir.join(sanitize(&asset.name));
    let sums = rel
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS") || a.name.eq_ignore_ascii_case("SHA256SUMS.txt"));
    let expected = match sums {
        Some(sa) => {
            let sp = dl_dir.join("SHA256SUMS");
            download_to(&sa.url, &sp, 120).map_err(ArtErr::Transient)?;
            let txt = fs::read_to_string(&sp).map_err(|e| ArtErr::Transient(format!("read SHA256SUMS: {}", e)))?;
            parse_sha256sums(&txt).get(&asset.name).cloned()
        }
        None => None,
    };
    if expected.is_none() && cfg.require_checksum {
        return Err(ArtErr::Fatal(format!("{}: SHA256SUMS has no entry for {}", rel.tag, asset.name)));
    }
    let cached_ok = match (&expected, fs::read(&dest)) {
        (Some(h), Ok(bytes)) => sha256_hex(&bytes) == *h,
        _ => false,
    };
    if !cached_ok {
        olog(&format!("downloading {} ({} bytes)", asset.name, asset.size));
        download_to(&asset.url, &dest, 900).map_err(ArtErr::Transient)?;
    }
    let bytes = fs::read(&dest).map_err(|e| ArtErr::Transient(format!("read {}: {}", dest.display(), e)))?;
    if asset.size > 0 && bytes.len() as u64 != asset.size {
        let _ = fs::remove_file(&dest);
        return Err(ArtErr::Transient(format!(
            "{}: size {} != advertised {}",
            asset.name,
            bytes.len(),
            asset.size
        )));
    }
    if let Some(h) = &expected {
        let got = sha256_hex(&bytes);
        if &got != h {
            let _ = fs::remove_file(&dest);
            return Err(ArtErr::Fatal(format!("sha256 mismatch for {}: expected {} got {}", asset.name, h, got)));
        }
    }
    drop(bytes);
    set_executable(&dest);
    verify_artifact_version(cfg, &dest, rel)?;
    olog(&format!("artifact ready: {} (sha256 {})", dest.display(), expected.as_deref().unwrap_or("unchecked")));
    Ok(dest)
}

fn source_build(cfg: &OtaConfig, rel: &ReleaseInfo, dl_dir: &Path) -> Result<PathBuf, ArtErr> {
    let cargo = if cfg!(windows) { "cargo.exe" } else { "cargo" };
    let mut probe = headless_command(cargo);
    probe.arg("--version");
    if !matches!(run_process_with_timeout(probe, None, 30), Ok((0, _, _))) {
        return Err(ArtErr::Fatal(format!("release {} has no platform asset and cargo is unavailable", rel.tag)));
    }
    let src = cfg.work_dir.join(format!("src-{}", sanitize(&rel.tag)));
    let _ = fs::remove_dir_all(&src);
    let url = format!("https://github.com/{}.git", cfg.repo);
    olog(&format!("no platform asset in {}; building from source ({})", rel.tag, url));
    let mut clone = headless_command("git");
    clone.args(["clone", "--depth", "1", "--branch", &rel.tag, &url]).arg(&src);
    let (code, _, err) = run_process_with_timeout(clone, None, 900).map_err(ArtErr::Transient)?;
    if code != 0 {
        return Err(ArtErr::Transient(format!("git clone {}: {}", rel.tag, tail_lines(&err, 3))));
    }
    let target_dir = cfg.work_dir.join("cargo-target");
    let mut build = headless_command(cargo);
    build
        .args(["build", "--release", "--manifest-path"])
        .arg(src.join("rust_backend").join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", &target_dir);
    let (code, _, err) = run_process_with_timeout(build, None, 3600).map_err(ArtErr::Transient)?;
    if code != 0 {
        return Err(ArtErr::Fatal(format!("cargo build {}: {}", rel.tag, tail_lines(&err, 4))));
    }
    let exe = target_dir.join("release").join(if cfg!(windows) { "ferrum.exe" } else { "ferrum" });
    let dest = dl_dir.join(asset_name_for(&rel.version_str, &platform_triple()));
    fs::copy(&exe, &dest).map_err(|e| ArtErr::Transient(format!("copy build output: {}", e)))?;
    let _ = fs::remove_dir_all(&src);
    set_executable(&dest);
    verify_artifact_version(cfg, &dest, rel)?;
    Ok(dest)
}

// ---------------------------------------------------------------------------
// Atomic install with backups & rollback
// ---------------------------------------------------------------------------

fn stage_next_to(target: &Path, src: &Path, tag: &str) -> Result<PathBuf, String> {
    let staged = with_suffix(target, &format!(".new-{}", sanitize(tag)));
    if let Some(dir) = target.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
    }
    let _ = fs::remove_file(&staged);
    fs::copy(src, &staged).map_err(|e| format!("stage {}: {}", staged.display(), e))?;
    set_executable(&staged);
    Ok(staged)
}

/// Swaps `staged` into `target`; returns the backup path of the previous binary (if any).
fn swap_in(target: &Path, staged: &Path, old_ver: &str) -> Result<Option<PathBuf>, String> {
    let backup = if target.exists() {
        let b = with_suffix(target, &format!(".bak-{}-{}", sanitize(old_ver), unix_now_secs()));
        fs::rename(target, &b).map_err(|e| format!("backup {}: {}", target.display(), e))?;
        Some(b)
    } else {
        None
    };
    if let Err(e) = fs::rename(staged, target) {
        if let Some(b) = &backup {
            let _ = fs::rename(b, target);
        }
        return Err(format!("install {}: {}", target.display(), e));
    }
    Ok(backup)
}

fn rollback(target: &Path, backup: Option<&Path>) -> Result<(), String> {
    let Some(b) = backup else { return Ok(()) };
    if target.exists() {
        let failed = with_suffix(target, &format!(".failed-{}", unix_now_secs()));
        fs::rename(target, &failed).map_err(|e| format!("set aside {}: {}", target.display(), e))?;
    }
    fs::rename(b, target).map_err(|e| format!("restore {}: {}", target.display(), e))
}

fn prune_backups(target: &Path, keep: usize) {
    let dir = target.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let Some(name) = target.file_name().and_then(|n| n.to_str()) else { return };
    for (prefix, k) in [(format!("{}.bak-", name), keep.max(1)), (format!("{}.failed-", name), 1usize)] {
        let mut v: Vec<(SystemTime, String, PathBuf)> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                if n.starts_with(&prefix) {
                    let m = e.metadata().and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH);
                    Some((m, n, e.path()))
                } else {
                    None
                }
            })
            .collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, _, p) in v.into_iter().skip(k) {
            // A backup still mapped by a running process (Windows) simply stays until next prune.
            let _ = fs::remove_file(p);
        }
    }
}

fn install_binary(cfg: &OtaConfig, target: &Path, art: &Path, rel: &ReleaseInfo) -> Result<(), String> {
    let old = binary_version(target).unwrap_or_else(|| "none".to_string());
    let staged = stage_next_to(target, art, &rel.tag)?;
    let backup = swap_in(target, &staged, &old)?;
    if cfg.verify_version {
        let now = binary_version(target);
        if now.as_deref() != Some(rel.version_str.as_str()) {
            let _ = rollback(target, backup.as_deref());
            return Err(format!(
                "{}: installed binary reports {:?} (expected {}), rolled back",
                target.display(),
                now,
                rel.version_str
            ));
        }
    }
    prune_backups(target, cfg.keep_backups);
    olog(&format!("installed {}: {} -> {}", target.display(), old, rel.version_str));
    Ok(())
}

fn git_ff_to_tag(dir: &Path, tag: &str) -> Result<(), String> {
    if !dir.join(".git").exists() {
        return Err(format!("{} is not a git checkout; skipped", dir.display()));
    }
    let mut fetch = headless_command("git");
    fetch.arg("-C").arg(dir).args(["fetch", "--force", "--tags", "origin"]);
    let (code, _, err) = run_process_with_timeout(fetch, None, 180)?;
    if code != 0 {
        return Err(format!("git fetch in {}: {}", dir.display(), tail_lines(&err, 2)));
    }
    let mut merge = headless_command("git");
    merge.arg("-C").arg(dir).args(["merge", "--ff-only", &format!("{}^{{commit}}", tag)]);
    let (code, _, err) = run_process_with_timeout(merge, None, 120)?;
    if code != 0 {
        return Err(format!("{}: cannot fast-forward to {} ({}); left unchanged", dir.display(), tag, tail_lines(&err, 2)));
    }
    olog(&format!("repo {} fast-forwarded to {}", dir.display(), tag));
    Ok(())
}

fn run_hooks(cmds: &[Vec<String>]) {
    for c in cmds {
        let Some(prog) = c.first() else { continue };
        let mut cmd = headless_command(prog);
        cmd.args(&c[1..]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        match cmd.spawn() {
            Ok(mut child) => {
                olog(&format!("post-update hook started: {}", prog));
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            }
            Err(e) => olog(&format!("post-update hook {} failed to start: {}", prog, e)),
        }
    }
}

// ---------------------------------------------------------------------------
// One-shot apply (`ferrum ota apply`)
// ---------------------------------------------------------------------------

pub fn apply_once(cfg: &OtaConfig, force: bool, dry_run: bool) -> Result<String, String> {
    let rel = fetch_release(cfg)?;
    let mut st = read_state(&cfg.state_file);
    sset(&mut st, "last_check", jsv(&iso_timestamp_now()));
    sset(&mut st, "latest_tag", jsv(&rel.tag));
    let targets = cfg.apply_targets();
    let need: Vec<PathBuf> = targets.iter().filter(|t| force || needs_update(t, &rel)).cloned().collect();
    if need.is_empty() {
        write_state(&cfg.state_file, &st);
        return Ok(format!("up to date with {} ({} target(s))", rel.tag, targets.len()));
    }
    let names: Vec<String> = need.iter().map(|p| p.display().to_string()).collect();
    if dry_run {
        return Ok(format!("would update to {}: {}", rel.tag, names.join(", ")));
    }
    olog(&format!("update {} available for {}", rel.tag, names.join(", ")));
    let art = obtain_artifact(cfg, &rel).map_err(|e| {
        let m = e.msg().to_string();
        olog(&m);
        m
    })?;
    let mut errs = Vec::new();
    for t in &need {
        if let Err(e) = install_binary(cfg, t, &art, &rel) {
            olog(&e);
            errs.push(e);
        }
    }
    for d in &cfg.repo_dirs {
        if let Err(e) = git_ff_to_tag(d, &rel.tag) {
            olog(&e);
        }
    }
    if errs.len() < need.len() {
        run_hooks(&cfg.post_update_cmds);
    }
    sset(&mut st, "last_update", jsv(&iso_timestamp_now()));
    sset(&mut st, "last_update_tag", jsv(&rel.tag));
    sset(&mut st, "last_error", if errs.is_empty() { json::Val::Null } else { jsv(&errs.join("; ")) });
    write_state(&cfg.state_file, &st);
    if errs.is_empty() {
        let m = format!("updated {} target(s) to {}", need.len(), rel.tag);
        olog(&m);
        Ok(m)
    } else {
        Err(errs.join("; "))
    }
}

// ---------------------------------------------------------------------------
// Gateway: request-aware relay that holds (never refuses) requests during swaps
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GwMode {
    Run,
    Hold,
}

pub struct Gateway {
    mode: Mutex<GwMode>,
    cv: Condvar,
    in_flight: AtomicUsize,
    served: AtomicU64,
    held: AtomicU64,
    rejected: AtomicU64,
    backend: Mutex<SocketAddr>,
    hold_timeout: Duration,
    phase: Mutex<String>,
    status: Mutex<State>,
    check_now: AtomicBool,
    reinstall_now: AtomicBool,
    handoff_now: AtomicBool,
    stop: AtomicBool,
}

struct FlightGuard<'a>(&'a Gateway);

impl<'a> FlightGuard<'a> {
    fn new(g: &'a Gateway) -> Self {
        g.in_flight.fetch_add(1, Ordering::SeqCst);
        FlightGuard(g)
    }
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Gateway {
    pub fn new(backend: SocketAddr, hold_timeout: Duration) -> Arc<Gateway> {
        Arc::new(Gateway {
            mode: Mutex::new(GwMode::Run),
            cv: Condvar::new(),
            in_flight: AtomicUsize::new(0),
            served: AtomicU64::new(0),
            held: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            backend: Mutex::new(backend),
            hold_timeout,
            phase: Mutex::new("starting".to_string()),
            status: Mutex::new(State::new()),
            check_now: AtomicBool::new(false),
            reinstall_now: AtomicBool::new(false),
            handoff_now: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        })
    }

    pub fn set_mode(&self, m: GwMode) {
        if let Ok(mut g) = self.mode.lock() {
            *g = m;
        }
        self.cv.notify_all();
    }

    pub fn mode(&self) -> GwMode {
        self.mode.lock().map(|g| *g).unwrap_or(GwMode::Run)
    }

    pub fn set_phase(&self, p: &str) {
        if let Ok(mut g) = self.phase.lock() {
            *g = p.to_string();
        }
    }

    pub fn phase(&self) -> String {
        self.phase.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    fn wait_run(&self) -> bool {
        let Ok(mut g) = self.mode.lock() else { return false };
        if *g == GwMode::Run {
            return true;
        }
        self.held.fetch_add(1, Ordering::Relaxed);
        let deadline = Instant::now() + self.hold_timeout;
        while *g == GwMode::Hold {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            match self.cv.wait_timeout(g, deadline - now) {
                Ok((ng, _)) => g = ng,
                Err(_) => return false,
            }
        }
        true
    }

    pub fn wait_drained(&self, timeout: Duration) -> bool {
        let t = Instant::now();
        while self.in_flight() > 0 {
            if t.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }

    fn status_json(&self) -> String {
        let mut st = self.status.lock().map(|g| g.clone()).unwrap_or_default();
        sset(&mut st, "mode", jsv(if self.mode() == GwMode::Run { "run" } else { "hold" }));
        sset(&mut st, "phase", jsv(&self.phase()));
        sset(&mut st, "in_flight", jnv(self.in_flight() as f64));
        sset(&mut st, "served", jnv(self.served.load(Ordering::Relaxed) as f64));
        sset(&mut st, "held", jnv(self.held.load(Ordering::Relaxed) as f64));
        sset(&mut st, "rejected", jnv(self.rejected.load(Ordering::Relaxed) as f64));
        json::Val::Obj(st).to_json()
    }
}

pub fn spawn_gateway(gw: Arc<Gateway>, listener: Arc<TcpListener>) -> std::thread::JoinHandle<()> {
    let _ = listener.set_nonblocking(true);
    std::thread::Builder::new()
        .name("ota-gateway".to_string())
        .spawn(move || loop {
            if gw.stop.load(Ordering::SeqCst) {
                break;
            }
            match listener.accept() {
                Ok((s, peer)) => {
                    let g = gw.clone();
                    let _ = std::thread::Builder::new()
                        .name("ota-gw-conn".to_string())
                        .stack_size(256 * 1024)
                        .spawn(move || handle_client(&g, s, peer));
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(2)),
                Err(_) => std::thread::sleep(Duration::from_millis(25)),
            }
        })
        .expect("spawn ota gateway thread")
}

fn write_simple(client: &mut TcpStream, code: u16, reason: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        code,
        reason,
        body.len(),
        body
    );
    let _ = client.write_all(resp.as_bytes());
    let _ = client.flush();
    let _ = client.shutdown(Shutdown::Write);
}

fn handle_control(gw: &Gateway, client: &mut TcpStream, method: &str, path: &str, peer: SocketAddr) {
    let local = peer.ip().is_loopback();
    match (method, path) {
        ("GET", "/ota/status") => write_simple(client, 200, "OK", &gw.status_json()),
        ("POST", "/ota/check") | ("POST", "/ota/reinstall") | ("POST", "/ota/handoff") if !local => {
            write_simple(client, 403, "Forbidden", r#"{"error":"control endpoints are loopback-only"}"#)
        }
        ("POST", "/ota/check") => {
            gw.check_now.store(true, Ordering::SeqCst);
            write_simple(client, 202, "Accepted", r#"{"queued":"check"}"#)
        }
        ("POST", "/ota/reinstall") => {
            gw.reinstall_now.store(true, Ordering::SeqCst);
            write_simple(client, 202, "Accepted", r#"{"queued":"reinstall"}"#)
        }
        ("POST", "/ota/handoff") => {
            gw.handoff_now.store(true, Ordering::SeqCst);
            write_simple(client, 202, "Accepted", r#"{"queued":"handoff"}"#)
        }
        _ => write_simple(client, 404, "Not Found", r#"{"error":"unknown ota endpoint"}"#),
    }
}

fn handle_client(gw: &Gateway, mut client: TcpStream, peer: SocketAddr) {
    let _ = client.set_nonblocking(false);
    let _ = client.set_nodelay(true);
    let _ = client.set_read_timeout(Some(Duration::from_secs(120)));
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let Some(head_end) = read_head(&mut client, &mut buf, 64 * 1024) else { return };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let req_line = lines.next().unwrap_or("").to_string();
    let mut rl = req_line.split_whitespace();
    let method = rl.next().unwrap_or("").to_string();
    let target = rl.next().unwrap_or("/").to_string();
    let path = target.split('?').next().unwrap_or("/").to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
        .collect();
    let hget = |name: &str| headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone());

    if path.starts_with("/ota/") {
        handle_control(gw, &mut client, &method, &path, peer);
        return;
    }
    if gw.mode() == GwMode::Hold && (path == "/health" || path == "/v1/health") {
        let mut body = String::from(r#"{"status":"loading","ota_phase":"#);
        json::write_str(&mut body, &gw.phase());
        body.push('}');
        write_simple(&mut client, 503, "Service Unavailable", &body);
        return;
    }

    let upgrade = hget("upgrade").is_some();
    let chunked_req = hget("transfer-encoding").map(|v| v.to_ascii_lowercase().contains("chunked")).unwrap_or(false);
    let raw_mode = upgrade || chunked_req;
    if hget("expect").map(|v| v.eq_ignore_ascii_case("100-continue")).unwrap_or(false) {
        let _ = client.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    let mut body: Vec<u8> = buf[head_end + 4..].to_vec();
    if !raw_mode {
        let cl = hget("content-length").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        if cl > 512 * 1024 * 1024 {
            write_simple(&mut client, 413, "Payload Too Large", r#"{"error":"request body too large"}"#);
            return;
        }
        let mut chunk = [0u8; 16384];
        while body.len() < cl {
            match client.read(&mut chunk) {
                Ok(0) => return,
                Ok(n) => body.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return,
            }
        }
        body.truncate(cl);
    }

    let xff = match hget("x-forwarded-for") {
        Some(prev) => format!("{}, {}", prev, peer.ip()),
        None => peer.ip().to_string(),
    };
    let mut up_head = String::with_capacity(head.len() + 96);
    up_head.push_str(&req_line);
    up_head.push_str("\r\n");
    for (k, v) in &headers {
        let kl = k.to_ascii_lowercase();
        let skip = kl == "expect"
            || kl == "x-forwarded-for"
            || (!raw_mode && matches!(kl.as_str(), "connection" | "keep-alive" | "proxy-connection"));
        if !skip {
            up_head.push_str(k);
            up_head.push_str(": ");
            up_head.push_str(v);
            up_head.push_str("\r\n");
        }
    }
    up_head.push_str("X-Forwarded-For: ");
    up_head.push_str(&xff);
    up_head.push_str("\r\n");
    if !raw_mode {
        up_head.push_str("Connection: close\r\n");
    }
    up_head.push_str("\r\n");

    // Gate on Run, then connect; requests arriving during a swap wait here instead of failing.
    let started = Instant::now();
    let (mut up, _guard) = loop {
        if !gw.wait_run() {
            gw.rejected.fetch_add(1, Ordering::Relaxed);
            write_simple(&mut client, 503, "Service Unavailable", r#"{"error":"ota hold timeout"}"#);
            return;
        }
        let guard = FlightGuard::new(gw);
        let addr = gw.backend.lock().map(|a| *a).unwrap_or_else(|p| *p.into_inner());
        match TcpStream::connect_timeout(&addr, Duration::from_secs(3)) {
            Ok(s) => break (s, guard),
            Err(_) => {
                drop(guard);
                if started.elapsed() > gw.hold_timeout {
                    gw.rejected.fetch_add(1, Ordering::Relaxed);
                    write_simple(&mut client, 502, "Bad Gateway", r#"{"error":"backend unavailable"}"#);
                    return;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    };
    let _ = up.set_nodelay(true);
    if up.write_all(up_head.as_bytes()).and_then(|_| up.write_all(&body)).is_err() {
        write_simple(&mut client, 502, "Bad Gateway", r#"{"error":"backend write failed"}"#);
        return;
    }

    if raw_mode {
        let _ = client.set_read_timeout(None);
        let _ = up.set_read_timeout(None);
        if let (Ok(mut c2), Ok(mut u2)) = (client.try_clone(), up.try_clone()) {
            let t = std::thread::spawn(move || {
                let _ = std::io::copy(&mut c2, &mut u2);
                let _ = u2.shutdown(Shutdown::Write);
            });
            let _ = std::io::copy(&mut up, &mut client);
            let _ = client.shutdown(Shutdown::Both);
            let _ = t.join();
        }
        gw.served.fetch_add(1, Ordering::Relaxed);
        return;
    }

    // Response: rewrite hop-by-hop headers, then stream exactly one framed message.
    let _ = up.set_read_timeout(Some(Duration::from_secs(3600)));
    let _ = client.set_write_timeout(Some(Duration::from_secs(600)));
    let mut rbuf = Vec::with_capacity(8192);
    let Some(rhe) = read_head(&mut up, &mut rbuf, 256 * 1024) else {
        if rbuf.is_empty() {
            write_simple(&mut client, 502, "Bad Gateway", r#"{"error":"backend closed without response"}"#);
        } else {
            let _ = client.write_all(&rbuf);
        }
        return;
    };
    let rhead = String::from_utf8_lossy(&rbuf[..rhe]).to_string();
    let status: u16 = rhead.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(502);
    let mut out = String::with_capacity(rhead.len() + 32);
    for (i, line) in rhead.split("\r\n").enumerate() {
        if i > 0 {
            if let Some((k, _)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                if kl == "connection" || kl == "keep-alive" {
                    continue;
                }
            }
        }
        out.push_str(line);
        out.push_str("\r\n");
    }
    out.push_str("Connection: close\r\n\r\n");
    if client.write_all(out.as_bytes()).is_err() {
        return;
    }
    let first = rbuf[rhe + 4..].to_vec();
    let framing = Framing::from_head(&rhead, method.eq_ignore_ascii_case("HEAD"), status);
    let mut chunk = [0u8; 16384];
    match framing {
        Framing::None => {}
        Framing::Length(n) => {
            let mut sent = first.len().min(n);
            if client.write_all(&first[..sent]).is_err() {
                return;
            }
            while sent < n {
                match up.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(k) => {
                        let k = k.min(n - sent);
                        if client.write_all(&chunk[..k]).is_err() {
                            return;
                        }
                        sent += k;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        Framing::Chunked => {
            let mut tr = ChunkTracker::default();
            tr.feed(&first);
            if client.write_all(&first).is_err() {
                return;
            }
            while !tr.done {
                match up.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(k) => {
                        tr.feed(&chunk[..k]);
                        if client.write_all(&chunk[..k]).is_err() {
                            return;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        Framing::UntilClose => {
            if client.write_all(&first).is_err() {
                return;
            }
            let _ = std::io::copy(&mut up, &mut client);
        }
    }
    let _ = client.flush();
    let _ = client.shutdown(Shutdown::Write);
    gw.served.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Listening-socket inheritance for gateway self-handoff
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod inherit {
    use std::net::TcpListener;
    use std::os::windows::io::{AsRawSocket, FromRawSocket, RawSocket};

    #[link(name = "kernel32")]
    extern "system" {
        fn SetHandleInformation(h: *mut core::ffi::c_void, mask: u32, flags: u32) -> i32;
    }
    const HANDLE_FLAG_INHERIT: u32 = 1;

    pub fn raw(l: &TcpListener) -> u64 {
        l.as_raw_socket()
    }

    pub fn set_inheritable(l: &TcpListener, on: bool) -> bool {
        let h = l.as_raw_socket() as usize as *mut core::ffi::c_void;
        unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT, if on { HANDLE_FLAG_INHERIT } else { 0 }) != 0 }
    }

    /// # Safety
    /// `v` must be a listening socket handle inherited from the parent daemon.
    pub unsafe fn from_raw(v: u64) -> TcpListener {
        // Make sure Winsock is initialised in this process before touching the handle.
        let _ = std::net::UdpSocket::bind("127.0.0.1:0");
        TcpListener::from_raw_socket(v as RawSocket)
    }
}

#[cfg(unix)]
mod inherit {
    use std::net::TcpListener;
    use std::os::unix::io::{AsRawFd, FromRawFd};

    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_GETFD: i32 = 1;
    const F_SETFD: i32 = 2;
    const FD_CLOEXEC: i32 = 1;

    pub fn raw(l: &TcpListener) -> u64 {
        l.as_raw_fd() as u64
    }

    pub fn set_inheritable(l: &TcpListener, on: bool) -> bool {
        let fd = l.as_raw_fd();
        unsafe {
            let flags = fcntl(fd, F_GETFD);
            if flags < 0 {
                return false;
            }
            let nf = if on { flags & !FD_CLOEXEC } else { flags | FD_CLOEXEC };
            fcntl(fd, F_SETFD, nf) == 0
        }
    }

    /// # Safety
    /// `v` must be a listening socket fd inherited from the parent daemon.
    pub unsafe fn from_raw(v: u64) -> TcpListener {
        TcpListener::from_raw_fd(v as i32)
    }
}

// ---------------------------------------------------------------------------
// Process helpers
// ---------------------------------------------------------------------------

fn run_quiet(prog: &str, args: &[&str], timeout: u64) -> Option<(i32, String)> {
    let mut c = headless_command(prog);
    c.args(args);
    run_process_with_timeout(c, None, timeout).ok().map(|(code, out, _)| (code, out))
}

#[cfg(windows)]
fn find_listen_pid(port: u16) -> Option<u32> {
    let (_, out) = run_quiet("netstat", &["-ano", "-p", "TCP"], 30)?;
    let suffix = format!(":{}", port);
    for line in out.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() >= 5
            && t[0].eq_ignore_ascii_case("TCP")
            && t[1].ends_with(&suffix)
            && (t[2].ends_with(":0") || t[3].eq_ignore_ascii_case("LISTENING"))
        {
            if let Ok(pid) = t[t.len() - 1].parse::<u32>() {
                if pid != 0 {
                    return Some(pid);
                }
            }
        }
    }
    None
}

#[cfg(not(windows))]
fn find_listen_pid(port: u16) -> Option<u32> {
    let pat = format!(":{}", port);
    if let Some((_, out)) = run_quiet("ss", &["-ltnpH"], 20) {
        for line in out.lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() >= 4 && t[3].ends_with(&pat) {
                if let Some(i) = line.find("pid=") {
                    let digits: String = line[i + 4..].chars().take_while(|c| c.is_ascii_digit()).collect();
                    if let Ok(p) = digits.parse() {
                        return Some(p);
                    }
                }
            }
        }
    }
    let (_, out) = run_quiet("lsof", &["-nP", &format!("-iTCP:{}", port), "-sTCP:LISTEN", "-t"], 20)?;
    out.lines().next()?.trim().parse().ok()
}

#[cfg(windows)]
fn pid_alive(pid: u32) -> bool {
    run_quiet("tasklist", &["/FI", &format!("PID eq {}", pid), "/NH", "/FO", "CSV"], 20)
        .map(|(_, o)| o.contains(&format!("\"{}\"", pid)))
        .unwrap_or(false)
}

#[cfg(not(windows))]
fn pid_alive(pid: u32) -> bool {
    run_quiet("kill", &["-0", &pid.to_string()], 5).map(|(c, _)| c == 0).unwrap_or(false)
}

#[cfg(windows)]
fn kill_pid_tree(pid: u32) {
    let _ = run_quiet("taskkill", &["/PID", &pid.to_string(), "/T", "/F"], 30);
}

#[cfg(not(windows))]
fn kill_pid_tree(pid: u32) {
    let p = pid.to_string();
    let _ = run_quiet("kill", &["-TERM", &p], 5);
    let t = Instant::now();
    while pid_alive(pid) && t.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(200));
    }
    if pid_alive(pid) {
        let _ = run_quiet("kill", &["-KILL", &p], 5);
    }
}

fn wait_pid_exit(pid: u32, timeout: Duration) -> bool {
    let t = Instant::now();
    while pid_alive(pid) {
        if t.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    true
}

#[cfg(windows)]
fn process_cmdline(pid: u32) -> String {
    let q = format!("(Get-CimInstance Win32_Process -Filter 'ProcessId={}').CommandLine", pid);
    run_quiet("powershell", &["-NoProfile", "-NonInteractive", "-Command", &q], 40)
        .map(|(_, o)| o.trim().to_string())
        .unwrap_or_default()
}

#[cfg(not(windows))]
fn process_cmdline(pid: u32) -> String {
    fs::read(format!("/proc/{}/cmdline", pid))
        .map(|b| String::from_utf8_lossy(&b).replace('\0', " "))
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Backend lifecycle (daemon)
// ---------------------------------------------------------------------------

struct BackendProc {
    child: Option<Child>,
    pid: Option<u32>,
}

fn open_append(p: Option<&Path>) -> Stdio {
    p.and_then(|p| fs::OpenOptions::new().create(true).append(true).open(p).ok())
        .map(Stdio::from)
        .unwrap_or_else(Stdio::null)
}

fn backend_command(cfg: &OtaConfig, binary: &Path, args: &[String]) -> Command {
    // Strip any host/port from the configured args: the gateway owns the public port.
    let mut a: Vec<String> = Vec::with_capacity(args.len() + 4);
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--port" || args[i] == "--host" {
            i += 2;
            continue;
        }
        a.push(args[i].clone());
        i += 1;
    }
    a.extend(["--host".to_string(), cfg.backend_host.clone(), "--port".to_string(), cfg.backend_port.to_string()]);
    let mut cmd = headless_command(&binary.to_string_lossy());
    cmd.args(&a)
        .stdin(Stdio::null())
        .stdout(open_append(cfg.backend_stdout.as_deref()))
        .stderr(open_append(cfg.backend_stderr.as_deref()));
    if let Some(dir) = binary.parent().filter(|d| !d.as_os_str().is_empty()) {
        cmd.current_dir(dir);
    }
    cmd
}

fn wait_backend_healthy(cfg: &OtaConfig, child: &mut Child, timeout: Duration) -> bool {
    let base = cfg.backend_base();
    let t = Instant::now();
    loop {
        if health_at(&base, &cfg.health_path) {
            return true;
        }
        if let Ok(Some(_)) = child.try_wait() {
            return false;
        }
        if t.elapsed() > timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn start_backend(cfg: &OtaConfig, binary: &Path) -> Result<BackendProc, String> {
    let mut variants: Vec<Vec<String>> = vec![cfg.backend_args.clone()];
    variants.extend(cfg.backend_args_alt.iter().cloned());
    let mut last = String::from("no variants");
    for (i, args) in variants.iter().enumerate() {
        olog(&format!("starting backend variant {} ({})", i, binary.display()));
        let mut child = match backend_command(cfg, binary, args).spawn() {
            Ok(c) => c,
            Err(e) => {
                last = format!("spawn {}: {}", binary.display(), e);
                olog(&last);
                continue;
            }
        };
        let pid = child.id();
        let t0 = Instant::now();
        if wait_backend_healthy(cfg, &mut child, Duration::from_secs(cfg.load_timeout_s)) {
            olog(&format!("backend pid {} healthy after {:.1}s", pid, t0.elapsed().as_secs_f64()));
            return Ok(BackendProc { child: Some(child), pid: Some(pid) });
        }
        last = format!("variant {} (pid {}) not healthy within {}s", i, pid, cfg.load_timeout_s);
        olog(&last);
        let _ = child.kill();
        let _ = child.wait();
        std::thread::sleep(Duration::from_secs(2));
    }
    Err(format!("backend failed to start: {}", last))
}

fn stop_backend(bp: &mut BackendProc, cfg: &OtaConfig) {
    if let Some(mut c) = bp.child.take() {
        #[cfg(unix)]
        {
            let _ = run_quiet("kill", &["-TERM", &c.id().to_string()], 5);
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(15) {
                if let Ok(Some(_)) = c.try_wait() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
        let _ = c.kill();
        let _ = c.wait();
    } else if let Some(pid) = bp.pid {
        kill_pid_tree(pid);
        wait_pid_exit(pid, Duration::from_secs(60));
    }
    bp.pid = None;
    if let Some(addr) = format!("{}:{}", cfg.backend_host, cfg.backend_port).to_socket_addrs().ok().and_then(|mut i| i.next()) {
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(20) && TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok() {
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    // Give the GPU driver a moment to release the old process' VRAM.
    std::thread::sleep(Duration::from_millis(1500));
}

/// Idle when no slot is generating, (strict) the agent is idle and `idle_cmd` exits 0.
fn backend_idle_at(cfg: &OtaConfig, base: &str, strict: bool) -> (bool, String) {
    let t = Duration::from_secs(5);
    if let Ok((200, body)) = http_plain("GET", &format!("{}/slots", base), &[], None, t) {
        if let Ok(v) = json::parse(&String::from_utf8_lossy(&body)) {
            if let Some(arr) = v.as_arr() {
                let busy = arr
                    .iter()
                    .filter(|s| s.get("is_processing").and_then(|x| x.as_bool()).unwrap_or(false))
                    .count();
                if busy > 0 {
                    return (false, format!("{} slot(s) processing", busy));
                }
            }
        }
    }
    if strict && cfg.respect_agent_status {
        if let Ok((200, body)) = http_plain("GET", &format!("{}/v1/agent/status", base), &[], None, t) {
            if let Ok(v) = json::parse(&String::from_utf8_lossy(&body)) {
                let running = v.get("state").and_then(|x| x.as_str()) == Some("running");
                let bg = v.get("bg_running").and_then(|x| x.as_f64()).unwrap_or(0.0) > 0.0;
                if running || bg {
                    return (false, "agent task running".to_string());
                }
            }
        }
    }
    if strict && !cfg.idle_cmd.is_empty() {
        let mut c = headless_command(&cfg.idle_cmd[0]);
        c.args(&cfg.idle_cmd[1..]);
        match run_process_with_timeout(c, None, 60) {
            Ok((0, _, _)) => {}
            Ok((code, _, _)) => return (false, format!("idle_cmd reports busy (exit {})", code)),
            Err(e) => return (false, format!("idle_cmd error: {}", e)),
        }
    }
    (true, "idle".to_string())
}

/// Binds the public port, taking it over from a legacy server once that server is idle.
fn acquire_listener(cfg: &OtaConfig, listen: &str) -> Result<(TcpListener, Option<u32>), String> {
    match TcpListener::bind(listen) {
        Ok(l) => return Ok((l, None)),
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && cfg.takeover => {
            olog(&format!("{} is in use; attempting legacy takeover", listen));
        }
        Err(e) => return Err(format!("bind {}: {}", listen, e)),
    }
    let port: u16 = listen
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
        .ok_or_else(|| format!("bad listen address {}", listen))?;
    let pid = find_listen_pid(port).ok_or_else(|| format!("port {} is busy and its owner is unknown", port))?;
    if pid == std::process::id() {
        return Err(format!("port {} already owned by this process", port));
    }
    let cmdline = process_cmdline(pid);
    if cmdline.contains(" ota ") && cmdline.contains("daemon") {
        return Err(format!("another ferrum ota daemon (pid {}) already serves :{}", pid, port));
    }
    olog(&format!("takeover: legacy pid {} owns :{}; waiting until it is idle", pid, port));
    let base = format!("http://127.0.0.1:{}", port);
    let t0 = Instant::now();
    let mut last_log = Instant::now() - Duration::from_secs(3600);
    loop {
        if !pid_alive(pid) {
            break;
        }
        let strict = t0.elapsed() < Duration::from_secs(cfg.max_defer_s);
        let (idle, why) = backend_idle_at(cfg, &base, strict);
        if idle {
            break;
        }
        if last_log.elapsed() >= Duration::from_secs(300) {
            olog(&format!("takeover: legacy server busy ({}); still waiting", why));
            last_log = Instant::now();
        }
        std::thread::sleep(Duration::from_secs(15));
    }
    // Start a tight bind loop *before* stopping the legacy process so the gap is ~milliseconds.
    let listen_s = listen.to_string();
    let binder = std::thread::spawn(move || -> Result<(TcpListener, u128), String> {
        let t = Instant::now();
        loop {
            match TcpListener::bind(&listen_s) {
                Ok(l) => return Ok((l, t.elapsed().as_millis())),
                Err(_) if t.elapsed() < Duration::from_secs(90) => std::thread::sleep(Duration::from_millis(2)),
                Err(e) => return Err(format!("bind {} after takeover: {}", listen_s, e)),
            }
        }
    });
    let tk = Instant::now();
    kill_pid_tree(pid);
    let (l, _) = binder.join().map_err(|_| "takeover bind thread panicked".to_string())??;
    olog(&format!(
        "takeover: stopped legacy pid {} and bound {} ({} ms after stop request)",
        pid,
        listen,
        tk.elapsed().as_millis()
    ));
    Ok((l, Some(pid)))
}

fn publish(cfg: &OtaConfig, gw: &Gateway, st: &mut State, bp: &BackendProc, backend_ver: &str) {
    sset(st, "daemon_pid", jnv(std::process::id() as f64));
    sset(st, "daemon_version", jsv(FERRUM_VERSION));
    sset(st, "daemon_ready", json::Val::Bool(true));
    sset(st, "backend_pid", bp.pid.map(|p| jnv(p as f64)).unwrap_or(json::Val::Null));
    sset(st, "backend_version", jsv(backend_ver));
    sset(st, "backend_port", jnv(cfg.backend_port as f64));
    sset(st, "listen", jsv(cfg.listen.as_deref().unwrap_or("")));
    sset(st, "phase", jsv(&gw.phase()));
    sset(st, "updated_at", jsv(&iso_timestamp_now()));
    write_state(&cfg.state_file, st);
    if let Ok(mut g) = gw.status.lock() {
        *g = st.clone();
    }
}

/// Hands the listening socket to a fresh daemon process started from `exe`, waits until it
/// serves, then drains and exits. Returns only if the handoff failed (current daemon keeps going).
fn handoff(cfg: &OtaConfig, gw: &Arc<Gateway>, listener: &Arc<TcpListener>, exe: &Path, cli_args: &[String], bp: &BackendProc) {
    gw.set_phase("handoff");
    let mut st = read_state(&cfg.state_file);
    sset(&mut st, "backend_pid", bp.pid.map(|p| jnv(p as f64)).unwrap_or(json::Val::Null));
    write_state(&cfg.state_file, &st);
    if !inherit::set_inheritable(listener, true) {
        olog("handoff: cannot mark the listening socket inheritable; keeping current daemon");
        gw.set_phase("running");
        return;
    }
    let mut cmd = headless_command(&exe.to_string_lossy());
    cmd.args(cli_args)
        .env(ENV_INHERIT, inherit::raw(listener).to_string())
        .env(ENV_HANDOFF_FROM, std::process::id().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let spawned = cmd.spawn();
    let _ = inherit::set_inheritable(listener, false);
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            olog(&format!("handoff: spawn {} failed: {}", exe.display(), e));
            gw.set_phase("running");
            return;
        }
    };
    let cpid = child.id();
    olog(&format!("handoff: started successor pid {} from {}", cpid, exe.display()));
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let st = read_state(&cfg.state_file);
        let ready = st.get("daemon_pid").and_then(|v| v.as_f64()).map(|p| p as u32) == Some(cpid)
            && st.get("daemon_ready").and_then(|v| v.as_bool()) == Some(true);
        if ready {
            break;
        }
        if let Ok(Some(status)) = child.try_wait() {
            olog(&format!("handoff: successor exited early ({}); keeping current daemon", status));
            gw.set_phase("running");
            return;
        }
        if Instant::now() > deadline {
            olog("handoff: successor not ready within 120s; keeping current daemon");
            let _ = child.kill();
            gw.set_phase("running");
            return;
        }
    }
    olog(&format!("handoff: successor pid {} is serving; draining {} request(s) and exiting", cpid, gw.in_flight()));
    gw.stop.store(true, Ordering::SeqCst);
    gw.wait_drained(Duration::from_secs(cfg.hold_timeout_s));
    std::process::exit(0);
}

enum Cycle {
    Done,
    Defer,
    DeferToNextPoll,
    Failed(String),
    Transient(String),
}

#[allow(clippy::too_many_arguments)]
fn update_cycle(
    cfg: &OtaConfig,
    rel: &ReleaseInfo,
    gw: &Arc<Gateway>,
    bp: &mut BackendProc,
    binary: &Path,
    self_exe: Option<&Path>,
    listener: &Arc<TcpListener>,
    cli_args: &[String],
    pending_since: Instant,
    drain_since: &mut Option<Instant>,
    force_backend: bool,
) -> Cycle {
    let art = match obtain_artifact(cfg, rel) {
        Ok(p) => p,
        Err(ArtErr::Transient(e)) => return Cycle::Transient(e),
        Err(ArtErr::Fatal(e)) => return Cycle::Failed(e),
    };
    for t in &cfg.extra_binaries {
        if needs_update(t, rel) {
            if let Err(e) = install_binary(cfg, t, &art, rel) {
                olog(&e);
            }
        }
    }
    if force_backend || needs_update(binary, rel) {
        let base = cfg.backend_base();
        let strict = pending_since.elapsed() < Duration::from_secs(cfg.max_defer_s);
        let (idle, why) = if gw.in_flight() > 0 {
            (false, format!("{} request(s) in flight", gw.in_flight()))
        } else {
            backend_idle_at(cfg, &base, strict)
        };
        if !idle {
            let since = *drain_since.get_or_insert_with(Instant::now);
            gw.set_phase(&format!("update {} waiting for idle: {}", rel.tag, why));
            if since.elapsed() > Duration::from_secs(cfg.drain_window_s) {
                *drain_since = None;
                olog(&format!("update {} deferred to next poll ({})", rel.tag, why));
                return Cycle::DeferToNextPoll;
            }
            return Cycle::Defer;
        }
        *drain_since = None;
        gw.set_mode(GwMode::Hold);
        gw.set_phase(&format!("draining for {}", rel.tag));
        if !gw.wait_drained(Duration::from_secs(10)) || !backend_idle_at(cfg, &base, false).0 {
            gw.set_mode(GwMode::Run);
            gw.set_phase("running");
            return Cycle::Defer;
        }
        gw.set_phase(&format!("swapping backend -> {}", rel.tag));
        let old = binary_version(binary).unwrap_or_else(|| "none".to_string());
        let held_before = gw.held.load(Ordering::Relaxed);
        let t0 = Instant::now();
        stop_backend(bp, cfg);
        let swapped = stage_next_to(binary, &art, &rel.tag).and_then(|staged| swap_in(binary, &staged, &old));
        let backup = match swapped {
            Ok(b) => b,
            Err(e) => {
                olog(&format!("backend swap failed ({}); restarting {}", e, old));
                match start_backend(cfg, binary) {
                    Ok(b) => *bp = b,
                    Err(e2) => olog(&e2),
                }
                gw.set_mode(GwMode::Run);
                gw.set_phase("running");
                return Cycle::Failed(e);
            }
        };
        let ver_ok = !cfg.verify_version || binary_version(binary).as_deref() == Some(rel.version_str.as_str());
        let started = if ver_ok { start_backend(cfg, binary) } else { Err("installed binary failed --version check".to_string()) };
        match started {
            Ok(b) => {
                *bp = b;
                gw.set_mode(GwMode::Run);
                gw.set_phase("running");
                prune_backups(binary, cfg.keep_backups);
                olog(&format!(
                    "backend {} -> {} live in {:.1}s ({} request(s) held, 0 refused)",
                    old,
                    rel.version_str,
                    t0.elapsed().as_secs_f64(),
                    gw.held.load(Ordering::Relaxed).saturating_sub(held_before)
                ));
            }
            Err(e) => {
                olog(&format!("new backend failed ({}); rolling back to {}", e, old));
                stop_backend(bp, cfg);
                if let Err(re) = rollback(binary, backup.as_deref()) {
                    olog(&re);
                }
                match start_backend(cfg, binary) {
                    Ok(b) => *bp = b,
                    Err(e2) => olog(&e2),
                }
                gw.set_mode(GwMode::Run);
                gw.set_phase("running (rolled back)");
                return Cycle::Failed(format!("{}: {}", rel.tag, e));
            }
        }
    }
    for d in &cfg.repo_dirs {
        if let Err(e) = git_ff_to_tag(d, &rel.tag) {
            olog(&e);
        }
    }
    run_hooks(&cfg.post_update_cmds);
    if cfg.self_update {
        if let Some(exe) = self_exe {
            let me = SemVer::parse(FERRUM_VERSION).unwrap_or_default();
            if me < rel.version {
                let ok = same_path(exe, binary) || install_binary(cfg, exe, &art, rel).map_err(|e| olog(&e)).is_ok();
                if ok {
                    handoff(cfg, gw, listener, exe, cli_args, bp);
                }
            }
        }
    }
    Cycle::Done
}

fn daemon_needs_update(cfg: &OtaConfig, rel: &ReleaseInfo, binary: &Path) -> bool {
    needs_update(binary, rel)
        || cfg.extra_binaries.iter().any(|t| needs_update(t, rel))
        || (cfg.self_update && SemVer::parse(FERRUM_VERSION).map(|v| v < rel.version).unwrap_or(false))
}

pub fn run_daemon(cfg: &OtaConfig, cli_args: &[String]) -> i32 {
    set_log_path(cfg.log_file.clone());
    let (Some(listen), Some(binary)) = (cfg.listen.clone(), cfg.binary.clone()) else {
        olog("daemon needs `listen` and `binary` in the OTA config");
        return 2;
    };
    let Some(backend_sa) = format!("{}:{}", cfg.backend_host, cfg.backend_port)
        .to_socket_addrs()
        .ok()
        .and_then(|mut i| i.next())
    else {
        olog("invalid backend_host/backend_port");
        return 2;
    };
    let self_exe = std::env::current_exe().ok();
    let gw = Gateway::new(backend_sa, Duration::from_secs(cfg.hold_timeout_s));
    gw.set_mode(GwMode::Hold);
    gw.set_phase("starting");
    let handoff_from = std::env::var(ENV_HANDOFF_FROM).ok();
    let inherited = std::env::var(ENV_INHERIT).ok().and_then(|v| v.parse::<u64>().ok());
    std::env::remove_var(ENV_INHERIT);
    std::env::remove_var(ENV_HANDOFF_FROM);
    let (listener, legacy_pid) = match inherited {
        Some(raw) => {
            // SAFETY: the handle/fd number was passed by the predecessor daemon that marked it
            // inheritable right before spawning this process.
            let l = unsafe { inherit::from_raw(raw) };
            let _ = inherit::set_inheritable(&l, false);
            olog(&format!("adopted listening socket from pid {}", handoff_from.as_deref().unwrap_or("?")));
            (l, None)
        }
        None => match acquire_listener(cfg, &listen) {
            Ok(x) => x,
            Err(e) => {
                olog(&format!("cannot listen on {}: {}", listen, e));
                return 1;
            }
        },
    };
    let listener = Arc::new(listener);
    let _gw_thread = spawn_gateway(gw.clone(), listener.clone());
    olog(&format!("ferrum ota daemon {} listening on {} -> backend {}", FERRUM_VERSION, listen, backend_sa));

    let mut st = read_state(&cfg.state_file);
    let base = cfg.backend_base();
    let mut bp = BackendProc { child: None, pid: None };
    if let Some(pid) = legacy_pid {
        wait_pid_exit(pid, Duration::from_secs(60));
        std::thread::sleep(Duration::from_secs(2));
    }
    if health_at(&base, &cfg.health_path) {
        let pid = st
            .get("backend_pid")
            .and_then(|v| v.as_f64())
            .map(|p| p as u32)
            .filter(|p| pid_alive(*p))
            .or_else(|| find_listen_pid(cfg.backend_port));
        bp.pid = pid;
        olog(&format!("adopted running backend pid {:?}", pid));
    } else {
        if let Some(stale) = find_listen_pid(cfg.backend_port) {
            olog(&format!("backend port held by unhealthy pid {}; stopping it", stale));
            kill_pid_tree(stale);
            wait_pid_exit(stale, Duration::from_secs(60));
            std::thread::sleep(Duration::from_secs(2));
        }
        gw.set_phase("starting backend");
        match start_backend(cfg, &binary) {
            Ok(b) => bp = b,
            Err(e) => olog(&e),
        }
    }
    if health_at(&base, &cfg.health_path) {
        gw.set_mode(GwMode::Run);
        gw.set_phase("running");
    }
    let mut backend_ver = binary_version(&binary).unwrap_or_default();
    publish(cfg, &gw, &mut st, &bp, &backend_ver);

    let poll = Duration::from_secs(cfg.poll_interval_s.max(60));
    let mut next_poll = Instant::now() + if handoff_from.is_some() { poll } else { Duration::from_secs(20) };
    let mut pending: Option<ReleaseInfo> = None;
    let mut force_backend = false;
    let mut pending_since = Instant::now();
    let mut drain_since: Option<Instant> = None;
    let mut next_attempt = Instant::now();
    let mut failed_tag: Option<String> = st.get("failed_tag").and_then(|v| v.as_str()).map(String::from);
    let mut health_fail = 0u32;
    let mut last_health = Instant::now();
    let mut restart_backoff = 5u64;
    loop {
        std::thread::sleep(Duration::from_millis(500));

        if last_health.elapsed() >= Duration::from_secs(5) {
            last_health = Instant::now();
            let exited = bp.child.as_mut().map(|c| matches!(c.try_wait(), Ok(Some(_)))).unwrap_or(false);
            let healthy = !exited && health_at(&base, &cfg.health_path);
            if healthy {
                health_fail = 0;
                restart_backoff = 5;
                if gw.mode() == GwMode::Hold && !gw.phase().starts_with("draining") && !gw.phase().starts_with("swapping") {
                    gw.set_mode(GwMode::Run);
                    gw.set_phase("running");
                }
            } else {
                health_fail += 1;
            }
            if exited || health_fail >= 3 {
                olog(&format!("backend unhealthy (exited={}, failed probes={}); restarting", exited, health_fail));
                gw.set_mode(GwMode::Hold);
                gw.set_phase("restarting backend");
                stop_backend(&mut bp, cfg);
                match start_backend(cfg, &binary) {
                    Ok(b) => {
                        bp = b;
                        health_fail = 0;
                        gw.set_mode(GwMode::Run);
                        gw.set_phase("running");
                    }
                    Err(e) => {
                        olog(&e);
                        std::thread::sleep(Duration::from_secs(restart_backoff));
                        restart_backoff = (restart_backoff * 2).min(300);
                    }
                }
                publish(cfg, &gw, &mut st, &bp, &backend_ver);
            }
        }

        if gw.handoff_now.swap(false, Ordering::SeqCst) {
            if let Some(exe) = self_exe.as_deref() {
                handoff(cfg, &gw, &listener, exe, cli_args, &bp);
                publish(cfg, &gw, &mut st, &bp, &backend_ver);
            }
        }

        let reinstall = gw.reinstall_now.swap(false, Ordering::SeqCst);
        if gw.check_now.swap(false, Ordering::SeqCst) || reinstall || Instant::now() >= next_poll {
            next_poll = Instant::now() + poll;
            match fetch_release(cfg) {
                Ok(rel) => {
                    sset(&mut st, "last_check", jsv(&iso_timestamp_now()));
                    sset(&mut st, "latest_tag", jsv(&rel.tag));
                    let wanted = reinstall || daemon_needs_update(cfg, &rel, &binary);
                    let blocked = !reinstall && failed_tag.as_deref() == Some(rel.tag.as_str());
                    if wanted && !blocked {
                        if pending.as_ref().map(|p| p.tag != rel.tag).unwrap_or(true) {
                            pending_since = Instant::now();
                            olog(&format!("release {} available (backend {})", rel.tag, backend_ver));
                        }
                        force_backend = force_backend || reinstall;
                        sset(&mut st, "pending_tag", jsv(&rel.tag));
                        pending = Some(rel);
                        next_attempt = Instant::now();
                    }
                }
                Err(e) => {
                    olog(&format!("release check failed: {}", e));
                    sset(&mut st, "last_error", jsv(&e));
                }
            }
            publish(cfg, &gw, &mut st, &bp, &backend_ver);
        }

        if let Some(rel) = pending.clone() {
            if Instant::now() >= next_attempt {
                next_attempt = Instant::now() + Duration::from_secs(15);
                let outcome = update_cycle(
                    cfg,
                    &rel,
                    &gw,
                    &mut bp,
                    &binary,
                    self_exe.as_deref(),
                    &listener,
                    cli_args,
                    pending_since,
                    &mut drain_since,
                    force_backend,
                );
                match outcome {
                    Cycle::Done => {
                        pending = None;
                        force_backend = false;
                        failed_tag = None;
                        st.remove("pending_tag");
                        st.remove("failed_tag");
                        sset(&mut st, "last_update", jsv(&iso_timestamp_now()));
                        sset(&mut st, "last_update_tag", jsv(&rel.tag));
                        sset(&mut st, "last_error", json::Val::Null);
                    }
                    Cycle::Defer => {}
                    Cycle::DeferToNextPoll => next_attempt = next_poll,
                    Cycle::Failed(e) => {
                        olog(&format!("update {} failed: {}", rel.tag, e));
                        pending = None;
                        force_backend = false;
                        failed_tag = Some(rel.tag.clone());
                        sset(&mut st, "failed_tag", jsv(&rel.tag));
                        sset(&mut st, "last_error", jsv(&e));
                        st.remove("pending_tag");
                    }
                    Cycle::Transient(e) => {
                        olog(&format!("update {} postponed: {}", rel.tag, e));
                        sset(&mut st, "last_error", jsv(&e));
                        next_attempt = Instant::now() + Duration::from_secs(300);
                    }
                }
                backend_ver = binary_version(&binary).unwrap_or_default();
                publish(cfg, &gw, &mut st, &bp, &backend_ver);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

fn print_ota_help() {
    println!(
        "ferrum ota — release-based zero-downtime updater\n\
         \n\
         Usage:\n\
           ferrum ota check   [-c ota.json] [--json]\n\
           ferrum ota apply   [-c ota.json] [--force] [--dry-run] [--tag vX.Y.Z]\n\
           ferrum ota daemon  -c ota.json [--port N]\n\
           ferrum ota status  [-c ota.json]\n\
           ferrum ota gateway --listen HOST:PORT --backend HOST:PORT\n\
         \n\
         Daemon control (loopback only): POST /ota/check | /ota/reinstall | /ota/handoff, GET /ota/status"
    );
}

fn cli_check(cfg: &OtaConfig, as_json: bool) -> i32 {
    let rel = match fetch_release(cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ferrum ota check: {}", e);
            return 1;
        }
    };
    let triple = platform_triple();
    let asset = pick_asset(&rel, &triple).map(|a| a.name.clone());
    let mut rows = Vec::new();
    for t in cfg.apply_targets() {
        let v = binary_version(&t);
        let upd = needs_update(&t, &rel);
        rows.push((t, v, upd));
    }
    if as_json {
        let mut m = State::new();
        sset(&mut m, "current", jsv(FERRUM_VERSION));
        sset(&mut m, "latest_tag", jsv(&rel.tag));
        sset(&mut m, "release_url", jsv(&rel.html_url));
        sset(&mut m, "prerelease", json::Val::Bool(rel.prerelease));
        sset(&mut m, "platform", jsv(&triple));
        sset(&mut m, "asset", asset.as_deref().map(jsv).unwrap_or(json::Val::Null));
        let tv: Vec<json::Val> = rows
            .iter()
            .map(|(p, v, u)| {
                let mut r = State::new();
                sset(&mut r, "path", jsv(&p.display().to_string()));
                sset(&mut r, "version", v.as_deref().map(jsv).unwrap_or(json::Val::Null));
                sset(&mut r, "update", json::Val::Bool(*u));
                json::Val::Obj(r)
            })
            .collect();
        sset(&mut m, "targets", json::Val::Arr(tv));
        println!("{}", json::Val::Obj(m).to_json());
    } else {
        println!("latest release : {} {}", rel.tag, if rel.prerelease { "(prerelease)" } else { "" });
        println!("platform asset : {}", asset.as_deref().unwrap_or("(none: source build fallback)"));
        println!("this binary    : ferrum {}", FERRUM_VERSION);
        for (p, v, u) in &rows {
            println!(
                "  {:<60} {:<10} {}",
                p.display(),
                v.as_deref().unwrap_or("missing"),
                if *u { "-> update" } else { "up to date" }
            );
        }
    }
    0
}

fn cli_status(cfg: &OtaConfig) -> i32 {
    let st = read_state(&cfg.state_file);
    println!("{}", json::Val::Obj(st).to_json());
    if let Some(l) = &cfg.listen {
        if let Some(port) = l.rsplit(':').next().and_then(|p| p.parse::<u16>().ok()) {
            match http_plain("GET", &format!("http://127.0.0.1:{}/ota/status", port), &[], None, Duration::from_secs(5)) {
                Ok((200, body)) => println!("{}", String::from_utf8_lossy(&body)),
                Ok((code, _)) => eprintln!("gateway /ota/status HTTP {}", code),
                Err(e) => eprintln!("gateway not reachable: {}", e),
            }
        }
    }
    0
}

fn cli_gateway(listen: &str, backend: &str) -> i32 {
    let Some(b) = backend.to_socket_addrs().ok().and_then(|mut i| i.next()) else {
        eprintln!("invalid --backend {}", backend);
        return 2;
    };
    let l = match TcpListener::bind(listen) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {}: {}", listen, e);
            return 1;
        }
    };
    let gw = Gateway::new(b, Duration::from_secs(600));
    gw.set_phase("relay");
    let h = spawn_gateway(gw, Arc::new(l));
    eprintln!("ferrum ota gateway {} -> {}", listen, backend);
    let _ = h.join();
    0
}

pub fn run_cli(args: &[String]) -> i32 {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let mut cfg_path: Option<PathBuf> = None;
    let (mut force, mut dry, mut as_json) = (false, false, false);
    let mut tag: Option<String> = None;
    let mut port: Option<u16> = None;
    let mut listen: Option<String> = None;
    let mut backend: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-c" | "--config" => {
                i += 1;
                cfg_path = args.get(i).map(PathBuf::from);
            }
            "--force" => force = true,
            "--dry-run" => dry = true,
            "--json" => as_json = true,
            "--tag" => {
                i += 1;
                tag = args.get(i).cloned();
            }
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|p| p.parse().ok());
            }
            "--listen" => {
                i += 1;
                listen = args.get(i).cloned();
            }
            "--backend" => {
                i += 1;
                backend = args.get(i).cloned();
            }
            _ => {}
        }
        i += 1;
    }
    if matches!(sub, "help" | "-h" | "--help") {
        print_ota_help();
        return 0;
    }
    if sub == "gateway" {
        return cli_gateway(listen.as_deref().unwrap_or("127.0.0.1:8080"), backend.as_deref().unwrap_or("127.0.0.1:18080"));
    }
    let mut cfg = match load_config(cfg_path.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ferrum ota: {}", e);
            return 2;
        }
    };
    if tag.is_some() {
        cfg.pin_tag = tag;
    }
    if let Some(p) = port {
        let host = cfg
            .listen
            .as_deref()
            .and_then(|l| l.rsplit_once(':').map(|(h, _)| h.to_string()))
            .unwrap_or_else(|| "0.0.0.0".to_string());
        cfg.listen = Some(format!("{}:{}", host, p));
    }
    match sub {
        "check" => cli_check(&cfg, as_json),
        "apply" => {
            set_log_path(cfg.log_file.clone());
            match apply_once(&cfg, force, dry) {
                Ok(m) => {
                    println!("{}", m);
                    0
                }
                Err(e) => {
                    eprintln!("ferrum ota apply: {}", e);
                    1
                }
            }
        }
        "daemon" => {
            let argv: Vec<String> = std::env::args().skip(1).collect();
            run_daemon(&cfg, &argv)
        }
        "status" => cli_status(&cfg),
        _ => {
            print_ota_help();
            2
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    type Routes = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

    /// Minimal HTTP server: answers from `routes` (raw responses) and keeps the connection
    /// open afterwards (like a keep-alive server) so framing-based termination is exercised.
    fn spawn_mock(bind: &str, routes: Routes) -> (SocketAddr, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let l = TcpListener::bind(bind).expect("mock bind");
        let addr = l.local_addr().unwrap();
        l.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let h = std::thread::spawn(move || {
            while !stop2.load(Ordering::SeqCst) {
                match l.accept() {
                    Ok((mut s, _)) => {
                        let routes = routes.clone();
                        let stop3 = stop2.clone();
                        std::thread::spawn(move || {
                            let _ = s.set_nonblocking(false);
                            let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
                            let mut buf = Vec::new();
                            let mut tmp = [0u8; 4096];
                            let he = loop {
                                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                    break p;
                                }
                                match s.read(&mut tmp) {
                                    Ok(0) => return,
                                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                                    Err(_) if !stop3.load(Ordering::SeqCst) => continue,
                                    Err(_) => return,
                                }
                            };
                            let head = String::from_utf8_lossy(&buf[..he]).to_string();
                            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
                            let resp = routes
                                .lock()
                                .unwrap()
                                .get(&path)
                                .cloned()
                                .unwrap_or_else(|| b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec());
                            let _ = s.write_all(&resp);
                            // Linger like a keep-alive server until the peer closes or we stop.
                            loop {
                                match s.read(&mut tmp) {
                                    Ok(0) => return,
                                    Ok(_) => {}
                                    Err(_) if stop3.load(Ordering::SeqCst) => return,
                                    Err(_) => {}
                                }
                            }
                        });
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
        });
        (addr, stop, h)
    }

    fn ok_body(body: &str) -> Vec<u8> {
        format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}", body.len(), body).into_bytes()
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ferrum-ota-test-{}-{}-{}", tag, std::process::id(), unix_now_secs()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn ota_semver_assets_checksums_and_version_parsing() {
        let a = SemVer::parse("v0.10.0").unwrap();
        let b = SemVer::parse("0.9.0").unwrap();
        let rc = SemVer::parse("v0.10.0-rc1").unwrap();
        assert!(a > b && rc < a && rc > b);
        assert_eq!(a.to_string(), "0.10.0");
        assert_eq!(SemVer::parse("1.2").unwrap(), SemVer { major: 1, minor: 2, patch: 0, stable: true });
        assert!(SemVer::parse("garbage").is_none());

        assert_eq!(asset_name_for("0.10.0", "x86_64-pc-windows-msvc"), "ferrum-0.10.0-x86_64-pc-windows-msvc.exe");
        assert_eq!(asset_name_for("0.10.0", "x86_64-unknown-linux-gnu"), "ferrum-0.10.0-x86_64-unknown-linux-gnu");
        let rel = ReleaseInfo {
            tag: "v0.10.0".into(),
            version: a,
            version_str: "0.10.0".into(),
            assets: vec![
                ReleaseAsset { name: "SHA256SUMS".into(), url: "u0".into(), size: 1 },
                ReleaseAsset { name: "ferrum-0.10.0-x86_64-unknown-linux-gnu".into(), url: "u1".into(), size: 2 },
                ReleaseAsset { name: "ferrum-0.10.0-x86_64-pc-windows-msvc.exe".into(), url: "u2".into(), size: 3 },
            ],
            prerelease: false,
            draft: false,
            html_url: String::new(),
        };
        assert_eq!(pick_asset(&rel, "x86_64-pc-windows-msvc").unwrap().url, "u2");
        assert_eq!(pick_asset(&rel, "x86_64-unknown-linux-gnu").unwrap().url, "u1");
        assert!(pick_asset(&rel, "aarch64-apple-darwin").is_none());

        let h = "a".repeat(64);
        let sums = parse_sha256sums(&format!(
            "# comment\n{h}  ferrum-0.10.0-x86_64-unknown-linux-gnu\n{H} *ferrum-0.10.0-x86_64-pc-windows-msvc.exe\nbad line\n{h}  ./x",
            h = h,
            H = h.to_uppercase()
        ));
        assert_eq!(sums.get("ferrum-0.10.0-x86_64-unknown-linux-gnu"), Some(&h));
        assert_eq!(sums.get("ferrum-0.10.0-x86_64-pc-windows-msvc.exe"), Some(&h));
        assert_eq!(sums.get("x"), Some(&h));
        assert_eq!(sums.len(), 3);

        assert_eq!(
            parse_version_output("ferrum 0.9.0 (zero-crate pure Rust backend + agent harness v0.9.0)\n").as_deref(),
            Some("0.9.0")
        );
        assert_eq!(parse_version_output("nope"), None);

        let v = json::parse(
            r#"{"tag_name":"v0.10.0","draft":false,"prerelease":false,"html_url":"h",
                "assets":[{"name":"SHA256SUMS","browser_download_url":"x","size":10}]}"#,
        )
        .unwrap();
        let r = parse_release(&v).unwrap();
        assert_eq!((r.tag.as_str(), r.version_str.as_str(), r.assets.len()), ("v0.10.0", "0.10.0", 1));
    }

    #[test]
    fn ota_swap_rollback_and_backup_pruning() {
        let d = tmpdir("swap");
        let target = d.join("ferrum-bin");
        fs::write(&target, b"OLD").unwrap();
        let src = d.join("artifact");
        fs::write(&src, b"NEW").unwrap();
        let staged = stage_next_to(&target, &src, "v1.0.0").unwrap();
        let backup = swap_in(&target, &staged, "0.9.0").unwrap().expect("backup");
        assert_eq!(fs::read(&target).unwrap(), b"NEW");
        assert_eq!(fs::read(&backup).unwrap(), b"OLD");
        rollback(&target, Some(&backup)).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"OLD");
        assert!(!backup.exists());

        for i in 0..5 {
            fs::write(with_suffix(&target, &format!(".bak-0.{}.0-{}", i, 1000 + i)), b"x").unwrap();
        }
        prune_backups(&target, 2);
        let left: Vec<String> = fs::read_dir(&d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.contains(".bak-"))
            .collect();
        assert_eq!(left.len(), 2, "{:?}", left);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn ota_chunk_tracker_detects_terminal_chunk_across_splits() {
        let raw = b"5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\nX-Trailer: 1\r\n\r\n";
        for split in 1..raw.len() {
            let mut tr = ChunkTracker::default();
            tr.feed(&raw[..split]);
            if split < raw.len() {
                tr.feed(&raw[split..]);
            }
            assert!(tr.done, "split at {}", split);
        }
        let mut partial = ChunkTracker::default();
        partial.feed(b"5\r\nhel");
        assert!(!partial.done);
        assert_eq!(dechunk(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"), b"hello world");
    }

    #[test]
    fn ota_gateway_holds_requests_across_backend_swap_with_zero_refused() {
        let routes_a: Routes = Arc::new(Mutex::new(BTreeMap::new()));
        routes_a.lock().unwrap().insert("/x".into(), ok_body("A"));
        routes_a.lock().unwrap().insert(
            "/sse".into(),
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n6\r\ndata:1\r\n6\r\ndata:2\r\n0\r\n\r\n".to_vec(),
        );
        let (a_addr, a_stop, a_join) = spawn_mock("127.0.0.1:0", routes_a);

        let gl = TcpListener::bind("127.0.0.1:0").unwrap();
        let g_addr = gl.local_addr().unwrap();
        let gw = Gateway::new(a_addr, Duration::from_secs(20));
        gw.set_mode(GwMode::Run);
        let _t = spawn_gateway(gw.clone(), Arc::new(gl));
        let url = |p: &str| format!("http://{}{}", g_addr, p);
        let to = Duration::from_secs(5);

        // Plain + chunked responses complete promptly even though the backend keeps sockets open.
        let t0 = Instant::now();
        assert_eq!(http_plain("GET", &url("/x"), &[], None, to).unwrap(), (200, b"A".to_vec()));
        assert_eq!(http_plain("GET", &url("/sse"), &[], None, to).unwrap(), (200, b"data:1data:2".to_vec()));
        let (code, body) = http_plain("POST", &url("/x"), &[], Some(b"{\"k\":1}"), to).unwrap();
        assert_eq!((code, body), (200, b"A".to_vec()));
        assert!(t0.elapsed() < Duration::from_secs(3), "framing-aware relay must not wait for backend EOF");

        // Hold: health answers 503 immediately, normal requests are parked, never refused.
        gw.set_mode(GwMode::Hold);
        gw.set_phase("swapping backend -> test");
        let (hc, hb) = http_plain("GET", &url("/health"), &[], None, to).unwrap();
        assert_eq!(hc, 503);
        assert!(String::from_utf8_lossy(&hb).contains("loading"));
        let (sc, sb) = http_plain("GET", &url("/ota/status"), &[], None, to).unwrap();
        assert_eq!(sc, 200);
        assert!(String::from_utf8_lossy(&sb).contains("\"mode\":\"hold\""));

        let held_url = url("/x");
        let waiter = std::thread::spawn(move || http_plain("GET", &held_url, &[], None, Duration::from_secs(15)));
        std::thread::sleep(Duration::from_millis(400));
        assert!(!waiter.is_finished(), "request must be held during the swap");

        // Swap backend A -> B on the same port while the request is parked.
        a_stop.store(true, Ordering::SeqCst);
        a_join.join().unwrap();
        let routes_b: Routes = Arc::new(Mutex::new(BTreeMap::new()));
        routes_b.lock().unwrap().insert("/x".into(), ok_body("B"));
        let (b_addr, b_stop, b_join) = spawn_mock(&a_addr.to_string(), routes_b);
        assert_eq!(b_addr, a_addr);
        gw.set_mode(GwMode::Run);
        gw.set_phase("running");
        assert_eq!(waiter.join().unwrap().unwrap(), (200, b"B".to_vec()));
        assert!(gw.wait_drained(Duration::from_secs(2)));
        assert_eq!(gw.rejected.load(Ordering::Relaxed), 0);
        assert!(gw.held.load(Ordering::Relaxed) >= 1);

        // Control endpoints are loopback-only but reachable from loopback.
        let (cc, _) = http_plain("POST", &url("/ota/check"), &[], None, to).unwrap();
        assert_eq!(cc, 202);
        assert!(gw.check_now.load(Ordering::SeqCst));

        gw.stop.store(true, Ordering::SeqCst);
        b_stop.store(true, Ordering::SeqCst);
        b_join.join().unwrap();
    }

    #[test]
    fn ota_apply_downloads_verifies_installs_and_rejects_bad_checksum() {
        let d = tmpdir("apply");
        let routes: Routes = Arc::new(Mutex::new(BTreeMap::new()));
        let (addr, stop, join) = spawn_mock("127.0.0.1:0", routes.clone());
        let base = format!("http://{}", addr);
        let triple = platform_triple();
        let set_release = |tag: &str, payload: &[u8], sums_hex: &str| {
            let ver = tag.trim_start_matches('v');
            let asset = asset_name_for(ver, &triple);
            let rel = format!(
                r#"{{"tag_name":"{tag}","draft":false,"prerelease":false,"html_url":"h","assets":[
                    {{"name":"{asset}","browser_download_url":"{base}/dl/{tag}/bin","size":{n}}},
                    {{"name":"SHA256SUMS","browser_download_url":"{base}/dl/{tag}/sums","size":1}}]}}"#,
                tag = tag,
                asset = asset,
                base = base,
                n = payload.len()
            );
            let mut r = routes.lock().unwrap();
            r.insert("/repos/o/r/releases/latest".into(), ok_body(&rel));
            let mut bin = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", payload.len()).into_bytes();
            bin.extend_from_slice(payload);
            r.insert(format!("/dl/{}/bin", tag), bin);
            r.insert(format!("/dl/{}/sums", tag), ok_body(&format!("{}  {}\n", sums_hex, asset)));
        };

        let managed = d.join("managed.bin");
        fs::write(&managed, b"OLD-BINARY").unwrap();
        let mut cfg = OtaConfig::defaults(&d);
        cfg.repo = "o/r".into();
        cfg.api_base = base.clone();
        cfg.extra_binaries = vec![managed.clone()];
        cfg.self_update = false;
        cfg.verify_version = false;
        cfg.allow_source_build = false;
        cfg.log_file = None;

        // Good release: downloaded, checksum-verified, swapped in with a backup.
        let payload = b"NEW-BINARY-v9.9.9".to_vec();
        set_release("v9.9.9", &payload, &sha256_hex(&payload));
        let msg = apply_once(&cfg, false, false).expect("apply");
        assert!(msg.contains("v9.9.9"), "{}", msg);
        assert_eq!(fs::read(&managed).unwrap(), payload);
        let backups: Vec<_> = fs::read_dir(&d)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("managed.bin.bak-"))
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(fs::read(backups[0].path()).unwrap(), b"OLD-BINARY");
        let st = read_state(&cfg.state_file);
        assert_eq!(st.get("last_update_tag").and_then(|v| v.as_str()), Some("v9.9.9"));

        // Tampered release: checksum mismatch is rejected and the installed binary is untouched.
        let evil = b"EVIL".to_vec();
        set_release("v9.9.10", &evil, &"0".repeat(64));
        let err = apply_once(&cfg, true, false).unwrap_err();
        assert!(err.contains("sha256 mismatch"), "{}", err);
        assert_eq!(fs::read(&managed).unwrap(), payload);

        // Dry run reports without touching anything.
        let dry = apply_once(&cfg, true, true).unwrap();
        assert!(dry.starts_with("would update"), "{}", dry);

        stop.store(true, Ordering::SeqCst);
        join.join().unwrap();
        let _ = fs::remove_dir_all(&d);
    }
}
