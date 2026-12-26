//! Built-in zero-dependency pure-Rust 4-tab, 8-panel `FERRUM · STUDIO` TUI (`ferrum tui` / `ferrum dash`).
//!
//! 1:1 pure-Rust port of `harness_ui.py` with zero external crates (< 6 MB RSS):
//!   - CJK East-Asian exact display-width accounting, ANSI stripping, box-drawn `Panel`
//!   - 256-color dark-slate (`color`) & monochrome (`mono`) & `--once` (`plain`) themes
//!   - Flicker-free cursor-home `\x1b[H` + `\x1b[K\r\n` + `\x1b[J` rendering
//!   - Incremental `server.err.log` tail parser (PP/EV/TG, MTP draft acceptance, LCP, graphs reused,
//!     out-of-order task release pairing) + multi-slot EMA `/slots` & `/props` tracker
//!   - Zero-subprocess Windows PDH (`pdh.dll`) & Unix `/proc`+`/sys` hardware telemetry
//!   - 4 interactive tabs: `[1] Live Dash` (8 panels), `[2] Workspace`, `[3] Statistics`, `[4] Settings`

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::agent::{load_agent_config, probe_backend, resolve_api_key, run_agent, AgentSession, RunRequest};
use crate::agent_tools::{atomic_write_str, expand_tilde, headless_command, http_request, redact_secrets};
use crate::chat::json;
use crate::os::{enable_console_vt, poll_console_key, terminal_size, ConsoleKey, SysCollector, SysSnapshot, TtyRawGuard};
use crate::FERRUM_VERSION;

const HIST_CAP: usize = 240;
const SPARK_BLOCKS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
const VRAM_BUCKETS_GIB: [f64; 11] = [16.0, 24.0, 32.0, 48.0, 64.0, 80.0, 96.0, 128.0, 192.0, 256.0, 512.0];
const GIB: f64 = 1_073_741_824.0;
const MIB: f64 = 1_048_576.0;
const KIB: f64 = 1024.0;

// ---------- Settings Schema ----------
#[derive(Clone, Copy)]
enum SettingKind {
    Str,
    Bool,
    Int(i64, i64),
    Float(f64, f64),
    Enum(&'static [&'static str]),
}

struct SettingSpec {
    path: &'static str,
    label: &'static str,
    kind: SettingKind,
    group: &'static str,
}

const SETTINGS_SCHEMA: &[SettingSpec] = &[
    SettingSpec { path: "api_base", label: "API Base URL", kind: SettingKind::Str, group: "Connection" },
    SettingSpec { path: "model", label: "Model ID (auto)", kind: SettingKind::Str, group: "Connection" },
    SettingSpec { path: "write_root", label: "Workspace Root", kind: SettingKind::Str, group: "Connection" },
    SettingSpec { path: "default_shell", label: "Default Shell", kind: SettingKind::Enum(&["auto", "lsh", "pwsh", "powershell", "bash", "sh", "direct"]), group: "Connection" },
    SettingSpec { path: "allow_all_commands", label: "Allow All Commands", kind: SettingKind::Bool, group: "Connection" },
    SettingSpec { path: "think", label: "Think Level", kind: SettingKind::Enum(&["auto", "off", "low", "med", "high", "xhigh"]), group: "Quality & Steps" },
    SettingSpec { path: "temperature", label: "Temperature", kind: SettingKind::Float(0.0, 2.0), group: "Quality & Steps" },
    SettingSpec { path: "top_p", label: "Top-P", kind: SettingKind::Float(0.0, 1.0), group: "Quality & Steps" },
    SettingSpec { path: "top_k", label: "Top-K", kind: SettingKind::Int(1, 200), group: "Quality & Steps" },
    SettingSpec { path: "timeout_s", label: "API Timeout (s)", kind: SettingKind::Int(30, 1800), group: "Quality & Steps" },
    SettingSpec { path: "quality.mode", label: "Quality Mode", kind: SettingKind::Enum(&["strict", "standard", "fast"]), group: "Quality & Steps" },
    SettingSpec { path: "quality.critic_rounds", label: "Critic Rounds", kind: SettingKind::Int(0, 6), group: "Quality & Steps" },
    SettingSpec { path: "quality.gate_retries", label: "Gate Retries", kind: SettingKind::Int(0, 12), group: "Quality & Steps" },
    SettingSpec { path: "quality.evidence_fields", label: "Evidence Fields Gate", kind: SettingKind::Bool, group: "Quality & Steps" },
    SettingSpec { path: "steps.tier", label: "Step Tier", kind: SettingKind::Enum(&["auto", "scan", "standard", "verify", "fix"]), group: "Quality & Steps" },
    SettingSpec { path: "steps.auto_resume_rounds", label: "Auto-Resume Rounds", kind: SettingKind::Int(0, 10), group: "Quality & Steps" },
    SettingSpec { path: "context.n_ctx", label: "Context Size (0=auto)", kind: SettingKind::Int(0, 262144), group: "Context & Memory" },
    SettingSpec { path: "context.mask_keep_recent", label: "Mask Keep Recent", kind: SettingKind::Int(2, 32), group: "Context & Memory" },
    SettingSpec { path: "learning.enabled", label: "Internal RL & RSI", kind: SettingKind::Bool, group: "Learning" },
    SettingSpec { path: "learning.auto_llm_evolve", label: "Auto LLM Evolve", kind: SettingKind::Bool, group: "Learning" },
    SettingSpec { path: "subagents.enabled", label: "Subagents Enabled", kind: SettingKind::Bool, group: "Learning" },
    SettingSpec { path: "search.native_helper", label: "Native Search Index", kind: SettingKind::Bool, group: "Search & Web" },
    SettingSpec { path: "search.prefer_rg", label: "Prefer ripgrep (rg)", kind: SettingKind::Bool, group: "Search & Web" },
    SettingSpec { path: "web.enabled", label: "Web Browser Enabled", kind: SettingKind::Bool, group: "Search & Web" },
    SettingSpec { path: "remote.host", label: "Remote SSH Host", kind: SettingKind::Str, group: "Remote SSH" },
    SettingSpec { path: "remote.root", label: "Remote Root", kind: SettingKind::Str, group: "Remote SSH" },
    SettingSpec { path: "remote.multiplex", label: "Remote SSH Mux", kind: SettingKind::Bool, group: "Remote SSH" },
    SettingSpec { path: "remote.primary", label: "Remote Primary", kind: SettingKind::Bool, group: "Remote SSH" },
    SettingSpec { path: "dashboard.interval_s", label: "Dash Poll Interval (s)", kind: SettingKind::Float(0.2, 10.0), group: "Dashboard" },
    SettingSpec { path: "dashboard.vram_gb", label: "GPU Total VRAM (GiB)", kind: SettingKind::Float(1.0, 512.0), group: "Dashboard" },
    SettingSpec { path: "dashboard.theme", label: "TUI Theme", kind: SettingKind::Enum(&["color", "mono"]), group: "Dashboard" },
    SettingSpec { path: "dashboard.log_file", label: "Ferrum Server Log Path", kind: SettingKind::Str, group: "Dashboard" },
    SettingSpec { path: "dashboard.sensors_file", label: "Sensors JSON Path", kind: SettingKind::Str, group: "Dashboard" },
    SettingSpec { path: "metrics.enabled", label: "Record Metrics", kind: SettingKind::Bool, group: "Metrics" },
    SettingSpec { path: "finetune.enabled", label: "Collect SFT/DPO Data", kind: SettingKind::Bool, group: "Dataset" },
    SettingSpec { path: "harness_runtime", label: "Harness Runtime", kind: SettingKind::Enum(&["auto", "rust", "python"]), group: "Backend" },
    SettingSpec { path: "backend.provider", label: "Inference Backend", kind: SettingKind::Enum(&["ferrum", "openai-compat", "custom"]), group: "Backend" },
    SettingSpec { path: "backend.start_cmd", label: "Server Start Cmd", kind: SettingKind::Str, group: "Backend" },
    SettingSpec { path: "backend.stop_cmd", label: "Server Stop Cmd", kind: SettingKind::Str, group: "Backend" },
];

// ---------- CJK Display Width, ANSI Stripping & Themes ----------
fn is_combining(ch: char) -> bool {
    let c = ch as u32;
    (0x0300..=0x036F).contains(&c)
        || (0x1AB0..=0x1AFF).contains(&c)
        || (0x1DC0..=0x1DFF).contains(&c)
        || (0x20D0..=0x20FF).contains(&c)
        || (0xFE20..=0xFE2F).contains(&c)
}

pub fn char_width(ch: char) -> usize {
    let c = ch as u32;
    if c < 0x20 || c == 0x7F || (0x80..=0x9F).contains(&c) || is_combining(ch) {
        return 0;
    }
    if c < 0x1100 {
        return 1;
    }
    let wide = (0x1100..=0x115F).contains(&c)
        || (0x2329..=0x232A).contains(&c)
        || (0x2E80..=0x303E).contains(&c)
        || (0x3040..=0x33BF).contains(&c)
        || (0x3400..=0x4DBF).contains(&c)
        || (0x4E00..=0xA4CF).contains(&c)
        || (0xA960..=0xA97C).contains(&c)
        || (0xAC00..=0xD7A3).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0xFE10..=0xFE19).contains(&c)
        || (0xFE30..=0xFE6B).contains(&c)
        || (0xFF01..=0xFF60).contains(&c)
        || (0xFFE0..=0xFFE6).contains(&c)
        || (0x1F300..=0x1FAFF).contains(&c)
        || (0x20000..=0x3FFFD).contains(&c);
    if wide { 2 } else { 1 }
}

pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(ch) = it.next() {
        if ch == '\x1b' {
            if let Some(next) = it.next() {
                if next == '[' {
                    for c in it.by_ref() {
                        if c.is_ascii_alphabetic() {
                            break;
                        }
                    }
                    continue;
                }
            }
            continue;
        }
        out.push(ch);
    }
    out
}

pub fn disp_width(s: &str) -> usize {
    let mut w = 0usize;
    let mut it = s.chars();
    while let Some(ch) = it.next() {
        if ch == '\x1b' {
            if let Some(next) = it.next() {
                if next == '[' {
                    for c in it.by_ref() {
                        if c.is_ascii_alphabetic() {
                            break;
                        }
                    }
                    continue;
                }
            }
            continue;
        }
        w += char_width(ch);
    }
    w
}

fn clean_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\r' | '\n' | '\t' => out.push(' '),
            c if (c as u32) < 0x20 || c == '\x7f' => {}
            c => out.push(c),
        }
    }
    out
}

pub fn clip_width(s: &str, max_w: usize) -> String {
    if max_w == 0 {
        return String::new();
    }
    let clean = clean_inline(s);
    let mut out = String::new();
    let mut w = 0usize;
    for ch in clean.chars() {
        let cw = char_width(ch);
        if w + cw > max_w {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out
}

fn fit_width(s: &str, width: usize) -> String {
    let clipped = clip_width(s, width);
    let cur = disp_width(&clipped);
    if cur >= width {
        clipped
    } else {
        let mut out = clipped;
        for _ in 0..(width - cur) {
            out.push(' ');
        }
        out
    }
}

fn wrap_text(s: &str, width: usize) -> Vec<String> {
    let w = width.max(1);
    let mut lines = Vec::new();
    for para in s.split('\n') {
        if para.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_w = 0usize;
        for ch in para.chars() {
            if (ch as u32) < 0x20 || ch == '\x7f' {
                continue;
            }
            let cw = char_width(ch);
            if cur_w + cw > w && !cur.is_empty() {
                lines.push(cur);
                cur = String::new();
                cur_w = 0;
            }
            cur.push(ch);
            cur_w += cw;
        }
        lines.push(cur);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[derive(Clone, Copy)]
struct Palette {
    rst: &'static str,
    bg: &'static str,
    fg: &'static str,
    mid: &'static str,
    dim: &'static str,
    faint: &'static str,
    border: &'static str,
    title: &'static str,
    bold: &'static str,
    rev: &'static str,
    ok: &'static str,
    warn: &'static str,
    err: &'static str,
    pur: &'static str,
    cyan: &'static str,
    hdr: &'static str,
}

const PAL_COLOR: Palette = Palette {
    rst: "\x1b[0m",
    bg: "\x1b[48;5;233m",
    fg: "\x1b[38;5;252m",
    mid: "\x1b[38;5;245m",
    dim: "\x1b[38;5;241m",
    faint: "\x1b[38;5;238m",
    border: "\x1b[38;5;67m",
    title: "\x1b[1;38;5;117m",
    bold: "\x1b[1m",
    rev: "\x1b[7m",
    ok: "\x1b[38;5;78m",
    warn: "\x1b[38;5;214m",
    err: "\x1b[38;5;203m",
    pur: "\x1b[38;5;177m",
    cyan: "\x1b[38;5;81m",
    hdr: "\x1b[1;48;5;24;38;5;231m",
};

const PAL_MONO: Palette = Palette {
    rst: "\x1b[0m",
    bg: "\x1b[48;5;16m",
    fg: "\x1b[38;5;248m",
    mid: "\x1b[38;5;243m",
    dim: "\x1b[38;5;239m",
    faint: "\x1b[38;5;236m",
    border: "\x1b[38;5;236m",
    title: "\x1b[1;38;5;248m",
    bold: "\x1b[1m",
    rev: "\x1b[7m",
    ok: "\x1b[38;5;248m",
    warn: "\x1b[38;5;248m",
    err: "\x1b[1;38;5;252m",
    pur: "\x1b[38;5;243m",
    cyan: "\x1b[38;5;248m",
    hdr: "\x1b[1;7m",
};

const PAL_PLAIN: Palette = Palette {
    rst: "",
    bg: "",
    fg: "",
    mid: "",
    dim: "",
    faint: "",
    border: "",
    title: "",
    bold: "",
    rev: "",
    ok: "",
    warn: "",
    err: "",
    pur: "",
    cyan: "",
    hdr: "",
};

impl Palette {
    fn pick(theme: &str, plain: bool) -> Self {
        if plain {
            PAL_PLAIN
        } else if theme == "mono" {
            PAL_MONO
        } else {
            PAL_COLOR
        }
    }

    fn key(&self, name: &str) -> &'static str {
        match name {
            "fg" => self.fg,
            "mid" => self.mid,
            "dim" => self.dim,
            "faint" => self.faint,
            "border" => self.border,
            "title" => self.title,
            "bold" => self.bold,
            "rev" => self.rev,
            "ok" => self.ok,
            "warn" => self.warn,
            "err" => self.err,
            "pur" => self.pur,
            "cyan" => self.cyan,
            "hdr" => self.hdr,
            _ => self.fg,
        }
    }

    fn sty(&self, text: &str, keys: &[&str]) -> String {
        if self.rst.is_empty() || keys.is_empty() {
            return text.to_string();
        }
        let mut codes = String::new();
        for k in keys {
            codes.push_str(self.key(k));
        }
        if codes.is_empty() {
            text.to_string()
        } else {
            format!("{}{}{}{}{}", codes, text, self.rst, self.bg, self.fg)
        }
    }
}

// ---------- Formatting & Graphs ----------
fn fmt_int(n: Option<u64>) -> String {
    let Some(v) = n else { return "-".to_string() };
    let s = v.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn fmt_gb(b: Option<f64>) -> String {
    match b {
        Some(v) => format!("{:.2}G", v / GIB),
        None => "-".to_string(),
    }
}

fn fmt_rate(bps: Option<f64>) -> String {
    let Some(v) = bps else { return "-".to_string() };
    if v >= GIB {
        format!("{:.1}G/s", v / GIB)
    } else if v >= MIB {
        format!("{:.1}M/s", v / MIB)
    } else if v >= KIB {
        format!("{:.1}K/s", v / KIB)
    } else {
        format!("{:.0}B/s", v)
    }
}

fn fmt_dur(sec: Option<f64>) -> String {
    let Some(v) = sec else { return "-".to_string() };
    let s = v.max(0.0) as u64;
    let h = s / 3600;
    let m = (s % 3600) / 60;
    let rem = s % 60;
    if h > 0 {
        format!("{}:{:02}:{:02}", h, m, rem)
    } else {
        format!("{:02}:{:02}", m, rem)
    }
}

fn clock_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Approximate local clock offset via TZ env if unset; use UTC+9 default on Korean hosts?
    // Better: reuse `agent_tools::hms_now()`.
    let _ = secs;
    crate::agent_tools::hms_now()
}

fn bar_pct(pct: Option<f64>, width: usize, pal: Palette, fill_key: &str) -> String {
    let w = width.max(1);
    let p = pct.unwrap_or(0.0).clamp(0.0, 100.0);
    let filled = ((p / 100.0) * w as f64).round() as usize;
    let filled = filled.min(w);
    format!(
        "{}{}",
        pal.sty(&"█".repeat(filled), &[fill_key]),
        pal.sty(&"░".repeat(w - filled), &["faint"])
    )
}

fn horiz_bar(val: f64, vmax: f64, width: usize, pal: Palette, fill_key: &str) -> String {
    let w = width.max(1);
    let hi = if vmax > 0.0 { vmax } else { 1.0 };
    let filled = ((val / hi).clamp(0.0, 1.0) * w as f64).round() as usize;
    let filled = filled.min(w);
    format!(
        "{}{}",
        pal.sty(&"█".repeat(filled), &[fill_key]),
        pal.sty(&"░".repeat(w - filled), &["faint"])
    )
}

fn spark(vals: &VecDeque<f64>, width: usize, vmax: Option<f64>) -> String {
    if width == 0 {
        return String::new();
    }
    let slice_start = vals.len().saturating_sub(width);
    let slice: Vec<f64> = vals.iter().skip(slice_start).copied().collect();
    let pad = width.saturating_sub(slice.len());
    let hi = vmax
        .filter(|&v| v > 0.0)
        .unwrap_or_else(|| slice.iter().copied().fold(0.0_f64, f64::max).max(1.0));
    let mut out = String::with_capacity(width * 3);
    for _ in 0..pad {
        out.push(' ');
    }
    for v in slice {
        let idx = ((v / hi).clamp(0.0, 1.0) * 8.0).round() as usize;
        out.push(SPARK_BLOCKS[idx.min(8)]);
    }
    out
}

fn area_graph(vals: &VecDeque<f64>, width: usize, rows: usize, vmax: Option<f64>) -> (Vec<String>, f64) {
    let w = width.max(1);
    let r = rows.max(1);
    let slice_start = vals.len().saturating_sub(w);
    let slice: Vec<f64> = vals.iter().skip(slice_start).copied().collect();
    let pad = w.saturating_sub(slice.len());
    let hi = vmax
        .filter(|&v| v > 0.0)
        .unwrap_or_else(|| slice.iter().copied().fold(0.0_f64, f64::max).max(1.0));
    let levels = (r * 2) as isize;
    let mut heights: Vec<isize> = Vec::with_capacity(w);
    for _ in 0..pad {
        heights.push(-1);
    }
    for v in slice {
        heights.push(((v / hi).clamp(0.0, 1.0) * levels as f64).round() as isize);
    }
    let mut lines = Vec::with_capacity(r);
    for row in 0..r {
        let top_lv = levels - (row * 2) as isize;
        let bot_lv = top_lv - 1;
        let mut s = String::with_capacity(w * 3);
        for &hv in &heights {
            if hv >= top_lv {
                s.push('█');
            } else if hv >= bot_lv && hv > 0 {
                s.push('▄');
            } else if hv == 0 && row == r - 1 {
                s.push('▁');
            } else {
                s.push(' ');
            }
        }
        lines.push(s);
    }
    (lines, hi)
}

#[derive(Default)]
struct SeriesStats {
    avg: Option<f64>,
    p50: Option<f64>,
    p95: Option<f64>,
    max: Option<f64>,
}

fn series_stats(vals: &VecDeque<f64>, positive_only: bool) -> SeriesStats {
    let mut raw: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && (!positive_only || v > 0.0))
        .collect();
    if raw.is_empty() {
        return SeriesStats::default();
    }
    raw.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = raw.len();
    let sum: f64 = raw.iter().sum();
    let p50 = raw[((n - 1) as f64 * 0.50) as usize];
    let p95 = raw[((n - 1) as f64 * 0.95) as usize];
    SeriesStats {
        avg: Some(sum / n as f64),
        p50: Some(p50),
        p95: Some(p95),
        max: Some(raw[n - 1]),
    }
}

// ---------- Box-Drawn Panel ----------
struct Panel {
    title: String,
    width: usize,
    inner: usize,
    pal: Palette,
    rows: Vec<(String, usize)>,
}

impl Panel {
    fn new(title: &str, width: usize, pal: Palette) -> Self {
        let w = width.max(12);
        Self {
            title: title.to_string(),
            width: w,
            inner: w - 4,
            pal,
            rows: Vec::new(),
        }
    }

    fn add(&mut self, styled: String, plain_w: usize) {
        if plain_w > self.inner {
            let plain = strip_ansi(&styled);
            let clipped = fit_width(&plain, self.inner);
            self.rows.push((clipped, self.inner));
        } else {
            self.rows.push((styled, plain_w));
        }
    }

    fn text(&mut self, plain: &str, color_key: &str) {
        let fitted = fit_width(plain, self.inner);
        self.rows.push((self.pal.sty(&fitted, &[color_key]), self.inner));
    }

    fn kv(&mut self, label: &str, value: &str, label_w: usize, val_key: &str) {
        let lw = label_w.min(self.inner.saturating_sub(2));
        let avail = self.inner.saturating_sub(lw).max(2);
        let clean_v = clean_inline(value);
        let mut parts = Vec::new();
        let mut cur = String::new();
        for seg in clean_v.split(" · ") {
            let cand = if cur.is_empty() {
                seg.to_string()
            } else {
                format!("{} · {}", cur, seg)
            };
            if disp_width(&cand) <= avail || cur.is_empty() {
                cur = cand;
            } else {
                parts.push(cur);
                cur = seg.to_string();
            }
        }
        parts.push(cur);
        for (i, row) in parts.into_iter().enumerate() {
            let lab = if i == 0 { label } else { "" };
            let lab_s = fit_width(lab, lw);
            let cl = clip_width(&row, avail);
            let pw = lw + disp_width(&cl);
            let st = format!("{}{}", self.pal.sty(&lab_s, &["dim"]), self.pal.sty(&cl, &[val_key]));
            self.rows.push((st, pw));
        }
    }

    fn render(self, height: usize) -> Vec<String> {
        let h = height.max(3);
        let pal = self.pal;
        let t_raw = format!(" {} ", self.title);
        let t_clip = clip_width(&t_raw, self.width.saturating_sub(4).max(1));
        let rem = self.width.saturating_sub(3 + disp_width(&t_clip));
        let top = format!(
            "{}{}{}",
            pal.sty("┌─", &["border"]),
            pal.sty(&t_clip, &["title"]),
            pal.sty(&format!("{}┐", "─".repeat(rem)), &["border"]),
        );
        let mut out = Vec::with_capacity(h);
        out.push(top);
        let body_max = h - 2;
        for (styled, pw) in self.rows.iter().take(body_max) {
            let pad = " ".repeat(self.inner.saturating_sub(*pw));
            out.push(format!(
                "{} {}{} {}",
                pal.sty("│", &["border"]),
                styled,
                pad,
                pal.sty("│", &["border"]),
            ));
        }
        for _ in self.rows.len()..body_max {
            out.push(format!(
                "{}{}{}",
                pal.sty("│", &["border"]),
                " ".repeat(self.width - 2),
                pal.sty("│", &["border"]),
            ));
        }
        out.push(pal.sty(&format!("└{}┘", "─".repeat(self.width - 2)), &["border"]));
        out
    }
}

// ---------- Stream Parsing & Folding ----------
fn parse_event_hdr(line: &str) -> Option<(&'static str, String)> {
    let rest = line.strip_prefix("@@")?;
    let (tok, label) = match rest.find(|c: char| c.is_whitespace()) {
        Some(idx) => (&rest[..idx], rest[idx..].trim()),
        None => (rest, ""),
    };
    let kind = match tok {
        "think" => "think",
        "cmd" => "cmd",
        "result" => "result",
        "say" => "say",
        "peer" => "peer",
        "sys" => "sys",
        _ => return None,
    };
    Some((kind, label.to_string()))
}

fn parse_stream_sections(text: &str) -> Vec<(&'static str, String, String)> {
    let mut sections: Vec<(&'static str, String, String)> = Vec::new();
    let mut kind: &'static str = "say";
    let mut label = String::new();
    let mut buf: Vec<&str> = Vec::new();

    let flush = |sections: &mut Vec<(&'static str, String, String)>, k: &'static str, l: &str, b: &mut Vec<&str>| {
        let body = b.join("\n").trim_matches('\n').to_string();
        if !body.trim().is_empty() || !l.is_empty() {
            sections.push((k, l.to_string(), body));
        }
        b.clear();
    };

    for line in text.split('\n') {
        if let Some((k, l)) = parse_event_hdr(line) {
            flush(&mut sections, kind, &label, &mut buf);
            kind = k;
            label = l;
        } else if line.starts_with("# task") || line.starts_with("# qwen-") || line.starts_with("# ferrum-") {
            flush(&mut sections, kind, &label, &mut buf);
            kind = "peer";
            label = line[2..].trim().to_string();
        } else if let Some(rest) = line.strip_prefix("tool ") {
            if kind != "cmd" {
                flush(&mut sections, kind, &label, &mut buf);
                kind = "cmd";
                label.clear();
            }
            buf.push(rest);
        } else {
            buf.push(line);
        }
    }
    flush(&mut sections, kind, &label, &mut buf);
    sections
}

fn stream_rows(sections: &[(&'static str, String, String)], inner: usize, pal: Palette) -> Vec<(String, usize)> {
    let mut rows = Vec::new();
    let body_w = inner.saturating_sub(2).max(4);
    for (idx, (kind, label, body)) in sections.iter().enumerate() {
        let (tag, prefix, mut tag_k, body_k) = match *kind {
            "think" => ("생각", "┆ ", "pur", "dim"),
            "say" => ("출력", "▎ ", "warn", "fg"),
            "cmd" => ("명령", "» ", "cyan", "fg"),
            "result" => ("결과", "← ", "ok", "mid"),
            "peer" => ("PEER", "@ ", "rev", "mid"),
            _ => ("시스", "· ", "dim", "dim"),
        };
        if *kind == "result" && label.to_ascii_uppercase().starts_with("ERR") {
            tag_k = "err";
        }
        let head = if label.is_empty() {
            format!("[{}]", tag)
        } else {
            format!("[{}] {}", tag, label)
        };
        rows.push((pal.sty(&fit_width(&redact_secrets(&head), inner), &[tag_k]), inner));
        let red_body = redact_secrets(body);
        let wrapped: Vec<(String, usize)> = wrap_text(&red_body, body_w)
            .into_iter()
            .map(|ln| {
                let s = format!("{}{}", pal.sty(prefix, &["faint"]), pal.sty(&fit_width(&ln, body_w), &[body_k]));
                (s, inner)
            })
            .collect();
        let is_last = idx + 1 == sections.len();
        if !is_last && wrapped.len() > 4 {
            let folded = wrapped.len() - 3;
            rows.extend(wrapped[..2].iter().cloned());
            rows.push((pal.sty(&fit_width(&format!("  … {}줄 접음", folded), inner), &["faint"]), inner));
            rows.push(wrapped[wrapped.len() - 1].clone());
        } else {
            rows.extend(wrapped);
        }
    }
    rows
}

// ---------- Incremental Ferrum Server Log Tail ----------
#[derive(Clone, Debug, Default)]
pub struct TaskRecord {
    pub task: u64,
    pub pp_tokens: Option<u64>,
    pub pp_tps: Option<f64>,
    pub pp_ms: Option<f64>,
    pub ev_tokens: Option<u64>,
    pub ev_tps: Option<f64>,
    pub ev_ms: Option<f64>,
    pub total_ms: Option<f64>,
    pub total_tokens: Option<u64>,
    pub ctx_tokens_after: Option<u64>,
    pub draft_pct: Option<f64>,
    pub draft_ok: Option<u64>,
    pub draft_gen: Option<u64>,
    pub draft_mean: Option<f64>,
    pub graphs_reused: Option<u64>,
    pub reallocs: Option<u64>,
    pub lcp_sim: Option<f64>,
    pub lcp_keep: Option<f64>,
}

fn parse_after_u64(s: &str, key: &str) -> Option<u64> {
    let idx = s.find(key)?;
    let rest = s[idx + key.len()..].trim_start();
    let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num.parse().ok()
}

fn parse_after_f64(s: &str, key: &str) -> Option<f64> {
    let idx = s.find(key)?;
    let rest = s[idx + key.len()..].trim_start();
    let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    num.parse().ok()
}

fn parse_task_id(line: &str) -> Option<u64> {
    parse_after_u64(line, "task ")
}

fn parse_paren_tps(line: &str) -> Option<f64> {
    let p0 = line.rfind('(')?;
    let rest = line[p0 + 1..].trim_start();
    let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    num.parse().ok()
}

pub struct FerrumLogTail {
    pub path: Option<PathBuf>,
    offset: u64,
    partial: String,
    pub seeded: bool,
    pub last: TaskRecord,
    active: HashMap<u64, TaskRecord>,
    pending_release: HashMap<u64, (u64, bool)>,
    pub new_completed: VecDeque<TaskRecord>,
    pub recent_tasks: VecDeque<TaskRecord>,
    pub live_tg: Option<f64>,
    pub live_tg3: Option<f64>,
    pub live_ngen: Option<u64>,
    pub last_lcp_sim: Option<f64>,
    pub last_lcp_keep: Option<f64>,
    pub tasks_done: u64,
    pub tokens_done: u64,
    pub accept_sum: f64,
    pub accept_n: u64,
    pub draft_history: VecDeque<f64>,
    pub error: Option<String>,
}

impl FerrumLogTail {
    fn new(path: Option<PathBuf>) -> Self {
        Self {
            path,
            offset: 0,
            partial: String::new(),
            seeded: false,
            last: TaskRecord::default(),
            active: HashMap::new(),
            pending_release: HashMap::new(),
            new_completed: VecDeque::with_capacity(64),
            recent_tasks: VecDeque::with_capacity(16),
            live_tg: None,
            live_tg3: None,
            live_ngen: None,
            last_lcp_sim: None,
            last_lcp_keep: None,
            tasks_done: 0,
            tokens_done: 0,
            accept_sum: 0.0,
            accept_n: 0,
            draft_history: VecDeque::with_capacity(HIST_CAP),
            error: None,
        }
    }

    fn reset_session(&mut self) {
        self.tasks_done = 0;
        self.tokens_done = 0;
        self.accept_sum = 0.0;
        self.accept_n = 0;
        self.draft_history.clear();
        self.new_completed.clear();
    }

    fn finalize(&mut self, tid: u64, mut rec: TaskRecord, rel_tok: u64, count_session: bool) {
        rec.task = tid;
        rec.ctx_tokens_after = Some(rel_tok);
        if rec.graphs_reused.is_none() {
            rec.graphs_reused = self.last.graphs_reused;
        }
        if rec.reallocs.is_none() {
            rec.reallocs = self.last.reallocs;
        }
        if rec.lcp_sim.is_none() {
            rec.lcp_sim = self.last_lcp_sim;
        }
        if rec.lcp_keep.is_none() {
            rec.lcp_keep = self.last_lcp_keep;
        }
        self.recent_tasks.push_back(rec.clone());
        while self.recent_tasks.len() > 15 {
            self.recent_tasks.pop_front();
        }
        if count_session {
            self.tasks_done += 1;
            self.tokens_done += rec.ev_tokens.unwrap_or(0);
            self.new_completed.push_back(rec);
            while self.new_completed.len() > 64 {
                self.new_completed.pop_front();
            }
        }
    }

    pub fn feed_line(&mut self, line: &str, count_session: bool) {
        if line.contains("n_gen =") && line.contains("tg =") {
            if let Some(ngen) = parse_after_u64(line, "n_gen =") {
                self.live_ngen = Some(ngen);
            }
            if let Some(tg) = parse_after_f64(line, "tg =") {
                self.live_tg = Some(tg);
            }
            if let Some(tg3) = parse_after_f64(line, "tg_3s =") {
                self.live_tg3 = Some(tg3);
            }
            return;
        }
        if line.contains("prompt eval time =") {
            if let Some(tid) = parse_task_id(line) {
                let ms = parse_after_f64(line, "prompt eval time =");
                let tok = parse_after_u64(line, "/");
                let tps = parse_paren_tps(line);
                self.last.task = tid;
                self.last.pp_ms = ms;
                self.last.pp_tokens = tok;
                self.last.pp_tps = tps;
                let e = self.active.entry(tid).or_insert_with(|| TaskRecord { task: tid, ..Default::default() });
                e.pp_ms = ms;
                e.pp_tokens = tok;
                e.pp_tps = tps;
            }
            return;
        }
        if line.contains("eval time =") {
            if let Some(tid) = parse_task_id(line) {
                let ms = parse_after_f64(line, "eval time =");
                let tok = parse_after_u64(line, "/");
                let tps = parse_paren_tps(line);
                self.last.task = tid;
                self.last.ev_ms = ms;
                self.last.ev_tokens = tok;
                self.last.ev_tps = tps;
                let e = self.active.entry(tid).or_insert_with(|| TaskRecord { task: tid, ..Default::default() });
                e.ev_ms = ms;
                e.ev_tokens = tok;
                e.ev_tps = tps;
            }
            return;
        }
        if line.contains("total time =") {
            if let Some(tid) = parse_task_id(line) {
                let ms = parse_after_f64(line, "total time =");
                let tok = parse_after_u64(line, "/");
                self.last.task = tid;
                self.last.total_ms = ms;
                self.last.total_tokens = tok;
                let e = self.active.entry(tid).or_insert_with(|| TaskRecord { task: tid, ..Default::default() });
                e.total_ms = ms;
                e.total_tokens = tok;
                if let Some((rel_tok, cs)) = self.pending_release.remove(&tid) {
                    let rec = self.active.remove(&tid).unwrap_or_else(|| TaskRecord { task: tid, ..Default::default() });
                    self.finalize(tid, rec, rel_tok, cs);
                }
            }
            return;
        }
        if line.contains("draft acceptance =") {
            if let Some(tid) = parse_task_id(line) {
                let acc = parse_after_f64(line, "draft acceptance =");
                let ok_n = line.find('(').and_then(|i| {
                    let tok: String = line[i + 1..].trim_start().chars().take_while(|c| c.is_ascii_digit()).collect();
                    tok.parse::<u64>().ok()
                });
                let gen_n = line.find("accepted /").and_then(|i| {
                    let tok: String = line[i + 10..].trim_start().chars().take_while(|c| c.is_ascii_digit()).collect();
                    tok.parse::<u64>().ok()
                });
                let mean = parse_after_f64(line, "mean len =");
                if let Some(a) = acc {
                    let pct = (a * 1000.0).round() / 10.0;
                    self.last.draft_pct = Some(pct);
                    self.last.draft_ok = ok_n;
                    self.last.draft_gen = gen_n;
                    self.last.draft_mean = mean;
                    let e = self.active.entry(tid).or_insert_with(|| TaskRecord { task: tid, ..Default::default() });
                    e.draft_pct = Some(pct);
                    e.draft_ok = ok_n;
                    e.draft_gen = gen_n;
                    e.draft_mean = mean;
                    for item in self.recent_tasks.iter_mut().rev() {
                        if item.task == tid {
                            item.draft_pct = Some(pct);
                            item.draft_ok = ok_n;
                            item.draft_gen = gen_n;
                            item.draft_mean = mean;
                            break;
                        }
                    }
                    self.draft_history.push_back(pct);
                    while self.draft_history.len() > HIST_CAP {
                        self.draft_history.pop_front();
                    }
                    if count_session {
                        self.accept_sum += a;
                        self.accept_n += 1;
                    }
                }
            }
            return;
        }
        if line.contains("graphs reused =") {
            self.last.graphs_reused = parse_after_u64(line, "graphs reused =");
            return;
        }
        if line.contains("graph reallocs =") {
            self.last.reallocs = parse_after_u64(line, "graph reallocs =");
            return;
        }
        if line.contains("f_sim_best =") {
            self.last_lcp_sim = parse_after_f64(line, "f_sim_best =");
            self.last_lcp_keep = parse_after_f64(line, "f_keep =");
            return;
        }
        if line.contains("stop processing:") {
            if let Some(tid) = parse_task_id(line) {
                let rel_tok = parse_after_u64(line, "n_tokens =").unwrap_or(0);
                let rec = self.active.remove(&tid).unwrap_or_else(|| {
                    if self.last.task == tid { self.last.clone() } else { TaskRecord { task: tid, ..Default::default() } }
                });
                if rec.ev_tokens.is_some() || rec.pp_tokens.is_some() {
                    self.finalize(tid, rec, rel_tok, count_session);
                } else {
                    self.pending_release.insert(tid, (rel_tok, count_session));
                    if self.pending_release.len() > 32 {
                        let drop_k = *self.pending_release.keys().next().unwrap();
                        self.pending_release.remove(&drop_k);
                    }
                }
                self.live_tg = None;
                self.live_tg3 = None;
                self.live_ngen = None;
                if self.active.len() > 32 {
                    let drop_k = *self.active.keys().next().unwrap();
                    self.active.remove(&drop_k);
                }
            }
        }
    }

    pub fn poll(&mut self) {
        let Some(ref p) = self.path.clone() else {
            self.error = None;
            return;
        };
        let meta = match fs::metadata(p) {
            Ok(m) => m,
            Err(e) => {
                self.error = Some(format!("log: {}", e));
                return;
            }
        };
        self.error = None;
        let size = meta.len();
        let count = if !self.seeded {
            self.offset = size.saturating_sub(524_288);
            self.seeded = true;
            false
        } else {
            true
        };
        if size < self.offset {
            self.offset = 0;
            self.partial.clear();
        }
        if size == self.offset {
            return;
        }
        let Ok(mut f) = fs::File::open(p) else { return };
        if f.seek(SeekFrom::Start(self.offset)).is_err() {
            return;
        }
        let to_read = (size - self.offset).min(1_048_576) as usize;
        let mut buf = vec![0u8; to_read];
        let Ok(n) = f.read(&mut buf) else { return };
        self.offset += n as u64;
        let mut text = std::mem::take(&mut self.partial);
        text.push_str(&String::from_utf8_lossy(&buf[..n]));
        let mut parts: Vec<&str> = text.split('\n').collect();
        if let Some(last) = parts.pop() {
            self.partial = last.to_string();
        }
        for ln in parts {
            if !ln.is_empty() {
                self.feed_line(ln.trim_end_matches('\r'), count);
            }
        }
    }
}

// ---------- Slot View & Analytics ----------
#[derive(Clone, Debug, Default)]
pub struct SlotView {
    id: usize,
    task: Option<u64>,
    processing: bool,
    decoded: u64,
    remain: Option<i64>,
    prompt: u64,
    processed: u64,
    cache: u64,
    n_ctx: u64,
    kv_hit_pct: Option<f64>,
    params_temp: Option<f64>,
    params_top_p: Option<f64>,
    params_top_k: Option<u64>,
    params_n_predict: Option<i64>,
}

#[derive(Default)]
struct SharedAsync {
    notice: String,
    last_answer: String,
    last_error: String,
    doctor_text: String,
    memory_result: String,
    task_running: bool,
    srv_action: String,
    srv_started: Option<Instant>,
}

pub struct TuiState {
    pub tab: usize,
    pub theme: String,
    pub scroll: usize,
    pub sel_setting: usize,
    pub pending_edits: BTreeMap<String, String>,
    pub think: String,
    pub mode: String,
    pub notice: String,
    pub input_mode: Option<&'static str>, // None | "prompt" | "setting" | "memory"
    pub input_buf: String,
    pub input_key: String,
    pub paused: bool,
    pub interval_ms: u64,

    // Server / slot telemetry
    pub api_base: String,
    pub online: bool,
    pub server_error: String,
    pub inprocess_agent: bool,
    pub model_alias: String,
    pub backend: String,
    pub ftype: String,
    pub n_ctx: u64,
    pub total_slots: usize,
    pub busy_slots: usize,
    pub n_params: Option<u64>,
    pub model_size: Option<u64>,
    pub ferrum_gpu_mb: u64,
    pub ferrum_cpu_mb: u64,
    pub vram_total_cfg: f64,
    pub slots: Vec<SlotView>,
    prev_slots: HashMap<usize, SlotView>,
    seen_slot_pp_tasks: HashMap<usize, u64>,
    props_at: Option<Instant>,
    prev_poll: Option<Instant>,
    task_since: Option<Instant>,
    last_busy_at: Option<Instant>,
    tg_ema_seed: Option<f64>,
    pub tg_inst: Option<f64>,
    pub pp_inst: Option<f64>,
    pub tg_show: Option<f64>,
    pub tg_last: Option<f64>,
    pub tg_max: f64,
    pub pp_show: Option<f64>,
    pub pp_last: Option<f64>,
    pub pp_max: f64,
    pub kv_hit_pct: Option<f64>,
    pub ctx_used: u64,
    pub ctx_pct: f64,
    seeded_from_log: bool,
    started_at: Instant,

    // 240-sample history ring buffers
    pub hist_tg: VecDeque<f64>,
    pub hist_pp: VecDeque<f64>,
    pub hist_ctx_pct: VecDeque<f64>,
    pub hist_kv_hit: VecDeque<f64>,
    pub hist_draft_acc: VecDeque<f64>,
    pub hist_gpu: VecDeque<f64>,
    pub hist_vram: VecDeque<f64>,
    pub hist_cpu: VecDeque<f64>,
    pub hist_ram: VecDeque<f64>,
    pub hist_agent_ctx: VecDeque<f64>,

    // OS + log + harness state
    pub sys: SysSnapshot,
    pub log: FerrumLogTail,
    pub agent_status: Option<json::Val>,
    pub live_raw: String,
    pub live_age_s: Option<f64>,
    pub live_offset: u64,
    live_seeded: bool,
    pub benchmark: Option<json::Val>,
    pub rl_policy: Option<json::Val>,
    pub episodic_count: usize,
    pub episodic_pass_rate: f64,
    pub episodic_rewards: VecDeque<f64>,
    pub evolved_rules: Option<json::Val>,
    pub sft_count: usize,
    pub dpo_count: usize,
    pub cfg_val: json::Val,
    pub cfg_dir: PathBuf,
    pub cfg_file_path: Option<PathBuf>,
    pub status_path: PathBuf,
    pub live_path: PathBuf,
    sensor_paths: Vec<PathBuf>,
    shared: Arc<Mutex<SharedAsync>>,
}

impl Default for TuiState {
    fn default() -> Self {
        Self {
            tab: 0,
            theme: "color".to_string(),
            scroll: 0,
            sel_setting: 0,
            pending_edits: BTreeMap::new(),
            think: "auto".to_string(),
            mode: "strict".to_string(),
            notice: String::new(),
            input_mode: None,
            input_buf: String::new(),
            input_key: String::new(),
            paused: false,
            interval_ms: 1000,
            api_base: "http://127.0.0.1:8080/v1".to_string(),
            online: false,
            server_error: String::new(),
            inprocess_agent: false,
            model_alias: String::new(),
            backend: String::new(),
            ftype: String::new(),
            n_ctx: 65536,
            total_slots: 1,
            busy_slots: 0,
            n_params: None,
            model_size: None,
            ferrum_gpu_mb: 0,
            ferrum_cpu_mb: 0,
            vram_total_cfg: 16.0 * GIB,
            slots: Vec::new(),
            prev_slots: HashMap::new(),
            seen_slot_pp_tasks: HashMap::new(),
            props_at: None,
            prev_poll: None,
            task_since: None,
            last_busy_at: None,
            tg_ema_seed: None,
            tg_inst: None,
            pp_inst: None,
            tg_show: None,
            tg_last: None,
            tg_max: 0.0,
            pp_show: None,
            pp_last: None,
            pp_max: 0.0,
            kv_hit_pct: None,
            ctx_used: 0,
            ctx_pct: 0.0,
            seeded_from_log: false,
            started_at: Instant::now(),
            hist_tg: VecDeque::with_capacity(HIST_CAP),
            hist_pp: VecDeque::with_capacity(HIST_CAP),
            hist_ctx_pct: VecDeque::with_capacity(HIST_CAP),
            hist_kv_hit: VecDeque::with_capacity(HIST_CAP),
            hist_draft_acc: VecDeque::with_capacity(HIST_CAP),
            hist_gpu: VecDeque::with_capacity(HIST_CAP),
            hist_vram: VecDeque::with_capacity(HIST_CAP),
            hist_cpu: VecDeque::with_capacity(HIST_CAP),
            hist_ram: VecDeque::with_capacity(HIST_CAP),
            hist_agent_ctx: VecDeque::with_capacity(HIST_CAP),
            sys: SysSnapshot::default(),
            log: FerrumLogTail::new(None),
            agent_status: None,
            live_raw: String::new(),
            live_age_s: None,
            live_offset: 0,
            live_seeded: false,
            benchmark: None,
            rl_policy: None,
            episodic_count: 0,
            episodic_pass_rate: 0.0,
            episodic_rewards: VecDeque::new(),
            evolved_rules: None,
            sft_count: 0,
            dpo_count: 0,
            cfg_val: json::Val::Obj(BTreeMap::new()),
            cfg_dir: PathBuf::from("."),
            cfg_file_path: None,
            status_path: PathBuf::new(),
            live_path: PathBuf::new(),
            sensor_paths: Vec::new(),
            shared: Arc::new(Mutex::new(SharedAsync::default())),
        }
    }
}

fn push_cap(q: &mut VecDeque<f64>, val: f64) {
    q.push_back(val);
    while q.len() > HIST_CAP {
        q.pop_front();
    }
}

// ---------- Path & Config Helpers ----------
fn strip_v1(url: &str) -> String {
    let t = url.trim().trim_end_matches('/');
    t.strip_suffix("/v1").unwrap_or(t).to_string()
}

pub fn resolve_tui_paths(
    cfg: &json::Val,
    cfg_dir: &Path,
    status_ovr: Option<&str>,
    live_ovr: Option<&str>,
) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let wr = cfg
        .get("write_root")
        .and_then(|v| v.as_str())
        .map(expand_tilde)
        .unwrap_or_else(|| cfg_dir.to_path_buf());
    let sd_raw = cfg.get("state_dir").and_then(|v| v.as_str()).unwrap_or(".ferrum-harness");
    let sd = {
        let p = expand_tilde(sd_raw);
        if p.is_absolute() { p } else { wr.join(p) }
    };
    let status_path = status_ovr
        .filter(|s| !s.is_empty())
        .map(expand_tilde)
        .or_else(|| std::env::var("QWEN_HARNESS_STATUS").ok().filter(|s| !s.is_empty()).map(|s| expand_tilde(&s)))
        .or_else(|| cfg.get("status_file").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(expand_tilde))
        .unwrap_or_else(|| sd.join("status.json"));
    let live_path = live_ovr
        .filter(|s| !s.is_empty())
        .map(expand_tilde)
        .or_else(|| std::env::var("FERRUM_LIVE_FILE").ok().filter(|s| !s.is_empty()).map(|s| expand_tilde(&s)))
        .or_else(|| std::env::var("QWEN_HARNESS_LIVE").ok().filter(|s| !s.is_empty()).map(|s| expand_tilde(&s)))
        .or_else(|| cfg.get("live_file").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(expand_tilde))
        .unwrap_or_else(|| sd.join("live-output.txt"));
    let metrics_dir = cfg
        .get("metrics")
        .and_then(|m| m.get("dir"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(expand_tilde)
        .unwrap_or_else(|| sd.join("metrics"));
    (sd, status_path, live_path, metrics_dir)
}

fn discover_log_path(cfg: &json::Val, cfg_dir: &Path, log_ovr: Option<&str>) -> Option<PathBuf> {
    if let Some(s) = log_ovr.filter(|x| !x.trim().is_empty()) {
        return Some(expand_tilde(s));
    }
    if let Some(s) = cfg.get("dashboard").and_then(|d| d.get("log_file")).and_then(|v| v.as_str()).filter(|x| !x.trim().is_empty()) {
        return Some(expand_tilde(s));
    }
    if let Ok(s) = std::env::var("FERRUM_LOG") {
        if !s.trim().is_empty() {
            return Some(expand_tilde(&s));
        }
    }
    let mut bases = vec![cfg_dir.to_path_buf()];
    if let Some(wr) = cfg.get("write_root").and_then(|v| v.as_str()).filter(|x| !x.is_empty()) {
        bases.push(expand_tilde(wr));
    }
    let names = ["server.err.log", "ferrum-server.log", "ferrum.log"];
    for b in &bases {
        for nm in names {
            let p = b.join(nm);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for b in &bases {
        if let Some(par) = b.parent() {
            if let Ok(rd) = fs::read_dir(par) {
                let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                entries.sort();
                for dir in entries {
                    let dn = dir.file_name().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
                    if dir.is_dir() && dn.contains("ferrum") {
                        for nm in names {
                            let p = dir.join(nm);
                            if p.is_file() {
                                return Some(p);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn read_json_file(p: &Path) -> Option<json::Val> {
    fs::read_to_string(p).ok().and_then(|t| json::parse(&t).ok())
}

fn count_lines_fast(p: &Path) -> usize {
    fs::read_to_string(p)
        .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

fn get_nested<'a>(val: &'a json::Val, path: &str) -> Option<&'a json::Val> {
    let mut cur = val;
    for part in path.split('.') {
        cur = cur.get(part)?;
    }
    Some(cur)
}

fn set_nested(val: &mut json::Val, path: &str, new_v: json::Val) {
    let parts: Vec<&str> = path.split('.').collect();
    if parts.is_empty() {
        return;
    }
    let mut cur = val;
    for p in &parts[..parts.len() - 1] {
        if !matches!(cur, json::Val::Obj(_)) {
            *cur = json::Val::Obj(BTreeMap::new());
        }
        if let json::Val::Obj(ref mut map) = cur {
            cur = map.entry((*p).to_string()).or_insert_with(|| json::Val::Obj(BTreeMap::new()));
        }
    }
    if !matches!(cur, json::Val::Obj(_)) {
        *cur = json::Val::Obj(BTreeMap::new());
    }
    if let json::Val::Obj(ref mut map) = cur {
        map.insert(parts[parts.len() - 1].to_string(), new_v);
    }
}

fn setting_display(st: &TuiState, path: &str) -> String {
    if let Some(p) = st.pending_edits.get(path) {
        return p.clone();
    }
    match get_nested(&st.cfg_val, path) {
        Some(json::Val::Str(s)) => s.clone(),
        Some(json::Val::Bool(b)) => b.to_string(),
        Some(json::Val::Num(n)) => {
            if n.fract() == 0.0 { format!("{}", *n as i64) } else { format!("{:.2}", n) }
        }
        Some(json::Val::Null) | None => String::new(),
        Some(other) => other.to_json(),
    }
}

fn coerce_setting(kind: SettingKind, raw: &str) -> Result<json::Val, String> {
    match kind {
        SettingKind::Str => Ok(json::Val::Str(raw.trim().to_string())),
        SettingKind::Bool => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(json::Val::Bool(true)),
            "false" | "0" | "no" | "off" => Ok(json::Val::Bool(false)),
            _ => Err(format!("invalid bool: {}", raw)),
        },
        SettingKind::Int(lo, hi) => {
            let v: i64 = raw.trim().parse::<f64>().map(|f| f as i64).map_err(|_| format!("invalid int: {}", raw))?;
            if v < lo || v > hi {
                return Err(format!("{} out of [{}, {}]", v, lo, hi));
            }
            Ok(json::Val::Num(v as f64))
        }
        SettingKind::Float(lo, hi) => {
            let v: f64 = raw.trim().parse().map_err(|_| format!("invalid float: {}", raw))?;
            if !v.is_finite() || v < lo || v > hi {
                return Err(format!("{} out of [{}, {}]", v, lo, hi));
            }
            Ok(json::Val::Num(v))
        }
        SettingKind::Enum(opts) => {
            let s = raw.trim().to_ascii_lowercase();
            if opts.iter().any(|&o| o == s) {
                Ok(json::Val::Str(s))
            } else {
                Err(format!("must be one of {:?}", opts))
            }
        }
    }
}

fn save_pending_settings(st: &mut TuiState) -> Result<usize, String> {
    if st.pending_edits.is_empty() {
        return Ok(0);
    }
    let Some(ref cfg_path) = st.cfg_file_path.clone() else {
        return Err("no config file path (-c PATH)".to_string());
    };
    let mut disk = read_json_file(cfg_path).unwrap_or_else(|| st.cfg_val.clone());
    let mut count = 0usize;
    let edits: Vec<(String, String)> = st.pending_edits.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    for (k, raw) in edits {
        let Some(spec) = SETTINGS_SCHEMA.iter().find(|s| s.path == k) else { continue };
        let val = coerce_setting(spec.kind, &raw)?;
        set_nested(&mut disk, &k, val.clone());
        set_nested(&mut st.cfg_val, &k, val);
        count += 1;
    }
    atomic_write_str(cfg_path, &disk.to_json())?;
    st.pending_edits.clear();
    if let Some(iv) = get_nested(&st.cfg_val, "dashboard.interval_s").and_then(|v| v.as_f64()) {
        st.interval_ms = (iv.clamp(0.2, 10.0) * 1000.0) as u64;
    }
    if let Some(th) = get_nested(&st.cfg_val, "dashboard.theme").and_then(|v| v.as_str()) {
        if th == "color" || th == "mono" {
            st.theme = th.to_string();
        }
    }
    Ok(count)
}

// ---------- Telemetry Polling ----------
fn read_sensors(sys: &mut SysSnapshot, paths: &[PathBuf]) {
    for p in paths {
        if !p.is_file() {
            continue;
        }
        let fresh = fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mt| SystemTime::now().duration_since(mt).ok())
            .map(|d| d.as_secs() <= 30)
            .unwrap_or(false);
        if !fresh {
            continue;
        }
        if let Some(d) = read_json_file(p) {
            sys.cpu_temp = d.get("cpu_temp").and_then(|v| v.as_f64()).or(sys.cpu_temp);
            sys.gpu_temp = d.get("gpu_temp").and_then(|v| v.as_f64()).or(sys.gpu_temp);
            sys.gpu_power = d.get("gpu_power_w").and_then(|v| v.as_f64()).or(sys.gpu_power);
            sys.gpu_fan = d.get("gpu_fan_rpm").and_then(|v| v.as_f64()).or(sys.gpu_fan);
            if sys.cpu_temp.is_some() || sys.gpu_temp.is_some() {
                sys.temp_note = "sensors.json".to_string();
            }
            return;
        }
    }
}

fn tail_live_file(st: &mut TuiState) {
    let p = st.live_path.clone();
    let Ok(meta) = fs::metadata(&p) else {
        st.live_age_s = None;
        return;
    };
    st.live_age_s = meta
        .modified()
        .ok()
        .and_then(|mt| SystemTime::now().duration_since(mt).ok())
        .map(|d| d.as_secs_f64());
    let sz = meta.len();
    if !st.live_seeded {
        st.live_offset = sz.saturating_sub(32_768);
        st.live_seeded = true;
    } else if sz < st.live_offset {
        st.live_offset = 0;
        st.live_raw.clear();
    }
    if sz == st.live_offset {
        return;
    }
    let Ok(mut f) = fs::File::open(&p) else { return };
    if f.seek(SeekFrom::Start(st.live_offset)).is_err() {
        return;
    }
    let to_read = (sz - st.live_offset).min(65_536) as usize;
    let mut buf = vec![0u8; to_read];
    let Ok(n) = f.read(&mut buf) else { return };
    st.live_offset += n as u64;
    let chunk = String::from_utf8_lossy(&buf[..n]).replace("\r\n", "\n").replace('\r', "");
    st.live_raw.push_str(&chunk);
    if st.live_raw.len() > 32_768 {
        let mut cut = st.live_raw.len() - 32_768;
        while cut < st.live_raw.len() && !st.live_raw.is_char_boundary(cut) {
            cut += 1;
        }
        st.live_raw = st.live_raw[cut..].to_string();
    }
}

pub fn poll_once(
    st: &mut TuiState,
    base_url: &str,
    api_key: &str,
    status_path: &PathBuf,
    live_path: &PathBuf,
) {
    let now = Instant::now();
    let dt = st.prev_poll.map(|p| now.duration_since(p).as_secs_f64());
    st.prev_poll = Some(now);
    st.api_base = base_url.to_string();
    st.status_path = status_path.clone();
    st.live_path = live_path.clone();

    st.log.poll();
    if st.log.seeded && !st.seeded_from_log {
        st.seeded_from_log = true;
        let recs: Vec<TaskRecord> = st.log.recent_tasks.iter().cloned().collect();
        for rec in recs {
            if let Some(ev) = rec.ev_tps.filter(|&v| v > 0.0) {
                push_cap(&mut st.hist_tg, ev);
                st.tg_last = Some(ev);
                if ev > st.tg_max { st.tg_max = ev; }
            }
            if let Some(pp) = rec.pp_tps.filter(|&v| v > 0.0) {
                push_cap(&mut st.hist_pp, pp);
                st.pp_last = Some(pp);
                if pp > st.pp_max { st.pp_max = pp; }
            }
            if let Some(dp) = rec.draft_pct {
                push_cap(&mut st.hist_draft_acc, dp);
            }
            if let Some(lk) = rec.lcp_keep {
                push_cap(&mut st.hist_kv_hit, (lk * 100.0).clamp(0.0, 100.0));
            }
        }
        if st.tg_last.is_none() {
            if let Some(ev) = st.log.last.ev_tps.filter(|&v| v > 0.0) {
                st.tg_last = Some(ev);
                if ev > st.tg_max { st.tg_max = ev; }
            }
        }
        if st.pp_last.is_none() {
            if let Some(pp) = st.log.last.pp_tps.filter(|&v| v > 0.0) {
                st.pp_last = Some(pp);
                if pp > st.pp_max { st.pp_max = pp; }
            }
        }
    }

    let root = strip_v1(base_url);
    let mut hdrs = Vec::new();
    if !api_key.is_empty() {
        hdrs.push(("Authorization".to_string(), format!("Bearer {}", api_key)));
    }

    let mut raw_slots: Vec<json::Val> = Vec::new();
    match http_request("GET", &format!("{}/slots", root), &hdrs, None, 1) {
        Ok(r) if r.status < 400 => {
            st.online = true;
            st.server_error.clear();
            if let Ok(json::Val::Arr(arr)) = json::parse(&String::from_utf8_lossy(&r.body)) {
                raw_slots = arr;
            }
        }
        Ok(r) => {
            st.online = false;
            st.server_error = format!("HTTP {}", r.status);
        }
        Err(e) => {
            st.online = false;
            st.server_error = redact_secrets(&e);
        }
    }

    let need_props = st.props_at.map(|t| t.elapsed().as_secs() >= 30).unwrap_or(true) || st.model_alias.is_empty();
    if st.online && need_props {
        if let Ok(r) = http_request("GET", &format!("{}/props", root), &hdrs, None, 1) {
            if r.status < 400 {
                if let Ok(v) = json::parse(&String::from_utf8_lossy(&r.body)) {
                    st.model_alias = v.get("model_alias").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    st.backend = v.get("ferrum_backend").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    st.ftype = v.get("model_ftype").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    st.ferrum_gpu_mb = v.get("ferrum_gpu_mb").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
                    st.ferrum_cpu_mb = v.get("ferrum_cpu_mb").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
                    st.inprocess_agent = v.get("inprocess_agent").and_then(|x| x.as_bool()).unwrap_or(false);
                    if let Some(ts) = v.get("total_slots").and_then(|x| x.as_usize()).filter(|&n| n > 0) {
                        st.total_slots = ts;
                    }
                    if let Some(nc) = v.get("default_generation_settings").and_then(|g| g.get("n_ctx")).and_then(|x| x.as_usize()).filter(|&n| n >= 64) {
                        st.n_ctx = nc as u64;
                    }
                }
            }
        }
        if let Ok(r) = http_request("GET", &format!("{}/v1/models", root), &hdrs, None, 1) {
            if r.status < 400 {
                if let Ok(v) = json::parse(&String::from_utf8_lossy(&r.body)) {
                    if let Some(first) = v.get("data").and_then(|d| d.as_arr()).and_then(|a| a.first()) {
                        if st.model_alias.is_empty() {
                            st.model_alias = first.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        }
                        if let Some(meta) = first.get("meta") {
                            st.n_params = meta.get("n_params").and_then(|x| x.as_usize()).map(|n| n as u64).or(st.n_params);
                            st.model_size = meta.get("size").and_then(|x| x.as_usize()).map(|n| n as u64).or(st.model_size);
                        }
                    }
                }
            }
        }
        st.props_at = Some(now);
    }

    // Read status.json & live-output.txt
    st.agent_status = read_json_file(status_path);
    tail_live_file(st);
    let agent_ctx_tok = st
        .agent_status
        .as_ref()
        .and_then(|a| a.get("context_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0) as u64;

    // Multi-slot parsing & EMA throughput smoothing
    let mut views = Vec::new();
    let mut new_prev: HashMap<usize, SlotView> = HashMap::new();
    let mut raw_tg_sum = 0.0_f64;
    let mut raw_pp_sum = 0.0_f64;
    let mut has_tg = false;
    let mut has_pp = false;
    let mut any_proc = false;
    let mut just_finished_pp = 0.0_f64;
    let mut busy_n = 0usize;

    for (idx, sl) in raw_slots.iter().enumerate() {
        let sid = sl.get("id").and_then(|v| v.as_usize()).unwrap_or(idx);
        let task = sl.get("id_task").and_then(|v| v.as_usize()).map(|n| n as u64);
        let processing = sl.get("is_processing").and_then(|v| v.as_bool()).unwrap_or(false);
        if processing { busy_n += 1; }
        let nt = sl.get("next_token").and_then(|v| v.as_arr()).and_then(|a| a.first());
        let decoded = nt
            .and_then(|x| x.get("n_decoded"))
            .or_else(|| sl.get("n_decoded"))
            .and_then(|v| v.as_usize())
            .unwrap_or(0) as u64;
        let remain = nt.and_then(|x| x.get("n_remain")).and_then(|v| v.as_i64());
        let prompt = sl.get("n_prompt_tokens").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
        let processed = sl.get("n_prompt_tokens_processed").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
        let cache = sl.get("n_prompt_tokens_cache").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
        let raw_ctx = sl.get("n_ctx").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
        let sl_ctx = if raw_ctx >= 64 { raw_ctx } else { st.n_ctx };
        let tim = sl.get("timings");
        let tim_pp = tim.and_then(|t| t.get("prompt_per_second")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let tim_tg = tim.and_then(|t| t.get("predicted_per_second")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let prompt_ms = tim.and_then(|t| t.get("prompt_ms")).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let params = sl.get("params");
        let sv = SlotView {
            id: sid,
            task,
            processing,
            decoded,
            remain,
            prompt,
            processed,
            cache,
            n_ctx: sl_ctx,
            kv_hit_pct: if prompt > 0 { Some(((cache as f64 * 100.0 / prompt as f64).clamp(0.0, 100.0) * 10.0).round() / 10.0) } else { None },
            params_temp: params.and_then(|p| p.get("temperature")).and_then(|v| v.as_f64()),
            params_top_p: params.and_then(|p| p.get("top_p")).and_then(|v| v.as_f64()),
            params_top_k: params.and_then(|p| p.get("top_k")).and_then(|v| v.as_usize()).map(|n| n as u64),
            params_n_predict: params.and_then(|p| p.get("n_predict")).and_then(|v| v.as_i64()),
        };
        let ps = st.prev_slots.get(&sid);
        if processing {
            any_proc = true;
            if decoded > 0 {
                if tim_tg > 0.0 {
                    raw_tg_sum += tim_tg;
                    has_tg = true;
                } else if let (Some(prev), Some(d)) = (ps, dt.filter(|&x| x > 0.08)) {
                    if prev.task == task && prev.decoded > 0 && decoded > prev.decoded {
                        raw_tg_sum += (decoded - prev.decoded) as f64 / d;
                        has_tg = true;
                    }
                } else if let Some(d) = dt.filter(|&x| x >= 0.2) {
                    if decoded >= 6 {
                        let p_s = prompt_ms / 1000.0;
                        let eff_dt = if p_s > 0.0 { (d - p_s.min(d * 0.85)).max(0.12) } else { d };
                        raw_tg_sum += decoded as f64 / eff_dt;
                        has_tg = true;
                    }
                }
                if tim_pp > 0.0 {
                    let t_id = task.unwrap_or(0);
                    if st.seen_slot_pp_tasks.get(&sid).copied() != Some(t_id) {
                        st.seen_slot_pp_tasks.insert(sid, t_id);
                        just_finished_pp = just_finished_pp.max(tim_pp);
                        st.pp_last = Some((tim_pp * 10.0).round() / 10.0);
                        if tim_pp > st.pp_max { st.pp_max = tim_pp; }
                    }
                }
            }
            if decoded == 0 || ps.map(|p| p.task == task && processed > p.processed).unwrap_or(false) {
                if tim_pp > 0.0 {
                    raw_pp_sum += tim_pp;
                    has_pp = true;
                } else if let (Some(prev), Some(d)) = (ps, dt.filter(|&x| x > 0.05)) {
                    if prev.task == task && processed > prev.processed {
                        raw_pp_sum += (processed - prev.processed) as f64 / d;
                        has_pp = true;
                    }
                } else if let Some(d) = dt.filter(|&x| x > 0.05) {
                    if processed > cache {
                        raw_pp_sum += (processed - cache) as f64 / d;
                        has_pp = true;
                    }
                }
            }
        }
        new_prev.insert(sid, sv.clone());
        views.push(sv);
    }
    if !views.is_empty() {
        st.total_slots = st.total_slots.max(views.len());
    }
    st.busy_slots = busy_n;
    let cur = views.iter().find(|s| s.processing).or_else(|| views.first()).cloned();
    if let Some(ref c) = cur {
        if c.n_ctx >= 64 {
            st.n_ctx = c.n_ctx;
        }
        st.kv_hit_pct = c.kv_hit_pct;
        st.ctx_used = c.prompt.saturating_add(c.decoded);
        st.ctx_pct = if st.n_ctx > 0 {
            ((st.ctx_used as f64 * 100.0 / st.n_ctx as f64).clamp(0.0, 100.0) * 10.0).round() / 10.0
        } else {
            0.0
        };
    } else {
        st.kv_hit_pct = None;
        st.ctx_used = 0;
        st.ctx_pct = 0.0;
    }
    if any_proc {
        let same_task = cur.as_ref().zip(st.prev_slots.get(&cur.as_ref().map(|c| c.id).unwrap_or(0))).map(|(c, p)| c.task == p.task).unwrap_or(false);
        if st.task_since.is_none() || !same_task {
            st.task_since = Some(now);
        }
    } else {
        st.task_since = None;
    }

    let dt_c = dt.unwrap_or(1.0).clamp(0.1, 3.0);
    let alpha = 1.0 - (-dt_c / 1.25).exp();
    if any_proc {
        st.last_busy_at = Some(now);
        if has_tg {
            let base = st.tg_inst.or_else(|| {
                st.tg_ema_seed.filter(|_| st.last_busy_at.map(|t| now.duration_since(t).as_secs_f64() <= 4.0).unwrap_or(false))
            });
            let next = match base {
                Some(b) => alpha * raw_tg_sum + (1.0 - alpha) * b,
                None => raw_tg_sum,
            };
            st.tg_inst = Some(next);
            st.tg_ema_seed = Some(next);
        } else if cur.as_ref().map(|c| c.decoded == 0).unwrap_or(false) {
            st.tg_inst = None;
        }
        if has_pp {
            let next = match st.pp_inst {
                Some(b) => alpha * raw_pp_sum + (1.0 - alpha) * b,
                None => raw_pp_sum,
            };
            st.pp_inst = Some(next);
            if next > st.pp_max { st.pp_max = next; }
        } else if cur.as_ref().map(|c| c.decoded > 0).unwrap_or(false) {
            st.pp_inst = None;
        }
    } else {
        st.tg_inst = None;
        st.pp_inst = None;
        if st.last_busy_at.map(|t| now.duration_since(t).as_secs_f64() > 4.0).unwrap_or(true) {
            st.tg_ema_seed = None;
        }
    }

    st.slots = views;
    st.prev_slots = new_prev;
    let tg_show = st.tg_inst.or_else(|| {
        if any_proc { st.log.live_tg3.or(st.log.live_tg) } else { None }
    });
    st.tg_show = tg_show;
    if let Some(v) = tg_show.filter(|&x| x > 0.0) {
        st.tg_last = Some((v * 100.0).round() / 100.0);
        if v > st.tg_max { st.tg_max = v; }
    }
    st.pp_show = st.pp_inst;
    if let Some(v) = st.pp_show.filter(|&x| x > 0.0) {
        st.pp_last = Some((v * 10.0).round() / 10.0);
        if v > st.pp_max { st.pp_max = v; }
    }

    // Drain sub-interval completed log tasks into ring buffers (anti-sawtooth)
    let done: Vec<TaskRecord> = st.log.new_completed.drain(..).collect();
    if !done.is_empty() {
        st.last_busy_at = Some(now);
        for rec in done {
            if let Some(ev) = rec.ev_tps.filter(|&v| v > 0.0) {
                push_cap(&mut st.hist_tg, ev);
                st.tg_last = Some(ev);
                st.tg_ema_seed = Some(ev);
                if ev > st.tg_max { st.tg_max = ev; }
            }
            if let Some(pp) = rec.pp_tps.filter(|&v| v > 0.0) {
                push_cap(&mut st.hist_pp, pp);
                st.pp_last = Some(pp);
                if pp > st.pp_max { st.pp_max = pp; }
            }
        }
    } else {
        let in_gap = tg_show.is_none()
            && st.tg_last.unwrap_or(0.0) > 0.0
            && agent_ctx_tok > 0
            && st.last_busy_at.map(|t| now.duration_since(t).as_secs_f64() <= 2.5).unwrap_or(false);
        let tg_pt = tg_show.unwrap_or_else(|| if in_gap { st.tg_last.unwrap_or(0.0) } else { 0.0 });
        push_cap(&mut st.hist_tg, tg_pt);
        let pp_pt = st.pp_show.filter(|&x| x > 0.0).unwrap_or(just_finished_pp);
        push_cap(&mut st.hist_pp, pp_pt);
    }

    push_cap(&mut st.hist_ctx_pct, st.ctx_pct);
    let last_kv = st.hist_kv_hit.back().copied().unwrap_or(0.0);
    push_cap(&mut st.hist_kv_hit, st.kv_hit_pct.unwrap_or(last_kv));
    push_cap(&mut st.hist_draft_acc, st.log.last.draft_pct.unwrap_or(0.0));
    push_cap(&mut st.hist_agent_ctx, agent_ctx_tok.max(st.ctx_used) as f64);

    // Sensor / VRAM total reconciliation
    read_sensors(&mut st.sys, &st.sensor_paths.clone());
    if st.sys.vram_ded.is_none() && st.ferrum_gpu_mb > 0 {
        st.sys.vram_ded = Some(st.ferrum_gpu_mb as f64 * MIB);
    }
    if let Some(vt) = st.sys.vram_total.filter(|&v| v > st.vram_total_cfg) {
        st.vram_total_cfg = vt;
    }
    if let Some(vd) = st.sys.vram_ded.filter(|&v| v > st.vram_total_cfg) {
        let gib = vd / GIB;
        for b in VRAM_BUCKETS_GIB {
            if b >= gib {
                st.vram_total_cfg = b * GIB;
                break;
            }
        }
    }
    st.sys.vram_total = Some(st.vram_total_cfg);

    push_cap(&mut st.hist_gpu, st.sys.gpu_util.unwrap_or(0.0));
    let vram_pct = st.sys.vram_ded.map(|d| (d * 100.0 / st.vram_total_cfg.max(1.0)).clamp(0.0, 100.0)).unwrap_or(0.0);
    push_cap(&mut st.hist_vram, vram_pct);
    push_cap(&mut st.hist_cpu, st.sys.cpu_total.unwrap_or(0.0));
    push_cap(&mut st.hist_ram, st.sys.ram_load.unwrap_or(0.0));
}

fn poll_analytics(st: &mut TuiState, state_dir: &Path, metrics_dir: &Path) {
    st.benchmark = read_json_file(&metrics_dir.join("model_comparison.json"));
    st.rl_policy = read_json_file(&state_dir.join("rl_policy.json"));
    if let Some(json::Val::Arr(arr)) = read_json_file(&state_dir.join("episodic_memory.json")) {
        st.episodic_count = arr.len();
        st.episodic_rewards.clear();
        let mut ok_n = 0usize;
        let start = arr.len().saturating_sub(48);
        let slice = &arr[start..];
        for e in slice {
            let rv = e.get("reward").or_else(|| e.get("q_value")).and_then(|v| v.as_f64()).unwrap_or(0.0);
            st.episodic_rewards.push_back(rv);
            let out = e.get("outcome").or_else(|| e.get("phase")).and_then(|v| v.as_str()).unwrap_or("");
            if out == "completed" || rv > 0.0 {
                ok_n += 1;
            }
        }
        st.episodic_pass_rate = if slice.is_empty() { 0.0 } else { ok_n as f64 * 100.0 / slice.len() as f64 };
    }
    st.evolved_rules = read_json_file(&state_dir.join("evolved_rules.json"));
    let ft_dir = st
        .cfg_val
        .get("finetune")
        .and_then(|f| f.get("dir"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(expand_tilde)
        .unwrap_or_else(|| metrics_dir.join("finetune"));
    st.sft_count = count_lines_fast(&ft_dir.join("trajectories_sft.jsonl"));
    st.dpo_count = count_lines_fast(&ft_dir.join("preference_dpo.jsonl"));
}

// ---------- Panel Builders ----------
fn panel_stream(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let title = match (st.live_raw.is_empty(), st.live_age_s) {
        (false, Some(age)) if age < 15.0 => "STREAM · live".to_string(),
        (false, Some(age)) => format!("STREAM · {} ago", fmt_dur(Some(age))),
        _ => "STREAM".to_string(),
    };
    let mut p = Panel::new(&title, width, pal);
    let mut inner_h = height.saturating_sub(2).max(1);
    if inner_h >= 6 && !st.live_raw.is_empty() {
        p.add(pal.sty(&fit_width("생각┆ 출력▎ 명령» 결과← PEER@  (n:Task /:Mem j/k:Scroll)", p.inner), &["faint"]), p.inner);
        inner_h -= 1;
    }
    let rows = if !st.live_raw.is_empty() {
        let secs = parse_stream_sections(st.live_raw.trim_end_matches('\n'));
        stream_rows(&secs, p.inner, pal)
    } else {
        vec![(pal.sty(&fit_width("(대기 중 — 'n' 작업 실행 / live-output 자동 표시)", p.inner), &["mid"]), p.inner)]
    };
    let end = rows.len().saturating_sub(st.scroll);
    let start = end.saturating_sub(inner_h);
    for (s, pw) in &rows[start..end] {
        p.add(s.clone(), *pw);
    }
    p.render(height)
}

fn panel_agent(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("AGENT · ferrum harness", width, pal);
    let Some(ref ag) = st.agent_status else {
        p.text("하네스 대기 중 (작업 시작 시 표시)", "mid");
        return p.render(height);
    };
    let tid = ag.get("task_id").and_then(|v| match v {
        json::Val::Str(s) if !s.is_empty() => Some(s.clone()),
        json::Val::Num(n) => Some(format!("{}", *n as i64)),
        _ => None,
    });
    let phase = ag.get("phase").and_then(|v| v.as_str()).unwrap_or("idle");
    let stats = ag.get("stats");
    let tc = stats.and_then(|s| s.get("tool_calls")).and_then(|v| v.as_usize()).unwrap_or(0);
    if tid.is_none() && phase == "idle" && tc == 0 {
        p.text("하네스 대기 중 (작업 시작 시 표시)", "mid");
        return p.render(height);
    }
    let raw_title = ag.get("title").and_then(|v| v.as_str()).unwrap_or("");
    let bg_run = ag.get("bg_running").and_then(|v| v.as_usize()).unwrap_or(0);
    let bg_tag = if bg_run > 0 { format!(" [BG:{}]", bg_run) } else { String::new() };
    let title_clean = clean_inline(raw_title);
    let title_disp = if title_clean.is_empty() {
        format!("#{}{}", tid.as_deref().unwrap_or("-"), bg_tag)
    } else {
        format!("#{}{}{}", tid.as_deref().unwrap_or("-"), bg_tag, format!(" {}", title_clean))
    };
    p.kv("작업", &title_disp, 10, "fg");

    let step = ag.get("step").and_then(|v| v.as_usize()).unwrap_or(0);
    let max_s = ag.get("max_steps").and_then(|v| v.as_usize()).unwrap_or(0);
    let tm = ag.get("think_mode").and_then(|v| v.as_str()).unwrap_or("");
    let tl = ag.get("think_level").and_then(|v| v.as_str()).unwrap_or("");
    let th_s = if tm == "auto" && !tl.is_empty() {
        format!(" · auto→{}", tl)
    } else if !tl.is_empty() {
        format!(" · think={}", tl)
    } else {
        String::new()
    };
    let el = ag.get("elapsed_s").and_then(|v| v.as_f64());
    p.kv("단계", &format!("{} · step {}/{}{} · {}", phase, step, max_s, th_s, fmt_dur(el)), 10, "fg");

    if let Some(todos) = ag.get("todos").and_then(|v| v.as_arr()) {
        if !todos.is_empty() {
            let done = todos.iter().filter(|t| t.get("done").and_then(|b| b.as_bool()).unwrap_or(false)).count();
            let cur = todos
                .iter()
                .find(|t| !t.get("done").and_then(|b| b.as_bool()).unwrap_or(false))
                .and_then(|t| t.get("text").and_then(|v| v.as_str()))
                .unwrap_or("완료");
            p.kv("todo", &format!("{}/{} · {}", done, todos.len(), clean_inline(cur)), 10, "fg");
        }
    }
    let sc = ag.get("scratch");
    let has_plan = sc.and_then(|x| x.get("plan")).and_then(|v| v.as_str()).map(|s| !s.is_empty()).unwrap_or(false);
    let hn = sc.and_then(|x| x.get("hypotheses")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
    let en = sc.and_then(|x| x.get("evidence")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
    let vn = sc.and_then(|x| x.get("verifications")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
    let fail = stats.and_then(|s| s.get("failures")).and_then(|v| v.as_usize()).unwrap_or(0);
    p.kv("원장/도구", &format!("P:{} H:{} E:{} V:{} · call {} err {}", if has_plan { "O" } else { "X" }, hn, en, vn, tc, fail), 10, "fg");

    let pt = stats.and_then(|s| s.get("prompt_tokens")).and_then(|v| v.as_usize()).unwrap_or(0) as u64;
    let ct = stats.and_then(|s| s.get("completion_tokens")).and_then(|v| v.as_usize()).unwrap_or(0) as u64;
    let me = stats.and_then(|s| s.get("mask_events")).and_then(|v| v.as_usize()).unwrap_or(0);
    let cm = stats.and_then(|s| s.get("compactions")).and_then(|v| v.as_usize()).unwrap_or(0);
    p.kv("토큰/압축", &format!("{}+{} · mask {} cmp {}", fmt_int(Some(pt)), fmt_int(Some(ct)), me, cm), 10, "fg");

    if let Some(rt) = ag.get("recent_tools").and_then(|v| v.as_arr()) {
        for item in rt.iter().rev().take(3).rev() {
            let ok = item.get("ok").and_then(|v| v.as_bool()).unwrap_or(true);
            let at = item.get("at").and_then(|v| v.as_str()).unwrap_or("");
            let tl_n = item.get("tool").and_then(|v| v.as_str()).unwrap_or("");
            let sum = item.get("summary").and_then(|v| v.as_str()).unwrap_or("");
            p.text(&format!("{} {} [{}] {}", at, tl_n, if ok { "ok" } else { "ERR" }, clean_inline(sum)), if ok { "mid" } else { "err" });
        }
    }
    p.render(height)
}

fn panel_slot(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("SLOT / KV CACHE", width, pal);
    if !st.online {
        p.text(&format!("오프라인 ({})", if st.server_error.is_empty() { "no connection" } else { &st.server_error }), "mid");
        return p.render(height);
    }
    if st.slots.len() >= 2 {
        for sl in st.slots.iter().take(3) {
            let used = sl.prompt.saturating_add(sl.decoded);
            let kv = sl.kv_hit_pct.map(|v| format!("{:.0}%", v)).unwrap_or_else(|| "-".to_string());
            let task_s = sl.task.map(|t| format!("#{}", t)).unwrap_or_else(|| "-".to_string());
            p.kv(
                &format!("S{}", sl.id),
                &format!("{} {} · {}/{} · KV {}", if sl.processing { "생성" } else { "대기" }, task_s, fmt_int(Some(used)), fmt_int(Some(sl.n_ctx.max(st.n_ctx))), kv),
                4,
                "fg",
            );
        }
        if st.n_ctx > 0 && height >= 6 {
            let bw = p.inner.saturating_sub(12 + 22).max(6);
            let right = format!(" {:4.1}% {}/{}", st.ctx_pct, fmt_int(Some(st.ctx_used)), fmt_int(Some(st.n_ctx)));
            let line = format!(
                "{}{}{}",
                pal.sty(&fit_width("컨텍스트", 12), &["dim"]),
                bar_pct(Some(st.ctx_pct), bw, pal, if st.ctx_pct >= 72.0 { "warn" } else { "ok" }),
                pal.sty(&right, &["mid"]),
            );
            p.add(line, 12 + bw + disp_width(&right));
        }
        return p.render(height);
    }
    if let Some(sl) = st.slots.first() {
        let el = st.task_since.map(|t| t.elapsed().as_secs_f64());
        p.kv("상태", &format!("{} · task {} · 경과 {}", if sl.processing { "생성 중" } else { "대기" }, sl.task.map(|t| t.to_string()).unwrap_or_else(|| "-".to_string()), fmt_dur(el)), 12, "fg");
        let kv_s = sl.kv_hit_pct.map(|v| format!(" · KV hit {:.1}%", v)).unwrap_or_default();
        p.kv("프롬프트", &format!("{} tok (처리 {} · 캐시 {}){}", fmt_int(Some(sl.prompt)), fmt_int(Some(sl.processed)), fmt_int(Some(sl.cache)), kv_s), 12, "fg");
        let rem_s = sl.remain.filter(|&r| r >= 0).map(|r| format!(" · 남음 {}", fmt_int(Some(r as u64)))).unwrap_or_default();
        p.kv("생성", &format!("{} tok{}", fmt_int(Some(sl.decoded)), rem_s), 12, "fg");
        if st.n_ctx > 0 {
            let bw = p.inner.saturating_sub(12 + 22).max(6);
            let right = format!(" {:4.1}% {}/{}", st.ctx_pct, fmt_int(Some(st.ctx_used)), fmt_int(Some(st.n_ctx)));
            let line = format!(
                "{}{}{}",
                pal.sty(&fit_width("컨텍스트", 12), &["dim"]),
                bar_pct(Some(st.ctx_pct), bw, pal, if st.ctx_pct >= 72.0 { "warn" } else { "ok" }),
                pal.sty(&right, &["mid"]),
            );
            p.add(line, 12 + bw + disp_width(&right));
        }
        let mut samp = Vec::new();
        if let Some(t) = sl.params_temp { samp.push(format!("temp {:.2}", t)); }
        if let Some(tp) = sl.params_top_p { samp.push(format!("top_p {:.2}", tp)); }
        if let Some(tk) = sl.params_top_k { samp.push(format!("top_k {}", tk)); }
        if let Some(np) = sl.params_n_predict { samp.push(format!("max {}", np)); }
        if !samp.is_empty() {
            p.kv("샘플링", &samp.join(" · "), 12, "fg");
        }
    } else {
        p.text("(슬롯 정보 없음)", "mid");
    }
    p.render(height)
}

fn panel_last_llm(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("LAST LLM / MTP", width, pal);
    let lt = &st.log.last;
    if lt.pp_tps.is_some() || lt.ev_tps.is_some() {
        p.kv("프롬프트", &format!("{:.0} t/s ({} tok · {:.2}s)", lt.pp_tps.unwrap_or(0.0), fmt_int(lt.pp_tokens), lt.pp_ms.unwrap_or(0.0) / 1000.0), 12, "fg");
        p.kv("생성 평가", &format!("{:.1} t/s ({} tok · {:.2}s)", lt.ev_tps.unwrap_or(0.0), fmt_int(lt.ev_tokens), lt.ev_ms.unwrap_or(0.0) / 1000.0), 12, "fg");
    }
    if let Some(tms) = lt.total_ms {
        p.kv("총 시간", &format!("{:.2}s ({} tok)", tms / 1000.0, fmt_int(lt.total_tokens)), 12, "fg");
    }
    if let Some(dp) = lt.draft_pct {
        p.kv("MTP draft", &format!("{:.1}% ({}/{} · mean {:.2})", dp, fmt_int(lt.draft_ok), fmt_int(lt.draft_gen), lt.draft_mean.unwrap_or(0.0)), 12, "fg");
    }
    if let Some(gr) = lt.graphs_reused {
        p.kv("그래프", &format!("재사용 {} · realloc {}", fmt_int(Some(gr)), fmt_int(lt.reallocs)), 12, "fg");
    }
    let acc_avg = if st.log.accept_n > 0 {
        Some((st.log.accept_sum / st.log.accept_n as f64) * 100.0)
    } else {
        lt.draft_pct
    };
    let mtp_s = acc_avg.map(|a| format!(" · MTP {:.1}%", a)).unwrap_or_default();
    p.kv("세션", &format!("{}건 · {} tok{} · {}", st.log.tasks_done, fmt_int(Some(st.log.tokens_done)), mtp_s, fmt_dur(Some(st.started_at.elapsed().as_secs_f64()))), 12, "fg");
    if let Some(np) = st.n_params {
        let sz_s = st.model_size.map(|s| format!(" · {}", fmt_gb(Some(s as f64)))).unwrap_or_default();
        p.kv("모델", &format!("{:.1}B{}", np as f64 / 1e9, sz_s), 12, "fg");
    }
    p.render(height)
}

fn panel_throughput(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("THROUGHPUT · 생성/프롬프트 t/s", width, pal);
    let tg_st = series_stats(&st.hist_tg, true);
    let pp_st = series_stats(&st.hist_pp, true);
    let any_proc = st.busy_slots > 0;
    let graph_rows = height.saturating_sub(4).max(2);
    let gw = p.inner.saturating_sub(5).max(8);
    let max_recent = st.hist_tg.iter().rev().take(gw).copied().fold(0.0_f64, f64::max);
    let vmax = (max_recent * 1.15).max(20.0);
    let (graph, hi) = area_graph(&st.hist_tg, gw, graph_rows, Some(vmax));
    for (i, ln) in graph.into_iter().enumerate() {
        let lb = if i == 0 {
            format!("{:4.0}", hi)
        } else if i + 1 == graph_rows {
            "   0".to_string()
        } else {
            "    ".to_string()
        };
        p.add(format!("{} {}", pal.sty(&ln, &["cyan"]), pal.sty(&lb, &["dim"])), gw + 5);
    }
    let tg_lead = if let Some(v) = st.tg_show {
        format!("{:5.1} t/s", v)
    } else if any_proc && st.pp_show.is_some() {
        "prefill…".to_string()
    } else if any_proc && st.tg_last.is_some() {
        format!("run ({:.1})", st.tg_last.unwrap())
    } else if any_proc {
        "running…".to_string()
    } else if let Some(v) = st.tg_last {
        format!("last {:.1}", v)
    } else {
        "-".to_string()
    };
    let avg_s = tg_st.avg.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".to_string());
    let p95_s = tg_st.p95.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".to_string());
    let max_s = if st.tg_max > 0.0 { format!("{:.1}", st.tg_max) } else { "-".to_string() };
    let tg_line = format!("{} · avg {} · p95 {} · max {}", tg_lead, avg_s, p95_s, max_s);
    p.add(format!("{}{}", pal.sty(&fit_width("생성", 5), &["dim"]), pal.sty(&fit_width(&tg_line, p.inner.saturating_sub(5).max(4)), &["fg"])), p.inner);

    let pp_cur = st.pp_show.or(st.pp_last).map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".to_string());
    let pp_avg = pp_st.avg.map(|v| format!("/{:.0}", v)).unwrap_or_default();
    let pp_lbl = fit_width(&format!("프롬 {}{} t/s ", pp_cur, pp_avg), 21);
    let pw = p.inner.saturating_sub(21).max(6);
    p.add(format!("{}{}", pal.sty(&pp_lbl, &["dim"]), pal.sty(&spark(&st.hist_pp, pw, None), &["ok"])), 21 + pw);
    p.render(height)
}

fn panel_kv_mtp_trends(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("KV CACHE · MTP · CTX 트렌드", width, pal);
    let lw = 10;
    let sw = p.inner.saturating_sub(lw + 13).max(8);
    let kv_avg = series_stats(&st.hist_kv_hit, true).avg.unwrap_or(0.0);
    let kv_lbl = format!(" {:4.1}%/{:.0}%", st.kv_hit_pct.unwrap_or(0.0), kv_avg);
    p.add(format!("{}{}{}", pal.sty(&fit_width("KV hit", lw), &["dim"]), pal.sty(&spark(&st.hist_kv_hit, sw, Some(100.0)), &["cyan"]), pal.sty(&kv_lbl, &["mid"])), lw + sw + disp_width(&kv_lbl));
    if height >= 4 {
        let mtp_now = if st.log.accept_n > 0 {
            (st.log.accept_sum / st.log.accept_n as f64) * 100.0
        } else {
            st.log.last.draft_pct.unwrap_or(0.0)
        };
        let ml = format!(" {:4.1}%", mtp_now);
        p.add(format!("{}{}{}", pal.sty(&fit_width("MTP acc", lw), &["dim"]), pal.sty(&spark(&st.hist_draft_acc, sw, Some(100.0)), &["pur"]), pal.sty(&ml, &["mid"])), lw + sw + disp_width(&ml));
    }
    if height >= 5 {
        let cl = format!(" {:4.1}%", st.ctx_pct);
        p.add(format!("{}{}{}", pal.sty(&fit_width("CTX occ", lw), &["dim"]), pal.sty(&spark(&st.hist_ctx_pct, sw, Some(100.0)), &[if st.ctx_pct >= 72.0 { "warn" } else { "ok" }]), pal.sty(&cl, &["mid"])), lw + sw + disp_width(&cl));
    }
    p.render(height)
}

fn panel_gpu(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("GPU / VRAM", width, pal);
    let lw = 11;
    let bw = p.inner.saturating_sub(lw + 5).max(8);
    let util = st.sys.gpu_util;
    let us = util.map(|u| format!(" {:3.0}%", u)).unwrap_or_else(|| "    -".to_string());
    p.add(format!("{}{}{}", pal.sty(&fit_width("ferrum GPU", lw), &["dim"]), bar_pct(util, bw, pal, "warn"), pal.sty(&us, &["fg"])), lw + bw + disp_width(&us));
    let gr = height.saturating_sub(6).max(1);
    let (graph, _) = area_graph(&st.hist_gpu, bw, gr, Some(100.0));
    for ln in graph {
        p.add(format!("{}{}", " ".repeat(lw), pal.sty(&ln, &["warn"])), lw + bw);
    }
    if let (Some(vd), Some(vt)) = (st.sys.vram_ded, st.sys.vram_total) {
        let pct = (vd * 100.0 / vt.max(1.0)).clamp(0.0, 100.0);
        let vs = format!(" {:3.0}%", pct);
        p.add(format!("{}{}{}", pal.sty(&fit_width("VRAM", lw), &["dim"]), bar_pct(Some(pct), bw, pal, if pct >= 90.0 { "err" } else { "cyan" }), pal.sty(&vs, &["fg"])), lw + bw + disp_width(&vs));
        let sh = st.sys.vram_shared.map(|s| format!(" · 공유 {}", fmt_gb(Some(s)))).unwrap_or_default();
        p.kv("", &format!("{}/{} 전용{}", fmt_gb(Some(vd)), fmt_gb(Some(vt)), sh), lw, "fg");
    }
    let temp_s = st.sys.gpu_temp.map(|t| format!("{:.0}°C", t)).unwrap_or_else(|| "n/a".to_string());
    let mut extra = Vec::new();
    if let Some(pw) = st.sys.gpu_power { extra.push(format!("{:.0}W", pw)); }
    if let Some(fnr) = st.sys.gpu_fan { extra.push(format!("{:.0}rpm", fnr)); }
    let note = if st.sys.gpu_temp.is_none() && !st.sys.temp_note.is_empty() { format!(" ({})", st.sys.temp_note) } else { String::new() };
    let t_line = if extra.is_empty() { format!("{}{}", temp_s, note) } else { format!("{} · {}{}", temp_s, extra.join(" · "), note) };
    p.kv("온도", &t_line, lw, "fg");
    p.render(height)
}

fn panel_cpu_ram(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut p = Panel::new("CPU / CORES / RAM / IO", width, pal);
    let lw = 10;
    let bw = p.inner.saturating_sub(lw + 5).max(8);
    let ct = st.sys.cpu_total;
    let cs = ct.map(|c| format!(" {:3.0}%", c)).unwrap_or_else(|| "    -".to_string());
    p.add(format!("{}{}{}", pal.sty(&fit_width("CPU 전체", lw), &["dim"]), bar_pct(ct, bw, pal, "ok"), pal.sty(&cs, &["fg"])), lw + bw + disp_width(&cs));

    let inner_h = height.saturating_sub(2);
    if !st.sys.cores.is_empty() {
        let rows = if inner_h >= 10 { 2 } else { 1 };
        let n = st.sys.cores.len();
        let per = ((n + rows - 1) / rows).max(1);
        let cell = (bw.saturating_sub(per - 1) / per).max(2);
        let rem = bw.saturating_sub(cell * per + per - 1);
        for r in 0..rows {
            let st_i = r * per;
            let ed_i = (st_i + per).min(n);
            if st_i >= ed_i {
                break;
            }
            let mut row_s = pal.sty(&fit_width(if r == 0 { "코어" } else { "" }, lw), &["dim"]);
            let mut row_w = lw;
            for (ci, &cv) in st.sys.cores[st_i..ed_i].iter().enumerate() {
                if ci > 0 {
                    let g = 1 + if ci - 1 < rem { 1 } else { 0 };
                    row_s.push_str(&" ".repeat(g));
                    row_w += g;
                }
                row_s.push_str(&bar_pct(Some(cv), cell, pal, "ok"));
                row_w += cell;
            }
            p.add(row_s, row_w);
        }
    }
    if inner_h >= 9 {
        p.add(format!("{}{}", pal.sty(&fit_width("CPU 기록", lw), &["dim"]), pal.sty(&spark(&st.hist_cpu, bw, Some(100.0)), &["ok"])), lw + bw);
    }
    let f_cpu = st.sys.ferrum_cpu.map(|c| format!("{:.0}%", c)).unwrap_or_else(|| "-".to_string());
    let f_pid = st.sys.ferrum_pid.map(|pid| format!(" · pid {}", pid)).unwrap_or_default();
    let f_el = st.sys.ferrum_elapsed.map(|e| format!(" · {}", fmt_dur(Some(e)))).unwrap_or_default();
    p.kv("ferrum", &format!("CPU {}{}{}", f_cpu, f_pid, f_el), lw, "fg");

    if let Some(rt) = st.sys.ram_total.filter(|&v| v > 0.0) {
        let avail = st.sys.ram_avail.unwrap_or(0.0);
        let used = (rt - avail).max(0.0);
        let pct = ((used * 100.0) / rt).clamp(0.0, 100.0);
        let rs = format!(" {:3.0}%", pct);
        p.add(format!("{}{}{}", pal.sty(&fit_width("RAM", lw), &["dim"]), bar_pct(Some(pct), bw, pal, if pct >= 92.0 { "err" } else { "cyan" }), pal.sty(&rs, &["fg"])), lw + bw + disp_width(&rs));
        let cm = st.sys.committed_pct.map(|c| format!(" · 커밋 {:.0}%", c)).unwrap_or_default();
        p.kv("", &format!("{}/{} · 여유 {}{}", fmt_gb(Some(used)), fmt_gb(Some(rt)), fmt_gb(Some(avail)), cm), lw, "fg");
    }
    if let Some(ws) = st.sys.ferrum_ws {
        let pr = st.sys.ferrum_private.map(|v| format!(" · Priv {}", fmt_gb(Some(v)))).unwrap_or_default();
        p.kv("메모리", &format!("WS {}{}", fmt_gb(Some(ws)), pr), lw, "fg");
    }
    let mut io_p = Vec::new();
    if st.sys.disk_r.is_some() || st.sys.disk_w.is_some() {
        io_p.push(format!("R {} W {}", fmt_rate(st.sys.disk_r), fmt_rate(st.sys.disk_w)));
    }
    if st.sys.net_bps.is_some() {
        io_p.push(format!("Net {}", fmt_rate(st.sys.net_bps)));
    }
    if !io_p.is_empty() {
        p.kv("IO", &io_p.join(" · "), lw, "fg");
    }
    p.render(height)
}

fn render_compact_dash(st: &TuiState, width: usize, height: usize, pal: Palette) -> Vec<String> {
    let mut out = Vec::new();
    let tg = st.tg_show.or(st.tg_last).map(|v| format!("{:.1} t/s", v)).unwrap_or_else(|| "-".to_string());
    let kv = st.kv_hit_pct.map(|v| format!("{:.0}%", v)).unwrap_or_else(|| "-".to_string());
    out.push(pal.sty(&fit_width(&format!("{} · {} · KV {}", if st.busy_slots > 0 { "BUSY" } else { "IDLE" }, tg, kv), width), &["fg"]));
    out.push(pal.sty(&fit_width(&format!("ctx {}/{} ({:.0}%)", st.ctx_used, st.n_ctx, st.ctx_pct), width), &["mid"]));
    out.push(pal.sty(&spark(&st.hist_tg, width, None), &["cyan"]));
    out.push(pal.sty(&fit_width(&format!("GPU {}% · VRAM {} · CPU {}%", st.sys.gpu_util.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".into()), fmt_gb(st.sys.vram_ded), st.sys.cpu_total.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".into())), width), &["mid"]));
    out.truncate(height.max(1));
    out
}

// ---------- Full 4-Tab Frame Renderer ----------
pub fn render_tui_frame(st: &TuiState, width: usize, height: usize, plain: bool) -> String {
    let w = width.max(60);
    let h = height.max(18);
    let pal = Palette::pick(&st.theme, plain);
    let shared = st.shared.lock().unwrap();
    let s_act = shared.srv_action.clone();
    let s_el = shared.srv_started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let task_running = shared.task_running;
    let mem_res = shared.memory_result.clone();
    let last_ans = shared.last_answer.clone();
    let last_err = shared.last_error.clone();
    let doc_txt = shared.doctor_text.clone();
    drop(shared);

    let mut lines: Vec<String> = Vec::with_capacity(h);

    // 1. Header bar
    let (badge_txt, badge_k): (String, &[&str]) = if s_act == "starting" {
        (format!(" STARTING ferrum {:.0}s ", s_el), &["rev", "warn"])
    } else if s_act == "stopping" {
        (" STOPPING… ".to_string(), &["rev", "warn"])
    } else if !st.online {
        (" OFFLINE (o:켜기) ".to_string(), &["rev", "err"])
    } else if task_running {
        (" AGENT RUN ".to_string(), &["rev", "warn"])
    } else if st.busy_slots > 0 {
        (" PROCESSING ".to_string(), &["rev", "ok"])
    } else {
        (" IDLE ".to_string(), &["bold"])
    };
    let model = if st.model_alias.is_empty() { "offline" } else { st.model_alias.as_str() };
    let mut meta = vec!["[ferrum]".to_string()];
    if !st.ftype.is_empty() { meta.push(st.ftype.clone()); }
    if st.n_ctx > 0 { meta.push(format!("ctx {}", fmt_int(Some(st.n_ctx)))); }
    meta.push(format!("slots {}", st.total_slots.max(1)));
    let tg_txt = if let Some(v) = st.tg_show {
        format!("{:.1} t/s", v)
    } else if st.busy_slots > 0 && st.pp_show.is_some() {
        format!("pp {:.0} t/s", st.pp_show.unwrap())
    } else if let Some(v) = st.tg_last {
        format!("last {:.1} t/s", v)
    } else {
        "- t/s".to_string()
    };
    let kv_txt = st.kv_hit_pct.map(|v| format!("KV {:.0}%", v)).unwrap_or_else(|| "KV -".to_string());
    let hdr_left = format!(" FERRUM · STUDIO v{}  {}  {} ", FERRUM_VERSION, model, meta.join(" · "));
    let hdr_right = format!(" {} · {} · {} ", tg_txt, kv_txt, clock_hms());
    let bw = disp_width(&badge_txt);
    let rw_h = disp_width(&hdr_right);
    let left_clip = clip_width(&hdr_left, w.saturating_sub(bw + rw_h + 1));
    let lw_h = disp_width(&left_clip);
    let gap = w.saturating_sub(lw_h + bw + rw_h);
    let right_clip = clip_width(&hdr_right, w.saturating_sub(lw_h + bw));
    let hdr_line = if plain {
        format!("{}{}{}{}", left_clip, badge_txt, " ".repeat(gap), right_clip)
    } else {
        format!("{}{}{}{}{}{}{}{}", pal.hdr, left_clip, pal.sty(&badge_txt, badge_k), pal.hdr, " ".repeat(gap), right_clip, pal.rst, format!("{}{}", pal.bg, pal.fg))
    };
    lines.push(hdr_line);

    // 2. Tab bar
    let tab_names = ["[1] Live Dash", "[2] Workspace", "[3] Statistics", "[4] Settings"];
    let mut tb_parts = Vec::with_capacity(4);
    let mut tb_plain_l = 0usize;
    for (i, nm) in tab_names.iter().enumerate() {
        let lbl = format!(" {} ", nm);
        tb_plain_l += disp_width(&lbl) + if i > 0 { 1 } else { 0 };
        if i == st.tab {
            tb_parts.push(pal.sty(&lbl, &["rev", "bold"]));
        } else {
            tb_parts.push(pal.sty(&lbl, &["dim"]));
        }
    }
    let live_th = st
        .agent_status
        .as_ref()
        .and_then(|ag| {
            let tm = ag.get("think_mode").and_then(|v| v.as_str()).unwrap_or("");
            let tl = ag.get("think_level").and_then(|v| v.as_str()).unwrap_or("");
            let ph = ag.get("phase").and_then(|v| v.as_str()).unwrap_or("idle");
            if tm == "auto" && !tl.is_empty() && ph != "idle" {
                Some(format!("auto→{}", tl))
            } else {
                None
            }
        })
        .unwrap_or_else(|| st.think.clone());
    let paused_s = if st.paused { " [PAUSED]" } else { "" };
    let inproc_s = if st.inprocess_agent { " InProc" } else { "" };
    let tb_right = format!("think={} mode={} {} RSS {:.0}MB{}{} ", live_th, st.mode, st.theme, st.sys.self_rss_mb, inproc_s, paused_s);
    let tb_right_clip = clip_width(&tb_right, w.saturating_sub(tb_plain_l + 1));
    let tb_gap = w.saturating_sub(tb_plain_l + disp_width(&tb_right_clip));
    lines.push(format!("{}{}{}", tb_parts.join(" "), " ".repeat(tb_gap), pal.sty(&tb_right_clip, &["mid"])));

    // 3. Separator
    let body_h = h.saturating_sub(4);
    lines.push(pal.sty(&"─".repeat(w), &["border"]));

    // 4. Active tab body
    match st.tab {
        0 => {
            if w < 76 || body_h < 18 {
                lines.extend(render_compact_dash(st, w, body_h, pal));
            } else {
                let lw = (w * 54) / 100;
                let rw = w - lw - 1;
                let slot_h = if body_h >= 24 { 7 } else { 6 };
                let mut last_h = if body_h >= 30 { 8 } else { 6 };
                let has_agent = st
                    .agent_status
                    .as_ref()
                    .map(|ag| {
                        ag.get("task_id").map(|v| !matches!(v, json::Val::Null)).unwrap_or(false)
                            || ag.get("stats").and_then(|s| s.get("tool_calls")).and_then(|v| v.as_usize()).unwrap_or(0) > 0
                    })
                    .unwrap_or(false);
                let mut agent_h = if has_agent { if body_h >= 29 { 9 } else { 7 } } else { 4 };
                let mut out_h = body_h.saturating_sub(slot_h + agent_h + last_h);
                if out_h < 7 {
                    let mut need = 7 - out_h;
                    let take_l = need.min(last_h.saturating_sub(5));
                    last_h -= take_l;
                    need -= take_l;
                    let take_a = need.min(agent_h.saturating_sub(4));
                    agent_h -= take_a;
                    out_h += take_l + take_a;
                }
                let mut cpu_h = body_h.saturating_sub(16).clamp(8, 12);
                let kvm_h = if body_h >= 28 { 5 } else { 4 };
                let gpu_h = (body_h.saturating_sub(cpu_h + kvm_h) / 2).clamp(6, 10);
                let thr_h = body_h.saturating_sub(cpu_h + kvm_h + gpu_h).max(6);
                if thr_h + kvm_h + gpu_h + cpu_h > body_h {
                    cpu_h = cpu_h.saturating_sub(thr_h + kvm_h + gpu_h + cpu_h - body_h).max(6);
                }

                let mut left = Vec::with_capacity(body_h);
                left.extend(panel_stream(st, lw, out_h, pal));
                left.extend(panel_agent(st, lw, agent_h, pal));
                left.extend(panel_slot(st, lw, slot_h, pal));
                left.extend(panel_last_llm(st, lw, last_h, pal));

                let mut right = Vec::with_capacity(body_h);
                right.extend(panel_throughput(st, rw, thr_h, pal));
                right.extend(panel_kv_mtp_trends(st, rw, kvm_h, pal));
                right.extend(panel_gpu(st, rw, gpu_h, pal));
                right.extend(panel_cpu_ram(st, rw, cpu_h, pal));

                for i in 0..body_h {
                    let l_ln = left.get(i).map(|s| s.as_str()).unwrap_or("");
                    let r_ln = right.get(i).map(|s| s.as_str()).unwrap_or("");
                    let l_pad = if l_ln.is_empty() { " ".repeat(lw) } else { l_ln.to_string() };
                    let r_pad = if r_ln.is_empty() { " ".repeat(rw) } else { r_ln.to_string() };
                    lines.push(format!("{} {}", l_pad, r_pad));
                }
            }
        }
        1 => {
            let lw = ((w * 58) / 100).max(34).min(w.saturating_sub(20));
            let rw = w - lw - 1;
            let left = panel_stream(st, lw, body_h, pal);
            let todo_h = (body_h / 3).clamp(6, 12);
            let ans_h = body_h.saturating_sub(todo_h).max(4);
            let mut tp = Panel::new("TODOS / LEDGER", rw, pal);
            if let Some(ref ag) = st.agent_status {
                if let Some(todos) = ag.get("todos").and_then(|v| v.as_arr()) {
                    for t in todos.iter().take(todo_h.saturating_sub(4).max(1)) {
                        let done = t.get("done").and_then(|b| b.as_bool()).unwrap_or(false);
                        let txt = t.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        tp.text(&format!("{} {}", if done { "[x]" } else { "[ ]" }, clean_inline(txt)), if done { "dim" } else { "fg" });
                    }
                    if todos.is_empty() {
                        tp.text("(todo 없음)", "mid");
                    }
                } else {
                    tp.text("(todo 없음)", "mid");
                }
                let sc = ag.get("scratch");
                let has_p = sc.and_then(|x| x.get("plan")).and_then(|v| v.as_str()).map(|s| !s.is_empty()).unwrap_or(false);
                let hn = sc.and_then(|x| x.get("hypotheses")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                let en = sc.and_then(|x| x.get("evidence")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                let vn = sc.and_then(|x| x.get("verifications")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                let rn = sc.and_then(|x| x.get("reflections")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                tp.kv("원장", &format!("plan={} hyp={} ev={} ver={} ref={}", if has_p { "O" } else { "X" }, hn, en, vn, rn), 6, "fg");
            } else {
                tp.text("(todo 없음)", "mid");
            }
            let mut ap = Panel::new("LATEST ANSWER / MEMORY", rw, pal);
            if !mem_res.is_empty() {
                ap.text("[Memory Search]", "cyan");
                for ml in mem_res.lines().take(5) {
                    ap.text(ml, "mid");
                }
            }
            let body_txt = if !last_err.is_empty() { last_err.as_str() } else if !last_ans.is_empty() { last_ans.as_str() } else { "(idle)" };
            for al in wrap_text(body_txt, ap.inner).into_iter().take(ans_h.saturating_sub(4).max(1)) {
                ap.text(&al, if !last_err.is_empty() { "err" } else { "fg" });
            }
            let mut right = tp.render(todo_h);
            right.extend(ap.render(ans_h));
            for i in 0..body_h {
                let l_ln = left.get(i).cloned().unwrap_or_else(|| " ".repeat(lw));
                let r_ln = right.get(i).cloned().unwrap_or_else(|| " ".repeat(rw));
                lines.push(format!("{} {}", l_ln, r_ln));
            }
        }
        2 => {
            let lw = ((w * 52) / 100).max(36).min(w.saturating_sub(24));
            let rw = w - lw - 1;
            let inf_h = body_h.saturating_sub(10).max(11);
            let rt_h = body_h.saturating_sub(inf_h).max(4);
            let mut ip = Panel::new("INFERENCE · MTP · KV GRAPHS", lw, pal);
            let tg_st = series_stats(&st.hist_tg, true);
            let pp_st = series_stats(&st.hist_pp, true);
            let gw = ip.inner.saturating_sub(5).max(8);
            let gh = (inf_h.saturating_sub(8) / 2 + 2).clamp(2, 5);
            let tg_max = (st.hist_tg.iter().rev().take(gw).copied().fold(0.0_f64, f64::max) * 1.15).max(20.0);
            let (g_tg, hi_tg) = area_graph(&st.hist_tg, gw, gh, Some(tg_max));
            let tg_lbl = st.tg_show.map(|v| format!("{:.1}", v)).or_else(|| st.tg_last.map(|v| format!("last {:.1}", v))).unwrap_or_else(|| "-".into());
            ip.text(
                &format!(
                    "Gen t/s  {} avg={} p50={} p95={} max={}",
                    tg_lbl,
                    tg_st.avg.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".into()),
                    tg_st.p50.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".into()),
                    tg_st.p95.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".into()),
                    tg_st.max.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".into()),
                ),
                "cyan",
            );
            for (i, gl) in g_tg.into_iter().enumerate() {
                let lb = if i == 0 { format!("{:4.0}", hi_tg) } else { "    ".to_string() };
                ip.add(format!("{} {}", pal.sty(&gl, &["cyan"]), pal.sty(&lb, &["dim"])), gw + 5);
            }
            let pp_meta = fit_width(&format!(" {}{}", st.pp_show.or(st.pp_last).map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".into()), pp_st.avg.map(|v| format!("/{:.0}", v)).unwrap_or_default()), 10);
            let sw = ip.inner.saturating_sub(13).max(8);
            let sw_pp = sw.saturating_sub(10).max(6);
            ip.add(format!("{}{}{}", pal.sty(&fit_width("Prefill t/s", 12), &["dim"]), pal.sty(&spark(&st.hist_pp, sw_pp, None), &["ok"]), pal.sty(&pp_meta, &["mid"])), 12 + sw_pp + 10);
            ip.add(format!("{}{}", pal.sty(&fit_width("MTP draft %", 12), &["dim"]), pal.sty(&spark(&st.hist_draft_acc, sw, Some(100.0)), &["pur"])), 12 + sw);
            ip.add(format!("{}{}", pal.sty(&fit_width("KV hit %", 12), &["dim"]), pal.sty(&spark(&st.hist_kv_hit, sw, Some(100.0)), &["cyan"])), 12 + sw);
            ip.add(format!("{}{}", pal.sty(&fit_width("Context %", 12), &["dim"]), pal.sty(&spark(&st.hist_ctx_pct, sw, Some(100.0)), &["warn"])), 12 + sw);

            let mut rp = Panel::new("RECENT LLM TASKS", lw, pal);
            if st.log.recent_tasks.is_empty() {
                rp.text("(no completed tasks in server log yet)", "mid");
            } else {
                rp.text(&format!("{:<8} {:<14} {:<14} {:<6} {}", "#Task", "PP tok@t/s", "TG tok@t/s", "MTP%", "Sec"), "dim");
                for t in st.log.recent_tasks.iter().rev().take(rt_h.saturating_sub(3).max(1)) {
                    let pp_s = format!("{}@{}", t.pp_tokens.map(|v| v.to_string()).unwrap_or_else(|| "-".into()), t.pp_tps.map(|v| format!("{:.0}", v)).unwrap_or_else(|| "-".into()));
                    let tg_s = format!("{}@{}", t.ev_tokens.map(|v| v.to_string()).unwrap_or_else(|| "-".into()), t.ev_tps.map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".into()));
                    let mp_s = t.draft_pct.map(|v| format!("{:.0}%", v)).unwrap_or_else(|| "-".into());
                    let sec_s = t.total_ms.map(|v| format!("{:.2}", v / 1000.0)).unwrap_or_else(|| "-".into());
                    rp.text(&format!("{:<8} {:<14} {:<14} {:<6} {}", t.task, pp_s, tg_s, mp_s, sec_s), "fg");
                }
            }

            let ex_h = (body_h / 3).clamp(7, 9);
            let tb_h = (body_h / 3).clamp(6, 9);
            let rl_h = body_h.saturating_sub(ex_h + tb_h).max(4);
            let stats = st.agent_status.as_ref().and_then(|a| a.get("stats"));
            let tc = stats.and_then(|s| s.get("tool_calls")).and_then(|v| v.as_usize()).unwrap_or(0);
            let ok1 = stats.and_then(|s| s.get("first_try_ok")).and_then(|v| v.as_usize()).unwrap_or(0);
            let ret = stats.and_then(|s| s.get("retry_ok")).and_then(|v| v.as_usize()).unwrap_or(0);
            let fail = stats.and_then(|s| s.get("failures")).and_then(|v| v.as_usize()).unwrap_or(0);
            let pt = stats.and_then(|s| s.get("prompt_tokens")).and_then(|v| v.as_usize()).unwrap_or(0) as u64;
            let ct = stats.and_then(|s| s.get("completion_tokens")).and_then(|v| v.as_usize()).unwrap_or(0) as u64;
            let mask_kb = stats.and_then(|s| s.get("mask_saved_chars")).and_then(|v| v.as_usize()).unwrap_or(0) / 1024;
            let mux_n = stats.and_then(|s| s.get("ssh_mux_calls")).and_then(|v| v.as_usize()).unwrap_or(0);
            let one_n = stats.and_then(|s| s.get("ssh_oneshot_calls")).and_then(|v| v.as_usize()).unwrap_or(0);
            let mux_pct = if mux_n + one_n > 0 { mux_n * 100 / (mux_n + one_n) } else { 0 };
            let bg_s = stats.and_then(|s| s.get("bg_started")).and_then(|v| v.as_usize()).unwrap_or(0);
            let bg_c = stats.and_then(|s| s.get("bg_completed")).and_then(|v| v.as_usize()).unwrap_or(0);
            let gate = stats.and_then(|s| s.get("gate_rejections")).and_then(|v| v.as_usize()).unwrap_or(0);
            let crit = stats.and_then(|s| s.get("critic_rounds")).and_then(|v| v.as_usize()).unwrap_or(0);
            let f1 = if tc > 0 { ok1 * 100 / tc } else { 0 };

            let mut ep = Panel::new("Execution & Tool Stats", rw, pal);
            ep.kv("Tools", &format!("{} (1st {}% · retry {} · err {})", tc, f1, ret, fail), 8, "fg");
            ep.kv("Tokens", &format!("in {} + out {} · mask {}KB", fmt_int(Some(pt)), fmt_int(Some(ct)), mask_kb), 8, "fg");
            ep.kv("Quality", &format!("gate {} · critic {} · bg {}/{}", gate, crit, bg_c, bg_s), 8, "fg");
            ep.kv("Infra", &format!("SSH mux {}% ({}/{}) · InProc {}", mux_pct, mux_n, one_n, if st.inprocess_agent { "ON" } else { "OFF" }), 8, "fg");

            let mut tp = Panel::new("PER-TOOL BREAKDOWN", rw, pal);
            let mut tb_rows: Vec<(String, usize, usize)> = Vec::new();
            if let Some(json::Val::Obj(tc_obj)) = stats.and_then(|s| s.get("tool_counts")) {
                for (k, v) in tc_obj {
                    let c = v.get("calls").and_then(|x| x.as_usize()).unwrap_or(0);
                    let e = v.get("err").and_then(|x| x.as_usize()).unwrap_or(0);
                    if c > 0 { tb_rows.push((k.clone(), c, e)); }
                }
            }
            tb_rows.sort_by(|a, b| b.1.cmp(&a.1));
            if tb_rows.is_empty() {
                tp.text("(no tool calls recorded yet)", "mid");
            } else {
                let mx = tb_rows[0].1.max(1) as f64;
                let bw_t = tp.inner.saturating_sub(26).max(6);
                for (nm, c, e) in tb_rows.into_iter().take(tb_h.saturating_sub(2).max(1)) {
                    let cnt = format!(" {:>3}({}e)", c, e);
                    let line = format!("{}{}{}", pal.sty(&fit_width(&nm, 14), &["fg"]), horiz_bar(c as f64, mx, bw_t, pal, if e > 0 { "warn" } else { "cyan" }), pal.sty(&cnt, &[if e > 0 { "err" } else { "mid" }]));
                    tp.add(line, 14 + bw_t + disp_width(&cnt));
                }
            }

            let ep_n = st.rl_policy.as_ref().and_then(|v| v.get("total_episodes")).and_then(|v| v.as_usize()).unwrap_or(0);
            let gen = st.evolved_rules.as_ref().and_then(|v| v.get("generation")).and_then(|v| v.as_usize()).unwrap_or(0);
            let mut lp = Panel::new(&format!("Internal RL & RSI (ep={} · gen={} · epi={})", ep_n, gen, st.episodic_count), rw, pal);
            if !st.episodic_rewards.is_empty() {
                let norm: VecDeque<f64> = st.episodic_rewards.iter().map(|&v| ((v + 1.0) * 50.0).clamp(0.0, 100.0)).collect();
                let sw_r = lp.inner.saturating_sub(20).max(6);
                let pr_s = format!(" pass {:3.0}%", st.episodic_pass_rate);
                lp.add(format!("{}{}{}", pal.sty(&fit_width("Reward", 8), &["dim"]), pal.sty(&spark(&norm, sw_r, Some(100.0)), &["ok"]), pal.sty(&pr_s, &["mid"])), 8 + sw_r + disp_width(&pr_s));
            }
            if !doc_txt.is_empty() {
                lp.text(&format!("[Doctor] {}", clean_inline(doc_txt.lines().next().unwrap_or(""))), "cyan");
            }
            lp.text(&format!("[Fine-Tuning Dataset] SFT={} DPO={}", st.sft_count, st.dpo_count), "ok");
            if let Some(arr) = st.benchmark.as_ref().and_then(|b| b.get("models")).and_then(|v| v.as_arr()) {
                for bm in arr.iter().take(3) {
                    let mk = bm.get("model_key").and_then(|v| v.as_str()).unwrap_or("-");
                    let r = bm.get("runs").and_then(|v| v.as_usize()).unwrap_or(0);
                    let ok = bm.get("completion_rate_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let tg = bm.get("tg_tps_p50").and_then(|v| v.as_f64()).map(|v| format!("{:.1}", v)).unwrap_or_else(|| "-".into());
                    lp.text(&format!("  {} r={} ok={:.0}% tg={}", fit_width(mk, 18), r, ok, tg), "fg");
                }
            }

            let mut left = ip.render(inf_h);
            left.extend(rp.render(rt_h));
            let mut right = ep.render(ex_h);
            right.extend(tp.render(tb_h));
            right.extend(lp.render(rl_h));
            for i in 0..body_h {
                let l_ln = left.get(i).cloned().unwrap_or_else(|| " ".repeat(lw));
                let r_ln = right.get(i).cloned().unwrap_or_else(|| " ".repeat(rw));
                lines.push(format!("{} {}", l_ln, r_ln));
            }
        }
        _ => {
            let cfg_lbl = st.cfg_file_path.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| "defaults".to_string());
            let mut sp = Panel::new(&format!("SETTINGS ({})", cfg_lbl), w, pal);
            let inner_h = body_h.saturating_sub(2).max(1);
            let start = st.sel_setting.saturating_sub(inner_h / 2).min(SETTINGS_SCHEMA.len().saturating_sub(inner_h));
            for i in 0..inner_h {
                let idx = start + i;
                if idx >= SETTINGS_SCHEMA.len() { break; }
                let spec = &SETTINGS_SCHEMA[idx];
                let val = setting_display(st, spec.path);
                let dirty = if st.pending_edits.contains_key(spec.path) { "*" } else { " " };
                let row_txt = format!("{} [{:<12}] {:<24} = {}", dirty, clip_width(spec.group, 12), spec.label, val);
                if idx == st.sel_setting {
                    sp.add(pal.sty(&fit_width(&row_txt, sp.inner), &["rev", "bold"]), sp.inner);
                } else {
                    sp.add(pal.sty(&fit_width(&row_txt, sp.inner), &[if dirty == "*" { "warn" } else { "fg" }]), sp.inner);
                }
            }
            lines.extend(sp.render(body_h));
        }
    }

    // 5. Footer
    let raw_foot = match st.input_mode {
        Some("prompt") => format!("TASK> {}_   (Enter=run, Esc=cancel)", st.input_buf),
        Some("setting") => format!("EDIT {}> {}_   (Enter=apply, Esc=cancel)", st.input_key, st.input_buf),
        Some("memory") => format!("MEMORY SEARCH> {}_   (Enter=search, Esc=cancel)", st.input_buf),
        _ => {
            let base = match st.tab {
                0 => format!("o:On/Off  n:Task  /:Mem  p:Pause  r:Reset  v:Theme  +/-:{:.1}s  Tab/1-4  q:Quit", st.interval_ms as f64 / 1000.0),
                1 => "o:On/Off  n:Task  /:Mem  c:Clear  m:Mode  t:Think  j/k:Scroll  v:Theme  Tab/1-4  q:Quit".to_string(),
                2 => "o:On/Off  d:Doctor  r:Refresh  0:ResetGraphs  p:Pause  v:Theme  Tab/1-4  q:Quit".to_string(),
                _ => "o:On/Off  j/k:Move  Enter/Space:Edit  s:Save  R:Reload  v:Theme  Tab/1-4  q:Quit".to_string(),
            };
            let n_msg = if !st.notice.is_empty() {
                st.notice.clone()
            } else {
                st.shared.lock().unwrap().notice.clone()
            };
            if !n_msg.is_empty() { format!("{} | {}", n_msg, base) } else { base }
        }
    };
    lines.push(pal.sty(&fit_width(&format!(" {}", raw_foot), w), &["dim"]));

    lines.truncate(h);
    if plain {
        lines.into_iter().map(|ln| strip_ansi(&ln)).collect::<Vec<_>>().join("\n")
    } else {
        format!("\x1b[H{}{}{}\x1b[K\x1b[J{}", pal.bg, pal.fg, lines.join("\x1b[K\r\n"), pal.rst)
    }
}

// ---------- Background Workers & Key Handler ----------
fn spawn_standalone_task(st: &TuiState, prompt: String) {
    let shared = Arc::clone(&st.shared);
    {
        let mut g = shared.lock().unwrap();
        if g.task_running {
            g.notice = "already running".to_string();
            return;
        }
        g.task_running = true;
        g.last_error.clear();
        g.notice = "running task…".to_string();
    }
    let cfg = st.cfg_val.clone();
    let cfg_dir = st.cfg_dir.clone();
    let think = st.think.clone();
    let mode = st.mode.clone();
    std::thread::spawn(move || {
        let mut eff_cfg = cfg;
        set_nested(&mut eff_cfg, "quality.mode", json::Val::Str(mode));
        let mut sess = AgentSession::new(eff_cfg, cfg_dir);
        let req = RunRequest {
            task: prompt,
            context: String::new(),
            header: String::new(),
            task_id: Some(format!("tui-{}", crate::agent_tools::unix_now_secs())),
            title: "tui-task".to_string(),
            think_override: Some(think),
            tier_override: None,
            adversarial_override: None,
        };
        let res = run_agent(&mut sess, &req);
        let mut g = shared.lock().unwrap();
        g.task_running = false;
        match res {
            Ok((ans, _)) => {
                g.last_answer = ans;
                g.notice = "task completed".to_string();
            }
            Err(e) => {
                g.last_error = redact_secrets(&e);
                g.notice = "task failed".to_string();
            }
        }
    });
}

fn spawn_doctor(st: &TuiState) {
    let shared = Arc::clone(&st.shared);
    let api_base = st.api_base.clone();
    let api_key = resolve_api_key(&st.cfg_val, &st.cfg_dir);
    let provider = st.cfg_val.get("backend").and_then(|b| b.get("provider")).and_then(|v| v.as_str()).unwrap_or("ferrum").to_string();
    std::thread::spawn(move || {
        let pr = probe_backend(&api_base, &api_key, &provider);
        let msg = format!("healthy={} provider={} model={} n_ctx={} slots={}", pr.healthy, pr.provider, pr.model, pr.n_ctx, pr.total_slots);
        let mut g = shared.lock().unwrap();
        g.doctor_text = msg.clone();
        g.notice = "doctor done".to_string();
    });
}

fn spawn_server_toggle(st: &TuiState) {
    let shared = Arc::clone(&st.shared);
    let online = st.online;
    let start_cmd = st.cfg_val.get("backend").and_then(|b| b.get("start_cmd")).and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let stop_cmd = st.cfg_val.get("backend").and_then(|b| b.get("stop_cmd")).and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    {
        let mut g = shared.lock().unwrap();
        if !g.srv_action.is_empty() {
            g.notice = format!("already {}", g.srv_action);
            return;
        }
        g.srv_action = if online { "stopping".to_string() } else { "starting".to_string() };
        g.srv_started = Some(Instant::now());
        g.notice = g.srv_action.clone();
    }
    std::thread::spawn(move || {
        let cmd_str = if online { stop_cmd } else { start_cmd };
        let msg = if cmd_str.is_empty() {
            if online { "backend.stop_cmd not set".to_string() } else { "backend.start_cmd not set".to_string() }
        } else {
            #[cfg(windows)]
            let mut c = {
                let mut x = headless_command("cmd.exe");
                x.args(["/d", "/s", "/c", &cmd_str]);
                x
            };
            #[cfg(not(windows))]
            let mut c = {
                let mut x = headless_command("sh");
                x.args(["-c", &cmd_str]);
                x
            };
            match c.status() {
                Ok(es) if es.success() => if online { "server stop issued".to_string() } else { "server start issued".to_string() },
                Ok(es) => format!("server cmd exit {}", es.code().unwrap_or(-1)),
                Err(e) => format!("server cmd err: {}", e),
            }
        };
        let mut g = shared.lock().unwrap();
        g.srv_action.clear();
        g.srv_started = None;
        g.notice = msg;
    });
}

pub fn handle_tui_key(st: &mut TuiState, key: ConsoleKey) -> bool {
    if let Some(mode) = st.input_mode {
        match key {
            ConsoleKey::Esc => {
                st.input_mode = None;
                st.input_buf.clear();
                st.notice = "cancelled".to_string();
            }
            ConsoleKey::Enter => {
                let val = st.input_buf.trim().to_string();
                let target = st.input_key.clone();
                st.input_mode = None;
                st.input_buf.clear();
                if mode == "prompt" && !val.is_empty() {
                    spawn_standalone_task(st, val);
                    st.scroll = 0;
                } else if mode == "memory" && !val.is_empty() {
                    let sess = AgentSession::new(st.cfg_val.clone(), st.cfg_dir.clone());
                    let out = sess.execute_memory_search_readonly(&val);
                    st.shared.lock().unwrap().memory_result = out;
                    st.tab = 1;
                    st.notice = format!("memory: {}", clip_width(&val, 24));
                } else if mode == "setting" && !target.is_empty() {
                    st.pending_edits.insert(target.clone(), val.clone());
                    st.notice = format!("staged {}={} (press 's' to save)", target, val);
                }
            }
            ConsoleKey::Backspace => {
                st.input_buf.pop();
            }
            ConsoleKey::Char(c) => st.input_buf.push(c),
            ConsoleKey::CtrlC => return false,
            _ => {}
        }
        return true;
    }

    match key {
        ConsoleKey::CtrlC | ConsoleKey::Char('q') => return false,
        ConsoleKey::Tab => { st.tab = (st.tab + 1) % 4; return true; }
        ConsoleKey::Char('1') => { st.tab = 0; return true; }
        ConsoleKey::Char('2') => { st.tab = 1; return true; }
        ConsoleKey::Char('3') => { st.tab = 2; return true; }
        ConsoleKey::Char('4') => { st.tab = 3; return true; }
        ConsoleKey::Char('v') => {
            st.theme = if st.theme == "color" { "mono".to_string() } else { "color".to_string() };
            st.notice = format!("theme={}", st.theme);
            return true;
        }
        ConsoleKey::Char('p') => {
            st.paused = !st.paused;
            st.notice = if st.paused { "paused".to_string() } else { "resumed".to_string() };
            return true;
        }
        ConsoleKey::Char('o') | ConsoleKey::Char('O') => {
            spawn_server_toggle(st);
            return true;
        }
        ConsoleKey::Char('+') | ConsoleKey::Char('=') => {
            st.interval_ms = ((st.interval_ms as f64 / 1.5) as u64).max(200);
            st.notice = format!("interval={:.1}s", st.interval_ms as f64 / 1000.0);
            return true;
        }
        ConsoleKey::Char('-') | ConsoleKey::Char('_') => {
            st.interval_ms = ((st.interval_ms as f64 * 1.5) as u64).min(10_000);
            st.notice = format!("interval={:.1}s", st.interval_ms as f64 / 1000.0);
            return true;
        }
        _ => {}
    }

    match st.tab {
        0 | 1 => match key {
            ConsoleKey::Char('n') | ConsoleKey::Enter => { st.input_mode = Some("prompt"); st.input_buf.clear(); }
            ConsoleKey::Char('/') => { st.input_mode = Some("memory"); st.input_buf.clear(); }
            ConsoleKey::Char('c') => {
                let mut g = st.shared.lock().unwrap();
                g.last_answer.clear();
                g.last_error.clear();
                g.memory_result.clear();
                st.notice = "cleared".to_string();
            }
            ConsoleKey::Char('r') | ConsoleKey::Char('0') if st.tab == 0 => {
                reset_graphs(st);
                st.notice = "graphs reset".to_string();
            }
            ConsoleKey::Char('m') => {
                let order = ["strict", "standard", "fast"];
                let idx = order.iter().position(|&x| x == st.mode).unwrap_or(0);
                st.mode = order[(idx + 1) % order.len()].to_string();
                st.notice = format!("mode={}", st.mode);
            }
            ConsoleKey::Char('t') => {
                let order = ["auto", "high", "med", "low", "off", "xhigh"];
                let idx = order.iter().position(|&x| x == st.think).unwrap_or(0);
                st.think = order[(idx + 1) % order.len()].to_string();
                st.notice = format!("think={}", st.think);
            }
            ConsoleKey::Up | ConsoleKey::Char('k') => st.scroll = (st.scroll + 2).min(240),
            ConsoleKey::Down | ConsoleKey::Char('j') => st.scroll = st.scroll.saturating_sub(2),
            ConsoleKey::PageUp => st.scroll = (st.scroll + 10).min(240),
            ConsoleKey::PageDown => st.scroll = st.scroll.saturating_sub(10),
            _ => {}
        },
        2 => match key {
            ConsoleKey::Char('0') => { reset_graphs(st); st.notice = "graphs reset".to_string(); }
            ConsoleKey::Char('d') => spawn_doctor(st),
            ConsoleKey::Char('r') => { st.props_at = None; st.notice = "refreshed".to_string(); }
            _ => {}
        },
        _ => match key {
            ConsoleKey::Up | ConsoleKey::Char('k') => st.sel_setting = st.sel_setting.saturating_sub(1),
            ConsoleKey::Down | ConsoleKey::Char('j') => st.sel_setting = (st.sel_setting + 1).min(SETTINGS_SCHEMA.len() - 1),
            ConsoleKey::Enter | ConsoleKey::Char(' ') => {
                let spec = &SETTINGS_SCHEMA[st.sel_setting];
                let cur = setting_display(st, spec.path);
                match spec.kind {
                    SettingKind::Bool => {
                        let next = !(cur == "true" || cur == "1");
                        st.pending_edits.insert(spec.path.to_string(), next.to_string());
                        st.notice = format!("staged {}={} (press 's' to save)", spec.path, next);
                    }
                    SettingKind::Enum(opts) => {
                        let idx = opts.iter().position(|&o| o == cur.to_ascii_lowercase()).map(|i| (i + 1) % opts.len()).unwrap_or(0);
                        st.pending_edits.insert(spec.path.to_string(), opts[idx].to_string());
                        st.notice = format!("staged {}={} (press 's' to save)", spec.path, opts[idx]);
                    }
                    _ => {
                        st.input_mode = Some("setting");
                        st.input_key = spec.path.to_string();
                        st.input_buf = cur;
                    }
                }
            }
            ConsoleKey::Char('s') => match save_pending_settings(st) {
                Ok(0) => st.notice = "no pending edits".to_string(),
                Ok(n) => st.notice = format!("saved {} field(s)", n),
                Err(e) => st.notice = format!("err: {}", e),
            },
            ConsoleKey::Char('R') => {
                if let Some(ref p) = st.cfg_file_path.clone() {
                    if let Some(v) = read_json_file(p) {
                        st.cfg_val = v;
                    }
                }
                st.pending_edits.clear();
                st.notice = "reloaded".to_string();
            }
            _ => {}
        },
    }
    true
}

fn reset_graphs(st: &mut TuiState) {
    st.hist_tg.clear();
    st.hist_pp.clear();
    st.hist_ctx_pct.clear();
    st.hist_kv_hit.clear();
    st.hist_draft_acc.clear();
    st.hist_gpu.clear();
    st.hist_vram.clear();
    st.hist_cpu.clear();
    st.hist_ram.clear();
    st.hist_agent_ctx.clear();
    st.tg_max = 0.0;
    st.pp_max = 0.0;
    st.tg_last = None;
    st.pp_last = None;
    st.pp_show = None;
    st.seen_slot_pp_tasks.clear();
    st.log.reset_session();
    st.started_at = Instant::now();
}

// Helper extension on AgentSession for read-only memory search without mutating agent state
impl AgentSession {
    fn execute_memory_search_readonly(&self, query: &str) -> String {
        let mut args = BTreeMap::new();
        args.insert("query".to_string(), json::Val::Str(query.to_string()));
        let mut copy = Self::new(self.cfg.clone(), self.cfg_dir.clone());
        copy.quiet_io = true;
        copy.is_subagent = true;
        copy.execute_tool("memory_search", args, 1)
    }
}

pub fn print_tui_help() {
    println!(
        "ferrum tui v{} — zero-dependency pure-Rust 4-tab 8-panel FERRUM · STUDIO dashboard\n\
         \n\
         Usage:\n\
           ferrum tui [options]\n\
         \n\
         Options:\n\
           -c, --config PATH     Load config from ferrum-harness.json\n\
           --api-base URL        Inference server URL (default: http://127.0.0.1:8080/v1)\n\
           --status-file PATH    Agent harness status.json path\n\
           --live-file PATH      Agent harness live-output.txt path\n\
           --log PATH            Ferrum server.err.log path\n\
           --pid-file PATH       Write PID file while running and clean up on exit\n\
           --tab N               Initial tab 1..4 (default: 1)\n\
           --interval MS         Refresh interval in milliseconds (default: 1000)\n\
           --width N             Width override for --once\n\
           --height N            Height override for --once\n\
           --frames N            Render N frames and exit (default: 0 = run until q/Ctrl+C)\n\
           --once                Render a single plain-text dashboard frame and exit 0\n\
           --web                 Print built-in Ferrum Studio web UI URL",
        FERRUM_VERSION
    );
}

fn find_config_file(explicit: Option<&str>, cfg_dir: &Path) -> Option<PathBuf> {
    if let Some(s) = explicit.filter(|x| !x.trim().is_empty()) {
        let p = expand_tilde(s);
        if p.exists() { return Some(p); }
        return Some(p);
    }
    for nm in ["ferrum-harness.json", "qwen-harness.json", "config.json"] {
        let p = cfg_dir.join(nm);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn run_cli_tui(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_tui_help();
        return 0;
    }
    let mut cfg_path: Option<String> = None;
    let mut api_base_ovr: Option<String> = None;
    let mut status_ovr: Option<String> = None;
    let mut live_ovr: Option<String> = None;
    let mut log_ovr: Option<String> = None;
    let mut pid_file: Option<PathBuf> = None;
    let mut init_tab = 0usize;
    let mut interval_ovr: Option<u64> = None;
    let mut width_ovr = 0usize;
    let mut height_ovr = 0usize;
    let mut once = false;
    let mut frames = 0usize;
    let mut web_only = false;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize| -> String {
            if *idx + 1 < args.len() {
                *idx += 1;
                args[*idx].clone()
            } else {
                String::new()
            }
        };
        match a {
            "-c" | "--config" => cfg_path = Some(next(&mut i)),
            "--api-base" => api_base_ovr = Some(next(&mut i)),
            "--status-file" => status_ovr = Some(next(&mut i)),
            "--live-file" => live_ovr = Some(next(&mut i)),
            "--log" => log_ovr = Some(next(&mut i)),
            "--pid-file" => pid_file = Some(expand_tilde(&next(&mut i))),
            "--tab" => init_tab = next(&mut i).parse::<usize>().unwrap_or(1).saturating_sub(1).min(3),
            "--interval" => interval_ovr = next(&mut i).parse::<u64>().ok().map(|v| v.max(200)),
            "--width" => width_ovr = next(&mut i).parse().unwrap_or(0),
            "--height" => height_ovr = next(&mut i).parse().unwrap_or(0),
            "--frames" => frames = next(&mut i).parse().unwrap_or(0),
            "--once" => once = true,
            "--web" => web_only = true,
            _ => {}
        }
        i += 1;
    }

    let (cfg, cfg_dir) = load_agent_config(cfg_path.as_deref(), None);
    let api_base = api_base_ovr
        .or_else(|| {
            cfg.get("backend")
                .and_then(|b| b.get("api_base"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        })
        .or_else(|| cfg.get("api_base").and_then(|v| v.as_str()).map(|s| s.to_string()))
        .unwrap_or_else(|| "http://127.0.0.1:8080/v1".to_string());
    let api_key = resolve_api_key(&cfg, &cfg_dir);

    if web_only {
        println!("{}/ui", strip_v1(&api_base));
        return 0;
    }

    let (sd, status_path, live_path, metrics_dir) =
        resolve_tui_paths(&cfg, &cfg_dir, status_ovr.as_deref(), live_ovr.as_deref());
    let log_path = discover_log_path(&cfg, &cfg_dir, log_ovr.as_deref());
    let vram_gb = std::env::var("FERRUM_VRAM_GB")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| cfg.get("dashboard").and_then(|d| d.get("vram_gb")).and_then(|v| v.as_f64()))
        .unwrap_or(16.0)
        .max(1.0);
    let interval_ms = interval_ovr
        .or_else(|| cfg.get("dashboard").and_then(|d| d.get("interval_s")).and_then(|v| v.as_f64()).map(|f| (f.clamp(0.2, 10.0) * 1000.0) as u64))
        .unwrap_or(1000);
    let theme_cfg = cfg
        .get("dashboard")
        .and_then(|d| d.get("theme"))
        .and_then(|v| v.as_str())
        .filter(|&t| t == "color" || t == "mono")
        .unwrap_or("color")
        .to_string();

    let mut sensor_paths = Vec::new();
    if let Some(sp) = cfg.get("dashboard").and_then(|d| d.get("sensors_file")).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        sensor_paths.push(expand_tilde(sp));
    }
    if let Ok(sp) = std::env::var("FERRUM_SENSORS_FILE") {
        if !sp.trim().is_empty() { sensor_paths.push(expand_tilde(&sp)); }
    }
    if let Some(par) = live_path.parent() {
        sensor_paths.push(par.join("sensors.json"));
    }
    sensor_paths.push(cfg_dir.join("sensors.json"));

    let mut st = TuiState {
        tab: init_tab,
        theme: theme_cfg,
        think: cfg.get("think").and_then(|v| v.as_str()).unwrap_or("auto").to_string(),
        mode: cfg.get("quality").and_then(|q| q.get("mode")).and_then(|v| v.as_str()).unwrap_or("strict").to_string(),
        interval_ms,
        vram_total_cfg: vram_gb * GIB,
        log: FerrumLogTail::new(log_path),
        cfg_file_path: find_config_file(cfg_path.as_deref(), &cfg_dir),
        cfg_val: cfg,
        cfg_dir,
        status_path: status_path.clone(),
        live_path: live_path.clone(),
        sensor_paths,
        ..Default::default()
    };

    let mut sys_col = SysCollector::default();
    if once {
        st.sys = sys_col.sample();
        poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
        std::thread::sleep(Duration::from_millis(650));
        st.sys = sys_col.sample();
        poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
        poll_analytics(&mut st, &sd, &metrics_dir);
        let (tc, tr) = terminal_size();
        let fw = if width_ovr > 0 { width_ovr } else { tc.clamp(100, 160) };
        let fh = if height_ovr > 0 { height_ovr } else { tr.clamp(34, 48) };
        println!("{}", render_tui_frame(&st, fw, fh, true));
        return 0;
    }

    if let Some(ref pf) = pid_file {
        if let Some(parent) = pf.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(pf, format!("{}\n", std::process::id()));
    }

    enable_console_vt();
    let _raw_guard = TtyRawGuard::enter();
    let max_frames = if frames > 0 { frames } else { usize::MAX };
    let mut rendered = 0usize;
    let mut next_poll = Instant::now();
    let mut dirty = true;
    let _ = write!(io::stdout(), "\x1b[?1049h\x1b[?25l");
    let _ = io::stdout().flush();

    loop {
        if Instant::now() >= next_poll {
            if !st.paused {
                st.sys = sys_col.sample();
                poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
                poll_analytics(&mut st, &sd, &metrics_dir);
            }
            next_poll = Instant::now() + Duration::from_millis(st.interval_ms.max(200));
            dirty = true;
        }
        if dirty {
            let (cols, rows) = terminal_size();
            let frame = render_tui_frame(&st, cols, rows, false);
            let _ = write!(io::stdout(), "{}", frame);
            let _ = io::stdout().flush();
            dirty = false;
            rendered += 1;
            if rendered >= max_frames {
                break;
            }
        }
        if let Some(key) = poll_console_key(60) {
            if !handle_tui_key(&mut st, key) {
                break;
            }
            dirty = true;
            if matches!(key, ConsoleKey::Char('r') | ConsoleKey::Char('0') | ConsoleKey::Char('p')) {
                next_poll = Instant::now();
            }
        }
    }

    let _ = write!(io::stdout(), "\x1b[0m\x1b[?25h\x1b[?1049l");
    let _ = io::stdout().flush();
    if let Some(ref pf) = pid_file {
        let _ = fs::remove_file(pf);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::{BackendChoice, HybridEngine};
    use crate::model::{tests::build_mini_llama_gguf, LoadOptions, Model};
    use crate::server::{spawn_ephemeral_server, ServerState};
    use std::sync::Arc;

    #[test]
    fn tui_once_renders_backend_and_agent_panels() {
        let tmp = std::env::temp_dir().join(format!("ferrum_tui_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let gguf = tmp.join("mini.gguf");
        fs::write(&gguf, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&gguf, eng, opts, Some("tui-mini".to_string())).unwrap());
        let srv = spawn_ephemeral_server(Arc::new(ServerState::new(model, None))).unwrap();

        let status_p = tmp.join("custom-status.json");
        let live_p = tmp.join("custom-live.txt");
        let log_p = tmp.join("server.err.log");
        let cfg_p = tmp.join("ferrum-harness.json");
        fs::write(
            &status_p,
            r#"{"state":"running","phase":"thinking","task_id":"21254","title":"PL2 task muse>qwen prio=1\nref:demo-verify#92 한글 테스트","step":4,"max_steps":32,"think_mode":"auto","think_level":"med","context_tokens":1200,"n_ctx":65536,"bg_running":1,"todos":[{"text":"첫번째 검증 완료","done":true},{"text":"한글 todo 항목 점검","done":false}],"scratch":{"plan":"격리 클론 검증 계획","hypotheses":["h1"],"evidence":["e1"],"verifications":["v1"],"reflections":["r1"]},"stats":{"tool_calls":5,"first_try_ok":4,"failures":1,"ssh_mux_calls":9,"ssh_oneshot_calls":1,"bg_started":2,"bg_completed":1,"tool_counts":{"remote_exec":{"calls":3,"err":0},"remote_read":{"calls":2,"err":1}}}}"#,
        )
        .unwrap();
        fs::write(
            &live_p,
            "@@think step 4\n한글 추론 로그 확인\n둘째 줄\n셋째 줄\n넷째 줄\n다섯째 줄\n@@cmd remote_exec\ncargo test --release\n@@result ok\n39 passed; 0 failed\n",
        )
        .unwrap();
        // Out-of-order release before print_timing + draft acceptance after release
        fs::write(
            &log_p,
            "slot print_timing: id 0 | task 7 | prompt eval time = 500.00 ms / 200 tokens (400.00 tokens per second)\n\
             slot print_timing: id 0 | task 7 | eval time = 1000.00 ms / 72 tokens (72.00 tokens per second)\n\
             slot print_timing: id 0 | task 7 | total time = 1500.00 ms / 272 tokens\n\
             slot print_timing: id 0 | task 7 | draft acceptance = 0.650 (  39 accepted /   60 generated), mean len = 2.30\n\
             slot release: id 0 | task 7 | stop processing: n_tokens = 1272, truncated = 0\n\
             slot release: id 0 | task 8 | stop processing: n_tokens = 1400, truncated = 0\n\
             slot print_timing: id 0 | task 8 | prompt eval time = 250.00 ms / 100 tokens (400.00 tokens per second)\n\
             slot print_timing: id 0 | task 8 | eval time = 1000.00 ms / 80 tokens (80.00 tokens per second)\n\
             slot print_timing: id 0 | task 8 | total time = 1250.00 ms / 180 tokens\n",
        )
        .unwrap();
        let cfg = json::parse(&format!(
            r#"{{"write_root":"{}","status_file":"{}","live_file":"{}","think":"high","dashboard":{{"log_file":"{}"}}}}"#,
            tmp.to_string_lossy().replace('\\', "/"),
            status_p.to_string_lossy().replace('\\', "/"),
            live_p.to_string_lossy().replace('\\', "/"),
            log_p.to_string_lossy().replace('\\', "/"),
        ))
        .unwrap();
        fs::write(&cfg_p, cfg.to_json()).unwrap();

        let (_, rs, rl, _) = resolve_tui_paths(&cfg, &tmp, None, None);
        assert_eq!(rs, status_p);
        assert_eq!(rl, live_p);

        let mut st = TuiState {
            log: FerrumLogTail::new(Some(log_p.clone())),
            cfg_file_path: Some(cfg_p.clone()),
            cfg_val: cfg,
            cfg_dir: tmp.clone(),
            ..Default::default()
        };
        st.sys.cpu_total = Some(34.0);
        st.sys.cores = vec![20.0, 50.0, 35.0, 80.0];
        st.sys.ram_total = Some(32.0 * GIB);
        st.sys.ram_avail = Some(16.0 * GIB);
        st.sys.gpu_util = Some(88.0);
        st.sys.ferrum_pid = Some(1234);
        st.sys.ferrum_ws = Some(10.0 * GIB);
        poll_once(&mut st, &format!("http://127.0.0.1:{}/v1", srv.port), "", &status_p, &live_p);

        // Out-of-order task #8 must pair cleanly after task #7
        assert_eq!(st.log.recent_tasks.len(), 2);
        assert_eq!(st.log.recent_tasks[1].task, 8);
        assert_eq!(st.log.recent_tasks[1].ev_tps, Some(80.0));

        // Verify ALL 4 tabs at 124x36 have exact CJK-safe display column width = 124 on EVERY line!
        for t in 0..4 {
            st.tab = t;
            let plain_f = render_tui_frame(&st, 124, 36, true);
            for (li, ln) in plain_f.lines().enumerate() {
                assert_eq!(disp_width(ln), 124, "tab={} line={} width={} text={:?}", t, li, disp_width(ln), ln);
            }
            let color_f = render_tui_frame(&st, 124, 36, false);
            for (li, ln) in strip_ansi(&color_f).replace("\x1b[H", "").lines().enumerate() {
                let clean = ln.trim_end_matches('\r');
                assert_eq!(disp_width(clean), 124, "color tab={} line={} width={} text={:?}", t, li, disp_width(clean), clean);
            }
        }

        // Check expected FERRUM · STUDIO content across tabs
        st.tab = 0;
        let f0 = render_tui_frame(&st, 124, 36, true);
        assert!(f0.contains("FERRUM · STUDIO"), "got:\n{}", f0);
        assert!(f0.contains("THROUGHPUT"), "got:\n{}", f0);
        assert!(f0.contains("SLOT / KV CACHE"), "got:\n{}", f0);
        assert!(f0.contains("LAST LLM / MTP"), "got:\n{}", f0);
        assert!(f0.contains("GPU / VRAM"), "got:\n{}", f0);
        assert!(f0.contains("CPU / CORES / RAM / IO"), "got:\n{}", f0);
        assert!(f0.contains("[BG:1]"), "got:\n{}", f0);
        assert!(f0.contains("last 80.0"), "got:\n{}", f0);
        st.scroll = 4;
        let f0_scroll = render_tui_frame(&st, 124, 36, true);
        st.scroll = 0;
        assert!(f0_scroll.contains("… 2줄 접음"), "expected folded stream block when scrolled, got:\n{}", f0_scroll);

        st.tab = 1;
        assert!(render_tui_frame(&st, 124, 36, true).contains("TODOS / LEDGER"));
        st.tab = 2;
        let f2 = render_tui_frame(&st, 124, 36, true);
        assert!(f2.contains("PER-TOOL BREAKDOWN") && f2.contains("RECENT LLM TASKS"));
        st.tab = 3;
        assert!(render_tui_frame(&st, 124, 36, true).contains("SETTINGS"));

        // Interactive key navigation & atomic settings save
        assert!(handle_tui_key(&mut st, ConsoleKey::Char('v')));
        assert_eq!(st.theme, "mono");
        assert!(handle_tui_key(&mut st, ConsoleKey::Char('v')));
        assert_eq!(st.theme, "color");
        assert!(handle_tui_key(&mut st, ConsoleKey::Char('4')));
        assert_eq!(st.tab, 3);
        for _ in 0..5 {
            handle_tui_key(&mut st, ConsoleKey::Down);
        }
        assert_eq!(SETTINGS_SCHEMA[st.sel_setting].path, "think");
        handle_tui_key(&mut st, ConsoleKey::Enter);
        assert!(st.pending_edits.contains_key("think"));
        handle_tui_key(&mut st, ConsoleKey::Char('s'));
        assert!(st.pending_edits.is_empty());
        let saved = read_json_file(&cfg_p).unwrap();
        assert_eq!(saved.get("think").and_then(|v| v.as_str()), Some("xhigh"));
        assert!(handle_tui_key(&mut st, ConsoleKey::Char('1')));
        assert!(handle_tui_key(&mut st, ConsoleKey::Char('/')));
        assert_eq!(st.input_mode, Some("memory"));
        assert!(handle_tui_key(&mut st, ConsoleKey::Esc));
        assert_eq!(st.input_mode, None);
        assert!(!handle_tui_key(&mut st, ConsoleKey::Char('q')));

        let _ = fs::remove_dir_all(&tmp);
    }
}
