//! Built-in zero-dependency pure-Rust 4-tab TUI & live monitoring dashboard (`ferrum tui` / `ferrum dash`).
//!
//! Polls `ferrum serve` (`/props`, `/slots`), OS hardware metrics (`GlobalMemoryStatusEx` /
//! `GetSystemTimes` / `/proc`), and the local agent harness (`status_file`, `live_file`,
//! `model_comparison.json`, `rl_policy.json`, `episodic_memory.json`, `evolved_rules.json`)
//! — zero Python and zero external terminal crate required (< 5 MB RSS).

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::agent::{load_agent_config, resolve_api_key};
use crate::agent_tools::{expand_tilde, http_request, truncate_chars};
use crate::chat::json;
use crate::os::{enable_console_vt, poll_console_key, ConsoleKey, CpuTracker, HostMetrics};
use crate::FERRUM_VERSION;

const SPARK_CHARS: &[char] = &['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

#[derive(Clone, Debug, Default)]
pub struct TuiState {
    pub api_base: String,
    pub healthy: bool,
    pub inprocess_agent: bool,
    pub model_alias: String,
    pub backend: String,
    pub gpu_mb: u64,
    pub cpu_mb: u64,
    pub slots: Vec<json::Val>,
    pub agent_status: Option<json::Val>,
    pub live_tail: Vec<String>,
    pub pp_hist: VecDeque<f64>,
    pub tg_hist: VecDeque<f64>,
    pub host: HostMetrics,
    pub tab: usize,
    pub scroll: usize,
    pub color: bool,
    pub benchmark: Option<json::Val>,
    pub rl_policy: Option<json::Val>,
    pub episodic_count: usize,
    pub evolved_rules: Option<json::Val>,
    pub sft_count: usize,
    pub status_path: PathBuf,
    pub live_path: PathBuf,
    pub cfg_summary: Vec<(String, String)>,
}

fn bar(used: u64, total: u64, width: usize) -> String {
    let pct = if total > 0 {
        (used as f64 / total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (pct * width as f64).round() as usize;
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        s.push(if i < filled { '█' } else { '░' });
    }
    s
}

fn sparkline(vals: &VecDeque<f64>, width: usize) -> String {
    if vals.is_empty() {
        return "▁".repeat(width.min(12));
    }
    let slice_start = vals.len().saturating_sub(width);
    let max_v = vals
        .iter()
        .skip(slice_start)
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1e-6);
    let mut out = String::new();
    for v in vals.iter().skip(slice_start) {
        let idx = ((*v / max_v).clamp(0.0, 1.0) * (SPARK_CHARS.len() - 1) as f64).round() as usize;
        out.push(SPARK_CHARS[idx]);
    }
    out
}

fn render_tabs_bar(active: usize, color: bool) -> String {
    let labels = ["[1] Live Dash", "[2] Workspace", "[3] Stats/RL", "[4] Config"];
    let mut parts = Vec::with_capacity(labels.len());
    for (i, lbl) in labels.iter().enumerate() {
        if i == active {
            if color {
                parts.push(format!("\x1b[7m {} \x1b[0m", lbl));
            } else {
                parts.push(format!(">{}<", lbl));
            }
        } else {
            parts.push(format!(" {} ", lbl));
        }
    }
    format!("│ {:<74} │", truncate_chars(&parts.join(" "), 74))
}

pub fn render_dashboard_frame(st: &TuiState) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push("┌────────────────────────────────────────────────────────────────────────────┐".to_string());
    let health_badge = if st.healthy { "ONLINE" } else { "OFFLINE" };
    lines.push(format!(
        "│ FERRUM v{} UNIFIED DASHBOARD   [{}]   {} │",
        FERRUM_VERSION,
        health_badge,
        truncate_chars(&st.api_base, 32)
    ));
    lines.push(render_tabs_bar(st.tab, st.color));
    lines.push("├────────────────────────────────────────────────────────────────────────────┤".to_string());

    match st.tab {
        1 => {
            // Tab 2: Workspace, Full Todos, Structured Ledger & Scrollable Live Stream
            if let Some(ref ag) = st.agent_status {
                let todos = ag.get("todos").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
                lines.push(format!("│ TODOS ({}) {:<64} │", todos.len(), ""));
                if todos.is_empty() {
                    lines.push("│   (no todos recorded)                                                      │".to_string());
                } else {
                    for t in todos.iter().take(6) {
                        let done = t.get("done").and_then(|v| v.as_bool()).unwrap_or(false);
                        let txt = t.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        lines.push(format!(
                            "│   [{}] {:<68} │",
                            if done { "x" } else { " " },
                            truncate_chars(txt, 68)
                        ));
                    }
                }
                if let Some(sc) = ag.get("scratch") {
                    let plan = sc.get("plan").and_then(|v| v.as_str()).unwrap_or("-");
                    lines.push("├────────────────────────── LEDGER ──────────────────────────────────────────┤".to_string());
                    lines.push(format!("│ Plan: {:<68} │", truncate_chars(plan, 68)));
                    for (lbl, key) in [("Hyp", "hypotheses"), ("Ev", "evidence"), ("Ver", "verifications"), ("Ref", "reflections")] {
                        let n = sc.get(key).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                        let last = sc
                            .get(key)
                            .and_then(|v| v.as_arr())
                            .and_then(|a| a.last())
                            .and_then(|x| x.as_str())
                            .unwrap_or("-");
                        lines.push(format!("│ {:<3} ({:>2}): {:<64} │", lbl, n, truncate_chars(last, 64)));
                    }
                }
            } else {
                lines.push("│ (no active agent ledger)                                                   │".to_string());
            }
            lines.push("├────────────────────────── LIVE STREAM (j/k) ───────────────────────────────┤".to_string());
            if st.live_tail.is_empty() {
                lines.push("│ (no live-output.txt entries)                                               │".to_string());
            } else {
                let end = st.live_tail.len().saturating_sub(st.scroll);
                let start = end.saturating_sub(10);
                for ln in &st.live_tail[start..end] {
                    lines.push(format!("│ {:<74} │", truncate_chars(ln, 74)));
                }
            }
        }
        2 => {
            // Tab 3: Cross-Model Benchmark, RL/UCB1, MemRL & RSI Rules
            lines.push("│ CROSS-MODEL BENCHMARKS                                                     │".to_string());
            if let Some(ref bm) = st.benchmark {
                let runs = bm.get("agent_runs_count").and_then(|v| v.as_usize()).unwrap_or(0);
                let calls = bm.get("llm_calls_count").and_then(|v| v.as_usize()).unwrap_or(0);
                lines.push(format!("│ Totals: runs={:<6} llm_calls={:<44} │", runs, calls));
                if let Some(arr) = bm.get("models").and_then(|v| v.as_arr()) {
                    for m in arr.iter().take(5) {
                        let mk = m.get("model_key").and_then(|v| v.as_str()).unwrap_or("-");
                        let pass = m.get("completion_rate_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let p50 = m.get("tg_tps_p50").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let rew = m.get("avg_reward").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        lines.push(format!(
                            "│   {:<34} pass={:>5.1}% tg={:>5.1} rw={:>5.2} │",
                            truncate_chars(mk, 34),
                            pass,
                            p50,
                            rew
                        ));
                    }
                }
            } else {
                lines.push("│   (no model_comparison.json yet)                                           │".to_string());
            }
            lines.push("├────────────────────────── INTERNAL RL / RSI / DATASET ─────────────────────┤".to_string());
            let ep = st
                .rl_policy
                .as_ref()
                .and_then(|v| v.get("total_episodes"))
                .and_then(|v| v.as_usize())
                .unwrap_or(0);
            let rsi_gen = st
                .evolved_rules
                .as_ref()
                .and_then(|v| v.get("generation"))
                .and_then(|v| v.as_usize())
                .unwrap_or(0);
            let n_rules = st
                .evolved_rules
                .as_ref()
                .and_then(|v| v.get("rules"))
                .and_then(|v| v.as_arr())
                .map(|a| a.len())
                .unwrap_or(0);
            lines.push(format!(
                "│ RL episodes: {:<5} Episodic: {:<5} RSI gen: {:<3} Rules: {:<3} SFT: {:<6} │",
                ep, st.episodic_count, rsi_gen, n_rules, st.sft_count
            ));
            if let Some(arr) = st
                .evolved_rules
                .as_ref()
                .and_then(|v| v.get("rules"))
                .and_then(|v| v.as_arr())
            {
                for r in arr.iter().take(4) {
                    let txt = r
                        .get("rule")
                        .or_else(|| r.get("text"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("-");
                    lines.push(format!("│   - {:<70} │", truncate_chars(txt, 70)));
                }
            }
        }
        3 => {
            // Tab 4: Active Config & Resolved Paths
            lines.push("│ ACTIVE CONFIGURATION & PATHS                                               │".to_string());
            for (k, v) in &st.cfg_summary {
                lines.push(format!("│ {:<18}: {:<54} │", truncate_chars(k, 18), truncate_chars(v, 54)));
            }
            lines.push(format!(
                "│ {:<18}: {:<54} │",
                "inprocess_agent",
                if st.inprocess_agent { "enabled (zero-HTTP /v1/agent/run)" } else { "disabled" }
            ));
            lines.push(format!(
                "│ {:<18}: {:<54} │",
                "status_file",
                truncate_chars(&st.status_path.to_string_lossy(), 54)
            ));
            lines.push(format!(
                "│ {:<18}: {:<54} │",
                "live_file",
                truncate_chars(&st.live_path.to_string_lossy(), 54)
            ));
        }
        _ => {
            // Tab 1 (default): Live Dash — keeps all legacy assertions intact + Host CPU/RAM/RSS
            lines.push(format!(
                "│ Model: {:<28} Backend: {:<25} │",
                truncate_chars(if st.model_alias.is_empty() { "-" } else { &st.model_alias }, 28),
                truncate_chars(if st.backend.is_empty() { "-" } else { &st.backend }, 25),
            ));
            let cpu_s = st
                .host
                .cpu_pct
                .map(|c| format!("{:>3.0}%", c))
                .unwrap_or_else(|| "  -%".to_string());
            let gpu_u = st
                .host
                .drm_gpu_pct
                .map(|g| format!(" GPU:{:>3.0}%", g))
                .unwrap_or_default();
            lines.push(format!(
                "│ Memory: GPU {:>6} MiB | CPU {:>6} MiB | Slots: {:>2} | Host CPU {}{} │",
                st.gpu_mb,
                st.cpu_mb,
                st.slots.len(),
                cpu_s,
                truncate_chars(&gpu_u, 10)
            ));
            lines.push(format!(
                "│ Host RAM: {:>6}/{:<6} MiB | TUI RSS: {:>3} MiB | InProc: {:<3}              │",
                st.host.ram_used_mb,
                st.host.ram_total_mb,
                st.host.proc_rss_mb,
                if st.inprocess_agent { "YES" } else { "NO" }
            ));

            let mut cur_pp = 0.0_f64;
            let mut cur_tg = 0.0_f64;
            if st.slots.is_empty() {
                lines.push("│ Slots: (no slot telemetry available)                                       │".to_string());
            } else {
                for s in st.slots.iter().take(4) {
                    let sid = s.get("id").and_then(|v| v.as_usize()).unwrap_or(0);
                    let busy = s.get("is_processing").and_then(|v| v.as_bool()).unwrap_or(false);
                    let n_past = s.get("n_past").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                    let n_ctx = s.get("n_ctx").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                    let tim = s.get("timings");
                    let pp = tim.and_then(|t| t.get("prompt_per_second")).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let tg = tim.and_then(|t| t.get("predicted_per_second")).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let cache_n = tim.and_then(|t| t.get("cache_n")).and_then(|v| v.as_usize()).unwrap_or(0);
                    let prompt_n = tim.and_then(|t| t.get("prompt_n")).and_then(|v| v.as_usize()).unwrap_or(0);
                    let hit_pct = if cache_n + prompt_n > 0 {
                        100.0 * cache_n as f64 / (cache_n + prompt_n) as f64
                    } else {
                        0.0
                    };
                    let dp = tim.and_then(|t| t.get("draft_n")).and_then(|v| v.as_usize()).unwrap_or(0);
                    let da = tim.and_then(|t| t.get("draft_n_accepted")).and_then(|v| v.as_usize()).unwrap_or(0);
                    let mtp_str = if dp > 0 {
                        format!("{:.0}%", 100.0 * da as f64 / dp as f64)
                    } else {
                        "-".to_string()
                    };
                    if pp > cur_pp { cur_pp = pp; }
                    if tg > cur_tg { cur_tg = tg; }
                    lines.push(format!(
                        "│ S{} [{}] {} {:>5}/{:<5} hit {:>4.0}% mtp {:>4} pp {:>5.0} tg {:>5.1} │",
                        sid,
                        if busy { "B" } else { "I" },
                        bar(n_past, n_ctx, 10),
                        n_past,
                        n_ctx,
                        hit_pct,
                        mtp_str,
                        pp,
                        tg
                    ));
                }
            }
            lines.push(format!(
                "│ PP t/s: {:>6.1} {}   TG t/s: {:>5.1} {} │",
                cur_pp,
                format!("{:<18}", sparkline(&st.pp_hist, 18)),
                cur_tg,
                format!("{:<18}", sparkline(&st.tg_hist, 18)),
            ));

            lines.push("├────────────────────────── AGENT HARNESS ───────────────────────────────────┤".to_string());
            if let Some(ref ag) = st.agent_status {
                let state = ag.get("state").and_then(|v| v.as_str()).unwrap_or("idle");
                let phase = ag.get("phase").and_then(|v| v.as_str()).unwrap_or("-");
                let step = ag.get("step").and_then(|v| v.as_usize()).unwrap_or(0);
                let max_s = ag.get("max_steps").and_then(|v| v.as_usize()).unwrap_or(0);
                let title = ag.get("title").and_then(|v| v.as_str()).unwrap_or("-");
                let think_lv = ag.get("think_level").and_then(|v| v.as_str()).unwrap_or("-");
                let think_m = ag.get("think_mode").and_then(|v| v.as_str()).unwrap_or("-");
                let ctx_tok = ag.get("context_tokens").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                let n_ctx = ag.get("n_ctx").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                let todos = ag.get("todos").and_then(|v| v.as_arr());
                let (done_t, total_t) = todos
                    .map(|arr| {
                        let d = arr.iter().filter(|x| x.get("done").and_then(|b| b.as_bool()).unwrap_or(false)).count();
                        (d, arr.len())
                    })
                    .unwrap_or((0, 0));
                let sc = ag.get("scratch");
                let has_plan = sc.and_then(|x| x.get("plan")).and_then(|v| v.as_str()).map(|s| !s.is_empty()).unwrap_or(false);
                let ev_n = sc.and_then(|x| x.get("evidence")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                let ver_n = sc.and_then(|x| x.get("verifications")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                let ref_n = sc.and_then(|x| x.get("reflections")).and_then(|v| v.as_arr()).map(|a| a.len()).unwrap_or(0);
                lines.push(format!(
                    "│ State: {:<10} Phase: {:<14} Step: {:>3}/{:<3} Think: {}/{:<5} │",
                    state, phase, step, max_s, think_m, think_lv
                ));
                let bg_running = ag.get("bg_running").and_then(|v| v.as_usize()).unwrap_or(0);
                let bg_badge = if bg_running > 0 {
                    format!(" [BG: {}]", bg_running)
                } else {
                    String::new()
                };
                lines.push(format!("│ Task:  {:<67} │", truncate_chars(&format!("{}{}", title, bg_badge), 67)));
                lines.push(format!(
                    "│ Ctx:   {} {:>6}/{:<6}  Ledger: plan={} ev={} ver={} ref={} todo={}/{} │",
                    bar(ctx_tok, n_ctx, 12),
                    ctx_tok,
                    n_ctx,
                    if has_plan { "O" } else { "X" },
                    ev_n,
                    ver_n,
                    ref_n,
                    done_t,
                    total_t
                ));
            } else {
                lines.push("│ State: idle (no status.json found yet)                                     │".to_string());
            }

            lines.push("├────────────────────────── LIVE OUTPUT ─────────────────────────────────────┤".to_string());
            if st.live_tail.is_empty() {
                lines.push("│ (no live-output.txt entries)                                               │".to_string());
            } else {
                for ln in st.live_tail.iter().rev().take(8).rev() {
                    lines.push(format!("│ {:<74} │", truncate_chars(ln, 74)));
                }
            }
        }
    }

    lines.push("├────────────────────────────────────────────────────────────────────────────┤".to_string());
    lines.push("│ 1-4/Tab:Tabs  j/k:Scroll  r:Refresh  0:ResetGraphs  v:Color  q:Quit        │".to_string());
    lines.push("└────────────────────────────────────────────────────────────────────────────┘".to_string());
    lines.join("\n")
}

fn strip_v1(url: &str) -> String {
    let t = url.trim().trim_end_matches('/');
    t.strip_suffix("/v1").unwrap_or(t).to_string()
}

pub fn resolve_tui_paths(cfg: &json::Val, cfg_dir: &Path, status_ovr: Option<&str>, live_ovr: Option<&str>) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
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

fn read_json_file(p: &Path) -> Option<json::Val> {
    fs::read_to_string(p).ok().and_then(|t| json::parse(&t).ok())
}

fn count_lines_fast(p: &Path) -> usize {
    fs::read_to_string(p)
        .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

pub fn poll_once(
    st: &mut TuiState,
    base_url: &str,
    api_key: &str,
    status_path: &PathBuf,
    live_path: &PathBuf,
) {
    let root = strip_v1(base_url);
    st.api_base = base_url.to_string();
    st.status_path = status_path.clone();
    st.live_path = live_path.clone();
    let mut hdrs = Vec::new();
    if !api_key.is_empty() {
        hdrs.push(("Authorization".to_string(), format!("Bearer {}", api_key)));
    }
    st.healthy = http_request("GET", &format!("{}/health", root), &hdrs, None, 2)
        .map(|r| r.status < 400)
        .unwrap_or(false);
    if st.healthy {
        if let Ok(r) = http_request("GET", &format!("{}/props", root), &hdrs, None, 2) {
            if r.status < 400 {
                if let Ok(v) = json::parse(&String::from_utf8_lossy(&r.body)) {
                    st.model_alias = v.get("model_alias").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    st.backend = v.get("ferrum_backend").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    st.gpu_mb = v.get("ferrum_gpu_mb").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
                    st.cpu_mb = v.get("ferrum_cpu_mb").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
                    st.inprocess_agent = v.get("inprocess_agent").and_then(|x| x.as_bool()).unwrap_or(false);
                }
            }
        }
        if let Ok(r) = http_request("GET", &format!("{}/slots", root), &hdrs, None, 2) {
            if r.status < 400 {
                if let Ok(json::Val::Arr(arr)) = json::parse(&String::from_utf8_lossy(&r.body)) {
                    let max_pp = arr
                        .iter()
                        .filter_map(|s| s.get("timings").and_then(|t| t.get("prompt_per_second")).and_then(|v| v.as_f64()))
                        .fold(0.0_f64, f64::max);
                    let max_tg = arr
                        .iter()
                        .filter_map(|s| s.get("timings").and_then(|t| t.get("predicted_per_second")).and_then(|v| v.as_f64()))
                        .fold(0.0_f64, f64::max);
                    st.pp_hist.push_back(max_pp);
                    st.tg_hist.push_back(max_tg);
                    while st.pp_hist.len() > 40 { st.pp_hist.pop_front(); }
                    while st.tg_hist.len() > 40 { st.tg_hist.pop_front(); }
                    st.slots = arr;
                }
            }
        }
    }
    st.agent_status = read_json_file(status_path);
    st.live_tail = fs::read_to_string(live_path)
        .ok()
        .map(|txt| {
            let v: Vec<String> = txt
                .lines()
                .map(|l| l.trim_end().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            let start = v.len().saturating_sub(64);
            v[start..].to_vec()
        })
        .unwrap_or_default();
}

fn poll_analytics(st: &mut TuiState, state_dir: &Path, metrics_dir: &Path) {
    st.benchmark = read_json_file(&metrics_dir.join("model_comparison.json"));
    st.rl_policy = read_json_file(&state_dir.join("rl_policy.json"));
    st.episodic_count = read_json_file(&state_dir.join("episodic_memory.json"))
        .and_then(|v| v.as_arr().map(|a| a.len()))
        .unwrap_or(0);
    st.evolved_rules = read_json_file(&state_dir.join("evolved_rules.json"));
    st.sft_count = count_lines_fast(&metrics_dir.join("finetune").join("trajectories_sft.jsonl"));
}

pub fn print_tui_help() {
    println!(
        "ferrum tui v{} — zero-dependency pure-Rust 4-tab backend + agent harness dashboard\n\
         \n\
         Usage:\n\
           ferrum tui [options]\n\
         \n\
         Options:\n\
           -c, --config PATH     Load api_base/status_file/live_file from ferrum-harness.json\n\
           --api-base URL        Inference server URL (default: http://127.0.0.1:8080/v1)\n\
           --status-file PATH    Agent harness status.json path\n\
           --live-file PATH      Agent harness live-output.txt path\n\
           --pid-file PATH       Write PID file while running and clean up on exit\n\
           --tab N               Initial tab 1..4 (default: 1)\n\
           --interval MS         Refresh interval in milliseconds (default: 1000)\n\
           --frames N            Render N frames and exit (default: 0 = run until q/Ctrl+C)\n\
           --once                Render a single dashboard frame and exit 0\n\
           --web                 Print built-in Ferrum Studio web UI URL",
        FERRUM_VERSION
    );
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
    let mut pid_file: Option<PathBuf> = None;
    let mut init_tab = 0usize;
    let mut interval_ms = 1000u64;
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
            "--pid-file" => pid_file = Some(expand_tilde(&next(&mut i))),
            "--tab" => init_tab = next(&mut i).parse::<usize>().unwrap_or(1).saturating_sub(1).min(3),
            "--interval" => interval_ms = next(&mut i).parse().unwrap_or(1000).max(100),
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

    let mut st = TuiState {
        tab: init_tab,
        color: !once,
        cfg_summary: vec![
            ("provider".to_string(), cfg.get("backend").and_then(|b| b.get("provider")).and_then(|v| v.as_str()).unwrap_or("ferrum").to_string()),
            ("api_base".to_string(), api_base.clone()),
            ("think".to_string(), cfg.get("think").and_then(|v| v.as_str()).unwrap_or("auto").to_string()),
            ("default_shell".to_string(), cfg.get("default_shell").and_then(|v| v.as_str()).unwrap_or("auto").to_string()),
            ("remote.host".to_string(), cfg.get("remote").and_then(|r| r.get("host")).and_then(|v| v.as_str()).unwrap_or("(off)").to_string()),
            ("remote.primary".to_string(), cfg.get("remote").and_then(|r| r.get("primary")).and_then(|v| v.as_bool()).unwrap_or(false).to_string()),
            ("remote.multiplex".to_string(), cfg.get("remote").and_then(|r| r.get("multiplex")).and_then(|v| v.as_bool()).unwrap_or(true).to_string()),
        ],
        ..Default::default()
    };
    let mut cpu = CpuTracker::default();
    st.host = cpu.sample();

    if once {
        poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
        poll_analytics(&mut st, &sd, &metrics_dir);
        println!("{}", render_dashboard_frame(&st));
        return 0;
    }

    if let Some(ref pf) = pid_file {
        if let Some(parent) = pf.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(pf, format!("{}\n", std::process::id()));
    }

    enable_console_vt();
    let max_frames = if frames > 0 { frames } else { usize::MAX };
    let mut rendered = 0usize;
    let mut next_poll = Instant::now();
    let mut dirty = true;
    let _ = write!(io::stdout(), "\x1b[?1049h\x1b[?25l");
    let _ = io::stdout().flush();

    loop {
        if Instant::now() >= next_poll {
            st.host = cpu.sample();
            poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
            poll_analytics(&mut st, &sd, &metrics_dir);
            next_poll = Instant::now() + Duration::from_millis(interval_ms);
            dirty = true;
        }
        if dirty {
            let frame = render_dashboard_frame(&st);
            let _ = write!(io::stdout(), "\x1b[2J\x1b[H{}\n", frame);
            let _ = io::stdout().flush();
            dirty = false;
            rendered += 1;
            if rendered >= max_frames {
                break;
            }
        }
        if let Some(key) = poll_console_key(80) {
            match key {
                ConsoleKey::CtrlC | ConsoleKey::Char('q') => break,
                ConsoleKey::Tab => { st.tab = (st.tab + 1) % 4; st.scroll = 0; dirty = true; }
                ConsoleKey::Char('1') => { st.tab = 0; st.scroll = 0; dirty = true; }
                ConsoleKey::Char('2') => { st.tab = 1; st.scroll = 0; dirty = true; }
                ConsoleKey::Char('3') => { st.tab = 2; st.scroll = 0; dirty = true; }
                ConsoleKey::Char('4') => { st.tab = 3; st.scroll = 0; dirty = true; }
                ConsoleKey::Char('j') | ConsoleKey::Down => { st.scroll = st.scroll.saturating_sub(2); dirty = true; }
                ConsoleKey::Char('k') | ConsoleKey::Up => { st.scroll = (st.scroll + 2).min(50); dirty = true; }
                ConsoleKey::Char('v') => { st.color = !st.color; dirty = true; }
                ConsoleKey::Char('0') => { st.pp_hist.clear(); st.tg_hist.clear(); dirty = true; }
                ConsoleKey::Char('r') => { next_poll = Instant::now(); }
                _ => {}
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
        fs::write(
            &status_p,
            r#"{"state":"running","phase":"thinking","title":"Verify TUI","step":4,"max_steps":32,"think_mode":"auto","think_level":"med","context_tokens":1200,"n_ctx":65536,"todos":[{"text":"a","done":true},{"text":"b","done":false}],"scratch":{"plan":"p","hypotheses":["h1"],"evidence":["e1"],"verifications":["v1"],"reflections":["r1"]}}"#,
        )
        .unwrap();
        fs::write(&live_p, "@@think step 4\nChecking slot KV bars\n").unwrap();

        // Confirm status_file/live_file resolution from config
        let cfg = json::parse(&format!(
            r#"{{"write_root":"{}","status_file":"{}","live_file":"{}"}}"#,
            tmp.to_string_lossy().replace('\\', "/"),
            status_p.to_string_lossy().replace('\\', "/"),
            live_p.to_string_lossy().replace('\\', "/")
        ))
        .unwrap();
        let (_, rs, rl, _) = resolve_tui_paths(&cfg, &tmp, None, None);
        assert_eq!(rs, status_p);
        assert_eq!(rl, live_p);

        let mut st = TuiState::default();
        let mut ct = CpuTracker::default();
        st.host = ct.sample();
        poll_once(&mut st, &format!("http://127.0.0.1:{}/v1", srv.port), "", &status_p, &live_p);

        // Tab 0
        st.tab = 0;
        let f0 = render_dashboard_frame(&st);
        assert!(f0.contains("ONLINE"), "got:\n{}", f0);
        assert!(f0.contains("tui-mini"), "got:\n{}", f0);
        assert!(f0.contains("Verify TUI"), "got:\n{}", f0);
        assert!(f0.contains("plan=O ev=1 ver=1 ref=1 todo=1/2"), "got:\n{}", f0);
        assert!(f0.contains("Checking slot KV bars"), "got:\n{}", f0);
        assert!(f0.contains("Host RAM:"), "got:\n{}", f0);

        // Tabs 1..3 render cleanly
        for t in [1usize, 2, 3] {
            st.tab = t;
            let ft = render_dashboard_frame(&st);
            assert!(ft.contains("FERRUM v"), "tab {} missing header", t);
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
