//! Built-in zero-dependency pure-Rust TUI & live monitoring dashboard (`ferrum tui` / `ferrum dash`).
//!
//! Polls `ferrum serve` / `llama-server` (`/props`, `/slots`) and the local agent harness
//! (`status.json`, `live-output.txt`) with sparklines, slot KV bars, MTP acceptance, and
//! active ledger state — zero Python or external terminal crate required.

use std::collections::VecDeque;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use crate::agent::{load_agent_config, resolve_api_key};
use crate::agent_tools::{expand_tilde, http_request, truncate_chars};
use crate::chat::json;
use crate::FERRUM_VERSION;

const SPARK_CHARS: &[char] = &['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

#[derive(Clone, Debug, Default)]
pub struct TuiState {
    pub api_base: String,
    pub healthy: bool,
    pub model_alias: String,
    pub backend: String,
    pub gpu_mb: u64,
    pub cpu_mb: u64,
    pub slots: Vec<json::Val>,
    pub agent_status: Option<json::Val>,
    pub live_tail: Vec<String>,
    pub pp_hist: VecDeque<f64>,
    pub tg_hist: VecDeque<f64>,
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
    lines.push("├────────────────────────────────────────────────────────────────────────────┤".to_string());
    lines.push(format!(
        "│ Model: {:<28} Backend: {:<25} │",
        truncate_chars(if st.model_alias.is_empty() { "-" } else { &st.model_alias }, 28),
        truncate_chars(if st.backend.is_empty() { "-" } else { &st.backend }, 25),
    ));
    lines.push(format!(
        "│ Memory: GPU {:>6} MiB | CPU {:>6} MiB | Slots: {:>2}                        │",
        st.gpu_mb,
        st.cpu_mb,
        st.slots.len()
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
        lines.push(format!("│ Task:  {:<67} │", truncate_chars(title, 67)));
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
    lines.push("└────────────────────────────────────────────────────────────────────────────┘".to_string());
    lines.join("\n")
}

fn strip_v1(url: &str) -> String {
    let t = url.trim().trim_end_matches('/');
    t.strip_suffix("/v1").unwrap_or(t).to_string()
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
    st.agent_status = fs::read_to_string(status_path)
        .ok()
        .and_then(|txt| json::parse(&txt).ok());
    st.live_tail = fs::read_to_string(live_path)
        .ok()
        .map(|txt| {
            let v: Vec<String> = txt
                .lines()
                .map(|l| l.trim_end().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            let start = v.len().saturating_sub(12);
            v[start..].to_vec()
        })
        .unwrap_or_default();
}

pub fn print_tui_help() {
    println!(
        "ferrum tui v{} — zero-dependency pure-Rust backend + agent harness dashboard\n\
         \n\
         Usage:\n\
           ferrum tui [options]\n\
         \n\
         Options:\n\
           -c, --config PATH     Load api_base/api_key_file/state_dir from qwen-harness.json\n\
           --api-base URL        Inference server URL (default: http://127.0.0.1:8080/v1)\n\
           --status-file PATH    Agent harness status.json path\n\
           --live-file PATH      Agent harness live-output.txt path\n\
           --interval MS         Refresh interval in milliseconds (default: 1000)\n\
           --frames N            Render N frames and exit (default: 0 = run until Ctrl+C)\n\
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

    let wr = cfg
        .get("write_root")
        .and_then(|v| v.as_str())
        .map(expand_tilde)
        .unwrap_or_else(|| cfg_dir.clone());
    let sd_raw = cfg.get("state_dir").and_then(|v| v.as_str()).unwrap_or(".qwen-harness");
    let sd = {
        let p = expand_tilde(sd_raw);
        if p.is_absolute() { p } else { wr.join(p) }
    };
    let status_path = status_ovr
        .map(|s| expand_tilde(&s))
        .unwrap_or_else(|| sd.join("status.json"));
    let live_path = live_ovr
        .map(|s| expand_tilde(&s))
        .unwrap_or_else(|| sd.join("live-output.txt"));

    let mut st = TuiState::default();
    if once {
        poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
        println!("{}", render_dashboard_frame(&st));
        return 0;
    }

    let max_frames = if frames > 0 { frames } else { usize::MAX };
    let _ = write!(io::stdout(), "\x1b[?1049h");
    for f in 0..max_frames {
        poll_once(&mut st, &api_base, &api_key, &status_path, &live_path);
        let frame = render_dashboard_frame(&st);
        let _ = write!(io::stdout(), "\x1b[2J\x1b[H{}\nPress Ctrl+C to exit.\n", frame);
        let _ = io::stdout().flush();
        if f + 1 < max_frames {
            thread::sleep(Duration::from_millis(interval_ms));
        }
    }
    let _ = write!(io::stdout(), "\x1b[?1049l");
    let _ = io::stdout().flush();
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

        let status_p = tmp.join("status.json");
        let live_p = tmp.join("live-output.txt");
        fs::write(
            &status_p,
            r#"{"state":"running","phase":"thinking","title":"Verify TUI","step":4,"max_steps":32,"think_mode":"auto","think_level":"med","context_tokens":1200,"n_ctx":65536,"todos":[{"text":"a","done":true},{"text":"b","done":false}],"scratch":{"plan":"p","evidence":["e1"],"verifications":["v1"],"reflections":["r1"]}}"#,
        )
        .unwrap();
        fs::write(&live_p, "@@think step 4\nChecking slot KV bars\n").unwrap();

        let mut st = TuiState::default();
        poll_once(&mut st, &format!("http://127.0.0.1:{}/v1", srv.port), "", &status_p, &live_p);
        let frame = render_dashboard_frame(&st);
        assert!(frame.contains("ONLINE"), "got:\n{}", frame);
        assert!(frame.contains("tui-mini"), "got:\n{}", frame);
        assert!(frame.contains("Verify TUI"), "got:\n{}", frame);
        assert!(frame.contains("plan=O ev=1 ver=1 ref=1 todo=1/2"), "got:\n{}", frame);
        assert!(frame.contains("Checking slot KV bars"), "got:\n{}", frame);
        let _ = fs::remove_dir_all(&tmp);
    }
}
