//! Multi-threaded OpenAI-compatible HTTP/1.1 + SSE inference server for Ferrum.
//! Endpoints: `/health`, `/v1/models`, `/props`, `/slots`, `/metrics`,
//! `/tokenize`, `/detokenize`, `/v1/completions`, `/v1/chat/completions`.
//!
//! Advertises `supports_per_request_thinking_budget: true` and
//! `kv_prefix_mutates_on_effort_change: false` in `/props` because `ferrum` enforces
//! `reasoning_budget` at sampler level without mutating the system prompt!

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{
    collect_tool_names, extract_reasoning_and_tools, extract_reasoning_and_tools_with_known,
    format_chat_prompt, json,
};
use crate::kv_cache::{KvPool, SlotLive, SlotRole};
use crate::model::{Model, SpecType};
use crate::sampler::{Sampler, SamplingParams, ThinkingGuard};

pub struct ServerState {
    pub model: Arc<Model>,
    pub kv_pool: Mutex<KvPool>,
    pub slot_live: Vec<Arc<SlotLive>>,
    pub api_key: Option<String>,
    pub no_agent: bool,
    pub agent_cfg_dir: Option<std::path::PathBuf>,
    pub prefix_tok_cache: Mutex<VecDeque<(u64, String, Vec<u32>)>>,
    pub active_agent_status: Mutex<Option<json::Val>>,
    pub next_task_id: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_gen_tokens: AtomicU64,
    pub total_requests: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
}

impl ServerState {
    #[allow(dead_code)]
    pub fn new(model: Arc<Model>, api_key: Option<String>) -> Self {
        Self::new_with_options(model, api_key, false, None)
    }

    pub fn new_with_options(
        model: Arc<Model>,
        api_key: Option<String>,
        no_agent: bool,
        agent_cfg_dir: Option<std::path::PathBuf>,
    ) -> Self {
        let mut pool = model.new_kv_pool();
        let mut slot_live = Vec::with_capacity(pool.slots.len());
        for s in &mut pool.slots {
            let live = Arc::new(SlotLive::new(s.n_ctx));
            s.live = Some(Arc::clone(&live));
            slot_live.push(live);
        }
        Self {
            model,
            kv_pool: Mutex::new(pool),
            slot_live,
            api_key,
            no_agent,
            agent_cfg_dir,
            prefix_tok_cache: Mutex::new(VecDeque::with_capacity(8)),
            active_agent_status: Mutex::new(None),
            next_task_id: AtomicU64::new(1),
            total_prompt_tokens: AtomicU64::new(0),
            total_gen_tokens: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
        }
    }

    /// Cache BPE tokenization for the static leading system+tools prompt block.
    /// Splits strictly before a special chat-turn token (`<|im_start|>`, `<|start_header_id|>`,
    /// or `<|start|>`) so token IDs remain 100% bit-for-bit identical to full `tok.encode`.
    pub fn encode_prompt_cached(&self, prompt: &str) -> Vec<u32> {
        let split_end = if prompt.starts_with("<|im_start|>system") {
            prompt
                .find("\n<|im_end|>\n")
                .map(|p| p + "\n<|im_end|>\n".len())
                .filter(|&e| e < prompt.len() && prompt[e..].starts_with("<|im_start|>"))
        } else if prompt.starts_with("<|begin_of_text|><|start_header_id|>system") {
            prompt
                .find("<|eot_id|>")
                .map(|p| p + "<|eot_id|>".len())
                .filter(|&e| e < prompt.len() && prompt[e..].starts_with("<|start_header_id|>"))
        } else if prompt.starts_with("<|bos|><|start|>system") {
            prompt
                .find("<|eot|>")
                .map(|p| p + "<|eot|>".len())
                .filter(|&e| e < prompt.len() && prompt[e..].starts_with("<|start|>"))
        } else {
            None
        };

        let Some(end) = split_end.filter(|&e| e >= 256) else {
            return self.model.tok.encode(prompt, self.model.tok.add_bos);
        };
        let prefix = &prompt[..end];
        let tail = &prompt[end..];
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in prefix.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let cached = {
            let guard = self.prefix_tok_cache.lock().unwrap();
            guard
                .iter()
                .find(|(ch, cs, _)| *ch == h && cs == prefix)
                .map(|(_, _, ids)| ids.clone())
        };
        let mut ids = if let Some(hit) = cached {
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            hit
        } else {
            let enc = self.model.tok.encode(prefix, self.model.tok.add_bos);
            let mut guard = self.prefix_tok_cache.lock().unwrap();
            if guard.len() >= 8 {
                guard.pop_front();
            }
            guard.push_back((h, prefix.to_string(), enc.clone()));
            enc
        };
        let tail_ids = self.model.tok.encode(tail, false);
        ids.extend_from_slice(&tail_ids);
        ids
    }
}

pub fn serve(state: Arc<ServerState>, host: &str, port: u16) -> Result<(), String> {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {} failed: {}", addr, e))?;
    let actual = listener.local_addr().map(|a| a.to_string()).unwrap_or(addr);
    eprintln!(
        "ferrum server listening on http://{} (model={}, backend={})",
        actual,
        state.model.model_alias,
        state.model.engine.summary()
    );
    for stream in listener.incoming() {
        match stream {
            Ok(sock) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ = handle_conn(sock, st);
                });
            }
            Err(e) => eprintln!("ferrum: accept error: {}", e),
        }
    }
    Ok(())
}

#[allow(dead_code)]
pub struct TestServer {
    pub port: u16,
    _handle: std::thread::JoinHandle<()>,
}

#[allow(dead_code)]
pub fn spawn_ephemeral_server(state: Arc<ServerState>) -> Result<TestServer, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let handle = std::thread::spawn(move || {
        for stream in listener.incoming() {
            if let Ok(sock) = stream {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ = handle_conn(sock, st);
                });
            }
        }
    });
    Ok(TestServer { port, _handle: handle })
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn write_http(sock: &mut TcpStream, status: u16, reason: &str, content_type: &str, body: &[u8]) {
    write_http_conn(sock, status, reason, content_type, body, false);
}

fn write_http_conn(
    sock: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: {}\r\n\r\n",
        status, reason, content_type, body.len(), conn
    );
    let mut pkt = Vec::with_capacity(hdr.len() + body.len());
    pkt.extend_from_slice(hdr.as_bytes());
    pkt.extend_from_slice(body);
    let _ = sock.write_all(&pkt);
    let _ = sock.flush();
}

fn write_json_conn(sock: &mut TcpStream, status: u16, reason: &str, val: &json::Val, keep_alive: bool) {
    let s = val.to_json();
    write_http_conn(sock, status, reason, "application/json", s.as_bytes(), keep_alive);
}

const STUDIO_UI_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ferrum Studio</title>
<style>
:root{color-scheme:dark;--bg:#0d1117;--card:#161b22;--bd:#30363d;--tx:#e6edf3;--mut:#8b949e;--acc:#58a6ff;--ok:#3fb950;--warn:#d29922}
body{margin:0;padding:18px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--bg);color:var(--tx);font-size:13px}
h1{font-size:16px;margin:0 0 12px}h2{font-size:13px;margin:0 0 8px;color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px}
.bar{height:8px;background:#21262d;border-radius:4px;overflow:hidden;margin:4px 0}
.bar>i{display:block;height:100%;background:var(--acc)}
input,textarea,button,select{background:#0d1117;color:var(--tx);border:1px solid var(--bd);border-radius:6px;padding:6px 8px;font:inherit}
button{background:#238636;border-color:#2ea043;cursor:pointer;font-weight:600}
button:disabled{opacity:.5}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0 0;color:#c9d1d9;max-height:280px;overflow:auto}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.mut{color:var(--mut)}
</style>
</head>
<body>
<div class="row">
  <h1>Ferrum Unified Backend &amp; Harness Studio</h1>
  <span class="mut" id="hdr-meta">connecting...</span>
  <span style="flex:1"></span>
  <input id="apikey" type="password" placeholder="Optional API Key (Bearer)" style="width:220px">
</div>
<div class="grid">
  <div class="card"><h2>Backend &amp; Slots</h2><div id="slots" class="mut">loading...</div></div>
  <div class="card"><h2>Agent Harness Status</h2><div id="agent" class="mut">loading...</div></div>
</div>
<div class="card" style="margin-top:12px">
  <h2>Run In-Process Agent Task</h2>
  <div class="row">
    <select id="think"><option value="auto">think: auto</option><option value="low">low</option><option value="med">med</option><option value="high">high</option></select>
    <select id="quality"><option value="strict">quality: strict</option><option value="standard">standard</option><option value="fast">fast</option></select>
    <button id="runbtn" onclick="runTask()">Run Task</button>
  </div>
  <textarea id="task" rows="3" style="width:100%;box-sizing:border-box" placeholder="Enter autonomous engineering task..."></textarea>
  <pre id="out"></pre>
</div>
<script>
const keyEl=document.getElementById('apikey');
keyEl.value=sessionStorage.getItem('ferrum_key')||'';
keyEl.oninput=()=>sessionStorage.setItem('ferrum_key',keyEl.value.trim());
function hdrs(){const h={'Content-Type':'application/json'};if(keyEl.value.trim())h['Authorization']='Bearer '+keyEl.value.trim();return h;}
async function poll(){
  try{
    const [pr,sl,ag]=await Promise.all([fetch('/props',{headers:hdrs()}),fetch('/slots',{headers:hdrs()}),fetch('/v1/agent/status',{headers:hdrs()})]);
    if(pr.ok){const p=await pr.json();document.getElementById('hdr-meta').textContent=`${p.model_alias} | ${p.ferrum_backend} | v${p.ferrum_version||''}`;}
    if(sl.ok){
      const arr=await sl.json();
      document.getElementById('slots').innerHTML=arr.map(s=>{
        const pct=Math.min(100,Math.round(100*(s.n_past||0)/Math.max(1,s.n_ctx||1)));
        const t=s.timings||{};
        return `<div style="margin-bottom:8px"><b>slot ${s.id}</b> ${s.is_processing?'<span style="color:#d29922">BUSY</span>':'<span style="color:#3fb950">IDLE</span>'} | ${s.n_past}/${s.n_ctx} tok (${pct}%) | pp ${(t.prompt_per_second||0).toFixed(1)} t/s | tg ${(t.predicted_per_second||0).toFixed(1)} t/s<div class="bar"><i style="width:${pct}%"></i></div></div>`;
      }).join('');
    }
    if(ag.ok){
      const a=await ag.json();
      document.getElementById('agent').innerHTML=`<div><b>state:</b> ${a.state||'idle'} (${a.phase||''}) | <b>step:</b> ${a.step||0}/${a.max_steps||0} | <b>think:</b> ${a.think_level||'-'}</div><div class="mut">${a.title||''}</div><pre>${JSON.stringify(a.stats||{},null,2)}</pre>`;
    }
  }catch(e){document.getElementById('hdr-meta').textContent='offline';}
}
async function runTask(){
  const btn=document.getElementById('runbtn'),out=document.getElementById('out');
  btn.disabled=true;out.textContent='running in-process agent...';
  try{
    const r=await fetch('/v1/agent/run',{method:'POST',headers:hdrs(),body:JSON.stringify({task:document.getElementById('task').value,think:document.getElementById('think').value,quality:document.getElementById('quality').value})});
    const j=await r.json();out.textContent=r.ok?(j.answer||JSON.stringify(j,null,2)):('ERROR '+r.status+': '+JSON.stringify(j));
  }catch(e){out.textContent='ERROR: '+e;}finally{btn.disabled=false;poll();}
}
poll();setInterval(poll,1500);
</script>
</body></html>"#;

fn alias_list(raw: &str) -> Vec<String> {
    let list: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if list.is_empty() {
        vec![raw.trim().to_string()]
    } else {
        list
    }
}

fn primary_alias(raw: &str) -> String {
    alias_list(raw).into_iter().next().unwrap_or_default()
}

fn handle_conn(sock: TcpStream, state: Arc<ServerState>) -> Result<(), String> {
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(std::time::Duration::from_secs(60)));
    let mut reader = BufReader::new(sock.try_clone().map_err(|e| e.to_string())?);
    let mut writer = sock;

    loop {
        let mut req_line = String::new();
        match reader.read_line(&mut req_line) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::ConnectionReset) => return Ok(()),
            Err(e) => return Err(e.to_string()),
        }
        let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
        if parts.len() < 2 {
            write_http(&mut writer, 400, "Bad Request", "text/plain", b"bad request line");
            return Ok(());
        }
        let method = parts[0];
        let raw_path = parts[1];
        let path = raw_path.split('?').next().unwrap_or(raw_path);
        let is_http10 = parts.get(2).map(|v| *v == "HTTP/1.0").unwrap_or(false);

        let mut content_len = 0usize;
        let mut auth_hdr = String::new();
        let mut req_conn_close = is_http10;
        let mut req_conn_ka = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                if kl == "content-length" {
                    content_len = v.trim().parse::<usize>().unwrap_or(0);
                } else if kl == "authorization" {
                    auth_hdr = v.trim().to_string();
                } else if kl == "connection" {
                    let vl = v.trim().to_ascii_lowercase();
                    if vl.contains("close") {
                        req_conn_close = true;
                    } else if vl.contains("keep-alive") {
                        req_conn_ka = true;
                    }
                }
            }
        }
        let keep_alive = !req_conn_close || (req_conn_ka && !is_http10);

        if method == "OPTIONS" {
            let hdr = format!(
                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: {}\r\n\r\n",
                if keep_alive { "keep-alive" } else { "close" }
            );
            let _ = writer.write_all(hdr.as_bytes());
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if path == "/health" {
            write_http_conn(&mut writer, 200, "OK", "application/json", br#"{"status":"ok"}"#, keep_alive);
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        let mut body_bytes = vec![0u8; content_len.min(16 * 1024 * 1024)];
        if !body_bytes.is_empty() {
            reader.read_exact(&mut body_bytes).map_err(|e| e.to_string())?;
        }
        let body_str = String::from_utf8_lossy(&body_bytes);

        // Allow `/ui` HTML shell to load without Bearer header (JS sends Bearer key for API calls).
        if (method, path) == ("GET", "/ui") || (method, path) == ("GET", "/") {
            if state.no_agent {
                write_http_conn(
                    &mut writer,
                    404,
                    "Not Found",
                    "application/json",
                    br#"{"error":{"message":"agent harness disabled on backend-only server (--no-agent)"}}"#,
                    keep_alive,
                );
            } else {
                write_http_conn(&mut writer, 200, "OK", "text/html; charset=utf-8", STUDIO_UI_HTML.as_bytes(), keep_alive);
            }
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if let Some(expected_key) = &state.api_key {
            let got = auth_hdr.strip_prefix("Bearer ").unwrap_or(&auth_hdr);
            if got != expected_key {
                write_http_conn(&mut writer, 401, "Unauthorized", "application/json", br#"{"error":{"message":"invalid api key"}}"#, false);
                return Ok(());
            }
        }

        let is_agent_route = path.starts_with("/v1/agent/") || path == "/a2a" || path == "/.well-known/agent.json";
        if is_agent_route && state.no_agent {
            write_http_conn(
                &mut writer,
                404,
                "Not Found",
                "application/json",
                br#"{"error":{"message":"agent harness disabled on backend-only server (--no-agent)"}}"#,
                keep_alive,
            );
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        let mut close_after = !keep_alive;
        match (method, path) {
            ("GET", "/v1/models") => {
                let data: Vec<json::Val> = alias_list(&state.model.model_alias)
                    .into_iter()
                    .map(|id| {
                        let mut m = BTreeMap::new();
                        m.insert("id".to_string(), json::Val::Str(id));
                        m.insert("object".to_string(), json::Val::Str("model".to_string()));
                        m.insert("owned_by".to_string(), json::Val::Str("ferrum".to_string()));
                        json::Val::Obj(m)
                    })
                    .collect();
                let mut root = BTreeMap::new();
                root.insert("object".to_string(), json::Val::Str("list".to_string()));
                root.insert("data".to_string(), json::Val::Arr(data));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(root), keep_alive);
            }
            ("GET", "/props") => {
                let is_muse = state.model.cfg.arch.is_muse_glimmer();
                let kv_mutates_effort = is_muse || state.model.cfg.arch.is_qwen4();
                let effort_levels = if is_muse {
                    vec![
                        json::Val::Str("low".to_string()),
                        json::Val::Str("medium".to_string()),
                        json::Val::Str("high".to_string()),
                        json::Val::Str("xhigh".to_string()),
                    ]
                } else {
                    vec![
                        json::Val::Str("low".to_string()),
                        json::Val::Str("high".to_string()),
                        json::Val::Str("xhigh".to_string()),
                    ]
                };
                let effort_rejected = if is_muse {
                    vec![
                        json::Val::Str("minimal".to_string()),
                        json::Val::Str("max".to_string()),
                    ]
                } else {
                    vec![
                        json::Val::Str("minimal".to_string()),
                        json::Val::Str("medium".to_string()),
                        json::Val::Str("max".to_string()),
                    ]
                };
                let mut caps = BTreeMap::new();
                caps.insert("supports_tools".to_string(), json::Val::Bool(true));
                caps.insert("supports_tool_calls".to_string(), json::Val::Bool(true));
                caps.insert("supports_parallel_tool_calls".to_string(), json::Val::Bool(true));
                caps.insert("supports_preserve_reasoning".to_string(), json::Val::Bool(true));
                caps.insert("supports_reasoning_effort".to_string(), json::Val::Bool(true));
                caps.insert("reasoning_effort_levels".to_string(), json::Val::Arr(effort_levels.clone()));
                caps.insert("reasoning_effort_rejected".to_string(), json::Val::Arr(effort_rejected));
                caps.insert("supports_per_request_thinking_budget".to_string(), json::Val::Bool(true));
                caps.insert("kv_prefix_mutates_on_effort_change".to_string(), json::Val::Bool(kv_mutates_effort));

                let mut dgs = BTreeMap::new();
                dgs.insert("n_ctx".to_string(), json::Val::Num(state.model.opts.n_ctx as f64));
                let mut root = BTreeMap::new();
                root.insert("default_generation_settings".to_string(), json::Val::Obj(dgs));
                root.insert("total_slots".to_string(), json::Val::Num(state.model.opts.n_slots as f64));
                root.insert("model_path".to_string(), json::Val::Str(state.model.gguf.path.to_string_lossy().into_owned()));
                root.insert("model_alias".to_string(), json::Val::Str(primary_alias(&state.model.model_alias)));
                root.insert("ferrum_version".to_string(), json::Val::Str(crate::FERRUM_VERSION.to_string()));
                root.insert("agent_enabled".to_string(), json::Val::Bool(!state.no_agent));
                root.insert("inprocess_agent".to_string(), json::Val::Bool(!state.no_agent));
                root.insert("ferrum_backend".to_string(), json::Val::Str(state.model.engine.summary()));
                root.insert("ferrum_multi_gpu".to_string(), json::Val::Str(state.model.multi_gpu_mode_tag().to_string()));
                root.insert("ferrum_gpu_count".to_string(), json::Val::Num(if state.model.engine.gpu_peer.is_some() { 2.0 } else if state.model.engine.gpu.is_some() { 1.0 } else { 0.0 }));
                root.insert("ferrum_gpu_mb".to_string(), json::Val::Num((state.model.gpu_bytes_uploaded / (1024 * 1024)) as f64));
                root.insert("ferrum_cpu_mb".to_string(), json::Val::Num((state.model.cpu_bytes_resident / (1024 * 1024)) as f64));
                root.insert("ferrum_prefix_cache_hits".to_string(), json::Val::Num(state.prefix_cache_hits.load(Ordering::Relaxed) as f64));
                root.insert("supports_reasoning_effort".to_string(), json::Val::Bool(true));
                root.insert("reasoning_effort_levels".to_string(), json::Val::Arr(effort_levels));
                root.insert("supports_per_request_thinking_budget".to_string(), json::Val::Bool(true));
                root.insert("kv_prefix_mutates_on_effort_change".to_string(), json::Val::Bool(kv_mutates_effort));
                root.insert("chat_template_caps".to_string(), json::Val::Obj(caps));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(root), keep_alive);
            }
            ("GET", "/slots") => {
                let ck_by_slot: Vec<Vec<usize>> = state
                    .kv_pool
                    .try_lock()
                    .ok()
                    .map(|p| p.slots.iter().map(|s| s.checkpoint_positions()).collect())
                    .unwrap_or_default();
                let items: Vec<json::Val> = state
                    .slot_live
                    .iter()
                    .enumerate()
                    .map(|(id, live)| {
                        let n_ctx = live.n_ctx.load(Ordering::Relaxed);
                        let n_past = live.n_past.load(Ordering::Relaxed);
                        let n_decoded = live.n_decoded.load(Ordering::Relaxed);
                        let n_remain = live.n_remain.load(Ordering::Relaxed);
                        let n_prompt = live.n_prompt_tokens.load(Ordering::Relaxed);
                        let n_cache = live.n_prompt_tokens_cache.load(Ordering::Relaxed);
                        let n_proc = live.n_prompt_tokens_processed.load(Ordering::Relaxed).min(n_prompt.max(n_past));
                        let pp_tps = SlotLive::get_f64(&live.pp_tps_bits);
                        let tg_tps = SlotLive::get_f64(&live.tg_tps_bits);
                        let prompt_ms = SlotLive::get_f64(&live.prompt_ms_bits);
                        let eval_ms = SlotLive::get_f64(&live.eval_ms_bits);
                        let draft_acc = live.draft_accepted.load(Ordering::Relaxed);
                        let draft_prop = live.draft_proposed.load(Ordering::Relaxed);

                        let mut m = BTreeMap::new();
                        let mut nt = BTreeMap::new();
                        nt.insert("n_decoded".to_string(), json::Val::Num(n_decoded as f64));
                        nt.insert("n_remain".to_string(), json::Val::Num(n_remain as f64));
                        let mut tim = BTreeMap::new();
                        tim.insert("cache_n".to_string(), json::Val::Num(n_cache as f64));
                        tim.insert("prompt_n".to_string(), json::Val::Num(n_prompt.saturating_sub(n_cache) as f64));
                        tim.insert("prompt_ms".to_string(), json::Val::Num(prompt_ms));
                        tim.insert("prompt_per_second".to_string(), json::Val::Num(pp_tps));
                        tim.insert("predicted_n".to_string(), json::Val::Num(n_decoded as f64));
                        tim.insert("predicted_ms".to_string(), json::Val::Num(eval_ms));
                        tim.insert("predicted_per_second".to_string(), json::Val::Num(tg_tps));
                        tim.insert("draft_n".to_string(), json::Val::Num(draft_prop as f64));
                        tim.insert("draft_n_accepted".to_string(), json::Val::Num(draft_acc as f64));
                        let cks = ck_by_slot
                            .get(id)
                            .map(|v| v.iter().map(|&p| json::Val::Num(p as f64)).collect())
                            .unwrap_or_default();

                        m.insert("id".to_string(), json::Val::Num(id as f64));
                        m.insert("id_task".to_string(), json::Val::Num(live.id_task.load(Ordering::Relaxed) as f64));
                        m.insert("is_processing".to_string(), json::Val::Bool(live.busy.load(Ordering::Relaxed)));
                        m.insert("n_ctx".to_string(), json::Val::Num(n_ctx as f64));
                        m.insert("n_past".to_string(), json::Val::Num(n_past as f64));
                        m.insert("n_decoded".to_string(), json::Val::Num(n_decoded as f64));
                        m.insert("prompt_tokens".to_string(), json::Val::Num(n_prompt as f64));
                        m.insert("n_prompt_tokens".to_string(), json::Val::Num(n_prompt as f64));
                        m.insert("n_prompt_tokens_processed".to_string(), json::Val::Num(n_proc as f64));
                        m.insert("n_prompt_tokens_cache".to_string(), json::Val::Num(n_cache as f64));
                        m.insert("checkpoint_positions".to_string(), json::Val::Arr(cks));
                        m.insert("next_token".to_string(), json::Val::Arr(vec![json::Val::Obj(nt)]));
                        m.insert("timings".to_string(), json::Val::Obj(tim));
                        json::Val::Obj(m)
                    })
                    .collect();
                write_json_conn(&mut writer, 200, "OK", &json::Val::Arr(items), keep_alive);
            }
            ("GET", "/metrics") => {
                let busy = state.kv_pool.lock().unwrap().slots.iter().filter(|s| s.busy).count();
                let body = format!(
                    "# TYPE ferrum:prompt_tokens_total counter\n\
                     ferrum:prompt_tokens_total {}\n\
                     # TYPE ferrum:tokens_predicted_total counter\n\
                     ferrum:tokens_predicted_total {}\n\
                     # TYPE ferrum:requests_processing gauge\n\
                     ferrum:requests_processing {}\n\
                     # TYPE ferrum_prompt_tokens_total counter\n\
                     ferrum_prompt_tokens_total {}\n\
                     # TYPE ferrum_tokens_predicted_total counter\n\
                     ferrum_tokens_predicted_total {}\n\
                     # TYPE ferrum_requests_processing gauge\n\
                     ferrum_requests_processing {}\n\
                     # TYPE ferrum_requests_total counter\n\
                     ferrum_requests_total {}\n\
                     # TYPE ferrum_prefix_cache_hits_total counter\n\
                     ferrum_prefix_cache_hits_total {}\n",
                    state.total_prompt_tokens.load(Ordering::Relaxed),
                    state.total_gen_tokens.load(Ordering::Relaxed),
                    busy,
                    state.total_prompt_tokens.load(Ordering::Relaxed),
                    state.total_gen_tokens.load(Ordering::Relaxed),
                    busy,
                    state.total_requests.load(Ordering::Relaxed),
                    state.prefix_cache_hits.load(Ordering::Relaxed),
                );
                write_http_conn(&mut writer, 200, "OK", "text/plain; version=0.0.4", body.as_bytes(), keep_alive);
            }
            ("GET", "/v1/agent/status") => {
                let val = state
                    .active_agent_status
                    .lock()
                    .unwrap()
                    .clone()
                    .or_else(|| {
                        let base = state.agent_cfg_dir.clone().unwrap_or_else(|| std::path::PathBuf::from("."));
                        let p_new = base.join(".ferrum-harness").join("status.json");
                        let p_old = base.join(".qwen-harness").join("status.json");
                        let txt = std::fs::read_to_string(&p_new)
                            .or_else(|_| std::fs::read_to_string(&p_old))
                            .ok()?;
                        json::parse(&txt).ok()
                    })
                    .unwrap_or_else(|| {
                        json::parse(r#"{"state":"idle","phase":"idle","engine":"ferrum-agent-rs"}"#).unwrap()
                    });
                write_json_conn(&mut writer, 200, "OK", &val, keep_alive);
            }
            ("POST", "/v1/agent/run") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let task = v.get("task").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                if task.is_empty() {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"missing task"}}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                }
                let ws = v.get("workspace").and_then(|x| x.as_str());
                let cfg_dir_hint = state.agent_cfg_dir.as_ref().map(|p| {
                    let nf = p.join("ferrum-harness.json");
                    if nf.is_file() { nf } else { p.join("qwen-harness.json") }
                });
                let (mut cfg, cfg_dir) = crate::agent::load_agent_config(
                    cfg_dir_hint.as_deref().and_then(|p| p.to_str()),
                    ws,
                );
                let is_loopback = writer
                    .peer_addr()
                    .map(|a| a.ip().is_loopback())
                    .unwrap_or(false);
                if let Some(custom_cfg) = v.get("cfg") {
                    if state.api_key.is_some() || is_loopback {
                        crate::agent::deep_merge_json(&mut cfg, custom_cfg.clone());
                    } else {
                        write_http_conn(
                            &mut writer,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"error":{"message":"cfg override requires loopback or API key"}}"#,
                            keep_alive,
                        );
                        if close_after { return Ok(()); }
                        continue;
                    }
                }
                if let Some(qm) = v.get("quality").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    if let json::Val::Obj(ref mut cm) = cfg {
                        let mut q = cm.get("quality").cloned().unwrap_or(json::Val::Obj(BTreeMap::new()));
                        if let json::Val::Obj(ref mut qm_obj) = q {
                            qm_obj.insert("mode".to_string(), json::Val::Str(qm.to_string()));
                        }
                        cm.insert("quality".to_string(), q);
                    }
                }
                let task_id_opt = v.get("task_id").and_then(|x| match x {
                    json::Val::Str(s) if !s.is_empty() => Some(s.clone()),
                    json::Val::Num(n) if *n != 0.0 => Some(format!("{}", *n as i64)),
                    _ => None,
                });
                let mut sess = crate::agent::AgentSession::new(cfg, cfg_dir);
                sess.inprocess_server = Some(Arc::clone(&state));
                let req = crate::agent::RunRequest {
                    task,
                    context: v.get("context").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    header: v.get("header").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    task_id: task_id_opt,
                    title: v.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    think_override: v.get("think").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                    tier_override: v.get("tier").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                    adversarial_override: v.get("adversarial").and_then(|x| x.as_bool()),
                };
                match crate::agent::run_agent(&mut sess, &req) {
                    Ok((ans, sum)) => {
                        let mut out = BTreeMap::new();
                        out.insert("answer".to_string(), json::Val::Str(ans));
                        out.insert("summary".to_string(), sum);
                        write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(out), keep_alive);
                    }
                    Err(e) => {
                        let mut em = BTreeMap::new();
                        em.insert("message".to_string(), json::Val::Str(e));
                        let mut root = BTreeMap::new();
                        root.insert("error".to_string(), json::Val::Obj(em));
                        write_json_conn(&mut writer, 500, "Internal Server Error", &json::Val::Obj(root), keep_alive);
                    }
                }
            }
            ("POST", "/tokenize") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":"invalid json"}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let content = v.get("content").and_then(|x| x.as_str()).unwrap_or("");
                let add_special = v.get("add_special").and_then(|x| x.as_bool()).unwrap_or(false);
                let ids = state.model.tok.encode(content, add_special);
                let mut m = BTreeMap::new();
                m.insert("tokens".to_string(), json::Val::Arr(ids.into_iter().map(|i| json::Val::Num(i as f64)).collect()));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("POST", "/detokenize") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":"invalid json"}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let ids: Vec<u32> = v
                    .get("tokens")
                    .and_then(|x| x.as_arr())
                    .map(|arr| arr.iter().filter_map(|t| t.as_usize().map(|u| u as u32)).collect())
                    .unwrap_or_default();
                let mut m = BTreeMap::new();
                m.insert("content".to_string(), json::Val::Str(state.model.tok.decode(&ids)));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("POST", "/v1/completions") => {
                let streamed = handle_completion(&mut writer, &state, &body_str, false, keep_alive);
                if streamed {
                    close_after = true;
                }
            }
            ("POST", "/v1/chat/completions") => {
                let streamed = handle_completion(&mut writer, &state, &body_str, true, keep_alive);
                if streamed {
                    close_after = true;
                }
            }
            _ => {
                write_http_conn(&mut writer, 404, "Not Found", "application/json", br#"{"error":{"message":"not found"}}"#, keep_alive);
            }
        }
        if close_after {
            return Ok(());
        }
    }
}

fn parse_sampling(v: &json::Val, is_muse_glimmer: bool) -> SamplingParams {
    let mut sp = SamplingParams::default();
    if is_muse_glimmer {
        // Meta Muse Glimmer official calibrated defaults (`temp=1.0`, `top_p=0.95`, `top_k=64`).
        sp.temperature = 1.0;
        sp.top_k = 64;
        sp.top_p = 0.95;
    }
    if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) { sp.temperature = t as f32; }
    if let Some(k) = v.get("top_k").and_then(|x| x.as_usize()) { sp.top_k = k; }
    if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) { sp.top_p = p as f32; }
    if let Some(mp) = v.get("min_p").and_then(|x| x.as_f64()) { sp.min_p = mp as f32; }
    if let Some(rp) = v.get("repeat_penalty").and_then(|x| x.as_f64()) { sp.repeat_penalty = rp as f32; }
    if let Some(s) = v.get("seed").and_then(|x| x.as_i64()) { sp.seed = s as u64; }
    if let Some(mt) = v.get("max_tokens").or_else(|| v.get("max_completion_tokens")).or_else(|| v.get("n_predict")).and_then(|x| x.as_usize()) {
        sp.max_tokens = mt;
    }
    if let Some(rb) = v.get("reasoning_budget").and_then(|x| x.as_i64()) {
        sp.reasoning_budget = Some(rb);
    }
    if let Some(stops) = v.get("stop") {
        if let Some(s) = stops.as_str() {
            sp.stop.push(s.to_string());
        } else if let Some(arr) = stops.as_arr() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    sp.stop.push(s.to_string());
                }
            }
        }
    }
    sp
}

struct GenResult {
    text: String,
    prompt_n: usize,
    eval_n: usize,
    reuse_n: usize,
    prompt_ms: f64,
    eval_ms: f64,
    finish_reason: &'static str,
    draft_accepted: usize,
    draft_proposed: usize,
    use_gpu_stream: bool,
    slot_id: usize,
    slot_n_ctx: usize,
    n_past_end: usize,
    mtp_accept_ema: f32,
    checkpoint_positions: Vec<usize>,
}

fn build_ferrum_telemetry_json(g: &GenResult) -> json::Val {
    let mut t = BTreeMap::new();
    t.insert("slot_id".to_string(), json::Val::Num(g.slot_id as f64));
    t.insert("slot_n_ctx".to_string(), json::Val::Num(g.slot_n_ctx as f64));
    t.insert("n_past".to_string(), json::Val::Num(g.n_past_end as f64));
    t.insert(
        "free_kv_tokens".to_string(),
        json::Val::Num(g.slot_n_ctx.saturating_sub(g.n_past_end) as f64),
    );
    t.insert("reuse_n".to_string(), json::Val::Num(g.reuse_n as f64));
    t.insert("mtp_accept_ema".to_string(), json::Val::Num(g.mtp_accept_ema as f64));
    t.insert(
        "checkpoint_positions".to_string(),
        json::Val::Arr(g.checkpoint_positions.iter().map(|&p| json::Val::Num(p as f64)).collect()),
    );
    json::Val::Obj(t)
}

fn calc_pp_tps(prompt_n: usize, reuse_n: usize, prompt_ms: f64) -> f64 {
    let p_eval = prompt_n.saturating_sub(reuse_n);
    if p_eval > 0 && prompt_ms >= 0.05 {
        (p_eval as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    }
}

fn calc_ev_tps(eval_n: usize, eval_ms: f64, use_gpu_stream: bool) -> f64 {
    if use_gpu_stream {
        if eval_n >= 2 && eval_ms >= 0.5 {
            ((eval_n - 1) as f64) / (eval_ms / 1000.0)
        } else {
            0.0
        }
    } else if eval_n >= 1 {
        (eval_n as f64) / (eval_ms.max(0.05) / 1000.0)
    } else {
        0.0
    }
}

fn build_timings_json(g: &GenResult) -> json::Val {
    let mut timings = BTreeMap::new();
    timings.insert("cache_n".to_string(), json::Val::Num(g.reuse_n as f64));
    timings.insert("prompt_n".to_string(), json::Val::Num(g.prompt_n.saturating_sub(g.reuse_n) as f64));
    timings.insert("prompt_ms".to_string(), json::Val::Num(g.prompt_ms));
    timings.insert("prompt_per_second".to_string(), json::Val::Num(calc_pp_tps(g.prompt_n, g.reuse_n, g.prompt_ms)));
    timings.insert("predicted_n".to_string(), json::Val::Num(g.eval_n as f64));
    timings.insert("predicted_ms".to_string(), json::Val::Num(g.eval_ms));
    timings.insert("predicted_per_second".to_string(), json::Val::Num(calc_ev_tps(g.eval_n, g.eval_ms, g.use_gpu_stream)));
    timings.insert("draft_n".to_string(), json::Val::Num(g.draft_proposed as f64));
    timings.insert("draft_n_accepted".to_string(), json::Val::Num(g.draft_accepted as f64));
    json::Val::Obj(timings)
}

fn generate_for_prompt(
    state: &ServerState,
    prompt: &str,
    started_in_think: bool,
    params: &SamplingParams,
    slot_role: SlotRole,
    mut on_delta: Option<&mut dyn FnMut(&str)>,
) -> Result<GenResult, String> {
    let task_id = state.next_task_id.fetch_add(1, Ordering::Relaxed);
    state.total_requests.fetch_add(1, Ordering::Relaxed);

    let prompt_ids = state.encode_prompt_cached(prompt);
    let prompt_n = prompt_ids.len().max(1);
    let prompt_ids = if prompt_ids.is_empty() { vec![0] } else { prompt_ids };

    let (slot_id, reuse_n, sim) = {
        let mut pool = state.kv_pool.lock().unwrap();
        state.model.sync_kv_pool_before_acquire(&mut pool);
        let acq = pool
            .acquire_slot_with_role(&prompt_ids, slot_role)
            .ok_or_else(|| "all inference slots busy".to_string())?;
        state.model.notify_slot_acquired(acq.0, acq.1);
        acq
    };
    let f_keep = (reuse_n as f64) / (prompt_n.max(1) as f64);
    eprintln!("selected slot by LCP similarity, f_sim_best = {:.3}, f_keep = {:.3}", sim, f_keep);
    eprintln!("slot launch_slot_with_task: id {} | task {} | processing task", slot_id, task_id);

    // Move slot ownership temporarily out of mutex via index swap while keeping `n_ctx` and
    // lock-free `SlotLive` accurate for concurrent `/slots` polls.
    let live = Arc::clone(&state.slot_live[slot_id]);
    let t_prompt0 = Instant::now();
    let mut slot = {
        let mut pool = state.kv_pool.lock().unwrap();
        let slot_n_ctx = pool.slots[slot_id].n_ctx;
        let placeholder = crate::kv_cache::Slot::new(slot_id, slot_n_ctx, 0, 1, state.model.opts.ctk, state.model.opts.ctv, 0, 0, 0, false);
        let mut taken = std::mem::replace(&mut pool.slots[slot_id], placeholder);
        taken.id_task = task_id;
        taken.n_prompt_tokens = prompt_n;
        taken.n_prompt_tokens_cache = reuse_n;
        taken.n_decoded = 0;
        pool.slots[slot_id].busy = true;
        pool.slots[slot_id].id_task = task_id;
        pool.slots[slot_id].n_prompt_tokens = prompt_n;
        pool.slots[slot_id].n_prompt_tokens_cache = reuse_n;
        live.n_ctx.store(slot_n_ctx as u64, Ordering::Relaxed);
        live.id_task.store(task_id, Ordering::Relaxed);
        live.n_prompt_tokens.store(prompt_n as u64, Ordering::Relaxed);
        live.n_prompt_tokens_cache.store(reuse_n as u64, Ordering::Relaxed);
        live.n_prompt_tokens_processed.store(reuse_n as u64, Ordering::Relaxed);
        live.n_past.store(reuse_n as u64, Ordering::Relaxed);
        live.n_decoded.store(0, Ordering::Relaxed);
        live.n_remain.store(params.max_tokens as u64, Ordering::Relaxed);
        SlotLive::set_f64(&live.pp_tps_bits, 0.0);
        SlotLive::set_f64(&live.tg_tps_bits, 0.0);
        SlotLive::set_f64(&live.prompt_ms_bits, 0.0);
        SlotLive::set_f64(&live.eval_ms_bits, 0.0);
        live.draft_accepted.store(0, Ordering::Relaxed);
        live.draft_proposed.store(0, Ordering::Relaxed);
        live.busy.store(true, Ordering::Relaxed);
        taken
    };
    let use_gpu_stream = state.model.has_gpu_stream();
    let mut res = (|| {
        state.model.sync_gpu_slot_after_acquire(&slot, reuse_n);
        state.model.gpu_stream_reset_prof();
        let eval_slice = &prompt_ids[reuse_n..];
        let want_dflash = state.model.opts.spec_type == SpecType::DraftDFlash
            && state.model.has_gpu_dflash()
            && state.model.opts.spec_draft_n_max > 0;
        let want_mtp = !want_dflash
            && state.model.opts.spec_type == SpecType::DraftMtp
            && state.model.cfg.n_nextn_layers > 0
            && state.model.opts.spec_draft_n_max > 0;
        let want_ngram = !want_dflash
            && !want_mtp
            && state.model.opts.spec_draft_n_max > 0
            && matches!(state.model.opts.spec_type, SpecType::Ngram | SpecType::DraftMtp | SpecType::DraftDFlash);
        let is_greedy = params.temperature <= 1e-5;

        let (first_id_opt, first_topk, mut logits) = state.model.eval_tokens_prefill_with_params(
            &mut slot,
            eval_slice,
            Some(params),
            !is_greedy || !use_gpu_stream,
            use_gpu_stream && want_mtp,
        );
        let prompt_ms = t_prompt0.elapsed().as_secs_f64() * 1000.0;
        let pp_tps_done = calc_pp_tps(prompt_n, reuse_n, prompt_ms);
        live.n_prompt_tokens_processed.store(prompt_n as u64, Ordering::Relaxed);
        live.n_past.store(slot.n_past as u64, Ordering::Relaxed);
        SlotLive::set_f64(&live.prompt_ms_bits, prompt_ms);
        SlotLive::set_f64(&live.pp_tps_bits, pp_tps_done);

        let t_eval0 = Instant::now();
        let mut last_tg_log = t_eval0;
        let mut smooth_live_tg = 0.0f64;
        let mut tg_win: VecDeque<(Instant, usize)> = VecDeque::with_capacity(64);
        tg_win.push_back((t_eval0, 0));
        let mut record_live_gen = |n_dec: usize, n_past: usize, dp: usize, da: usize, is_rocm: bool| {
            let now = Instant::now();
            let eval_s = now.duration_since(t_eval0).as_secs_f64();
            let eval_ms = eval_s * 1000.0;
            let dec_since = if is_rocm { n_dec.saturating_sub(1) } else { n_dec };
            tg_win.push_back((now, dec_since));
            while tg_win.len() > 2 && now.duration_since(tg_win[0].0).as_secs_f64() > 2.0 {
                tg_win.pop_front();
            }
            // Guard against 1-step post-prefill micro-window spikes (e.g. 3 MTP tokens in 14 ms = 214 t/s).
            let ready = eval_s >= 0.12 || dec_since >= 8;
            let tg_overall = if ready && eval_s >= 0.02 && dec_since > 0 { dec_since as f64 / eval_s } else { 0.0 };
            let (t0_w, c0_w) = tg_win[0];
            let dt_w = now.duration_since(t0_w).as_secs_f64();
            let tg_win_rate = if ready && dt_w >= 0.18 && dec_since > c0_w {
                (dec_since - c0_w) as f64 / dt_w
            } else {
                tg_overall
            };
            if tg_win_rate > 0.0 {
                smooth_live_tg = if smooth_live_tg <= 0.0 {
                    tg_win_rate
                } else {
                    0.65 * tg_win_rate + 0.35 * smooth_live_tg
                };
            }
            live.n_decoded.store(n_dec as u64, Ordering::Relaxed);
            live.n_past.store(n_past as u64, Ordering::Relaxed);
            live.n_remain.store(params.max_tokens.saturating_sub(n_dec) as u64, Ordering::Relaxed);
            live.draft_proposed.store(dp as u64, Ordering::Relaxed);
            live.draft_accepted.store(da as u64, Ordering::Relaxed);
            SlotLive::set_f64(&live.eval_ms_bits, eval_ms);
            SlotLive::set_f64(&live.tg_tps_bits, if smooth_live_tg > 0.0 { smooth_live_tg } else { tg_overall });
            if now.duration_since(last_tg_log).as_secs_f64() >= 1.0 && tg_overall > 0.0 {
                last_tg_log = now;
                eprintln!(
                    "slot update_slots: id {} | task {} | n_gen = {}, tg = {:.2} t/s, tg_3s = {:.2} t/s",
                    slot_id, task_id, n_dec, tg_overall, if smooth_live_tg > 0.0 { smooth_live_tg } else { tg_overall }
                );
            }
        };

        let mut sampler = Sampler::new(params.seed);
        let is_muse = state.model.cfg.arch.is_muse_glimmer() || state.model.tok.eom_id.is_some();
        let (think_end_tok, mut close_seq) = if is_muse {
            (
                state.model.tok.eom_id,
                state.model.tok.encode("<|eom|><|start|>assistant ", false),
            )
        } else {
            (
                state.model.tok.think_end_id,
                state.model.tok.encode("\n</think>\n", false),
            )
        };
        if close_seq.is_empty() {
            if let Some(tid) = think_end_tok {
                close_seq.push(tid);
            }
        }
        let mut guard = ThinkingGuard::new(
            started_in_think,
            params.reasoning_budget,
            state.model.tok.think_start_id,
            think_end_tok,
            close_seq,
        );
        let mut history = prompt_ids.clone();
        let mut gen_ids = Vec::with_capacity(params.max_tokens.min(1024));
        let mut raw_text = String::new();
        let mut finish_reason = "length";
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;

        let max_gen = params.max_tokens;
        if use_gpu_stream {
            let mut cur_tok = if let Some(forced) = guard.next_forced() {
                forced
            } else if is_greedy {
                first_id_opt.unwrap_or(0)
            } else if !first_topk.is_empty() {
                sampler.sample_from_topk(&first_topk, params)
            } else {
                sampler.sample(&mut logits, &history, params)
            };
            let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
            let emit_tok = |tid: u32, utf8_dec: &mut crate::tokenizer::Utf8StreamDecoder, raw_text: &mut String, gen_ids: &mut Vec<u32>, history: &mut Vec<u32>, slot: &mut crate::kv_cache::Slot, guard: &mut ThinkingGuard, on_delta: &mut Option<&mut dyn FnMut(&str)>, finish_reason: &mut &str| -> bool {
                guard.observe(tid);
                if state.model.tok.is_stop(tid) {
                    *finish_reason = "stop";
                    return true;
                }
                let piece = utf8_dec.push_token(&state.model.tok, tid);
                if !piece.is_empty() {
                    raw_text.push_str(&piece);
                    if let Some(cb) = on_delta.as_deref_mut() {
                        cb(&piece);
                    }
                }
                gen_ids.push(tid);
                history.push(tid);
                slot.n_decoded += 1;
                if params.stop.iter().any(|s| !s.is_empty() && raw_text.ends_with(s)) {
                    for s in &params.stop {
                        if !s.is_empty() && raw_text.ends_with(s) {
                            let new_len = raw_text.len() - s.len();
                            raw_text.truncate(new_len);
                            break;
                        }
                    }
                    *finish_reason = "stop";
                    return true;
                }
                gen_ids.len() >= max_gen
            };
            if max_gen > 0 {
                let stop0 = emit_tok(cur_tok, &mut utf8_dec, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason);
                record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, true);
                if !stop0 {
                    while gen_ids.len() < max_gen && slot.n_past < slot.n_ctx {
                        if let Some(forced) = guard.next_forced() {
                            let _ = state.model.eval_single_sampled(&mut slot, cur_tok, &mut sampler, &history, params);
                            cur_tok = forced;
                            let stp = emit_tok(cur_tok, &mut utf8_dec, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason);
                            record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, true);
                            if stp {
                                break;
                            }
                            continue;
                        }
                        let step = if want_dflash {
                            state.model.gpu_dflash_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                state.model.opts.spec_draft_n_max,
                                &mut sampler,
                                &history,
                                params,
                            )
                        } else if want_mtp {
                            state.model.gpu_mtp_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                state.model.opts.spec_draft_n_max,
                                &mut sampler,
                                &history,
                                params,
                            )
                        } else if want_ngram {
                            state.model.gpu_ngram_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                state.model.opts.spec_draft_n_max,
                                &mut sampler,
                                &history,
                                params,
                            )
                        } else {
                            let no = state.model.eval_single_sampled(&mut slot, cur_tok, &mut sampler, &history, params);
                            Ok((0, 0, no.into_iter().collect()))
                        };
                        match step {
                            Ok((dp, da, out_toks)) => {
                                draft_proposed += dp;
                                draft_accepted += da;
                                let mut stop = false;
                                for &tid in &out_toks {
                                    cur_tok = tid;
                                    if emit_tok(tid, &mut utf8_dec, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason) {
                                        stop = true;
                                        break;
                                    }
                                }
                                record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, true);
                                if stop || out_toks.is_empty() {
                                    break;
                                }
                            }
                            Err(e) => {
                                eprintln!("ferrum-gpu-stream step error: {}", e);
                                break;
                            }
                        }
                    }
                }
            }
            let rem = utf8_dec.flush();
            if !rem.is_empty() {
                raw_text.push_str(&rem);
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(&rem);
                }
            }
            state.model.gpu_stream_print_prof(&format!("task={} gen={}", task_id, gen_ids.len()));
            let eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
            // Save both prompt-end (N-1) and post-gen recurrent checkpoints outside timing windows.
            state.model.save_prefill_checkpoint_from_mapped(&mut slot);
            state.model.save_slot_checkpoint_gpu(&mut slot);
            return Ok(GenResult {
                text: raw_text,
                prompt_n,
                eval_n: gen_ids.len(),
                reuse_n,
                prompt_ms,
                eval_ms,
                finish_reason,
                draft_accepted,
                draft_proposed,
                use_gpu_stream: true,
                slot_id,
                slot_n_ctx: slot.n_ctx,
                n_past_end: slot.n_past,
                mtp_accept_ema: slot.mtp_accept_ema,
                checkpoint_positions: slot.checkpoint_positions(),
            });
        }

        let mut utf8_dec_cpu = crate::tokenizer::Utf8StreamDecoder::default();
        while gen_ids.len() < max_gen && slot.n_past < slot.n_ctx {
            let next_id = if let Some(forced) = guard.next_forced() {
                forced
            } else {
                sampler.sample(&mut logits, &history, params)
            };
            guard.observe(next_id);

            if state.model.tok.is_stop(next_id) {
                finish_reason = "stop";
                break;
            }
            let piece = utf8_dec_cpu.push_token(&state.model.tok, next_id);
            if !piece.is_empty() {
                raw_text.push_str(&piece);
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(&piece);
                }
            }
            gen_ids.push(next_id);
            history.push(next_id);
            slot.n_decoded += 1;
            record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, false);

            if params.stop.iter().any(|s| !s.is_empty() && raw_text.ends_with(s)) {
                for s in &params.stop {
                    if !s.is_empty() && raw_text.ends_with(s) {
                        let new_len = raw_text.len() - s.len();
                        raw_text.truncate(new_len);
                        break;
                    }
                }
                finish_reason = "stop";
                break;
            }
            if gen_ids.len() >= max_gen || slot.n_past >= slot.n_ctx {
                break;
            }

            // Optional lossless speculative lookahead verification (true MTP nextn draft when present, else N-gram)
            logits = state.model.eval_tokens(&mut slot, &[next_id]);
            let use_ngram = state.model.opts.spec_type == SpecType::Ngram
                || (state.model.opts.spec_type == SpecType::DraftMtp && state.model.cfg.n_nextn_layers == 0);
            if (want_mtp || use_ngram) && state.model.opts.spec_draft_n_max > 0 {
                let drafts = if want_mtp {
                    let pos = slot.n_past.saturating_sub(1);
                    state
                        .model
                        .draft_mtp_token(&mut slot, next_id, pos)
                        .into_iter()
                        .collect::<Vec<_>>()
                } else {
                    state.model.propose_ngram_drafts(&history, state.model.opts.spec_draft_n_max)
                };
                for &d_tok in &drafts {
                    if gen_ids.len() >= max_gen || slot.n_past >= slot.n_ctx {
                        break;
                    }
                    draft_proposed += 1;
                    let argmax = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    if argmax == d_tok && params.temperature <= 1e-5 {
                        draft_accepted += 1;
                        guard.observe(d_tok);
                        if state.model.tok.is_stop(d_tok) {
                            finish_reason = "stop";
                            return Ok(GenResult {
                                text: raw_text,
                                prompt_n,
                                eval_n: gen_ids.len(),
                                reuse_n,
                                prompt_ms,
                                eval_ms: t_eval0.elapsed().as_secs_f64() * 1000.0,
                                finish_reason,
                                draft_accepted,
                                draft_proposed,
                                use_gpu_stream: false,
                                slot_id,
                                slot_n_ctx: slot.n_ctx,
                                n_past_end: slot.n_past,
                                mtp_accept_ema: slot.mtp_accept_ema,
                                checkpoint_positions: slot.checkpoint_positions(),
                            });
                        }
                        let dp = utf8_dec_cpu.push_token(&state.model.tok, d_tok);
                        if !dp.is_empty() {
                            raw_text.push_str(&dp);
                            if let Some(cb) = on_delta.as_deref_mut() {
                                cb(&dp);
                            }
                        }
                        gen_ids.push(d_tok);
                        history.push(d_tok);
                        slot.n_decoded += 1;
                        record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, false);
                        logits = state.model.eval_tokens(&mut slot, &[d_tok]);
                    } else {
                        break;
                    }
                }
            }
        }
        let rem_cpu = utf8_dec_cpu.flush();
        if !rem_cpu.is_empty() {
            raw_text.push_str(&rem_cpu);
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(&rem_cpu);
            }
        }
        let eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
        state.model.save_prefill_checkpoint_from_mapped(&mut slot);
        state.model.save_slot_checkpoint_gpu(&mut slot);
        Ok(GenResult {
            text: raw_text,
            prompt_n,
            eval_n: gen_ids.len(),
            reuse_n,
            prompt_ms,
            eval_ms,
            finish_reason,
            draft_accepted,
            draft_proposed,
            use_gpu_stream: false,
            slot_id,
            slot_n_ctx: slot.n_ctx,
            n_past_end: slot.n_past,
            mtp_accept_ema: slot.mtp_accept_ema,
            checkpoint_positions: slot.checkpoint_positions(),
        })
    })();

    // Print timing lines BEFORE `slot release` so log tailers see final stats first, and finalize `SlotLive`.
    let n_past_final = slot.n_past;
    let ck_final = slot.checkpoint_positions();
    let n_ctx_final = slot.n_ctx;
    if let Ok(ref mut g) = res {
        g.n_past_end = n_past_final;
        g.slot_n_ctx = n_ctx_final;
        g.checkpoint_positions = ck_final;
        state.total_prompt_tokens.fetch_add(g.prompt_n.saturating_sub(g.reuse_n) as u64, Ordering::Relaxed);
        state.total_gen_tokens.fetch_add(g.eval_n as u64, Ordering::Relaxed);
        let p_eval = g.prompt_n.saturating_sub(g.reuse_n);
        let pps = calc_pp_tps(g.prompt_n, g.reuse_n, g.prompt_ms);
        let eps = calc_ev_tps(g.eval_n, g.eval_ms, g.use_gpu_stream);
        live.n_prompt_tokens_processed.store(g.prompt_n as u64, Ordering::Relaxed);
        live.n_past.store(n_past_final as u64, Ordering::Relaxed);
        live.n_decoded.store(g.eval_n as u64, Ordering::Relaxed);
        live.n_remain.store(0, Ordering::Relaxed);
        live.draft_proposed.store(g.draft_proposed as u64, Ordering::Relaxed);
        live.draft_accepted.store(g.draft_accepted as u64, Ordering::Relaxed);
        SlotLive::set_f64(&live.prompt_ms_bits, g.prompt_ms);
        SlotLive::set_f64(&live.pp_tps_bits, pps);
        SlotLive::set_f64(&live.eval_ms_bits, g.eval_ms);
        SlotLive::set_f64(&live.tg_tps_bits, eps);
        eprintln!(
            "slot print_timing: id {} | task {} | prompt eval time = {:.2} ms / {} tokens ({:.2} tokens per second)",
            slot_id, task_id, g.prompt_ms, p_eval, pps
        );
        eprintln!(
            "slot print_timing: id {} | task {} | eval time = {:.2} ms / {} tokens ({:.2} tokens per second)",
            slot_id, task_id, g.eval_ms, g.eval_n, eps
        );
        eprintln!(
            "slot print_timing: id {} | task {} | total time = {:.2} ms / {} tokens",
            slot_id, task_id, g.prompt_ms + g.eval_ms, p_eval + g.eval_n
        );
        if g.draft_proposed > 0 {
            let acc = g.draft_accepted as f64 / g.draft_proposed as f64;
            let steps = (g.eval_n.saturating_sub(g.draft_accepted)).max(1);
            let mean_len = 1.0 + (g.draft_accepted as f64 / steps as f64);
            eprintln!(
                "slot print_timing: id {} | task {} | draft acceptance = {:.3} ({:4} accepted / {:4} generated), mean len = {:.2}",
                slot_id, task_id, acc, g.draft_accepted, g.draft_proposed, mean_len
            );
        }
    }

    // Restore slot, mark idle, and emit `slot release` last.
    {
        let mut pool = state.kv_pool.lock().unwrap();
        pool.clock = pool.clock.wrapping_add(1);
        slot.busy = false;
        slot.last_used_seq = pool.clock;
        pool.slots[slot_id] = slot;
        state.model.notify_slot_released(slot_id);
        live.busy.store(false, Ordering::Relaxed);
        eprintln!("slot release: id {} | task {} | stop processing: n_tokens = {}, truncated = 0", slot_id, task_id, n_past_final);
    }
    res
}

fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let max_len = s.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = s.len() - len;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return len;
        }
    }
    0
}

fn write_sse_delta(
    sock: &mut TcpStream,
    req_id: &str,
    model_name: &str,
    is_chat: bool,
    reasoning: Option<&str>,
    content: Option<&str>,
    tool_calls: Option<Vec<json::Val>>,
) {
    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    if is_chat {
        let mut delta = BTreeMap::new();
        if let Some(r) = reasoning {
            if !r.is_empty() {
                delta.insert("reasoning_content".to_string(), json::Val::Str(r.to_string()));
            }
        }
        if let Some(c) = content {
            if !c.is_empty() {
                delta.insert("content".to_string(), json::Val::Str(c.to_string()));
            }
        }
        if let Some(tcs) = tool_calls {
            delta.insert("tool_calls".to_string(), json::Val::Arr(tcs));
        }
        if delta.is_empty() {
            return;
        }
        choice.insert("delta".to_string(), json::Val::Obj(delta));
    } else {
        let txt = content.unwrap_or("");
        if txt.is_empty() {
            return;
        }
        choice.insert("text".to_string(), json::Val::Str(txt.to_string()));
    }
    choice.insert("finish_reason".to_string(), json::Val::Null);
    let mut chunk = BTreeMap::new();
    chunk.insert("id".to_string(), json::Val::Str(req_id.to_string()));
    chunk.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion.chunk" } else { "text_completion" }.to_string()));
    chunk.insert("created".to_string(), json::Val::Num(unix_now() as f64));
    chunk.insert("model".to_string(), json::Val::Str(model_name.to_string()));
    chunk.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    let line = format!("data: {}\n\n", json::Val::Obj(chunk).to_json());
    let _ = sock.write_all(line.as_bytes());
    let _ = sock.flush();
}

struct ChatSseSplitter {
    in_think: bool,
    in_tool_call: bool,
    strip_post_think_nl: bool,
    buf: String,
    tool_raw: String,
}

impl ChatSseSplitter {
    fn new(started_in_think: bool) -> Self {
        Self {
            in_think: started_in_think,
            in_tool_call: false,
            strip_post_think_nl: false,
            buf: String::new(),
            tool_raw: String::new(),
        }
    }

    fn push(&mut self, piece: &str, mut emit: impl FnMut(Option<&str>, Option<&str>)) {
        if self.in_tool_call {
            self.tool_raw.push_str(piece);
            return;
        }
        self.buf.push_str(piece);
        loop {
            if self.in_think {
                let end_th = self.buf.find("</think>").map(|p| (p, "</think>".len()));
                let end_eom = self.buf.find("<|eom|>").map(|p| (p, "<|eom|>".len()));
                let chosen = match (end_th, end_eom) {
                    (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                if let Some((pos, tlen)) = chosen {
                    if pos > 0 {
                        emit(Some(&self.buf[..pos]), None);
                    }
                    let rem = self.buf[pos + tlen..].to_string();
                    self.buf = rem;
                    self.in_think = false;
                    self.strip_post_think_nl = true;
                    continue;
                }
                let keep = partial_tag_suffix_len(&self.buf, "</think>")
                    .max(partial_tag_suffix_len(&self.buf, "<|eom|>"));
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    emit(Some(&self.buf[..emit_len]), None);
                    self.buf.drain(..emit_len);
                }
                break;
            }
            // Strip Muse Glimmer channel header `<|start|>assistant to=...<|message|>` between turns
            if let Some(st) = self.buf.find("<|start|>") {
                if st == 0 {
                    if let Some(mp) = self.buf.find("<|message|>") {
                        let hdr = self.buf[..mp].to_string();
                        self.buf.drain(..mp + "<|message|>".len());
                        if hdr.contains("to=self") {
                            self.in_think = true;
                        } else if !hdr.contains("to=user") && hdr.contains("to=") {
                            self.in_tool_call = true;
                            let rest = std::mem::take(&mut self.buf);
                            self.tool_raw.push_str(&rest);
                            break;
                        }
                        continue;
                    } else {
                        break; // wait for `<|message|>` to arrive
                    }
                }
            }
            if self.buf.starts_with("<|eom|>") {
                self.buf.drain(.."<|eom|>".len());
                continue;
            }
            if self.buf.starts_with("<|eot|>") {
                self.buf.drain(.."<|eot|>".len());
                continue;
            }
            if self.strip_post_think_nl {
                if self.buf.is_empty() {
                    break;
                }
                if self.buf.starts_with("\r\n") {
                    self.buf.drain(..2);
                    self.strip_post_think_nl = false;
                } else if self.buf.starts_with('\n') {
                    self.buf.drain(..1);
                    self.strip_post_think_nl = false;
                } else if self.buf == "\r" {
                    break;
                } else {
                    self.strip_post_think_nl = false;
                }
            }
            let th_pos = self.buf.find("<think>");
            let tc_pos = self
                .buf
                .find("<tool_call>")
                .into_iter()
                .chain(self.buf.find("<atem:function_calls>"))
                .chain(self.buf.find("<atem:invoke"))
                .min();
            match (th_pos, tc_pos) {
                (Some(tp), Some(cp)) if tp < cp => {
                    if tp > 0 {
                        emit(None, Some(&self.buf[..tp]));
                    }
                    self.buf.drain(..tp + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                (Some(tp), None) => {
                    if tp > 0 {
                        emit(None, Some(&self.buf[..tp]));
                    }
                    self.buf.drain(..tp + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                (_, Some(cp)) => {
                    if cp > 0 {
                        emit(None, Some(&self.buf[..cp]));
                    }
                    let rest = self.buf[cp..].to_string();
                    self.buf.clear();
                    self.tool_raw.push_str(&rest);
                    self.in_tool_call = true;
                    break;
                }
                (None, None) => {
                    let keep = partial_tag_suffix_len(&self.buf, "<think>")
                        .max(partial_tag_suffix_len(&self.buf, "<tool_call>"))
                        .max(partial_tag_suffix_len(&self.buf, "<atem:function_calls>"))
                        .max(partial_tag_suffix_len(&self.buf, "<atem:invoke"))
                        .max(partial_tag_suffix_len(&self.buf, "<|start|>"))
                        .max(partial_tag_suffix_len(&self.buf, "<|eom|>"))
                        .max(partial_tag_suffix_len(&self.buf, "<|eot|>"));
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        emit(None, Some(&self.buf[..emit_len]));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
            }
        }
    }

    fn finish(&mut self, mut emit: impl FnMut(Option<&str>, Option<&str>)) -> Vec<crate::chat::ToolCall> {
        if !self.buf.is_empty() {
            if self.in_think {
                emit(Some(&self.buf), None);
            } else if self.in_tool_call {
                self.tool_raw.push_str(&self.buf);
            } else {
                emit(None, Some(&self.buf));
            }
            self.buf.clear();
        }
        if self.tool_raw.is_empty() {
            Vec::new()
        } else {
            let (_, _, tcs) = extract_reasoning_and_tools(&self.tool_raw, false);
            tcs
        }
    }
}

/// Execute a non-streaming OpenAI chat/completion request directly in-process
/// with zero HTTP/TCP serialization overhead.
pub fn complete_chat_value(
    state: &ServerState,
    v: &json::Val,
    is_chat: bool,
) -> Result<json::Val, (u16, String)> {
    let params = parse_sampling(v, state.model.cfg.arch.is_muse_glimmer());
    let slot_role = SlotRole::parse(v.get("slot_role").and_then(|x| x.as_str()));

    let enable_thinking = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool());
    let effort = v
        .get("reasoning_effort")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .and_then(|x| x.as_str());

    let tool_choice_none = v
        .get("tool_choice")
        .and_then(|x| x.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let raw_tools = if tool_choice_none {
        None
    } else {
        v.get("tools").and_then(|x| x.as_arr())
    };
    let known_tools = collect_tool_names(raw_tools);

    let (prompt, started_in_think) = if is_chat {
        let msgs = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let has_im = state.model.tok.token_to_id.contains_key("<|im_start|>");
        let has_l3 = state.model.tok.token_to_id.contains_key("<|start_header_id|>");
        format_chat_prompt(
            &state.model.cfg.arch_str,
            has_im,
            has_l3,
            msgs,
            raw_tools,
            enable_thinking,
            effort,
            state.model.opts.preserve_thinking,
        )
    } else {
        (v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string(), false)
    };

    let model_name = primary_alias(&state.model.model_alias);
    let req_id = format!("ferrum-{}", unix_now());
    let gen = generate_for_prompt(state, &prompt, started_in_think, &params, slot_role, None)
        .map_err(|e| (503u16, e))?;

    let mut usage = BTreeMap::new();
    usage.insert("prompt_tokens".to_string(), json::Val::Num(gen.prompt_n as f64));
    usage.insert("completion_tokens".to_string(), json::Val::Num(gen.eval_n as f64));
    usage.insert("total_tokens".to_string(), json::Val::Num((gen.prompt_n + gen.eval_n) as f64));

    let timings_val = build_timings_json(&gen);
    let telemetry_val = build_ferrum_telemetry_json(&gen);

    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    if is_chat {
        let (reasoning, content, tcs) =
            extract_reasoning_and_tools_with_known(&gen.text, started_in_think, &known_tools);
        let mut msg = BTreeMap::new();
        msg.insert("role".to_string(), json::Val::Str("assistant".to_string()));
        msg.insert("content".to_string(), json::Val::Str(content));
        if !reasoning.is_empty() {
            msg.insert("reasoning_content".to_string(), json::Val::Str(reasoning));
        }
        let fr = if !tcs.is_empty() {
            msg.insert("tool_calls".to_string(), json::Val::Arr(tcs.iter().map(|t| t.to_openai_json()).collect()));
            "tool_calls"
        } else {
            gen.finish_reason
        };
        choice.insert("message".to_string(), json::Val::Obj(msg));
        choice.insert("finish_reason".to_string(), json::Val::Str(fr.to_string()));
    } else {
        choice.insert("text".to_string(), json::Val::Str(gen.text));
        choice.insert("finish_reason".to_string(), json::Val::Str(gen.finish_reason.to_string()));
    }

    let mut root = BTreeMap::new();
    root.insert("id".to_string(), json::Val::Str(req_id));
    root.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion" } else { "text_completion" }.to_string()));
    root.insert("created".to_string(), json::Val::Num(unix_now() as f64));
    root.insert("model".to_string(), json::Val::Str(model_name));
    root.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    root.insert("usage".to_string(), json::Val::Obj(usage));
    root.insert("timings".to_string(), timings_val);
    root.insert("ferrum_telemetry".to_string(), telemetry_val);
    Ok(json::Val::Obj(root))
}

/// Returns `true` if an SSE stream was sent and the connection must close.
fn handle_completion(writer: &mut TcpStream, state: &ServerState, body: &str, is_chat: bool, keep_alive: bool) -> bool {
    let Ok(v) = json::parse(body) else {
        write_http_conn(writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#, keep_alive);
        return false;
    };
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    if !stream {
        match complete_chat_value(state, &v, is_chat) {
            Ok(resp) => write_json_conn(writer, 200, "OK", &resp, keep_alive),
            Err((code, msg)) => {
                let mut em = BTreeMap::new();
                em.insert("message".to_string(), json::Val::Str(msg));
                let mut root = BTreeMap::new();
                root.insert("error".to_string(), json::Val::Obj(em));
                write_json_conn(writer, code, "Error", &json::Val::Obj(root), keep_alive);
            }
        }
        return false;
    }

    let include_usage = v
        .get("stream_options")
        .and_then(|s| s.get("include_usage"))
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let params = parse_sampling(&v, state.model.cfg.arch.is_muse_glimmer());
    let slot_role = SlotRole::parse(v.get("slot_role").and_then(|x| x.as_str()));

    let enable_thinking = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool());
    let effort = v
        .get("reasoning_effort")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .and_then(|x| x.as_str());

    let tool_choice_none = v
        .get("tool_choice")
        .and_then(|x| x.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let raw_tools = if tool_choice_none {
        None
    } else {
        v.get("tools").and_then(|x| x.as_arr())
    };
    let (prompt, started_in_think) = if is_chat {
        let msgs = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let has_im = state.model.tok.token_to_id.contains_key("<|im_start|>");
        let has_l3 = state.model.tok.token_to_id.contains_key("<|start_header_id|>");
        format_chat_prompt(
            &state.model.cfg.arch_str,
            has_im,
            has_l3,
            msgs,
            raw_tools,
            enable_thinking,
            effort,
            state.model.opts.preserve_thinking,
        )
    } else {
        (v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string(), false)
    };

    let model_name = primary_alias(&state.model.model_alias);
    let req_id = format!("ferrum-{}", unix_now());
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    let _ = writer.write_all(hdr.as_bytes());
    let _ = writer.flush();
    let mut sock_clone = writer.try_clone().ok();
    let mut splitter = ChatSseSplitter::new(started_in_think);
    let mut cb = |piece: &str| {
        if let Some(ref mut s) = sock_clone {
            if is_chat {
                splitter.push(piece, |r, c| {
                    write_sse_delta(s, &req_id, &model_name, true, r, c, None);
                });
            } else {
                write_sse_delta(s, &req_id, &model_name, false, None, Some(piece), None);
            }
        }
    };
    let gen = generate_for_prompt(state, &prompt, started_in_think, &params, slot_role, Some(&mut cb));
    let mut fr = gen.as_ref().map(|g| g.finish_reason).unwrap_or("stop");
    if is_chat {
        if let Some(ref mut s) = sock_clone {
            let tcs = splitter.finish(|r, c| {
                write_sse_delta(s, &req_id, &model_name, true, r, c, None);
            });
            if !tcs.is_empty() {
                let tc_vals: Vec<json::Val> = tcs
                    .iter()
                    .enumerate()
                    .map(|(idx, tc)| {
                        let mut fn_map = BTreeMap::new();
                        fn_map.insert("name".to_string(), json::Val::Str(tc.name.clone()));
                        fn_map.insert("arguments".to_string(), json::Val::Str(tc.arguments.clone()));
                        let mut obj = BTreeMap::new();
                        obj.insert("index".to_string(), json::Val::Num(idx as f64));
                        obj.insert("id".to_string(), json::Val::Str(tc.id.clone()));
                        obj.insert("type".to_string(), json::Val::Str("function".to_string()));
                        obj.insert("function".to_string(), json::Val::Obj(fn_map));
                        json::Val::Obj(obj)
                    })
                    .collect();
                write_sse_delta(s, &req_id, &model_name, true, None, None, Some(tc_vals));
                fr = "tool_calls";
            }
        }
    }
    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    if is_chat {
        choice.insert("delta".to_string(), json::Val::Obj(BTreeMap::new()));
    } else {
        choice.insert("text".to_string(), json::Val::Str(String::new()));
    }
    choice.insert("finish_reason".to_string(), json::Val::Str(fr.to_string()));
    let mut done = BTreeMap::new();
    done.insert("id".to_string(), json::Val::Str(req_id));
    done.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion.chunk" } else { "text_completion" }.to_string()));
    done.insert("created".to_string(), json::Val::Num(unix_now() as f64));
    done.insert("model".to_string(), json::Val::Str(model_name));
    done.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    if include_usage {
        if let Ok(ref g) = gen {
            let mut usage = BTreeMap::new();
            usage.insert("prompt_tokens".to_string(), json::Val::Num(g.prompt_n as f64));
            usage.insert("completion_tokens".to_string(), json::Val::Num(g.eval_n as f64));
            usage.insert("total_tokens".to_string(), json::Val::Num((g.prompt_n + g.eval_n) as f64));
            done.insert("usage".to_string(), json::Val::Obj(usage));
            done.insert("timings".to_string(), build_timings_json(g));
            done.insert("ferrum_telemetry".to_string(), build_ferrum_telemetry_json(g));
        }
    }
    let _ = writer.write_all(format!("data: {}\n\ndata: [DONE]\n\n", json::Val::Obj(done).to_json()).as_bytes());
    let _ = writer.flush();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::{BackendChoice, HybridEngine};
    use crate::model::{tests::build_mini_llama_gguf, LoadOptions};

    #[test]
    fn http_props_slots_and_chat_completions_json_and_sse() {
        let p = std::env::temp_dir().join("ferrum_srv_test.gguf");
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 2;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-mini,ferrum-alias".to_string())).unwrap());
        let srv = spawn_ephemeral_server(Arc::new(ServerState::new(model, None))).unwrap();

        let http_req = |raw: &str| -> String {
            let mut s = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };

        let models = http_req("GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(models.contains("\"id\":\"ferrum-mini\"") && models.contains("\"id\":\"ferrum-alias\""));

        let props = http_req("GET /props HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(props.contains("200 OK"));
        assert!(props.contains("\"model_alias\":\"ferrum-mini\""));
        assert!(props.contains("\"supports_per_request_thinking_budget\":true"));
        assert!(props.contains("\"kv_prefix_mutates_on_effort_change\":false"));

        let slots = http_req("GET /slots HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(slots.contains("\"id\":0") && slots.contains("\"id\":1") && slots.contains("\"n_prompt_tokens_processed\""));

        let body = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":4,"temperature":0,"reasoning_budget":2}"#;
        let resp = http_req(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body
        ));
        assert!(resp.contains("200 OK") && resp.contains("chat.completion") && resp.contains("\"timings\":"));
        assert!(resp.contains("\"prompt_per_second\":") && resp.contains("\"predicted_per_second\":"));

        let slots_after = http_req("GET /slots HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(slots_after.contains("\"n_ctx\":128") && slots_after.contains("\"n_decoded\":4"));
        assert!(slots_after.contains("\"timings\":") && slots_after.contains("\"prompt_per_second\":") && slots_after.contains("\"predicted_per_second\":"));

        let sbody = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":3,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}"#;
        let sresp = http_req(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sbody.len(), sbody
        ));
        assert!(sresp.contains("text/event-stream") && sresp.contains("\"usage\":") && sresp.contains("data: [DONE]"));

        // Verify incremental SSE splitting of reasoning_content vs content vs tool_calls across chunk boundaries
        let mut sp = ChatSseSplitter::new(true);
        let mut got_r = String::new();
        let mut got_c = String::new();
        for tok in ["plan", "ning</th", "ink>\n", "Hello", " <tool_", "call><function=ls></function></tool_call>"] {
            sp.push(tok, |r, c| {
                if let Some(rs) = r { got_r.push_str(rs); }
                if let Some(cs) = c { got_c.push_str(cs); }
            });
        }
        let tcs = sp.finish(|r, c| {
            if let Some(rs) = r { got_r.push_str(rs); }
            if let Some(cs) = c { got_c.push_str(cs); }
        });
        assert_eq!(got_r, "planning");
        assert_eq!(got_c, "Hello ");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "ls");
        assert!(resp.contains("\"ferrum_telemetry\":") && resp.contains("\"slot_id\":"));

        // Verify Keep-Alive reuses a single TCP connection across 3 consecutive requests!
        {
            let mut ka = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            ka.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            for i in 0..3 {
                let conn_hdr = if i == 2 { "close" } else { "keep-alive" };
                let req = format!("GET /health HTTP/1.1\r\nHost: x\r\nConnection: {}\r\n\r\n", conn_hdr);
                ka.write_all(req.as_bytes()).unwrap();
                let mut acc = Vec::new();
                let mut buf = [0u8; 512];
                loop {
                    let n = ka.read(&mut buf).unwrap();
                    if n == 0 { break; }
                    acc.extend_from_slice(&buf[..n]);
                    if let Some(he) = acc.windows(4).position(|w| w == b"\r\n\r\n") {
                        if acc.len() >= he + 4 + 15 {
                            break;
                        }
                    }
                }
                let txt = String::from_utf8_lossy(&acc);
                assert!(txt.contains("200 OK") && txt.contains("{\"status\":\"ok\"}"), "ka req {}: {}", i, txt);
            }
        }

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn prefix_token_cache_exact_match_and_no_agent_auth() {
        let p = std::env::temp_dir().join("ferrum_srv_cache_test.gguf");
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 2;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-sec".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(
            model,
            Some("fk-0123456789abcdef0123456789abcdef01234567".to_string()),
            true,
            None,
        ));

        let sys_pad = "tool_schema_padding ".repeat(20);
        let p1 = format!("<|im_start|>system\n{}\n<|im_end|>\n<|im_start|>user\nhello\n<|im_end|>\n", sys_pad);
        let p2 = format!("<|im_start|>system\n{}\n<|im_end|>\n<|im_start|>user\nworld!\n<|im_end|>\n", sys_pad);
        let e1 = st.encode_prompt_cached(&p1);
        let r1 = st.model.tok.encode(&p1, st.model.tok.add_bos);
        assert_eq!(e1, r1);
        assert_eq!(st.prefix_cache_hits.load(Ordering::Relaxed), 0);
        let e2 = st.encode_prompt_cached(&p2);
        let r2 = st.model.tok.encode(&p2, st.model.tok.add_bos);
        assert_eq!(e2, r2);
        assert_eq!(st.prefix_cache_hits.load(Ordering::Relaxed), 1);

        let srv = spawn_ephemeral_server(Arc::clone(&st)).unwrap();
        let http_req = |raw: &str| -> String {
            let mut s = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };
        let unauth = http_req("GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(unauth.contains("401 Unauthorized"));
        let auth_ok = http_req("GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer fk-0123456789abcdef0123456789abcdef01234567\r\nConnection: close\r\n\r\n");
        assert!(auth_ok.contains("200 OK"));
        let agent_off = http_req("GET /v1/agent/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer fk-0123456789abcdef0123456789abcdef01234567\r\nConnection: close\r\n\r\n");
        assert!(agent_off.contains("404 Not Found"));
        let ui_off = http_req("GET /ui HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(ui_off.contains("404 Not Found"));
        let _ = std::fs::remove_file(&p);
    }
}
