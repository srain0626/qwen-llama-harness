//! Multi-threaded `llama.cpp`-compatible HTTP/1.1 + SSE inference server.
//! Endpoints: `/health`, `/v1/models`, `/props`, `/slots`, `/metrics`,
//! `/tokenize`, `/detokenize`, `/v1/completions`, `/v1/chat/completions`.
//!
//! Advertises `supports_per_request_thinking_budget: true` and
//! `kv_prefix_mutates_on_effort_change: false` in `/props` because `ferrum` enforces
//! `reasoning_budget` at sampler level without mutating the system prompt!

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{extract_reasoning_and_tools, format_chat_prompt, json};
use crate::kv_cache::KvPool;
use crate::model::{Model, SpecType};
use crate::sampler::{Sampler, SamplingParams, ThinkingGuard};

pub struct ServerState {
    pub model: Arc<Model>,
    pub kv_pool: Mutex<KvPool>,
    pub api_key: Option<String>,
    pub next_task_id: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_gen_tokens: AtomicU64,
    pub total_requests: AtomicU64,
}

impl ServerState {
    pub fn new(model: Arc<Model>, api_key: Option<String>) -> Self {
        let kv_pool = Mutex::new(model.new_kv_pool());
        Self {
            model,
            kv_pool,
            api_key,
            next_task_id: AtomicU64::new(1),
            total_prompt_tokens: AtomicU64::new(0),
            total_gen_tokens: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
        }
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
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, reason, content_type, body.len()
    );
    let _ = sock.write_all(hdr.as_bytes());
    let _ = sock.write_all(body);
    let _ = sock.flush();
}

fn write_json(sock: &mut TcpStream, status: u16, reason: &str, val: &json::Val) {
    let s = val.to_json();
    write_http(sock, status, reason, "application/json", s.as_bytes());
}

fn handle_conn(sock: TcpStream, state: Arc<ServerState>) -> Result<(), String> {
    let mut reader = BufReader::new(sock.try_clone().map_err(|e| e.to_string())?);
    let mut writer = sock;

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        write_http(&mut writer, 400, "Bad Request", "text/plain", b"bad request line");
        return Ok(());
    }
    let method = parts[0];
    let raw_path = parts[1];
    let path = raw_path.split('?').next().unwrap_or(raw_path);

    let mut content_len = 0usize;
    let mut auth_hdr = String::new();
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
            }
        }
    }

    if method == "OPTIONS" {
        let hdr = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
        let _ = writer.write_all(hdr.as_bytes());
        return Ok(());
    }

    if path == "/health" {
        write_http(&mut writer, 200, "OK", "application/json", br#"{"status":"ok"}"#);
        return Ok(());
    }

    if let Some(expected_key) = &state.api_key {
        let got = auth_hdr.strip_prefix("Bearer ").unwrap_or(&auth_hdr);
        if got != expected_key {
            write_http(&mut writer, 401, "Unauthorized", "application/json", br#"{"error":{"message":"invalid api key"}}"#);
            return Ok(());
        }
    }

    let mut body_bytes = vec![0u8; content_len.min(16 * 1024 * 1024)];
    if !body_bytes.is_empty() {
        reader.read_exact(&mut body_bytes).map_err(|e| e.to_string())?;
    }
    let body_str = String::from_utf8_lossy(&body_bytes);

    match (method, path) {
        ("GET", "/v1/models") => {
            let mut m = BTreeMap::new();
            m.insert("id".to_string(), json::Val::Str(state.model.model_alias.clone()));
            m.insert("object".to_string(), json::Val::Str("model".to_string()));
            m.insert("owned_by".to_string(), json::Val::Str("ferrum".to_string()));
            let mut root = BTreeMap::new();
            root.insert("object".to_string(), json::Val::Str("list".to_string()));
            root.insert("data".to_string(), json::Val::Arr(vec![json::Val::Obj(m)]));
            write_json(&mut writer, 200, "OK", &json::Val::Obj(root));
        }
        ("GET", "/props") => {
            let mut caps = BTreeMap::new();
            caps.insert("supports_tools".to_string(), json::Val::Bool(true));
            caps.insert("supports_reasoning_effort".to_string(), json::Val::Bool(true));
            caps.insert("supports_per_request_thinking_budget".to_string(), json::Val::Bool(true));
            caps.insert("kv_prefix_mutates_on_effort_change".to_string(), json::Val::Bool(false));

            let mut dgs = BTreeMap::new();
            dgs.insert("n_ctx".to_string(), json::Val::Num(state.model.opts.n_ctx as f64));
            let mut root = BTreeMap::new();
            root.insert("default_generation_settings".to_string(), json::Val::Obj(dgs));
            root.insert("total_slots".to_string(), json::Val::Num(state.model.opts.n_slots as f64));
            root.insert("model_path".to_string(), json::Val::Str(state.model.gguf.path.to_string_lossy().into_owned()));
            root.insert("model_alias".to_string(), json::Val::Str(state.model.model_alias.clone()));
            root.insert("ferrum_backend".to_string(), json::Val::Str(state.model.engine.summary()));
            root.insert("ferrum_gpu_mb".to_string(), json::Val::Num((state.model.gpu_bytes_uploaded / (1024 * 1024)) as f64));
            root.insert("ferrum_cpu_mb".to_string(), json::Val::Num((state.model.cpu_bytes_resident / (1024 * 1024)) as f64));
            root.insert("supports_reasoning_effort".to_string(), json::Val::Bool(true));
            root.insert(
                "reasoning_effort_levels".to_string(),
                json::Val::Arr(vec![
                    json::Val::Str("low".to_string()),
                    json::Val::Str("high".to_string()),
                    json::Val::Str("xhigh".to_string()),
                ]),
            );
            root.insert("supports_per_request_thinking_budget".to_string(), json::Val::Bool(true));
            root.insert("kv_prefix_mutates_on_effort_change".to_string(), json::Val::Bool(false));
            root.insert("chat_template_caps".to_string(), json::Val::Obj(caps));
            write_json(&mut writer, 200, "OK", &json::Val::Obj(root));
        }
        ("GET", "/slots") => {
            let pool = state.kv_pool.lock().unwrap();
            let items: Vec<json::Val> = pool
                .slots
                .iter()
                .map(|s| {
                    let mut m = BTreeMap::new();
                    m.insert("id".to_string(), json::Val::Num(s.id as f64));
                    m.insert("is_processing".to_string(), json::Val::Bool(s.busy));
                    m.insert("n_ctx".to_string(), json::Val::Num(s.n_ctx as f64));
                    m.insert("n_past".to_string(), json::Val::Num(s.n_past as f64));
                    m.insert("n_decoded".to_string(), json::Val::Num(s.n_decoded as f64));
                    m.insert("prompt_tokens".to_string(), json::Val::Num(s.tokens.len() as f64));
                    json::Val::Obj(m)
                })
                .collect();
            write_json(&mut writer, 200, "OK", &json::Val::Arr(items));
        }
        ("GET", "/metrics") => {
            let busy = state.kv_pool.lock().unwrap().slots.iter().filter(|s| s.busy).count();
            let body = format!(
                "# TYPE llamacpp:prompt_tokens_total counter\n\
                 llamacpp:prompt_tokens_total {}\n\
                 # TYPE llamacpp:tokens_predicted_total counter\n\
                 llamacpp:tokens_predicted_total {}\n\
                 # TYPE llamacpp:requests_processing gauge\n\
                 llamacpp:requests_processing {}\n\
                 # TYPE ferrum_requests_total counter\n\
                 ferrum_requests_total {}\n",
                state.total_prompt_tokens.load(Ordering::Relaxed),
                state.total_gen_tokens.load(Ordering::Relaxed),
                busy,
                state.total_requests.load(Ordering::Relaxed),
            );
            write_http(&mut writer, 200, "OK", "text/plain; version=0.0.4", body.as_bytes());
        }
        ("POST", "/tokenize") => {
            let Ok(v) = json::parse(&body_str) else {
                write_http(&mut writer, 400, "Bad Request", "application/json", br#"{"error":"invalid json"}"#);
                return Ok(());
            };
            let content = v.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let add_special = v.get("add_special").and_then(|x| x.as_bool()).unwrap_or(false);
            let ids = state.model.tok.encode(content, add_special);
            let mut m = BTreeMap::new();
            m.insert("tokens".to_string(), json::Val::Arr(ids.into_iter().map(|i| json::Val::Num(i as f64)).collect()));
            write_json(&mut writer, 200, "OK", &json::Val::Obj(m));
        }
        ("POST", "/detokenize") => {
            let Ok(v) = json::parse(&body_str) else {
                write_http(&mut writer, 400, "Bad Request", "application/json", br#"{"error":"invalid json"}"#);
                return Ok(());
            };
            let ids: Vec<u32> = v
                .get("tokens")
                .and_then(|x| x.as_arr())
                .map(|arr| arr.iter().filter_map(|t| t.as_usize().map(|u| u as u32)).collect())
                .unwrap_or_default();
            let mut m = BTreeMap::new();
            m.insert("content".to_string(), json::Val::Str(state.model.tok.decode(&ids)));
            write_json(&mut writer, 200, "OK", &json::Val::Obj(m));
        }
        ("POST", "/v1/completions") => handle_completion(&mut writer, &state, &body_str, false),
        ("POST", "/v1/chat/completions") => handle_completion(&mut writer, &state, &body_str, true),
        _ => {
            write_http(&mut writer, 404, "Not Found", "application/json", br#"{"error":{"message":"not found"}}"#);
        }
    }
    Ok(())
}

fn parse_sampling(v: &json::Val) -> SamplingParams {
    let mut sp = SamplingParams::default();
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
}

fn generate_for_prompt(
    state: &ServerState,
    prompt: &str,
    started_in_think: bool,
    params: &SamplingParams,
    mut on_delta: Option<&mut dyn FnMut(&str)>,
) -> Result<GenResult, String> {
    let task_id = state.next_task_id.fetch_add(1, Ordering::Relaxed);
    state.total_requests.fetch_add(1, Ordering::Relaxed);

    let prompt_ids = state.model.tok.encode(prompt, state.model.tok.add_bos);
    let prompt_n = prompt_ids.len().max(1);
    let prompt_ids = if prompt_ids.is_empty() { vec![0] } else { prompt_ids };

    let (slot_id, reuse_n, sim) = {
        let mut pool = state.kv_pool.lock().unwrap();
        pool.acquire_slot(&prompt_ids)
            .ok_or_else(|| "all inference slots busy".to_string())?
    };
    eprintln!("slot select: slot {} | task {} | LCP similarity {:.3}", slot_id, task_id, sim);

    // Move slot ownership temporarily out of mutex? Wait: borrow inside scoped block safely via
    // index swap so other slots stay inspectable by `/slots` during generation.
    let t_prompt0 = Instant::now();
    let mut slot = {
        let mut pool = state.kv_pool.lock().unwrap();
        std::mem::replace(
            &mut pool.slots[slot_id],
            crate::kv_cache::Slot::new(slot_id, 1, 0, 1, state.model.opts.ctk, state.model.opts.ctv, 0, 0, 0, false),
        )
    };
    let res = (|| {
        state.model.sync_gpu_slot_after_acquire(&slot, reuse_n);
        state.model.rocm_qwen4_reset_prof();
        let eval_slice = &prompt_ids[reuse_n..];
        let want_mtp = state.model.opts.spec_type == SpecType::DraftMtp
            && state.model.cfg.n_nextn_layers > 0
            && state.model.opts.spec_draft_n_max > 0;
        let is_greedy = params.temperature <= 1e-5;
        let use_rocm_fast = state.model.has_rocm_qwen4() && is_greedy;

        let (first_id_opt, mut logits) = state.model.eval_tokens_prefill(
            &mut slot,
            eval_slice,
            !use_rocm_fast,
            use_rocm_fast && want_mtp,
        );
        let prompt_ms = t_prompt0.elapsed().as_secs_f64() * 1000.0;

        let t_eval0 = Instant::now();
        let mut sampler = Sampler::new(params.seed);
        let close_seq = if let Some(tid) = state.model.tok.think_end_id {
            vec![tid]
        } else {
            state.model.tok.encode("\n</think>\n", false)
        };
        let mut guard = ThinkingGuard::new(
            started_in_think,
            params.reasoning_budget,
            state.model.tok.think_start_id,
            state.model.tok.think_end_id,
            close_seq,
        );
        let mut history = prompt_ids.clone();
        let mut gen_ids = Vec::with_capacity(params.max_tokens.min(1024));
        let mut raw_text = String::new();
        let mut finish_reason = "length";
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;

        let max_gen = params.max_tokens;
        if use_rocm_fast {
            let mut cur_tok = if let Some(forced) = guard.next_forced() {
                forced
            } else {
                first_id_opt.unwrap_or(0)
            };
            let emit_tok = |tid: u32, raw_text: &mut String, gen_ids: &mut Vec<u32>, history: &mut Vec<u32>, slot: &mut crate::kv_cache::Slot, guard: &mut ThinkingGuard, on_delta: &mut Option<&mut dyn FnMut(&str)>, finish_reason: &mut &str| -> bool {
                guard.observe(tid);
                if state.model.tok.is_stop(tid) {
                    *finish_reason = "stop";
                    return true;
                }
                let piece = state.model.tok.decode_token(tid);
                raw_text.push_str(&piece);
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(&piece);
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
            if max_gen > 0 && !emit_tok(cur_tok, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason) {
                while gen_ids.len() < max_gen && slot.n_past < slot.n_ctx {
                    if let Some(forced) = guard.next_forced() {
                        let _ = state.model.eval_single_argmax(&mut slot, cur_tok);
                        cur_tok = forced;
                        if emit_tok(cur_tok, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason) {
                            break;
                        }
                        continue;
                    }
                    let step = if want_mtp {
                        state.model.rocm_mtp_step(&mut slot, cur_tok, state.model.opts.spec_draft_n_max)
                    } else {
                        let (no, _) = state.model.eval_single_argmax(&mut slot, cur_tok);
                        Ok((0, 0, no.into_iter().collect()))
                    };
                    match step {
                        Ok((dp, da, out_toks)) => {
                            draft_proposed += dp;
                            draft_accepted += da;
                            let mut stop = false;
                            for &tid in &out_toks {
                                cur_tok = tid;
                                if emit_tok(tid, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason) {
                                    stop = true;
                                    break;
                                }
                            }
                            if stop || out_toks.is_empty() {
                                break;
                            }
                        }
                        Err(e) => {
                            eprintln!("ferrum-rocm-qwen4 step error: {}", e);
                            break;
                        }
                    }
                }
            }
            state.model.rocm_qwen4_print_prof(&format!("task={} gen={}", task_id, gen_ids.len()));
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
            });
        }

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
            let piece = state.model.tok.decode_token(next_id);
            raw_text.push_str(&piece);
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(&piece);
            }
            gen_ids.push(next_id);
            history.push(next_id);
            slot.n_decoded += 1;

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
                            });
                        }
                        let dp = state.model.tok.decode_token(d_tok);
                        raw_text.push_str(&dp);
                        if let Some(cb) = on_delta.as_deref_mut() {
                            cb(&dp);
                        }
                        gen_ids.push(d_tok);
                        history.push(d_tok);
                        slot.n_decoded += 1;
                        logits = state.model.eval_tokens(&mut slot, &[d_tok]);
                    } else {
                        break;
                    }
                }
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
        })
    })();

    // Restore slot and mark idle
    {
        let mut pool = state.kv_pool.lock().unwrap();
        let n_past = slot.n_past;
        slot.busy = false;
        pool.slots[slot_id] = slot;
        eprintln!("slot release: id {} | task {} | n_past = {}", slot_id, task_id, n_past);
    }

    if let Ok(ref g) = res {
        state.total_prompt_tokens.fetch_add(g.prompt_n.saturating_sub(g.reuse_n) as u64, Ordering::Relaxed);
        state.total_gen_tokens.fetch_add(g.eval_n as u64, Ordering::Relaxed);
        let p_eval = g.prompt_n.saturating_sub(g.reuse_n).max(1);
        let pps = (p_eval as f64) / (g.prompt_ms.max(0.001) / 1000.0);
        let eps = (g.eval_n.max(1) as f64) / (g.eval_ms.max(0.001) / 1000.0);
        eprintln!(
            "slot print_timing: id {} | task {} | prompt eval time = {:.2} ms / {} tokens ({:.2} tokens per second) | eval time = {:.2} ms / {} tokens ({:.2} tokens per second) | total time = {:.2} ms",
            slot_id, task_id, g.prompt_ms, p_eval, pps, g.eval_ms, g.eval_n, eps, g.prompt_ms + g.eval_ms
        );
    }
    res
}

fn handle_completion(writer: &mut TcpStream, state: &ServerState, body: &str, is_chat: bool) {
    let Ok(v) = json::parse(body) else {
        write_http(writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#);
        return;
    };
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let params = parse_sampling(&v);

    let enable_thinking = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool());
    let effort = v
        .get("reasoning_effort")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .and_then(|x| x.as_str());

    let (prompt, started_in_think) = if is_chat {
        let msgs = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let tools = v.get("tools").and_then(|x| x.as_arr());
        let has_im = state.model.tok.token_to_id.contains_key("<|im_start|>");
        let has_l3 = state.model.tok.token_to_id.contains_key("<|start_header_id|>");
        let p = format_chat_prompt(&state.model.cfg.arch_str, has_im, has_l3, msgs, tools, enable_thinking, effort);
        (p, enable_thinking == Some(true))
    } else {
        (v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string(), false)
    };

    let req_id = format!("ferrum-{}", unix_now());
    if stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        let _ = writer.write_all(hdr.as_bytes());
        let _ = writer.flush();
        let model_name = state.model.model_alias.clone();
        let mut sock_clone = writer.try_clone().ok();
        let mut cb = |piece: &str| {
            if let Some(ref mut s) = sock_clone {
                let mut delta = BTreeMap::new();
                let mut choice = BTreeMap::new();
                if is_chat {
                    delta.insert("content".to_string(), json::Val::Str(piece.to_string()));
                    choice.insert("delta".to_string(), json::Val::Obj(delta));
                } else {
                    choice.insert("text".to_string(), json::Val::Str(piece.to_string()));
                }
                choice.insert("index".to_string(), json::Val::Num(0.0));
                choice.insert("finish_reason".to_string(), json::Val::Null);
                let mut chunk = BTreeMap::new();
                chunk.insert("id".to_string(), json::Val::Str(req_id.clone()));
                chunk.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion.chunk" } else { "text_completion" }.to_string()));
                chunk.insert("created".to_string(), json::Val::Num(unix_now() as f64));
                chunk.insert("model".to_string(), json::Val::Str(model_name.clone()));
                chunk.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
                let line = format!("data: {}\n\n", json::Val::Obj(chunk).to_json());
                let _ = s.write_all(line.as_bytes());
                let _ = s.flush();
            }
        };
        let gen = generate_for_prompt(state, &prompt, started_in_think, &params, Some(&mut cb));
        let fr = gen.as_ref().map(|g| g.finish_reason).unwrap_or("stop");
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
        done.insert("model".to_string(), json::Val::Str(state.model.model_alias.clone()));
        done.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
        let _ = writer.write_all(format!("data: {}\n\ndata: [DONE]\n\n", json::Val::Obj(done).to_json()).as_bytes());
        let _ = writer.flush();
        return;
    }

    let gen = match generate_for_prompt(state, &prompt, started_in_think, &params, None) {
        Ok(g) => g,
        Err(e) => {
            let mut em = BTreeMap::new();
            em.insert("message".to_string(), json::Val::Str(e));
            let mut root = BTreeMap::new();
            root.insert("error".to_string(), json::Val::Obj(em));
            write_json(writer, 503, "Service Unavailable", &json::Val::Obj(root));
            return;
        }
    };

    let mut usage = BTreeMap::new();
    usage.insert("prompt_tokens".to_string(), json::Val::Num(gen.prompt_n as f64));
    usage.insert("completion_tokens".to_string(), json::Val::Num(gen.eval_n as f64));
    usage.insert("total_tokens".to_string(), json::Val::Num((gen.prompt_n + gen.eval_n) as f64));

    let mut timings = BTreeMap::new();
    timings.insert("cache_n".to_string(), json::Val::Num(gen.reuse_n as f64));
    timings.insert("prompt_n".to_string(), json::Val::Num(gen.prompt_n.saturating_sub(gen.reuse_n) as f64));
    timings.insert("prompt_ms".to_string(), json::Val::Num(gen.prompt_ms));
    timings.insert("predicted_n".to_string(), json::Val::Num(gen.eval_n as f64));
    timings.insert("predicted_ms".to_string(), json::Val::Num(gen.eval_ms));
    timings.insert(
        "predicted_per_second".to_string(),
        json::Val::Num((gen.eval_n as f64) / (gen.eval_ms.max(0.001) / 1000.0)),
    );
    timings.insert("draft_n".to_string(), json::Val::Num(gen.draft_proposed as f64));
    timings.insert("draft_n_accepted".to_string(), json::Val::Num(gen.draft_accepted as f64));

    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    if is_chat {
        let (reasoning, content, tcs) = extract_reasoning_and_tools(&gen.text, started_in_think);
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
    root.insert("model".to_string(), json::Val::Str(state.model.model_alias.clone()));
    root.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    root.insert("usage".to_string(), json::Val::Obj(usage));
    root.insert("timings".to_string(), json::Val::Obj(timings));
    write_json(writer, 200, "OK", &json::Val::Obj(root));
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
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-mini".to_string())).unwrap());
        let srv = spawn_ephemeral_server(Arc::new(ServerState::new(model, None))).unwrap();

        let http_req = |raw: &str| -> String {
            let mut s = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };

        let props = http_req("GET /props HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(props.contains("200 OK"));
        assert!(props.contains("\"supports_per_request_thinking_budget\":true"));
        assert!(props.contains("\"kv_prefix_mutates_on_effort_change\":false"));

        let slots = http_req("GET /slots HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(slots.contains("\"id\":0") && slots.contains("\"id\":1"));

        let body = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":4,"temperature":0,"reasoning_budget":2}"#;
        let resp = http_req(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body
        ));
        assert!(resp.contains("200 OK") && resp.contains("chat.completion") && resp.contains("\"timings\":"));

        let sbody = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":3,"temperature":0,"stream":true}"#;
        let sresp = http_req(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sbody.len(), sbody
        ));
        assert!(sresp.contains("text/event-stream") && sresp.contains("data: [DONE]"));

        let _ = std::fs::remove_file(&p);
    }
}
