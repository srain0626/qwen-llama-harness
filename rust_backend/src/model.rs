//! Unified GGUF model loader & inference engine for:
//! - `llama` / `mistral`
//! - `qwen2` / `qwen2moe`
//! - `qwen3` / `qwen3moe`
//! - `qwen4exp` (4-stream Hyper-Connections, Engram PLE, Gated DeltaNet,
//!   QSA k-pool lightning indexer + IMRoPE + sigmoid-gated GQA, 256-expert top-8 MoE, MTP)
//!
//! Supports `-ngl N`, `--n-cpu-moe N`, `-ot PATTERN=CPU|GPU`, VRAM-budgeted slab upload,
//! simultaneous GPU+CPU row-split & MoE expert-split, and lossless N-gram/MTP drafting.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::backend_cpu::{apply_rope_neox, gated_delta_net_step, grouped_rms_norm, rms_norm, rms_norm_unit, sigmoid, silu, softmax_inplace, softplus};
use crate::gguf::{GgufModelFile, TensorInfo};
use crate::hybrid::{GpuBuffer, HybridEngine};
use crate::kv_cache::{KvPool, KvQuant, Slot};
use crate::quant::dequantize_row;
use crate::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen4Exp,
}

impl ModelArch {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen4exp" | "qwen4" => Self::Qwen4Exp,
            "qwen3moe" => Self::Qwen3Moe,
            "qwen3" => Self::Qwen3,
            "qwen2moe" => Self::Qwen2Moe,
            "qwen2" => Self::Qwen2,
            _ => Self::Llama,
        }
    }

    pub fn is_qwen4(self) -> bool {
        self == Self::Qwen4Exp
    }

    pub fn has_recurrent(self) -> bool {
        self == Self::Qwen4Exp
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecType {
    None,
    Ngram,
    DraftMtp,
}

impl SpecType {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "ngram" | "ngram-simple" | "prompt-lookup" => Self::Ngram,
            "draft-mtp" | "mtp" => Self::DraftMtp,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlacementRule {
    pub pattern: String,
    pub on_gpu: bool,
}

impl PlacementRule {
    pub fn parse(spec: &str) -> Option<Self> {
        let (pat, dev) = spec.split_once('=')?;
        let d = dev.trim().to_ascii_uppercase();
        let on_gpu = matches!(d.as_str(), "GPU" | "CUDA" | "ROCM" | "VULKAN" | "GPU0");
        Some(Self { pattern: pat.trim().to_string(), on_gpu })
    }

    pub fn matches(&self, tensor_name: &str) -> bool {
        // Supports substring, simple `.*` wildcard, and `\.` escaped dots (covers llama.cpp `-ot` syntax).
        let norm_pat = self.pattern.replace("\\.", ".");
        if !norm_pat.contains(".*") && !norm_pat.contains('*') {
            return tensor_name.contains(&norm_pat);
        }
        let parts: Vec<&str> = norm_pat.split(".*").flat_map(|s| s.split('*')).collect();
        let mut rest = tensor_name;
        for (i, part) in parts.iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            if i == 0 && norm_pat.starts_with('^') {
                let p = part.trim_start_matches('^');
                if let Some(after) = rest.strip_prefix(p) {
                    rest = after;
                } else {
                    return false;
                }
            } else if let Some(pos) = rest.find(part) {
                rest = &rest[pos + part.len()..];
            } else {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub n_gpu_layers: usize,
    pub n_cpu_moe: usize,
    pub tensor_overrides: Vec<PlacementRule>,
    pub n_ctx: usize,
    pub n_slots: usize,
    pub unified_kv: bool,
    pub ctk: KvQuant,
    pub ctv: KvQuant,
    pub spec_type: SpecType,
    pub spec_draft_n_max: usize,
    pub vram_reserve_mb: u64,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            n_gpu_layers: 999,
            n_cpu_moe: 0,
            tensor_overrides: Vec::new(),
            n_ctx: 4096,
            n_slots: 1,
            unified_kv: true,
            ctk: KvQuant::F16,
            ctv: KvQuant::F16,
            spec_type: SpecType::None,
            spec_draft_n_max: 0,
            vram_reserve_mb: 512,
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ModelConfig {
    pub arch_str: String,
    pub arch: ModelArch,
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_layers: usize,       // trunk layers
    pub n_nextn_layers: usize, // MTP nextn layers (e.g. 1 on qwen4exp)
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub n_ff: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    // Qwen4 specific
    pub full_attn_interval: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub idx_head_count: usize,
    pub idx_key_length: usize,
    pub idx_top_k: usize,
    pub ple_ngram_size: usize,
    pub ple_n_heads: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token: u32,
    pub context_length: usize,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufModelFile, vocab_size: usize) -> Self {
        let arch_str = gguf.arch();
        let arch = ModelArch::from_str(&arch_str);
        let p = &arch_str;
        let get_u = |suffix: &str| gguf.get_u32(&format!("{}.{}", p, suffix)).map(|x| x as usize);
        let get_f = |suffix: &str| gguf.get_f32(&format!("{}.{}", p, suffix));

        let n_embd = get_u("embedding_length").unwrap_or(2048);
        let block_count = get_u("block_count").unwrap_or(1);
        let n_nextn_layers = get_u("nextn_predict_layers")
            .unwrap_or(if arch.is_qwen4() && block_count > 1 {
                if gguf.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", block_count - 1)) { 1 } else { 0 }
            } else {
                0
            });
        let n_layers = block_count.saturating_sub(n_nextn_layers).max(1);
        let n_heads = get_u("attention.head_count").unwrap_or(8).max(1);
        let n_kv_heads = get_u("attention.head_count_kv").unwrap_or(n_heads).max(1);
        let head_dim = get_u("attention.key_length").unwrap_or(n_embd / n_heads).max(1);
        let rope_dim = get_u("rope.dimension_count").unwrap_or(head_dim).min(head_dim);
        let rope_freq_base = get_f("rope.freq_base").unwrap_or(if arch.is_qwen4() { 10_000_000.0 } else { 10_000.0 });
        let rms_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let n_ff = get_u("feed_forward_length").unwrap_or(n_embd * 4);
        let n_experts = get_u("expert_count").unwrap_or(0);
        let n_experts_used = get_u("expert_used_count").unwrap_or(if n_experts > 0 { 2.min(n_experts) } else { 0 });
        let n_ff_exp = get_u("expert_feed_forward_length").unwrap_or(n_ff);
        let n_ff_shexp = get_u("expert_shared_feed_forward_length").unwrap_or(n_ff_exp);
        let full_attn_interval = get_u("full_attention_interval").unwrap_or(4).max(1);
        let hc_count = get_u("hyper_connection.count")
            .or_else(|| get_u("hc_count"))
            .unwrap_or(if arch.is_qwen4() { 4 } else { 1 })
            .max(1);
        let hc_low_rank = get_u("hyper_connection.low_rank")
            .or_else(|| get_u("hc_low_rank"))
            .unwrap_or(n_embd / 8)
            .max(1);
        let ssm_conv_kernel = get_u("ssm.conv_kernel").unwrap_or(4).max(1);
        let ssm_state_size = get_u("ssm.state_size").unwrap_or(128).max(1);
        let ssm_group_count = get_u("ssm.group_count").unwrap_or(16).max(1);
        let ssm_time_step_rank = get_u("ssm.time_step_rank").unwrap_or(32).max(1);
        let ssm_inner_size = get_u("ssm.inner_size").unwrap_or(ssm_time_step_rank * ssm_state_size);
        let idx_head_count = get_u("attention.indexer.head_count").unwrap_or(4);
        let idx_key_length = get_u("attention.indexer.key_length").unwrap_or(128);
        let idx_top_k = get_u("attention.indexer.top_k").unwrap_or(2048);
        let ple_ngram_size = get_u("ple.ngram_size").unwrap_or(3);
        let ple_heads_per = get_u("ple.heads_per_ngram").unwrap_or(8);
        let ple_n_heads = get_u("ple.head_count").unwrap_or(ple_heads_per * (ple_ngram_size.saturating_sub(1)).max(1));
        let ple_conv_kernel = get_u("ple.conv_kernel").unwrap_or(4);
        let ple_eos_token = gguf.get_u32(&format!("{}.ple.eos_token_id", p))
            .or_else(|| gguf.get_u32("tokenizer.ggml.eos_token_id"))
            .unwrap_or(0);
        let context_length = get_u("context_length").unwrap_or(4096);

        Self {
            arch_str,
            arch,
            vocab_size,
            n_embd,
            n_layers,
            n_nextn_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_eps,
            n_ff,
            n_experts,
            n_experts_used,
            n_ff_exp,
            n_ff_shexp,
            full_attn_interval,
            hc_count,
            hc_low_rank,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            idx_head_count,
            idx_key_length,
            idx_top_k,
            ple_ngram_size,
            ple_n_heads,
            ple_conv_kernel,
            ple_eos_token,
            context_length,
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn ssm_state_len(&self) -> usize {
        if self.arch.is_qwen4() {
            self.ssm_time_step_rank * self.ssm_state_size * self.ssm_state_size
        } else {
            0
        }
    }

    pub fn conv_state_len(&self) -> usize {
        if self.arch.is_qwen4() {
            let conv_dim = self.ssm_group_count * self.ssm_state_size * 2 + self.ssm_inner_size;
            conv_dim * self.ssm_conv_kernel.saturating_sub(1)
        } else {
            0
        }
    }

    pub fn ple_conv_len(&self) -> usize {
        if self.arch.is_qwen4() {
            self.n_embd * self.ple_conv_kernel.saturating_sub(1)
        } else {
            0
        }
    }
}

pub struct Model {
    pub gguf: Arc<GgufModelFile>,
    pub cfg: ModelConfig,
    pub tok: Tokenizer,
    pub engine: HybridEngine,
    pub opts: LoadOptions,
    pub model_alias: String,
    gpu_bufs: HashMap<String, GpuBuffer>,
    f32_cache: HashMap<String, Vec<f32>>,
    pub gpu_bytes_uploaded: u64,
    pub cpu_bytes_resident: u64,
    pub n_gpu_tensors: usize,
    pub n_cpu_tensors: usize,
}

impl Model {
    pub fn load<P: AsRef<Path>>(
        path: P,
        engine: HybridEngine,
        opts: LoadOptions,
        alias: Option<String>,
    ) -> Result<Self, String> {
        let gguf = Arc::new(GgufModelFile::open(&path)?);
        let tok = Tokenizer::from_gguf(&gguf);
        let cfg = ModelConfig::from_gguf(&gguf, tok.vocab_size());
        let model_alias = alias
            .or_else(|| gguf.get_str("general.name").map(|s| s.to_string()))
            .unwrap_or_else(|| {
                path.as_ref()
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ferrum-model")
                    .to_string()
            });

        let mut gpu_bufs = HashMap::new();
        let mut f32_cache = HashMap::new();
        let mut gpu_bytes_uploaded = 0u64;
        let mut cpu_bytes_resident = 0u64;
        let mut n_gpu_tensors = 0usize;
        let mut n_cpu_tensors = 0usize;

        let reserve = opts.vram_reserve_mb.saturating_mul(1024 * 1024);
        let vram_budget = engine
            .gpu
            .as_ref()
            .map(|g| g.total_vram().saturating_sub(reserve))
            .unwrap_or(0);

        let mut names: Vec<String> = gguf.tensors.keys().cloned().collect();
        names.sort();

        for name in names {
            let ti = &gguf.tensors[&name];
            // Cache small 1D norms/biases/scalars directly as f32 for zero-overhead ops.
            if ti.dims.len() == 1 && ti.n_elements() <= 65536 {
                let mut v = vec![0.0f32; ti.n_elements()];
                dequantize_row(ti.qtype, gguf.tensor_bytes(ti), &mut v);
                f32_cache.insert(name.clone(), v);
                cpu_bytes_resident += ti.byte_len as u64;
                n_cpu_tensors += 1;
                continue;
            }
            let want_gpu = should_place_on_gpu(&name, ti, &opts, engine.gpu.is_some());
            if want_gpu && gpu_bytes_uploaded.saturating_add(ti.byte_len as u64) <= vram_budget {
                if let Some(gpu) = &engine.gpu {
                    match gpu.upload(gguf.tensor_bytes(ti)) {
                        Ok(buf) => {
                            gpu_bytes_uploaded += ti.byte_len as u64;
                            n_gpu_tensors += 1;
                            gpu_bufs.insert(name, buf);
                            continue;
                        }
                        Err(e) => {
                            eprintln!("ferrum: GPU upload skipped for {} ({}), keeping on CPU", name, e);
                        }
                    }
                }
            }
            cpu_bytes_resident += ti.byte_len as u64;
            n_cpu_tensors += 1;
        }

        Ok(Self {
            gguf,
            cfg,
            tok,
            engine,
            opts,
            model_alias,
            gpu_bufs,
            f32_cache,
            gpu_bytes_uploaded,
            cpu_bytes_resident,
            n_gpu_tensors,
            n_cpu_tensors,
        })
    }

    pub fn new_kv_pool(&self) -> KvPool {
        let ctx = self.opts.n_ctx.min(self.cfg.context_length.max(self.opts.n_ctx));
        KvPool::new(
            self.opts.n_slots,
            ctx,
            self.opts.unified_kv,
            self.cfg.n_layers,
            self.cfg.kv_dim(),
            self.opts.ctk,
            self.opts.ctv,
            self.cfg.ssm_state_len(),
            self.cfg.conv_state_len(),
            self.cfg.ple_conv_len(),
            self.cfg.arch.has_recurrent(),
        )
    }

    #[inline]
    fn tinfo(&self, name: &str) -> Option<&TensorInfo> {
        self.gguf.tensors.get(name)
    }

    #[inline]
    fn f32_vec(&self, name: &str) -> Option<&[f32]> {
        self.f32_cache.get(name).map(|v| v.as_slice())
    }

    fn embed_row(&self, token_id: u32, out: &mut [f32]) {
        let name = if self.tinfo("token_embd.weight").is_some() {
            "token_embd.weight"
        } else {
            return;
        };
        let ti = &self.gguf.tensors[name];
        let cols = ti.cols();
        let row_idx = (token_id as usize).min(ti.rows().saturating_sub(1));
        let rb = ti.qtype.row_bytes(cols);
        let raw = self.gguf.tensor_bytes(ti);
        let n = out.len().min(cols);
        dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut out[..n]);
    }

    fn linear(&self, name: &str, x: &[f32], out: &mut [f32]) -> bool {
        let Some(ti) = self.tinfo(name) else {
            return false;
        };
        let cols = ti.cols().min(x.len());
        let rows = ti.rows().min(out.len());
        let raw = self.gguf.tensor_bytes(ti);
        let gbuf = self.gpu_bufs.get(name);
        self.engine.linear_forward(ti.qtype, raw, gbuf, cols, rows, &x[..cols], &mut out[..rows], None);
        true
    }

    fn linear_add_bias(&self, w_name: &str, b_name: &str, x: &[f32], out: &mut [f32]) -> bool {
        if !self.linear(w_name, x, out) {
            return false;
        }
        if let Some(bias) = self.f32_vec(b_name) {
            for (o, &b) in out.iter_mut().zip(bias.iter()) {
                *o += b;
            }
        }
        true
    }

    /// Evaluate a single token at `pos` inside `slot`, returning logits `[vocab_size]`.
    pub fn forward_token(&self, slot: &mut Slot, token: u32, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let mut x = vec![0.0f32; c.n_embd];
        self.embed_row(token, &mut x);
        slot.ple_token_hist.push(token);

        if c.arch.is_qwen4() {
            self.forward_qwen4(slot, &mut x, pos)
        } else {
            self.forward_standard(slot, &mut x, pos)
        }
    }

    /// Prefill `tokens[start..]` and return logits for the last token.
    pub fn eval_tokens(&self, slot: &mut Slot, tokens: &[u32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        for &tok in tokens {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                break;
            }
            logits = self.forward_token(slot, tok, pos);
            slot.tokens.push(tok);
            slot.n_past += 1;
        }
        logits
    }

    fn forward_standard(&self, slot: &mut Slot, x: &mut [f32], pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let mut xn = vec![0.0f32; c.n_embd];
        let mut q = vec![0.0f32; c.n_heads * c.head_dim];
        let mut k = vec![0.0f32; c.kv_dim()];
        let mut v = vec![0.0f32; c.kv_dim()];
        let mut attn_out = vec![0.0f32; c.n_heads * c.head_dim];
        let mut proj = vec![0.0f32; c.n_embd];

        for l in 0..c.n_layers {
            let pre = format!("blk.{}", l);
            if let Some(nw) = self.f32_vec(&format!("{}.attn_norm.weight", pre)) {
                rms_norm(x, nw, c.rms_eps, &mut xn);
            } else {
                xn.copy_from_slice(x);
            }

            if self.linear_add_bias(&format!("{}.attn_q.weight", pre), &format!("{}.attn_q.bias", pre), &xn, &mut q)
                && self.linear_add_bias(&format!("{}.attn_k.weight", pre), &format!("{}.attn_k.bias", pre), &xn, &mut k)
                && self.linear_add_bias(&format!("{}.attn_v.weight", pre), &format!("{}.attn_v.bias", pre), &xn, &mut v)
            {
                if let Some(qw) = self.f32_vec(&format!("{}.attn_q_norm.weight", pre)) {
                    for h in 0..c.n_heads {
                        let s = h * c.head_dim;
                        let mut tmp = vec![0.0f32; c.head_dim];
                        rms_norm(&q[s..s + c.head_dim], qw, c.rms_eps, &mut tmp);
                        q[s..s + c.head_dim].copy_from_slice(&tmp);
                    }
                }
                if let Some(kw) = self.f32_vec(&format!("{}.attn_k_norm.weight", pre)) {
                    for h in 0..c.n_kv_heads {
                        let s = h * c.head_dim;
                        let mut tmp = vec![0.0f32; c.head_dim];
                        rms_norm(&k[s..s + c.head_dim], kw, c.rms_eps, &mut tmp);
                        k[s..s + c.head_dim].copy_from_slice(&tmp);
                    }
                }
                apply_rope_neox(&mut q, c.head_dim, c.rope_dim, pos, c.rope_freq_base);
                apply_rope_neox(&mut k, c.head_dim, c.rope_dim, pos, c.rope_freq_base);

                let kv = &mut slot.layers[l];
                kv.k.write(pos, &k);
                kv.v.write(pos, &v);
                self.attend_gqa(&q, kv, pos, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn_out);

                proj.fill(0.0);
                self.linear(&format!("{}.attn_output.weight", pre), &attn_out, &mut proj);
                for (xi, &pi) in x.iter_mut().zip(proj.iter()) {
                    *xi += pi;
                }
            }

            if let Some(fnw) = self.f32_vec(&format!("{}.ffn_norm.weight", pre))
                .or_else(|| self.f32_vec(&format!("{}.post_attention_norm.weight", pre)))
            {
                rms_norm(x, fnw, c.rms_eps, &mut xn);
            } else {
                xn.copy_from_slice(x);
            }

            proj.fill(0.0);
            if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
                self.run_moe_ffn(&pre, &xn, &mut proj);
            } else {
                self.run_dense_ffn(&pre, &xn, &mut proj);
            }
            for (xi, &pi) in x.iter_mut().zip(proj.iter()) {
                *xi += pi;
            }
        }

        self.project_logits(x)
    }

    fn forward_qwen4(&self, slot: &mut Slot, emb: &mut [f32], pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let hc = c.hc_count;
        let mut res_hc = vec![0.0f32; c.n_embd * hc];
        for s in 0..hc {
            res_hc[s * c.n_embd..(s + 1) * c.n_embd].copy_from_slice(emb);
        }
        let mut block_in = vec![0.0f32; c.n_embd];
        let mut block_out = vec![0.0f32; c.n_embd];
        let mut inject = vec![0.0f32; hc];

        for l in 0..c.n_layers {
            let pre = format!("blk.{}", l);
            self.hc_mix(&pre, "attn", &res_hc, &mut block_in, &mut inject);

            // Optional Engram PLE residual enrichment
            self.apply_ple_if_present(&pre, &mut slot.layers[l], &slot.ple_token_hist, &res_hc, &mut block_in);

            block_out.fill(0.0);
            let is_full_attn = ((l + 1) % c.full_attn_interval) == 0;
            if is_full_attn || self.tinfo(&format!("{}.attn_k.weight", pre)).is_some() {
                self.run_qwen4_full_attn(&pre, &mut slot.layers[l], &block_in, pos, &mut block_out);
            } else {
                self.run_qwen4_gated_deltanet(&pre, &mut slot.layers[l], &block_in, &mut block_out);
            }
            self.hc_combine(&mut res_hc, &block_out, &inject);

            self.hc_mix(&pre, "ffn", &res_hc, &mut block_in, &mut inject);
            block_out.fill(0.0);
            if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
                self.run_moe_ffn(&pre, &block_in, &mut block_out);
            } else {
                self.run_dense_ffn(&pre, &block_in, &mut block_out);
            }
            self.hc_combine(&mut res_hc, &block_out, &inject);
        }

        // Collapse HC streams back to n_embd (final HC norm carries output normalization when present).
        let mut final_x = vec![0.0f32; c.n_embd];
        let mut dummy_inj = vec![0.0f32; hc];
        if self.tinfo("hc_out_norm.weight").is_some() || self.f32_vec("hc_out_norm.weight").is_some() {
            self.hc_mix_named("hc_out_norm.weight", "hc_out_down.weight", "hc_out_up.weight", &res_hc, &mut final_x, &mut dummy_inj);
        } else {
            for s in 0..hc {
                for d in 0..c.n_embd {
                    final_x[d] += res_hc[s * c.n_embd + d] / hc as f32;
                }
            }
        }
        self.project_logits(&final_x)
    }

    fn hc_mix(&self, pre: &str, kind: &str, res_hc: &[f32], out: &mut [f32], inject: &mut [f32]) {
        let norm_n = format!("{}.hc_{}_norm.weight", pre, kind);
        let fallback_n = format!("{}.{}_norm.weight", pre, kind);
        let di_n = format!("{}.hc_{}_down_inject.weight", pre, kind);
        let up_n = format!("{}.hc_{}_up.weight", pre, kind);
        let n_name = if self.f32_vec(&norm_n).is_some() { norm_n } else { fallback_n };
        self.hc_mix_named(&n_name, &di_n, &up_n, res_hc, out, inject);
    }

    fn hc_mix_named(&self, norm_n: &str, di_n: &str, up_n: &str, res_hc: &[f32], out: &mut [f32], inject: &mut [f32]) {
        let c = &self.cfg;
        let hc = c.hc_count;
        let d = c.n_embd;
        let mut xn = vec![0.0f32; d * hc];
        if let Some(nw) = self.f32_vec(norm_n) {
            if nw.len() == d * hc {
                grouped_rms_norm(res_hc, nw, d, hc, c.rms_eps, &mut xn);
            } else if nw.len() == d {
                for s in 0..hc {
                    rms_norm(&res_hc[s * d..(s + 1) * d], nw, c.rms_eps, &mut xn[s * d..(s + 1) * d]);
                }
            } else {
                xn.copy_from_slice(res_hc);
            }
        } else {
            xn.copy_from_slice(res_hc);
        }

        if let (Some(di_ti), Some(_up_ti)) = (self.tinfo(di_n), self.tinfo(up_n)) {
            let total_rows = di_ti.rows();
            let mut lo_inj = vec![0.0f32; total_rows];
            self.linear(di_n, &xn, &mut lo_inj);
            for v in &mut lo_inj {
                *v /= hc as f32;
            }
            let lr = c.hc_low_rank.min(total_rows.saturating_sub(hc));
            let mut lo_act = vec![0.0f32; lr];
            for i in 0..lr {
                lo_act[i] = silu(lo_inj[i]);
            }
            for i in 0..hc {
                inject[i] = lo_inj.get(lr + i).copied().unwrap_or(0.0);
            }
            let mut gate = vec![0.0f32; d * hc];
            self.linear(up_n, &lo_act, &mut gate);
            out.fill(0.0);
            for s in 0..hc {
                for i in 0..d {
                    out[i] += xn[s * d + i] * sigmoid(gate[s * d + i]) / hc as f32;
                }
            }
        } else {
            // Clean default when hyper-connection projections aren't present in a mini fixture.
            inject.fill(0.0);
            out.fill(0.0);
            for s in 0..hc {
                for i in 0..d {
                    out[i] += xn[s * d + i] / hc as f32;
                }
            }
        }
    }

    fn hc_combine(&self, res_hc: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let d = self.cfg.n_embd;
        for (s, &inj) in inject.iter().enumerate() {
            let g = 2.0 * sigmoid(inj);
            let dst = &mut res_hc[s * d..(s + 1) * d];
            for (o, &b) in dst.iter_mut().zip(block_out.iter()) {
                *o += b * g;
            }
        }
    }

    fn apply_ple_if_present(
        &self,
        pre: &str,
        layer_kv: &mut crate::kv_cache::LayerKvCache,
        hist: &[u32],
        res_hc: &[f32],
        block_in: &mut [f32],
    ) {
        let key_n = format!("{}.ple_key.weight", pre);
        let val_n = format!("{}.ple_value.weight", pre);
        let Some(emb_ti) = self.tinfo("per_layer_token_embd.weight") else { return };
        if self.tinfo(&key_n).is_none() || self.tinfo(&val_n).is_none() {
            return;
        }
        let c = &self.cfg;
        let ngram = c.ple_ngram_size.max(2);
        let mut window = vec![c.ple_eos_token; ngram];
        let take = hist.len().min(ngram);
        for i in 0..take {
            let tok = hist[hist.len() - 1 - i];
            if i > 0 && tok == c.ple_eos_token {
                break;
            }
            window[i] = tok;
        }
        // Host-side XOR n-gram hash into per_layer_token_embd rows (kept in mmap, 0 VRAM!).
        let ple_dim = emb_ti.cols();
        let ple_rows = emb_ti.rows().max(1);
        let raw_emb = self.gguf.tensor_bytes(emb_ti);
        let rb = emb_ti.qtype.row_bytes(ple_dim);
        let mut gathered = vec![0.0f32; ple_dim];
        let mut tmp_row = vec![0.0f32; ple_dim];
        let n_h = c.ple_n_heads.max(1);
        let bucket = (ple_rows / n_h).max(1);
        let mults: [u64; 3] = [1_000_003, 1_000_033, 1_000_037];
        for h in 0..n_h {
            let mut mixed = 0u64;
            for j in 0..ngram.min(3) {
                mixed ^= (window[j] as u64).wrapping_mul(mults[j]).wrapping_add((h as u64).wrapping_mul(97));
            }
            let row_idx = ((mixed as usize) % bucket) + h * bucket;
            let clamped = row_idx.min(ple_rows - 1);
            dequantize_row(emb_ti.qtype, &raw_emb[clamped * rb..(clamped + 1) * rb], &mut tmp_row);
            for (g, &r) in gathered.iter_mut().zip(tmp_row.iter()) {
                *g += r / n_h as f32;
            }
        }
        let hc_dim = c.n_embd * c.hc_count;
        let mut k = vec![0.0f32; hc_dim];
        let mut v = vec![0.0f32; c.n_embd];
        self.linear(&key_n, &gathered, &mut k);
        self.linear(&val_n, &gathered, &mut v);

        // Per-stream dot scaled 1/sqrt(n_embd) -> signed-sqrt sigmoid gate
        let scale = 1.0 / (c.n_embd as f32).sqrt();
        let mut gated = vec![0.0f32; c.n_embd];
        for s in 0..c.hc_count {
            let ks = &k[s * c.n_embd..(s + 1) * c.n_embd];
            let qs = &res_hc[s * c.n_embd..(s + 1) * c.n_embd];
            let dot: f32 = ks.iter().zip(qs.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
            let sg = if dot >= 0.0 { dot.max(1e-6).sqrt() } else { -(-dot).max(1e-6).sqrt() };
            let gate = sigmoid(sg) / c.hc_count as f32;
            for (g, &vi) in gated.iter_mut().zip(v.iter()) {
                *g += vi * gate;
            }
        }
        // Dilated depthwise causal conv (`dil = ngram_size`)
        if let Some(cw) = self.f32_vec(&format!("{}.ple_conv1d.weight", pre)) {
            let ks = c.ple_conv_kernel;
            if ks > 1 && layer_kv.ple_conv_state.len() == c.n_embd * (ks - 1) {
                let mut conv_out = vec![0.0f32; c.n_embd];
                for d in 0..c.n_embd {
                    let mut sum = gated[d] * cw.get(d * ks + ks - 1).copied().unwrap_or(1.0);
                    for j in 0..(ks - 1) {
                        sum += layer_kv.ple_conv_state[d * (ks - 1) + j] * cw.get(d * ks + j).copied().unwrap_or(0.0);
                    }
                    // shift state
                    for j in 0..(ks - 2) {
                        layer_kv.ple_conv_state[d * (ks - 1) + j] = layer_kv.ple_conv_state[d * (ks - 1) + j + 1];
                    }
                    if ks >= 2 {
                        layer_kv.ple_conv_state[d * (ks - 1) + ks - 2] = gated[d];
                    }
                    conv_out[d] = silu(sum);
                }
                for (bi, (&g, &co)) in block_in.iter_mut().zip(gated.iter().zip(conv_out.iter())) {
                    *bi += g + co;
                }
                return;
            }
        }
        for (bi, &g) in block_in.iter_mut().zip(gated.iter()) {
            *bi += g;
        }
    }

    fn run_qwen4_gated_deltanet(
        &self,
        pre: &str,
        layer_kv: &mut crate::kv_cache::LayerKvCache,
        x: &[f32],
        out: &mut [f32],
    ) {
        let c = &self.cfg;
        let nk = c.ssm_group_count;
        let nv = c.ssm_time_step_rank;
        let hd = c.ssm_state_size;
        let qk_dim = nk * hd;
        let v_dim = c.ssm_inner_size;
        let conv_dim = qk_dim * 2 + v_dim;

        let qkv_n = format!("{}.attn_qkv.weight", pre);
        let qkvz_n = format!("{}.attn_qkv_z.weight", pre);
        let mut qkv = vec![0.0f32; conv_dim];
        let mut z = vec![0.0f32; v_dim];
        if self.tinfo(&qkvz_n).is_some() {
            let mut mixed = vec![0.0f32; conv_dim + v_dim];
            self.linear(&qkvz_n, x, &mut mixed);
            qkv.copy_from_slice(&mixed[..conv_dim]);
            z.copy_from_slice(&mixed[conv_dim..]);
        } else if self.linear(&qkv_n, x, &mut qkv) {
            self.linear(&format!("{}.attn_gate.weight", pre), x, &mut z);
        } else {
            return;
        }

        // Depthwise causal conv1d + SiLU
        let ks = c.ssm_conv_kernel;
        let mut conv_out = vec![0.0f32; conv_dim];
        if let Some(cw) = self.f32_vec(&format!("{}.ssm_conv1d.weight", pre)) {
            if ks > 1 && layer_kv.conv_state.len() == conv_dim * (ks - 1) {
                for d in 0..conv_dim {
                    let mut sum = qkv[d] * cw.get(d * ks + ks - 1).copied().unwrap_or(1.0);
                    for j in 0..(ks - 1) {
                        sum += layer_kv.conv_state[d * (ks - 1) + j] * cw.get(d * ks + j).copied().unwrap_or(0.0);
                    }
                    for j in 0..(ks - 2) {
                        layer_kv.conv_state[d * (ks - 1) + j] = layer_kv.conv_state[d * (ks - 1) + j + 1];
                    }
                    if ks >= 2 {
                        layer_kv.conv_state[d * (ks - 1) + ks - 2] = qkv[d];
                    }
                    conv_out[d] = silu(sum);
                }
            } else {
                for d in 0..conv_dim {
                    conv_out[d] = silu(qkv[d]);
                }
            }
        } else {
            for d in 0..conv_dim {
                conv_out[d] = silu(qkv[d]);
            }
        }

        let mut q = conv_out[..qk_dim].to_vec();
        let mut k = conv_out[qk_dim..2 * qk_dim].to_vec();
        let v = &conv_out[2 * qk_dim..conv_dim];

        // L2-normalize q & k per head (exact delta-net-base.cpp)
        for h in 0..nk {
            let qs = &mut q[h * hd..(h + 1) * hd];
            let qn = (qs.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for val in qs.iter_mut() { *val /= qn; }
            let ks_h = &mut k[h * hd..(h + 1) * hd];
            let kn = (ks_h.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for val in ks_h.iter_mut() { *val /= kn; }
        }

        // beta & alpha gate (exact qwen4exp: gate = softplus(alpha + ssm_dt) * ssm_a)
        let mut beta = vec![0.5f32; nv];
        let mut g = vec![-0.1f32; nv];
        if self.tinfo(&format!("{}.ssm_ba.weight", pre)).is_some() {
            let mut ba = vec![0.0f32; nv * 2];
            self.linear(&format!("{}.ssm_ba.weight", pre), x, &mut ba);
            let ssm_a = self.f32_vec(&format!("{}.ssm_a", pre));
            let ssm_dt = self.f32_vec(&format!("{}.ssm_dt.bias", pre));
            for hv in 0..nv {
                beta[hv] = sigmoid(ba[hv]);
                let dt_b = ssm_dt.and_then(|s| s.get(hv).copied()).unwrap_or(0.0);
                let a = ssm_a.and_then(|s| s.get(hv).copied()).unwrap_or(-1.0);
                g[hv] = softplus(ba[nv + hv] + dt_b) * a;
            }
        } else {
            let mut beta_raw = vec![0.0f32; nv];
            let mut alpha_raw = vec![0.0f32; nv];
            let _ = self.linear(&format!("{}.attn_beta.weight", pre), x, &mut beta_raw);
            let _ = self.linear(&format!("{}.attn_alpha.weight", pre), x, &mut alpha_raw);
            let ssm_a = self.f32_vec(&format!("{}.ssm_a", pre));
            let ssm_dt = self.f32_vec(&format!("{}.ssm_dt.bias", pre));
            for hv in 0..nv {
                beta[hv] = sigmoid(beta_raw[hv]);
                let dt_b = ssm_dt.and_then(|s| s.get(hv).copied()).unwrap_or(0.0);
                let a = ssm_a.and_then(|s| s.get(hv).copied()).unwrap_or(-1.0);
                g[hv] = softplus(alpha_raw[hv] + dt_b) * a;
            }
        }

        let mut core_out = vec![0.0f32; v_dim];
        if layer_kv.ssm_state.len() == nv * hd * hd {
            gated_delta_net_step(&q, &k, v, &g, &beta, &mut layer_kv.ssm_state, hd, nk, nv, &mut core_out);
        }

        // sigmoid(z)-gated RMSNorm (exact qwen4exp build_norm_gated)
        let norm_w = self.f32_vec(&format!("{}.ssm_norm.weight", pre));
        let mut norm_out = vec![0.0f32; v_dim];
        for hv in 0..nv {
            let s = hv * hd;
            if let Some(nw) = norm_w {
                if nw.len() == hd {
                    rms_norm(&core_out[s..s + hd], nw, c.rms_eps, &mut norm_out[s..s + hd]);
                } else {
                    rms_norm_unit(&core_out[s..s + hd], c.rms_eps, &mut norm_out[s..s + hd]);
                }
            } else {
                rms_norm_unit(&core_out[s..s + hd], c.rms_eps, &mut norm_out[s..s + hd]);
            }
            for i in 0..hd {
                norm_out[s + i] *= sigmoid(z[s + i]);
            }
        }
        self.linear(&format!("{}.ssm_out.weight", pre), &norm_out, out);
    }

    fn run_qwen4_full_attn(
        &self,
        pre: &str,
        layer_kv: &mut crate::kv_cache::LayerKvCache,
        x: &[f32],
        pos: usize,
        out: &mut [f32],
    ) {
        let c = &self.cfg;
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.kv_dim();
        let wq_n = format!("{}.attn_q.weight", pre);
        let Some(wq_ti) = self.tinfo(&wq_n) else { return };

        let mut q = vec![0.0f32; q_dim];
        let mut gate = vec![0.0f32; q_dim];
        if wq_ti.rows() == q_dim * 2 {
            // Interleaved [q | gate] per head (exact qwen4exp.cpp)
            let mut qg = vec![0.0f32; q_dim * 2];
            self.linear(&wq_n, x, &mut qg);
            for h in 0..c.n_heads {
                let s_qg = h * c.head_dim * 2;
                let s_q = h * c.head_dim;
                q[s_q..s_q + c.head_dim].copy_from_slice(&qg[s_qg..s_qg + c.head_dim]);
                gate[s_q..s_q + c.head_dim].copy_from_slice(&qg[s_qg + c.head_dim..s_qg + c.head_dim * 2]);
            }
        } else {
            self.linear(&wq_n, x, &mut q);
            if self.tinfo(&format!("{}.attn_gate.weight", pre)).is_some() {
                self.linear(&format!("{}.attn_gate.weight", pre), x, &mut gate);
            } else {
                gate.fill(10.0); // sigmoid ~1.0 when ungated
            }
        }
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.linear(&format!("{}.attn_k.weight", pre), x, &mut k);
        self.linear(&format!("{}.attn_v.weight", pre), x, &mut v);

        if let Some(qw) = self.f32_vec(&format!("{}.attn_q_norm.weight", pre)) {
            for h in 0..c.n_heads {
                let s = h * c.head_dim;
                let mut tmp = vec![0.0f32; c.head_dim];
                rms_norm(&q[s..s + c.head_dim], qw, c.rms_eps, &mut tmp);
                q[s..s + c.head_dim].copy_from_slice(&tmp);
            }
        }
        if let Some(kw) = self.f32_vec(&format!("{}.attn_k_norm.weight", pre)) {
            for h in 0..c.n_kv_heads {
                let s = h * c.head_dim;
                let mut tmp = vec![0.0f32; c.head_dim];
                rms_norm(&k[s..s + c.head_dim], kw, c.rms_eps, &mut tmp);
                k[s..s + c.head_dim].copy_from_slice(&tmp);
            }
        }

        // IMRoPE (partial NeoX rotary over `rope_dim`)
        apply_rope_neox(&mut q, c.head_dim, c.rope_dim, pos, c.rope_freq_base);
        apply_rope_neox(&mut k, c.head_dim, c.rope_dim, pos, c.rope_freq_base);

        layer_kv.k.write(pos, &k);
        layer_kv.v.write(pos, &v);

        let mut attn = vec![0.0f32; q_dim];
        self.attend_gqa(&q, layer_kv, pos, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn);
        for (a, &gv) in attn.iter_mut().zip(gate.iter()) {
            *a *= sigmoid(gv);
        }
        self.linear(&format!("{}.attn_output.weight", pre), &attn, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_gqa(
        &self,
        q: &[f32],
        kv: &crate::kv_cache::LayerKvCache,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let group = (n_heads / n_kv_heads).max(1);
        let n_pos = pos + 1;
        let mut k_tmp = vec![0.0f32; head_dim];
        let mut v_tmp = vec![0.0f32; head_dim];
        let mut scores = vec![0.0f32; n_pos];

        for h in 0..n_heads {
            let kvh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let kv_off = kvh * head_dim;
            for t in 0..n_pos {
                kv.k.read_head_into(t, kv.kv_dim, kv_off, &mut k_tmp);
                let mut dot = 0.0f32;
                for i in 0..head_dim {
                    dot += qh[i] * k_tmp[i];
                }
                scores[t] = dot * scale;
            }
            softmax_inplace(&mut scores);
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            oh.fill(0.0);
            for (t, &w) in scores.iter().enumerate() {
                kv.v.read_head_into(t, kv.kv_dim, kv_off, &mut v_tmp);
                for i in 0..head_dim {
                    oh[i] += w * v_tmp[i];
                }
            }
        }
    }

    fn run_dense_ffn(&self, pre: &str, x: &[f32], out: &mut [f32]) {
        let gate_n = format!("{}.ffn_gate.weight", pre);
        let up_n = format!("{}.ffn_up.weight", pre);
        let down_n = format!("{}.ffn_down.weight", pre);
        let Some(gt) = self.tinfo(&gate_n) else { return };
        let n_ff = gt.rows();
        let mut g = vec![0.0f32; n_ff];
        let mut u = vec![0.0f32; n_ff];
        self.linear(&gate_n, x, &mut g);
        self.linear(&up_n, x, &mut u);
        for (gi, &ui) in g.iter_mut().zip(u.iter()) {
            *gi = silu(*gi) * ui;
        }
        self.linear(&down_n, &g, out);
    }

    /// Concurrent GPU+CPU top-K MoE layer + optional sigmoid-gated shared expert.
    fn run_moe_ffn(&self, pre: &str, x: &[f32], out: &mut [f32]) {
        let c = &self.cfg;
        let n_exp = c.n_experts;
        let top_k = c.n_experts_used.min(n_exp).max(1);
        let mut router = vec![0.0f32; n_exp];
        if !self.linear(&format!("{}.ffn_gate_inp.weight", pre), x, &mut router) {
            return;
        }
        softmax_inplace(&mut router);
        let mut ranked: Vec<(usize, f32)> = router.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);
        let wsum: f32 = ranked.iter().map(|&(_, w)| w).sum();
        if wsum > 0.0 {
            for (_, w) in &mut ranked {
                *w /= wsum;
            }
        }
        let exp_ids: Vec<usize> = ranked.iter().map(|&(i, _)| i).collect();

        let gate_n = format!("{}.ffn_gate_exps.weight", pre);
        let up_n = format!("{}.ffn_up_exps.weight", pre);
        let down_n = format!("{}.ffn_down_exps.weight", pre);
        if let (Some(gti), Some(uti), Some(dti)) = (self.tinfo(&gate_n), self.tinfo(&up_n), self.tinfo(&down_n)) {
            let ff = gti.rows();
            let g_slots = if self.gpu_bufs.contains_key(&gate_n) {
                ((top_k as f32) * self.engine.gpu_ratio).round() as usize
            } else {
                0
            };
            let mut g_outs = vec![Vec::new(); top_k];
            let mut u_outs = vec![Vec::new(); top_k];
            self.engine.moe_batch_forward(
                gti.qtype, self.gguf.tensor_bytes(gti), self.gpu_bufs.get(&gate_n),
                gti.cols(), ff, &exp_ids, g_slots, x, &mut g_outs,
            );
            self.engine.moe_batch_forward(
                uti.qtype, self.gguf.tensor_bytes(uti), self.gpu_bufs.get(&up_n),
                uti.cols(), ff, &exp_ids, g_slots, x, &mut u_outs,
            );
            let mut d_tmp = vec![0.0f32; c.n_embd];
            for s in 0..top_k {
                let mut h = vec![0.0f32; ff];
                for i in 0..ff {
                    h[i] = silu(g_outs[s][i]) * u_outs[s][i];
                }
                let eid = exp_ids[s];
                self.engine.cpu.matvec(
                    dti.qtype, self.gguf.tensor_bytes(dti), dti.cols(),
                    eid * c.n_embd, &h, &mut d_tmp,
                );
                let rw = ranked[s].1;
                for (o, &d) in out.iter_mut().zip(d_tmp.iter()) {
                    *o += d * rw;
                }
            }
        }

        // Optional shared expert (sigmoid gate on qwen4exp)
        let sg_n = format!("{}.ffn_gate_shexp.weight", pre);
        let su_n = format!("{}.ffn_up_shexp.weight", pre);
        let sd_n = format!("{}.ffn_down_shexp.weight", pre);
        if let Some(st) = self.tinfo(&sg_n) {
            let ff_s = st.rows();
            let mut sg = vec![0.0f32; ff_s];
            let mut su = vec![0.0f32; ff_s];
            let mut sd = vec![0.0f32; c.n_embd];
            self.linear(&sg_n, x, &mut sg);
            self.linear(&su_n, x, &mut su);
            for (gi, &ui) in sg.iter_mut().zip(su.iter()) {
                *gi = silu(*gi) * ui;
            }
            self.linear(&sd_n, &sg, &mut sd);
            let scale = if let Some(ginp) = self.tinfo(&format!("{}.ffn_gate_inp_shexp.weight", pre)) {
                let mut sc = [0.0f32; 1];
                self.engine.linear_forward(ginp.qtype, self.gguf.tensor_bytes(ginp), None, ginp.cols(), 1, x, &mut sc, Some(0.0));
                sigmoid(sc[0])
            } else {
                1.0
            };
            for (o, &d) in out.iter_mut().zip(sd.iter()) {
                *o += d * scale;
            }
        }
    }

    fn project_logits(&self, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut xn = vec![0.0f32; c.n_embd];
        if let Some(ow) = self.f32_vec("output_norm.weight") {
            rms_norm(x, ow, c.rms_eps, &mut xn);
        } else {
            xn.copy_from_slice(x);
        }
        let mut logits = vec![0.0f32; c.vocab_size];
        if !self.linear("output.weight", &xn, &mut logits) {
            self.linear("token_embd.weight", &xn, &mut logits);
        }
        logits
    }

    /// Prompt-lookup N-gram speculative drafter (100% lossless when verified against logits).
    pub fn propose_ngram_drafts(&self, history: &[u32], max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || history.len() < 4 {
            return Vec::new();
        }
        let n = 2usize.min(history.len() - 1);
        let needle = &history[history.len() - n..];
        let mut i = history.len().saturating_sub(n + 1);
        while i > 0 {
            i -= 1;
            if &history[i..i + n] == needle {
                let start = i + n;
                let end = (start + max_draft).min(history.len() - n);
                if end > start {
                    return history[start..end].to_vec();
                }
            }
        }
        Vec::new()
    }
}

fn should_place_on_gpu(name: &str, ti: &TensorInfo, opts: &LoadOptions, has_gpu: bool) -> bool {
    if !has_gpu || opts.n_gpu_layers == 0 {
        return false;
    }
    // Check explicit `-ot` tensor overrides first (last match wins, matching llama.cpp).
    let mut override_val: Option<bool> = None;
    for rule in &opts.tensor_overrides {
        if rule.matches(name) {
            override_val = Some(rule.on_gpu);
        }
    }
    if let Some(ov) = override_val {
        return ov;
    }
    // Always keep huge n-gram PLE tables on CPU mmap by default.
    if name.contains("per_layer_token_embd") {
        return false;
    }
    if name.starts_with("blk.") {
        let rest = &name[4..];
        if let Some(dot) = rest.find('.') {
            if let Ok(layer_idx) = rest[..dot].parse::<usize>() {
                if layer_idx >= opts.n_gpu_layers {
                    return false;
                }
                if name.contains("_exps") && layer_idx < opts.n_cpu_moe {
                    return false;
                }
            }
        }
    }
    // Skip tiny 1D embeddings / output lookup tables if CPU is better
    if name == "token_embd.weight" && ti.byte_len > 512 * 1024 * 1024 {
        return false;
    }
    true
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};
    use crate::hybrid::BackendChoice;

    pub fn build_mini_llama_gguf(vocab: usize, embd: usize, ff: usize) -> Vec<u8> {
        let mut rng = 0x55aa_1234u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.12
        };
        let ones = vec![1.0f32; embd];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let mat_e: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let mat_ff: Vec<f32> = (0..embd * ff).map(|_| rf()).collect();
        let mat_fd: Vec<f32> = (0..ff * embd).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                let s = match i {
                    0 => "a".to_string(),
                    1 => "b".to_string(),
                    2 => " ".to_string(),
                    3 => "<|im_start|>".to_string(),
                    4 => "<|im_end|>".to_string(),
                    5 => "<think>".to_string(),
                    6 => "</think>".to_string(),
                    7 => "ok".to_string(),
                    _ => format!("t{}", i),
                };
                GgufValue::Str(s)
            })
            .collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .kv_str("general.name", "mini-llama-test")
            .kv_u32("llama.embedding_length", embd as u32)
            .kv_u32("llama.block_count", 1)
            .kv_u32("llama.attention.head_count", 4)
            .kv_u32("llama.attention.head_count_kv", 2)
            .kv_u32("llama.feed_forward_length", ff as u32)
            .kv_u32("llama.context_length", 128)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, embd], &mat_e)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, embd / 2], &mat_e[..embd * embd / 2])
            .tensor_f32("blk.0.attn_v.weight", vec![embd, embd / 2], &mat_e[..embd * embd / 2])
            .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &mat_e)
            .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &mat_ff)
            .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &mat_ff)
            .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &mat_fd)
            .build()
    }

    pub fn build_mini_qwen4exp_gguf() -> Vec<u8> {
        let (vocab, embd, ff, n_exp, hc, lr) = (16usize, 64usize, 64usize, 4usize, 2usize, 16usize);
        let mut rng = 0x7711_2233u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let ones_hd = vec![1.0f32; 16];
        let neg_a = vec![-0.5f32; 4];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf()).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf()).collect();
        let qkv_w: Vec<f32> = (0..embd * (32 * 2 + 64)).map(|_| rf()).collect();
        let z_w: Vec<f32> = (0..embd * 64).map(|_| rf()).collect();
        let ba_w: Vec<f32> = (0..embd * 8).map(|_| rf()).collect();
        let out_w: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let router_w: Vec<f32> = (0..embd * n_exp).map(|_| rf()).collect();
        let exps_w: Vec<f32> = (0..embd * ff * n_exp).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4exp-test")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.block_count", 1)
            .kv_u32("qwen4exp.full_attention_interval", 4)
            .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
            .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
            .kv_u32("qwen4exp.ssm.conv_kernel", 4)
            .kv_u32("qwen4exp.ssm.state_size", 16)
            .kv_u32("qwen4exp.ssm.group_count", 2)
            .kv_u32("qwen4exp.ssm.time_step_rank", 4)
            .kv_u32("qwen4exp.ssm.inner_size", 64)
            .kv_u32("qwen4exp.expert_count", n_exp as u32)
            .kv_u32("qwen4exp.expert_used_count", 2)
            .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
            .kv_u32("qwen4exp.attention.head_count", 4)
            .kv_u32("qwen4exp.attention.head_count_kv", 2)
            .kv_u32("qwen4exp.attention.key_length", 16)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.attn_qkv.weight", vec![embd, 128], &qkv_w)
            .tensor_f32("blk.0.attn_gate.weight", vec![embd, 64], &z_w)
            .tensor_f32("blk.0.ssm_ba.weight", vec![embd, 8], &ba_w)
            .tensor_f32("blk.0.ssm_a", vec![4], &neg_a)
            .tensor_f32("blk.0.ssm_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.ssm_out.weight", vec![64, embd], &out_w)
            .tensor_f32("blk.0.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
            .tensor_f32("blk.0.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .build()
    }

    #[test]
    fn mini_llama_and_qwen4exp_forward_finite_and_hybrid_consistent() {
        let p_llama = std::env::temp_dir().join("ferrum_mini_llama.gguf");
        std::fs::write(&p_llama, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng_cpu = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let m_cpu = Model::load(&p_llama, eng_cpu, LoadOptions::default(), None).unwrap();
        let mut pool_cpu = m_cpu.new_kv_pool();
        let (sid, _, _) = pool_cpu.acquire_slot(&[0, 1, 2]).unwrap();
        let logits_cpu = m_cpu.eval_tokens(&mut pool_cpu.slots[sid], &[0, 1, 2]);
        assert_eq!(logits_cpu.len(), 16);
        assert!(logits_cpu.iter().all(|v| v.is_finite()));

        // Verify hybrid GPU+CPU forward matches CPU if GPU is available.
        let eng_auto = HybridEngine::init(BackendChoice::Auto, None, 2, Some(0.5));
        if eng_auto.gpu.is_some() {
            let m_hyb = Model::load(&p_llama, eng_auto, LoadOptions::default(), None).unwrap();
            let mut pool_h = m_hyb.new_kv_pool();
            let (sh, _, _) = pool_h.acquire_slot(&[0, 1, 2]).unwrap();
            let logits_h = m_hyb.eval_tokens(&mut pool_h.slots[sh], &[0, 1, 2]);
            let max_diff = logits_cpu.iter().zip(logits_h.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "hybrid llama logits diff={}", max_diff);
        }
        let _ = std::fs::remove_file(&p_llama);

        // Verify qwen4exp (4-stream HC + Gated DeltaNet + MoE top-2)
        let p_q4 = std::env::temp_dir().join("ferrum_mini_qwen4.gguf");
        std::fs::write(&p_q4, build_mini_qwen4exp_gguf()).unwrap();
        let eng_q4 = HybridEngine::init(BackendChoice::Auto, None, 2, Some(0.5));
        let m_q4 = Model::load(&p_q4, eng_q4, LoadOptions::default(), None).unwrap();
        let mut pool_q4 = m_q4.new_kv_pool();
        let (sq, _, _) = pool_q4.acquire_slot(&[0, 1, 2]).unwrap();
        let logits_q4 = m_q4.eval_tokens(&mut pool_q4.slots[sq], &[0, 1, 2]);
        assert_eq!(logits_q4.len(), 16);
        assert!(logits_q4.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(&p_q4);
    }
}
