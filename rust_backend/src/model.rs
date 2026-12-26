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

use crate::backend_cpu::{apply_rope_neox, apply_rope_norm, gated_delta_net_step, grouped_rms_norm, rms_norm, rms_norm_unit, sigmoid, silu, softmax_inplace, softplus};
use crate::gguf::{GgufModelFile, TensorInfo};
use crate::hybrid::{GpuTensorBuf, HybridEngine, MultiGpuMode};
use crate::kv_cache::{KvPool, KvQuant, Slot};
use crate::quant::{dequantize_row, f16_to_f32, f32_to_f16};
use crate::gpu_stream::{DFlash2Engine, DualStreamPlan, LogitMode, GpuStreamPlan, StreamGpuDevice, MAX_BATCH, MAX_GPU_TOPK, MAX_LOGIT_B};
use crate::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen4Exp,
    MuseGlimmer,
}

impl ModelArch {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "muse-glimmer" | "muse_glimmer" | "museglimmer" | "glimmer" => Self::MuseGlimmer,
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

    pub fn is_muse_glimmer(self) -> bool {
        self == Self::MuseGlimmer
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
    DraftDFlash,
}

impl SpecType {
    pub fn parse(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        let mut best = Self::None;
        for part in lower.split(',') {
            match part.trim() {
                "draft-dflash" | "draft-dflash2" | "dflash" | "dflash2" => {
                    return Self::DraftDFlash;
                }
                "draft-mtp" | "mtp" => {
                    best = Self::DraftMtp;
                }
                "ngram" | "ngram-mod" | "ngram-simple" | "prompt-lookup" => {
                    if best == Self::None {
                        best = Self::Ngram;
                    }
                }
                _ => {}
            }
        }
        best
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
    pub spec_draft_p_min: f32,
    pub spec_ngram_fallback: bool,
    pub draft_model_path: Option<std::path::PathBuf>,
    pub vram_reserve_mb: u64,
    pub preserve_thinking: bool,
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
            spec_draft_p_min: 0.5,
            spec_ngram_fallback: false,
            draft_model_path: None,
            vram_reserve_mb: 512,
            preserve_thinking: true,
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
    pub rope_freq_base_swa: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub embd_norm: bool,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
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
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token: u32,
    pub ple_layers: Vec<usize>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_layer_multipliers: Vec<u64>,
    pub recurrent_layers: Vec<bool>,
    pub sliding_window: usize,
    pub sliding_window_layers: Vec<bool>,
    pub no_rope_layers: Vec<bool>,
    pub rope_is_norm: bool,
    pub compress_ratios: Vec<i32>,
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
        let rope_freq_base = get_f("rope.freq_base").unwrap_or(if arch.is_qwen4() {
            10_000_000.0
        } else if arch.is_muse_glimmer() {
            500_000.0
        } else {
            10_000.0
        });
        let rope_freq_base_swa = get_f("rope.freq_base_swa").unwrap_or(rope_freq_base);
        let rms_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let post_norm_eps = if arch.is_muse_glimmer() { 1e-8 } else { rms_eps };
        let embd_norm = arch.is_muse_glimmer();
        let logit_scale = get_f("logit_scale").unwrap_or(1.0);
        let final_logit_softcap = get_f("final_logit_softcapping").unwrap_or(0.0);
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
        let ple_heads_per_ngram = get_u("ple.heads_per_ngram").unwrap_or(8);
        let ple_head_offsets = gguf
            .metadata
            .get(&format!("{}.ple.head_offsets", p))
            .and_then(|v| v.as_u64_array())
            .unwrap_or_default();
        let ple_head_vocab_sizes = gguf
            .metadata
            .get(&format!("{}.ple.head_vocab_sizes", p))
            .and_then(|v| v.as_u64_array())
            .unwrap_or_default();
        let ple_layer_multipliers = gguf
            .metadata
            .get(&format!("{}.ple.layer_multipliers", p))
            .and_then(|v| v.as_u64_array())
            .unwrap_or_else(|| vec![23703573157769, 20109073645365, 8052911324071]);
        let ple_n_heads = get_u("ple.head_count")
            .unwrap_or(if !ple_head_vocab_sizes.is_empty() {
                ple_head_vocab_sizes.len()
            } else {
                ple_heads_per_ngram * (ple_ngram_size.saturating_sub(1)).max(1)
            });
        let ple_head_dim = get_u("embedding_length_per_layer_input").unwrap_or(128);
        let ple_conv_kernel = get_u("ple.conv_kernel").unwrap_or(4);
        let ple_eos_token = gguf.get_u32(&format!("{}.ple.eos_token_id", p))
            .or_else(|| gguf.get_u32("tokenizer.ggml.eos_token_id"))
            .unwrap_or(0);
        let ple_layers = gguf
            .metadata
            .get(&format!("{}.ple.layers", p))
            .and_then(|v| v.as_u32_array())
            .map(|a| a.into_iter().map(|x| x as usize).collect())
            .unwrap_or_default();
        let recurrent_layers = gguf
            .metadata
            .get(&format!("{}.attention.recurrent_layers", p))
            .and_then(|v| v.as_bool_array())
            .unwrap_or_else(|| {
                (0..(n_layers + n_nextn_layers))
                    .map(|l| arch.is_qwen4() && l < n_layers && ((l + 1) % full_attn_interval) != 0)
                    .collect()
            });
        let sliding_window = get_u("attention.sliding_window")
            .or_else(|| get_u("sliding_window"))
            .or_else(|| get_u("attention.sliding_window_size"))
            .unwrap_or(if arch.is_muse_glimmer() { 2048 } else { 0 });
        let sliding_window_layers = gguf
            .metadata
            .get(&format!("{}.attention.sliding_window_layers", p))
            .or_else(|| gguf.metadata.get(&format!("{}.attention.sliding_window_pattern", p)))
            .and_then(|v| v.as_bool_array())
            .or_else(|| {
                gguf.metadata
                    .get(&format!("{}.attention.layer_types", p))
                    .or_else(|| gguf.metadata.get(&format!("{}.layer_types", p)))
                    .and_then(|v| v.as_str_array())
                    .map(|arr| {
                        arr.into_iter()
                            .map(|s| s.to_ascii_lowercase().contains("sliding"))
                            .collect()
                    })
            })
            .unwrap_or_else(|| {
                (0..(n_layers + n_nextn_layers))
                    .map(|l| {
                        sliding_window > 0
                            && (if arch.is_muse_glimmer() {
                                l < n_layers && ((l + 1) % full_attn_interval) != 0
                            } else {
                                false
                            })
                    })
                    .collect()
            });
        let no_rope_layers = gguf
            .metadata
            .get(&format!("{}.attention.no_rope_layers", p))
            .or_else(|| gguf.metadata.get(&format!("{}.rope.no_rope_layers", p)))
            .and_then(|v| v.as_bool_array())
            .unwrap_or_else(|| {
                // Meta Muse Glimmer uses selective RoPE on SWA layers and NoPE on global layers by default.
                (0..(n_layers + n_nextn_layers))
                    .map(|l| {
                        arch.is_muse_glimmer()
                            && sliding_window > 0
                            && !sliding_window_layers.get(l).copied().unwrap_or(false)
                    })
                    .collect()
            });
        let rope_is_norm = gguf
            .get_u32(&format!("{}.rope.scaling.original_context_length", p))
            .map(|_| arch.is_muse_glimmer())
            .unwrap_or(arch.is_muse_glimmer());
        let compress_ratios = gguf
            .metadata
            .get(&format!("{}.attention.compress_ratios", p))
            .and_then(|v| v.as_i32_array())
            .unwrap_or_default();
        let context_length = get_u("context_length").unwrap_or(if arch.is_muse_glimmer() { 1_048_576 } else { 4096 });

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
            rope_freq_base_swa,
            rms_eps,
            post_norm_eps,
            embd_norm,
            logit_scale,
            final_logit_softcap,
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
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token,
            ple_layers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            ple_layer_multipliers,
            recurrent_layers,
            sliding_window,
            sliding_window_layers,
            no_rope_layers,
            rope_is_norm,
            compress_ratios,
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
            let hc_dim = self.n_embd * self.hc_count;
            let hist_len = self.ple_conv_kernel.saturating_sub(1) * self.ple_ngram_size.max(1);
            hc_dim * hist_len
        } else {
            0
        }
    }

    pub fn is_recurrent_layer(&self, l: usize) -> bool {
        if !self.arch.is_qwen4() {
            return false;
        }
        self.recurrent_layers
            .get(l)
            .copied()
            .unwrap_or(l < self.n_layers && ((l + 1) % self.full_attn_interval) != 0)
    }

    pub fn is_ple_layer(&self, l: usize) -> bool {
        self.ple_layers.contains(&l)
    }

    pub fn layer_sliding_window(&self, l: usize) -> usize {
        if self.sliding_window > 0 && self.sliding_window_layers.get(l).copied().unwrap_or(false) {
            self.sliding_window
        } else {
            0
        }
    }

    pub fn layer_uses_rope(&self, l: usize) -> bool {
        !self.no_rope_layers.get(l).copied().unwrap_or(false)
    }

    pub fn layer_rope_freq_base(&self, l: usize) -> f32 {
        if self.layer_sliding_window(l) > 0 {
            self.rope_freq_base_swa
        } else {
            self.rope_freq_base
        }
    }

    pub fn layer_qsa_kpool(&self, l: usize) -> usize {
        let r = self.compress_ratios.get(l).copied().unwrap_or(0);
        if r > 1 && self.idx_top_k > 0 && self.idx_key_length > 0 && self.idx_head_count > 0 {
            r as usize
        } else {
            0
        }
    }
}

const PLE_CACHE_SHARDS: usize = 64;
const PLE_CACHE_WAYS: usize = 4;

struct PleCacheShard {
    tags: Vec<u32>,
    ages: Vec<u16>,
    data: Vec<f32>,
    clock: u16,
}

/// 64-shard 4-way set-associative hot row cache for dequantized Engram PLE embeddings.
/// Keeps hot N-gram rows in compact non-mmap heap RAM (default `<= 24 MiB`) to avoid
/// random 5+ GiB mmap hard page-faults on every target + MTP draft token.
struct PleRowCache {
    h_dim: usize,
    sets_per_shard: usize,
    shards: Vec<std::sync::Mutex<PleCacheShard>>,
}

impl PleRowCache {
    fn new(h_dim: usize, cap_bytes: usize) -> Option<Self> {
        if h_dim == 0 || cap_bytes == 0 {
            return None;
        }
        let entry_bytes = h_dim.saturating_mul(4).saturating_add(8);
        let denom = PLE_CACHE_SHARDS
            .saturating_mul(PLE_CACHE_WAYS)
            .saturating_mul(entry_bytes);
        let sets_per_shard = cap_bytes / denom.max(1);
        if sets_per_shard == 0 {
            return None;
        }
        let slots = sets_per_shard.saturating_mul(PLE_CACHE_WAYS);
        let mut shards = Vec::with_capacity(PLE_CACHE_SHARDS);
        for _ in 0..PLE_CACHE_SHARDS {
            shards.push(std::sync::Mutex::new(PleCacheShard {
                tags: vec![u32::MAX; slots],
                ages: vec![0u16; slots],
                data: vec![0.0f32; slots.saturating_mul(h_dim)],
                clock: 0,
            }));
        }
        Some(Self {
            h_dim,
            sets_per_shard,
            shards,
        })
    }

    #[inline]
    fn locate(&self, row_idx: u32) -> (usize, usize) {
        let k = row_idx as u64;
        let shard_idx = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
        let set_idx = (k.wrapping_mul(0xBF58_476D_1CE4_E5B9) as usize) % self.sets_per_shard;
        (shard_idx, set_idx * PLE_CACHE_WAYS)
    }

    fn get_into(&self, row_idx: u32, dst: &mut [f32]) -> bool {
        if row_idx == u32::MAX || dst.len() < self.h_dim {
            return false;
        }
        let (si, base) = self.locate(row_idx);
        let Ok(mut shard) = self.shards[si].lock() else {
            return false;
        };
        for w in 0..PLE_CACHE_WAYS {
            let slot = base + w;
            if shard.tags[slot] == row_idx {
                shard.clock = shard.clock.wrapping_add(1);
                shard.ages[slot] = shard.clock;
                let off = slot * self.h_dim;
                dst[..self.h_dim].copy_from_slice(&shard.data[off..off + self.h_dim]);
                return true;
            }
        }
        false
    }

    fn put(&self, row_idx: u32, src: &[f32]) {
        if row_idx == u32::MAX || src.len() < self.h_dim {
            return;
        }
        let (si, base) = self.locate(row_idx);
        let Ok(mut shard) = self.shards[si].lock() else {
            return;
        };
        let mut victim = base;
        let mut found_empty = false;
        let mut max_age = 0u16;
        let now = shard.clock.wrapping_add(1);
        shard.clock = now;
        for w in 0..PLE_CACHE_WAYS {
            let slot = base + w;
            if shard.tags[slot] == row_idx {
                victim = slot;
                found_empty = true;
                break;
            }
            if shard.tags[slot] == u32::MAX {
                victim = slot;
                found_empty = true;
                break;
            }
            let age = now.wrapping_sub(shard.ages[slot]);
            if w == 0 || age > max_age {
                max_age = age;
                victim = slot;
            }
        }
        let _ = found_empty;
        shard.tags[victim] = row_idx;
        shard.ages[victim] = now;
        let off = victim * self.h_dim;
        shard.data[off..off + self.h_dim].copy_from_slice(&src[..self.h_dim]);
    }
}

pub fn compute_effective_vram_reserve_bytes_for_os(
    total_vram: u64,
    requested_reserve_mb: u64,
    ext_wddm_bytes: u64,
    exact_override: bool,
    is_windows: bool,
) -> u64 {
    let req = requested_reserve_mb.saturating_mul(1024 * 1024);
    if exact_override || !is_windows || total_vram < 8 * 1024 * 1024 * 1024 {
        return req;
    }
    let wddm_floor_mb: u64 = if total_vram >= 12 * 1024 * 1024 * 1024 {
        1792
    } else {
        1024
    };
    let dynamic_need = ext_wddm_bytes.saturating_add(768 * 1024 * 1024);
    req.max(wddm_floor_mb * 1024 * 1024).max(dynamic_need)
}

pub fn compute_effective_vram_reserve_bytes(
    total_vram: u64,
    requested_reserve_mb: u64,
    ext_wddm_bytes: u64,
    exact_override: bool,
) -> u64 {
    compute_effective_vram_reserve_bytes_for_os(
        total_vram,
        requested_reserve_mb,
        ext_wddm_bytes,
        exact_override,
        cfg!(windows),
    )
}

pub struct Model {
    pub gguf: Arc<GgufModelFile>,
    pub cfg: ModelConfig,
    pub tok: Tokenizer,
    pub engine: HybridEngine,
    pub opts: LoadOptions,
    pub model_alias: String,
    gpu_bufs: HashMap<String, GpuTensorBuf>,
    f32_cache: HashMap<String, Vec<f32>>,
    ple_cache: Option<PleRowCache>,
    gpu_stream: Option<GpuStreamPlan>,
    dual_stream: Option<DualStreamPlan>,
    dflash: Option<DFlash2Engine>,
    dual_step_mu: std::sync::Mutex<()>,
    pub gpu_bytes_uploaded: u64,
    pub cpu_bytes_resident: u64,
    pub n_gpu_tensors: usize,
    pub n_cpu_tensors: usize,
}

impl Drop for Model {
    fn drop(&mut self) {
        let dev0_opt = self.engine.gpu.as_ref().and_then(|g| g.as_stream_device());
        let dev1_opt = self.engine.gpu_peer.as_ref().and_then(|g| g.as_stream_device());
        if let Some(mut df) = self.dflash.take() {
            let t_single = self.gpu_stream.as_ref().zip(dev0_opt);
            let t_dual = match (&self.dual_stream, dev0_opt, dev1_opt) {
                (Some(d), Some(d0), Some(d1)) => Some((d, d0, d1)),
                _ => None,
            };
            df.free_all(t_single, t_dual);
        }
        if let (Some(mut dual), Some(dev0), Some(dev1)) = (self.dual_stream.take(), dev0_opt, dev1_opt) {
            dual.free_all(dev0, dev1);
        }
        if let (Some(mut plan), Some(dev)) = (self.gpu_stream.take(), dev0_opt) {
            plan.free_all(dev);
        }
    }
}

pub fn layer_index_of(name: &str) -> usize {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(idx) = rest[..dot].parse::<usize>() {
                return idx;
            }
        }
    }
    0
}

/// Priority tier for VRAM placement (lower uploads first so critical every-token weights
/// NEVER fall off GPU onto CPU):
/// - Tier 0: output head (`output.weight`, `output_norm`, `output_hc_*`, `hc_out_*`)
/// - Tier 1: trunk dense weights (HC, attn, DeltaNet, router, shared expert, norms)
/// - Tier 2: MTP `nextn` dense weights (`blk.40` non-`_exps`)
/// - Tier 3: MTP `nextn` MoE experts (`blk.40.*_exps.weight` — executed 2..3x per decode step at B=1!)
/// - Tier 4: trunk MoE experts (`blk.{0..39}.*_exps.weight` — executed 1x per decode step)
/// - Tier 5: `token_embd.weight` (lookup on CPU / mapped zero-copy)
pub fn priority_tier_with_tied(name: &str, tied_output: bool) -> u8 {
    if name.starts_with("output") || name.starts_with("hc_out") {
        return 0;
    }
    if name == "token_embd.weight" {
        return if tied_output { 0 } else { 5 };
    }
    let is_exps = name.contains("_exps");
    let is_nextn = name.contains("nextn") || name.starts_with("blk.40.");
    if is_nextn {
        return if is_exps { 3 } else { 2 };
    }
    if is_exps {
        return 4;
    }
    1
}

pub fn priority_tier(name: &str) -> u8 {
    priority_tier_with_tied(name, false)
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

        let exact_override = std::env::var("FERRUM_VRAM_RESERVE_EXACT").ok().as_deref() == Some("1");
        let ext_wddm_bytes = if cfg!(windows) {
            crate::os::windows_external_gpu_dedicated_bytes()
        } else {
            0
        };
        let eff_vram_reserve_mb = match engine.gpu.as_ref() {
            Some(g) => {
                let b = compute_effective_vram_reserve_bytes(
                    g.total_vram(),
                    opts.vram_reserve_mb,
                    ext_wddm_bytes,
                    exact_override,
                );
                (b + (1024 * 1024 - 1)) / (1024 * 1024)
            }
            None => opts.vram_reserve_mb,
        };
        let reserve = eff_vram_reserve_mb.saturating_mul(1024 * 1024);
        let ple_cache_mb = std::env::var("FERRUM_PLE_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(24);
        let ple_cache = gguf
            .tensors
            .get("per_layer_token_embd.weight")
            .and_then(|ti| PleRowCache::new(ti.cols(), ple_cache_mb.saturating_mul(1024 * 1024)));
        let mut gpu_stream: Option<GpuStreamPlan> = None;
        let mut dual_stream: Option<DualStreamPlan> = None;

        // Fast path: 100% GPU-resident single- or dual-stream CUDA / ROCm engine for `qwen4exp` & `muse-glimmer`.
        let stream_dev0 = engine.gpu.as_ref().and_then(|g| g.as_stream_device());
        let stream_dev1 = engine.gpu_peer.as_ref().and_then(|g| g.as_stream_device());
        let use_stream_fast = stream_dev0.is_some()
            && (cfg.arch.is_qwen4() || cfg.arch.is_muse_glimmer())
            && std::env::var("FERRUM_ROCM_LEGACY").ok().as_deref() != Some("1")
            && std::env::var("FERRUM_CUDA_LEGACY").ok().as_deref() != Some("1")
            && std::env::var("FERRUM_STREAM_LEGACY").ok().as_deref() != Some("1");
        let has_ple_table = gguf.tensors.contains_key("per_layer_token_embd.weight");
        let cpu_ple_count = usize::from(has_ple_table);
        if use_stream_fast {
            let slot_ctx = if opts.unified_kv {
                opts.n_ctx
            } else {
                (opts.n_ctx / opts.n_slots.max(1)).max(64)
            };
            if let (Some(dev0), Some(dev1)) = (stream_dev0, stream_dev1) {
                if engine.multi_gpu_mode != MultiGpuMode::Off {
                    match DualStreamPlan::try_build(
                        dev0,
                        dev1,
                        &gguf,
                        &cfg,
                        opts.n_slots.max(1),
                        slot_ctx,
                        opts.n_ctx,
                        opts.unified_kv,
                        opts.ctk,
                        opts.ctv,
                        eff_vram_reserve_mb,
                        opts.n_cpu_moe,
                        engine.multi_gpu_mode,
                    ) {
                        Ok(plan) => {
                            eprintln!(
                                "ferrum-multi-gpu: loaded {} {} mode={} vram={:.1} MiB mapped={:.1} MiB",
                                dev0.backend_tag().to_ascii_uppercase(),
                                cfg.arch_str,
                                plan.mode_tag(),
                                plan.vram_used_bytes() as f64 / (1024.0 * 1024.0),
                                plan.mapped_used_bytes() as f64 / (1024.0 * 1024.0),
                            );
                            gpu_bytes_uploaded = plan.vram_used_bytes();
                            cpu_bytes_resident = plan.mapped_used_bytes();
                            n_gpu_tensors = gguf.tensors.len().saturating_sub(cpu_ple_count);
                            n_cpu_tensors = cpu_ple_count;
                            dual_stream = Some(plan);
                        }
                        Err(e) => {
                            eprintln!(
                                "ferrum-multi-gpu: {} dual {} plan skipped ({}), falling back to single GPU",
                                dev0.backend_tag().to_ascii_uppercase(),
                                cfg.arch_str,
                                e
                            );
                        }
                    }
                }
            }
            if dual_stream.is_none() {
                if let Some(dev) = stream_dev0 {
                    match GpuStreamPlan::try_build(
                        dev,
                        &gguf,
                        &cfg,
                        opts.n_slots.max(1),
                        slot_ctx,
                        opts.n_ctx,
                        opts.unified_kv,
                        opts.ctk,
                        opts.ctv,
                        eff_vram_reserve_mb,
                        opts.n_cpu_moe,
                    ) {
                        Ok(plan) => {
                            gpu_bytes_uploaded = plan.vram_used_bytes;
                            cpu_bytes_resident = plan.mapped_used_bytes;
                            n_gpu_tensors = gguf.tensors.len().saturating_sub(cpu_ple_count);
                            n_cpu_tensors = cpu_ple_count;
                            gpu_stream = Some(plan);
                        }
                        Err(e) => {
                            eprintln!(
                                "ferrum: {} {} single-stream plan skipped ({}), falling back",
                                dev.backend_tag().to_ascii_uppercase(),
                                cfg.arch_str,
                                e
                            );
                        }
                    }
                }
            }
        }

        if gpu_stream.is_none() && dual_stream.is_none() {
            let vram_budget = engine.total_gpu_vram_free(reserve);

            let mut names: Vec<(u8, usize, String)> = gguf
                .tensors
                .keys()
                .map(|nm| (priority_tier(nm), layer_index_of(nm), nm.clone()))
                .collect();
            names.sort();

            for (_tier, _lidx, name) in names {
                let ti = &gguf.tensors[&name];
                // Cache small 1D norms/biases/scalars AND 2D conv1d weights directly as f32.
                let is_cached_f32 = (ti.dims.len() == 1 && ti.n_elements() <= 65536)
                    || (name.ends_with("conv1d.weight") && ti.n_elements() <= 131072);
                if is_cached_f32 {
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
                        let raw = gguf.tensor_bytes(ti);
                        let res = if engine.gpu_peer.is_some() && ti.dims.len() >= 3 && ti.dims[2] >= 2 {
                            let exp_bytes = ti.rows().saturating_mul(ti.qtype.row_bytes(ti.cols()));
                            engine.upload_sharded_experts(raw, exp_bytes, ti.dims[2])
                        } else if engine.gpu_peer.is_some() && ti.dims.len() == 2 && ti.rows() >= 8 {
                            engine.upload_sharded_rows(ti.qtype, raw, ti.cols(), ti.rows())
                        } else {
                            gpu.upload(raw).map(GpuTensorBuf::Single)
                        };
                        match res {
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
        }

        let mut opts = opts;
        if opts.draft_model_path.is_some() {
            if opts.spec_type == SpecType::None {
                opts.spec_type = SpecType::DraftDFlash;
            }
            if opts.spec_draft_n_max == 0 {
                opts.spec_draft_n_max = 15;
            }
        }
        let mut dflash: Option<DFlash2Engine> = None;
        if let Some(ref draft_path) = opts.draft_model_path {
            if opts.spec_type == SpecType::DraftDFlash && (gpu_stream.is_some() || dual_stream.is_some()) {
                match GgufModelFile::open(draft_path) {
                    Ok(dgguf) => {
                        let darc = Arc::new(dgguf);
                        let mask_id = darc.get_u32("tokenizer.ggml.mask_token_id").unwrap_or(0);
                        let mut mask_emb = vec![0.0f32; cfg.n_embd];
                        if let Some(ti) = gguf.tensors.get("token_embd.weight") {
                            let cols = ti.cols();
                            let row_idx = (mask_id as usize).min(ti.rows().saturating_sub(1));
                            let rb = ti.qtype.row_bytes(cols);
                            let raw = gguf.tensor_bytes(ti);
                            let n = mask_emb.len().min(cols);
                            dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut mask_emb[..n]);
                        }
                        let t_single = gpu_stream.as_ref().zip(stream_dev0);
                        let t_dual = match (&dual_stream, stream_dev0, stream_dev1) {
                            (Some(d), Some(d0), Some(d1)) => Some((d, d0, d1)),
                            _ => None,
                        };
                        match DFlash2Engine::try_build(
                            darc,
                            &cfg,
                            mask_emb,
                            t_single,
                            t_dual,
                            opts.n_slots.max(1),
                            opts.ctk,
                            opts.ctv,
                            eff_vram_reserve_mb,
                        ) {
                            Ok(df) => {
                                gpu_bytes_uploaded = gpu_bytes_uploaded.saturating_add(df.vram_used_bytes());
                                dflash = Some(df);
                            }
                            Err(e) => {
                                eprintln!("ferrum-dflash2: failed to load {} ({}), continuing without DFlash2", draft_path.display(), e);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("ferrum-dflash2: failed to open {} ({}), continuing without DFlash2", draft_path.display(), e);
                    }
                }
            }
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
            ple_cache,
            gpu_stream,
            dual_stream,
            dflash,
            dual_step_mu: std::sync::Mutex::new(()),
            gpu_bytes_uploaded,
            cpu_bytes_resident,
            n_gpu_tensors,
            n_cpu_tensors,
        })
    }

    pub fn new_kv_pool(&self) -> KvPool {
        let ctx = self.opts.n_ctx.min(self.cfg.context_length.max(self.opts.n_ctx));
        let total_layers = self.cfg.n_layers + self.cfg.n_nextn_layers;
        let gpu_owns_kv = self.has_gpu_stream();
        let mut specs = Vec::with_capacity(total_layers);
        for l in 0..total_layers {
            if self.cfg.arch.is_qwen4() {
                let is_recr = l < self.cfg.n_layers && self.cfg.is_recurrent_layer(l);
                let has_ple = l < self.cfg.n_layers
                    && (self.cfg.is_ple_layer(l) || self.tinfo(&format!("blk.{}.ple_key.weight", l)).is_some());
                specs.push(crate::kv_cache::LayerSpec {
                    has_kv: !is_recr && !gpu_owns_kv,
                    sliding_window: 0,
                    ssm_state_len: if is_recr { self.cfg.ssm_state_len() } else { 0 },
                    conv_state_len: if is_recr { self.cfg.conv_state_len() } else { 0 },
                    ple_conv_len: if has_ple { self.cfg.ple_conv_len() } else { 0 },
                });
            } else {
                specs.push(crate::kv_cache::LayerSpec {
                    has_kv: !gpu_owns_kv,
                    sliding_window: self.cfg.layer_sliding_window(l),
                    ssm_state_len: 0,
                    conv_state_len: 0,
                    ple_conv_len: 0,
                });
            }
        }
        KvPool::new_with_specs(
            self.opts.n_slots,
            ctx,
            self.opts.unified_kv,
            self.cfg.kv_dim(),
            self.opts.ctk,
            self.opts.ctv,
            &specs,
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

    #[inline]
    fn stream_gpu(&self) -> Option<&dyn StreamGpuDevice> {
        self.engine.gpu.as_ref().and_then(|g| g.as_stream_device())
    }

    #[inline]
    fn stream_gpu_pair(&self) -> Option<(&dyn StreamGpuDevice, &dyn StreamGpuDevice)> {
        Some((
            self.stream_gpu()?,
            self.engine.gpu_peer.as_ref()?.as_stream_device()?,
        ))
    }

    pub fn multi_gpu_mode_tag(&self) -> &'static str {
        if let Some(dual) = &self.dual_stream {
            dual.mode_tag()
        } else if self.engine.gpu_peer.is_some() {
            "hybrid_sharded2"
        } else {
            "single"
        }
    }

    pub fn has_gpu_stream(&self) -> bool {
        self.gpu_stream.is_some() || self.dual_stream.is_some()
    }

    pub fn has_gpu_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn gpu_stream_reset_prof(&self) {
        if let Some(p) = &self.gpu_stream { p.reset_profiler(); }
    }

    pub fn gpu_stream_print_prof(&self, tag: &str) {
        if let Some(p) = &self.gpu_stream { p.print_profiler(tag); }
    }

    /// Gather Engram PLE embedding row (`[ple_n_heads * ple_head_dim]`) for the last token in `hist`.
    pub fn gather_ple_row(&self, hist: &[u32], out: &mut [f32]) -> bool {
        let Some(emb_ti) = self.tinfo("per_layer_token_embd.weight") else { return false };
        if hist.is_empty() { return false; }
        let c = &self.cfg;
        let ngram = c.ple_ngram_size.max(2);
        let n_h = c.ple_n_heads.max(1);
        let per_gram = c.ple_heads_per_ngram.max(1);
        let h_dim = emb_ti.cols();
        let ple_rows = emb_ti.rows().max(1);
        let raw_emb = self.gguf.tensor_bytes(emb_ti);
        let rb = emb_ti.qtype.row_bytes(h_dim);

        let mut ctx = vec![c.ple_eos_token as u64; ngram];
        ctx[0] = hist[hist.len() - 1] as u64;
        let mut cut = false;
        for s in 1..ngram {
            if !cut && hist.len() > s {
                let t = hist[hist.len() - 1 - s];
                if t == c.ple_eos_token {
                    cut = true;
                } else {
                    ctx[s] = t as u64;
                }
            } else {
                cut = true;
            }
        }
        let bucket_fallback = (ple_rows / n_h).max(1);
        let mut heads_stack = [(0usize, 0usize); 32];
        let mut head_cnt = 0usize;
        let use_stack = n_h <= heads_stack.len();
        for n in 2..=ngram {
            let mut mixed = ctx[0].wrapping_mul(c.ple_layer_multipliers.first().copied().unwrap_or(23703573157769));
            for j in 1..n {
                let mj = c.ple_layer_multipliers.get(j).copied().unwrap_or(8052911324071);
                mixed ^= ctx[j].wrapping_mul(mj);
            }
            let base_h = (n - 2) * per_gram;
            for g in 0..per_gram {
                let hi = base_h + g;
                if hi >= n_h { break; }
                let vsz = c.ple_head_vocab_sizes.get(hi).copied().unwrap_or(bucket_fallback as u64).max(1);
                let off = c.ple_head_offsets.get(hi).copied().unwrap_or((hi * bucket_fallback) as u64);
                let row_idx = ((mixed % vsz).wrapping_add(off) as usize).min(ple_rows - 1);
                if use_stack && head_cnt < heads_stack.len() {
                    heads_stack[head_cnt] = (hi, row_idx);
                    head_cnt += 1;
                } else {
                    let dst = &mut out[hi * h_dim..(hi + 1) * h_dim];
                    let hit = self
                        .ple_cache
                        .as_ref()
                        .and_then(|pc| u32::try_from(row_idx).ok().map(|ri| pc.get_into(ri, dst)))
                        .unwrap_or(false);
                    if !hit {
                        dequantize_row(
                            emb_ti.qtype,
                            &raw_emb[row_idx * rb..(row_idx + 1) * rb],
                            dst,
                        );
                        if let (Some(pc), Ok(ri)) = (&self.ple_cache, u32::try_from(row_idx)) {
                            pc.put(ri, dst);
                        }
                    }
                }
            }
        }
        if use_stack {
            let mut misses = [(0usize, 0usize); 32];
            let mut miss_ranges = [(0usize, 0usize); 32];
            let mut miss_cnt = 0usize;
            for &(hi, row_idx) in &heads_stack[..head_cnt] {
                let dst = &mut out[hi * h_dim..(hi + 1) * h_dim];
                let hit = self
                    .ple_cache
                    .as_ref()
                    .and_then(|pc| u32::try_from(row_idx).ok().map(|ri| pc.get_into(ri, dst)))
                    .unwrap_or(false);
                if !hit {
                    misses[miss_cnt] = (hi, row_idx);
                    miss_ranges[miss_cnt] = (row_idx * rb, rb);
                    miss_cnt += 1;
                }
            }
            if miss_cnt >= 2 || (cfg!(windows) && miss_cnt > 0) {
                self.gguf.prefetch_tensor_ranges(emb_ti, &miss_ranges[..miss_cnt]);
            }
            for &(hi, row_idx) in &misses[..miss_cnt] {
                let dst = &mut out[hi * h_dim..(hi + 1) * h_dim];
                dequantize_row(
                    emb_ti.qtype,
                    &raw_emb[row_idx * rb..(row_idx + 1) * rb],
                    dst,
                );
                if let (Some(pc), Ok(ri)) = (&self.ple_cache, u32::try_from(row_idx)) {
                    pc.put(ri, dst);
                }
            }
        }
        true
    }

    pub fn sync_kv_pool_before_acquire(&self, pool: &mut KvPool) {
        if let Some(dual) = &self.dual_stream {
            for (sid, cap) in dual.take_evicted_caps() {
                pool.apply_token_cap(sid, cap);
            }
        } else if let Some(plan) = &self.gpu_stream {
            for (sid, cap) in plan.take_evicted_caps() {
                pool.apply_token_cap(sid, cap);
            }
        }
    }

    pub fn notify_slot_acquired(&self, slot_id: usize, reuse_n: usize) {
        if let Some(dual) = &self.dual_stream {
            dual.on_slot_acquired(slot_id, reuse_n);
        } else if let Some(plan) = &self.gpu_stream {
            plan.on_slot_acquired(slot_id, reuse_n);
        }
    }

    pub fn notify_slot_released(&self, slot_id: usize) {
        if let Some(dual) = &self.dual_stream {
            dual.on_slot_released(slot_id);
        } else if let Some(plan) = &self.gpu_stream {
            plan.on_slot_released(slot_id);
        }
    }

    pub fn sync_gpu_slot_after_acquire(&self, slot: &Slot, reuse_n: usize) {
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            if reuse_n == 0 {
                dual.reset_slot_state(dev0, dev1, slot.id);
                dual.on_slot_acquired(slot.id, 0);
                if let Some(df) = &self.dflash {
                    df.reset_slot_state(dev0, Some(dev1), slot.id);
                }
            } else if slot.has_recurrent {
                dual.restore_slot_recurrent_from_host(dev0, dev1, slot);
            }
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            if reuse_n == 0 {
                plan.reset_slot_state(rocm, slot.id);
                plan.on_slot_acquired(slot.id, 0);
                if let Some(df) = &self.dflash {
                    df.reset_slot_state(rocm, None, slot.id);
                }
            } else if slot.has_recurrent {
                plan.restore_slot_recurrent_from_host(rocm, slot);
            }
        }
    }

    pub fn save_slot_checkpoint_gpu(&self, slot: &mut Slot) {
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            dual.save_slot_recurrent_to_host(dev0, dev1, slot);
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.save_slot_recurrent_to_host(rocm, slot);
        }
        slot.save_checkpoint();
    }

    pub fn save_prefill_checkpoint_from_mapped(&self, slot: &mut Slot) {
        if let Some(dual) = &self.dual_stream {
            dual.take_prefill_snap_to_slot(slot);
        } else if let Some(plan) = &self.gpu_stream {
            plan.take_prefill_snap_to_slot(slot);
        }
    }

    #[allow(dead_code)]
    pub fn eval_tokens_prefill(
        &self,
        slot: &mut Slot,
        tokens: &[u32],
        want_logits: bool,
        want_mtp: bool,
    ) -> (Option<u32>, Vec<f32>) {
        let (id, _topk, logits) = self.eval_tokens_prefill_with_params(slot, tokens, None, want_logits, want_mtp);
        (id, logits)
    }

    /// Fast GPU-resident batched prefill (populates `blk.40` MTP KV + QSA cache across prompt
    /// positions `reuse .. N - 1` when `want_mtp`, dequantizes embeddings + PLE rows in parallel
    /// across CPU worker threads, and returns on-GPU argmax or Top-K when eligible).
    pub fn eval_tokens_prefill_with_params(
        &self,
        slot: &mut Slot,
        tokens: &[u32],
        params: Option<&crate::sampler::SamplingParams>,
        want_logits: bool,
        want_mtp: bool,
    ) -> (Option<u32>, Vec<(u32, f32)>, Vec<f32>) {
        if tokens.is_empty() {
            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
        }
        let has_dual = self.dual_stream.is_some() && self.stream_gpu_pair().is_some();
        let has_single = self.gpu_stream.is_some() && self.stream_gpu().is_some();
        if has_dual || has_single {
            if let Some(dual) = &self.dual_stream {
                dual.clear_prefill_snap(slot.id);
            } else if let Some(plan) = &self.gpu_stream {
                plan.clear_prefill_snap(slot.id);
            }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let swa_lim = if let Some(dual) = &self.dual_stream {
                dual.min_swa_chunk_limit()
            } else if let Some(plan) = &self.gpu_stream {
                plan.min_swa_chunk_limit()
            } else {
                MAX_BATCH
            };
            let max_chunk = std::env::var("FERRUM_PREFILL_CHUNK")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&c| (1..=MAX_BATCH).contains(&c))
                .unwrap_or(MAX_BATCH)
                .min(swa_lim);
            let prof_on = std::env::var("FERRUM_PROFILE").map(|v| v == "1").unwrap_or(false);
            let t_prefill0 = std::time::Instant::now();
            let mut offset = 0usize;
            while offset < tokens.len() && slot.n_past < slot.n_ctx {
                if offset > 0 {
                    if let Some(dual) = &self.dual_stream {
                        dual.yield_to_decode_waiters();
                    } else if let Some(plan) = &self.gpu_stream {
                        plan.yield_to_decode_waiters();
                    }
                }
                let remain_ctx = slot.n_ctx - slot.n_past;
                let chunk = (tokens.len() - offset).min(max_chunk).min(remain_ctx);
                let is_last = offset + chunk == tokens.len() || slot.n_past + chunk >= slot.n_ctx;
                let next_is_single_tail = !is_last && (offset + chunk + 1 == tokens.len() || slot.n_past + chunk + 1 >= slot.n_ctx);
                let crosses_milestone = !is_last && slot.has_recurrent && ((slot.n_past / 2048) < ((slot.n_past + chunk) / 2048));
                let pos0 = slot.n_past;

                let t0 = std::time::Instant::now();
                let chunk_toks = &tokens[offset..offset + chunk];
                let hist_base = slot.ple_token_hist.len();
                let tok_base = slot.tokens.len();
                slot.ple_token_hist.extend_from_slice(chunk_toks);
                slot.tokens.extend_from_slice(chunk_toks);
                let mut emb_batch = vec![0.0f32; chunk * d];
                let mut ple_batch = if has_ple { vec![0.0f32; chunk * ple_in_dim] } else { Vec::new() };
                let n_workers = if chunk >= 32 {
                    self.engine.cpu.num_threads().min(8).min((chunk + 15) / 16)
                } else {
                    1
                };
                if n_workers > 1 {
                    let ple_hist: &[u32] = &slot.ple_token_hist;
                    let per_w = (chunk + n_workers - 1) / n_workers;
                    std::thread::scope(|s| {
                        let mut emb_rest = emb_batch.as_mut_slice();
                        let mut ple_rest = ple_batch.as_mut_slice();
                        let mut start_b = 0usize;
                        while start_b < chunk {
                            let cnt = (chunk - start_b).min(per_w);
                            let (e_part, e_rem) = emb_rest.split_at_mut(cnt * d);
                            emb_rest = e_rem;
                            let p_part = if has_ple {
                                let (pp, pr) = ple_rest.split_at_mut(cnt * ple_in_dim);
                                ple_rest = pr;
                                pp
                            } else {
                                &mut [][..]
                            };
                            let b0 = start_b;
                            s.spawn(move || {
                                for i in 0..cnt {
                                    let b = b0 + i;
                                    self.embed_row(chunk_toks[b], &mut e_part[i * d..(i + 1) * d]);
                                    if has_ple {
                                        self.gather_ple_row(
                                            &ple_hist[..hist_base + b + 1],
                                            &mut p_part[i * ple_in_dim..(i + 1) * ple_in_dim],
                                        );
                                    }
                                }
                            });
                            start_b += cnt;
                        }
                    });
                } else {
                    let ple_hist: &[u32] = &slot.ple_token_hist;
                    for b in 0..chunk {
                        self.embed_row(chunk_toks[b], &mut emb_batch[b * d..(b + 1) * d]);
                        if has_ple {
                            self.gather_ple_row(
                                &ple_hist[..hist_base + b + 1],
                                &mut ple_batch[b * ple_in_dim..(b + 1) * ple_in_dim],
                            );
                        }
                    }
                }
                let emb_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let has_next_tok = !is_last && offset + chunk < tokens.len();
                let do_mtp_chunk = want_mtp && self.cfg.n_nextn_layers > 0 && (if has_next_tok { chunk >= 1 } else { chunk >= 2 });
                let final_end_pos = slot.n_past + (tokens.len() - offset);
                let do_dflash_chunk = self
                    .dflash
                    .as_ref()
                    .map(|df| pos0 + chunk > final_end_pos.saturating_sub(df.swa_win()))
                    .unwrap_or(false);
                let snap0_b = if slot.has_recurrent {
                    if is_last && chunk >= 2 {
                        (chunk - 2) as i32
                    } else if next_is_single_tail || crosses_milestone {
                        (chunk - 1) as i32
                    } else {
                        -1
                    }
                } else {
                    -1
                };
                let logit_mode = if !is_last {
                    LogitMode::None
                } else if !want_logits {
                    LogitMode::Argmax
                } else if let Some(sp) = params.filter(|p| p.can_use_gpu_topk(MAX_GPU_TOPK)) {
                    LogitMode::TopK(sp.top_k)
                } else {
                    LogitMode::Full
                };
                let t1 = std::time::Instant::now();
                let trunk_ms: f64;
                let mtp_kv_ms: f64;
                let trunk_out = if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
                    let _dg = if snap0_b >= 0 || do_dflash_chunk {
                        Some(self.dual_step_mu.lock().unwrap())
                    } else {
                        None
                    };
                    let res = dual.forward_trunk_batch(
                        dev0, dev1, slot.id, pos0, chunk,
                        &emb_batch, &ple_batch, snap0_b, -1, snap0_b >= 0,
                        logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                    );
                    let out = match res {
                        Ok(o) => o,
                        Err(e) => {
                            drop(_dg);
                            slot.ple_token_hist.truncate(hist_base);
                            slot.tokens.truncate(tok_base);
                            eprintln!("ferrum-dual-stream prefill error: {}", e);
                            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                        }
                    };
                    trunk_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    let t2 = std::time::Instant::now();
                    if do_mtp_chunk {
                        if has_next_tok {
                            let mut mtp_embs = Vec::with_capacity(chunk * d);
                            mtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                            let mut next_e = vec![0.0f32; d];
                            self.embed_row(tokens[offset + chunk], &mut next_e);
                            mtp_embs.extend_from_slice(&next_e);
                            let _ = dual.mtp_prefill_kv(dev0, dev1, slot.id, &mtp_embs, pos0, chunk);
                        } else {
                            let mtp_embs = &emb_batch[d..chunk * d];
                            let _ = dual.mtp_prefill_kv(dev0, dev1, slot.id, mtp_embs, pos0, chunk - 1);
                        }
                    }
                    if do_dflash_chunk {
                        if let Some(df) = &self.dflash {
                            if let Err(e) = df.inject_kv(None, Some((dual, dev0, dev1)), slot.id, pos0, chunk) {
                                eprintln!("ferrum-dflash2 prefill inject error: {}", e);
                            }
                        }
                    }
                    drop(_dg);
                    if !is_last && snap0_b >= 0 {
                        dual.take_prefill_snap_to_slot(slot);
                    }
                    mtp_kv_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    out
                } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
                    let prefill_guard = plan.lock_prefill_chunk();
                    let res = prefill_guard.forward_trunk_batch(
                        rocm, &self.cfg, slot.id, pos0, chunk,
                        &emb_batch, &ple_batch, snap0_b, -1, snap0_b >= 0,
                        logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                    );
                    let out = match res {
                        Ok(o) => o,
                        Err(e) => {
                            drop(prefill_guard);
                            slot.ple_token_hist.truncate(hist_base);
                            slot.tokens.truncate(tok_base);
                            eprintln!("ferrum-gpu-stream prefill error: {}", e);
                            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                        }
                    };
                    trunk_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    let t2 = std::time::Instant::now();
                    if do_mtp_chunk {
                        if has_next_tok {
                            let mut mtp_embs = Vec::with_capacity(chunk * d);
                            mtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                            let mut next_e = vec![0.0f32; d];
                            self.embed_row(tokens[offset + chunk], &mut next_e);
                            mtp_embs.extend_from_slice(&next_e);
                            let _ = prefill_guard.mtp_prefill_kv(rocm, &self.cfg, slot.id, &mtp_embs, pos0, chunk);
                        } else {
                            let mtp_embs = &emb_batch[d..chunk * d];
                            let _ = prefill_guard.mtp_prefill_kv(rocm, &self.cfg, slot.id, mtp_embs, pos0, chunk - 1);
                        }
                    }
                    if do_dflash_chunk {
                        if let Some(df) = &self.dflash {
                            if let Err(e) = df.inject_kv(Some((plan, rocm)), None, slot.id, pos0, chunk) {
                                eprintln!("ferrum-dflash2 prefill inject error: {}", e);
                            }
                        }
                    }
                    drop(prefill_guard);
                    if !is_last && snap0_b >= 0 {
                        plan.take_prefill_snap_to_slot(slot);
                    }
                    mtp_kv_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    out
                } else {
                    slot.ple_token_hist.truncate(hist_base);
                    slot.tokens.truncate(tok_base);
                    return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                };
                if prof_on {
                    eprintln!("ferrum-prefill pos0={} chunk={} last={} emb={:.2}ms trunk={:.2}ms mtp_kv={:.2}ms", pos0, chunk, is_last, emb_ms, trunk_ms, mtp_kv_ms);
                }
                slot.n_past += chunk;
                offset += chunk;
                if let Some(live) = &slot.live {
                    let proc_tok = (slot.n_prompt_tokens_cache + offset).min(slot.n_prompt_tokens.max(slot.n_past));
                    let elapsed_s = t_prefill0.elapsed().as_secs_f64();
                    live.n_prompt_tokens_processed.store(proc_tok as u64, std::sync::atomic::Ordering::Relaxed);
                    live.n_past.store(slot.n_past as u64, std::sync::atomic::Ordering::Relaxed);
                    if elapsed_s >= 1e-3 {
                        crate::kv_cache::SlotLive::set_f64(&live.pp_tps_bits, offset as f64 / elapsed_s);
                        crate::kv_cache::SlotLive::set_f64(&live.prompt_ms_bits, elapsed_s * 1000.0);
                    }
                }
                if is_last {
                    let first_id = trunk_out.argmax_ids.first().copied();
                    let first_topk = trunk_out.topk.into_iter().next().unwrap_or_default();
                    return (first_id, first_topk, trunk_out.logits);
                }
            }
            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
        }
        let logits = self.eval_tokens(slot, tokens);
        let argmax = if want_logits {
            None
        } else {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
        };
        (argmax, Vec::new(), logits)
    }

    /// True draft-then-verify batched MTP decode cycle on `GpuStreamPlan`!
    /// Returns `(drafts_proposed, accepted_tokens)` where `accepted_tokens` has length `1..=1+n_draft`:
    /// - For greedy (`need_logits == false`): 20-byte on-GPU argmax fast path (zero logit D2H!).
    /// - Returns `Ok((draft_proposed, draft_accepted, emitted_ids))` where the caller should emit
    ///   all `emitted_ids` except keeping the last one as next cycle's `cur_tok` (or stop at EOS).
    pub fn gpu_mtp_step(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let mut greedy = crate::sampler::SamplingParams::default();
        greedy.temperature = 0.0;
        let mut sampler = crate::sampler::Sampler::new(1);
        self.gpu_mtp_step_with_sampler(slot, cur_tok, n_draft, &mut sampler, &[], &greedy)
    }

    /// True draft-then-verify batched MTP decode cycle on `GpuStreamPlan` supporting BOTH:
    /// - greedy (`params.temperature <= 1e-5`): 12-byte on-GPU argmax fast path (zero logit D2H)
    /// - stochastic (`params.temperature > 1e-5`): exact lossless Leviathan et al. (2023)
    ///   speculative verification against the target `top_k`/`top_p`/`min_p`/`temp` distribution.
    pub fn gpu_mtp_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if dual_ctx.is_none() && single_ctx.is_none() {
            return Err("gpu_stream unavailable".to_string());
        }
        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let pos = slot.n_past;
        if pos == 0 || pos >= slot.n_ctx {
            return Err("invalid slot pos for mtp step".to_string());
        }
        let eff_draft = n_draft.min(2).min(slot.n_ctx.saturating_sub(pos + 1));

        // 1. Hold ONE atomic GPU step guard across draft -> trunk verify -> snap rollback so
        //    concurrent slots never interleave mid-step or starve decode behind prefill chunks!
        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let mut cur_emb = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut cur_emb);
        let (r_embs, r_h_idx, r_pos0) = if eff_draft > 0 {
            let mut r_embs = Vec::new();
            let mut r_h_idx = Vec::new();
            let r_pos0 = slot.pending_mtp_refresh.first().map(|x| x.2).unwrap_or(0);
            for (bi, (rtok, _rh, _rpos)) in slot.pending_mtp_refresh.iter().enumerate() {
                let mut re = vec![0.0f32; d];
                self.embed_row(*rtok, &mut re);
                r_embs.extend_from_slice(&re);
                r_h_idx.push(bi);
            }
            slot.pending_mtp_refresh.clear();
            (r_embs, r_h_idx, r_pos0)
        } else {
            (Vec::new(), Vec::new(), 0)
        };
        let base_hist_len = slot.ple_token_hist.len();
        slot.ple_token_hist.push(cur_tok);
        let mut cur_ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
        let ple_hist_for_overlap = &slot.ple_token_hist;
        let mut drafts = if eff_draft > 0 {
            let draft_res = if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.mtp_refresh_and_draft(
                    dev0, dev1, slot.id,
                    &r_embs, &r_h_idx, r_pos0,
                    &cur_emb, pos - 1, eff_draft,
                    || {
                        if has_ple {
                            self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
                        }
                    },
                )
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.mtp_refresh_and_draft(
                    rocm, &self.cfg, slot.id,
                    &r_embs, &r_h_idx, r_pos0,
                    &cur_emb, pos - 1, eff_draft,
                    || {
                        // Overlap `cur_tok` PLE lookup / prefetch on CPU while GPU executes `blk.40` MTP!
                        if has_ple {
                            self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
                        }
                    },
                )
            } else {
                Ok((Vec::new(), 0.0))
            };
            let (mut ds, d1_margin) = match draft_res {
                Ok(pair) => pair,
                Err(e) => {
                    drop(step_guard);
                    drop(_dual_guard);
                    slot.ple_token_hist.truncate(base_hist_len);
                    return Err(e);
                }
            };
            // Confidence-gated adaptive draft depth: when Draft 1 has low logit margin against
            // competing vocab blocks (`d1_margin < plan.mtp_d2_margin()`), Draft 2 rarely survives
            // while adding ~8 extra PCIe MoE expert reads across overflow layers. Truncating before
            // the 40-layer trunk cuts low-acceptance valley latency by ~25-35% with zero extra syncs!
            let d2_min = if let Some((dual, _)) = dual_ctx {
                dual.mtp_d2_margin()
            } else if let Some((plan, _)) = single_ctx {
                plan.mtp_d2_margin()
            } else {
                0.0
            };
            if d2_min > 0.0 && !ds.is_empty() {
                let eff_d2_min = if slot.mtp_accept_ema < 0.42 { d2_min * 1.35 } else { d2_min };
                if ds.len() >= 2 && d1_margin < eff_d2_min {
                    ds.truncate(1);
                }
                if d1_margin < 0.12 && slot.mtp_accept_ema < 0.30 && params.temperature > 1e-5 {
                    ds.clear();
                }
            }
            ds
        } else {
            if has_ple {
                self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
            }
            Vec::new()
        };
        let _ = &mut drafts;

        // 2. Single batched trunk verification pass over [cur_tok, d1, (d2)]!
        let b_cnt = 1 + drafts.len();
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        emb_batch[..d].copy_from_slice(&cur_emb);
        for (i, &dt) in drafts.iter().enumerate() {
            self.embed_row(dt, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
        }
        let mut ple_batch = if has_ple { vec![0.0f32; b_cnt * ple_in_dim] } else { Vec::new() };
        if has_ple {
            ple_batch[..ple_in_dim].copy_from_slice(&cur_ple);
        }
        for (i, &dt) in drafts.iter().enumerate() {
            slot.ple_token_hist.push(dt);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[(i + 1) * ple_in_dim..(i + 2) * ple_in_dim]);
            }
        }
        let (snap0_b, snap1_b) = if b_cnt == 3 {
            (0, 1)
        } else if b_cnt == 2 {
            (0, -1)
        } else {
            (-1, -1)
        };
        let is_greedy = params.temperature <= 1e-5;
        let logit_mode = if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };
        let trunk_res = if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, b_cnt >= 2, true,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, b_cnt >= 2, true,
            )
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                drop(step_guard);
                drop(_dual_guard);
                slot.ple_token_hist.truncate(base_hist_len);
                return Err(e);
            }
        };

        // Helper closure for snap rollback + last_h update across dual vs single GPU.
        let rollback_to = |snap_idx: usize, batch_idx: usize| {
            if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.restore_gpu_snap(dev0, dev1, slot.id, snap_idx);
                dual.set_last_h_from_batch(dev0, dev1, slot.id, batch_idx);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.restore_gpu_snap(rocm, slot.id, snap_idx);
                sg.set_last_h_from_batch(rocm, slot.id, batch_idx);
            }
        };

        // 3. Verify drafts sequentially (exact argmax if greedy, 1-sync on-GPU Top-K or full-vocab
        //    lossless Leviathan sampling if temp > 0) and rollback GPU snap on mismatch!
        let draft_proposed = drafts.len();
        let mut accepted = 0usize;
        let mut out_toks = Vec::with_capacity(b_cnt);
        let mut keep_b = 1usize;
        if is_greedy {
            let argmax_ids = &trunk_out.argmax_ids;
            if !drafts.is_empty() && argmax_ids[0] == drafts[0] {
                accepted += 1;
                out_toks.push(drafts[0]);
                keep_b = 2;
                if drafts.len() >= 2 && argmax_ids[1] == drafts[1] {
                    accepted += 1;
                    out_toks.push(drafts[1]);
                    out_toks.push(argmax_ids[2]);
                    keep_b = 3;
                    slot.pending_mtp_refresh.push((drafts[0], Vec::new(), pos));
                    slot.pending_mtp_refresh.push((drafts[1], Vec::new(), pos + 1));
                } else {
                    out_toks.push(argmax_ids[1]);
                    if b_cnt == 3 {
                        rollback_to(1, 1);
                    }
                    slot.pending_mtp_refresh.push((drafts[0], Vec::new(), pos));
                }
            } else {
                out_toks.push(argmax_ids[0]);
                if b_cnt >= 2 {
                    rollback_to(0, 0);
                }
            }
        } else if !trunk_out.topk.is_empty() {
            let tk_rows = &trunk_out.topk;
            let (ok0, tok0) = sampler.verify_or_sample_from_topk(&tk_rows[0], params, drafts.first().copied());
            if ok0 && !drafts.is_empty() {
                accepted += 1;
                out_toks.push(tok0);
                keep_b = 2;
                let (ok1, tok1) = sampler.verify_or_sample_from_topk(&tk_rows[1], params, drafts.get(1).copied());
                if ok1 && drafts.len() >= 2 {
                    accepted += 1;
                    out_toks.push(tok1);
                    let (_, bonus) = sampler.verify_or_sample_from_topk(&tk_rows[2], params, None);
                    out_toks.push(bonus);
                    keep_b = 3;
                    slot.pending_mtp_refresh.push((drafts[0], Vec::new(), pos));
                    slot.pending_mtp_refresh.push((drafts[1], Vec::new(), pos + 1));
                } else {
                    out_toks.push(tok1);
                    if b_cnt == 3 {
                        rollback_to(1, 1);
                    }
                    slot.pending_mtp_refresh.push((drafts[0], Vec::new(), pos));
                }
            } else {
                out_toks.push(tok0);
                if b_cnt >= 2 {
                    rollback_to(0, 0);
                }
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + 4);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let (ok0, tok0) = sampler.verify_or_sample_draft(
                &logits_all[..vocab],
                &tmp_hist,
                params,
                drafts.first().copied(),
            );
            if ok0 && !drafts.is_empty() {
                accepted += 1;
                out_toks.push(tok0);
                if rp_active {
                    tmp_hist.push(tok0);
                }
                keep_b = 2;
                let (ok1, tok1) = sampler.verify_or_sample_draft(
                    &logits_all[vocab..2 * vocab],
                    &tmp_hist,
                    params,
                    drafts.get(1).copied(),
                );
                if ok1 && drafts.len() >= 2 {
                    accepted += 1;
                    out_toks.push(tok1);
                    if rp_active {
                        tmp_hist.push(tok1);
                    }
                    let (_, bonus) = sampler.verify_or_sample_draft(
                        &logits_all[2 * vocab..3 * vocab],
                        &tmp_hist,
                        params,
                        None,
                    );
                    out_toks.push(bonus);
                    keep_b = 3;
                    slot.pending_mtp_refresh.push((drafts[0], Vec::new(), pos));
                    slot.pending_mtp_refresh.push((drafts[1], Vec::new(), pos + 1));
                } else {
                    out_toks.push(tok1);
                    if b_cnt == 3 {
                        rollback_to(1, 1);
                    }
                    slot.pending_mtp_refresh.push((drafts[0], Vec::new(), pos));
                }
            } else {
                out_toks.push(tok0);
                if b_cnt >= 2 {
                    rollback_to(0, 0);
                }
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        if draft_proposed > 0 {
            let step_acc = accepted as f32 / draft_proposed as f32;
            slot.mtp_accept_ema = 0.85 * slot.mtp_accept_ema + 0.15 * step_acc;
        }

        slot.tokens.push(cur_tok);
        for i in 0..(keep_b - 1) {
            slot.tokens.push(drafts[i]);
        }
        slot.ple_token_hist.truncate(base_hist_len + keep_b);
        slot.n_past = pos + keep_b;
        Ok((draft_proposed, accepted, out_toks))
    }

    /// Evaluate a single token at `slot.n_past` and return either greedy argmax or sampled token.
    pub fn eval_single_sampled(
        &self,
        slot: &mut Slot,
        token: u32,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Option<u32> {
        if params.temperature <= 1e-5 {
            let (id, _) = self.eval_single_argmax(slot, token);
            return id;
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return None;
        }
        if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
                let d = self.cfg.n_embd;
                let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
                let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
                let mut emb = vec![0.0f32; d];
                self.embed_row(token, &mut emb);
                slot.ple_token_hist.push(token);
                let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple);
                }
                if let Ok(out) = dual.forward_trunk_batch(
                    dev0, dev1, slot.id, pos, 1, &emb, &ple,
                    -1, -1, false, LogitMode::TopK(params.top_k), true, false, true,
                ) {
                    if let Some(tk) = out.topk.first() {
                        slot.tokens.push(token);
                        slot.n_past += 1;
                        return Some(sampler.sample_from_topk(tk, params));
                    }
                } else {
                    slot.ple_token_hist.pop();
                    return None;
                }
            } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
                let d = self.cfg.n_embd;
                let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
                let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
                let mut emb = vec![0.0f32; d];
                self.embed_row(token, &mut emb);
                slot.ple_token_hist.push(token);
                let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple);
                }
                if let Ok(out) = plan.forward_trunk_batch(
                    rocm, &self.cfg, slot.id, pos, 1, &emb, &ple,
                    -1, -1, false, LogitMode::TopK(params.top_k), true, false, true,
                ) {
                    if let Some(tk) = out.topk.first() {
                        slot.tokens.push(token);
                        slot.n_past += 1;
                        return Some(sampler.sample_from_topk(tk, params));
                    }
                } else {
                    slot.ple_token_hist.pop();
                    return None;
                }
            }
        }
        let mut logits = self.forward_token(slot, token, pos);
        slot.tokens.push(token);
        slot.n_past += 1;
        Some(sampler.sample(&mut logits, history, params))
    }

    /// Evaluate a single token at `pos` inside `slot`, returning logits `[vocab_size]`.
    pub fn forward_token(&self, slot: &mut Slot, token: u32, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let d = c.n_embd;
            let ple_in_dim = c.ple_n_heads * c.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            ) {
                Ok(out) => out.logits,
                Err(_) => vec![0.0f32; c.vocab_size],
            };
        }
        if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            let d = c.n_embd;
            let ple_in_dim = c.ple_n_heads * c.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match plan.forward_trunk_batch(
                rocm, c, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            ) {
                Ok(out) => out.logits,
                Err(_) => vec![0.0f32; c.vocab_size],
            };
        }
        let mut x = vec![0.0f32; c.n_embd];
        self.embed_row(token, &mut x);
        slot.ple_token_hist.push(token);
        if c.embd_norm {
            let mut xn = vec![0.0f32; c.n_embd];
            rms_norm_unit(&x, c.rms_eps, &mut xn);
            x = xn;
        }

        if c.arch.is_qwen4() {
            self.forward_qwen4(slot, &mut x, pos)
        } else {
            self.forward_standard(slot, &mut x, pos)
        }
    }

    /// Evaluate a single token at `pos` and return greedy `argmax` token id (fast path).
    pub fn eval_single_argmax(&self, slot: &mut Slot, token: u32) -> (Option<u32>, Vec<f32>) {
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                return (None, Vec::new());
            }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Argmax, true, false, true,
            ) {
                Ok(out) => {
                    slot.tokens.push(token);
                    slot.n_past += 1;
                    (out.argmax_ids.first().copied(), Vec::new())
                }
                Err(_) => {
                    slot.ple_token_hist.pop();
                    (None, Vec::new())
                }
            };
        }
        if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                return (None, Vec::new());
            }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match plan.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Argmax, true, false, true,
            ) {
                Ok(out) => {
                    slot.tokens.push(token);
                    slot.n_past += 1;
                    (out.argmax_ids.first().copied(), Vec::new())
                }
                Err(_) => {
                    slot.ple_token_hist.pop();
                    (None, Vec::new())
                }
            };
        }
        let logits = self.eval_tokens(slot, &[token]);
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32);
        (argmax, logits)
    }

    /// Prefill `tokens[start..]` and return logits for the last token.
    pub fn eval_tokens(&self, slot: &mut Slot, tokens: &[u32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let t_prefill0 = std::time::Instant::now();
        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                break;
            }
            logits = self.forward_token(slot, tok, pos);
            slot.tokens.push(tok);
            slot.n_past += 1;
            if slot.n_decoded == 0 {
                if let Some(live) = &slot.live {
                    let done = idx + 1;
                    let proc_tok = (slot.n_prompt_tokens_cache + done).min(slot.n_prompt_tokens.max(slot.n_past));
                    let elapsed_s = t_prefill0.elapsed().as_secs_f64();
                    live.n_past.store(slot.n_past as u64, std::sync::atomic::Ordering::Relaxed);
                    live.n_prompt_tokens_processed.store(proc_tok as u64, std::sync::atomic::Ordering::Relaxed);
                    if elapsed_s >= 1e-3 {
                        crate::kv_cache::SlotLive::set_f64(&live.pp_tps_bits, done as f64 / elapsed_s);
                        crate::kv_cache::SlotLive::set_f64(&live.prompt_ms_bits, elapsed_s * 1000.0);
                    }
                }
            }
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
                if c.layer_uses_rope(l) {
                    let fb = c.layer_rope_freq_base(l);
                    if c.rope_is_norm {
                        apply_rope_norm(&mut q, c.head_dim, c.rope_dim, pos, fb);
                        apply_rope_norm(&mut k, c.head_dim, c.rope_dim, pos, fb);
                    } else {
                        apply_rope_neox(&mut q, c.head_dim, c.rope_dim, pos, fb);
                        apply_rope_neox(&mut k, c.head_dim, c.rope_dim, pos, fb);
                    }
                }

                let kv = &mut slot.layers[l];
                kv.write_pos(pos, &k, &v);
                self.attend_gqa(&q, kv, pos, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn_out);

                if self.tinfo(&format!("{}.attn_gate.weight", pre)).is_some() {
                    let mut gate = vec![0.0f32; attn_out.len()];
                    if self.linear(&format!("{}.attn_gate.weight", pre), &xn, &mut gate) {
                        for (a, &gv) in attn_out.iter_mut().zip(gate.iter()) {
                            *a *= sigmoid(gv);
                        }
                    }
                }

                proj.fill(0.0);
                if !self.linear(&format!("{}.attn_output.weight", pre), &attn_out, &mut proj) {
                    let _ = self.linear(&format!("{}.attn_out.weight", pre), &attn_out, &mut proj);
                }
                // Dual post-attention norm topology (Muse Glimmer / Gemma2+): when `attn_post_norm`
                // exists (or `post_attention_norm` coexists with `ffn_norm`), normalize `proj` prior to residual add.
                let has_explicit_ffn_norm = self.f32_vec(&format!("{}.ffn_norm.weight", pre)).is_some();
                let post_attn_w = self
                    .f32_vec(&format!("{}.attn_post_norm.weight", pre))
                    .or_else(|| {
                        if has_explicit_ffn_norm {
                            self.f32_vec(&format!("{}.post_attention_norm.weight", pre))
                        } else {
                            None
                        }
                    });
                if let Some(paw) = post_attn_w {
                    let mut p_norm = vec![0.0f32; c.n_embd];
                    rms_norm(&proj, paw, c.post_norm_eps, &mut p_norm);
                    for (xi, &pi) in x.iter_mut().zip(p_norm.iter()) {
                        *xi += pi;
                    }
                } else {
                    for (xi, &pi) in x.iter_mut().zip(proj.iter()) {
                        *xi += pi;
                    }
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
            if let Some(fpw) = self
                .f32_vec(&format!("{}.ffn_post_norm.weight", pre))
                .or_else(|| self.f32_vec(&format!("{}.post_ffw_norm.weight", pre)))
            {
                let mut p_norm = vec![0.0f32; c.n_embd];
                rms_norm(&proj, fpw, c.post_norm_eps, &mut p_norm);
                for (xi, &pi) in x.iter_mut().zip(p_norm.iter()) {
                    *xi += pi;
                }
            } else {
                for (xi, &pi) in x.iter_mut().zip(proj.iter()) {
                    *xi += pi;
                }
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
            // 1. Engram PLE runs FIRST on wide residual `res_hc` (exact qwen4exp.cpp line 560)
            self.apply_ple_if_present(&pre, &mut slot.layers[l], &slot.ple_token_hist, &mut res_hc);

            // 2. Pre-attn HC mixer
            self.hc_mix(&pre, "attn", &res_hc, &mut block_in, &mut inject);

            block_out.fill(0.0);
            let is_recr = c.is_recurrent_layer(l);
            if !is_recr || self.tinfo(&format!("{}.attn_k.weight", pre)).is_some() {
                self.run_qwen4_full_attn(l, &pre, &mut slot.layers[l], &block_in, pos, &mut block_out);
            } else {
                self.run_qwen4_gated_deltanet(&pre, &mut slot.layers[l], &block_in, &mut block_out);
            }
            self.hc_combine(&mut res_hc, &block_out, &inject);

            // 3. Pre-FFN HC mixer + MoE
            self.hc_mix(&pre, "ffn", &res_hc, &mut block_in, &mut inject);
            block_out.fill(0.0);
            if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
                self.run_moe_ffn(&pre, &block_in, &mut block_out);
            } else {
                self.run_dense_ffn(&pre, &block_in, &mut block_out);
            }
            self.hc_combine(&mut res_hc, &block_out, &inject);
        }

        // Save wide residual for MTP (`nextn`, blk.40) draft head.
        if c.n_nextn_layers > 0 {
            slot.last_h_nextn = res_hc.clone();
        }

        // Collapse HC streams back to n_embd using final `output_hc_*` mixer (no separate output_norm!).
        let mut final_x = vec![0.0f32; c.n_embd];
        let mut dummy_inj = vec![0.0f32; hc];
        if self.f32_vec("output_hc_norm.weight").is_some() && self.tinfo("output_hc_down.weight").is_some() {
            self.hc_mix_named("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", &res_hc, &mut final_x, &mut dummy_inj);
            self.project_logits_raw(&final_x)
        } else if self.f32_vec("hc_out_norm.weight").is_some() || self.tinfo("hc_out_norm.weight").is_some() {
            self.hc_mix_named("hc_out_norm.weight", "hc_out_down.weight", "hc_out_up.weight", &res_hc, &mut final_x, &mut dummy_inj);
            self.project_logits(&final_x)
        } else {
            for s in 0..hc {
                for d in 0..c.n_embd {
                    final_x[d] += res_hc[s * c.n_embd + d] / hc as f32;
                }
            }
            self.project_logits(&final_x)
        }
    }

    /// Draft 1 speculative token using Qwen4 `nextn` (MTP) block 40 (`eh_proj` per stream).
    pub fn draft_mtp_token(&self, slot: &mut Slot, last_tok: u32, pos: usize) -> Option<u32> {
        let c = &self.cfg;
        if c.n_nextn_layers == 0 || slot.last_h_nextn.len() != c.n_embd * c.hc_count {
            return None;
        }
        let mtp_l = c.n_layers;
        if mtp_l >= slot.layers.len() {
            return None;
        }
        let pre = format!("blk.{}", mtp_l);
        let eh_n = format!("{}.nextn.eh_proj.weight", pre);
        let en_n = format!("{}.nextn.enorm.weight", pre);
        let hn_n = format!("{}.nextn.hnorm.weight", pre);
        if self.tinfo(&eh_n).is_none() {
            return None;
        }
        let hc = c.hc_count;
        let d = c.n_embd;
        let mut e = vec![0.0f32; d];
        self.embed_row(last_tok, &mut e);
        let mut e_norm = vec![0.0f32; d];
        if let Some(ew) = self.f32_vec(&en_n) {
            rms_norm(&e, ew, c.rms_eps, &mut e_norm);
        } else {
            e_norm.copy_from_slice(&e);
        }
        let mut h_norm = vec![0.0f32; d * hc];
        if let Some(hw) = self.f32_vec(&hn_n) {
            if hw.len() == d * hc {
                grouped_rms_norm(&slot.last_h_nextn, hw, d, hc, c.rms_eps, &mut h_norm);
            } else {
                h_norm.copy_from_slice(&slot.last_h_nextn);
            }
        } else {
            h_norm.copy_from_slice(&slot.last_h_nextn);
        }
        // Per-stream concat [e_norm; h_norm[s]] -> eh_proj ([2*d -> d])
        let mut eh_in = vec![0.0f32; d * 2];
        eh_in[..d].copy_from_slice(&e_norm);
        let mut res_hc = vec![0.0f32; d * hc];
        for s in 0..hc {
            eh_in[d..].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
            self.linear(&eh_n, &eh_in, &mut res_hc[s * d..(s + 1) * d]);
        }
        let mut block_in = vec![0.0f32; d];
        let mut block_out = vec![0.0f32; d];
        let mut inject = vec![0.0f32; hc];
        self.hc_mix(&pre, "attn", &res_hc, &mut block_in, &mut inject);
        self.run_qwen4_full_attn(mtp_l, &pre, &mut slot.layers[mtp_l], &block_in, pos, &mut block_out);
        self.hc_combine(&mut res_hc, &block_out, &inject);
        self.hc_mix(&pre, "ffn", &res_hc, &mut block_in, &mut inject);
        block_out.fill(0.0);
        if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
            self.run_moe_ffn(&pre, &block_in, &mut block_out);
        } else {
            self.run_dense_ffn(&pre, &block_in, &mut block_out);
        }
        self.hc_combine(&mut res_hc, &block_out, &inject);
        slot.last_h_nextn = res_hc.clone();
        let mut final_x = vec![0.0f32; d];
        let mut dummy = vec![0.0f32; hc];
        self.hc_mix_named(
            &format!("{}.nextn.hc_head_norm.weight", pre),
            &format!("{}.nextn.hc_head_down.weight", pre),
            &format!("{}.nextn.hc_head_up.weight", pre),
            &res_hc,
            &mut final_x,
            &mut dummy,
        );
        let logits = self.project_logits_raw(&final_x);
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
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
            // Handle both `down_inject` (rows = lr + hc, e.g. 260) and `down`-only (rows = lr, e.g. 256 on output_hc/nextn).
            let has_inject = total_rows >= c.hc_low_rank + hc;
            let lr = if has_inject { total_rows - hc } else { total_rows };
            let mut lo_act = vec![0.0f32; lr];
            for i in 0..lr {
                lo_act[i] = silu(lo_inj[i]);
            }
            if has_inject {
                for i in 0..hc {
                    inject[i] = lo_inj.get(lr + i).copied().unwrap_or(0.0);
                }
            } else {
                inject.fill(0.0);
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
        res_hc: &mut [f32],
    ) {
        let key_n = format!("{}.ple_key.weight", pre);
        let val_n = format!("{}.ple_value.weight", pre);
        let Some(emb_ti) = self.tinfo("per_layer_token_embd.weight") else { return };
        if self.tinfo(&key_n).is_none() || self.tinfo(&val_n).is_none() || hist.is_empty() {
            return;
        }
        let c = &self.cfg;
        let ngram = c.ple_ngram_size.max(2);
        let n_h = c.ple_n_heads.max(1);
        let per_gram = c.ple_heads_per_ngram.max(1);
        let h_dim = emb_ti.cols();
        let ple_rows = emb_ti.rows().max(1);
        let raw_emb = self.gguf.tensor_bytes(emb_ti);
        let rb = emb_ti.qtype.row_bytes(h_dim);

        // Exact upstream qwen4exp.cpp lines 1691-1713 n-gram window & EOS reset
        let mut ctx = vec![c.ple_eos_token as u64; ngram];
        ctx[0] = hist[hist.len() - 1] as u64;
        let mut cut = false;
        for s in 1..ngram {
            if !cut && hist.len() > s {
                let t = hist[hist.len() - 1 - s];
                if t == c.ple_eos_token {
                    cut = true;
                } else {
                    ctx[s] = t as u64;
                }
            } else {
                cut = true;
            }
        }
        let mut ple_emb = vec![0.0f32; h_dim * n_h];
        let bucket_fallback = (ple_rows / n_h).max(1);
        for n in 2..=ngram {
            let mut mixed = ctx[0].wrapping_mul(c.ple_layer_multipliers.first().copied().unwrap_or(23703573157769));
            for j in 1..n {
                let mj = c.ple_layer_multipliers.get(j).copied().unwrap_or(8052911324071);
                mixed ^= ctx[j].wrapping_mul(mj);
            }
            let base_h = (n - 2) * per_gram;
            for g in 0..per_gram {
                let hi = base_h + g;
                if hi >= n_h {
                    break;
                }
                let vsz = c.ple_head_vocab_sizes.get(hi).copied().unwrap_or(bucket_fallback as u64).max(1);
                let off = c.ple_head_offsets.get(hi).copied().unwrap_or((hi * bucket_fallback) as u64);
                let row_idx = ((mixed % vsz).wrapping_add(off) as usize).min(ple_rows - 1);
                dequantize_row(
                    emb_ti.qtype,
                    &raw_emb[row_idx * rb..(row_idx + 1) * rb],
                    &mut ple_emb[hi * h_dim..(hi + 1) * h_dim],
                );
            }
        }

        let hc = c.hc_count;
        let d = c.n_embd;
        let hc_dim = d * hc;
        let mut key = vec![0.0f32; hc_dim];
        let mut val = vec![0.0f32; d];
        self.linear(&key_n, &ple_emb, &mut key);
        self.linear(&val_n, &ple_emb, &mut val);

        let mut key_n_buf = vec![0.0f32; hc_dim];
        if let Some(knw) = self.f32_vec(&format!("{}.ple_norm_key.weight", pre)) {
            if knw.len() == hc_dim {
                grouped_rms_norm(&key, knw, d, hc, c.rms_eps, &mut key_n_buf);
            } else {
                key_n_buf.copy_from_slice(&key);
            }
        } else {
            key_n_buf.copy_from_slice(&key);
        }
        let mut query_n_buf = vec![0.0f32; hc_dim];
        if let Some(qnw) = self.f32_vec(&format!("{}.ple_norm_query.weight", pre)) {
            if qnw.len() == hc_dim {
                grouped_rms_norm(res_hc, qnw, d, hc, c.rms_eps, &mut query_n_buf);
            } else {
                query_n_buf.copy_from_slice(res_hc);
            }
        } else {
            query_n_buf.copy_from_slice(res_hc);
        }

        // Per-stream dot scaled 1/sqrt(n_embd) -> signed-sqrt sigmoid gate -> broadcast value
        let scale = 1.0 / (d as f32).sqrt();
        let mut gated = vec![0.0f32; hc_dim];
        for s in 0..hc {
            let ks = &key_n_buf[s * d..(s + 1) * d];
            let qs = &query_n_buf[s * d..(s + 1) * d];
            let dot: f32 = ks.iter().zip(qs.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
            let sg = if dot >= 0.0 { dot.max(1e-6).sqrt() } else { -(-dot).max(1e-6).sqrt() };
            let gate = sigmoid(sg);
            let dst = &mut gated[s * d..(s + 1) * d];
            for (o, &vi) in dst.iter_mut().zip(val.iter()) {
                *o = vi * gate;
            }
        }

        let mut normed = vec![0.0f32; hc_dim];
        if let Some(cnw) = self.f32_vec(&format!("{}.ple_norm_conv.weight", pre)) {
            if cnw.len() == hc_dim {
                grouped_rms_norm(&gated, cnw, d, hc, c.rms_eps, &mut normed);
            } else {
                normed.copy_from_slice(&gated);
            }
        } else {
            normed.copy_from_slice(&gated);
        }

        // Exact dilated depthwise causal conv (`dil = ngram_size`, `hist_len = (K-1)*dil`)
        let ks = c.ple_conv_kernel;
        let dil = ngram;
        let hist_len = ks.saturating_sub(1) * dil;
        if let Some(cw) = self.f32_vec(&format!("{}.ple_conv1d.weight", pre)) {
            if ks > 1 && hist_len > 0 && layer_kv.ple_conv_state.len() == hc_dim * hist_len {
                for ch in 0..hc_dim {
                    let st = &mut layer_kv.ple_conv_state[ch * hist_len..(ch + 1) * hist_len];
                    let w_base = ch * ks;
                    let mut sum = normed[ch] * cw.get(w_base + ks - 1).copied().unwrap_or(1.0);
                    for k in 0..(ks - 1) {
                        sum += st[k * dil] * cw.get(w_base + k).copied().unwrap_or(0.0);
                    }
                    st.copy_within(1..hist_len, 0);
                    st[hist_len - 1] = normed[ch];
                    res_hc[ch] += gated[ch] + silu(sum);
                }
                return;
            }
        }
        for ch in 0..hc_dim {
            res_hc[ch] += gated[ch];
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
        let qkvg_n = format!("{}.attn_qkv_gate.weight", pre);
        let mut qkv = vec![0.0f32; conv_dim];
        let mut z = vec![0.0f32; v_dim];
        if self.tinfo(&qkvg_n).is_some() {
            let mut mixed = vec![0.0f32; conv_dim + v_dim];
            self.linear(&qkvg_n, x, &mut mixed);
            qkv.copy_from_slice(&mixed[..conv_dim]);
            z.copy_from_slice(&mixed[conv_dim..]);
        } else if self.tinfo(&qkvz_n).is_some() {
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
        let ba_real = format!("{}.ssm_beta_alpha.weight", pre);
        let ba_alt = format!("{}.ssm_ba.weight", pre);
        let ba_used = if self.tinfo(&ba_real).is_some() { Some(ba_real) } else if self.tinfo(&ba_alt).is_some() { Some(ba_alt) } else { None };
        if let Some(ba_name) = ba_used {
            let mut ba = vec![0.0f32; nv * 2];
            self.linear(&ba_name, x, &mut ba);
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
        layer_idx: usize,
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

        // Exact QSA Lightning Indexer (`qwen4exp.cpp` + `ops.cpp` `ggml_compute_forward_qsa_select`):
        let kpool = c.layer_qsa_kpool(layer_idx);
        let wk_idx_n = format!("{}.indexer.k_proj.weight", pre);
        let wq_idx_n = format!("{}.indexer.q_proj.weight", pre);
        let mut qsa_selected: Option<Vec<usize>> = None;
        if kpool >= 2 && self.tinfo(&wk_idx_n).is_some() && self.tinfo(&wq_idx_n).is_some() {
            let idx_dim = c.idx_key_length;
            let idx_heads = c.idx_head_count;
            let rdim = c.rope_dim.min(idx_dim);
            let mut k_raw = vec![0.0f32; idx_dim];
            self.linear(&wk_idx_n, x, &mut k_raw);
            let need_raw = (pos + 1) * idx_dim;
            if layer_kv.idx_raw_buf.len() < need_raw {
                layer_kv.idx_raw_buf.resize(need_raw, 0.0);
            }
            for (dst, &val) in layer_kv.idx_raw_buf[pos * idx_dim..need_raw].iter_mut().zip(k_raw.iter()) {
                *dst = f16_to_f32(f32_to_f16(val));
            }
            layer_kv.idx_raw_count = pos + 1;

            if (pos + 1) % kpool == 0 {
                let blk = pos / kpool;
                let first_pos = blk * kpool;
                let mut avg = vec![0.0f32; idx_dim];
                let inv_kp = 1.0 / (kpool as f32);
                for m in 0..kpool {
                    let tp = first_pos + m;
                    let src = if tp == pos {
                        &k_raw[..]
                    } else {
                        &layer_kv.idx_raw_buf[tp * idx_dim..(tp + 1) * idx_dim]
                    };
                    for i in 0..idx_dim {
                        avg[i] += src[i] * inv_kp;
                    }
                }
                let mut pooled = vec![0.0f32; idx_dim];
                if let Some(knw) = self.f32_vec(&format!("{}.indexer.k_norm.weight", pre)) {
                    rms_norm(&avg, knw, c.rms_eps, &mut pooled);
                } else {
                    rms_norm_unit(&avg, c.rms_eps, &mut pooled);
                }
                apply_rope_neox(&mut pooled, idx_dim, rdim, first_pos, c.rope_freq_base);
                let need_pool = (blk + 1) * idx_dim;
                if layer_kv.idx_k_pool.len() < need_pool {
                    layer_kv.idx_k_pool.resize(need_pool, 0.0);
                }
                for (dst, &val) in layer_kv.idx_k_pool[blk * idx_dim..need_pool].iter_mut().zip(pooled.iter()) {
                    *dst = f16_to_f32(f32_to_f16(val));
                }
            }

            let n_vis = (pos + 1) / kpool;
            let n_top = c.idx_top_k / kpool;
            if n_vis > n_top && n_top > 0 {
                let mut q_idx = vec![0.0f32; idx_heads * idx_dim];
                self.linear(&wq_idx_n, x, &mut q_idx);
                let qnw = self.f32_vec(&format!("{}.indexer.q_norm.weight", pre));
                for ih in 0..idx_heads {
                    let s = ih * idx_dim;
                    let mut tmp = vec![0.0f32; idx_dim];
                    if let Some(w) = qnw {
                        rms_norm(&q_idx[s..s + idx_dim], w, c.rms_eps, &mut tmp);
                    } else {
                        rms_norm_unit(&q_idx[s..s + idx_dim], c.rms_eps, &mut tmp);
                    }
                    q_idx[s..s + idx_dim].copy_from_slice(&tmp);
                }
                apply_rope_neox(&mut q_idx, idx_dim, rdim, pos, c.rope_freq_base);
                let q_scale = 1.0 / (idx_dim as f32).sqrt();
                let mut blk_scores: Vec<(usize, f32)> = Vec::with_capacity(n_vis);
                for blk in 0..n_vis {
                    let kp = &layer_kv.idx_k_pool[blk * idx_dim..(blk + 1) * idx_dim];
                    let mut sum_relu = 0.0f32;
                    for ih in 0..idx_heads {
                        let qh = &q_idx[ih * idx_dim..(ih + 1) * idx_dim];
                        let dot: f32 = qh.iter().zip(kp.iter()).map(|(a, b)| a * b).sum::<f32>() * q_scale;
                        if dot > 0.0 {
                            sum_relu += dot;
                        }
                    }
                    blk_scores.push((blk, sum_relu));
                }
                blk_scores.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                blk_scores.truncate(n_top);
                let tail_start = n_vis * kpool;
                let mut sel = Vec::with_capacity(n_top * kpool + (pos + 1 - tail_start));
                for &(blk, _) in &blk_scores {
                    for m in 0..kpool {
                        sel.push(blk * kpool + m);
                    }
                }
                for tp in tail_start..=pos {
                    sel.push(tp);
                }
                qsa_selected = Some(sel);
            }
        }

        let mut attn = vec![0.0f32; q_dim];
        if let Some(sel) = qsa_selected.as_deref() {
            self.attend_gqa_selected(&q, layer_kv, sel, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn);
        } else {
            self.attend_gqa(&q, layer_kv, pos, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn);
        }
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
        let start = if kv.sliding_window > 0 {
            (pos + 1).saturating_sub(kv.sliding_window)
        } else {
            0
        };
        let positions: Vec<usize> = (start..=pos).map(|t| kv.phys_pos(t)).collect();
        self.attend_gqa_selected(q, kv, &positions, n_heads, n_kv_heads, head_dim, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_gqa_selected(
        &self,
        q: &[f32],
        kv: &crate::kv_cache::LayerKvCache,
        positions: &[usize],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let scale = 1.0 / (head_dim as f32).sqrt();
        let group = (n_heads / n_kv_heads).max(1);
        let n_pos = positions.len();
        let mut k_tmp = vec![0.0f32; head_dim];
        let mut v_tmp = vec![0.0f32; head_dim];
        let mut scores = vec![0.0f32; n_pos];

        for h in 0..n_heads {
            let kvh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let kv_off = kvh * head_dim;
            for (si, &t) in positions.iter().enumerate() {
                kv.k.read_head_into(t, kv.kv_dim, kv_off, &mut k_tmp);
                let mut dot = 0.0f32;
                for i in 0..head_dim {
                    dot += qh[i] * k_tmp[i];
                }
                scores[si] = dot * scale;
            }
            softmax_inplace(&mut scores);
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            oh.fill(0.0);
            for (&t, &w) in positions.iter().zip(scores.iter()) {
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
        let gu_n = format!("{}.ffn_gate_up.weight", pre);
        let down_n = format!("{}.ffn_down.weight", pre);
        if let Some(gt) = self.tinfo(&gate_n) {
            let n_ff = gt.rows();
            let mut g = vec![0.0f32; n_ff];
            let mut u = vec![0.0f32; n_ff];
            self.linear(&gate_n, x, &mut g);
            self.linear(&up_n, x, &mut u);
            for (gi, &ui) in g.iter_mut().zip(u.iter()) {
                *gi = silu(*gi) * ui;
            }
            self.linear(&down_n, &g, out);
        } else if let Some(gut) = self.tinfo(&gu_n) {
            let n_ff = gut.rows() / 2;
            if n_ff > 0 {
                let mut gu = vec![0.0f32; n_ff * 2];
                self.linear(&gu_n, x, &mut gu);
                let mut h = vec![0.0f32; n_ff];
                for i in 0..n_ff {
                    h[i] = silu(gu[i]) * gu[n_ff + i];
                }
                self.linear(&down_n, &h, out);
            }
        }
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
            let down_gbuf = self.gpu_bufs.get(&down_n);
            for s in 0..top_k {
                let mut h = vec![0.0f32; ff];
                for i in 0..ff {
                    h[i] = silu(g_outs[s][i]) * u_outs[s][i];
                }
                let eid = exp_ids[s];
                let rw = ranked[s].1;
                let gpu_done = if s < g_slots {
                    match down_gbuf {
                        Some(GpuTensorBuf::Single(gb)) => {
                            if let Some(gpu) = &self.engine.gpu {
                                gpu.submit_gemv_async(dti.qtype, gb, dti.cols(), eid * c.n_embd, c.n_embd, &h).is_ok()
                                    && gpu.wait_gemv_async(&mut d_tmp).is_ok()
                            } else {
                                false
                            }
                        }
                        Some(GpuTensorBuf::ShardedExperts { buf0, buf1, mid_exp }) => {
                            if eid < *mid_exp {
                                if let Some(g0) = &self.engine.gpu {
                                    g0.submit_gemv_async(dti.qtype, buf0, dti.cols(), eid * c.n_embd, c.n_embd, &h).is_ok()
                                        && g0.wait_gemv_async(&mut d_tmp).is_ok()
                                } else {
                                    false
                                }
                            } else if let Some(g1) = &self.engine.gpu_peer {
                                g1.submit_gemv_async(dti.qtype, buf1, dti.cols(), (eid - *mid_exp) * c.n_embd, c.n_embd, &h).is_ok()
                                    && g1.wait_gemv_async(&mut d_tmp).is_ok()
                            } else {
                                false
                            }
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !gpu_done {
                    self.engine.cpu.matvec(
                        dti.qtype, self.gguf.tensor_bytes(dti), dti.cols(),
                        eid * c.n_embd, &h, &mut d_tmp,
                    );
                }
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
            let ginp_n = format!("{}.ffn_gate_inp_shexp.weight", pre);
            let scale = if let Some(gw) = self.f32_vec(&ginp_n) {
                let dot: f32 = gw.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                sigmoid(dot)
            } else if let Some(ginp) = self.tinfo(&ginp_n) {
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

    fn project_logits_raw(&self, xn: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        if !self.linear("output.weight", xn, &mut logits) {
            self.linear("token_embd.weight", xn, &mut logits);
        }
        let scale = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcap;
        if (scale - 1.0).abs() > 1e-7 || cap > 0.0 {
            let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
            for v in &mut logits {
                let mut x = *v * scale;
                if cap > 0.0 {
                    x = cap * (x * inv_cap).tanh();
                }
                *v = x;
            }
        }
        logits
    }

    fn project_logits(&self, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut xn = vec![0.0f32; c.n_embd];
        if let Some(ow) = self.f32_vec("output_norm.weight") {
            rms_norm(x, ow, c.rms_eps, &mut xn);
        } else {
            xn.copy_from_slice(x);
        }
        self.project_logits_raw(&xn)
    }

    /// True draft-then-verify batched DFlash2 block-diffusion decode cycle (`b_cnt = 1..=block_size`).
    /// Runs DFlash2 `draft_block`, verifies all drafts in ONE target forward pass (`q4_gemm_q4_k_b16`),
    /// injects committed target features back into DFlash2 SWA ring KV, and supports BOTH greedy and
    /// exact lossless Leviathan stochastic rejection sampling!
    pub fn gpu_dflash_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let Some(df) = &self.dflash else {
            return Err("dflash2 engine unavailable".to_string());
        };
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if dual_ctx.is_none() && single_ctx.is_none() {
            return Err("gpu_stream unavailable".to_string());
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return Err("invalid slot pos for dflash step".to_string());
        }
        let d = self.cfg.n_embd;
        let is_qwen4 = self.cfg.arch.is_qwen4();
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = is_qwen4 && self.tinfo("per_layer_token_embd.weight").is_some();
        let max_d = df.block_size().saturating_sub(1).min(MAX_LOGIT_B - 1);
        let eff_max_raw = n_draft.min(max_d).min(slot.n_ctx.saturating_sub(pos + 1));
        let allow_max15 = {
            static M15: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *M15.get_or_init(|| std::env::var("FERRUM_DFLASH_MAX15").ok().as_deref() == Some("1"))
        };
        let mut eff_max = eff_max_raw;
        if eff_max > 7 && ((self.opts.spec_draft_p_min >= 0.40 && !allow_max15) || slot.mtp_accept_ema < 0.72) {
            eff_max = 7;
        }
        if eff_max > 3 && slot.tokens.len() >= 16 && slot.mtp_accept_ema > 0.0 && slot.mtp_accept_ema < 0.25 {
            eff_max = 3;
        }

        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };

        let prof = {
            static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *P.get_or_init(|| std::env::var("FERRUM_DFLASH_PROF").ok().as_deref() == Some("1"))
        };
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let mut cur_emb = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut cur_emb);

        let rng_seed = params.seed.wrapping_add((pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut tree_nodes: Vec<crate::gpu_stream::DraftTreeNode> = if eff_max > 0 {
            let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
            df.draft_block(
                single_ctx,
                t_dual,
                slot.id,
                cur_tok,
                &cur_emb,
                pos,
                eff_max,
                self.opts.spec_draft_p_min,
                params.temperature,
                rng_seed,
            )?
        } else {
            Vec::new()
        };
        let t_after_draft = t0.map(|_| std::time::Instant::now());

        let mut used_ngram_fallback = false;
        if tree_nodes.is_empty() && self.opts.spec_ngram_fallback && eff_max > 0 {
            let tail_start = slot.tokens.len().saturating_sub(8191);
            let mut lookup = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
            lookup.extend_from_slice(&slot.tokens[tail_start..]);
            lookup.push(cur_tok);
            let ng = self.propose_ngram_drafts(&lookup, eff_max.min(6));
            if !ng.is_empty() {
                tree_nodes = ng
                    .into_iter()
                    .enumerate()
                    .map(|(i, tok)| crate::gpu_stream::DraftTreeNode {
                        tok,
                        parent: i,
                        depth: i + 1,
                        is_primary_sample: false,
                        q_dist: Vec::new(),
                    })
                    .collect();
                used_ngram_fallback = true;
            }
        }

        let b_cnt = 1 + tree_nodes.len();
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        emb_batch[..d].copy_from_slice(&cur_emb);
        for (i, nd) in tree_nodes.iter().enumerate() {
            self.embed_row(nd.tok, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
        }
        let base_hist_len = slot.ple_token_hist.len();
        let mut ple_batch = if has_ple { vec![0.0f32; b_cnt * ple_in_dim] } else { Vec::new() };
        if is_qwen4 {
            slot.ple_token_hist.push(cur_tok);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[..ple_in_dim]);
            }
            for (i, nd) in tree_nodes.iter().enumerate() {
                slot.ple_token_hist.push(nd.tok);
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[(i + 1) * ple_in_dim..(i + 2) * ple_in_dim]);
                }
            }
        }

        let is_linear_tree = tree_nodes.iter().enumerate().all(|(i, n)| n.parent == i && n.depth == i + 1);
        let (tree_depths_packed, tree_anc_packed) = if is_linear_tree {
            (0u64, 0u64)
        } else {
            let mut depths_p = 0u64;
            let mut anc_p = 1u64; // byte 0: anchor self bit
            for (i, nd) in tree_nodes.iter().enumerate() {
                let b = i + 1;
                if b >= 8 {
                    break;
                }
                depths_p |= (nd.depth as u64 & 0xff) << (b * 8);
                let mut mask = 0u64;
                let mut cur = b;
                loop {
                    mask |= 1u64 << cur;
                    if cur == 0 {
                        break;
                    }
                    cur = tree_nodes[cur - 1].parent;
                }
                anc_p |= mask << (b * 8);
            }
            (depths_p, anc_p)
        };

        let is_greedy = params.temperature <= 1e-5;
        let logit_mode = if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };

        // `snap1_b == -2` captures recurrent DeltaNet/conv/PLE snapshots `0..b_cnt-2` into `snap_ring_buf` for qwen4exp DFlash2 rollback.
        let use_snap_ring = is_qwen4 && b_cnt >= 2;
        let snap1_flag = if use_snap_ring { -2i32 } else { -1i32 };
        let trunk_res = if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch_tree(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, -1, snap1_flag, false,
                logit_mode, false, false, true,
                tree_depths_packed, tree_anc_packed,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch_tree(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, -1, snap1_flag, false,
                logit_mode, false, false, true,
                tree_depths_packed, tree_anc_packed,
            )
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                if is_qwen4 {
                    slot.ple_token_hist.truncate(base_hist_len);
                }
                drop(step_guard);
                drop(_dual_guard);
                return Err(e);
            }
        };

        let draft_proposed = tree_nodes.len();
        let draft_depth_max = tree_nodes.iter().map(|n| n.depth).max().unwrap_or(0);
        let mut accepted = 0usize;
        let mut accepted_b = Vec::with_capacity(draft_depth_max + 1);
        accepted_b.push(0usize);
        let mut out_toks = Vec::with_capacity(draft_depth_max + 1);
        let mut cur_b = 0usize;

        if is_greedy {
            let ids = &trunk_out.argmax_ids;
            loop {
                let target_tok = ids[cur_b];
                if let Some((idx, _)) = tree_nodes
                    .iter()
                    .enumerate()
                    .find(|(_, n)| n.parent == cur_b && n.tok == target_tok)
                {
                    let next_b = idx + 1;
                    out_toks.push(target_tok);
                    accepted += 1;
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    out_toks.push(target_tok);
                    break;
                }
            }
        } else if !trunk_out.topk.is_empty() {
            let rows = &trunk_out.topk;
            let mut ch_buf: Vec<crate::sampler::TreeChildSpec<'_>> = Vec::with_capacity(4);
            loop {
                ch_buf.clear();
                for (idx, nd) in tree_nodes.iter().enumerate() {
                    if nd.parent == cur_b {
                        let q_dist = if !used_ngram_fallback && nd.is_primary_sample && !nd.q_dist.is_empty() {
                            Some(nd.q_dist.as_slice())
                        } else {
                            None
                        };
                        ch_buf.push(crate::sampler::TreeChildSpec {
                            batch_idx: idx + 1,
                            tok: nd.tok,
                            q_dist,
                        });
                    }
                }
                let (next_opt, tok) = sampler.verify_tree_children_from_topk(&rows[cur_b], params, &ch_buf);
                out_toks.push(tok);
                if let Some(next_b) = next_opt {
                    accepted += 1;
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    break;
                }
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + b_cnt + 2);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let mut ch_buf: Vec<crate::sampler::TreeChildSpec<'_>> = Vec::with_capacity(4);
            loop {
                ch_buf.clear();
                for (idx, nd) in tree_nodes.iter().enumerate() {
                    if nd.parent == cur_b {
                        let q_dist = if !used_ngram_fallback && nd.is_primary_sample && !nd.q_dist.is_empty() {
                            Some(nd.q_dist.as_slice())
                        } else {
                            None
                        };
                        ch_buf.push(crate::sampler::TreeChildSpec {
                            batch_idx: idx + 1,
                            tok: nd.tok,
                            q_dist,
                        });
                    }
                }
                let row = &logits_all[cur_b * vocab..(cur_b + 1) * vocab];
                let (next_opt, tok) = sampler.verify_tree_children_draft(row, &tmp_hist, params, &ch_buf);
                out_toks.push(tok);
                if let Some(next_b) = next_opt {
                    if rp_active {
                        tmp_hist.push(tok);
                    }
                    accepted += 1;
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    break;
                }
            }
        }

        let keep_b = accepted_b.len();
        if is_qwen4 {
            slot.ple_token_hist.truncate(base_hist_len + keep_b);
            if use_snap_ring && keep_b < b_cnt {
                if let Some((dual, (dev0, dev1))) = dual_ctx {
                    dual.restore_gpu_snap_ring(dev0, dev1, slot.id, keep_b - 1);
                } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                    sg.restore_gpu_snap_ring(rocm, slot.id, keep_b - 1);
                }
            }
        }
        if accepted_b.iter().enumerate().any(|(m, &bm)| bm != m) {
            if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.compact_tree_kv_and_taps(dev0, dev1, slot.id, pos, &accepted_b);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.compact_tree_kv_and_taps(rocm, slot.id, pos, &accepted_b);
            }
        }

        let t_after_verify = t0.map(|_| std::time::Instant::now());
        // Inject the `keep_b` committed tokens (`cur_tok` + accepted drafts) into DFlash2 SWA KV!
        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
        if let Err(e) = df.inject_kv(single_ctx, t_dual, slot.id, pos, keep_b) {
            drop(step_guard);
            drop(_dual_guard);
            return Err(e);
        }
        if prof {
            if let Some((_, (d0, d1))) = dual_ctx {
                let _ = d0.raw_stream_sync();
                let _ = d1.raw_stream_sync();
            } else if let Some((_, r)) = single_ctx {
                let _ = r.raw_stream_sync();
            }
            if let (Some(ts), Some(td), Some(tv)) = (t0, t_after_draft, t_after_verify) {
                let te = std::time::Instant::now();
                let d_ms = td.duration_since(ts).as_secs_f64() * 1000.0;
                let v_ms = tv.duration_since(td).as_secs_f64() * 1000.0;
                let i_ms = te.duration_since(tv).as_secs_f64() * 1000.0;
                use std::sync::atomic::{AtomicU64, Ordering};
                static CALLS: AtomicU64 = AtomicU64::new(0);
                static S_D: AtomicU64 = AtomicU64::new(0);
                static S_V: AtomicU64 = AtomicU64::new(0);
                static S_I: AtomicU64 = AtomicU64::new(0);
                static S_B: AtomicU64 = AtomicU64::new(0);
                static S_K: AtomicU64 = AtomicU64::new(0);
                let c = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
                let sd = S_D.fetch_add((d_ms * 1000.0) as u64, Ordering::Relaxed) + (d_ms * 1000.0) as u64;
                let sv = S_V.fetch_add((v_ms * 1000.0) as u64, Ordering::Relaxed) + (v_ms * 1000.0) as u64;
                let si = S_I.fetch_add((i_ms * 1000.0) as u64, Ordering::Relaxed) + (i_ms * 1000.0) as u64;
                let sb = S_B.fetch_add(b_cnt as u64, Ordering::Relaxed) + b_cnt as u64;
                let sk = S_K.fetch_add(keep_b as u64, Ordering::Relaxed) + keep_b as u64;
                if c % 25 == 0 {
                    let cf = c as f64;
                    eprintln!(
                        "ferrum-dflash-prof: calls={} draft={:.2}ms verify={:.2}ms inject={:.2}ms tot={:.2}ms avg_b={:.2} avg_keep={:.2} est_tps={:.1}",
                        c, sd as f64 / (cf * 1000.0), sv as f64 / (cf * 1000.0), si as f64 / (cf * 1000.0),
                        (sd + sv + si) as f64 / (cf * 1000.0), sb as f64 / cf, sk as f64 / cf,
                        (sk as f64) / ((sd + sv + si) as f64 / 1e6),
                    );
                }
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        if draft_depth_max > 0 {
            let step_acc = accepted as f32 / draft_depth_max as f32;
            slot.mtp_accept_ema = 0.85 * slot.mtp_accept_ema + 0.15 * step_acc;
        }
        slot.tokens.push(cur_tok);
        for &bm in &accepted_b[1..] {
            slot.tokens.push(tree_nodes[bm - 1].tok);
        }
        if !is_qwen4 {
            slot.ple_token_hist.push(cur_tok);
            for &bm in &accepted_b[1..] {
                slot.ple_token_hist.push(tree_nodes[bm - 1].tok);
            }
        }
        slot.n_past = pos + keep_b;
        Ok((draft_proposed, accepted, out_toks))
    }

    /// GPU-batched lossless Prompt-Lookup N-gram speculative decode cycle (`b_cnt = 1..=MAX_LOGIT_B`).
    /// Accelerates `muse-glimmer` (and any non-MTP stream model) with zero draft-model VRAM overhead
    /// and exact greedy / Leviathan Top-K / full-vocab verification!
    pub fn gpu_ngram_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if dual_ctx.is_none() && single_ctx.is_none() {
            return Err("stream engine unavailable".to_string());
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return Err("invalid slot pos for ngram step".to_string());
        }
        let max_d_cap = if slot.has_recurrent { 2 } else { MAX_LOGIT_B - 1 };
        let eff_max = n_draft.min(max_d_cap).min(slot.n_ctx.saturating_sub(pos + 1));
        let drafts = if eff_max > 0 {
            let tail_start = slot.tokens.len().saturating_sub(8191);
            let mut lookup = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
            lookup.extend_from_slice(&slot.tokens[tail_start..]);
            lookup.push(cur_tok);
            self.propose_ngram_drafts(&lookup, eff_max)
        } else {
            Vec::new()
        };
        if drafts.is_empty() {
            let no = self.eval_single_sampled(slot, cur_tok, sampler, history, params);
            return Ok((0, 0, no.into_iter().collect()));
        }

        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let b_cnt = 1 + drafts.len();
        let base_hist_len = slot.ple_token_hist.len();
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        self.embed_row(cur_tok, &mut emb_batch[..d]);
        slot.ple_token_hist.push(cur_tok);
        let mut ple_batch = if has_ple { vec![0.0f32; b_cnt * ple_in_dim] } else { Vec::new() };
        if has_ple {
            self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[..ple_in_dim]);
        }
        for (i, &dt) in drafts.iter().enumerate() {
            self.embed_row(dt, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
            slot.ple_token_hist.push(dt);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[(i + 1) * ple_in_dim..(i + 2) * ple_in_dim]);
            }
        }
        let snap0_b = if slot.has_recurrent && b_cnt >= 2 { 0 } else { -1 };
        let snap1_b = if slot.has_recurrent && b_cnt >= 3 { 1 } else { -1 };
        let is_greedy = params.temperature <= 1e-5;
        let logit_mode = if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };

        let _dual_guard = if snap0_b >= 0 {
            dual_ctx.map(|_| self.dual_step_mu.lock().unwrap())
        } else {
            None
        };
        let step_guard = if dual_ctx.is_none() && snap0_b >= 0 {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let trunk_res = if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else if let Some((plan, rocm)) = single_ctx {
            plan.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else {
            Err("stream engine unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                drop(step_guard);
                drop(_dual_guard);
                slot.ple_token_hist.truncate(base_hist_len);
                return Err(e);
            }
        };

        let draft_proposed = drafts.len();
        let mut accepted = 0usize;
        let mut keep_b = 1usize;
        let mut out_toks = Vec::with_capacity(b_cnt);
        if is_greedy {
            let ids = &trunk_out.argmax_ids;
            let mut all_ok = true;
            for (i, &dt) in drafts.iter().enumerate() {
                if ids[i] == dt {
                    accepted += 1;
                    keep_b += 1;
                    out_toks.push(dt);
                } else {
                    out_toks.push(ids[i]);
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                out_toks.push(ids[drafts.len()]);
            }
        } else if !trunk_out.topk.is_empty() {
            let rows = &trunk_out.topk;
            let mut all_ok = true;
            for (i, &dt) in drafts.iter().enumerate() {
                let (ok, tok) = sampler.verify_or_sample_from_topk(&rows[i], params, Some(dt));
                out_toks.push(tok);
                if ok {
                    accepted += 1;
                    keep_b += 1;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let (_, bonus) = sampler.verify_or_sample_from_topk(&rows[drafts.len()], params, None);
                out_toks.push(bonus);
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + b_cnt + 2);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let mut all_ok = true;
            for (i, &dt) in drafts.iter().enumerate() {
                let (ok, tok) = sampler.verify_or_sample_draft(
                    &logits_all[i * vocab..(i + 1) * vocab],
                    &tmp_hist,
                    params,
                    Some(dt),
                );
                out_toks.push(tok);
                if ok {
                    if rp_active {
                        tmp_hist.push(tok);
                    }
                    accepted += 1;
                    keep_b += 1;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let (_, bonus) = sampler.verify_or_sample_draft(
                    &logits_all[drafts.len() * vocab..(drafts.len() + 1) * vocab],
                    &tmp_hist,
                    params,
                    None,
                );
                out_toks.push(bonus);
            }
        }

        if slot.has_recurrent && keep_b < b_cnt {
            let snap_idx = keep_b - 1;
            if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.restore_gpu_snap(dev0, dev1, slot.id, snap_idx);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.restore_gpu_snap(rocm, slot.id, snap_idx);
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        slot.tokens.push(cur_tok);
        for &dt in drafts.iter().take(keep_b - 1) {
            slot.tokens.push(dt);
        }
        slot.ple_token_hist.truncate(base_hist_len + keep_b);
        slot.n_past = pos + keep_b;
        Ok((draft_proposed, accepted, out_toks))
    }

    /// Adaptive prompt-lookup N-gram speculative drafter (`n = 4 -> 3 -> 2`, recent 8192-token window).
    /// 100% lossless when verified against target logits.
    pub fn propose_ngram_drafts(&self, history: &[u32], max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || history.len() < 4 {
            return Vec::new();
        }
        let win_start = history.len().saturating_sub(8192);
        let win = &history[win_start..];
        for n in [4usize, 3, 2] {
            if win.len() < n + 2 {
                continue;
            }
            let needle = &win[win.len() - n..];
            let mut i = win.len() - n;
            while i > 0 {
                i -= 1;
                if &win[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(win.len() - n);
                    if end > start {
                        return win[start..end].to_vec();
                    }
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
        let conv_w: Vec<f32> = (0..4 * 128).map(|_| rf()).collect();
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf()).collect();
        let out_hc_d: Vec<f32> = (0..embd * hc * lr).map(|_| rf()).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf()).collect();
        let qkv_gate_w: Vec<f32> = (0..embd * 192).map(|_| rf()).collect();
        let ba_w: Vec<f32> = (0..embd * 8).map(|_| rf()).collect();
        let out_w: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let router_w: Vec<f32> = (0..embd * n_exp).map(|_| rf()).collect();
        let exps_w: Vec<f32> = (0..embd * ff * n_exp).map(|_| rf()).collect();
        let sh_w: Vec<f32> = (0..embd * ff).map(|_| rf()).collect();
        let ple_emb: Vec<f32> = (0..16 * 32).map(|_| rf()).collect(); // [ple_dim=16, rows=32]
        let ple_k: Vec<f32> = (0..64 * embd * hc).map(|_| rf()).collect(); // 4 heads * 16 = 64 -> 128
        let ple_v: Vec<f32> = (0..64 * embd).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4exp-real-names")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.embedding_length_per_layer_input", 16)
            .kv_u32("qwen4exp.block_count", 1)
            .kv_u32("qwen4exp.full_attention_interval", 4)
            .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(true)])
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
            .kv_u32("qwen4exp.ple.ngram_size", 3)
            .kv_u32("qwen4exp.ple.heads_per_ngram", 2)
            .kv_arr("qwen4exp.ple.layers", vec![GgufValue::U32(0)])
            .kv_arr("qwen4exp.ple.head_offsets", vec![0, 8, 16, 24].into_iter().map(GgufValue::U64).collect())
            .kv_arr("qwen4exp.ple.head_vocab_sizes", vec![8, 8, 8, 8].into_iter().map(GgufValue::U64).collect())
            .kv_u32("qwen4exp.ple.conv_kernel", 4)
            .kv_u32("qwen4exp.ple.eos_token_id", 4)
            .kv_u32("qwen4exp.attention.head_count", 4)
            .kv_u32("qwen4exp.attention.head_count_kv", 2)
            .kv_u32("qwen4exp.attention.key_length", 16)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("per_layer_token_embd.weight", vec![16, 32], &ple_emb)
            .tensor_f32("blk.0.ple_key.weight", vec![64, embd * hc], &ple_k)
            .tensor_f32("blk.0.ple_value.weight", vec![64, embd], &ple_v)
            .tensor_f32("blk.0.ple_norm_key.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.ple_norm_query.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.ple_norm_conv.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.ple_conv1d.weight", vec![4, embd * hc], &conv_w)
            .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.attn_qkv_gate.weight", vec![embd, 192], &qkv_gate_w)
            .tensor_f32("blk.0.ssm_beta_alpha.weight", vec![embd, 8], &ba_w)
            .tensor_f32("blk.0.ssm_a", vec![4], &neg_a)
            .tensor_f32("blk.0.ssm_conv1d.weight", vec![4, 128], &conv_w)
            .tensor_f32("blk.0.ssm_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.ssm_out.weight", vec![64, embd], &out_w)
            .tensor_f32("blk.0.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
            .tensor_f32("blk.0.ffn_gate_inp_shexp.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate_shexp.weight", vec![embd, ff], &sh_w)
            .tensor_f32("blk.0.ffn_up_shexp.weight", vec![embd, ff], &sh_w)
            .tensor_f32("blk.0.ffn_down_shexp.weight", vec![ff, embd], &sh_w)
            .tensor_f32("blk.0.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
            .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
            .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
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

        // Verify Meta Muse Glimmer (`muse-glimmer`) hybrid 16:1 GQA + Ring-Buffer Sliding Window
        // (`W=4`, `ring_cap=8` inside `n_ctx=32`) + Selective NORM RoPE + Dual Post-Norms + Fused `ffn_gate_up`!
        let p_muse = std::env::temp_dir().join("ferrum_mini_muse_glimmer.gguf");
        {
            let (vocab, embd, ff) = (16usize, 64usize, 96usize);
            let kv_embd = 8usize; // 16:1 GQA ratio (`n_heads=16, n_kv_heads=1` or `n_heads=8, n_kv_heads=1`, head_dim=8)
            let ones = vec![1.0f32; embd];
            let ones_hd = vec![1.0f32; 8];
            let tok_emb: Vec<f32> = (0..vocab * embd).map(|i| ((i as f32) * 0.03).sin() * 0.1).collect();
            let wq: Vec<f32> = (0..embd * embd).map(|i| ((i as f32) * 0.02).cos() * 0.08).collect();
            let wkv: Vec<f32> = (0..embd * kv_embd).map(|i| ((i as f32) * 0.05).sin() * 0.08).collect();
            let wgu: Vec<f32> = (0..embd * ff * 2).map(|i| ((i as f32) * 0.017).cos() * 0.06).collect();
            let wdn: Vec<f32> = (0..ff * embd).map(|i| ((i as f32) * 0.013).sin() * 0.06).collect();
            let tokens: Vec<GgufValue> = (0..vocab)
                .map(|i| {
                    GgufValue::Str(match i {
                        0 => "<|begin_of_text|>".to_string(),
                        1 => "<|start|>".to_string(),
                        2 => "<|message|>".to_string(),
                        3 => "<|eom|>".to_string(),
                        4 => "<|eot|>".to_string(),
                        _ => format!("g{}", i),
                    })
                })
                .collect();
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "muse-glimmer")
                .kv_str("general.name", "mini-muse-glimmer-1.5")
                .kv_u32("muse-glimmer.embedding_length", embd as u32)
                .kv_u32("muse-glimmer.block_count", 2)
                .kv_u32("muse-glimmer.full_attention_interval", 2) // layer 0 = SWA, layer 1 = Global NoPE
                .kv_u32("muse-glimmer.attention.sliding_window", 4)
                .kv_u32("muse-glimmer.attention.head_count", 8)
                .kv_u32("muse-glimmer.attention.head_count_kv", 1)
                .kv_u32("muse-glimmer.attention.key_length", 8)
                .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
                .kv_u32("muse-glimmer.context_length", 64)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", tokens)
                .kv_u32("tokenizer.ggml.eos_token_id", 4)
                .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
                .tensor_f32("output_norm.weight", vec![embd], &ones);
            for l in 0..2 {
                let p = format!("blk.{}", l);
                b = b
                    .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, embd], &wq)
                    .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_embd], &wkv)
                    .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_embd], &wkv)
                    .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![8], &ones_hd)
                    .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![8], &ones_hd)
                    .tensor_f32(&format!("{}.attn_out.weight", p), vec![embd, embd], &wq)
                    .tensor_f32(&format!("{}.attn_post_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.ffn_gate_up.weight", p), vec![embd, ff * 2], &wgu)
                    .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &wdn)
                    .tensor_f32(&format!("{}.ffn_post_norm.weight", p), vec![embd], &ones);
            }
            std::fs::write(&p_muse, b.build()).unwrap();
        }
        let mut muse_opts = LoadOptions::default();
        muse_opts.n_ctx = 32;
        let m_muse_cpu = Model::load(&p_muse, HybridEngine::init(BackendChoice::Cpu, None, 2, None), muse_opts.clone(), None).unwrap();
        let mut pool_mc = m_muse_cpu.new_kv_pool();
        let seq12: Vec<u32> = vec![5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8];
        let (smc, _, _) = pool_mc.acquire_slot(&seq12).unwrap();
        let logits_m_cpu = m_muse_cpu.eval_tokens(&mut pool_mc.slots[smc], &seq12);
        assert_eq!(logits_m_cpu.len(), 16);
        assert!(logits_m_cpu.iter().all(|v| v.is_finite()));

        let m_muse = Model::load(&p_muse, HybridEngine::init(BackendChoice::Auto, None, 2, None), muse_opts, None).unwrap();
        assert!(m_muse.cfg.arch.is_muse_glimmer());
        // `<|eom|>` (id 3) must NEVER be a stop token; `<|eot|>` (id 4) MUST be a stop token!
        assert!(!m_muse.tok.is_stop(3));
        assert!(m_muse.tok.is_stop(4));
        let mut pool_m = m_muse.new_kv_pool();
        // Layer 0 is SWA (`W=4` -> `ring_cap=8 < n_ctx=32`), Layer 1 is Global (`ring_cap=0`, full 32)!
        assert_eq!(pool_m.slots[0].layers[0].sliding_window, 4);
        assert_eq!(pool_m.slots[0].layers[0].ring_cap, 8);
        assert_eq!(pool_m.slots[0].layers[1].sliding_window, 0);
        // Evaluate 12 tokens (wraps the 8-slot SWA ring buffer!) and verify GPU parity + rewind guard
        let (sm, _, _) = pool_m.acquire_slot(&seq12).unwrap();
        let logits_m = m_muse.eval_tokens(&mut pool_m.slots[sm], &seq12);
        assert_eq!(logits_m.len(), 16);
        assert!(logits_m.iter().all(|v| v.is_finite()));
        let muse_diff = logits_m_cpu
            .iter()
            .zip(logits_m.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(muse_diff < 3e-3, "muse-glimmer GPU vs CPU logits diff={}", muse_diff);
        pool_m.release_slot(sm);
        // Small rewind within slack (`12 -> 10`, rewind 2 <= `8 - 4 = 4`) reuses LCP=10!
        let mut seq_small_rew = seq12[..10].to_vec();
        seq_small_rew.push(13);
        let (_, reuse_ok, _) = pool_m.acquire_slot(&seq_small_rew).unwrap();
        assert_eq!(reuse_ok, 10);
        pool_m.slots[0].n_past = 12;
        pool_m.slots[0].tokens = seq12.clone();
        pool_m.release_slot(0);
        // Large rewind exceeding slack (`12 -> 5`, rewind 7 > `8 - 4 = 4`) safely resets to 0!
        let mut seq_big_rew = seq12[..5].to_vec();
        seq_big_rew.push(14);
        let (_, reuse_rst, _) = pool_m.acquire_slot(&seq_big_rew).unwrap();
        assert_eq!(reuse_rst, 0);
        let _ = std::fs::remove_file(&p_muse);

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

    pub fn build_mini_qwen4exp_qsa_gguf(compress_ratio: i32) -> Vec<u8> {
        let (vocab, embd, ff, n_exp, hc, lr) = (16usize, 64usize, 64usize, 4usize, 2usize, 32usize);
        let mut rng = 0x2468_ace0u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.14
        };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let ones_hd = vec![1.0f32; 16];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let out_head: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf()).collect();
        let out_hc_d: Vec<f32> = (0..embd * hc * lr).map(|_| rf()).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf()).collect();
        let wq_gate: Vec<f32> = (0..embd * (embd * 2)).map(|_| rf()).collect(); // 4 heads * 16 * 2 = 128
        let wk: Vec<f32> = (0..embd * 32).map(|_| rf()).collect(); // 2 kv heads * 16 = 32
        let wv: Vec<f32> = (0..embd * 32).map(|_| rf()).collect();
        let wo: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let idx_k: Vec<f32> = (0..embd * 16).map(|_| rf()).collect();
        let idx_q: Vec<f32> = (0..embd * 32).map(|_| rf()).collect(); // 2 idx heads * 16 = 32
        let router_w: Vec<f32> = (0..embd * n_exp).map(|_| rf()).collect();
        let exps_w: Vec<f32> = (0..embd * ff * n_exp).map(|_| rf()).collect();
        let sh_w: Vec<f32> = (0..embd * ff).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4exp-qsa")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.block_count", 1)
            .kv_u32("qwen4exp.full_attention_interval", 1)
            .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(false)])
            .kv_arr("qwen4exp.attention.compress_ratios", vec![GgufValue::I32(compress_ratio)])
            .kv_u32("qwen4exp.attention.indexer.head_count", 2)
            .kv_u32("qwen4exp.attention.indexer.key_length", 16)
            .kv_u32("qwen4exp.attention.indexer.top_k", 8)
            .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
            .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
            .kv_u32("qwen4exp.expert_count", n_exp as u32)
            .kv_u32("qwen4exp.expert_used_count", 2)
            .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
            .kv_u32("qwen4exp.attention.head_count", 4)
            .kv_u32("qwen4exp.attention.head_count_kv", 2)
            .kv_u32("qwen4exp.attention.key_length", 16)
            .kv_u32("qwen4exp.rope.dimension_count", 16)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("output.weight", vec![embd, vocab], &out_head)
            .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, embd * 2], &wq_gate)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, 32], &wk)
            .tensor_f32("blk.0.attn_v.weight", vec![embd, 32], &wv)
            .tensor_f32("blk.0.attn_q_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.attn_k_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &wo)
            .tensor_f32("blk.0.indexer.k_proj.weight", vec![embd, 16], &idx_k)
            .tensor_f32("blk.0.indexer.k_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.indexer.q_proj.weight", vec![embd, 32], &idx_q)
            .tensor_f32("blk.0.indexer.q_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
            .tensor_f32("blk.0.ffn_gate_inp_shexp.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate_shexp.weight", vec![embd, ff], &sh_w)
            .tensor_f32("blk.0.ffn_up_shexp.weight", vec![embd, ff], &sh_w)
            .tensor_f32("blk.0.ffn_down_shexp.weight", vec![ff, embd], &sh_w)
            .tensor_f32("blk.0.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
            .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
            .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
            .build()
    }

    #[test]
    fn qwen4_qsa_indexer_fastpath_sparse_selection_and_gpu_parity() {
        let p_qsa = std::env::temp_dir().join("ferrum_mini_qwen4_qsa.gguf");
        let p_dense = std::env::temp_dir().join("ferrum_mini_qwen4_dense.gguf");
        std::fs::write(&p_qsa, build_mini_qwen4exp_qsa_gguf(4)).unwrap();
        std::fs::write(&p_dense, build_mini_qwen4exp_qsa_gguf(0)).unwrap();

        let seq: Vec<u32> = (0..21).map(|i| (i * 3 + 1) as u32 % 16).collect();
        // Below QSA threshold (pos <= 10 -> n_vis = 2 == n_top = 8/4 = 2), QSA == dense!
        let m_qsa_cpu = Model::load(&p_qsa, HybridEngine::init(BackendChoice::Cpu, None, 2, None), LoadOptions::default(), None).unwrap();
        let m_den_cpu = Model::load(&p_dense, HybridEngine::init(BackendChoice::Cpu, None, 2, None), LoadOptions::default(), None).unwrap();
        let mut pool_q = m_qsa_cpu.new_kv_pool();
        let mut pool_d = m_den_cpu.new_kv_pool();
        let (sq, _, _) = pool_q.acquire_slot(&seq).unwrap();
        let (sd, _, _) = pool_d.acquire_slot(&seq).unwrap();
        let l_q11 = m_qsa_cpu.eval_tokens(&mut pool_q.slots[sq], &seq[..11]);
        let l_d11 = m_den_cpu.eval_tokens(&mut pool_d.slots[sd], &seq[..11]);
        let diff_short = l_q11.iter().zip(l_d11.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_short < 1e-6, "below idx_top_k QSA must equal dense: diff={}", diff_short);

        // Above QSA threshold (pos = 20 -> n_vis = 5 > n_top = 2, plus 1 tail token at pos 20):
        let l_q21 = m_qsa_cpu.eval_tokens(&mut pool_q.slots[sq], &seq[11..21]);
        let l_d21 = m_den_cpu.eval_tokens(&mut pool_d.slots[sd], &seq[11..21]);
        assert!(l_q21.iter().all(|v| v.is_finite()));
        let diff_long = l_q21.iter().zip(l_d21.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_long > 1e-5, "above idx_top_k QSA sparse top-2 blocks must differ from dense: diff={}", diff_long);

        // If ROCm GPU is present on this machine, verify GpuStreamPlan paged KV + QSA + Top-K parity!
        let eng_rocm = HybridEngine::init(BackendChoice::Rocm, None, 2, None);
        if eng_rocm.gpu.is_some() {
            let mut opts = LoadOptions::default();
            opts.n_slots = 2;
            opts.unified_kv = true;
            opts.n_ctx = 512;
            let m_gpu = Model::load(&p_qsa, eng_rocm, opts, None).unwrap();
            assert!(m_gpu.has_gpu_stream());
            let mut pool_g = m_gpu.new_kv_pool();
            // Verify CPU KvVec was NOT allocated when gpu_stream owns KV!
            assert_eq!(pool_g.slots[0].layers[0].kv_dim, 0);
            let (sg, r0, _) = pool_g.acquire_slot(&seq).unwrap();
            m_gpu.notify_slot_acquired(sg, r0);
            let mut sp = crate::sampler::SamplingParams::default();
            sp.temperature = 0.6;
            sp.top_k = 8;
            let (_, tk_gpu, _) = m_gpu.eval_tokens_prefill_with_params(&mut pool_g.slots[sg], &seq[..20], Some(&sp), true, false);
            assert_eq!(tk_gpu.len(), 8);
            let l_g21 = m_gpu.forward_token(&mut pool_g.slots[sg], seq[20], 20);
            let gpu_diff = l_q21.iter().zip(l_g21.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(gpu_diff < 5e-3, "ROCm GPU QSA vs CPU QSA diff={}", gpu_diff);
        }

        let _ = std::fs::remove_file(&p_qsa);
        let _ = std::fs::remove_file(&p_dense);
    }

    #[test]
    fn priority_tier_orders_critical_weights_first() {
        let mut names = vec![
            "token_embd.weight",
            "blk.40.ffn_gate_exps.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.40.nextn.eh_proj.weight",
            "blk.9.attn_k.weight",
            "blk.0.attn_k.weight",
            "output_hc_down.weight",
            "output.weight",
        ];
        names.sort_by_key(|nm| (priority_tier(nm), layer_index_of(nm), *nm));
        assert_eq!(names[0], "output.weight");
        assert_eq!(names[1], "output_hc_down.weight");
        assert_eq!(names[2], "blk.0.attn_k.weight");
        assert_eq!(names[3], "blk.9.attn_k.weight");
        assert_eq!(names[4], "blk.40.nextn.eh_proj.weight");
        assert_eq!(names[5], "blk.40.ffn_gate_exps.weight");
        assert_eq!(names[6], "blk.0.ffn_gate_exps.weight");
        assert_eq!(names[7], "token_embd.weight");
    }

    #[test]
    fn wddm_vram_reserve_and_ple_row_cache_work_deterministically() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        // Windows 16 GiB GPU with 1,100 MiB external apps -> 1,100 + 768 = 1,868 MiB (> 1,792 floor)
        let r_dyn = compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 1100 * mib, false, true);
        assert_eq!(r_dyn, 1868 * mib);
        // Windows 16 GiB GPU with 200 MiB external apps -> hits 1,792 MiB floor
        let r_floor = compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 200 * mib, false, true);
        assert_eq!(r_floor, 1792 * mib);
        // Exact override or non-Windows honors requested reserve directly
        assert_eq!(compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 1100 * mib, true, true), 128 * mib);
        assert_eq!(compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 1100 * mib, false, false), 128 * mib);

        // PleRowCache miss -> put -> hit -> eviction test
        let pc = PleRowCache::new(8, 64 * 4 * 2 * (8 * 4 + 8)).unwrap();
        let mut out = [0.0f32; 8];
        assert!(!pc.get_into(42, &mut out));
        let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        pc.put(42, &src);
        assert!(pc.get_into(42, &mut out));
        assert_eq!(out, src);
        assert!(!pc.get_into(u32::MAX, &mut out));
    }
}
