//! Multi-slot (`-np N`) & unified (`-kvu`) KV cache with quantized `f16`/`q8_0`/`f32`
//! storage (`-ctk`/`-ctv`), recurrent state slots (Gated DeltaNet, conv1d, PLE history,
//! QSA pooled keys), and LCP prefix-similarity slot reuse.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::quant::{f16_to_f32, f32_to_f16};

/// Lock-free per-slot telemetry snapshot read by `GET /slots` while generation holds the `Slot`.
#[derive(Default)]
pub struct SlotLive {
    pub busy: AtomicBool,
    pub id_task: AtomicU64,
    pub n_ctx: AtomicU64,
    pub n_prompt_tokens: AtomicU64,
    pub n_prompt_tokens_cache: AtomicU64,
    pub n_prompt_tokens_processed: AtomicU64,
    pub n_past: AtomicU64,
    pub n_decoded: AtomicU64,
    pub n_remain: AtomicU64,
    pub pp_tps_bits: AtomicU64,
    pub tg_tps_bits: AtomicU64,
    pub prompt_ms_bits: AtomicU64,
    pub eval_ms_bits: AtomicU64,
    pub draft_accepted: AtomicU64,
    pub draft_proposed: AtomicU64,
}

impl SlotLive {
    pub fn new(n_ctx: usize) -> Self {
        let s = Self::default();
        s.n_ctx.store(n_ctx as u64, Ordering::Relaxed);
        s
    }

    #[inline]
    pub fn set_f64(slot: &AtomicU64, val: f64) {
        let clean = if val.is_finite() { val } else { 0.0 };
        slot.store(clean.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_f64(slot: &AtomicU64) -> f64 {
        let v = f64::from_bits(slot.load(Ordering::Relaxed));
        if v.is_finite() { v } else { 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuant {
    F32,
    F16,
    Q8_0,
}

impl KvQuant {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Self::F32,
            "q8_0" | "q8" => Self::Q8_0,
            _ => Self::F16,
        }
    }
}

pub enum KvVec {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Q8 { scales: Vec<f32>, qs: Vec<i8>, stride: usize },
}

impl KvVec {
    pub fn new(kind: KvQuant, max_pos: usize, stride: usize) -> Self {
        match kind {
            KvQuant::F32 => Self::F32(vec![0.0; max_pos * stride]),
            KvQuant::F16 => Self::F16(vec![0; max_pos * stride]),
            KvQuant::Q8_0 => {
                let nb = (stride + 31) / 32;
                Self::Q8 {
                    scales: vec![0.0; max_pos * nb],
                    qs: vec![0; max_pos * nb * 32],
                    stride,
                }
            }
        }
    }

    pub fn write(&mut self, pos: usize, src: &[f32]) {
        let stride = src.len();
        if stride == 0 {
            return;
        }
        match self {
            Self::F32(v) => {
                if (pos + 1) * stride <= v.len() {
                    v[pos * stride..(pos + 1) * stride].copy_from_slice(src);
                }
            }
            Self::F16(v) => {
                if (pos + 1) * stride <= v.len() {
                    let dst = &mut v[pos * stride..(pos + 1) * stride];
                    for (o, &x) in dst.iter_mut().zip(src.iter()) {
                        *o = f32_to_f16(x);
                    }
                }
            }
            Self::Q8 { scales, qs, stride: st } => {
                if *st == 0 {
                    return;
                }
                let nb = (*st + 31) / 32;
                let sb = pos * nb;
                let qb = pos * nb * 32;
                if sb + nb > scales.len() || qb + nb * 32 > qs.len() {
                    return;
                }
                for bi in 0..nb {
                    let s0 = bi * 32;
                    let s1 = (s0 + 32).min(stride);
                    let mut amax = 0.0f32;
                    for &x in &src[s0..s1] {
                        amax = amax.max(x.abs());
                    }
                    let d = amax / 127.0;
                    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                    scales[sb + bi] = d;
                    for j in 0..(s1 - s0) {
                        qs[qb + bi * 32 + j] = (src[s0 + j] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
    }

    #[inline]
    pub fn read_head_into(&self, pos: usize, stride: usize, off: usize, out: &mut [f32]) {
        let len = out.len();
        if stride == 0 || len == 0 {
            out.fill(0.0);
            return;
        }
        match self {
            Self::F32(v) => {
                let base = pos * stride + off;
                if base + len <= v.len() {
                    out.copy_from_slice(&v[base..base + len]);
                } else {
                    out.fill(0.0);
                }
            }
            Self::F16(v) => {
                let base = pos * stride + off;
                if base + len <= v.len() {
                    for (o, &h) in out.iter_mut().zip(v[base..base + len].iter()) {
                        *o = f16_to_f32(h);
                    }
                } else {
                    out.fill(0.0);
                }
            }
            Self::Q8 { scales, qs, stride: st } => {
                if *st == 0 {
                    out.fill(0.0);
                    return;
                }
                let nb = (*st + 31) / 32;
                let sb = pos * nb;
                let qb = pos * nb * 32;
                if sb + nb > scales.len() || qb + nb * 32 > qs.len() {
                    out.fill(0.0);
                    return;
                }
                for (i, o) in out.iter_mut().enumerate() {
                    let elem = off + i;
                    let bi = elem / 32;
                    let j = elem % 32;
                    *o = scales[sb + bi] * qs[qb + bi * 32 + j] as f32;
                }
            }
        }
    }
}

pub struct LayerKvCache {
    pub k: KvVec,
    pub v: KvVec,
    pub kv_dim: usize,
    // Sliding-window attention (`0` = global full-context; `>0` = local window `W` stored in a
    // `ring_cap = (2 * W).min(n_ctx)` circular buffer so multi-turn rewinds up to `W` tokens stay intact!).
    pub sliding_window: usize,
    pub ring_cap: usize,
    // Qwen4 Gated DeltaNet recurrent state (None for standard full-attention layers)
    pub ssm_state: Vec<f32>,
    pub conv_state: Vec<f32>,
    // Qwen4 PLE causal dilated conv state
    pub ple_conv_state: Vec<f32>,
    // Qwen4 QSA lightning indexer pooled keys [pool_pos * idx_dim]
    pub idx_k_pool: Vec<f32>,
    pub idx_raw_buf: Vec<f32>,
    pub idx_raw_count: usize,
}

impl LayerKvCache {
    #[inline]
    pub fn phys_pos(&self, pos: usize) -> usize {
        if self.ring_cap > 0 {
            pos % self.ring_cap
        } else {
            pos
        }
    }

    #[inline]
    pub fn write_pos(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let p = self.phys_pos(pos);
        self.k.write(p, k);
        self.v.write(p, v);
    }

    pub fn clear_recurrent(&mut self) {
        self.ssm_state.fill(0.0);
        self.conv_state.fill(0.0);
        self.ple_conv_state.fill(0.0);
        self.idx_k_pool.clear();
        self.idx_raw_buf.clear();
        self.idx_raw_count = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub has_kv: bool,
    pub sliding_window: usize,
    pub ssm_state_len: usize,
    pub conv_state_len: usize,
    pub ple_conv_len: usize,
}

#[derive(Clone)]
pub struct RecurrentLayerSnap {
    pub ssm_state: Vec<f32>,
    pub conv_state: Vec<f32>,
    pub ple_conv_state: Vec<f32>,
}

#[derive(Clone)]
pub struct SlotCheckpoint {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub ple_token_hist: Vec<u32>,
    pub last_h_nextn: Vec<f32>,
    pub layers: Vec<RecurrentLayerSnap>,
}

pub struct Slot {
    pub id: usize,
    pub busy: bool,
    pub n_ctx: usize,
    pub tokens: Vec<u32>,
    pub n_past: usize,
    pub n_decoded: usize,
    pub id_task: u64,
    pub n_prompt_tokens: usize,
    pub n_prompt_tokens_cache: usize,
    pub has_recurrent: bool,
    pub layers: Vec<LayerKvCache>,
    pub ple_token_hist: Vec<u32>,
    pub last_h_nextn: Vec<f32>,
    pub checkpoints: Vec<SlotCheckpoint>,
    pub pending_mtp_refresh: Vec<(u32, Vec<f32>, usize)>, // (tok, h_trunk, pos)
    pub live: Option<Arc<SlotLive>>,
}

impl Slot {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: usize,
        n_ctx: usize,
        n_layers: usize,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        ssm_state_len: usize,
        conv_state_len: usize,
        ple_conv_len: usize,
        has_recurrent: bool,
    ) -> Self {
        let specs = vec![
            LayerSpec {
                has_kv: true,
                sliding_window: 0,
                ssm_state_len,
                conv_state_len,
                ple_conv_len,
            };
            n_layers
        ];
        Self::new_with_specs(id, n_ctx, kv_dim, ctk, ctv, &specs, has_recurrent)
    }

    pub fn new_with_specs(
        id: usize,
        n_ctx: usize,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        specs: &[LayerSpec],
        has_recurrent: bool,
    ) -> Self {
        let mut layers = Vec::with_capacity(specs.len());
        for sp in specs {
            let (l_ctx, l_dim, sw, rcap) = if sp.has_kv {
                if sp.sliding_window > 0 && sp.sliding_window < n_ctx {
                    let cap = sp.sliding_window.saturating_mul(2).min(n_ctx);
                    (cap, kv_dim, sp.sliding_window, cap)
                } else {
                    (n_ctx, kv_dim, sp.sliding_window, 0)
                }
            } else {
                (0, 0, 0, 0)
            };
            layers.push(LayerKvCache {
                k: KvVec::new(ctk, l_ctx, l_dim),
                v: KvVec::new(ctv, l_ctx, l_dim),
                kv_dim: l_dim,
                sliding_window: sw,
                ring_cap: rcap,
                ssm_state: vec![0.0; sp.ssm_state_len],
                conv_state: vec![0.0; sp.conv_state_len],
                ple_conv_state: vec![0.0; sp.ple_conv_len],
                idx_k_pool: Vec::new(),
                idx_raw_buf: Vec::new(),
                idx_raw_count: 0,
            });
        }
        Self {
            id,
            busy: false,
            n_ctx,
            tokens: Vec::new(),
            n_past: 0,
            n_decoded: 0,
            id_task: 0,
            n_prompt_tokens: 0,
            n_prompt_tokens_cache: 0,
            has_recurrent,
            layers,
            ple_token_hist: Vec::new(),
            last_h_nextn: Vec::new(),
            checkpoints: Vec::new(),
            pending_mtp_refresh: Vec::new(),
            live: None,
        }
    }

    pub fn save_checkpoint(&mut self) {
        if !self.has_recurrent || self.n_past == 0 {
            return;
        }
        let layers = self
            .layers
            .iter()
            .map(|l| RecurrentLayerSnap {
                ssm_state: l.ssm_state.clone(),
                conv_state: l.conv_state.clone(),
                ple_conv_state: l.ple_conv_state.clone(),
            })
            .collect();
        self.save_checkpoint_at(self.n_past, self.last_h_nextn.clone(), layers);
    }

    pub fn save_checkpoint_at(&mut self, pos: usize, last_h_nextn: Vec<f32>, layers: Vec<RecurrentLayerSnap>) {
        if !self.has_recurrent || pos == 0 || pos > self.tokens.len() || pos > self.ple_token_hist.len() {
            return;
        }
        if let Some(pos_idx) = self.checkpoints.iter().position(|c| c.pos == pos) {
            self.checkpoints.remove(pos_idx);
        }
        self.checkpoints.push(SlotCheckpoint {
            pos,
            tokens: self.tokens[..pos].to_vec(),
            ple_token_hist: self.ple_token_hist[..pos].to_vec(),
            last_h_nextn,
            layers,
        });
        // Keep up to 8 checkpoints, always preserving checkpoints[0] (initial system+tools+task anchor)
        // so prefix rewinds never fall back to pos=0 across multi-step tool/gate turns.
        while self.checkpoints.len() > 8 {
            self.checkpoints.remove(1);
        }
    }

    pub fn restore_checkpoint(&mut self, idx: usize) {
        let Some(ck) = self.checkpoints.get(idx).cloned() else {
            return;
        };
        let pos = ck.pos;
        self.tokens = ck.tokens;
        self.n_past = pos;
        self.n_decoded = 0;
        self.ple_token_hist = ck.ple_token_hist;
        self.last_h_nextn = ck.last_h_nextn;
        self.pending_mtp_refresh.clear();
        for (l, snap) in self.layers.iter_mut().zip(ck.layers.into_iter()) {
            l.ssm_state = snap.ssm_state;
            l.conv_state = snap.conv_state;
            l.ple_conv_state = snap.ple_conv_state;
        }
        self.checkpoints.retain(|c| c.pos <= pos);
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.n_past = 0;
        self.n_decoded = 0;
        self.id_task = 0;
        self.n_prompt_tokens = 0;
        self.n_prompt_tokens_cache = 0;
        self.ple_token_hist.clear();
        self.last_h_nextn.clear();
        self.checkpoints.clear();
        self.pending_mtp_refresh.clear();
        for l in &mut self.layers {
            l.clear_recurrent();
        }
    }
}

#[allow(dead_code)]
pub struct KvPool {
    pub slots: Vec<Slot>,
    pub unified: bool,
    pub total_ctx: usize,
}

impl KvPool {
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn new(
        n_slots: usize,
        total_ctx: usize,
        unified: bool,
        n_layers: usize,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        ssm_state_len: usize,
        conv_state_len: usize,
        ple_conv_len: usize,
        has_recurrent: bool,
    ) -> Self {
        let specs = vec![
            LayerSpec {
                has_kv: true,
                sliding_window: 0,
                ssm_state_len,
                conv_state_len,
                ple_conv_len,
            };
            n_layers
        ];
        Self::new_with_specs(n_slots, total_ctx, unified, kv_dim, ctk, ctv, &specs, has_recurrent)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_specs(
        n_slots: usize,
        total_ctx: usize,
        unified: bool,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        specs: &[LayerSpec],
        has_recurrent: bool,
    ) -> Self {
        let ns = n_slots.max(1);
        let slot_ctx = if unified { total_ctx } else { (total_ctx / ns).max(64) };
        let mut slots = Vec::with_capacity(ns);
        for i in 0..ns {
            slots.push(Slot::new_with_specs(i, slot_ctx, kv_dim, ctk, ctv, specs, has_recurrent));
        }
        Self { slots, unified, total_ctx }
    }

    /// Select the best idle slot using longest-common-prefix (LCP) similarity.
    /// Returns `(slot_id, reuse_len, lcp_similarity)`.
    pub fn acquire_slot(&mut self, prompt: &[u32]) -> Option<(usize, usize, f32)> {
        let mut best: Option<(usize, usize, f32, Option<usize>)> = None;
        for s in &self.slots {
            if s.busy {
                continue;
            }
            let max_cmp = s.tokens.len().min(prompt.len());
            let mut lcp = 0usize;
            while lcp < max_cmp && s.tokens[lcp] == prompt[lcp] {
                lcp += 1;
            }
            // Leave at least 1 token to evaluate so logits are fresh.
            let mut usable_lcp = lcp.min(prompt.len().saturating_sub(1));
            // Guard circular ring-buffer SWA layers: if `s.n_past > ring_cap`, entries older than
            // `s.n_past - ring_cap` were overwritten, so rewinds exceeding `ring_cap - sliding_window`
            // must re-prefill cleanly rather than reading wrapped ring slots.
            for l in &s.layers {
                if l.ring_cap > 0 && s.n_past > l.ring_cap {
                    let max_rewind = l.ring_cap.saturating_sub(l.sliding_window);
                    if s.n_past.saturating_sub(usable_lcp) > max_rewind {
                        usable_lcp = 0;
                        break;
                    }
                }
            }
            // Recurrent layers (DeltaNet/conv1d/PLE) resume cleanly either at exact n_past
            // OR from a saved prefix checkpoint whose token sequence matches `prompt[..pos]`.
            let (effective, ckpt_idx) = if s.has_recurrent && usable_lcp != s.n_past {
                let mut best_ck: Option<(usize, usize)> = None;
                for (ci, ck) in s.checkpoints.iter().enumerate() {
                    if ck.pos <= usable_lcp
                        && ck.pos > 0
                        && ck.tokens.len() == ck.pos
                        && ck.tokens.as_slice() == &prompt[..ck.pos]
                    {
                        if best_ck.map(|(_, bp)| ck.pos > bp).unwrap_or(true) {
                            best_ck = Some((ci, ck.pos));
                        }
                    }
                }
                match best_ck {
                    Some((ci, pos)) => (pos, Some(ci)),
                    None => (0, None),
                }
            } else {
                (usable_lcp, None)
            };
            let sim = if prompt.is_empty() {
                0.0
            } else {
                effective as f32 / prompt.len() as f32
            };
            let take = match best {
                None => true,
                Some((_, b_eff, _, _)) => effective > b_eff,
            };
            if take {
                best = Some((s.id, effective, sim, ckpt_idx));
            }
        }
        let (sid, reuse, sim, ckpt_idx) = best?;
        let slot = &mut self.slots[sid];
        slot.busy = true;
        if let Some(ci) = ckpt_idx {
            slot.restore_checkpoint(ci);
        } else if reuse == 0 {
            slot.reset();
        } else {
            slot.n_past = reuse;
            slot.tokens.truncate(reuse);
            slot.ple_token_hist.truncate(reuse);
            slot.n_decoded = 0;
            slot.pending_mtp_refresh.clear();
            slot.checkpoints.retain(|c| c.pos <= reuse);
        }
        Some((sid, reuse, sim))
    }

    /// Synchronize an idle slot's retained prefix after the unified GPU paged KV pool
    /// evicts tail pages down to `max_tokens` capacity.
    pub fn apply_token_cap(&mut self, slot_id: usize, max_tokens: usize) {
        let Some(slot) = self.slots.get_mut(slot_id) else {
            return;
        };
        if slot.busy {
            return;
        }
        slot.checkpoints.retain(|c| c.pos <= max_tokens);
        if slot.n_past <= max_tokens {
            return;
        }
        if max_tokens == 0 {
            slot.reset();
            return;
        }
        if slot.has_recurrent {
            if let Some((best_ci, _)) = slot
                .checkpoints
                .iter()
                .enumerate()
                .max_by_key(|(_, ck)| ck.pos)
            {
                slot.restore_checkpoint(best_ci);
            } else {
                slot.reset();
            }
        } else {
            slot.n_past = max_tokens;
            slot.tokens.truncate(max_tokens);
            slot.ple_token_hist.truncate(max_tokens);
            slot.n_decoded = 0;
            slot.pending_mtp_refresh.clear();
        }
    }

    #[allow(dead_code)]
    pub fn release_slot(&mut self, slot_id: usize) {
        if let Some(s) = self.slots.get_mut(slot_id) {
            s.busy = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_token_cap_eviction_and_checkpoint_prune() {
        let mut pool = KvPool::new(2, 1024, true, 1, 16, KvQuant::F16, KvQuant::F16, 4, 4, 4, true);
        let (sid, _, _) = pool.acquire_slot(&[1, 2, 3, 4]).unwrap();
        pool.slots[sid].tokens = (0..600).collect();
        pool.slots[sid].ple_token_hist = (0..600).collect();
        pool.slots[sid].n_past = 256;
        pool.slots[sid].layers[0].ssm_state.fill(2.25);
        pool.slots[sid].save_checkpoint();
        pool.slots[sid].n_past = 600;
        pool.slots[sid].layers[0].ssm_state.fill(7.5);
        pool.slots[sid].save_checkpoint();
        pool.release_slot(sid);

        // Evict tail pages of idle slot 0 down to 512 tokens: 600-pos checkpoint drops,
        // 256-pos checkpoint survives and becomes the exact recurrent state.
        pool.apply_token_cap(sid, 512);
        assert_eq!(pool.slots[sid].n_past, 256);
        assert_eq!(pool.slots[sid].tokens.len(), 256);
        assert_eq!(pool.slots[sid].checkpoints.len(), 1);
        assert_eq!(pool.slots[sid].layers[0].ssm_state[0], 2.25);

        // Evict below remaining checkpoint -> clean reset to 0.
        pool.apply_token_cap(sid, 128);
        assert_eq!(pool.slots[sid].n_past, 0);
        assert!(pool.slots[sid].checkpoints.is_empty());
    }

    #[test]
    fn kv_quant_roundtrip_and_lcp_reuse() {
        let mut kv = KvVec::new(KvQuant::Q8_0, 8, 64);
        let src: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
        kv.write(3, &src);
        let mut dst = vec![0.0f32; 32];
        kv.read_head_into(3, 64, 32, &mut dst);
        let max_err = src[32..].iter().zip(dst.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "q8 kv err={}", max_err);

        let mut pool = KvPool::new(2, 512, true, 1, 64, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        let (sid, reuse, sim) = pool.acquire_slot(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(reuse, 0);
        assert_eq!(sim, 0.0);
        pool.slots[sid].tokens = vec![1, 2, 3, 4, 5];
        pool.slots[sid].n_past = 5;
        pool.release_slot(sid);

        let (sid2, reuse2, sim2) = pool.acquire_slot(&[1, 2, 3, 4, 9]).unwrap();
        assert_eq!(sid2, sid);
        assert_eq!(reuse2, 4);
        assert!((sim2 - 0.8).abs() < 1e-4);
    }

    #[test]
    fn recurrent_checkpoint_prefix_reuse() {
        let mut pool = KvPool::new(1, 128, true, 1, 16, KvQuant::F16, KvQuant::F16, 4, 4, 4, true);
        let (sid, reuse0, _) = pool.acquire_slot(&[10, 20, 30, 40]).unwrap();
        assert_eq!(reuse0, 0);
        // Simulate prefill of [10, 20, 30, 40], saving prompt-end checkpoint with state = 1.5
        pool.slots[sid].tokens = vec![10, 20, 30, 40];
        pool.slots[sid].ple_token_hist = vec![10, 20, 30, 40];
        pool.slots[sid].n_past = 4;
        pool.slots[sid].layers[0].ssm_state.fill(1.5);
        pool.slots[sid].save_checkpoint();
        // Simulate assistant generation diverging later with state = 9.0
        pool.slots[sid].tokens.extend_from_slice(&[50, 60]);
        pool.slots[sid].ple_token_hist.extend_from_slice(&[50, 60]);
        pool.slots[sid].n_past = 6;
        pool.slots[sid].layers[0].ssm_state.fill(9.0);
        pool.release_slot(sid);

        // Next turn keeps prompt [10,20,30,40] but strips `<think>` tokens -> [10,20,30,40,99]
        let (sid2, reuse2, sim2) = pool.acquire_slot(&[10, 20, 30, 40, 99]).unwrap();
        assert_eq!(sid2, sid);
        assert_eq!(reuse2, 4);
        assert!((sim2 - 0.8).abs() < 1e-4);
        assert_eq!(pool.slots[sid2].n_past, 4);
        assert_eq!(pool.slots[sid2].layers[0].ssm_state[0], 1.5);
    }
}
