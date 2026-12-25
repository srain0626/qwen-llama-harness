//! Multi-slot (`-np N`) & unified (`-kvu`) KV cache with quantized `f16`/`q8_0`/`f32`
//! storage (`-ctk`/`-ctv`), recurrent state slots (Gated DeltaNet, conv1d, PLE history,
//! QSA pooled keys), and LCP prefix-similarity slot reuse.

use crate::quant::{f16_to_f32, f32_to_f16};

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
        match self {
            Self::F32(v) => v[pos * stride..(pos + 1) * stride].copy_from_slice(src),
            Self::F16(v) => {
                let dst = &mut v[pos * stride..(pos + 1) * stride];
                for (o, &x) in dst.iter_mut().zip(src.iter()) {
                    *o = f32_to_f16(x);
                }
            }
            Self::Q8 { scales, qs, stride: st } => {
                let nb = (*st + 31) / 32;
                let sb = pos * nb;
                let qb = pos * nb * 32;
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
        match self {
            Self::F32(v) => {
                let base = pos * stride + off;
                out.copy_from_slice(&v[base..base + len]);
            }
            Self::F16(v) => {
                let base = pos * stride + off;
                for (o, &h) in out.iter_mut().zip(v[base..base + len].iter()) {
                    *o = f16_to_f32(h);
                }
            }
            Self::Q8 { scales, qs, stride: st } => {
                let nb = (*st + 31) / 32;
                let sb = pos * nb;
                let qb = pos * nb * 32;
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
    pub ssm_state_len: usize,
    pub conv_state_len: usize,
    pub ple_conv_len: usize,
}

pub struct Slot {
    pub id: usize,
    pub busy: bool,
    pub n_ctx: usize,
    pub tokens: Vec<u32>,
    pub n_past: usize,
    pub n_decoded: usize,
    pub has_recurrent: bool,
    pub layers: Vec<LayerKvCache>,
    pub ple_token_hist: Vec<u32>,
    pub last_h_nextn: Vec<f32>,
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
            let (l_ctx, l_dim) = if sp.has_kv { (n_ctx, kv_dim) } else { (0, 0) };
            layers.push(LayerKvCache {
                k: KvVec::new(ctk, l_ctx, l_dim),
                v: KvVec::new(ctv, l_ctx, l_dim),
                kv_dim: l_dim,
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
            has_recurrent,
            layers,
            ple_token_hist: Vec::new(),
            last_h_nextn: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.n_past = 0;
        self.n_decoded = 0;
        self.ple_token_hist.clear();
        self.last_h_nextn.clear();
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
        let mut best: Option<(usize, usize, f32)> = None;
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
            let usable_lcp = lcp.min(prompt.len().saturating_sub(1));
            // Recurrent layers (DeltaNet/conv1d) can only resume cleanly at exact prior boundary.
            let effective = if s.has_recurrent && usable_lcp != s.n_past {
                0
            } else {
                usable_lcp
            };
            let sim = if prompt.is_empty() {
                0.0
            } else {
                effective as f32 / prompt.len() as f32
            };
            let take = match best {
                None => true,
                Some((_, b_eff, _)) => effective > b_eff,
            };
            if take {
                best = Some((s.id, effective, sim));
            }
        }
        let (sid, reuse, sim) = best?;
        let slot = &mut self.slots[sid];
        slot.busy = true;
        if reuse == 0 {
            slot.reset();
        } else {
            slot.n_past = reuse;
            slot.tokens.truncate(reuse);
            slot.n_decoded = 0;
        }
        Some((sid, reuse, sim))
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
}
