//! Token sampler + KV-invariant sampler-level `reasoning_budget` guard.
//! Unlike system-prompt effort toggles (which invalidate 100% of KV prefix cache),
//! `ThinkingGuard` counts `<think>` tokens during decode and injects `\n</think>\n`
//! cleanly at the token boundary when the budget is reached.

use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub reasoning_budget: Option<i64>, // None = unlimited, >=0 = max thinking tokens
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 0x9e37_79b9_7f4a_7c15,
            max_tokens: 512,
            stop: Vec::new(),
            reasoning_budget: None,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn can_use_gpu_topk(&self, max_k: usize) -> bool {
        self.temperature > 1e-5
            && (1..=max_k).contains(&self.top_k)
            && (self.repeat_penalty - 1.0).abs() <= 1e-5
    }
}

pub struct Sampler {
    rng: u64,
    cand_buf: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: if seed == 0 { 0xdead_beef_cafe_babe } else { seed },
            cand_buf: Vec::with_capacity(256),
        }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn finalize_temperature_sorted(out: &mut Vec<(usize, f32)>, params: &SamplingParams) {
        if out.is_empty() {
            return;
        }
        let max_l = out[0].1;
        let mut sum = 0.0f32;
        for (_, v) in out.iter_mut() {
            *v = (*v - max_l).exp();
            sum += *v;
        }
        if sum <= 0.0 || !sum.is_finite() {
            let id0 = out[0].0;
            out.clear();
            out.push((id0, 1.0));
            return;
        }
        let inv_s = 1.0 / sum;
        for (_, v) in out.iter_mut() {
            *v *= inv_s;
        }

        if params.min_p > 0.0 {
            let thresh = out[0].1 * params.min_p;
            let keep = out.iter().position(|&(_, p)| p < thresh).unwrap_or(out.len()).max(1);
            out.truncate(keep);
        }

        if params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = out.len();
            for (idx, &(_, p)) in out.iter().enumerate() {
                cum += p;
                if cum >= params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            out.truncate(keep.max(1));
        }

        let norm: f32 = out.iter().map(|&(_, p)| p).sum();
        if norm > 0.0 {
            let inv_n = 1.0 / norm;
            for (_, p) in out.iter_mut() {
                *p *= inv_n;
            }
        }
    }

    /// Build exact `(token_id, prob)` distribution directly from pre-reduced GPU Top-K
    /// `(token_id, raw_logit)` pairs (eliminates 3 MB logit D2H + 248k-float CPU scan).
    pub fn build_distribution_from_topk(
        topk: &[(u32, f32)],
        params: &SamplingParams,
        out: &mut Vec<(usize, f32)>,
    ) {
        out.clear();
        if topk.is_empty() {
            return;
        }
        if params.temperature <= 1e-5 {
            let mut best = topk[0];
            for &(id, v) in topk.iter().skip(1) {
                if v > best.1 || (v == best.1 && id < best.0) {
                    best = (id, v);
                }
            }
            out.push((best.0 as usize, 1.0));
            return;
        }
        let k = if params.top_k > 0 { params.top_k.min(topk.len()) } else { topk.len() };
        let inv_t = 1.0 / params.temperature;
        out.reserve(k);
        for &(id, raw_v) in &topk[..k] {
            let v = if raw_v.is_nan() { f32::NEG_INFINITY } else { raw_v * inv_t };
            out.push((id as usize, v));
        }
        out.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        Self::finalize_temperature_sorted(out, params);
    }

    /// Build a normalized `(token_id, prob)` distribution in `out` in `O(V)` time without
    /// sorting the entire vocabulary (`248k+` tokens on Qwen4).
    pub fn build_distribution(
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        out: &mut Vec<(usize, f32)>,
    ) {
        out.clear();
        if logits.is_empty() {
            return;
        }
        let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0 && !history.is_empty();
        let patched_owned: Vec<f32>;
        let scores: &[f32] = if rp_active {
            let mut v = logits.to_vec();
            let start = history.len().saturating_sub(params.repeat_last_n);
            let mut seen = Vec::with_capacity(history.len() - start);
            for &id in &history[start..] {
                let idx = id as usize;
                if idx < v.len() && !seen.contains(&idx) {
                    seen.push(idx);
                    if v[idx] > 0.0 {
                        v[idx] /= params.repeat_penalty;
                    } else {
                        v[idx] *= params.repeat_penalty;
                    }
                }
            }
            patched_owned = v;
            &patched_owned
        } else {
            logits
        };

        if params.temperature <= 1e-5 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            out.push((best_i, 1.0));
            return;
        }

        let inv_t = 1.0 / params.temperature;
        if params.top_k > 0 && params.top_k <= 256 {
            let k = params.top_k.min(scores.len());
            out.reserve(k);
            let mut min_pos = 0usize;
            let mut min_val = f32::INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                let val = if v.is_nan() { f32::NEG_INFINITY } else { v };
                if out.len() < k {
                    out.push((i, val));
                    if val < min_val {
                        min_val = val;
                        min_pos = out.len() - 1;
                    }
                } else if val > min_val {
                    out[min_pos] = (i, val);
                    min_pos = 0;
                    min_val = out[0].1;
                    for (j, &(_, cv)) in out.iter().enumerate().skip(1) {
                        if cv < min_val {
                            min_val = cv;
                            min_pos = j;
                        }
                    }
                }
            }
            for (_, v) in out.iter_mut() {
                *v *= inv_t;
            }
            out.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
        } else {
            let mut max_raw = f32::NEG_INFINITY;
            for &v in scores {
                if v > max_raw {
                    max_raw = v;
                }
            }
            if !max_raw.is_finite() {
                out.push((0, 1.0));
                return;
            }
            for (i, &v) in scores.iter().enumerate() {
                if v.is_finite() {
                    let s = (v - max_raw) * inv_t;
                    if s >= -20.0 {
                        out.push((i, s));
                    }
                }
            }
            if out.is_empty() {
                out.push((0, 1.0));
                return;
            }
            if params.top_k > 0 && params.top_k < out.len() {
                let k = params.top_k;
                out.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                out.truncate(k);
            }
            out.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        Self::finalize_temperature_sorted(out, params);
    }

    fn draw_from_cands(&mut self, cands: &[(usize, f32)]) -> u32 {
        if cands.is_empty() {
            0
        } else if cands.len() == 1 {
            cands[0].0 as u32
        } else {
            let mut r = self.next_f32();
            let mut pick = cands[0].0 as u32;
            for &(id, p) in cands {
                r -= p;
                if r <= 0.0 {
                    pick = id as u32;
                    break;
                }
            }
            pick
        }
    }

    fn verify_cands(&mut self, cands: &[(usize, f32)], params: &SamplingParams, draft_tok: Option<u32>) -> (bool, u32) {
        if cands.is_empty() {
            (false, 0)
        } else if let Some(d) = draft_tok {
            if params.temperature <= 1e-5 {
                let best = cands[0].0 as u32;
                (best == d, best)
            } else {
                let p_d = cands
                    .iter()
                    .find(|&&(id, _)| id as u32 == d)
                    .map(|&(_, p)| p)
                    .unwrap_or(0.0);
                let u = self.next_f32();
                if u < p_d {
                    (true, d)
                } else {
                    let rem_sum: f32 = cands
                        .iter()
                        .filter(|&&(id, _)| id as u32 != d)
                        .map(|&(_, p)| p)
                        .sum();
                    if rem_sum <= 1e-9 {
                        (true, d)
                    } else {
                        let mut r = self.next_f32() * rem_sum;
                        let mut pick = cands
                            .iter()
                            .find(|&&(id, _)| id as u32 != d)
                            .map(|&(id, _)| id as u32)
                            .unwrap_or(d);
                        for &(id, p) in cands {
                            if id as u32 == d {
                                continue;
                            }
                            r -= p;
                            if r <= 0.0 {
                                pick = id as u32;
                                break;
                            }
                        }
                        (false, pick)
                    }
                }
            }
        } else {
            (false, self.draw_from_cands(cands))
        }
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32], params: &SamplingParams) -> u32 {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution(logits, history, params, &mut cands);
        let chosen = self.draw_from_cands(&cands);
        self.cand_buf = cands;
        chosen
    }

    pub fn sample_from_topk(&mut self, topk: &[(u32, f32)], params: &SamplingParams) -> u32 {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution_from_topk(topk, params, &mut cands);
        let chosen = self.draw_from_cands(&cands);
        self.cand_buf = cands;
        chosen
    }

    /// Exact lossless Leviathan et al. (2023) speculative verification against a deterministic
    /// greedy draft token `q(d) = 1`. Returns `(accepted, emitted_token_id)`.
    pub fn verify_or_sample_draft(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        draft_tok: Option<u32>,
    ) -> (bool, u32) {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution(logits, history, params, &mut cands);
        let res = self.verify_cands(&cands, params, draft_tok);
        self.cand_buf = cands;
        res
    }

    pub fn verify_or_sample_from_topk(
        &mut self,
        topk: &[(u32, f32)],
        params: &SamplingParams,
        draft_tok: Option<u32>,
    ) -> (bool, u32) {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution_from_topk(topk, params, &mut cands);
        let res = self.verify_cands(&cands, params, draft_tok);
        self.cand_buf = cands;
        res
    }

    fn verify_stochastic_cands(
        &mut self,
        cands: &[(usize, f32)],
        draft_tok: u32,
        q_dist: &[(u32, f32)],
    ) -> (bool, u32) {
        if cands.is_empty() {
            return (false, 0);
        }
        let p_d = cands
            .iter()
            .find(|&&(id, _)| id as u32 == draft_tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        let q_d = q_dist
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map(|&(_, q)| q)
            .unwrap_or(0.0);
        if q_d <= 0.0 {
            return (false, self.draw_from_cands(cands));
        }
        if p_d >= q_d || self.next_f32() < (p_d / q_d) {
            return (true, draft_tok);
        }
        // Residual distribution w(x) = max(0, p(x) - q(x)); strictly supported inside `cands`.
        let mut rem_sum = 0.0f32;
        for &(id, p) in cands {
            let q = q_dist
                .iter()
                .find(|&&(qid, _)| qid == id as u32)
                .map(|&(_, qv)| qv)
                .unwrap_or(0.0);
            if p > q {
                rem_sum += p - q;
            }
        }
        if rem_sum <= 1e-9 {
            return (false, self.draw_from_cands(cands));
        }
        let mut r = self.next_f32() * rem_sum;
        let mut pick = cands[0].0 as u32;
        for &(id, p) in cands {
            let q = q_dist
                .iter()
                .find(|&&(qid, _)| qid == id as u32)
                .map(|&(_, qv)| qv)
                .unwrap_or(0.0);
            let w = p - q;
            if w > 0.0 {
                pick = id as u32;
                r -= w;
                if r <= 0.0 {
                    break;
                }
            }
        }
        (false, pick)
    }

    /// Exact lossless Leviathan et al. (2023) speculative verification against a stochastic
    /// draft distribution `q_dist` (e.g. DFlash2).
    #[allow(dead_code)]
    pub fn verify_or_sample_stochastic_draft(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        draft_tok: u32,
        q_dist: &[(u32, f32)],
    ) -> (bool, u32) {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution(logits, history, params, &mut cands);
        let res = self.verify_stochastic_cands(&cands, draft_tok, q_dist);
        self.cand_buf = cands;
        res
    }

    /// Exact lossless Leviathan et al. (2023) speculative verification against a stochastic
    /// draft distribution `q_dist` using pre-reduced GPU Top-K target logits.
    #[allow(dead_code)]
    pub fn verify_or_sample_stochastic_from_topk(
        &mut self,
        topk: &[(u32, f32)],
        params: &SamplingParams,
        draft_tok: u32,
        q_dist: &[(u32, f32)],
    ) -> (bool, u32) {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution_from_topk(topk, params, &mut cands);
        let res = self.verify_stochastic_cands(&cands, draft_tok, q_dist);
        self.cand_buf = cands;
        res
    }

    /// Verify children of a tree node against target logits using Leviathan acceptance for
    /// a stochastic primary child (`q_dist = Some`) followed by exact Dirac residual checks
    /// for deterministic runner-up siblings (`q_dist = None`).
    pub fn verify_tree_children_draft(
        &mut self,
        logits: &[f32],
        history: &[u32],
        params: &SamplingParams,
        children: &[TreeChildSpec<'_>],
    ) -> (Option<usize>, u32) {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution(logits, history, params, &mut cands);
        let res = self.verify_tree_cands(&cands, children);
        self.cand_buf = cands;
        res
    }

    pub fn verify_tree_children_from_topk(
        &mut self,
        topk: &[(u32, f32)],
        params: &SamplingParams,
        children: &[TreeChildSpec<'_>],
    ) -> (Option<usize>, u32) {
        let mut cands = std::mem::take(&mut self.cand_buf);
        Self::build_distribution_from_topk(topk, params, &mut cands);
        let res = self.verify_tree_cands(&cands, children);
        self.cand_buf = cands;
        res
    }

    fn verify_tree_cands(
        &mut self,
        cands: &[(usize, f32)],
        children: &[TreeChildSpec<'_>],
    ) -> (Option<usize>, u32) {
        if cands.is_empty() {
            return (None, 0);
        }
        if children.is_empty() {
            return (None, self.draw_from_cands(cands));
        }
        let mut rem: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
        let mut rem_sum = 0.0f32;
        let start_idx = if let Some(q_dist) = children[0].q_dist {
            let draft_tok = children[0].tok;
            let p_d = cands
                .iter()
                .find(|&&(id, _)| id as u32 == draft_tok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_d = q_dist
                .iter()
                .find(|&&(id, _)| id == draft_tok)
                .map(|&(_, q)| q)
                .unwrap_or(0.0);
            if q_d > 0.0 && (p_d >= q_d || self.next_f32() < (p_d / q_d)) {
                return (Some(children[0].batch_idx), draft_tok);
            }
            if q_d <= 0.0 {
                for &(id, p) in cands {
                    if p > 0.0 {
                        rem.push((id as u32, p));
                        rem_sum += p;
                    }
                }
            } else {
                for &(id, p) in cands {
                    let q = q_dist
                        .iter()
                        .find(|&&(qid, _)| qid == id as u32)
                        .map(|&(_, qv)| qv)
                        .unwrap_or(0.0);
                    let w = p - q;
                    if w > 0.0 {
                        rem.push((id as u32, w));
                        rem_sum += w;
                    }
                }
                if rem_sum <= 1e-9 {
                    return (None, self.draw_from_cands(cands));
                }
            }
            1usize
        } else {
            for &(id, p) in cands {
                if p > 0.0 {
                    rem.push((id as u32, p));
                    rem_sum += p;
                }
            }
            0usize
        };
        for ch in &children[start_idx..] {
            if let Some(pos) = rem.iter().position(|&(id, w)| id == ch.tok && w > 0.0) {
                let w_c = rem[pos].1;
                let acc_p = (w_c / rem_sum).min(1.0);
                if self.next_f32() < acc_p {
                    return (Some(ch.batch_idx), ch.tok);
                }
                rem[pos].1 = 0.0;
                rem_sum -= w_c;
                if rem_sum <= 1e-9 {
                    return (None, ch.tok);
                }
            }
        }
        let mut r = self.next_f32() * rem_sum;
        let mut pick = cands[0].0 as u32;
        for &(id, w) in &rem {
            if w > 0.0 {
                pick = id;
                r -= w;
                if r <= 0.0 {
                    break;
                }
            }
        }
        (None, pick)
    }
}

pub struct TreeChildSpec<'a> {
    pub batch_idx: usize,
    pub tok: u32,
    pub q_dist: Option<&'a [(u32, f32)]>,
}

/// KV-invariant sampler-level thinking budget controller.
pub struct ThinkingGuard {
    pub in_think: bool,
    pub closed_by_budget: bool,
    pub think_tokens: usize,
    pub budget: Option<usize>,
    pub think_start_id: Option<u32>,
    pub think_end_id: Option<u32>,
    pub close_seq: Vec<u32>,
    pub pending: VecDeque<u32>,
}

impl ThinkingGuard {
    pub fn new(
        started_in_think: bool,
        budget: Option<i64>,
        think_start_id: Option<u32>,
        think_end_id: Option<u32>,
        close_seq: Vec<u32>,
    ) -> Self {
        let b = budget.filter(|&x| x >= 0).map(|x| x as usize);
        Self {
            in_think: started_in_think,
            closed_by_budget: false,
            think_tokens: 0,
            budget: b,
            think_start_id,
            think_end_id,
            close_seq,
            pending: VecDeque::new(),
        }
    }

    /// Returns a forced token (e.g. `</think>`) when thinking budget is exhausted.
    pub fn next_forced(&mut self) -> Option<u32> {
        if let Some(tok) = self.pending.pop_front() {
            if Some(tok) == self.think_end_id {
                self.in_think = false;
            }
            return Some(tok);
        }
        if self.in_think && !self.closed_by_budget {
            if let Some(b) = self.budget {
                if self.think_tokens >= b && !self.close_seq.is_empty() {
                    self.closed_by_budget = true;
                    for &id in &self.close_seq {
                        self.pending.push_back(id);
                    }
                    if let Some(tok) = self.pending.pop_front() {
                        if Some(tok) == self.think_end_id {
                            self.in_think = false;
                        }
                        return Some(tok);
                    }
                }
            }
        }
        None
    }

    pub fn observe(&mut self, tok: u32) {
        if Some(tok) == self.think_start_id {
            self.in_think = true;
            return;
        }
        if Some(tok) == self.think_end_id {
            self.in_think = false;
            return;
        }
        if self.in_think {
            self.think_tokens += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_guard_forces_close_at_budget() {
        let mut g = ThinkingGuard::new(true, Some(3), Some(10), Some(11), vec![11]);
        assert_eq!(g.next_forced(), None);
        g.observe(5);
        g.observe(6);
        assert_eq!(g.next_forced(), None);
        g.observe(7);
        assert_eq!(g.next_forced(), Some(11));
        assert!(!g.in_think);
        assert!(g.closed_by_budget);
    }

    #[test]
    fn speculative_verify_matches_target_distribution() {
        let logits = [0.2f32, 1.8, 1.1, 0.5, -3.0, -2.0, 0.9, -1.5];
        let mut greedy = SamplingParams::default();
        greedy.temperature = 0.0;
        let mut s_g = Sampler::new(42);
        assert_eq!(s_g.verify_or_sample_draft(&logits, &[], &greedy, Some(1)), (true, 1));
        assert_eq!(s_g.verify_or_sample_draft(&logits, &[], &greedy, Some(2)), (false, 1));

        let mut sp = SamplingParams::default();
        sp.temperature = 0.8;
        sp.top_k = 4;
        sp.top_p = 0.9;
        let mut dist = Vec::new();
        Sampler::build_distribution(&logits, &[], &sp, &mut dist);
        let mut expected = [0.0f64; 8];
        for (id, p) in dist {
            expected[id] = p as f64;
        }
        let n = 20_000usize;
        let mut counts_ref = [0usize; 8];
        let mut counts_spec = [0usize; 8];
        let mut s_ref = Sampler::new(12345);
        let mut s_spec = Sampler::new(67890);
        let mut buf = logits;
        for _ in 0..n {
            counts_ref[s_ref.sample(&mut buf, &[], &sp) as usize] += 1;
            let (_, tok) = s_spec.verify_or_sample_draft(&logits, &[], &sp, Some(1));
            counts_spec[tok as usize] += 1;
        }
        for i in 0..8 {
            let f_ref = counts_ref[i] as f64 / n as f64;
            let f_spec = counts_spec[i] as f64 / n as f64;
            assert!(
                (f_spec - expected[i]).abs() < 0.025 && (f_spec - f_ref).abs() < 0.03,
                "tok={} expected={:.4} ref={:.4} spec={:.4}",
                i, expected[i], f_ref, f_spec
            );
        }
    }

    #[test]
    fn gpu_topk_distribution_and_verify_exact_parity() {
        let mut rng = 0x1357_9bdf_u64;
        let mut logits = vec![0.0f32; 4096];
        for v in &mut logits {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((rng >> 32) as f32) / (u32::MAX as f32) - 0.5) * 12.0;
        }
        let mut sp = SamplingParams::default();
        sp.temperature = 0.6;
        sp.top_k = 20;
        sp.top_p = 0.95;
        sp.min_p = 0.02;
        assert!(sp.can_use_gpu_topk(64));

        let mut ranked: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(sp.top_k);

        let mut d_full = Vec::new();
        let mut d_topk = Vec::new();
        Sampler::build_distribution(&logits, &[], &sp, &mut d_full);
        Sampler::build_distribution_from_topk(&ranked, &sp, &mut d_topk);
        assert_eq!(d_full.len(), d_topk.len());
        for ((id1, p1), (id2, p2)) in d_full.iter().zip(d_topk.iter()) {
            assert_eq!(id1, id2);
            assert!((p1 - p2).abs() < 1e-6, "p1={} p2={}", p1, p2);
        }

        let mut s1 = Sampler::new(999);
        let mut s2 = Sampler::new(999);
        let draft_in = ranked[2].0;
        let draft_out = 4095u32;
        for d in [Some(draft_in), Some(draft_out), None] {
            assert_eq!(
                s1.verify_or_sample_draft(&logits, &[], &sp, d),
                s2.verify_or_sample_from_topk(&ranked, &sp, d)
            );
        }
    }

    #[test]
    fn stochastic_dflash2_verify_matches_exact_target_distribution() {
        let topk: Vec<(u32, f32)> = vec![(10, 2.2), (11, 1.8), (12, 1.1), (13, 0.4), (14, -0.3)];
        let q_dist: Vec<(u32, f32)> = vec![(10, 0.15), (11, 0.50), (12, 0.25), (13, 0.05), (99, 0.05)];
        let mut sp = SamplingParams::default();
        sp.temperature = 0.9;
        sp.top_k = 5;
        sp.top_p = 1.0;

        let mut target = Vec::new();
        Sampler::build_distribution_from_topk(&topk, &sp, &mut target);
        let mut exp_p = std::collections::HashMap::new();
        for (id, p) in target {
            exp_p.insert(id as u32, p as f64);
        }

        let n = 40_000usize;
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let mut s = Sampler::new(0x5a5a_1234);
        for _ in 0..n {
            // Draw draft token from q_dist
            let mut u = s.next_f32();
            let mut dtok = q_dist[0].0;
            for &(id, q) in &q_dist {
                u -= q;
                if u <= 0.0 {
                    dtok = id;
                    break;
                }
            }
            let (_, emitted) = s.verify_or_sample_stochastic_from_topk(&topk, &sp, dtok, &q_dist);
            *counts.entry(emitted).or_insert(0) += 1;
        }
        let mut tv = 0.0f64;
        for (&id, &p) in &exp_p {
            let emp = *counts.get(&id).unwrap_or(&0) as f64 / n as f64;
            tv += (emp - p).abs();
        }
        assert_eq!(*counts.get(&99).unwrap_or(&0), 0, "token outside target support must never be emitted");
        tv *= 0.5;
        assert!(tv < 0.015, "total variation distance too high: {:.4}", tv);
    }

    #[test]
    fn tree_stochastic_dirac_residual_matches_exact_target_distribution() {
        let topk: Vec<(u32, f32)> = vec![(10, 2.2), (11, 1.8), (12, 1.1), (13, 0.4), (14, -0.3)];
        let q_dist: Vec<(u32, f32)> = vec![(10, 0.15), (11, 0.50), (12, 0.25), (13, 0.05), (99, 0.05)];
        let mut sp = SamplingParams::default();
        sp.temperature = 0.9;
        sp.top_k = 5;
        sp.top_p = 1.0;

        let mut target = Vec::new();
        Sampler::build_distribution_from_topk(&topk, &sp, &mut target);
        let mut exp_p = std::collections::HashMap::new();
        for (id, p) in target {
            exp_p.insert(id as u32, p as f64);
        }

        let n = 40_000usize;
        let mut counts = std::collections::HashMap::<u32, usize>::new();
        let mut s = Sampler::new(0x1234_abcd);
        for _ in 0..n {
            let mut u = s.next_f32();
            let mut dtok = q_dist[0].0;
            for &(id, q) in &q_dist {
                u -= q;
                if u <= 0.0 {
                    dtok = id;
                    break;
                }
            }
            let r1 = if dtok == 10 { 12 } else { 10 };
            let r2 = if dtok == 11 { 13 } else { 11 };
            let children = [
                TreeChildSpec { batch_idx: 1, tok: dtok, q_dist: Some(&q_dist) },
                TreeChildSpec { batch_idx: 2, tok: r1, q_dist: None },
                TreeChildSpec { batch_idx: 3, tok: r2, q_dist: None },
            ];
            let (matched, emitted) = s.verify_tree_children_from_topk(&topk, &sp, &children);
            if let Some(bi) = matched {
                let exp_tok = children[bi - 1].tok;
                assert_eq!(emitted, exp_tok);
            }
            *counts.entry(emitted).or_insert(0) += 1;
        }
        assert_eq!(*counts.get(&99).unwrap_or(&0), 0, "out-of-support token must never be emitted");
        let mut max_err = 0.0f64;
        for (&id, &p) in &exp_p {
            let emp = *counts.get(&id).unwrap_or(&0) as f64 / n as f64;
            let err = (emp - p).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 0.015, "max abs prob error too high: {:.4}", max_err);
    }
}
