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

pub struct Sampler {
    rng: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self { rng: if seed == 0 { 0xdead_beef_cafe_babe } else { seed } }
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

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32], params: &SamplingParams) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        // Apply repetition penalty
        if (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0 {
            let start = history.len().saturating_sub(params.repeat_last_n);
            let mut seen = Vec::with_capacity(history.len() - start);
            for &id in &history[start..] {
                let idx = id as usize;
                if idx < logits.len() && !seen.contains(&idx) {
                    seen.push(idx);
                    if logits[idx] > 0.0 {
                        logits[idx] /= params.repeat_penalty;
                    } else {
                        logits[idx] *= params.repeat_penalty;
                    }
                }
            }
        }

        if params.temperature <= 1e-5 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let inv_t = 1.0 / params.temperature;
        let mut cands: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if params.top_k > 0 && params.top_k < cands.len() {
            cands.truncate(params.top_k);
        }

        let max_l = cands[0].1;
        let mut sum = 0.0f32;
        for (_, v) in &mut cands {
            *v = (*v - max_l).exp();
            sum += *v;
        }
        if sum <= 0.0 {
            return cands[0].0 as u32;
        }
        let inv_s = 1.0 / sum;
        for (_, v) in &mut cands {
            *v *= inv_s;
        }

        if params.min_p > 0.0 {
            let thresh = cands[0].1 * params.min_p;
            let keep = cands.iter().position(|&(_, p)| p < thresh).unwrap_or(cands.len()).max(1);
            cands.truncate(keep);
        }

        if params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = cands.len();
            for (idx, &(_, p)) in cands.iter().enumerate() {
                cum += p;
                if cum >= params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            cands.truncate(keep.max(1));
        }

        let norm: f32 = cands.iter().map(|&(_, p)| p).sum();
        let mut r = self.next_f32() * norm;
        for &(id, p) in &cands {
            r -= p;
            if r <= 0.0 {
                return id as u32;
            }
        }
        cands[0].0 as u32
    }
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
}
