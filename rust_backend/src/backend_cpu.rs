//! Persistent low-latency CPU threadpool (spin-yield atomic barrier, 0% idle CPU)
//! and vectorized Transformer / MoE / Gated DeltaNet / QSA primitives.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::quant::{quantize_f32_to_q8_0, vec_dot_row, BlockQ8_0, GgmlType};

type TaskFn = Box<dyn Fn(usize, usize) + Send + Sync>;

struct Shared {
    n_threads: usize,
    generation: AtomicUsize,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    task: Mutex<Option<Arc<TaskFn>>>,
    wake_cv: Condvar,
    wake_mu: Mutex<usize>,
    done_cv: Condvar,
    done_mu: Mutex<bool>,
}

pub struct CpuPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl CpuPool {
    pub fn new(n_threads: usize) -> Self {
        let n = n_threads.max(1);
        let shared = Arc::new(Shared {
            n_threads: n,
            generation: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            task: Mutex::new(None),
            wake_cv: Condvar::new(),
            wake_mu: Mutex::new(0),
            done_cv: Condvar::new(),
            done_mu: Mutex::new(true),
        });
        let mut workers = Vec::with_capacity(n.saturating_sub(1));
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            workers.push(
                std::thread::Builder::new()
                    .name(format!("ferrum-cpu-{}", tid))
                    .spawn(move || worker_loop(sh, tid))
                    .expect("spawn cpu worker"),
            );
        }
        Self { shared, workers }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    /// Execute `f(tid, n_threads)` across all threads synchronously.
    /// Uses spin-wait briefly before Condvar sleep for sub-microsecond latency.
    pub fn parallel<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
    {
        if self.shared.n_threads <= 1 {
            f(0, 1);
            return;
        }
        let n = self.shared.n_threads;
        self.shared.done_count.store(0, Ordering::Release);
        {
            let mut g = self.shared.task.lock().unwrap();
            *g = Some(Arc::new(Box::new(f)));
        }
        {
            let mut dm = self.shared.done_mu.lock().unwrap();
            *dm = false;
        }
        let next_gen = self.shared.generation.fetch_add(1, Ordering::AcqRel) + 1;
        {
            let mut wm = self.shared.wake_mu.lock().unwrap();
            *wm = next_gen;
            self.shared.wake_cv.notify_all();
        }
        // Main thread acts as worker 0.
        let task_opt = self.shared.task.lock().unwrap().clone();
        if let Some(t) = task_opt {
            t(0, n);
        }
        let prev = self.shared.done_count.fetch_add(1, Ordering::AcqRel);
        if prev + 1 < n {
            // Brief spin before parking.
            let mut spins = 0usize;
            while self.shared.done_count.load(Ordering::Acquire) < n {
                if spins < 256 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    let mut dm = self.shared.done_mu.lock().unwrap();
                    while !*dm && self.shared.done_count.load(Ordering::Acquire) < n {
                        dm = self.shared.done_cv.wait(dm).unwrap();
                    }
                    break;
                }
            }
        }
    }

    /// Parallel row-slice quantized matrix-vector multiply:
    /// `out[r - row_start] = dot(W[r], x)` for `r in row_start .. row_start + out.len()`.
    pub fn matvec_range(
        &self,
        qtype: GgmlType,
        weights: &[u8],
        cols: usize,
        row_start: usize,
        x_f32: &[f32],
        x_q8: &[BlockQ8_0],
        out: &mut [f32],
    ) {
        let n_rows = out.len();
        if n_rows == 0 {
            return;
        }
        let row_bytes = qtype.row_bytes(cols);
        if self.shared.n_threads <= 1 || n_rows < 16 {
            for i in 0..n_rows {
                let r = row_start + i;
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                out[i] = vec_dot_row(qtype, row, x_f32, x_q8, cols);
            }
            return;
        }
        // Safe scoped dispatch: borrow pointers for the duration of `parallel_scoped`.
        let w_addr = weights.as_ptr() as usize;
        let w_len = weights.len();
        let xf_addr = x_f32.as_ptr() as usize;
        let xf_len = x_f32.len();
        let xq_addr = x_q8.as_ptr() as usize;
        let xq_len = x_q8.len();
        let out_addr = out.as_mut_ptr() as usize;

        self.parallel(move |tid, nth| {
            let chunk = (n_rows + nth - 1) / nth;
            let s = tid * chunk;
            if s >= n_rows {
                return;
            }
            let e = (s + chunk).min(n_rows);
            unsafe {
                let w = std::slice::from_raw_parts(w_addr as *const u8, w_len);
                let xf = std::slice::from_raw_parts(xf_addr as *const f32, xf_len);
                let xq = std::slice::from_raw_parts(xq_addr as *const BlockQ8_0, xq_len);
                let op = out_addr as *mut f32;
                for i in s..e {
                    let r = row_start + i;
                    let row = &w[r * row_bytes..(r + 1) * row_bytes];
                    *op.add(i) = vec_dot_row(qtype, row, xf, xq, cols);
                }
            }
        });
    }

    /// Convenience helper when activations haven't been quantized yet.
    pub fn matvec(
        &self,
        qtype: GgmlType,
        weights: &[u8],
        cols: usize,
        row_start: usize,
        x_f32: &[f32],
        out: &mut [f32],
    ) {
        let mut xq = Vec::new();
        if !matches!(qtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            quantize_f32_to_q8_0(x_f32, &mut xq);
        }
        self.matvec_range(qtype, weights, cols, row_start, x_f32, &xq, out);
    }
}

fn worker_loop(shared: Arc<Shared>, tid: usize) {
    let mut seen_gen = 0usize;
    loop {
        let mut spins = 0usize;
        let mut cur_gen = shared.generation.load(Ordering::Acquire);
        while cur_gen == seen_gen {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
                cur_gen = shared.generation.load(Ordering::Acquire);
            } else {
                let mut wm = shared.wake_mu.lock().unwrap();
                while *wm == seen_gen && !shared.shutdown.load(Ordering::Acquire) {
                    wm = shared.wake_cv.wait(wm).unwrap();
                }
                cur_gen = *wm;
                break;
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_gen = cur_gen;
        let task_opt = shared.task.lock().unwrap().clone();
        if let Some(t) = task_opt {
            t(tid, shared.n_threads);
        }
        if shared.done_count.fetch_add(1, Ordering::AcqRel) + 1 == shared.n_threads {
            let mut dm = shared.done_mu.lock().unwrap();
            *dm = true;
            shared.done_cv.notify_one();
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _wm = self.shared.wake_mu.lock().unwrap();
            self.shared.wake_cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Core neural ops (pure Rust, zero allocations on hot paths)
// ---------------------------------------------------------------------------

#[inline]
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / ((ss / n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

#[inline]
pub fn rms_norm_unit(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / ((ss / n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale;
    }
}

#[inline]
pub fn grouped_rms_norm(x: &[f32], w: &[f32], group_size: usize, n_groups: usize, eps: f32, out: &mut [f32]) {
    for g in 0..n_groups {
        let s = g * group_size;
        let e = s + group_size;
        rms_norm(&x[s..e], &w[s..e], eps, &mut out[s..e]);
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// Apply NeoX-style half-split RoPE (partial rotary dimension `rope_dim <= head_dim`).
pub fn apply_rope_neox(vec: &mut [f32], head_dim: usize, rope_dim: usize, pos: usize, freq_base: f32) {
    let half = rope_dim / 2;
    let n_heads = vec.len() / head_dim;
    for h in 0..n_heads {
        let hd = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let theta = (pos as f32) * freq_base.powf(-2.0 * (i as f32) / (rope_dim as f32));
            let (sin, cos) = theta.sin_cos();
            let x0 = hd[i];
            let x1 = hd[i + half];
            hd[i] = x0 * cos - x1 * sin;
            hd[i + half] = x0 * sin + x1 * cos;
        }
    }
}

/// Apply interleaved NORM-style RoPE `(2*i, 2*i+1)` used by `llama.cpp` for `muse-glimmer` / Llama.
pub fn apply_rope_norm(vec: &mut [f32], head_dim: usize, rope_dim: usize, pos: usize, freq_base: f32) {
    let half = rope_dim / 2;
    let n_heads = vec.len() / head_dim;
    for h in 0..n_heads {
        let hd = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let theta = (pos as f32) * freq_base.powf(-2.0 * (i as f32) / (rope_dim as f32));
            let (sin, cos) = theta.sin_cos();
            let x0 = hd[2 * i];
            let x1 = hd[2 * i + 1];
            hd[2 * i] = x0 * cos - x1 * sin;
            hd[2 * i + 1] = x0 * sin + x1 * cos;
        }
    }
}

/// Exact qwen4exp Gated DeltaNet single-token recurrent update (interleaved heads,
/// output scaled by `1 / sqrt(head_dim)` matching ggml-cpu/ops.cpp).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_net_step(
    q: &[f32],     // [head_dim * n_k_heads]
    k: &[f32],     // [head_dim * n_k_heads]
    v: &[f32],     // [head_dim * n_v_heads]
    g: &[f32],     // [n_v_heads] (already -exp(A) * softplus(alpha + dt_bias))
    beta: &[f32],  // [n_v_heads] (already sigmoid)
    state: &mut [f32], // [n_v_heads * head_dim * head_dim], transposed layout M[j * d + i] = S[i][j]
    head_dim: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    out: &mut [f32], // [head_dim * n_v_heads]
) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut delta = vec![0.0f32; head_dim];
    for hv in 0..n_v_heads {
        let hk = hv % n_k_heads;
        let qh = &q[hk * head_dim..(hk + 1) * head_dim];
        let kh = &k[hk * head_dim..(hk + 1) * head_dim];
        let vh = &v[hv * head_dim..(hv + 1) * head_dim];
        let m = &mut state[hv * head_dim * head_dim..(hv + 1) * head_dim * head_dim];
        let decay = g[hv].exp();
        let bv = beta[hv];
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                gated_delta_net_head_avx2(m, kh, qh, vh, decay, bv, scale, head_dim, &mut delta, &mut out[hv * head_dim..(hv + 1) * head_dim]);
            }
            continue;
        }
        for x in m.iter_mut() {
            *x *= decay;
        }
        for j in 0..head_dim {
            let row = &m[j * head_dim..(j + 1) * head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += row[i] * kh[i];
            }
            delta[j] = (vh[j] - dot) * bv;
        }
        for j in 0..head_dim {
            let row = &mut m[j * head_dim..(j + 1) * head_dim];
            let dj = delta[j];
            for i in 0..head_dim {
                row[i] += dj * kh[i];
            }
        }
        let oh = &mut out[hv * head_dim..(hv + 1) * head_dim];
        for j in 0..head_dim {
            let row = &m[j * head_dim..(j + 1) * head_dim];
            let mut dot = 0.0f32;
            for i in 0..head_dim {
                dot += row[i] * qh[i];
            }
            oh[j] = dot * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gated_delta_net_head_avx2(
    m: &mut [f32],
    kh: &[f32],
    qh: &[f32],
    vh: &[f32],
    decay: f32,
    bv: f32,
    scale: f32,
    head_dim: usize,
    delta: &mut [f32],
    oh: &mut [f32],
) {
    use std::arch::x86_64::*;
    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s, _mm_movehdup_ps(s));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
    };
    let vdec = _mm256_set1_ps(decay);
    let mut idx = 0usize;
    let total = head_dim * head_dim;
    while idx + 8 <= total {
        let p = m.as_mut_ptr().add(idx);
        _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), vdec));
        idx += 8;
    }
    while idx < total {
        m[idx] *= decay;
        idx += 1;
    }
    for j in 0..head_dim {
        let row = m.as_ptr().add(j * head_dim);
        let kp = kh.as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= head_dim {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(kp.add(i)), acc);
            i += 8;
        }
        let mut dot = hsum(acc);
        while i < head_dim {
            dot += *row.add(i) * *kp.add(i);
            i += 1;
        }
        delta[j] = (vh[j] - dot) * bv;
    }
    for j in 0..head_dim {
        let row = m.as_mut_ptr().add(j * head_dim);
        let kp = kh.as_ptr();
        let dj = delta[j];
        let vdj = _mm256_set1_ps(dj);
        let mut i = 0usize;
        while i + 8 <= head_dim {
            let rv = _mm256_loadu_ps(row.add(i));
            let kv = _mm256_loadu_ps(kp.add(i));
            _mm256_storeu_ps(row.add(i), _mm256_fmadd_ps(vdj, kv, rv));
            i += 8;
        }
        while i < head_dim {
            *row.add(i) += dj * *kp.add(i);
            i += 1;
        }
    }
    for j in 0..head_dim {
        let row = m.as_ptr().add(j * head_dim);
        let qp = qh.as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= head_dim {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(qp.add(i)), acc);
            i += 8;
        }
        let mut dot = hsum(acc);
        while i < head_dim {
            dot += *row.add(i) * *qp.add(i);
            i += 1;
        }
        oh[j] = dot * scale;
    }
}

/// Measure effective CPU quantized GEMV bandwidth in GB/s for hybrid calibration.
pub fn benchmark_cpu_gemv_gbps(pool: &CpuPool, qtype: GgmlType, rows: usize, cols: usize, iters: usize) -> f64 {
    let rb = qtype.row_bytes(cols);
    let weights = vec![0x33u8; rows * rb];
    let x = vec![0.1f32; cols];
    let mut xq = Vec::new();
    quantize_f32_to_q8_0(&x, &mut xq);
    let mut out = vec![0.0f32; rows];
    // Warmup
    pool.matvec_range(qtype, &weights, cols, 0, &x, &xq, &mut out);
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        pool.matvec_range(qtype, &weights, cols, 0, &x, &xq, &mut out);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    std::hint::black_box(&out);
    (weights.len() as f64 * iters as f64) / dt / 1e9
}
