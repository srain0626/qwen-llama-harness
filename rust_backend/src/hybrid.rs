//! Simultaneous Hybrid GPU + CPU Co-Execution Engine (inspired by KTransformers / PowerInfer).
//!
//! - Auto-selects CUDA (`sm_*` native NVRTC/dp4a kernels), ROCm/HIP (`gfx*` native wave-shuffle kernels),
//!   Vulkan 1.3 (pure-Rust SPIR-V), or CPU AVX2+FMA barrier pool.
//! - Runs intra-matrix **concurrent row-split** (`submit_gpu_async` -> `cpu_pool.matvec_range` ->
//!   `wait_gpu_async`) and intra-layer **concurrent MoE expert-split** so GPU and CPU work in
//!   true parallel without stalling each other.

use crate::backend_cpu::{benchmark_cpu_gemv_gbps, CpuPool};
use crate::backend_cuda::{enumerate_cuda_devices, CudaBackend, CudaBuffer};
use crate::backend_rocm::{enumerate_rocm_devices, RocmBackend, RocmBuffer};
use crate::backend_vulkan::{enumerate_vulkan_devices, VulkanBackend, VulkanBuffer};
use crate::quant::{quantize_f32_to_q8_0, GgmlType};
use crate::rocm_qwen4::StreamGpuDevice;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    Auto,
    Cuda,
    Rocm,
    Vulkan,
    Cpu,
}

impl BackendChoice {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nv" | "nvidia" => Self::Cuda,
            "rocm" | "hip" => Self::Rocm,
            "vulkan" | "vk" => Self::Vulkan,
            "cpu" => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

pub enum GpuBuffer {
    Cuda(CudaBuffer),
    Rocm(RocmBuffer),
    Vulkan(VulkanBuffer),
}

pub enum GpuBackend {
    Cuda(CudaBackend),
    Rocm(RocmBackend),
    Vulkan(VulkanBackend),
}

impl GpuBackend {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Cuda(_) => "cuda",
            Self::Rocm(_) => "rocm",
            Self::Vulkan(_) => "vulkan",
        }
    }

    pub fn as_stream_device(&self) -> Option<&dyn StreamGpuDevice> {
        match self {
            Self::Cuda(c) => Some(c),
            Self::Rocm(r) => Some(r),
            Self::Vulkan(_) => None,
        }
    }

    pub fn device_name(&self) -> String {
        match self {
            Self::Cuda(c) => format!("{} ({})", c.info.name, c.info.arch),
            Self::Rocm(r) => format!("{} ({})", r.info.name, r.info.arch),
            Self::Vulkan(v) => v.info.name.clone(),
        }
    }

    pub fn total_vram(&self) -> u64 {
        match self {
            Self::Cuda(c) => c.info.total_vram,
            Self::Rocm(r) => r.info.total_vram,
            Self::Vulkan(v) => v.info.total_vram,
        }
    }

    pub fn free_vram(&self) -> u64 {
        match self {
            Self::Cuda(c) => c.free_vram(),
            Self::Rocm(r) => r.free_vram(),
            Self::Vulkan(v) => v.info.total_vram,
        }
    }

    pub fn upload(&self, bytes: &[u8]) -> Result<GpuBuffer, String> {
        match self {
            Self::Cuda(c) => c.upload_buffer(bytes).map(GpuBuffer::Cuda),
            Self::Rocm(r) => r.upload_buffer(bytes).map(GpuBuffer::Rocm),
            Self::Vulkan(v) => v.upload_buffer(bytes).map(GpuBuffer::Vulkan),
        }
    }

    pub fn free(&self, buf: GpuBuffer) {
        match (self, buf) {
            (Self::Cuda(c), GpuBuffer::Cuda(b)) => c.free_buffer(b),
            (Self::Rocm(r), GpuBuffer::Rocm(b)) => r.free_buffer(b),
            (Self::Vulkan(v), GpuBuffer::Vulkan(b)) => v.free_buffer(b),
            _ => {}
        }
    }

    pub fn submit_gemv_async(
        &self,
        qtype: GgmlType,
        buf: &GpuBuffer,
        cols: usize,
        row_off: usize,
        row_count: usize,
        x: &[f32],
    ) -> Result<(), String> {
        match (self, buf) {
            (Self::Cuda(c), GpuBuffer::Cuda(b)) => c.submit_gemv_async(qtype, b, cols, row_off, row_count, x),
            (Self::Rocm(r), GpuBuffer::Rocm(b)) => r.submit_gemv_async(qtype, b, cols, row_off, row_count, x),
            (Self::Vulkan(v), GpuBuffer::Vulkan(b)) => v.submit_gemv_async(qtype, b, cols, row_off, row_count, x),
            _ => Err("mismatched GPU backend buffer".to_string()),
        }
    }

    pub fn submit_gemv_batch_async(
        &self,
        qtype: GgmlType,
        buf: &GpuBuffer,
        cols: usize,
        batches: &[(usize, usize)],
        x: &[f32],
    ) -> Result<(), String> {
        match (self, buf) {
            (Self::Cuda(c), GpuBuffer::Cuda(b)) => c.submit_gemv_batch_async(qtype, b, cols, batches, x),
            (Self::Rocm(r), GpuBuffer::Rocm(b)) => r.submit_gemv_batch_async(qtype, b, cols, batches, x),
            (Self::Vulkan(v), GpuBuffer::Vulkan(b)) => v.submit_gemv_batch_async(qtype, b, cols, batches, x),
            _ => Err("mismatched GPU backend buffer".to_string()),
        }
    }

    pub fn wait_gemv_async(&self, out: &mut [f32]) -> Result<(), String> {
        match self {
            Self::Cuda(c) => c.wait_gemv_async(out),
            Self::Rocm(r) => r.wait_gemv_async(out),
            Self::Vulkan(v) => v.wait_gemv_async(out),
        }
    }

    pub fn benchmark_gbps(&self, qtype: GgmlType, rows: usize, cols: usize, iters: usize) -> Result<f64, String> {
        match self {
            Self::Cuda(c) => c.benchmark_gbps(qtype, rows, cols, iters),
            Self::Rocm(r) => r.benchmark_gbps(qtype, rows, cols, iters),
            Self::Vulkan(v) => v.benchmark_gbps(qtype, rows, cols, iters),
        }
    }
}

pub struct HybridEngine {
    pub gpu: Option<GpuBackend>,
    pub cpu: CpuPool,
    pub gpu_ratio: f32, // fraction [0..1] of rows computed on GPU during explicit split
    pub explicit_split: bool, // true ONLY when user explicitly passed --cpu-gpu-split F
    pub gpu_gbps: f64,
    pub cpu_gbps: f64,
}

impl HybridEngine {
    pub fn init(choice: BackendChoice, device_idx: Option<usize>, n_threads: usize, gpu_ratio: Option<f32>) -> Self {
        let cpu = CpuPool::new(n_threads);
        let gpu = match choice {
            BackendChoice::Cpu => None,
            BackendChoice::Cuda => CudaBackend::new(device_idx.unwrap_or(0) as i32)
                .map(GpuBackend::Cuda)
                .map_err(|e| eprintln!("ferrum: CUDA init skipped: {}", e))
                .ok(),
            BackendChoice::Rocm => RocmBackend::new(device_idx.unwrap_or(0) as i32)
                .map(GpuBackend::Rocm)
                .map_err(|e| eprintln!("ferrum: ROCm init skipped: {}", e))
                .ok(),
            BackendChoice::Vulkan => VulkanBackend::new(device_idx)
                .map(GpuBackend::Vulkan)
                .map_err(|e| eprintln!("ferrum: Vulkan init skipped: {}", e))
                .ok(),
            BackendChoice::Auto => {
                // Prefer native compute backends (CUDA / ROCm — which also unlock the 100%
                // GPU-resident single-stream `dp4a`/`sudot4` engine), conducting a live shootout
                // if both exist, and falling back cleanly to Vulkan 1.3 SPIR-V then CPU!
                let c_opt = CudaBackend::new(device_idx.unwrap_or(0) as i32).ok();
                let r_opt = RocmBackend::new(device_idx.unwrap_or(0) as i32).ok();
                match (c_opt, r_opt) {
                    (Some(c), Some(r)) => {
                        let c_gb = c.benchmark_gbps(GgmlType::IQ4XS, 1024, 4096, 5).unwrap_or(0.0);
                        let r_gb = r.benchmark_gbps(GgmlType::IQ4XS, 1024, 4096, 5).unwrap_or(0.0);
                        eprintln!(
                            "ferrum: auto-backend shootout IQ4_XS 1024x4096 -> CUDA={:.2} GB/s, ROCm={:.2} GB/s",
                            c_gb, r_gb
                        );
                        if r_gb > c_gb {
                            drop(c);
                            Some(GpuBackend::Rocm(r))
                        } else {
                            drop(r);
                            Some(GpuBackend::Cuda(c))
                        }
                    }
                    (Some(c), None) => Some(GpuBackend::Cuda(c)),
                    (None, Some(r)) => Some(GpuBackend::Rocm(r)),
                    (None, None) => VulkanBackend::new(device_idx).ok().map(GpuBackend::Vulkan),
                }
            }
        };
        let mut eng = Self {
            gpu,
            cpu,
            gpu_ratio: gpu_ratio.unwrap_or(1.0).clamp(0.0, 1.0),
            explicit_split: gpu_ratio.is_some(),
            gpu_gbps: 0.0,
            cpu_gbps: 0.0,
        };
        if gpu_ratio.is_none() && eng.gpu.is_some() {
            eng.gpu_ratio = 1.0;
        }
        eng
    }

    pub fn summary(&self) -> String {
        match &self.gpu {
            Some(g) => format!(
                "{}: {} ({:.1} GiB VRAM) + CPU ({} threads, gpu_ratio={:.2})",
                g.kind_name(),
                g.device_name(),
                g.total_vram() as f64 / 1_073_741_824.0,
                self.cpu.num_threads(),
                self.gpu_ratio
            ),
            None => format!("cpu ({} threads)", self.cpu.num_threads()),
        }
    }

    /// Run a fast live bandwidth benchmark on GPU & CPU to compute optimal concurrent split ratio.
    pub fn calibrate(&mut self, qtype: GgmlType) {
        let (rows, cols, iters) = (512usize, 2048usize, 6usize);
        self.cpu_gbps = benchmark_cpu_gemv_gbps(&self.cpu, qtype, rows, cols, iters);
        if let Some(g) = &self.gpu {
            if let Ok(gb) = g.benchmark_gbps(qtype, rows, cols, iters) {
                self.gpu_gbps = gb;
                let tot = self.gpu_gbps + self.cpu_gbps;
                if tot > 0.0 && self.cpu_gbps > 0.0 {
                    // Concurrent ideal ratio: split proportional to sustained bandwidth.
                    self.gpu_ratio = (self.gpu_gbps / tot).clamp(0.50, 0.96) as f32;
                }
            }
        }
    }

    /// Execute `out = W * x` using GPU-only, CPU-only, or **simultaneous GPU+CPU row-split**.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward(
        &self,
        qtype: GgmlType,
        host_bytes: &[u8],
        gpu_buf: Option<&GpuBuffer>,
        cols: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
        ratio_override: Option<f32>,
    ) {
        let use_gpu = match (&self.gpu, gpu_buf) {
            (Some(g), Some(b)) => Some((g, b)),
            _ => None,
        };
        let Some((g, b)) = use_gpu else {
            self.cpu.matvec(qtype, host_bytes, cols, 0, x, &mut out[..rows]);
            return;
        };
        let ratio = ratio_override
            .unwrap_or(if self.explicit_split { self.gpu_ratio } else { 1.0 })
            .clamp(0.0, 1.0);
        let gpu_rows = ((rows as f32) * ratio).round() as usize;
        if gpu_rows >= rows || rows < 64 {
            if g.submit_gemv_async(qtype, b, cols, 0, rows, x).is_ok()
                && g.wait_gemv_async(&mut out[..rows]).is_ok()
            {
                return;
            }
            self.cpu.matvec(qtype, host_bytes, cols, 0, x, &mut out[..rows]);
            return;
        }
        if gpu_rows == 0 {
            self.cpu.matvec(qtype, host_bytes, cols, 0, x, &mut out[..rows]);
            return;
        }
        // True concurrent overlap: submit GPU [0..gpu_rows), compute CPU [gpu_rows..rows), then wait!
        if g.submit_gemv_async(qtype, b, cols, 0, gpu_rows, x).is_ok() {
            let mut xq = Vec::new();
            if !matches!(qtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                quantize_f32_to_q8_0(x, &mut xq);
            }
            self.cpu.matvec_range(qtype, host_bytes, cols, gpu_rows, x, &xq, &mut out[gpu_rows..rows]);
            if g.wait_gemv_async(&mut out[..gpu_rows]).is_ok() {
                return;
            }
        }
        self.cpu.matvec(qtype, host_bytes, cols, 0, x, &mut out[..rows]);
    }

    /// Execute a multi-expert MoE matrix (`[cols, rows_per_exp, n_experts]`):
    /// GPU runs `gpu_slots` experts asynchronously in one batched dispatch while CPU
    /// simultaneously computes `cpu_slots` experts on `CpuPool`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_batch_forward(
        &self,
        qtype: GgmlType,
        host_bytes: &[u8],
        gpu_buf: Option<&GpuBuffer>,
        cols: usize,
        rows_per_exp: usize,
        experts: &[usize],
        gpu_slots: usize, // how many leading entries in `experts` go to GPU when `gpu_buf` is Some
        x: &[f32],
        outs: &mut [Vec<f32>],
    ) {
        let k = experts.len();
        if k == 0 {
            return;
        }
        let use_gpu = match (&self.gpu, gpu_buf) {
            (Some(g), Some(b)) if gpu_slots > 0 => Some((g, b)),
            _ => None,
        };
        let Some((g, b)) = use_gpu else {
            let mut xq = Vec::new();
            if !matches!(qtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                quantize_f32_to_q8_0(x, &mut xq);
            }
            for (s, &exp_id) in experts.iter().enumerate() {
                outs[s].resize(rows_per_exp, 0.0);
                self.cpu.matvec_range(qtype, host_bytes, cols, exp_id * rows_per_exp, x, &xq, &mut outs[s][..rows_per_exp]);
            }
            return;
        };
        let g_cnt = gpu_slots.min(k);
        let batches: Vec<(usize, usize)> = experts[..g_cnt]
            .iter()
            .map(|&eid| (eid * rows_per_exp, rows_per_exp))
            .collect();
        if g.submit_gemv_batch_async(qtype, b, cols, &batches, x).is_ok() {
            if g_cnt < k {
                let mut xq = Vec::new();
                if !matches!(qtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
                    quantize_f32_to_q8_0(x, &mut xq);
                }
                for (s, &exp_id) in experts[g_cnt..k].iter().enumerate() {
                    let dst = &mut outs[g_cnt + s];
                    dst.resize(rows_per_exp, 0.0);
                    self.cpu.matvec_range(qtype, host_bytes, cols, exp_id * rows_per_exp, x, &xq, &mut dst[..rows_per_exp]);
                }
            }
            let mut flat = vec![0.0f32; g_cnt * rows_per_exp];
            if g.wait_gemv_async(&mut flat).is_ok() {
                for s in 0..g_cnt {
                    outs[s].resize(rows_per_exp, 0.0);
                    outs[s][..rows_per_exp].copy_from_slice(&flat[s * rows_per_exp..(s + 1) * rows_per_exp]);
                }
                return;
            }
        }
        // Fallback CPU
        let mut xq = Vec::new();
        if !matches!(qtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
            quantize_f32_to_q8_0(x, &mut xq);
        }
        for (s, &exp_id) in experts.iter().enumerate() {
            outs[s].resize(rows_per_exp, 0.0);
            self.cpu.matvec_range(qtype, host_bytes, cols, exp_id * rows_per_exp, x, &xq, &mut outs[s][..rows_per_exp]);
        }
    }
}

pub fn print_all_devices() {
    println!("Available devices:");
    let cuda = enumerate_cuda_devices();
    for d in &cuda {
        println!(
            "  CUDA{}: {} [{}] ({} MiB, {} MiB free)",
            d.index,
            d.name,
            d.arch,
            d.total_vram / (1024 * 1024),
            d.free_vram / (1024 * 1024)
        );
    }
    let rocm = enumerate_rocm_devices();
    for d in &rocm {
        println!(
            "  ROCm{}: {} [{}] ({} MiB, {} MiB free)",
            d.index,
            d.name,
            d.arch,
            d.total_vram / (1024 * 1024),
            d.free_vram / (1024 * 1024)
        );
    }
    let vk = enumerate_vulkan_devices();
    for d in &vk {
        let kind = match d.device_type {
            2 => "discrete",
            1 => "integrated",
            _ => "other",
        };
        println!(
            "  Vulkan{}: {} [{}] ({} MiB, Vulkan {}.{})",
            d.index,
            d.name,
            kind,
            d.total_vram / (1024 * 1024),
            (d.api_version >> 22) & 0x3ff,
            (d.api_version >> 12) & 0x3ff
        );
    }
    let cpus = crate::os::cpu_threads();
    #[cfg(target_arch = "x86_64")]
    let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        "AVX2+FMA"
    } else {
        "scalar"
    };
    #[cfg(not(target_arch = "x86_64"))]
    let simd = "portable";
    println!("  CPU: {} threads ({})", cpus, simd);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_concurrent_row_split_matches_cpu_reference() {
        let rows = 128usize;
        let cols = 256usize;
        let mut w_bytes = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                let v = ((r * 7 + c * 3) as f32 * 0.01).sin() * 0.5;
                w_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..cols).map(|c| (c as f32 * 0.05).cos()).collect();
        let cpu_only = HybridEngine::init(BackendChoice::Cpu, None, 4, None);
        let mut y_ref = vec![0.0f32; rows];
        cpu_only.linear_forward(GgmlType::F32, &w_bytes, None, cols, rows, &x, &mut y_ref, None);

        let eng = HybridEngine::init(BackendChoice::Auto, None, 4, Some(0.5));
        if let Some(g) = &eng.gpu {
            let gbuf = g.upload(&w_bytes).expect("gpu upload");
            let mut y_hyb = vec![0.0f32; rows];
            eng.linear_forward(GgmlType::F32, &w_bytes, Some(&gbuf), cols, rows, &x, &mut y_hyb, Some(0.5));
            let max_err = y_ref.iter().zip(y_hyb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            g.free(gbuf);
            assert!(max_err < 1e-3, "hybrid {} max_err={}", g.kind_name(), max_err);
        }
    }

    #[test]
    fn gpu_all_11_quant_formats_match_cpu_dequant() {
        let eng = HybridEngine::init(BackendChoice::Auto, None, 4, Some(1.0));
        let Some(g) = &eng.gpu else { return; };
        let rows = 32usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.13).sin() * 0.7).collect();
        let mut rng = 0x9876_5432u32;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as u8
        };
        for qt in [
            GgmlType::F32, GgmlType::F16, GgmlType::BF16,
            GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1,
            GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K,
            GgmlType::IQ4NL, GgmlType::IQ4XS,
        ] {
            let rb = qt.row_bytes(cols);
            let mut raw = vec![0u8; rows * rb];
            let nb = cols / qt.block_elements();
            let bb = qt.block_bytes();
            for r in 0..rows {
                for bi in 0..nb {
                    let b = &mut raw[r * rb + bi * bb..r * rb + (bi + 1) * bb];
                    for byte in b.iter_mut() { *byte = next_u8(); }
                    let d = crate::quant::f32_to_f16(0.02);
                    match qt {
                        GgmlType::F32 => {
                            let v = ((r * 3 + bi) as f32 * 0.01).cos() * 0.5;
                            b.copy_from_slice(&v.to_le_bytes());
                        }
                        GgmlType::F16 => {
                            let v = crate::quant::f32_to_f16(((r + bi) as f32 * 0.01).sin() * 0.5);
                            b.copy_from_slice(&v.to_le_bytes());
                        }
                        GgmlType::BF16 => {
                            let v = ((((r + bi) as f32 * 0.01).sin() * 0.5).to_bits() >> 16) as u16;
                            b.copy_from_slice(&v.to_le_bytes());
                        }
                        GgmlType::Q6K => {
                            b[208] = d as u8;
                            b[209] = (d >> 8) as u8;
                        }
                        _ => {
                            b[0] = d as u8;
                            b[1] = (d >> 8) as u8;
                            if matches!(qt, GgmlType::Q4_1 | GgmlType::Q4K | GgmlType::Q5K) {
                                let m = crate::quant::f32_to_f16(0.01);
                                b[2] = m as u8;
                                b[3] = (m >> 8) as u8;
                            }
                        }
                    }
                }
            }
            let mut y_ref = vec![0.0f32; rows];
            let mut row_f32 = vec![0.0f32; cols];
            for r in 0..rows {
                crate::quant::dequantize_row(qt, &raw[r * rb..(r + 1) * rb], &mut row_f32);
                y_ref[r] = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
            let gbuf = g.upload(&raw).expect("upload");
            let mut y_gpu = vec![0.0f32; rows];
            g.submit_gemv_async(qt, &gbuf, cols, 0, rows, &x).expect("submit");
            g.wait_gemv_async(&mut y_gpu).expect("wait");
            g.free(gbuf);
            let max_err = y_ref.iter().zip(y_gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-2, "GPU {} {:?} max_err={}", g.kind_name(), qt, max_err);
        }
    }
}
