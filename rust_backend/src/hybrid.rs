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
use crate::gpu_stream::StreamGpuDevice;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiGpuMode {
    Auto,
    Tp,
    Pp,
    Off,
}

impl MultiGpuMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "tp" | "tp2" | "tensor" => Self::Tp,
            "pp" | "pp2" | "pipeline" => Self::Pp,
            "off" | "single" | "none" | "0" => Self::Off,
            _ => Self::Auto,
        }
    }

    #[allow(dead_code)]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Tp => "tp",
            Self::Pp => "pp",
            Self::Off => "off",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceSpec {
    Auto,
    Single(usize),
    Pair(usize, usize),
}

impl DeviceSpec {
    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("auto") {
            return Some(Self::Auto);
        }
        if let Some((a, b)) = t.split_once(',') {
            let da = a.trim().parse::<usize>().ok()?;
            let db = b.trim().parse::<usize>().ok()?;
            return Some(Self::Pair(da, db));
        }
        t.parse::<usize>().ok().map(Self::Single)
    }
}

pub fn pick_homogeneous_pair_indices(devs: &[(usize, String, u64, bool)]) -> Option<(usize, usize)> {
    let mut cands: Vec<(usize, &str, u64)> = devs
        .iter()
        .filter(|(_, _, vram, is_disc)| *is_disc && *vram >= 512 * 1024 * 1024)
        .map(|(idx, key, vram, _)| (*idx, key.as_str(), *vram))
        .collect();
    cands.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    for i in 0..cands.len() {
        for j in (i + 1)..cands.len() {
            if cands[i].0 == cands[j].0 || cands[i].1 != cands[j].1 {
                continue;
            }
            let max_v = cands[i].2.max(cands[j].2);
            let min_v = cands[i].2.min(cands[j].2);
            if min_v.saturating_mul(100) >= max_v.saturating_mul(85) {
                return Some((cands[i].0, cands[j].0));
            }
        }
    }
    None
}

pub fn parse_tensor_split(s: &str) -> Option<f32> {
    let t = s.trim();
    if let Some((a, b)) = t.split_once(',') {
        let wa = a.trim().parse::<f32>().ok()?;
        let wb = b.trim().parse::<f32>().ok()?;
        let sum = wa + wb;
        if wa.is_finite() && wb.is_finite() && wa > 0.0 && wb > 0.0 && sum > 0.0 {
            return Some((wa / sum).clamp(0.25, 0.75));
        }
        return None;
    }
    let f = t.parse::<f32>().ok()?;
    if f.is_finite() && f > 0.0 && f < 1.0 {
        Some(f.clamp(0.25, 0.75))
    } else {
        None
    }
}

pub enum GpuBuffer {
    Cuda(CudaBuffer),
    Rocm(RocmBuffer),
    Vulkan(VulkanBuffer),
}

pub enum GpuTensorBuf {
    Single(GpuBuffer),
    ShardedRows {
        buf0: GpuBuffer,
        buf1: GpuBuffer,
        mid_row: usize,
    },
    ShardedExperts {
        buf0: GpuBuffer,
        buf1: GpuBuffer,
        mid_exp: usize,
    },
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
    pub gpu_peer: Option<GpuBackend>,
    pub multi_gpu_mode: MultiGpuMode,
    pub peer_split: f32,
    pub cpu: CpuPool,
    pub gpu_ratio: f32, // fraction [0..1] of rows computed on GPU during explicit split
    pub explicit_split: bool, // true ONLY when user explicitly passed --cpu-gpu-split F
    pub gpu_gbps: f64,
    pub gpu_peer_gbps: f64,
    pub cpu_gbps: f64,
}

impl HybridEngine {
    pub fn init(choice: BackendChoice, device_idx: Option<usize>, n_threads: usize, gpu_ratio: Option<f32>) -> Self {
        let spec = match device_idx {
            Some(i) => DeviceSpec::Single(i),
            None => DeviceSpec::Auto,
        };
        Self::init_multi(choice, spec, MultiGpuMode::Off, None, n_threads, gpu_ratio)
    }

    pub fn init_multi(
        choice: BackendChoice,
        dev_spec: DeviceSpec,
        multi_mode: MultiGpuMode,
        tensor_split: Option<f32>,
        n_threads: usize,
        gpu_ratio: Option<f32>,
    ) -> Self {
        let cpu = CpuPool::new(n_threads);
        let init_pair_cuda = |a: usize, b: usize| -> Option<(GpuBackend, GpuBackend)> {
            let g0 = CudaBackend::new(a as i32).ok()?;
            let g1 = CudaBackend::new(b as i32).ok()?;
            Some((GpuBackend::Cuda(g0), GpuBackend::Cuda(g1)))
        };
        let init_pair_rocm = |a: usize, b: usize| -> Option<(GpuBackend, GpuBackend)> {
            let g0 = RocmBackend::new(a as i32).ok()?;
            let g1 = RocmBackend::new(b as i32).ok()?;
            Some((GpuBackend::Rocm(g0), GpuBackend::Rocm(g1)))
        };
        let init_pair_vk = |a: usize, b: usize| -> Option<(GpuBackend, GpuBackend)> {
            let g0 = VulkanBackend::new(Some(a)).ok()?;
            let g1 = VulkanBackend::new(Some(b)).ok()?;
            Some((GpuBackend::Vulkan(g0), GpuBackend::Vulkan(g1)))
        };
        let find_cuda_pair = || -> Option<(usize, usize)> {
            let devs: Vec<(usize, String, u64, bool)> = enumerate_cuda_devices()
                .into_iter()
                .map(|d| (d.index as usize, d.arch, d.total_vram, true))
                .collect();
            pick_homogeneous_pair_indices(&devs)
        };
        let find_rocm_pair = || -> Option<(usize, usize)> {
            let devs: Vec<(usize, String, u64, bool)> = enumerate_rocm_devices()
                .into_iter()
                .map(|d| (d.index as usize, d.arch, d.total_vram, true))
                .collect();
            pick_homogeneous_pair_indices(&devs)
        };
        let find_vk_pair = || -> Option<(usize, usize)> {
            let devs: Vec<(usize, String, u64, bool)> = enumerate_vulkan_devices()
                .into_iter()
                .map(|d| (d.index, format!("vk_{:04x}", d.vendor_id), d.total_vram, d.device_type == 2))
                .collect();
            pick_homogeneous_pair_indices(&devs)
        };

        let explicit_pair = match dev_spec {
            DeviceSpec::Pair(a, b) if multi_mode != MultiGpuMode::Off => Some((a, b)),
            _ => None,
        };
        let single_idx = match dev_spec {
            DeviceSpec::Single(i) => Some(i),
            DeviceSpec::Pair(a, _) => Some(a),
            DeviceSpec::Auto => None,
        };

        let pair_opt: Option<(GpuBackend, GpuBackend)> = if multi_mode == MultiGpuMode::Off {
            None
        } else if let Some((a, b)) = explicit_pair {
            match choice {
                BackendChoice::Cpu => None,
                BackendChoice::Cuda => init_pair_cuda(a, b),
                BackendChoice::Rocm => init_pair_rocm(a, b),
                BackendChoice::Vulkan => init_pair_vk(a, b),
                BackendChoice::Auto => init_pair_cuda(a, b)
                    .or_else(|| init_pair_rocm(a, b))
                    .or_else(|| init_pair_vk(a, b)),
            }
        } else {
            match (choice, dev_spec) {
                (BackendChoice::Cuda, DeviceSpec::Auto) => find_cuda_pair().and_then(|(a, b)| init_pair_cuda(a, b)),
                (BackendChoice::Rocm, DeviceSpec::Auto) => find_rocm_pair().and_then(|(a, b)| init_pair_rocm(a, b)),
                (BackendChoice::Vulkan, DeviceSpec::Auto) => find_vk_pair().and_then(|(a, b)| init_pair_vk(a, b)),
                (BackendChoice::Auto, DeviceSpec::Auto) => find_cuda_pair()
                    .and_then(|(a, b)| init_pair_cuda(a, b))
                    .or_else(|| find_rocm_pair().and_then(|(a, b)| init_pair_rocm(a, b)))
                    .or_else(|| find_vk_pair().and_then(|(a, b)| init_pair_vk(a, b))),
                _ => None,
            }
        };

        let (gpu, gpu_peer) = if let Some((g0, g1)) = pair_opt {
            (Some(g0), Some(g1))
        } else {
            let g0 = match choice {
                BackendChoice::Cpu => None,
                BackendChoice::Cuda => CudaBackend::new(single_idx.unwrap_or(0) as i32)
                    .map(GpuBackend::Cuda)
                    .map_err(|e| eprintln!("ferrum: CUDA init skipped: {}", e))
                    .ok(),
                BackendChoice::Rocm => RocmBackend::new(single_idx.unwrap_or(0) as i32)
                    .map(GpuBackend::Rocm)
                    .map_err(|e| eprintln!("ferrum: ROCm init skipped: {}", e))
                    .ok(),
                BackendChoice::Vulkan => VulkanBackend::new(single_idx)
                    .map(GpuBackend::Vulkan)
                    .map_err(|e| eprintln!("ferrum: Vulkan init skipped: {}", e))
                    .ok(),
                BackendChoice::Auto => {
                    // Prefer native compute backends (CUDA / ROCm — which also unlock the 100%
                    // GPU-resident single-stream `dp4a`/`sudot4` engine), conducting a live shootout
                    // if both exist, and falling back cleanly to Vulkan 1.3 SPIR-V then CPU!
                    let c_opt = CudaBackend::new(single_idx.unwrap_or(0) as i32).ok();
                    let r_opt = RocmBackend::new(single_idx.unwrap_or(0) as i32).ok();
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
                        (None, None) => VulkanBackend::new(single_idx).ok().map(GpuBackend::Vulkan),
                    }
                }
            };
            (g0, None)
        };
        let eff_mode = if gpu_peer.is_some() { multi_mode } else { MultiGpuMode::Off };
        let mut eng = Self {
            gpu,
            gpu_peer,
            multi_gpu_mode: eff_mode,
            peer_split: tensor_split.unwrap_or(0.50).clamp(0.25, 0.75),
            cpu,
            gpu_ratio: gpu_ratio.unwrap_or(1.0).clamp(0.0, 1.0),
            explicit_split: gpu_ratio.is_some(),
            gpu_gbps: 0.0,
            gpu_peer_gbps: 0.0,
            cpu_gbps: 0.0,
        };
        if gpu_ratio.is_none() && eng.gpu.is_some() {
            eng.gpu_ratio = 1.0;
        }
        eng
    }

    pub fn summary(&self) -> String {
        match (&self.gpu, &self.gpu_peer) {
            (Some(g0), Some(g1)) => {
                let tot_gib = (g0.total_vram() + g1.total_vram()) as f64 / 1_073_741_824.0;
                format!(
                    "{}: 2x {} ({:.1} GiB VRAM, mode={}, split={:.2}/{:.2}) + CPU ({} threads)",
                    g0.kind_name(),
                    g0.device_name(),
                    tot_gib,
                    self.multi_gpu_mode.as_str(),
                    self.peer_split,
                    1.0 - self.peer_split,
                    self.cpu.num_threads(),
                )
            }
            (Some(g), None) => format!(
                "{}: {} ({:.1} GiB VRAM) + CPU ({} threads, gpu_ratio={:.2})",
                g.kind_name(),
                g.device_name(),
                g.total_vram() as f64 / 1_073_741_824.0,
                self.cpu.num_threads(),
                self.gpu_ratio
            ),
            (None, _) => format!("cpu ({} threads)", self.cpu.num_threads()),
        }
    }

    pub fn total_gpu_vram_free(&self, reserve_bytes: u64) -> u64 {
        let f0 = self.gpu.as_ref().map(|g| g.free_vram().saturating_sub(reserve_bytes)).unwrap_or(0);
        let f1 = self.gpu_peer.as_ref().map(|g| g.free_vram().saturating_sub(reserve_bytes)).unwrap_or(0);
        f0.saturating_add(f1)
    }

    pub fn upload_sharded_rows(
        &self,
        qtype: GgmlType,
        raw: &[u8],
        cols: usize,
        rows: usize,
    ) -> Result<GpuTensorBuf, String> {
        let g0 = self.gpu.as_ref().ok_or_else(|| "no GPU".to_string())?;
        if let Some(g1) = &self.gpu_peer {
            if rows >= 8 {
                let mid = ((((rows as f32) * self.peer_split).round() as usize) + 3) & !3;
                let mid = mid.clamp(4, rows - 4);
                let rb = qtype.row_bytes(cols);
                let split_b = mid * rb;
                if split_b <= raw.len() {
                    let b0 = g0.upload(&raw[..split_b])?;
                    match g1.upload(&raw[split_b..rows * rb]) {
                        Ok(b1) => return Ok(GpuTensorBuf::ShardedRows { buf0: b0, buf1: b1, mid_row: mid }),
                        Err(e) => {
                            g0.free(b0);
                            return Err(e);
                        }
                    }
                }
            }
        }
        g0.upload(raw).map(GpuTensorBuf::Single)
    }

    pub fn upload_sharded_experts(
        &self,
        raw: &[u8],
        exp_bytes: usize,
        n_experts: usize,
    ) -> Result<GpuTensorBuf, String> {
        let g0 = self.gpu.as_ref().ok_or_else(|| "no GPU".to_string())?;
        if let Some(g1) = &self.gpu_peer {
            if n_experts >= 2 && exp_bytes > 0 {
                let mid = (((n_experts as f32) * self.peer_split).round() as usize).clamp(1, n_experts - 1);
                let split_b = mid * exp_bytes;
                let total_b = n_experts * exp_bytes;
                if split_b <= raw.len() && total_b <= raw.len() {
                    let b0 = g0.upload(&raw[..split_b])?;
                    match g1.upload(&raw[split_b..total_b]) {
                        Ok(b1) => return Ok(GpuTensorBuf::ShardedExperts { buf0: b0, buf1: b1, mid_exp: mid }),
                        Err(e) => {
                            g0.free(b0);
                            return Err(e);
                        }
                    }
                }
            }
        }
        g0.upload(raw).map(GpuTensorBuf::Single)
    }

    #[allow(dead_code)]
    pub fn free_tensor_buf(&self, tb: GpuTensorBuf) {
        match tb {
            GpuTensorBuf::Single(b) => {
                if let Some(g0) = &self.gpu { g0.free(b); }
            }
            GpuTensorBuf::ShardedRows { buf0, buf1, .. }
            | GpuTensorBuf::ShardedExperts { buf0, buf1, .. } => {
                if let Some(g0) = &self.gpu { g0.free(buf0); }
                if let Some(g1) = &self.gpu_peer { g1.free(buf1); }
            }
        }
    }

    /// Run a fast live bandwidth benchmark on GPU(s) & CPU to compute optimal concurrent split ratio.
    pub fn calibrate(&mut self, qtype: GgmlType) {
        let (rows, cols, iters) = (512usize, 2048usize, 6usize);
        self.cpu_gbps = benchmark_cpu_gemv_gbps(&self.cpu, qtype, rows, cols, iters);
        if let Some(g0) = &self.gpu {
            if let Ok(gb0) = g0.benchmark_gbps(qtype, rows, cols, iters) {
                self.gpu_gbps = gb0;
                if let Some(g1) = &self.gpu_peer {
                    if let Ok(gb1) = g1.benchmark_gbps(qtype, rows, cols, iters) {
                        self.gpu_peer_gbps = gb1;
                        let gsum = gb0 + gb1;
                        if gsum > 0.0 {
                            self.peer_split = (gb0 / gsum).clamp(0.25, 0.75) as f32;
                        }
                    }
                }
                let tot_gpu = self.gpu_gbps + self.gpu_peer_gbps;
                let tot = tot_gpu + self.cpu_gbps;
                if tot > 0.0 && self.cpu_gbps > 0.0 {
                    self.gpu_ratio = (tot_gpu / tot).clamp(0.50, 0.96) as f32;
                }
            }
        }
    }

    /// Execute `out = W * x` using dual-GPU row-split, GPU-only, CPU-only, or GPU+CPU row-split.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward(
        &self,
        qtype: GgmlType,
        host_bytes: &[u8],
        gpu_buf: Option<&GpuTensorBuf>,
        cols: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
        ratio_override: Option<f32>,
    ) {
        if let (Some(g0), Some(g1), Some(GpuTensorBuf::ShardedRows { buf0, buf1, mid_row })) =
            (&self.gpu, &self.gpu_peer, gpu_buf)
        {
            let r0 = (*mid_row).min(rows);
            let r1 = rows.saturating_sub(r0);
            if r0 > 0 && r1 > 0
                && g0.submit_gemv_async(qtype, buf0, cols, 0, r0, x).is_ok()
                && g1.submit_gemv_async(qtype, buf1, cols, 0, r1, x).is_ok()
            {
                let ok0 = g0.wait_gemv_async(&mut out[..r0]).is_ok();
                let ok1 = g1.wait_gemv_async(&mut out[r0..rows]).is_ok();
                if ok0 && ok1 {
                    return;
                }
            }
            self.cpu.matvec(qtype, host_bytes, cols, 0, x, &mut out[..rows]);
            return;
        }
        let use_gpu = match (&self.gpu, gpu_buf) {
            (Some(g), Some(GpuTensorBuf::Single(b))) => Some((g, b)),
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
        gpu_buf: Option<&GpuTensorBuf>,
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
        if let (Some(g0), Some(g1), Some(GpuTensorBuf::ShardedExperts { buf0, buf1, mid_exp })) =
            (&self.gpu, &self.gpu_peer, gpu_buf)
        {
            if gpu_slots > 0 {
                let mut g0_slots: Vec<usize> = Vec::with_capacity(k);
                let mut g0_batches: Vec<(usize, usize)> = Vec::with_capacity(k);
                let mut g1_slots: Vec<usize> = Vec::with_capacity(k);
                let mut g1_batches: Vec<(usize, usize)> = Vec::with_capacity(k);
                for (s, &eid) in experts.iter().enumerate() {
                    if eid < *mid_exp {
                        g0_slots.push(s);
                        g0_batches.push((eid * rows_per_exp, rows_per_exp));
                    } else {
                        g1_slots.push(s);
                        g1_batches.push(((eid - *mid_exp) * rows_per_exp, rows_per_exp));
                    }
                }
                let ok0 = if !g0_batches.is_empty() {
                    g0.submit_gemv_batch_async(qtype, buf0, cols, &g0_batches, x).is_ok()
                } else {
                    true
                };
                let ok1 = if !g1_batches.is_empty() {
                    g1.submit_gemv_batch_async(qtype, buf1, cols, &g1_batches, x).is_ok()
                } else {
                    true
                };
                if ok0 && ok1 {
                    let mut w0_ok = true;
                    if !g0_batches.is_empty() {
                        let mut flat0 = vec![0.0f32; g0_batches.len() * rows_per_exp];
                        w0_ok = g0.wait_gemv_async(&mut flat0).is_ok();
                        if w0_ok {
                            for (i, &s) in g0_slots.iter().enumerate() {
                                outs[s].resize(rows_per_exp, 0.0);
                                outs[s][..rows_per_exp].copy_from_slice(&flat0[i * rows_per_exp..(i + 1) * rows_per_exp]);
                            }
                        }
                    }
                    let mut w1_ok = true;
                    if !g1_batches.is_empty() {
                        let mut flat1 = vec![0.0f32; g1_batches.len() * rows_per_exp];
                        w1_ok = g1.wait_gemv_async(&mut flat1).is_ok();
                        if w1_ok {
                            for (i, &s) in g1_slots.iter().enumerate() {
                                outs[s].resize(rows_per_exp, 0.0);
                                outs[s][..rows_per_exp].copy_from_slice(&flat1[i * rows_per_exp..(i + 1) * rows_per_exp]);
                            }
                        }
                    }
                    if w0_ok && w1_ok {
                        return;
                    }
                }
            }
        }
        let use_gpu = match (&self.gpu, gpu_buf) {
            (Some(g), Some(GpuTensorBuf::Single(b))) if gpu_slots > 0 => Some((g, b)),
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
            let gbuf = GpuTensorBuf::Single(g.upload(&w_bytes).expect("gpu upload"));
            let mut y_hyb = vec![0.0f32; rows];
            eng.linear_forward(GgmlType::F32, &w_bytes, Some(&gbuf), cols, rows, &x, &mut y_hyb, Some(0.5));
            let max_err = y_ref.iter().zip(y_hyb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eng.free_tensor_buf(gbuf);
            assert!(max_err < 1e-3, "hybrid {} max_err={}", g.kind_name(), max_err);
        }
    }

    #[test]
    fn homogeneous_pair_detection_requires_matching_distinct_gpus() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(pick_homogeneous_pair_indices(&[(0, "gfx1201".into(), 16 * gib, true)]), None);
        assert_eq!(
            pick_homogeneous_pair_indices(&[
                (0, "gfx1201".into(), 16 * gib, true),
                (1, "gfx1036".into(), 512 * 1024 * 1024, false),
            ]),
            None
        );
        assert_eq!(
            pick_homogeneous_pair_indices(&[
                (0, "sm_89".into(), 24 * gib, true),
                (1, "sm_89".into(), 12 * gib, true),
            ]),
            None
        );
        assert_eq!(
            pick_homogeneous_pair_indices(&[
                (0, "gfx1201".into(), 16 * gib, true),
                (1, "gfx1201".into(), 16 * gib, true),
            ]),
            Some((0, 1))
        );
        assert_eq!(
            pick_homogeneous_pair_indices(&[
                (0, "sm_86".into(), 8 * gib, true),
                (1, "sm_89".into(), 16 * gib, true),
                (2, "sm_89".into(), 15 * gib, true),
            ]),
            Some((1, 2))
        );
    }

    #[test]
    fn dual_gpu_sharded_rows_and_experts_match_reference() {
        let eng = HybridEngine::init_multi(
            BackendChoice::Auto,
            DeviceSpec::Pair(0, 0),
            MultiGpuMode::Tp,
            Some(0.5),
            4,
            Some(1.0),
        );
        if eng.gpu.is_none() || eng.gpu_peer.is_none() {
            return;
        }
        let cpu_only = HybridEngine::init(BackendChoice::Cpu, None, 4, None);
        let rows = 64usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.07).cos() * 0.5).collect();
        let rb_f32 = GgmlType::F32.row_bytes(cols);
        let mut w_f32 = Vec::with_capacity(rows * rb_f32);
        for r in 0..rows {
            for c in 0..cols {
                w_f32.extend_from_slice(&((((r * 13 + c * 5) as f32) * 0.01).sin() * 0.25).to_le_bytes());
            }
        }
        let mut y_ref = vec![0.0f32; rows];
        cpu_only.linear_forward(GgmlType::F32, &w_f32, None, cols, rows, &x, &mut y_ref, None);
        let sh_rows = eng.upload_sharded_rows(GgmlType::F32, &w_f32, cols, rows).expect("shard rows");
        let mut y_sh = vec![0.0f32; rows];
        eng.linear_forward(GgmlType::F32, &w_f32, Some(&sh_rows), cols, rows, &x, &mut y_sh, None);
        eng.free_tensor_buf(sh_rows);
        let err_r = y_ref.iter().zip(y_sh.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_r < 1e-4, "sharded rows F32 err={}", err_r);

        // Sharded 4 experts (2 on GPU0, 2 on GPU1) queried across both GPUs concurrently
        let n_exp = 4usize;
        let erows = 32usize;
        let exp_bytes = erows * rb_f32;
        let mut w_exp = Vec::with_capacity(n_exp * exp_bytes);
        for e in 0..n_exp {
            for r in 0..erows {
                for c in 0..cols {
                    w_exp.extend_from_slice(&((((e * 101 + r * 7 + c * 3) as f32) * 0.01).sin() * 0.2).to_le_bytes());
                }
            }
        }
        let experts = [0usize, 3usize, 1usize, 2usize];
        let mut outs_ref = vec![Vec::new(); 4];
        let mut outs_sh = vec![Vec::new(); 4];
        cpu_only.moe_batch_forward(GgmlType::F32, &w_exp, None, cols, erows, &experts, 0, &x, &mut outs_ref);
        let sh_exp = eng.upload_sharded_experts(&w_exp, exp_bytes, n_exp).expect("shard exp");
        eng.moe_batch_forward(GgmlType::F32, &w_exp, Some(&sh_exp), cols, erows, &experts, 4, &x, &mut outs_sh);
        eng.free_tensor_buf(sh_exp);
        for s in 0..4 {
            let err_e = outs_ref[s].iter().zip(outs_sh[s].iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_e < 1e-4, "sharded experts slot={} err={}", s, err_e);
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
