<p align="center">
  <img src="assets/thumbnail.svg" alt="Ferrum — Zero-Dependency LLM Inference Engine & Autonomous Agent Harness" width="840"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.10.0-f59e0b?style=flat-square" alt="Version 0.10.0"/>
  <img src="https://img.shields.io/badge/Rust-std_only_(0_crates)-0f172a?style=flat-square&logo=rust&logoColor=f8fafc" alt="Rust std only"/>
  <img src="https://img.shields.io/badge/binary-3.26_MB-16a34a?style=flat-square" alt="3.26 MB single binary"/>
  <img src="https://img.shields.io/badge/TUI_RSS-6.32_MB-0ea5e9?style=flat-square" alt="6.32 MB TUI RSS"/>
  <img src="https://img.shields.io/badge/backends-CUDA_%7C_ROCm_%7C_Vulkan_%7C_AVX2-1e293b?style=flat-square" alt="Backends"/>
  <img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License"/>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="#benchmarks--comparison">Benchmarks</a> ·
  <a href="#how-is-a-326-mb-binary-this-fast">Why So Fast?</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#internal-architecture">Architecture</a> ·
  <a href="#agent-loop--built-in-tools">Tools</a> ·
  <a href="#configuration">Config</a>
</p>

<p align="center">
  <b>What if a single <code>3.26 MB</code> binary with <i>zero</i> external crates ran a 35B MoE model faster than a bloated multi-GB stack — and shipped an autonomous coding agent, stateful shell, <code>0.44 ms</code> SSH multiplexer, and <code>6.32 MB</code> live studio dashboard inside?</b><br/>
  No PyTorch · No Cargo crates · No compile-time GPU SDKs · No Node.js · Just <b>Ferrum</b>.
</p>

<p align="center">
  <img src="assets/hero-benchmarks.svg" alt="Ferrum Measured Benchmarks, Engine-Harness Co-Design & Radical Lightweighting" width="880"/>
</p>

---

## How Is a `3.26 MB` Binary This Fast?

Most local agent setups glue a multi-GB inference stack to an external Python/Node framework that knows nothing about KV prefix reuse, recurrent DeltaNet checkpoints, or speculative drafting. **Ferrum** co-designs the inference engine and the agent harness as **one cohesive zero-dependency runtime**.

| | Breakthrough | What It Unlocks |
| :-: | :--- | :--- |
| **0** | **True Zero-Dependency `3.26 MB` Single Binary** | Empty `[dependencies]` in `Cargo.toml` (`std` only) and `dependencies = []` in `pyproject.toml`. Dynamically loads `nvcuda`/`nvrtc`, `amdhip64`/`hiprtc`, or `vulkan-1` (with an in-memory **SPIR-V 1.3** bytecode emitter) at runtime — zero compile-time GPU SDK required. |
| **⚡** | **Zero-HTTP In-Process Fusion & Auto-Background** | `ferrum agent -m model.gguf "<task>"` runs the entire agent loop directly against `Arc<ServerState>` with **0 HTTP/JSON serialization overhead**. Long local/remote commands auto-handoff to non-killing background jobs on soft timeout and reactively inject `[Background Task Completed]` with KV prefix preserved. |
| **🧠** | **KV- & Recurrent-Cache Co-Design (`96.3%` Hit)** | Turn-0 `wire_level` anchoring + sampler-level `ThinkingGuard` (`reasoning_budget`), `SlotRole` (`Main` vs `Aux`) isolation so `critic_review` & subagents never evict `slot 0`'s hot cache, BPE system+tools prefix token caching, and DeltaNet checkpoint-aligned observation masking (`observe_mask_aligned`). |
| **🚀** | **`O(1)` Long-Context, `85.0 t/s` DFlash2 & `0.44 ms` Tooling** | Single-stream CUDA (`dp4a`) / ROCm (`sudot4`) engine, GPU-resident **DFlash2 tree speculative decode** (**`84.98 tok/s`** on `2× RTX 2080 Ti` @ `262K` ctx), zero-DMA `vec4` BF16 `TP=2` AllReduce, GPU **QSA Lightning Indexer** (`top_k=2048`), Unified Paged `Q8_0` KV Pool (`-kvu`), **Ring-Buffer SWA** (`W=2048` up to 1M ctx), pure-Rust **`SshMultiplexer`** (**`495×`** faster warm RTT), trigram Bloom **`fast_index`**, and `6.32 MB` 4-tab **`ferrum tui`**. |

---

## Benchmarks & Comparison

### 1. Single-GPU ROCm Inference Speed (`Qwen4-35B-A3B-UD-IQ4_XS`)

Measured on `AMD Radeon RX 9070 XT 16 GB (gfx1201, ROCm 7.2, PCIe 5.0 x16)`, `-c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2` (`temp=0`, thinking off). Baseline compared against a standard Vulkan `65K` server with matching flags:

| Workload | Metric | Vulkan Baseline (`65K`) | **Ferrum ROCm (`16K`)** | **Ferrum ROCm (`65K`)** |
| :--- | :--- | ---: | ---: | ---: |
| **Short cold** (`24–34 tok`, `gen=64`) | Wall / `pp` / `tg` | `1.492s` / `82.6 t/s` (`411.5ms`) / `59.4 t/s` | **`1.431s`** / **`135.8 t/s`** (`176.7ms`) / `54.9 t/s` | **`1.433s`** / **`135.0 t/s`** (`177.8ms`) / `55.1 t/s` |
| **Short warm** (prefix cache hit) | Wall / `pp` / `tg` | `0.971s` / `59.0ms` / `71.9 t/s` | **`0.888s`** / **`21.2ms`** / **`77.8 t/s`** | **`0.929s`** / **`22.1ms`** / **`74.1 t/s`** |
| **Long cold** (`249–252 tok`, `gen=128`) | Wall / `pp` / `tg` | `3.588s` / `171.7 t/s` (`1450.4ms`) / `59.7 t/s` | **`3.333s`** / **`189.0 t/s`** (`1333.3ms`) / **`66.0 t/s`** | **`3.412s`** / **`184.6 t/s`** (`1365.0ms`) / **`64.1 t/s`** |
| **Long warm** (prefix cache hit) | Wall / `pp` / `tg` | `1.897s` / `56.1ms` / `69.1 t/s` | **`1.808s`** / **`26.2ms`** / **`73.6 t/s`** | **`1.886s`** / **`27.0ms`** / **`70.6 t/s`** |

- **Model cold load**: `36.2s` (`v0.2.0`) → **`12.2s` (`16K`) / `13.1s` (`65K`)** (**`2.97×`** faster).
- **Peak GPU clock window**: **`pp 387–392 t/s`** (`643–651ms`) and **`tg 89.7 t/s`** (`2.129s` total wall).
- **Memory savings**: per-layer KV skips recurrent DeltaNet layers (~**75% KV RAM reduction**); Unified Paged KV (`-kvu`) reclaims ~**792 MiB VRAM** + **1.58 GiB host RAM**; Muse Glimmer Ring-Buffer SWA (`W=2048`) saves ~**70–75% KV memory** at 64K–1M context.

### 2. Dual-GPU CUDA TP=2 + DFlash2 Tree Speculative Decode (`Muse-Glimmer-1.5-30B-INT4-Q4_K`)

Measured on `2× NVIDIA GeForce RTX 2080 Ti 11 GB (sm_75, 68 SMs/GPU, asymmetric PCIe Gen3 x16 + Gen3 x4, p2p=false)` with `-c 262144 -np 2 -kvu -ctk q8_0 -ctv q8_0 --backend cuda --devices 0,1 --multi-gpu auto --tensor-split 0.5,0.5 -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash,ngram-mod --spec-draft-n-max 15 --spec-draft-p-min 0.5` (`18,455.0 MiB` VRAM across 731 tensors, `0.0+0.0 MiB` DFlash2 weight spill, `fffd=0` clean Korean UTF-8):

| Workload | `llama-server` Baseline | Initial DFlash2 | Round-5 (`134ff65`) | Round-6 (`988961a`) | **Ferrum `v0.9.0` (`9c06ce5`)** | Speedup vs Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Korean Chat (`temp=0`, 256 tok)** | `26–32 t/s` | `58.88 t/s` | `68.45 t/s` | `77.00 t/s` | **`84.98 t/s`** (`pp 288.90`, `190/430` acc, `3.19s`) | **`2.66–3.27×`** |
| **Korean Chat (`temp=0.6`, `top_k=64`, `top_p=0.95`)** | `26–32 t/s` | `40.80 t/s` | `51.72 t/s` | `67.49 t/s` | **`77.45 t/s`** (`184/457` acc, `3.32s`) | **`2.42–2.98×`** |
| **Rust LRU Cache (`temp=0`, 384 tok)** | `26–32 t/s` | `50.91 t/s` | `60.87 t/s` | `75.08 t/s` | **`81.56 t/s`** (`pp 305.73`, `283/648` acc, `4.88s`) | **`2.55–3.14×`** |

- **GPU-resident `TP=2` DFlash2 Draft Tree**: EAGLE-2 best-first expected-acceptance expansion with an `N_TILE=4` vs `N_TILE=8` cost gate, exact Leviathan stochastic primary + deterministic Dirac residual sibling verification, and 1-launch multi-layer KV & tap compaction after non-contiguous tree acceptance.
- **Zero-DMA `vec4` BF16 `TP=2` AllReduce**: streams packed BF16 directly across the mapped PCIe host ring (halving Gen3 x4 payload) and fuses peer receive + post-norm + residual add + next pre-norm + `Q8_1` quantization into a single 512-thread `vec4` kernel.
- **Wave-saturated `Q4_K` & GQA kernels**: single-launch 4-matrix `qkvg` (`M_TILE=32`, 136 CTAs on 68 SMs), fused `ffn_gate+up+SwiGLU+Q8_1`, occupancy-aware `split-K` GQA with warp-parallel KV loads, and `Q8_1` quantization fused directly into `gqa_splitk_reduce_gate_k`.

### 3. Co-Design in Action: KV Stability & Zero-Timeout Async Execution

<p align="center">
  <img src="assets/codesign-timeline.svg" alt="40-Step KV Cache Stability and Zero-Timeout Async Background Handoff" width="880"/>
</p>

### 4. Architecture Stack & Harness Evolution (`Early Prototype` → `Ferrum v0.10.0`)

| Dimension | Typical Local Stack / Early Prototype | **Ferrum `v0.10.0`** |
| :--- | :--- | :--- |
| **External dependencies** | Dozens–hundreds of npm/pip/Cargo packages | **0 crates / 0 pip packages** (`std` + Python stdlib) |
| **Binary / runtime footprint** | Hundreds of MB – multi-GB stack | **`3.26 MB`** single stripped binary (engine + harness + shell + TUI + installer) |
| **GPU SDK at build time** | CUDA / ROCm / Vulkan SDK headers & `glslc`/`shaderc` | **None** (runtime FFI + JIT PTX/HIP + in-memory SPIR-V 1.3) |
| **Agent → LLM transport** | HTTP/TCP + JSON encode/decode every step | **In-process `Arc<ServerState>`** (or Keep-Alive HTTP/SSE for `ferrum serve`) |
| **Dynamic thinking effort** | Mutates system prompt → **100% KV prefix loss** | **Turn-0 `wire_level` anchor + sampler-level `ThinkingGuard`** (0% cache loss) |
| **Critic / subagent on `-np 2+`** | Trivial BOS overlap wipes `slot 0`'s hot cache | **`SlotRole::Aux` affinity** preserves active agent's hot KV slot |
| **Context compression** | Fixed char limit; triggers `<50%` ctx | `chars/tok` calibration + **72% hysteresis mask / 88% sparse compact** (**90–96.3% KV hit**) |
| **Tool-call reliability** | Raw native JSON only; truncated calls abort | Multi-format rescue (**Qwen XML**, **Muse ATEM**, JSON, Markdown, `</think>` tail), retry & alias normalization |
| **Execution & async jobs** | Fragile quoting; long runs die on timeout | Built-in **`lsh` (`ferrum sh`)**, **auto-background on soft timeout**, reactive `[Background Task Completed]`, `bg_process wait_any` |
| **Remote SSH dev workflow** | One-shot SSH handshake (**`217.8 ms`** avg/call) | Pure-Rust **`SshMultiplexer`** (**`0.44 ms` warm**, **`495×`** faster) + `fast_index.rs` Bloom filter & `remote.primary` |
| **Quality & self-improvement** | Single-pass answer, no verification gate | `todo`+`note` ledger, `head:`/`verify:` gate, `fact_log` critic, `adversarial_probe`, UCB1 + MemRL + RSI (`--evolve`) |
| **Live dashboard RSS** | Python ANSI TUI (`60.7 MB`) | Pure-Rust 4-tab **`ferrum tui`** (**`6.32 MB` WS / `1.37 MB` private**, **`9.6×`** lighter) |

---

## Quick Start

### 1. One-Command Installer (Backend-Only or Full Suite)

Choose **`full`** (inference server + agent harness + TUI + `ferrum sh`) or **`backend`** (inference server only), pick host & **port** (with live availability check), and optionally generate an OS CSPRNG API key (`fk-<40 hex>`, saved with restricted permissions and passed via `--api-key-file` so secrets never leak onto process args or logs).

```powershell
# Windows (PowerShell interactive wizard)
.\install.ps1

# Windows (non-interactive CLI)
.\bin\ferrum.exe install --mode full --port 8080 --gen-api-key --yes
.\bin\ferrum.exe install --mode backend --port 8080 --yes
```

```bash
# Linux / macOS
./install.sh

# Single-binary zero-Python execution
ferrum install --mode full --port 8080 --gen-api-key --yes
```

### 2. Zero-HTTP In-Process Agent (No Server Needed)

```bash
# Loads the GGUF directly into memory and runs the autonomous harness loop in-process
ferrum agent -m /path/to/Qwen4-35B-A3B.gguf "Inspect failing unit tests and fix the root cause"
```

### 3. Server + Built-in `FERRUM · STUDIO` TUI + Web Studio + `lsh`

```bash
# Start Ferrum inference server (Windows: .\examples\start-ferrum-server.ps1 -ModelPath ...)
./examples/start-ferrum-server.sh /path/to/Qwen4-35B-A3B.gguf

# Or launch directly
ferrum serve -m /path/to/Qwen4-35B-A3B.gguf --backend auto --hybrid-auto -c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2

# Open built-in pure-Rust 4-tab, 8-panel Studio TUI (6.32 MB WS, --once for snapshot)
ferrum tui

# Open self-contained Web Studio in your browser (available when agent routes are enabled)
# http://127.0.0.1:8080/ui

# Standalone Local-LLM-optimized stateful shell
ferrum sh -c "ls && grep -n main rust_backend/src/main.rs | head -5"
```

<p align="center">
  <img src="assets/studio-preview.svg" alt="Ferrum Studio Pure-Rust 4-Tab 8-Panel TUI Dashboard Preview" width="880"/>
</p>

### 4. Build from Source & Optional Python Companion CLI

```bash
# Build pure-Rust single binary (empty [dependencies], zero warnings)
cargo build --release --manifest-path rust_backend/Cargo.toml

# Optional Python 3.10+ stdlib-only CLI & SVG Web GUI
python harness.py --doctor
python harness.py --chat
python harness.py --gui     # 4-tab SVG charts & live controls
python harness.py --tui     # 4-tab ANSI dashboard
```

### 5. Zero-Downtime OTA Updates from GitHub Releases

Every release ships prebuilt `ferrum-<version>-<target>[.exe]` binaries plus a `SHA256SUMS` file. `ferrum ota` installs them without dropping requests:

```bash
ferrum ota check -c ota.json                    # latest release vs installed binaries
ferrum ota apply -c ota.json                    # one-shot: download -> verify -> swap (backup + rollback)
ferrum ota daemon -c ota.json --port 8080       # gateway + backend supervisor, updates automatically
ferrum ota status -c ota.json                   # state file + live gateway counters
```

| Stage | What happens |
| :--- | :--- |
| **Detect** | Polls `/releases/latest` every `poll_interval_s` (drafts and prereleases are skipped). |
| **Verify** | The platform asset must match `SHA256SUMS` and its own `--version` must equal the tag. No asset for the platform: builds from source at the tag. |
| **Install** | Same-directory rename swap (works while the old binary is running), timestamped `.bak-*` copies, automatic rollback if the new binary fails to start. |
| **Drain** | Waits until no slot is generating, no agent task or background job is running, and the optional `idle_cmd` agrees. |
| **Swap** | The daemon's gateway owns the public port. While the backend restarts on its internal port, new requests are **held, never refused**, and flow on as soon as `/health` is green. |
| **Self-upgrade** | The daemon hands its listening socket to its successor, so even the gateway restarts without closing the port. |

Loopback control endpoints: `GET /ota/status`, `POST /ota/check`, `POST /ota/reinstall`, `POST /ota/handoff`. Sample configs (Windows daemon, Linux timer): [examples/ota](examples/ota).

---

## Internal Architecture

```mermaid
flowchart TB
    subgraph UX["Interfaces & Entrypoints"]
        CLI["ferrum agent / run / sh"]
        TUI["ferrum tui (6.32 MB) & Web Studio (/ui)"]
        PY["harness.py / harness_ui.py (Optional stdlib Python)"]
        HTTP["OpenAI HTTP/SSE & /v1/agent/run + /metrics"]
    end

    subgraph Harness["Autonomous Agent Harness (agent.rs)"]
        LEDGER["Ledger (todo + note) & ThinkRouter (Turn-0 Anchor)"]
        CTX["2-Stage Context Engine (72% Aligned Mask / 88% Compact)"]
        GATE["Quality Gate (head:/verify:) & fact_log Critic"]
        RL["Internal RL (UCB1 + MemRL Q) & RSI (--evolve)"]
        SUB["KV-Aware Subagents (delegate_subtasks + adversarial_probe)"]
    end

    subgraph Tools["Agent-Native Tool Suite (28+ Tools)"]
        LSH["llm_shell (lsh): 18 POSIX Built-ins + Spill Logs"]
        IDX["fast_index.rs / qh-fast (Trigram Bloom) & repo_map"]
        SSH["SshMultiplexer (0.44 ms Warm Pool + Auto-BG)"]
        WEB["2-Tier Web (MicroEngine + Lazy CDP + Tavily)"]
        EXT["MCP (HTTP+SSE / stdio) & A2A Client/Server"]
    end

    subgraph Engine["Hybrid Inference Engine (Arc&lt;ServerState&gt;)"]
        CACHE["BPE Prefix Token Cache + SlotRole (Main/Aux)"]
        KV["Unified Paged Q8_0 KV (-kvu) & Ring-Buffer SWA"]
        SAMP["On-GPU Top-K + ThinkingGuard + Stochastic MTP"]
        HYB["HybridEngine (Layer/Row/MoE Split + Shootout)"]
    end

    subgraph Backends["Zero-SDK Runtime GPU FFI + CPU"]
        CUDA["CUDA (nvcuda + nvrtc/nvcc, dp4a)"]
        ROCM["ROCm/HIP (amdhip64 + hiprtc, sudot4)"]
        VK["Vulkan 1.2/1.3 (In-Memory SPIR-V 1.3)"]
        CPU["AVX2+FMA CPU Threadpool (IQ4/K-quant + DeltaNet)"]
    end

    CLI --> LEDGER
    TUI --> HTTP
    PY --> HTTP
    HTTP --> CACHE
    LEDGER --> CTX --> GATE --> RL
    LEDGER --> SUB --> CACHE
    LEDGER --> Tools
    GATE -->|"In-Process (0 HTTP)"| CACHE
    CACHE --> KV --> SAMP --> HYB
    HYB --> CUDA
    HYB --> ROCM
    HYB --> VK
    HYB --> CPU
```

### Source Module Map

| Layer | File | Lines | Responsibility |
| :--- | :--- | ---: | :--- |
| **Inference Core** | `rust_backend/src/main.rs` | 506 | CLI router (`serve`, `agent`, `tui`, `sh`, `bench`, `install`, `uninstall`, `run`) |
| | `rust_backend/src/server.rs` | 1,863 | Multi-threaded HTTP/1.1 + SSE server, BPE prefix cache, `/v1/agent/*`, `/ui`, `ferrum:*` `/metrics` |
| | `rust_backend/src/model.rs` | 4,353 | Multi-shard GGUF graph loader, priority tiering, `qwen4exp`/`muse-glimmer`/`qwen3`/`llama` forward & DFlash2 tree step |
| | `rust_backend/src/gguf.rs` | 587 | GGUF v2/v3 parser & mmap multi-shard loader |
| | `rust_backend/src/kv_cache.rs` | 803 | Per-layer `KvPool`, `SlotRole` isolation, Ring-Buffer SWA, Q8_0/F16 KV & recurrent checkpoints |
| | `rust_backend/src/quant.rs` | 1,058 | Dequantization & dot products for 11 GGUF quant types |
| | `rust_backend/src/sampler.rs` | 883 | `O(V)` / on-GPU Top-K, stochastic DFlash2 & Dirac residual tree verify, sampler-level `ThinkingGuard` |
| | `rust_backend/src/tokenizer.rs` | 594 | Exact Qwen4 `tiktoken` BPE, SentencePiece, UTF-16 surrogates, special-token boundaries |
| | `rust_backend/src/chat.rs` | 1,530 | Single-block Qwen4 XML & Muse Glimmer ATEM chat templates + real-time SSE splitter |
| **GPU & Hybrid** | `rust_backend/src/gpu_stream.rs` | 13,635 | Shared single/dual-GPU (`TP=2`/`PP=2`) stream engine for `qwen4exp` & `muse-glimmer` (CUDA `dp4a`/LDS `Q4_K`, fused `qkvg` & `split-K` GQA, ROCm `sudot4`, zero-DMA `vec4` BF16 `TP=2` AR, GPU DFlash2 tree speculative decode & 1-launch KV compact, QSA, SWA ring KV, MTP & N-gram) |
| | `rust_backend/src/backend_cuda.rs` | 1,813 | Dynamic `nvcuda` + `nvrtc`/`nvcc` JIT driver (Windows/Linux/WSL2, zero-copy mapped overflow) |
| | `rust_backend/src/backend_rocm.rs` | 1,396 | Dynamic `amdhip64` + `hiprtc` wave-per-row GEMV JIT with `.hsaco` disk cache |
| | `rust_backend/src/backend_vulkan.rs` | 1,025 | Dynamic Vulkan 1.2/1.3 compute backend (zero `glslc`/`shaderc`) |
| | `rust_backend/src/spirv.rs` | 860 | Runtime in-memory SPIR-V 1.3 bytecode emitter for all 11 quant types |
| | `rust_backend/src/backend_cpu.rs` | 491 | AVX2+FMA CPU threadpool (`IQ4_NL`/`IQ4_XS` 32-way LUT, K-quants, DeltaNet) |
| | `rust_backend/src/hybrid.rs` | 508 | Simultaneous GPU+CPU row/MoE split & automatic ROCm-vs-Vulkan `IQ4_XS` shootout |
| **Agent Harness** | `rust_backend/src/agent.rs` | 8,588 | Full loop: ledger, `ThinkRouter`, masking/compaction, auto-BG wakeup, gate, critic, RL/RSI, MCP/A2A |
| | `rust_backend/src/agent_tools.rs` | 1,636 | Sandboxed FS, SSH, SSRF-guarded HTTP, archives, data query, BM25 memory, Keep-Alive client |
| | `rust_backend/src/llm_shell.rs` | 2,167 | Stateful cross-platform `lsh` (`ferrum sh`), 18 zero-spawn POSIX built-ins, condenser, spill logs |
| | `rust_backend/src/fast_index.rs` | 630 | In-memory + disk-cached 2048-bit trigram Bloom filter, literal grep, `repo_map`, `symbol_impact` |
| | `rust_backend/src/ssh_mux.rs` | 1,254 | Persistent framed SSH multiplexer pool (`0.44 ms` warm RTT, auto-BG, EOF recovery) |
| | `rust_backend/src/tui.rs` | 3,248 | Full 4-tab, 8-panel `FERRUM · STUDIO` ANSI dashboard (CJK width, log tail, `6.32 MB` WS) |
| | `rust_backend/src/installer.rs` | 815 | Interactive & CLI installer/uninstaller (`full` vs `backend`, port check, CSPRNG API keys) |
| | `rust_backend/src/ota.rs` | 2,890 | Release-based OTA: GitHub release polling, `SHA256SUMS` + `--version` verification, rename-swap with rollback, request-holding gateway, socket-handoff self-upgrade |
| | `rust_backend/src/os.rs` | 1,589 | Headless flags, mmap, CSPRNG, UTF-8 console VT, zero-subprocess Windows PDH & Unix `/proc` telemetry |
| **Companions** | `harness.py` / `harness_ui.py` | 12.2K / 4.6K | Optional Python 3.10+ stdlib-only harness, 4-tab SVG Web GUI & ANSI TUI |
| | `native/qh_fast.c` / `.rs` | 1.1K / 0.8K | On-demand zero-dependency trigram Bloom filter + symbol table accelerator |

### Supported Architectures & Quantization

- **Model Architectures**: `qwen4exp` (**Qwen4-35B-A3B**: 4-stream Hyper-Connections, Engram PLE, Gated DeltaNet, QSA Lightning Indexer, top-K MoE, `blk.40` MTP), `qwen3` / `qwen3moe`, `qwen2` / `qwen2moe`, `muse-glimmer` (**Muse-Glimmer-1.0 / 1.5-30B**: Ring-Buffer SWA, NORM RoPE + NoPE, QK-Norm, ATEM channels), `llama` / `mistral`.
- **11 Quantization Formats**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

---

## Agent Loop & Built-in Tools

```text
  Plan (todo + note) ──▶ Explore (real reads/grep) ──▶ Execute (atomic edit / lsh / auto-BG)
          ▲                                                       │
          │            ┌── Quality Gate (head: + verify:) ◀──────┘
          │            ▼         + running-BG & no-exec-tool guards
          └── Revise ──┴── Adversarial Probe (auto) & fact_log Critic
                                    │
                                    ▼
                        Conclude + RL (UCB1 / MemRL) + RSI + SFT/DPO/GRPO Capture
```

| Category | Tools |
| :--- | :--- |
| **Ledger & Memory** | `todo`, `note`, `memory_append`, `memory_search` (Okapi BM25 + recency + $Q$-utility) |
| **Code & Filesystem** | `list_dir`, `find_files`, `read_file`, `grep`, `write_file`, `edit_file`, `multi_edit`, `fs_manage`, `repo_map`, `symbol_impact`, `git`, `git_commit` |
| **Shell & Async Jobs** | `llm_shell` (`lsh` / `ferrum sh`), `run_command` (auto-bg on soft timeout), `bg_process` (`start`/`status`/`logs`/`wait`/`wait_any`/`stop`/`list`, local & remote), `system_info`, `ask_user` |
| **Data, Network & Archives** | `data_query` (JSON/JSONL/CSV), `http_request` (SSRF-guarded), `archive_tool` (Zip/Tar-Slip guarded) |
| **Web (0 MB idle)** | `web_search` (Tavily / DDG / GitHub / SO / HN / Wiki), `web_browse` (`MicroEngine` + lazy CDP) |
| **Subagents & Federation** | `delegate_subtasks` (slot/KV-aware parallel read/probe), `a2a_send`, `a2a_get`, `a2a_card`, `mcp__<server>__<tool>` |
| **Remote SSH (when configured)** | `remote_exec`, `remote_read`, `remote_grep`, `remote_write`, `remote_edit` (`remote.primary` supported) |

---

## Configuration

Lookup order: `--config <path>` → `./ferrum-harness.json` (fallback `qwen-harness.json`) → `~/.ferrum-harness/config.json` → `<dir>/ferrum-harness.json` → built-in defaults.

See [config.example.json](config.example.json), [examples/config.full.json](examples/config.full.json), [AGENTS.example.md](AGENTS.example.md), and [MEMORY.example.md](MEMORY.example.md).

| Option | Default | Description |
| :--- | :--- | :--- |
| `api_base` | `http://127.0.0.1:8080/v1` | Ferrum / OpenAI-compatible base URL (`FERRUM_API_BASE` or `QWEN_API`) |
| `api_key_env` / `api_key_file` | `FERRUM_API_KEY` | Optional Bearer key (also checks `QWEN_API_KEY`, `OPENAI_API_KEY`) |
| `backend.provider` | `"ferrum"` | `"ferrum"` · `"openai-compat"` · `"custom"` (`backend.module_path`) |
| `backend.ferrum_backend` | `"auto"` | `"auto"` · `"cuda"` · `"rocm"` · `"vulkan"` · `"cpu"` |
| `think` | `"auto"` | `"auto"` · `"off"` · `"low"` · `"med"` · `"high"` · `"xhigh"` (KV-safe routing) |
| `default_shell` | `"auto"` | Resolves to stateful **`lsh`** (`llm_shell` / `ferrum sh`) |
| `quality.mode` | `"strict"` | `"strict"` · `"standard"` · `"fast"` |
| `context.n_ctx` | `0` | `0` = auto-detect from `/props` (fallback `65536`) |
| `context.mask_at_tokens` / `compact_at_tokens` | `0` / `0` | `0` = auto `72%` / `88%` of usable prompt budget |
| `subagents.adversarial_probe` | `"auto"` | Auto-runs read/probe refutation subagent before `critic_review` |
| `remote.primary` | `false` | Prunes local FS/shell tools and redirects tool hallucinations to SSH remote |
| `web.tavily_api_key_env` | `"TAVILY_API_KEY"` | Enables native Tavily Search/Extract (falls back to zero-key search when unset) |

<details>
<summary><b>Advanced: Dataset Export (SFT/DPO/GRPO), Benchmark Reports, MCP/A2A & Embedding API</b></summary>

### Cross-Model Benchmarks & Fine-Tuning Dataset Export

```bash
# Rebuild and print cross-model leaderboard (pass%, 1st-try tool%, tg p50/p95, ctx scaling, tok/W)
ferrum agent --report
python harness.py --report --output-format json

# Export secret-redacted, unmasked SFT / ShareGPT / DPO / GRPO datasets
ferrum agent --export-dataset ./export --dataset-format all --min-reward 0.35
python harness.py --export-dataset ./export --only-gold --strip-reasoning
```

### MCP & A2A Server

```bash
# Test bundled zero-dependency stdio MCP echo server
python harness.py --config examples/config.full.json --doctor

# Start optional A2A JSON-RPC server
export A2A_SERVER_TOKEN="change-me"
python harness.py --a2a-server 8787
```

### Python Embedding API

```python
import harness

extra_tools = {
    "ping_bridge": {
        "schema": harness._tool("ping_bridge", "Send a heartbeat.", {"id": {"type": "integer"}}, ["id"]),
        "fn": lambda id: f"pong {id}",
        "mutating": False,
    }
}

answer, summary = harness.run_agent(
    "Fix the failing test",
    cfg=harness.load_config("ferrum-harness.json"),
    extra_tools=extra_tools,
    remote_write_guard=lambda p: "/my-agent-" in p,
)
```

</details>

---

## Testing

```bash
# Pure-Rust unit, GPU, HTTP, agent, SSH mux, async BG, TUI & installer suite (40 tests, 0 warnings)
cargo test --release --manifest-path rust_backend/Cargo.toml

# Python stdlib-only suite (60 tests: E2E mock server, MCP, A2A, browser, TUI/GUI, leak & dep audits)
python -m unittest discover -s tests -v
```

## References

- Yao et al. (2023), *ReAct: Synergizing Reasoning and Acting in Language Models*
- Shinn et al. (2023), *Reflexion* ([arXiv:2303.11366](https://arxiv.org/abs/2303.11366))
- Leviathan et al. (2023), *Fast Inference from Transformers via Speculative Decoding*
- Yang et al. (2024), *SWE-agent* (Agent-Computer Interfaces)
- JetBrains Research / TUM (2025), *The Complexity Trap* ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433))
- Anthropic (2024–2025), *Building Effective Agents*, *Effective Context Engineering*

## License

Released under the [MIT License](LICENSE).
