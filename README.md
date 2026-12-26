# qwen-llama-harness

[한국어 가이드 (README.ko.md)](README.ko.md)

An ultra-lightweight, **zero-dependency** (Python standard library only + zero-crate Rust `std`) agent harness and inference engine for running **Qwen3 / Qwen3.5 / Qwen4** and **Meta Muse Glimmer (`Muse-Glimmer-1.0` / `Muse-Glimmer-1.5-30B`)** (plus other OpenAI-compatible reasoning models) on **llama.cpp** or **`ferrum`** as a real coding and research agent.

## Features

- **Zero external dependencies**: single-file core (`harness.py`, Python 3.10+ stdlib only) + zero-crate pure-Rust `ferrum` single binary (~`2 MB`, `std` only), tens of MB RAM.
- **Unified backend + harness fusion & installer (`v3.18.0` / `ferrum 0.6.0`)**:
  - **Single-binary zero-Python execution**: `ferrum agent -m <model.gguf> "<task>"` runs the full agent loop directly in-process via `Arc<ServerState>` with zero HTTP/TCP serialization overhead. `ferrum serve` also exposes `/v1/agent/run`, `/v1/agent/status`, and the self-contained `/ui` web studio (disabled cleanly with `--no-agent` in backend-only installs).
  - **Pure-Rust parity**: adds contextual UCB1 tactic bandit (`rl_policy.json`), MemRL $Q$-value episodic bank (`episodic_memory.json`), online RSI rule evolution (`evolved_rules.json` + `--evolve`), read/probe `adversarial_probe` subagent, `--export-dataset` (`openai-sft`/`sharegpt`/`dpo`/`grpo`), `--report`, and built-in pure-Rust terminal dashboard (`ferrum tui` / `ferrum dash` / `--once`).
  - **Backend-harness co-optimizations**: `server.rs` system+tools BPE prefix token cache (special-token-boundary exact), `SlotRole` (`main` vs `aux`) multi-slot affinity protecting `slot 0`'s hot KV cache, localhost HTTP/1.1 Keep-Alive connection reuse, and `ferrum_telemetry` piggybacking driving recurrent DeltaNet checkpoint-aligned observation masking (`observe_mask_aligned`).
  - **Interactive & CLI cross-platform installer (`install.ps1` / `install.sh` / `ferrum install` / `ferrum uninstall`)**: lets users choose **`full` (backend + harness + TUI + `lsh`)** vs **`backend` (inference server only)**, pick bind host and **port** (with live port-availability check & next-free suggestion), and configure **OS CSPRNG API keys** (`fk-<40 hex>` via Windows `BCryptGenRandom` / Unix `/dev/urandom`, saved to `api-key.txt` with restricted permissions and loaded via `--api-key-file` so secrets never leak onto process command lines or logs).
- **Auto-discovery for llama.cpp**: probes `/health`, `/v1/models`, and `/props` to auto-detect the active model ID and `n_ctx` (works with 16K / 32K / 65K / 131K+ windows out of the box).
- **Token-calibrated 2-stage hybrid context management**:
  - Auto-calibrates `chars/token` from real `usage.prompt_tokens` (clamped `1.8–5.0`, seed `3.0`).
  - **Stage 1 — Hysteresis batch observation masking** (*The Complexity Trap*, [arXiv:2508.21433](https://arxiv.org/abs/2508.21433) + *TokenPilot* cache stability): triggers at ~72% of usable prompt budget (`n_ctx - max_tokens`), keeps recent `8` tool results intact, and masks older verbose observations only once `6+` accumulate so llama.cpp KV prefix cache stays hot. Preserves first line and `exit=`/`[stderr]`/`error` lines.
  - **Stage 2 — Sparse LLM summarization**: triggers only at ~88% of usable prompt budget, preserves `assistant(tool_calls)`/`tool` pairs and the structured ledger, tags compacted summaries as untrusted historical data, tracks token usage, and falls back to extractive text if empty/unavailable.
- **Unmasked-window read deduplication**: skips duplicate `read_file` / `remote_read` calls when the identical SHA-1 output is still unmasked in context; automatically re-reads after masking, compaction, or file edits.
- **Quality gate & Evaluator-Optimizer critic loop**:
  - Structured ledger via `todo` (`set`/`add`/`done`/`done_all`) and `note` (`plan`/`hypothesis`/`evidence`/`verify`/`reflect`/`decision`) with a 1-line live status badge.
  - Modes: `strict` (default: plan + evidence + post-mutation verify + post-verify reflect + all todos done + critic loop), `standard` (plan + verify + todos), or `fast` (skip gate & critic).
  - Separate `critic_review` cross-checks the draft against both the ledger and a harness-recorded deterministic `fact_log` (commands, exit codes, `stderr` presence, MCP/A2A outputs) with repetition-loop truncation.
- **SWE-agent style editing & safety**:
  - `.py` syntax validation (`compile()`) on `edit_file` and `remote_edit`, plus `difflib` closest-line-window hints and duplicate line numbers on mismatch.
  - All commands, shells, git subcommands/flags, pipelines, redirections, and command substitutions are allowed by default (`allow_all_commands: true`, `v3.8.1`). Set `"allow_all_commands": false` to enable the opt-in command/git whitelist and `BLOCKED_RE` guardrails. Multi-element `argv` lists run directly (preserving spaces, `|`, and regex metacharacters verbatim without shell mangling), while single-element strings run through the configured shell.
  - `stdout` / `[stderr]` separation for accurate verification evidence.
  - Supports `git -C <allowed_path>`, `--no-pager`, and read-only subcommands (`merge-base`, `cat-file`, `diff-tree`, `ls-remote`, `rev-list`, `blame`, `grep`, `ls-tree`, `show-ref`).
  - Secret redaction across logs, live stream, status JSON, and checkpoints.
  - Headless child execution on Windows (`CREATE_NO_WINDOW` / `SW_HIDE`).
- **Dynamic minimal tool exposure**: remote SSH and A2A tools are only included in the tool schema when configured, saving prompt tokens on smaller models.
- **MCP & A2A ready**:
  - MCP client supporting Streamable HTTP (+SSE) and stdio (with read timeouts, `isError` handling, and clean shutdown).
  - A2A client (`a2a_send`, `a2a_get`, `a2a_card`) and optional A2A JSON-RPC server (`--a2a-server <port>`, `ThreadingHTTPServer`, constant-time Bearer auth, per-task checkpoint isolation).
- **Tiered step budgets + progress-gated auto-resume (v3.3.0)**: tasks are classified `scan` (32) / `standard` (64) / `verify`·`fix` (96) steps (`--tier` or `steps.tier` overrides). At budget exhaustion the harness extends by another segment up to `steps.auto_resume_rounds` (default 3) **only if the segment made real progress** (todo completed, new evidence/verify note, or file mutation); no-progress segments stop instead of burning tokens. Legacy `max_steps: 48` configs are treated as unset (set `steps.hard_cap` if you truly want a hard 48); any other explicit `max_steps` is a hard cap with no auto-resume extension unless `steps.allow_resume_over_cap` is set.
- **Evidence-forced final answers (v3.3.0)**: in `strict`/`standard` modes the quality gate rejects final answers without `head: <SHA|n/a>` and `verify: <command> => <result>` fields, and rejects blocking/non-blocking findings that carry neither a repro probe nor an exact `file:line` location (`quality.evidence_fields` toggles this).
- **Adversarial PR review mode & stratified fact log (v3.4.0)**: review/audit prompts (or `--adversarial` / `quality.adversarial_review`) activate a 5-vector differential audit protocol requiring falsifiable `note(kind='hypothesis')` entries in `strict` mode, negative-search positive controls (`-E`/`-F` + `exit=0` control grep), and reproducer-fidelity checks. `fact_log` now retains up to 240 entries with `(xN)` coalescing and feeds a stratified head/anchor/tail view to `critic_review`. Scratch probe writes no longer trigger false `head: n/a` rejections (`last_repo_mutation_step`), and zero/all-resolved tallies pass cleanly.
- **Internal RL & Recursive Self-Improvement (v3.4.0)**:
  - **Internal RL** (zero extra LLM calls, pure stdlib): dense bounded trajectory reward (`compute_episode_reward`), Contextual UCB1 reasoning-tactic bandit (`rl_policy.json`), and *MemRL*-style two-phase $Q$-value episodic case bank (`episodic_memory.json`) with TD write-back.
  - **Recursive Self-Improvement**: online Darwinian rule evolution (`evolved_rules.json`) distills safety-validated heuristics from real tool/gate/critic friction, updates rule fitness from episode rewards, culls low-fitness rules, and archives lineage in `rule_archive.jsonl`. Run `--evolve` (or `/evolve` in `--chat`, or set `learning.auto_llm_evolve: true`) for LLM-driven meta-optimization.
- **Tool-calling resilience (v3.4.0)**: rescues Qwen XML `<tool_call><function=...>` blocks, flat JSON calls, and trailing reasoning-content leakage; normalizes common argument aliases & plain string commands; resets `parse_retries` on valid calls; preserves `done` items on `todo(action='set')` and accepts batch `indices`; expands safe read-only `git` (`--git-dir`, safe display `-c`, `for-each-ref`, `range-diff`, `describe`, `shortlog`, `cherry`, `name-rev`, read-only `remote -v`/`show`); adds actionable ACI & `git grep` bare-repo/BRE recovery hints, read-only command dedup, 3-error `[Reasoning Pivot]`, and per-task checkpoint mirrors (`checkpoints/ckpt-<id>.json`).
- **Autonomous KV-aware subagents (v3.4.0)**:
  - `delegate_subtasks` spawns up to 4 read/probe-only subagents (`read_file`/`grep`/`git` read-only/`python -c` inline probes; writes and recursive delegation blocked). Auto-detects `llama-server` `/props` `total_slots` and checks parent KV headroom (`kv_headroom_ratio`, default `0.60`): runs **parallel** via `ThreadPoolExecutor` when `total_slots >= 2` and headroom permits, or **sequential** with isolated context on `-np 1` / high KV usage.
  - **Tool-equipped Adversarial Probe Subagent** (`subagents.adversarial_probe: "auto"`): automatically runs before `critic_review` on adversarial review tasks to actively refute high-risk claims or `0-match` searches using real read/probe tools.
- **Codebase indexing & Long-Term Memory 2.0 (v3.4.0)**:
  - `repo_map` (pure stdlib `ast` for Python + regex scanner for Rust/TS/JS/Go/C/C++/Java/Kotlin/Lean, cached by commit SHA or mtime in `repo_index.json`) and `symbol_impact` (classifies `[Definitions]`, `[Related Tests]`, and `[Callers & References]` across local, remote, and bare git repos, or auto-extracts changed symbols from `git diff base_rev..rev`).
  - Long-Term Memory 2.0: hybrid Okapi BM25 + tag + recency + $Q$-utility recall (`memory_index.json`), deduplicated/redacted `memory_append` (strips repeated dates & merges near-duplicates), unified `memory_search` across `MEMORY.md` / episodic cases / evolved rules, automatic high-reward lesson recycling, and consolidation/archiving inside `--evolve` (`/evolve`).
- **Native search acceleration & persistent SSH multiplexing (v3.5.0)**:
  - Dual-source zero-dependency native helper `qh-fast` (`native/qh_fast.c` in portable C11 + `native/qh_fast.rs` in zero-crate Rust 2021 `std`): builds on demand (Linux, macOS, Windows MinGW/MSVC-adjacent via `gcc`/`cc`/`clang` or `rustc`) into `<state_dir>/bin/` (or `~/.cache/qwen-harness/` remotely) with a 256-byte ASCII-lowercased trigram Bloom filter + compact symbol table for `query`, `candidates`, `symbols`, and `impact`.
  - Fast search router (`search.native_helper`, `search.prefer_rg`, `search.git_threads`): routes `qh-fast` → `rg --max-filesize 2M` (optionally pre-filtered by trigram `candidates`) / `fd`·`fdfind` → `git grep --threads=8` (bare git repos & revisions) → pure Python fallback.
  - Cross-platform persistent byte-length-prefixed `SshMultiplexer` (`remote.multiplex`, `remote.mux_pool_size`, `remote.mux_idle_s`, `remote.native_helper`): eliminates per-call SSH handshake overhead on Windows (where OpenSSH `ControlMaster` does not multiplex), Linux, and macOS. Runs `read`/`write`/`edit` in-process with zero child spawns, handles `symbols`/`impact` (including `base_rev..rev` diff extraction) in a single RTT, isolates child `stdin`, retries idempotent ops once on EOF, and falls back to one-shot SSH if spawning fails.
  - `--doctor` now reports detected local search tools (`native`, `rg`, `fd`, `ctags`) and live SSH mux cold/warm RTT + remote native helper status.
- **Agent-native dual-tier headless web browser (v3.6.0)**:
  - **Zero idle cost (`0 MB`, `0` child processes when unused)**: lazily initialized only on first `web_search` or `web_browse` call.
  - **Tier 1 (`MicroEngine`, default, 100% Python stdlib)**: bounded HTTP/HTTPS client (`cookiejar`, gzip/deflate bomb guard, charset detection) + semantic Markdown & numbered interactive DOM distiller (`[1]..[N]` refs for links/inputs/buttons/forms, `#`–`####` `Outline` offsets, fenced `<pre><code>`, pipe tables, reader-mode chrome suppression, JSON & RSS/Atom XML handlers).
  - **Tier 2 (`_LazyCdpEngine`, on-demand headless JS renderer)**: pure-stdlib RFC 6455 WebSocket + Chrome DevTools Protocol driving system Edge/Chrome/Chromium (`--headless=new`, images disabled, 128 MB V8 heap cap, `file://` blocked, Windows `SW_HIDE`). Activates only when `js=true`, clicking JS-only elements, or `auto` detects an unrendered SPA shell; tags live DOM elements with `data-qh-ref` so `click`/`fill` stay aligned, sends `Browser.close` before cleanup, deletes temp profiles, and **auto-reaps back to `0 MB`** after `web.cdp_idle_s` (default `45s`).
  - **Minimal 2-tool ACI**: `web_search` (uses **Tavily** `POST /search` with `depth`/`topic`/`time_range`/`include_domains`/`exclude_domains` when `TAVILY_API_KEY` is configured, else zero-key DDG Lite + Wikipedia/GitHub/HN/StackOverflow fallback, plus optional custom `web.search_url`) and `web_browse` (`open`/`extract`/`next`/`prev`/`find`/`links`/`click`/`fill`/`submit`/`back`/`status`/`close`, including `Tavily /extract` Markdown extraction with automatic `basic`→`advanced` retry and HTTP `403`/`429` fallback when Tavily is configured). Search results become `[1]..[N]` refs for immediate `web_browse(action='open'|'extract', ref=1)`. Read-only subagents get web search/read/extract with `action='submit'` blocked.
  - **Security guardrails**: SSRF IP/DNS check blocking private, loopback, link-local metadata (`169.254.0.0/16`), and CGNAT (`100.64.0.0/10`) across every redirect hop and CDP navigation; `tvly-*` API-key redaction across logs/status/checkpoints; untrusted-web-content boundary header on every response. (Heuristic anti-bot/CAPTCHA blocking removed in `v3.6.1`; pages return their real HTTP status and distilled content.)
- **Tool-call truncation resilience (`v3.10.0`)**: when the server returns HTTP 400/500 because a token-cap-truncated tool call failed to parse, the harness retries (default 2, `quality.tool_parse_retries`) with a short-arguments instruction instead of aborting; oversized inline commands (`quality.max_inline_command_chars`, default 6000) are blocked with write-to-file guidance.
- **KV-safe adaptive `think` routing (`v3.11.0`)**:
  - Defaults to `"think": "auto"` with zero router LLM calls (`< 0.05 ms` CPU). Explicit standalone pins (`--think off|low|med|high|xhigh`, `/think` in `--chat`, config, TUI/GUI) stay strictly pinned. Upper-agent directives in the first 16 lines (including inline headers) support pins (`think=high`), ranges (`think=low..high`, `think_floor`/`think_ceiling`), and `think_budget`.
  - **Two-layer KV prefix protection**: reads `/props` `chat_template_caps` to avoid unsupported Jinja effort levels (e.g. `medium` on Qwen4). Anchors native wire `reasoning_effort` above `think_policy.kv_switch_max_tokens` (default `1800`) to prevent 100% KV prefix cache invalidation, and applies transient non-persisted `[Cognitive Pace: ...]` hints only on the outgoing copy of the final message while keeping escalation (`high`/`xhigh`) on failures, quality-gate/critic rejections, adversarial reviews, and final synthesis.
  - Logs decisions to `<state_dir>/think-policy.jsonl` and adapts routine levels conservatively via `<state_dir>/think-stats.json` (requires `n >= 8`, reward gain, and no completion-rate drop).
- **Fine-tuning dataset collector & exporter (`v3.11.0`)**:
  - Automatically records secret-redacted, **unmasked** multi-turn tool trajectories (`trajectories_sft.jsonl` with `reasoning_content`, `quality_tier` `gold`/`silver`/`rejected`, `skill_tags`), self-correction preference pairs (`preference_dpo.jsonl` from tool parse/error/gate/critic recoveries), and deduplicated verifiable prompts (`grpo_prompts.jsonl`) into `<metrics_dir>/finetune` (`finetune.*` config).
  - Run `python harness.py --export-dataset ./export [--dataset-format all|openai-sft|sharegpt|dpo|grpo] [--min-reward 0.35] [--only-gold] [--strip-reasoning]` to emit Unsloth/TRL OpenAI JSONL, LLaMA-Factory ShareGPT JSONL + `dataset_info.json`, DPO, and GRPO files (also available in GUI `Analytics` / TUI `[3] Statistics`).
- **Pluggable inference backend interface (`v3.11.0`)**:
  - Decouples the agent loop from `llama.cpp` via `InferenceBackend` + normalized `BackendCapabilities` (`backend.provider`: `"llama.cpp"`, `"ferrum"`, `"openai-compat"`, or `"custom"` loading `backend.module_path`, plus `register_backend()`).
- **`ferrum` — zero-crate pure-Rust hybrid CUDA/ROCm/Vulkan/CPU backend (`v3.12.0`..`v3.17.0`, `ferrum 0.5.0`)**:
  - Lives in `rust_backend/` with **empty `[dependencies]`** (`std` only, ~`1.9 MB` stripped release binary) and implements a `llama.cpp`-compatible CLI & HTTP/SSE server (`/health`, `/v1/models`, `/props`, `/slots`, `/metrics`, `/tokenize`, `/detokenize`, `/v1/completions`, `/v1/chat/completions`).
  - **Dynamic NVIDIA CUDA (`nvcuda.dll`/`libcuda.so.1` + `nvrtc`/`nvcc`, `ferrum 0.5.0`)**: zero compile-time CUDA Toolkit dependency — discovers NVIDIA GPUs via the CUDA Driver API (Windows, Linux, and WSL2 `/usr/lib/wsl/lib/libcuda.so.1`), locates `nvrtc` + sibling `nvrtc-builtins` across system CUDA (including CUDA 13+ `bin\x64`), Conda, and Python `site-packages/nvidia/cuda_nvrtc` wheels (with headless `nvcc --ptx` fallback), JIT-compiles freestanding headerless CUDA C++ kernels for the detected `sm_XX` compute capability (with automatic forward-compatible PTX step-down and `.cubin`/`.ptx` disk caching), and runs **both** all 11 quantized GEMV formats (`cu_u32x2`/`cu_f32x4` vectorized loads + `__shared__` LUT) **and** the full 60-kernel 100% GPU-resident single-stream `qwen4exp` engine using inline PTX hardware **`dp4a.s32.s32` / `dp4a.u32.s32`**, thread-safe `cuCtxSetCurrent` primary context binding, and `CU_MEMHOSTALLOC_DEVICEMAP` zero-copy overflow tiering.
  - **Dynamic ROCm/HIP (`amdhip64` + `hiprtc`)**: headerless freestanding HIP C++ wave-per-row shuffle-only quantized GEMV kernels (`4` rows/`128`-thread block, zero `__syncthreads()`, `#pragma unroll`, `hipHostMallocMapped` zero-copy staging by default with `FERRUM_ROCM_MAPPED=0` VRAM DMA fallback, `max_y = 262144`) compiled for the exact detected `gfx*` architecture with `.hsaco` disk caching — no compile-time ROCm SDK required.
  - **Pure-Rust Vulkan 1.2/1.3 (`vulkan-1.dll`/`libvulkan.so.1`)**: runtime **in-memory SPIR-V 1.3 bytecode emitter** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) with sub-block parallel reductions (`4`/`16` threads per block/superblock, `max_y = 262144`) and zero `glslc`/`shaderc` dependency.
  - **True simultaneous GPU + CPU co-execution & smart backend shootout**: persistent AVX2+FMA CPU threadpool (vectorized `IQ4_NL`/`IQ4_XS` 32-way `_mm256_shuffle_epi8` LUT, `Q4_K`/`Q5_K`/`Q6_K`, and Gated DeltaNet) runs concurrently with async GPU streams/fences for dense row-split (`--hybrid-auto` / `--cpu-gpu-split F`) and MoE expert-split (`--n-cpu-moe N`, `--vram-reserve-mb N`, `-ot PATTERN=CPU|GPU`). When `--backend auto` finds both ROCm and Vulkan, it runs a quick `IQ4_XS` shootout and picks the faster backend.
  - **Exact `qwen4exp` architecture parity & MTP (`v3.13.0`)**: supports `llama`/`mistral`, `qwen2`/`qwen2moe`, `qwen3`/`qwen3moe`, and exact `Qwen4-35B-A3B` (`qwen4exp`: 4-stream Hyper-Connections with `down_inject`/`output_hc`, Engram PLE XOR n-gram hash + dilated depthwise causal conv on CPU mmap, Gated DeltaNet via `attn_qkv_gate`/`ssm_beta_alpha`, IMRoPE + sigmoid-gated GQA, per-layer `KvPool` skipping KV on recurrent layers for ~75% KV RAM savings, top-K MoE + shared expert, and `blk.40.nextn` MTP drafting), multi-shard GGUF v2/v3, multi-slot `-np`/`-kvu` LCP prefix reuse, lossless N-gram fallback drafting, and **sampler-level `reasoning_budget`** (advertises `supports_per_request_thinking_budget: true` and `kv_prefix_mutates_on_effort_change: false` in `/props` so effort changes never break the KV prefix cache).
  - **Single-stream ROCm/HIP `qwen4exp` engine (`ferrum 0.3.0`, `v3.14.0`)**: `rust_backend/src/rocm_qwen4.rs` keeps all 40 trunk layers + `blk.40` MTP on one uninterrupted HIP stream using hardware `sudot4` (`__builtin_amdgcn_sudot4`) on RDNA3/4 (`gfx11*`/`gfx12*`) with portable `dp4a` fallback, on-GPU `Q8_1` activation quantization, priority-tiered VRAM placement with zero-copy `HIP_HOST_MALLOC_MAPPED` PCIe 5.0 overflow for MoE experts, non-overlapping GPU scratch arenas, CSR unique-expert batched MoE (`B_TILE=8`, `FERRUM_MOE_GZ`), fused `HC-Q8_1` Hyper-Connections, register-resident VGPR Gated DeltaNet, GPU `Q8_0`/`F16` KV cache + split-K online-softmax Flash-Decoding, KV-only MTP prefill/refresh + zero-sync 2-draft GPU chaining & batched `B=3` trunk verification with GPU snapshot rollback (`snap_bufs[2]`), and zero-stall mapped `N-1` recurrent prefix checkpointing. On `Qwen4-35B-A3B-UD-IQ4_XS` (`AMD Radeon RX 9070 XT 16 GB gfx1201, ROCm 7.2, PCIe 5.0 x16`), `ferrum 0.3.0` beats `llama.cpp` (`llama-server` Vulkan, `-c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2`) back-to-back across short/long cold & warm workloads:
    | Workload (`temp=0`, thinking off) | Metric | `llama.exe` (Vulkan, `65K`) | `ferrum 0.3.0` (ROCm, `16K`) | `ferrum 0.3.0` (ROCm, `65K`) |
    | --- | --- | ---: | ---: | ---: |
    | Short cold (`24–34 tok`, `gen=64`) | wall / `pp` / `tg` | `1.492s` / `82.6 t/s` (`411.5ms`) / `59.4 t/s` | `1.431s` / `135.8 t/s` (`176.7ms`) / `54.9 t/s` | `1.433s` / `135.0 t/s` (`177.8ms`) / `55.1 t/s` |
    | Short warm (prefix hit) | wall / `pp` / `tg` | `0.971s` / `59.0ms` (`cache_n=30`) / `71.9 t/s` | `0.888s` / `21.2ms` (`cache_n=23`) / `77.8 t/s` | `0.929s` / `22.1ms` (`cache_n=23`) / `74.1 t/s` |
    | Long cold (`249–252 tok`, `gen=128`) | wall / `pp` / `tg` | `3.588s` / `171.7 t/s` (`1450.4ms`) / `59.7 t/s` | `3.333s` / `189.0 t/s` (`1333.3ms`) / `66.0 t/s` | `3.412s` / `184.6 t/s` (`1365.0ms`) / `64.1 t/s` |
    | Long warm (prefix hit) | wall / `pp` / `tg` | `1.897s` / `56.1ms` (`cache_n=245`) / `69.1 t/s` | `1.808s` / `26.2ms` (`cache_n=251`) / `73.6 t/s` | `1.886s` / `27.0ms` (`cache_n=251`) / `70.6 t/s` |
    Model load drops from `36.2s` (`ferrum 0.2.0`) to `12.2s` (`16K`) / `13.1s` (`65K`). In peak GPU clock windows during the same session, `ferrum 0.3.0` also reached `pp 387–392 t/s` (`643–651ms`) and `tg 89.7 t/s` (`2.129s` wall).
  - **Production `llama-server` parity (`ferrum 0.3.1`, `v3.14.1`)**: adds `O(V)` top-K sampling and lossless Leviathan et al. (2023) stochastic MTP speculative verification at `temperature > 0` (`0.6`), exact Qwen4 XML tool/thinking prompt formatting (`<|im_start|>tool`, `<function=...><parameter=...>`, `--no-reasoning-preserve`), real-time SSE splitting of `delta.reasoning_content` / `delta.content` / `delta.tool_calls` with `stream_options.include_usage`, multi-alias `--alias a,b`, `llama-server`-compatible `/slots` & stderr telemetry lines, and `ferrum` process tracking in `harness_ui.py` (Windows PDH & Linux `/proc`).
  - **`O(1)` 64K QSA Lightning Indexer, Unified Paged KV & On-GPU Top-K (`ferrum 0.4.0`, `v3.16.0`)**: true unified paged KV pool (`-kvu`, 256-token pages + compact 34-byte `Q8_0` blocks + LRU idle-slot tail eviction, reclaiming ~`792 MiB` VRAM for additional MoE layers and ~`1.58 GiB` unused CPU KV RAM), exact GPU QSA Lightning Indexer (`kpool=4`, `top_k=2048` across all 10 trunk full-attention layers and `blk.40` MTP for flat `O(1)` long-context scaling), `8:1` GQA shared-KV double-buffered LDS Split-K Flash-Attention (`split_k=16` decode / `split_k=4` prefill + `q4_gemm_bf16_b8`), 1-sync On-GPU exact Top-K (`K <= 64`, `480 B` mapped pairs replacing `3 MB` logit D2H at `temp > 0`), multi-threaded prefill embedding/PLE preparation, and exact Qwen4 `tiktoken` BPE pretokenization (`<function`, `<parameter`, `_exec`, single-digit `\p{N}`, UTF-16 surrogate pairs).
  - **Meta Muse Glimmer (`muse-glimmer` / `Muse-Glimmer-1.0` & `Muse-Glimmer-1.5-30B`) native optimization (`ferrum 0.5.1`, `v3.18.0`)**:
    - **Backend (`ferrum`)**: native `muse-glimmer` GGUF architecture (`16:1` / `32:2` GQA, `head_dim = 128`, `rope_theta = 500_000.0`, 1M context), **Ring-Buffer Sliding-Window Attention KV Cache** (`sliding_window = 2048`, `ring_cap = min(2 * W, n_ctx) = 4096` circular buffer across the 39/52 SWA layers — saving ~70–75% KV memory at 64K–1M context and bounding SWA decode to $O(1)$ `2,048` tokens while keeping multi-turn rewinds up to `2,048` tokens 100% corruption-free), selective interleaved **NORM RoPE** on SWA layers + **NoPE** on global full-attention layers, QK-Norm (`attn_q_norm`/`attn_k_norm`), dual post-norms (`attn_post_norm`/`ffn_post_norm`), fused `ffn_gate_up` SwiGLU, native channel-scoped `<|start|>assistant to=self<|message|>...<|eom|>` & ATEM `<atem:tools>` / `<atem:function_calls>` chat template + real-time `ChatSseSplitter`, terminal `<|eot|>` vs non-terminal `<|eom|>` stop-token discipline, KV-invariant `ThinkingGuard` injecting `<|eom|><|start|>assistant ` at budget limit, and 4-level `/props` effort (`["low", "medium", "high", "xhigh"]`).
    - **Harness (`ferrum agent` & `harness.py` / `harness_ui.py`)**: full parallel ATEM `<atem:invoke name="..."><atem:parameter name="...">` rescue (including reasoning-tail leakage and whitespace-preserving multiline code edits), dotted ATEM tool alias normalization (`bash.exec` → `run_command`, `file.edit` → `edit_file`, `file.read` → `read_file`, etc.), channel-scoped `to=self` `<|eom|>` reasoning extraction, turn-0 KV-invariant `wire_level` anchoring so `<|start|>system` (`Reasoning strength: <level>.`) never mutates mid-trajectory, calibrated Meta sampling auto-profile (`temp = 1.0`, `top_p = 0.95`, `top_k = 64` when untouched), and **DFlash / DFlash-2** speculative drafter configuration (`backend.draft_model_path`, `backend.spec_type`: `auto` / `draft-mtp` / `draft-dflash` / `draft-dflash2`).
  - **Deterministic throughput & multi-slot KV stabilization (`ferrum 0.5.2`, `v3.18.1`)**: eliminates 25–45s mid-trajectory full re-prefill stalls and intra-task `t/s` swings via: (1) KV-invariant `wire_level` anchoring on `Qwen4`/`Qwen3.5`/`Muse Glimmer` templates (advertising `kv_prefix_mutates_on_effort_change: true` alongside `supports_per_request_thinking_budget: true` so `ThinkRouter` never mutates system-prompt effort headers while scaling per-step thinking via `ThinkingGuard`), (2) cache-preserving multi-slot selection (`KvPool::acquire_slot` ignores trivial `<32`-token BOS overlaps on hot `>=128`-token slots and routes zero-LCP `critic_review`/subagent/chat calls to empty/LRU idle slots instead of wiping active agent caches, plus 16-slot minimum-gap stratified recurrent checkpoints & 2K prefill milestones), (3) 100% VRAM-resident `blk.40` (`nextn`) MTP dense + MoE placement (Tier 2/3) with zero-sync on-GPU Draft-1 logit-margin adaptive draft depth (`B=3 -> B=2 -> B=1` on high-entropy tokens), (4) atomic per-step `DecodeStepGuard`, per-slot `h_verify_ptr` MTP refresh buffers, fair prefill-to-decode yielding, and 384 MiB Windows WDDM anti-paging headroom, and (5) prefill-subtracted `dt`-aware continuous EMA + inter-tool holdover in `harness_ui.py` eliminating `0.0 t/s` sawtooth drops.
  - **Ultra-lightweight pure-Rust agent harness (`ferrum agent`, `v3.16.0`)**: full agent loop compiled directly into `ferrum` (`rust_backend/src/agent.rs` + `agent_tools.rs`, zero external crates, `< 10 MB` RSS, `0 ms` startup). Includes ledger (`todo` + `note`), KV-safe `ThinkRouter`, 2-stage context masking & compaction, read deduplication, multi-format tool-call rescue (Qwen XML, truncated `</think>`, Anthropic `input`, Markdown `**tool**`, `bash`/`sh`/`cat`/`rg` tool aliases), anti-paper-filling real-tool quality gate with structured `ver:`/`ev:` compatibility & final report meta-todo auto-close, `critic_review` loop, sandboxed local/SSH/web/memory/index/MCP/A2A tools, `--doctor`/`--init`/`--chat`/`--a2a-server`, and automatic delegation from `harness.py` / GUI / TUI (`--runtime auto|rust|python`, `harness_runtime`).
  - Build with `cargo build --release` in `rust_backend/` and run `ferrum --list-devices`, `ferrum bench --backend auto|cuda|rocm|vulkan|cpu --hybrid-auto`, `ferrum serve -m model.gguf --port 8080 -np 2 -kvu`, or `ferrum agent "Inspect this repo and run unit tests"`. Set `"backend": {"provider": "ferrum", "ferrum_backend": "auto"}` in config (checked automatically by `--doctor`).
- **Persistent cross-model benchmark & multi-slot telemetry (`v3.9.0`)**:
  - Records append-only redacted task & LLM telemetry to `<metrics_dir>/agent_runs.jsonl`, spreadsheet-ready `agent_runs.csv`, low-level `llm_calls.jsonl` (prefill/eval `t/s`, TTFT, KV hit %, LCP similarity, MTP draft acceptance & mean length, VRAM/GPU/CPU/RAM/power snapshot), and aggregated `model_comparison.json` (`metrics.enabled`, `metrics.dir`, `metrics.export_csv`, `metrics.log_llm_calls`).
  - Tracks per-model quality & efficiency (`completion_rate`, `avg_reward`, `median_steps`, `first_try_tool_pct`, `gate_rej/critic_rev`, `thinking_ratio_pct`, `tokens_per_completed_run`), latency/speed (`tg p50/p95/max`, `pp t/s`, `TTFT p50`, `effective_output_tps`), context-depth scaling buckets (`<8k` / `8k-16k` / `16k-32k` / `32k-64k` / `64k+`), hardware (`peak_vram`, `gpu_util`, `tok/W`), and head-to-head matched tasks (`task_hash`).
  - Run `python harness.py --report [--output-format json]` for a Markdown/JSON comparison leaderboard, or view it live in GUI `Analytics` / TUI `[3] Statistics` (`b` to rebuild).
  - Full multi-slot (`/slots`) concurrent throughput aggregation and per-slot `S0`/`S1` display when `llama-server` runs with `-np 2+`.
- **Unified `llama.cpp` telemetry dashboard, GUI & TUI (v3.8.0)**:
  - Zero extra dependencies (`harness_ui.py`, lazy-imported only when launched via `--gui`, `--tui`, `--dash`, `--once`, or `qwen-harness-ui`). Unifies live `llama.cpp` monitoring (formerly standalone `llama-dash`) and the Agent Studio into one tool.
  - **Zero-subprocess telemetry (`LlamaTelemetry`)**: persistent keep-alive HTTP/HTTPS socket client for `/slots`, `/props`, and `/v1/models`; incremental `server.err.log` tail (timing, MTP draft acceptance, graph reuse/realloc, recent task history); direct Windows PDH (`ctypes`) / Linux `/proc` & `/sys/class/drm` hardware collectors (GPU engine, VRAM, CPU total & per-core, RAM/commit, `llama` PID/WS/Private, disk/net I/O, optional `sensors.json`); and 240-sample ring buffers with `now`/`avg`/`p50`/`p95`/`max` stats.
  - **4-tab ANSI TUI (`--tui` / `--dash [--interval S] [--log PATH] [--pid-file PATH]`, `--once [--width W --height H]`)**: zero-curses cross-platform UI with `color`/`mono` themes (`v`), CJK-exact box drawing, 2x half-block area graphs, sparklines, folded live stream, and **non-blocking inference server controls (`v3.15.0`)** — press **`o`** to turn the server ON/OFF (`Shift+O` to force stop when busy) and **`f`** to switch between `ferrum` and `llama.cpp` (persisted to `backend.provider`, port- and executable-verified stop, optional `backend.model_path`/`start_cmd`/`stop_cmd`): **`[1] Live Dash`** (Stream + Agent + Slot/KV + Last LLM/MTP + Throughput/KV/MTP/GPU/CPU/Cores/RAM/IO), **`[2] Workspace`** (interactive task runner + `/` memory search), **`[3] Statistics`** (wide inference/MTP/KV graphs, recent LLM tasks table, per-tool breakdown horizontal bars, RL reward trend, UCB1/RSI, `--doctor`, `/evolve`), and **`[4] Settings`** (grouped hot-reload editor with `.bak` backup).
  - **4-tab SVG-chart Web GUI (`--gui [--ui-port PORT] [--no-open]`)**: loopback-only `ThreadingHTTPServer` with `#token=` + `X-Harness-Token` auth, SSE live updates, server `ON/OFF` & `Engine` toggle buttons, pause/interval/reset controls, RSS badge, and zero-CDN inline SVG dual-area/threshold/bar charts (Throughput, KV Hit & MTP Draft %, GPU & VRAM %, CPU/RAM & per-core grid, Context trajectory with 72%/88% mask/compact guides, Per-Tool breakdown, RL reward/$Q$ trend).
- **Seamless mid-task update resume (`checkpoint_schema: 2`)**: saves redacted full conversation `messages`, `read_records`, `seen_calls`, retry counters, and token calibration after every tool call, gate rejection, and critic revision. Automatically repairs dangling `tool_calls` if killed mid-batch, ignores already-completed checkpoints, and gracefully falls back to summary resume for legacy checkpoints.
- **Great DX**: `--doctor`, `--init`, `--chat` interactive REPL, `--output-format json`, live event stream (`@@think`/`@@say`/`@@cmd`/`@@result`/`@@sys`), and atomic `status.json`.

## Quick Start

### 0. One-Command Install (Backend Only or Full Backend + Harness)

```powershell
# Windows (interactive wizard: choose backend vs full, port, CSPRNG API key)
.\install.ps1

# Or non-interactive CLI
.\bin\ferrum.exe install --mode full --port 8080 --gen-api-key --yes
.\bin\ferrum.exe install --mode backend --port 8080 --gen-api-key --yes
```

```sh
# Linux / macOS
./install.sh

# Single-binary zero-Python in-process agent & built-in TUI
ferrum agent -m /path/to/model.gguf "Inspect failing tests and fix them"
ferrum tui
```

### 1. Start `llama-server`

```bash
# Linux / macOS
./examples/start-llama-server.sh /path/to/Qwen3.5-35B-A3B.gguf

# Windows PowerShell
.\examples\start-llama-server.ps1 -ModelPath C:\models\Qwen3.5-35B-A3B.gguf
```

Key flags: `-fa on --jinja --reasoning-format deepseek --temp 0.6 --top-p 0.95 --top-k 20`.

### 2. Run directly (no install) or install via `pip`

```bash
# Check server connectivity, auto-detected model, n_ctx, shells, and MCP tools
python harness.py --doctor

# Optional: scaffold ~/.qwen-harness/config.json
python harness.py --init

# Run a single task in the current repository
python harness.py "Inspect the failing test and fix it"

# Interactive multi-turn chat REPL
python harness.py --chat

# Unified live dashboard + Agent Studio (GUI app window, TUI, or single snapshot)
python harness.py --gui
python harness.py --tui   # or --dash
python harness.py --once  # print one plain-text unified dashboard frame
# Or after pip install .:
qwen-harness-ui

# Fast mode (skip quality gate and critic for quick tasks)
python harness.py --mode fast "Summarize src/main.py"

# JSON output (answer + stats + token usage)
python harness.py --output-format json "Explain the CLI arguments"

# Optional: install globally as `qwen-harness` (still zero dependencies)
pip install .
```

## Configuration

Config lookup order:
1. `--config <path>`
2. `./qwen-harness.json`
3. `~/.qwen-harness/config.json`
4. `<harness_dir>/qwen-harness.json`
5. Built-in defaults (`api_base=http://127.0.0.1:8080/v1`, `model=auto`, `write_root=.`, `think=high`, `quality.mode=strict`)

See [config.example.json](config.example.json) (minimal) and [examples/config.full.json](examples/config.full.json) (remote SSH, read roots, MCP servers, A2A, custom shell commands, optional heavy-command wrapper).

### Key Options

| Option | Default | Description |
| --- | --- | --- |
| `api_base` | `http://127.0.0.1:8080/v1` | llama.cpp / OpenAI-compatible base URL (`LLAMA_API_BASE` or `QWEN_API`) |
| `api_key_env` / `api_key_file` | `LLAMA_API_KEY` | Optional API key (also checks `QWEN_API_KEY`, `OPENAI_API_KEY`). Empty env falls back to file. |
| `model` | `auto` | Auto-detected from `/v1/models` when `"auto"` |
| `write_root` | `.` | Sandbox root for writes/edits |
| `read_roots` | `{}` | Optional read-only path aliases (e.g. `{"docs": "~/docs"}` → `docs:README.md`) |
| `think` | `high` | `off` / `low` / `med` / `high` (`allow_think_override: false` locks it) |
| `default_shell` | `auto` | Resolves `"auto"` to built-in stateful **`lsh`** (`llm_shell` / `ferrum sh`); explicit: `powershell`/`pwsh`/`cmd`/`bash`/`sh`/`direct` |
| `quality.mode` | `strict` | `strict` / `standard` / `fast` |
| `context.n_ctx` | `0` | `0` = auto-detect from llama.cpp `/props` (fallback `65536`) |
| `context.mask_at_tokens` | `0` | `0` = 72% of usable prompt budget (`n_ctx - max_tokens`) |
| `context.compact_at_tokens` | `0` | `0` = 88% of usable prompt budget |
| `search` | `native_helper: true`, `prefer_rg: true`, `git_threads: 8` | Auto-compile `qh-fast`, prefer `rg`/`fd`, and thread count for `git grep` |
| `web` | `enabled: true`, `headless_js: "auto"`, `cdp_idle_s: 45`, `tavily_api_key_env: "TAVILY_API_KEY"` | Dual-tier stdlib + lazy headless CDP browser, native Tavily Search/Extract, SSRF guards, optional `search_url` |
| `remote` | `{}` | Optional SSH host, roots, `env_file`, `heavy_command_wrapper`, `heavy_commands`, `multiplex`, `mux_pool_size`, `mux_idle_s`, `native_helper` |
| `mcp_servers` | `{}` | HTTP+SSE (`url`) or stdio (`command`) MCP servers (`mcp__<server>__<tool>`) |
| `a2a` | `{}` | Optional A2A endpoint (`url`, `token_env`/`token_file`) |

## Built-in Tools (25+ Standalone Suite, Python + Rust Parity)

- **Local Files & Code** (always enabled): `todo`, `note`, `list_dir`, `find_files`, `read_file`, `grep`, `write_file`, `edit_file`, `multi_edit`, `fs_manage`, `git`, `git_commit`, `memory_append`, `memory_search`, `repo_map`, `symbol_impact`
- **Local-LLM-Optimized Shell (`lsh`)**: `llm_shell` (stateful persistent `cwd`/`env`/`$?`, cross-platform `;`/`&&`/`||`/`|`/`>`/`>>` pipelines on Windows & Linux, zero-spawn POSIX built-ins, ANSI/CR stripping, repeat-line folding, spill-to-file log, structured `[lsh exit=<code> | cwd=<rel> | <ms>ms]` footer; also standalone CLI **`ferrum sh -c "..."`**), `run_command` (defaults to `lsh`), `bg_process` (managed headless background jobs with Drop/close cleanup)
- **Network, Data, Archives, System & Interaction**: `http_request` (SSRF-guarded REST client), `archive_tool` (Zip-Slip/Tar-Slip & bomb-guarded `.tar`/`.tar.gz`/`.zip`), `data_query` (JSON/JSONL/CSV dot-path, filter, select, summary), `system_info` (OS, CPU, disk, toolchains, local TCP ports, secret-filtered env), `ask_user` (interactive prompt with autonomous fallback), `delegate_subtasks` (parallel read-only subagents)
- **Web** (enabled when `web.enabled` is `true`, zero idle cost): `web_search`, `web_browse`
- **Remote** (enabled when `remote.host` is set): `remote_exec`, `remote_read`, `remote_grep`, `remote_write`, `remote_edit`
- **A2A** (enabled when `a2a.url` is set): `a2a_send`, `a2a_get`, `a2a_card`
- **MCP** (dynamic): `mcp__<server>__<tool>`

## `v3.17.0` / `ferrum 0.5.1` — `no-exec-tool` Elimination, `llm_shell` (`ferrum sh`), and Standalone Tool Suite

- **Single-block Qwen4 `<|im_start|>system` rendering (`rust_backend/src/chat.rs`)**: merges leading `system`/`developer` messages with `Reasoning effort` and `# Tools` into ONE `<|im_start|>system` block (matching Qwen4's official chat template so later system turns never shadow `<tools>`).
- **Root-cause elimination of false `no-exec-tool` claims**: shell-builtin head protection in `normalize_tool_args`, explicit `[Execution & Standalone Tools]` stamping in `sys_prompt`, untrusted historical peer-context warning label, **PL2 top+tail `evidence_field_gaps`** (scans top 18 + tail 24 lines outside code fences), and explicit false `no-exec-tool` rejection in `quality_gaps`.
- **Zero-dependency Local-LLM-Optimized Shell (`rust_backend/src/llm_shell.rs`, Python `LlmShell`)**: persistent `cwd`/`env` (`cd`, `export`, `source .env`), lazy per-statement `$VAR` expansion, PowerShell `$env:FOO` idiom support, zero-spawn POSIX built-ins (`ls`, `cat -n file:s:e`, `head`, `tail`, `wc`, `grep`, `find`, `jq`, `diff`, `sha256sum`, `stat`, `which`, `mkdir`, `cp`, `mv`, `rm`), headless external passthrough, ANSI/repeat condensing + spill-to-file log, and standalone **`ferrum sh`** CLI.
- **Full Python + Rust parity across 9 new standalone built-in tools + pure-Rust `delegate_subtasks`**.

## MCP & A2A Examples

Test the bundled zero-dependency stdio MCP echo server:

```bash
python harness.py --config examples/config.full.json --doctor
```

Run the optional A2A JSON-RPC server (disabled by default):

```bash
export A2A_SERVER_TOKEN="change-me"
python harness.py --a2a-server 8787
# GET  http://127.0.0.1:8787/.well-known/agent-card.json
# POST http://127.0.0.1:8787/a2a  (methods: message/send, tasks/get)
```

## Adapter / Embedding API

External bridges and orchestrators can embed `harness.py` without forking it:

```python
import harness

def my_guard(remote_path: str) -> bool:
    return "/my-agent-" in remote_path

extra_tools = {
    "ping_bridge": {
        "schema": harness._tool("ping_bridge", "Send a heartbeat.", {"id": {"type": "integer"}}, ["id"]),
        "fn": lambda id: f"pong {id}",
        "mutating": False,
    }
}

answer, summary = harness.run_agent(
    "Fix the bug",
    cfg=harness.load_config("my-config.json"),
    extra_tools=extra_tools,
    remote_write_guard=my_guard,
)
```

Optional remote config keys: `remote.aliases` (e.g. `{"proj": "/srv/projects"}`), `remote.bin_aliases` (e.g. `{"runner": "/opt/bin/runner"}`), `remote.env_file`, `remote.heavy_command_wrapper`, and `remote.heavy_commands`.

## Tests

```bash
python -m unittest discover -s tests -v
```

Includes a mock `llama-server` end-to-end test, real stdio MCP round-trip test, A2A server auth/error tests, context scaling & hysteresis masking tests, checkpoint gate-preservation test, stdlib-only import audit, and private-data leak check.

## Limitations

- Designed around single-slot or low-concurrency local `llama-server` instances (A2A server serializes agent execution while keeping `tasks/get` and agent-card responsive).
- MCP resources/prompts/sampling and A2A SSE streaming are not yet implemented.
- Non-Python edits skip AST syntax checking (they still get `difflib` anchor recovery and single-occurrence safety).

## References

- Yao et al. (2023), *ReAct*
- Shinn et al. (2023), *Reflexion* ([arXiv:2303.11366](https://arxiv.org/abs/2303.11366))
- Yang et al. (2024), *SWE-agent* (Agent-Computer Interfaces)
- Anthropic (2024–2025), *Building Effective Agents*, *Effective Context Engineering*, *Effective Harnesses for Long-Running Agents*
- JetBrains Research / TUM (2025), *The Complexity Trap* ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433))
- *TokenPilot* / *Contexture* / *Beyond Token Savings* (2026)

## License

[MIT](LICENSE)
