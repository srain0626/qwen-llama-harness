<p align="center">
  <img src="assets/thumbnail.svg" alt="Ferrum — 무의존성 LLM 추론 엔진 & 자율 에이전트 하네스" width="840"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.8.0-f59e0b?style=flat-square" alt="Version 0.8.0"/>
  <img src="https://img.shields.io/badge/Rust-std_only_(0_crates)-0f172a?style=flat-square&logo=rust&logoColor=f8fafc" alt="Rust std only"/>
  <img src="https://img.shields.io/badge/Python-3.10%2B_stdlib_only-0f172a?style=flat-square&logo=python&logoColor=f8fafc" alt="Python 3.10+ stdlib only"/>
  <img src="https://img.shields.io/badge/backends-CUDA_%7C_ROCm_%7C_Vulkan_%7C_AVX2-1e293b?style=flat-square" alt="Backends"/>
  <img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License"/>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <b>한국어</b> ·
  <a href="#왜-ferrum인가">핵심 장점</a> ·
  <a href="#벤치마크-및-비교-결과">성능 비교</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#내부-구조">내부 구조</a> ·
  <a href="#에이전트-루프-및-내장-도구">루프 & 도구</a> ·
  <a href="#설정">설정</a>
</p>

<p align="center">
  <b>Ferrum</b>은 검증 중심 자율 코딩 에이전트 하네스와 하이브리드 GPU+CPU LLM 추론 엔진을 하나로 통합한 <b>무의존성</b> 런타임입니다.<br/>
  PyTorch도, 외부 Cargo 크레이트도, 빌드 시 GPU SDK도, Node.js도 필요 없이 단 하나의 <b>2.65 MB</b> 네이티브 바이너리(및 선택형 표준 라이브러리 Python CLI)로 동작합니다.
</p>

---

## 왜 Ferrum인가?

대부분의 로컬 에이전트 환경은 수 GB짜리 추론 서버 위에 KV 캐시 재사용·재귀 상태 체크포인트·추측 디코딩을 전혀 모르는 외부 에이전트 프레임워크를 덧붙여 사용합니다. **Ferrum**은 추론 엔진과 에이전트 하네스를 **처음부터 하나의 런타임으로 공동 설계**했습니다.

| | 핵심 장점 | 실제 효과 |
| :-: | :--- | :--- |
| **0** | **완전 무의존성 `2.65 MB` 단일 바이너리** | `Cargo.toml`의 `[dependencies]`와 `pyproject.toml`의 `dependencies`가 완전히 비어 있습니다. 실행 시 `nvcuda`/`nvrtc`, `amdhip64`/`hiprtc`, `vulkan-1`(메모리 내 **SPIR-V 1.3** 바이트코드 생성기)을 동적 로드하므로 빌드 시 GPU SDK가 필요 없습니다. |
| **⚡** | **무HTTP 인프로세스 엔진·하네스 통합** | `ferrum agent -m model.gguf "<작업>"`으로 `Arc<ServerState>` 위에서 **HTTP/JSON 직렬화 오버헤드 0**으로 에이전트 루프를 직접 돌립니다. `ferrum serve`는 OpenAI 호환 HTTP/SSE, `/v1/agent/run`, `/v1/agent/status`, 자체 내장 `/ui` 웹 스튜디오를 함께 제공합니다. |
| **🧠** | **KV · 재귀 캐시 공동 최적화** | 0턴 `wire_level` 고정 + 샘플러 레벨 `ThinkingGuard`(`reasoning_budget`), `critic_review`·하위 에이전트가 `slot 0` 핫 캐시를 밀어내지 못하게 막는 `SlotRole`(`Main`/`Aux`) 격리, 시스템+도구 BPE 프리픽스 토큰 캐시, DeltaNet 체크포인트 정렬 관찰 마스킹(`observe_mask_aligned`). |
| **🚀** | **`O(1)` 장문 컨텍스트 & 추측 디코딩** | 단일 스트림 60커널 CUDA(`dp4a`) / ROCm(`sudot4`) `qwen4exp` 파이프라인, GPU **QSA 라이트닝 인덱서**(`top_k=2048`), 통합 페이징 `Q8_0` KV 풀(`-kvu`), **링버퍼 SWA**(`W=2048`, Muse Glimmer 최대 1M ctx), GPU+AVX2 CPU 동시 연산, 무손실 확률적 MTP(`blk.40.nextn`) / DFlash-2 검증. |
| **✅** | **검증 중심 자율 에이전트 루프** | `todo`+`note` 원장, 페이퍼필링 방지 품질 게이트(`head:`+`verify:` 강제), 결정론적 `fact_log` 기반 `critic_review`, 5-벡터 적대적 PR 감사 + 자동 반증 `adversarial_probe`, 내부 RL(UCB1 + MemRL $Q$-은행), 다윈식 RSI(`--evolve`), SFT/DPO/GRPO 데이터셋 수집, 중단 복구 `checkpoint_schema: 2`. |
| **🛠** | **에이전트 전용 도구 25+ 내장** | 상태 유지형 크로스플랫폼 `llm_shell`(`ferrum sh`, 무스폰 POSIX 내장 18종·스필 로그), 인메모리 트라이그램 블룸 인덱서(`fast_index.rs`), 순수 Rust 영속 **`SshMultiplexer`**(`ssh_mux.rs`, 인프로세스 작업 간 웜 풀 공유), 유휴 **`0 MB`** 2계층 헤드리스 브라우저. |

---

## 벤치마크 및 비교 결과

### 1. 아키텍처 스택 비교

| 항목 | 일반 로컬 구성 (외부 추론 서버 + 에이전트 프레임워크) | **Ferrum `v0.7.0`** |
| :--- | :--- | :--- |
| **외부 의존성** | npm / pip / Cargo 패키지 수십~수백 개 | **0 크레이트 / 0 pip 패키지** (`std` + Python 표준 라이브러리) |
| **바이너리/배포 크기** | 추론 서버 + 프레임워크 별도 (수백 MB ~ 수 GB) | **`2.65 MB`** 단일 바이너리 (엔진 + 하네스 + 쉘 + TUI + 인스톨러) |
| **빌드 시 GPU SDK** | CUDA / ROCm / Vulkan 헤더 및 `glslc`/`shaderc` 필수 | **불필요** (런타임 FFI + JIT PTX/HIP + 메모리 내 SPIR-V 1.3) |
| **에이전트 → LLM 호출** | 매 스텝 HTTP/TCP + JSON 직렬화 | **인프로세스 `Arc<ServerState>`** (`ferrum serve` 시 Keep-Alive HTTP/SSE) |
| **동적 `think` 조절** | 시스템 프롬프트 변조 → **KV 프리픽스 100% 무효화** | **0턴 `wire_level` 고정 + 샘플러 레벨 `ThinkingGuard`** (캐시 손실 0%) |
| **멀티슬롯 비평가/서브에이전트** | 단순 BOS 일치로 `slot 0`의 1만+ 토큰 캐시 오염 | **`SlotRole::Aux` 친화도**로 실행 중 에이전트 슬롯 100% 보존 |
| **컨텍스트 압축** | 50% 미만 조기 압축 또는 tool-call 쌍 손실 | 실측 `prompt_tokens` 기반 **72% 히스테리시스 마스킹 / 88% 희소 요약** |
| **LLM용 로컬 쉘** | 매 호출 `bash`/`pwsh` 스폰, `cwd` 초기화·ANSI 노이즈 | **내장 `lsh`(`ferrum sh`)**: 상태 유지, POSIX 내장 18종, 로그 스필 |

### 2. 추론 엔진 실측 속도 (`Qwen4-35B-A3B-UD-IQ4_XS`)

`AMD Radeon RX 9070 XT 16 GB (gfx1201, ROCm 7.2, PCIe 5.0 x16)`, `-c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2` (`temp=0`, thinking off). 동일 옵션의 기존 Vulkan `65K` 기준선과 연속 비교했습니다:

| 워크로드 | 지표 | 기존 Vulkan 기준선 (`65K`) | **Ferrum ROCm (`16K`)** | **Ferrum ROCm (`65K`)** |
| :--- | :--- | ---: | ---: | ---: |
| **단문 콜드** (`24–34 tok`, `gen=64`) | 총 시간 / `pp` / `tg` | `1.492s` / `82.6 t/s` (`411.5ms`) / `59.4 t/s` | **`1.431s`** / **`135.8 t/s`** (`176.7ms`) / `54.9 t/s` | **`1.433s`** / **`135.0 t/s`** (`177.8ms`) / `55.1 t/s` |
| **단문 웜** (프리픽스 재사용) | 총 시간 / `pp` / `tg` | `0.971s` / `59.0ms` / `71.9 t/s` | **`0.888s`** / **`21.2ms`** / **`77.8 t/s`** | **`0.929s`** / **`22.1ms`** / **`74.1 t/s`** |
| **장문 콜드** (`249–252 tok`, `gen=128`) | 총 시간 / `pp` / `tg` | `3.588s` / `171.7 t/s` (`1450.4ms`) / `59.7 t/s` | **`3.333s`** / **`189.0 t/s`** (`1333.3ms`) / **`66.0 t/s`** | **`3.412s`** / **`184.6 t/s`** (`1365.0ms`) / **`64.1 t/s`** |
| **장문 웜** (프리픽스 재사용) | 총 시간 / `pp` / `tg` | `1.897s` / `56.1ms` / `69.1 t/s` | **`1.808s`** / **`26.2ms`** / **`73.6 t/s`** | **`1.886s`** / **`27.0ms`** / **`70.6 t/s`** |

- **모델 콜드 로딩**: `36.2s`(`v0.2.0`) → **`12.2s`(`16K`) / `13.1s`(`65K`)**로 약 3배 단축.
- **피크 GPU 클럭 구간**: **`pp 387–392 t/s`** (`643–651ms`), **`tg 89.7 t/s`** (`2.129s` 총 시간).
- **메모리 절감**: 재귀 DeltaNet 레이어 KV 생략(약 **75% KV RAM 절감**), 통합 페이징 KV(`-kvu`)로 약 **792 MiB VRAM** + **1.58 GiB 호스트 RAM** 회수, Muse Glimmer 링버퍼 SWA(`W=2048`)로 64K~1M 컨텍스트에서 약 **70–75% KV 메모리 절감**.

### 3. 하네스 진화 비교 (초기 프로토타입 → `Ferrum v0.7.0`)

| 영역 | 초기 프로토타입 | **Ferrum `v0.8.0`** |
| :--- | :--- | :--- |
| **컨텍스트 관리** | 고정 문자수 기준, 절반도 안 써서 조기 압축 | 실측 `chars/tok` 보정 + **72% 히스테리시스 마스킹 / 88% 희소 요약** (**KV 히트 90–96%**) |
| **도구 호출 성공률** | 기본 JSON만 허용, 절단 시 즉시 중단 | 다중 포맷 복구(**Qwen XML**, **Muse ATEM**, JSON, Markdown, `</think>` 말미), HTTP 400/500 절단 재시도, 별칭 정규화 |
| **쉘 및 비동기 실행** | 쿼팅 깨짐·긴 명령 타임아웃 에러 중단 | 내장 **`lsh`(`ferrum sh`)**, **소프트 타임아웃 자동 백그라운드 전환**(로컬·원격), `[Background Task Completed]` 자동 결과 주입, `bg_process wait_any` |
| **원격 SSH 병목** | 매 호출 핸드셰이크 (`~350–800 ms`/회) | 순수 Rust **`SshMultiplexer`**(`ssh_mux.rs`, 작업 간 웜 풀) + `fast_index.rs` 블룸 필터 & **`remote.primary`** 스키마 정리 |
| **품질 & 자기 개선** | 단일 패스 답변, 검증 게이트 없음 | `todo`+`note` 원장, `head:`/`verify:` 게이트, `fact_log` 비평가, `adversarial_probe`, UCB1 + MemRL + RSI(`--evolve`) |
| **모니터링/대시보드** | 단순 텍스트 로그 | 순수 Rust 4탭 **`ferrum tui`**(OS CPU/RAM/RSS, `<5 MB`), 4탭 SVG **웹 스튜디오**, `/metrics`(`ferrum:*`), SFT/DPO/GRPO 데이터셋 수집 |

---

## 빠른 시작

### 1. 원커맨드 인스톨러 (백엔드 전용 vs 통합 설치)

**`full`**(추론 백엔드 + 에이전트 하네스 + TUI + `ferrum sh`) 또는 **`backend`**(추론 서버 전용)를 선택하고, 바인드 호스트·**서버 포트**(실시간 점유 검사 포함)와 OS CSPRNG API Key(`fk-<40 hex>`, 제한 권한 저장 후 `--api-key-file` 전달)를 설정할 수 있습니다.

```powershell
# Windows (PowerShell 대화형 마법사)
.\install.ps1

# Windows (비대화형 CLI)
.\bin\ferrum.exe install --mode full --port 8080 --gen-api-key --yes
.\bin\ferrum.exe install --mode backend --port 8080 --yes
```

```bash
# Linux / macOS
./install.sh

# 단일 바이너리 CLI 설치
ferrum install --mode full --port 8080 --gen-api-key --yes
```

### 2. 무HTTP 인프로세스 에이전트 (서버 기동 불필요)

```bash
# GGUF 모델을 메모리에 직접 올려 HTTP 오버헤드 없이 즉시 자율 작업 수행
ferrum agent -m /path/to/Qwen4-35B-A3B.gguf "실패하는 테스트를 찾아 원인을 수정해줘"
```

### 3. 서버 + 내장 TUI + 웹 스튜디오 + `lsh`

```bash
# Ferrum 추론 서버 실행 (Windows: .\examples\start-ferrum-server.ps1 -ModelPath ...)
./examples/start-ferrum-server.sh /path/to/Qwen4-35B-A3B.gguf

# 또는 직접 실행
ferrum serve -m /path/to/Qwen4-35B-A3B.gguf --backend auto --hybrid-auto -c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2

# 순수 Rust 내장 실시간 TUI 대시보드 (스냅샷 1프레임은 --once)
ferrum tui

# 내장 웹 스튜디오 (에이전트 라우트 활성화 시)
# http://127.0.0.1:8080/ui

# Local-LLM 전용 상태 유지형 쉘 단독 사용
ferrum sh -c "ls && grep -n main rust_backend/src/main.rs | head -5"
```

### 4. 소스 빌드 및 선택형 Python CLI

```bash
# 순수 Rust 단일 바이너리 빌드 ([dependencies] 비어 있음, 경고 0개)
cargo build --release --manifest-path rust_backend/Cargo.toml

# 선택형 Python 3.10+ 표준 라이브러리 CLI 및 SVG 웹 GUI
python harness.py --doctor
python harness.py --chat
python harness.py --gui     # 4탭 SVG 차트 웹 스튜디오
python harness.py --tui     # 4탭 ANSI 터미널 대시보드
```

---

## 내부 구조

```mermaid
flowchart TB
    subgraph UX["인터페이스 및 진입점"]
        CLI["ferrum agent / run / sh"]
        TUI["ferrum tui & Web Studio (/ui)"]
        PY["harness.py / harness_ui.py (선택형 stdlib Python)"]
        HTTP["OpenAI HTTP/SSE & /v1/agent/run + /metrics"]
    end

    subgraph Harness["자율 에이전트 하네스 (agent.rs)"]
        LEDGER["원장 (todo + note) & ThinkRouter (0턴 고정)"]
        CTX["2단계 컨텍스트 관리 (72% 정렬 마스킹 / 88% 요약)"]
        GATE["품질 게이트 (head:/verify:) & fact_log 비평가"]
        RL["내부 RL (UCB1 + MemRL Q) & RSI (--evolve)"]
        SUB["KV-인지 하위 에이전트 (delegate + adversarial_probe)"]
    end

    subgraph Tools["에이전트 전용 도구 (25+ 종)"]
        LSH["llm_shell (lsh): POSIX 내장 18종 + 스필 로그"]
        IDX["qh-fast (C11/Rust 트라이그램 블룸) & repo_map"]
        SSH["SshMultiplexer (영속 프레이밍 원격 개발서버)"]
        WEB["2계층 웹 브라우저 (MicroEngine + 지연 CDP + Tavily)"]
        EXT["MCP (HTTP+SSE / stdio) & A2A 클라이언트/서버"]
    end

    subgraph Engine["하이브리드 추론 엔진 (Arc&lt;ServerState&gt;)"]
        CACHE["BPE 프리픽스 토큰 캐시 + SlotRole (Main/Aux)"]
        KV["통합 페이징 Q8_0 KV (-kvu) & 링버퍼 SWA"]
        SAMP["GPU Top-K + ThinkingGuard + 확률적 MTP"]
        HYB["HybridEngine (레이어/행/MoE 분할 + 슛아웃)"]
    end

    subgraph Backends["무SDK 런타임 GPU FFI + CPU"]
        CUDA["CUDA (nvcuda + nvrtc/nvcc, dp4a)"]
        ROCM["ROCm/HIP (amdhip64 + hiprtc, sudot4)"]
        VK["Vulkan 1.2/1.3 (메모리 내 SPIR-V 1.3)"]
        CPU["AVX2+FMA CPU 스레드풀 (IQ4/K-quant + DeltaNet)"]
    end

    CLI --> LEDGER
    TUI --> HTTP
    PY --> HTTP
    HTTP --> CACHE
    LEDGER --> CTX --> GATE --> RL
    LEDGER --> SUB --> CACHE
    LEDGER --> Tools
    GATE -->|"인프로세스 (HTTP 0)"| CACHE
    CACHE --> KV --> SAMP --> HYB
    HYB --> CUDA
    HYB --> ROCM
    HYB --> VK
    HYB --> CPU
```

### 소스 모듈 구성

| 계층 | 파일 | 라인 수 | 역할 |
| :--- | :--- | ---: | :--- |
| **추론 코어** | `rust_backend/src/main.rs` | 517 | CLI 라우터 (`serve`, `agent`, `tui`, `sh`, `bench`, `install`, `uninstall`, `run`) |
| | `rust_backend/src/server.rs` | 1,921 | 멀티스레드 HTTP/1.1 + SSE 서버, BPE 프리픽스 캐시, `/v1/agent/*`, `/ui`, `ferrum:*` `/metrics` |
| | `rust_backend/src/model.rs` | 3,025 | 멀티 샤드 GGUF 로더, 우선순위 티어링, `qwen4exp`/`muse-glimmer`/`qwen3`/`llama` 포워드 |
| | `rust_backend/src/gguf.rs` | 634 | GGUF v2/v3 파서 및 멀티 샤드 mmap 로더 |
| | `rust_backend/src/kv_cache.rs` | 855 | 레이어별 `KvPool`, `SlotRole` 격리, 링버퍼 SWA, Q8_0/F16 KV 및 재귀 체크포인트 |
| | `rust_backend/src/quant.rs` | 1,097 | 11종 GGUF 양자화 포맷 역양자화 및 내적 연산 |
| | `rust_backend/src/sampler.rs` | 564 | `O(V)` / GPU Top-K, 확률적 추측 검증, 샘플러 레벨 `ThinkingGuard` |
| | `rust_backend/src/tokenizer.rs` | 634 | Qwen4 `tiktoken` BPE, SentencePiece, UTF-16 서로게이트, 특수 토큰 경계 |
| | `rust_backend/src/chat.rs` | 1,590 | 단일 블록 Qwen4 XML & Muse Glimmer ATEM 채팅 템플릿 + 실시간 SSE 분리기 |
| **GPU & 하이브리드** | `rust_backend/src/rocm_qwen4.rs` | 5,590 | 60커널 단일 스트림 `qwen4exp` 엔진 (ROCm `sudot4`·CUDA `dp4a`, QSA 인덱서, MTP) |
| | `rust_backend/src/backend_cuda.rs` | 1,905 | 동적 `nvcuda` + `nvrtc`/`nvcc` JIT 드라이버 (Windows/Linux/WSL2, 제로카피 오버플로) |
| | `rust_backend/src/backend_rocm.rs` | 1,470 | 동적 `amdhip64` + `hiprtc` 웨이브-행 GEMV JIT 및 `.hsaco` 디스크 캐시 |
| | `rust_backend/src/backend_vulkan.rs` | 1,087 | 동적 Vulkan 1.2/1.3 컴퓨트 백엔드 (`glslc`/`shaderc` 불필요) |
| | `rust_backend/src/spirv.rs` | 919 | 11종 양자화용 런타임 메모리 내 SPIR-V 1.3 바이트코드 생성기 |
| | `rust_backend/src/backend_cpu.rs` | 517 | AVX2+FMA CPU 스레드풀 (`IQ4_NL`/`IQ4_XS` 32-way LUT, K-quant, DeltaNet) |
| | `rust_backend/src/hybrid.rs` | 535 | GPU+CPU 동시 행/MoE 분할 및 ROCm vs Vulkan `IQ4_XS` 자동 슛아웃 |
| **에이전트 하네스** | `rust_backend/src/agent.rs` | 7,769 | 전체 루프: 원장, `ThinkRouter`, 마스킹/요약, 게이트, 비평가, RL/RSI, MCP/A2A, 데이터셋 |
| | `rust_backend/src/agent_tools.rs` | 1,679 | 샌드박스 FS, SSH, SSRF 가드 HTTP, 아카이브, 데이터 질의, BM25 기억, Keep-Alive 클라이언트 |
| | `rust_backend/src/llm_shell.rs` | 2,173 | 상태 유지형 크로스플랫폼 `lsh`(`ferrum sh`), 무스폰 POSIX 내장 18종, 압축기, 스필 로그 |
| | `rust_backend/src/fast_index.rs` | ~470 | 인메모리+디스크 캐시 2048비트 트라이그램 블룸 필터, 리터럴 검색, `repo_map`, `symbol_impact` |
| | `rust_backend/src/ssh_mux.rs` | ~460 | 영속 프레이밍 SSH 멀티플렉서 풀 (단일 RTT 원격 연산, EOF 자동 복구, 작업 간 웜 재사용) |
| | `rust_backend/src/tui.rs` | ~470 | 순수 Rust 4탭 대화형 ANSI 대시보드 (`ferrum tui`, OS CPU/RAM/RSS, `--pid-file`) |
| | `rust_backend/src/installer.rs` | 860 | 대화형·CLI 인스톨러/언인스톨러 (`full` vs `backend`, 포트 점검, CSPRNG API Key) |
| | `rust_backend/src/os.rs` | 469 | 헤드리스 실행 플래그, mmap, `BCryptGenRandom`/`/dev/urandom` CSPRNG |
| **컴패니언** | `harness.py` / `harness_ui.py` | 12.2K / 4.6K | 선택형 Python 3.10+ 표준 라이브러리 하네스, 4탭 SVG 웹 GUI & ANSI TUI |
| | `native/qh_fast.c` / `.rs` | 1.1K / 0.8K | 자동 빌드 무의존성 트라이그램 블룸 필터 + 심볼 테이블 가속기 |

### 지원 모델 및 양자화

- **아키텍처**: `qwen4exp` (**Qwen4-35B-A3B**: 4-스트림 HC, Engram PLE, Gated DeltaNet, QSA 라이트닝 인덱서, top-K MoE, `blk.40` MTP), `qwen3` / `qwen3moe`, `qwen2` / `qwen2moe`, `muse-glimmer` (**Muse-Glimmer-1.0 / 1.5-30B**: 링버퍼 SWA, NORM RoPE + NoPE, QK-Norm, ATEM 채널), `llama` / `mistral`.
- **양자화 11종**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

---

## 에이전트 루프 및 내장 도구

```text
  계획 (todo + note) ──▶ 탐색 (실제 읽기/검색) ──▶ 실행 (원자적 편집 / lsh)
          ▲                                                 │
          │            ┌── 품질 게이트 (head: + verify:) ◀───┘
          │            ▼         + 거짓 no-exec-tool 차단
          └── 보완 ────┴── 적대적 반증 프로브(자동) & fact_log 비평가
                                    │
                                    ▼
                     결론 + RL(UCB1/MemRL) + RSI + SFT/DPO/GRPO 자동 수집
```

| 분류 | 내장 도구 |
| :--- | :--- |
| **원장 · 장기기억** | `todo`, `note`, `memory_append`, `memory_search` (Okapi BM25 + 최신성 + $Q$-효용) |
| **코드 · 파일시스템** | `list_dir`, `find_files`, `read_file`, `grep`, `write_file`, `edit_file`, `multi_edit`, `fs_manage`, `repo_map`, `symbol_impact`, `git`, `git_commit` |
| **쉘 · 프로세스** | `llm_shell` (`lsh` / `ferrum sh`), `run_command` (타임아웃 자동 백그라운드), `bg_process` (`start`/`status`/`logs`/`wait`/`wait_any`/`stop`/`list`, 로컬·원격), `system_info`, `ask_user` |
| **데이터 · 네트워크 · 압축** | `data_query` (JSON/JSONL/CSV), `http_request` (SSRF 가드), `archive_tool` (Zip/Tar-Slip 방어) |
| **웹 (유휴 0 MB)** | `web_search` (Tavily / DDG / GitHub / SO / HN / Wiki), `web_browse` (`MicroEngine` + 지연 CDP) |
| **하위 에이전트 · 연동** | `delegate_subtasks` (슬롯/KV-인지 병렬 읽기/프로브), `a2a_send`, `a2a_get`, `a2a_card`, `mcp__<server>__<tool>` |
| **원격 SSH (설정 시)** | `remote_exec`, `remote_read`, `remote_grep`, `remote_write`, `remote_edit` (`remote.primary` 지원) |

---

## 설정

탐색 순서: `--config <경로>` → `./ferrum-harness.json`(폴백 `qwen-harness.json`) → `~/.ferrum-harness/config.json` → 스크립트 폴더 `ferrum-harness.json` → 내장 기본값.

예제 파일: [config.example.json](config.example.json), [examples/config.full.json](examples/config.full.json), [AGENTS.example.md](AGENTS.example.md), [MEMORY.example.md](MEMORY.example.md).

| 옵션 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `api_base` | `http://127.0.0.1:8080/v1` | Ferrum / OpenAI 호환 API 주소 (`FERRUM_API_BASE` 또는 `QWEN_API`) |
| `api_key_env` / `api_key_file` | `FERRUM_API_KEY` | 선택형 Bearer 키 (`QWEN_API_KEY`, `OPENAI_API_KEY`도 확인) |
| `backend.provider` | `"ferrum"` | `"ferrum"` · `"openai-compat"` · `"custom"` (`backend.module_path`) |
| `backend.ferrum_backend` | `"auto"` | `"auto"` · `"cuda"` · `"rocm"` · `"vulkan"` · `"cpu"` |
| `think` | `"auto"` | `"auto"` · `"off"` · `"low"` · `"med"` · `"high"` · `"xhigh"` (KV 보존 라우팅) |
| `default_shell` | `"auto"` | 상태 유지형 **`lsh`**(`llm_shell` / `ferrum sh`)로 자동 해석 |
| `quality.mode` | `"strict"` | `"strict"` · `"standard"` · `"fast"` |
| `context.n_ctx` | `0` | `0` = `/props` 자동 감지 (폴백 `65536`) |
| `context.mask_at_tokens` / `compact_at_tokens` | `0` / `0` | `0` = 가용 프롬프트 예산의 `72%` / `88%` |
| `subagents.adversarial_probe` | `"auto"` | `critic_review` 직전 읽기/프로브 반증 하위 에이전트 자동 기동 |
| `remote.primary` | `false` | 로컬 FS/쉘 스키마를 숨기고 원격 SSH 개발서버 도구만 우선 사용 |
| `web.tavily_api_key_env` | `"TAVILY_API_KEY"` | 설정 시 Tavily Search/Extract 우선 사용 (미설정 시 무키 폴백) |

<details>
<summary><b>심화: 파인튜닝 데이터셋 내보내기(SFT/DPO/GRPO), 벤치마크 리포트, MCP/A2A & 임베딩 API</b></summary>

### 모델 비교 리포트 및 데이터셋 내보내기

```bash
# 모델×양자화 리더보드 집계 및 출력 (완료율, 1회 성공률, tg p50/p95, ctx별 속도, tok/W)
ferrum agent --report
python harness.py --report --output-format json

# 비밀정보 마스킹·원본 도구 출력 보존 SFT / ShareGPT / DPO / GRPO 내보내기
ferrum agent --export-dataset ./export --dataset-format all --min-reward 0.35
python harness.py --export-dataset ./export --only-gold --strip-reasoning
```

### MCP & A2A 서버

```bash
# 내장 무의존성 stdio MCP 에코 서버 점검
python harness.py --config examples/config.full.json --doctor

# 선택형 A2A JSON-RPC 서버 기동
export A2A_SERVER_TOKEN="change-me"
python harness.py --a2a-server 8787
```

### Python 임베딩 API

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
    "실패하는 테스트를 수정해줘",
    cfg=harness.load_config("ferrum-harness.json"),
    extra_tools=extra_tools,
    remote_write_guard=lambda p: "/my-agent-" in p,
)
```

</details>

---

## 테스트

```bash
# 순수 Rust 단위 · GPU · HTTP · 에이전트 · 인스톨러 테스트 (36개, 경고 0개)
cargo test --release --manifest-path rust_backend/Cargo.toml

# Python 표준 라이브러리 전용 테스트 (60개: 모의 서버, MCP, A2A, 브라우저, TUI/GUI, 누출/의존성 감사)
python -m unittest discover -s tests -v
```

## 참고 문헌

- Yao et al. (2023), *ReAct: Synergizing Reasoning and Acting in Language Models*
- Shinn et al. (2023), *Reflexion* ([arXiv:2303.11366](https://arxiv.org/abs/2303.11366))
- Leviathan et al. (2023), *Fast Inference from Transformers via Speculative Decoding*
- Yang et al. (2024), *SWE-agent* (Agent-Computer Interfaces)
- JetBrains Research / TUM (2025), *The Complexity Trap* ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433))
- Anthropic (2024–2025), *Building Effective Agents*, *Effective Context Engineering*

## 라이선스

[MIT License](LICENSE)로 배포됩니다.
