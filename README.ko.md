<p align="center">
  <img src="assets/thumbnail.svg" alt="Ferrum — 무의존성 LLM 추론 엔진 & 자율 에이전트 하네스" width="840"/>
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
  <a href="README.md">English</a> ·
  <b>한국어</b> ·
  <a href="#벤치마크-및-비교-결과">성능 그래프</a> ·
  <a href="#왜-326-mb-무의존성-단일-바이너리가-더-빠를까">왜 빠른가?</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#내부-구조">내부 구조</a> ·
  <a href="#에이전트-루프-및-내장-도구">도구</a> ·
  <a href="#설정">설정</a>
</p>

<p align="center">
  <b>외부 크레이트 <code>0</code>개, 단 <code>3.26 MB</code>짜리 단일 바이너리가 수 GB짜리 로컬 스택보다 빠르게 35B MoE 모델을 추론하고 — 그 안에 자율 코딩 에이전트, 전용 쉘, <code>0.44 ms</code> 원격 SSH 멀티플렉서, <code>6.32 MB</code> 실시간 스튜디오 대시보드까지 전부 담았다면?</b><br/>
  PyTorch 없음 · Cargo 크레이트 없음 · 빌드 시 GPU SDK 없음 · Node.js 없음 · 오직 <b>Ferrum</b>.
</p>

<p align="center">
  <img src="assets/hero-benchmarks.ko.svg" alt="Ferrum 실측 벤치마크, 엔진-하네스 공동 최적화 및 극한 경량화 그래프" width="880"/>
</p>

---

## 왜 `3.26 MB` 무의존성 단일 바이너리가 더 빠를까?

대부분의 로컬 에이전트 환경은 수 GB짜리 추론 서버 위에 KV 캐시 재사용·재귀 상태 체크포인트·추측 디코딩을 전혀 모르는 외부 에이전트 프레임워크를 덧붙여 사용합니다. **Ferrum**은 추론 엔진과 에이전트 하네스를 **처음부터 하나의 무의존성 런타임으로 공동 설계**했습니다.

| | 핵심 돌파구 | 실제 체감 효과 |
| :-: | :--- | :--- |
| **0** | **완전 무의존성 `3.26 MB` 단일 바이너리** | `Cargo.toml`의 `[dependencies]`와 `pyproject.toml`의 `dependencies`가 완전히 비어 있습니다. 실행 시 `nvcuda`/`nvrtc`, `amdhip64`/`hiprtc`, `vulkan-1`(메모리 내 **SPIR-V 1.3** 바이트코드 생성기)을 동적 로드하므로 빌드 시 GPU SDK가 필요 없습니다. |
| **⚡** | **무HTTP 인프로세스 통합 & 자동 백그라운드** | `ferrum agent -m model.gguf "<작업>"`으로 `Arc<ServerState>` 위에서 **HTTP/JSON 직렬화 오버헤드 0**으로 에이전트 루프를 직접 돌립니다. 오래 걸리는 로컬·원격 명령은 소프트 타임아웃 시 강제 종료 없이 백그라운드로 전환하고, 완료 시 KV 캐시를 유지한 채 결과를 자동 주입합니다. |
| **🧠** | **KV · 재귀 캐시 공동 최적화 (`96.3%` 히트)** | 0턴 `wire_level` 고정 + 샘플러 레벨 `ThinkingGuard`(`reasoning_budget`), 비평가·하위 에이전트가 `slot 0` 핫 캐시를 밀어내지 못하게 막는 `SlotRole`(`Main`/`Aux`) 격리, BPE 프리픽스 토큰 캐시, DeltaNet 체크포인트 정렬 마스킹(`observe_mask_aligned`). |
| **🚀** | **`O(1)` 장문 컨텍스트 · `85.0 t/s` DFlash2 · `0.44 ms` 도구** | 단일 스트림 CUDA(`dp4a`) / ROCm(`sudot4`) 엔진, GPU 상주 **DFlash2 트리 투기적 디코딩**(`2× RTX 2080 Ti` `262K` ctx에서 **`84.98 tok/s`**), 제로 DMA `vec4` BF16 `TP=2` AllReduce, GPU **QSA 라이트닝 인덱서**(`top_k=2048`), 통합 페이징 `Q8_0` KV 풀(`-kvu`), **링버퍼 SWA**(`W=2048`, 최대 1M ctx), 순수 Rust **`SshMultiplexer`**(**`495배`** 가속), 트라이그램 블룸 **`fast_index`**, `6.32 MB` 4탭 **`ferrum tui`**. |

---

## 벤치마크 및 비교 결과

### 1. 단일 GPU ROCm 추론 속도 (`Qwen4-35B-A3B-UD-IQ4_XS`)

`AMD Radeon RX 9070 XT 16 GB (gfx1201, ROCm 7.2, PCIe 5.0 x16)`, `-c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2` (`temp=0`, thinking off). 동일 옵션의 기존 Vulkan `65K` 기준선과 연속 비교했습니다:

| 워크로드 | 지표 | 기존 Vulkan 기준선 (`65K`) | **Ferrum ROCm (`16K`)** | **Ferrum ROCm (`65K`)** |
| :--- | :--- | ---: | ---: | ---: |
| **단문 콜드** (`24–34 tok`, `gen=64`) | 총 시간 / `pp` / `tg` | `1.492s` / `82.6 t/s` (`411.5ms`) / `59.4 t/s` | **`1.431s`** / **`135.8 t/s`** (`176.7ms`) / `54.9 t/s` | **`1.433s`** / **`135.0 t/s`** (`177.8ms`) / `55.1 t/s` |
| **단문 웜** (프리픽스 재사용) | 총 시간 / `pp` / `tg` | `0.971s` / `59.0ms` / `71.9 t/s` | **`0.888s`** / **`21.2ms`** / **`77.8 t/s`** | **`0.929s`** / **`22.1ms`** / **`74.1 t/s`** |
| **장문 콜드** (`249–252 tok`, `gen=128`) | 총 시간 / `pp` / `tg` | `3.588s` / `171.7 t/s` (`1450.4ms`) / `59.7 t/s` | **`3.333s`** / **`189.0 t/s`** (`1333.3ms`) / **`66.0 t/s`** | **`3.412s`** / **`184.6 t/s`** (`1365.0ms`) / **`64.1 t/s`** |
| **장문 웜** (프리픽스 재사용) | 총 시간 / `pp` / `tg` | `1.897s` / `56.1ms` / `69.1 t/s` | **`1.808s`** / **`26.2ms`** / **`73.6 t/s`** | **`1.886s`** / **`27.0ms`** / **`70.6 t/s`** |

- **모델 콜드 로딩**: `36.2s`(`v0.2.0`) → **`12.2s`(`16K`) / `13.1s`(`65K`)** (**`2.97배`** 단축).
- **피크 GPU 클럭 구간**: **`pp 387–392 t/s`** (`643–651ms`), **`tg 89.7 t/s`** (`2.129s` 총 시간).
- **메모리 절감**: 재귀 DeltaNet 레이어 KV 생략(약 **75% KV RAM 절감**), 통합 페이징 KV(`-kvu`)로 약 **792 MiB VRAM** + **1.58 GiB 호스트 RAM** 회수, Muse Glimmer 링버퍼 SWA(`W=2048`)로 64K~1M 컨텍스트에서 약 **70–75% KV 메모리 절감**.

### 2. 듀얼 GPU CUDA TP=2 + DFlash2 트리 투기적 디코딩 (`Muse-Glimmer-1.5-30B-INT4-Q4_K`)

`2× NVIDIA GeForce RTX 2080 Ti 11 GB (sm_75, GPU당 68 SM, 비대칭 PCIe Gen3 x16 + Gen3 x4, p2p=false)` 환경에서 `-c 262144 -np 2 -kvu -ctk q8_0 -ctv q8_0 --backend cuda --devices 0,1 --multi-gpu auto --tensor-split 0.5,0.5 -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash,ngram-mod --spec-draft-n-max 15 --spec-draft-p-min 0.5`로 실측했습니다 (731 텐서 `18,455.0 MiB` VRAM, DFlash2 스필 `0.0+0.0 MiB`, 한글 깨짐 `fffd=0`):

| 워크로드 | `llama-server` 기준선 | 초기 DFlash2 | Round-5 (`134ff65`) | Round-6 (`988961a`) | **Ferrum `v0.9.0` (`9c06ce5`)** | 기준선 대비 가속 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **한국어 설명 (`temp=0`, 256 tok)** | `26–32 t/s` | `58.88 t/s` | `68.45 t/s` | `77.00 t/s` | **`84.98 t/s`** (`pp 288.90`, `190/430` 채택, `3.19s`) | **`2.66–3.27×`** |
| **한국어 설명 (`temp=0.6`, `top_k=64`, `top_p=0.95`)** | `26–32 t/s` | `40.80 t/s` | `51.72 t/s` | `67.49 t/s` | **`77.45 t/s`** (`184/457` 채택, `3.32s`) | **`2.42–2.98×`** |
| **Rust LRU 캐시 (`temp=0`, 384 tok)** | `26–32 t/s` | `50.91 t/s` | `60.87 t/s` | `75.08 t/s` | **`81.56 t/s`** (`pp 305.73`, `283/648` 채택, `4.88s`) | **`2.55–3.14×`** |

- **GPU 상주 `TP=2` DFlash2 드래프트 트리**: `N_TILE=4` 대 `N_TILE=8` 비용 게이트를 적용한 EAGLE-2 기대 수락률 우선 확장, 정확한 Leviathan 확률적 주 경로 + 결정론적 Dirac 잔차 형제 검증, 비연속 트리 채택 시 단일 런치 다중 레이어 KV/탭 압축.
- **제로 DMA `vec4` BF16 `TP=2` AllReduce**: 매핑된 PCIe 호스트 링으로 BF16 패킹 데이터를 직접 전송(Gen3 x4 전송량 절반)하고, 피어 수신·post-norm·잔차 합·다음 pre-norm·`Q8_1` 양자화를 512스레드 `vec4` 단일 커널에 융합.
- **웨이브 포화 `Q4_K` & GQA 커널**: 4행렬 단일 런치 `qkvg`(`M_TILE=32`, 68 SM에서 136 CTA), 융합 `ffn_gate+up+SwiGLU+Q8_1`, 워프 병렬 KV 적재 기반 점유율 인지 `split-K` GQA, `gqa_splitk_reduce_gate_k` 내 `Q8_1` 양자화 직접 융합.

### 3. 공동 설계 동작: KV 캐시 안정성 & 무타임아웃 비동기 실행

<p align="center">
  <img src="assets/codesign-timeline.ko.svg" alt="40스텝 KV 캐시 유지율 및 무타임아웃 비동기 백그라운드 전환 타임라인" width="880"/>
</p>

### 4. 아키텍처 스택 & 하네스 진화 (초기 프로토타입 → `Ferrum v0.10.0`)

| 항목 | 일반 로컬 구성 / 초기 프로토타입 | **Ferrum `v0.10.0`** |
| :--- | :--- | :--- |
| **외부 의존성** | npm / pip / Cargo 패키지 수십~수백 개 | **0 크레이트 / 0 pip 패키지** (`std` + Python 표준 라이브러리) |
| **바이너리/배포 크기** | 수백 MB ~ 수 GB 분리 스택 | **`3.26 MB`** 단일 바이너리 (엔진 + 하네스 + 쉘 + TUI + 인스톨러) |
| **빌드 시 GPU SDK** | CUDA / ROCm / Vulkan 헤더 및 `glslc`/`shaderc` 필수 | **불필요** (런타임 FFI + JIT PTX/HIP + 메모리 내 SPIR-V 1.3) |
| **에이전트 → LLM 호출** | 매 스텝 HTTP/TCP + JSON 직렬화 | **인프로세스 `Arc<ServerState>`** (`ferrum serve` 시 Keep-Alive HTTP/SSE) |
| **동적 `think` 조절** | 시스템 프롬프트 변조 → **KV 프리픽스 100% 무효화** | **0턴 `wire_level` 고정 + 샘플러 레벨 `ThinkingGuard`** (캐시 손실 0%) |
| **멀티슬롯 비평가/서브에이전트** | 단순 BOS 일치로 `slot 0` 핫 캐시 오염 | **`SlotRole::Aux` 친화도**로 실행 중 에이전트 슬롯 100% 보존 |
| **컨텍스트 관리** | 고정 문자수 기준, 절반도 안 써서 조기 압축 | 실측 `chars/tok` 보정 + **72% 히스테리시스 마스킹 / 88% 희소 요약** (**KV 히트 90–96.3%**) |
| **도구 호출 성공률** | 기본 JSON만 허용, 절단 시 즉시 중단 | 다중 포맷 복구(**Qwen XML**, **Muse ATEM**, JSON, Markdown, `</think>` 말미), 재시도·별칭 정규화 |
| **쉘 및 비동기 실행** | 쿼팅 깨짐·긴 명령 타임아웃 에러 중단 | 내장 **`lsh`(`ferrum sh`)**, **소프트 타임아웃 자동 백그라운드 전환**, `[Background Task Completed]` 자동 주입, `wait_any` |
| **원격 SSH 병목** | 단발 SSH 핸드셰이크 (평균 **`217.8 ms`**) | 순수 Rust **`SshMultiplexer`** (**`0.44 ms` 웜**, **`495배`** 가속) + `fast_index.rs` 블룸 필터 & `remote.primary` |
| **품질 & 자기 개선** | 단일 패스 답변, 검증 게이트 없음 | `todo`+`note` 원장, `head:`/`verify:` 게이트, `fact_log` 비평가, `adversarial_probe`, UCB1 + MemRL + RSI(`--evolve`) |
| **실시간 대시보드 RSS** | Python ANSI TUI (`60.7 MB`) | 순수 Rust 4탭 **`ferrum tui`** (**`6.32 MB` WS / `1.37 MB` private**, **`9.6배`** 경량화) |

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

### 3. 서버 + 내장 `FERRUM · STUDIO` TUI + 웹 스튜디오 + `lsh`

```bash
# Ferrum 추론 서버 실행 (Windows: .\examples\start-ferrum-server.ps1 -ModelPath ...)
./examples/start-ferrum-server.sh /path/to/Qwen4-35B-A3B.gguf

# 또는 직접 실행
ferrum serve -m /path/to/Qwen4-35B-A3B.gguf --backend auto --hybrid-auto -c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2

# 순수 Rust 내장 4탭 8패널 실시간 TUI 대시보드 (6.32 MB WS, 스냅샷은 --once)
ferrum tui

# 내장 웹 스튜디오 (에이전트 라우트 활성화 시)
# http://127.0.0.1:8080/ui

# Local-LLM 전용 상태 유지형 쉘 단독 사용
ferrum sh -c "ls && grep -n main rust_backend/src/main.rs | head -5"
```

<p align="center">
  <img src="assets/studio-preview.ko.svg" alt="Ferrum Studio 순수 Rust 4탭 8패널 TUI 대시보드 미리보기" width="880"/>
</p>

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

### 5. GitHub 릴리즈 기반 무중단 OTA 업데이트

모든 릴리즈에는 미리 빌드한 `ferrum-<버전>-<타깃>[.exe]` 바이너리와 `SHA256SUMS` 파일이 포함됩니다. `ferrum ota`는 요청을 끊지 않고 이를 설치합니다.

```bash
ferrum ota check -c ota.json                    # 최신 릴리즈와 설치된 바이너리 비교
ferrum ota apply -c ota.json                    # 1회성: 다운로드 -> 검증 -> 교체 (백업 + 롤백)
ferrum ota daemon -c ota.json --port 8080       # 게이트웨이 + 백엔드 관리, 자동 업데이트
ferrum ota status -c ota.json                   # 상태 파일 + 게이트웨이 실시간 카운터
```

| 단계 | 동작 |
| :--- | :--- |
| **감지** | `poll_interval_s`마다 `/releases/latest`를 확인합니다 (초안·프리릴리즈 제외). |
| **검증** | 플랫폼 바이너리가 `SHA256SUMS`와 일치하고 `--version`이 태그와 같아야 합니다. 해당 플랫폼 바이너리가 없으면 태그 기준으로 소스 빌드합니다. |
| **설치** | 같은 폴더 내 이름 바꾸기로 교체(실행 중인 바이너리도 가능), 시각이 붙은 `.bak-*` 백업, 새 바이너리가 시작하지 못하면 자동 롤백. |
| **대기** | 생성 중인 슬롯, 실행 중인 에이전트 작업·백그라운드 작업이 없고 선택형 `idle_cmd`도 한가하다고 할 때까지 기다립니다. |
| **교체** | 데몬의 게이트웨이가 공개 포트를 맡습니다. 백엔드가 내부 포트에서 재시작하는 동안 새 요청은 **거부되지 않고 대기**하다가 `/health`가 정상이 되는 즉시 처리됩니다. |
| **자기 업그레이드** | 데몬이 리스닝 소켓을 다음 프로세스에 넘겨주므로 게이트웨이 자신도 포트를 닫지 않고 재시작합니다. |

루프백 제어 엔드포인트: `GET /ota/status`, `POST /ota/check`, `POST /ota/reinstall`, `POST /ota/handoff`. 예제 설정(Windows 데몬, Linux 타이머): [examples/ota](examples/ota).

---

## 내부 구조

```mermaid
flowchart TB
    subgraph UX["인터페이스 및 진입점"]
        CLI["ferrum agent / run / sh"]
        TUI["ferrum tui (6.32 MB) & Web Studio (/ui)"]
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

    subgraph Tools["에이전트 전용 도구 (28+ 종)"]
        LSH["llm_shell (lsh): POSIX 내장 18종 + 스필 로그"]
        IDX["fast_index.rs / qh-fast (트라이그램 블룸) & repo_map"]
        SSH["SshMultiplexer (0.44 ms 웜 풀 + 자동 BG)"]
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
| **추론 코어** | `rust_backend/src/main.rs` | 506 | CLI 라우터 (`serve`, `agent`, `tui`, `sh`, `bench`, `install`, `uninstall`, `run`) |
| | `rust_backend/src/server.rs` | 1,863 | 멀티스레드 HTTP/1.1 + SSE 서버, BPE 프리픽스 캐시, `/v1/agent/*`, `/ui`, `ferrum:*` `/metrics` |
| | `rust_backend/src/model.rs` | 4,353 | 멀티 샤드 GGUF 로더, 우선순위 티어링, `qwen4exp`/`muse-glimmer`/`qwen3`/`llama` 포워드 및 DFlash2 트리 스텝 |
| | `rust_backend/src/gguf.rs` | 587 | GGUF v2/v3 파서 및 멀티 샤드 mmap 로더 |
| | `rust_backend/src/kv_cache.rs` | 803 | 레이어별 `KvPool`, `SlotRole` 격리, 링버퍼 SWA, Q8_0/F16 KV 및 재귀 체크포인트 |
| | `rust_backend/src/quant.rs` | 1,058 | 11종 GGUF 양자화 포맷 역양자화 및 내적 연산 |
| | `rust_backend/src/sampler.rs` | 883 | `O(V)` / GPU Top-K, 확률적 DFlash2·Dirac 잔차 트리 검증, 샘플러 레벨 `ThinkingGuard` |
| | `rust_backend/src/tokenizer.rs` | 594 | Qwen4 `tiktoken` BPE, SentencePiece, UTF-16 서로게이트, 특수 토큰 경계 |
| | `rust_backend/src/chat.rs` | 1,530 | 단일 블록 Qwen4 XML & Muse Glimmer ATEM 채팅 템플릿 + 실시간 SSE 분리기 |
| **GPU & 하이브리드** | `rust_backend/src/gpu_stream.rs` | 13,635 | `qwen4exp`·`muse-glimmer` 공용 단일/듀얼 GPU(`TP=2`/`PP=2`) 스트림 엔진 (CUDA `dp4a`·LDS `Q4_K`, 융합 `qkvg`·`split-K` GQA, ROCm `sudot4`, 제로 DMA `vec4` BF16 `TP=2` AR, GPU DFlash2 트리 투기적 디코딩·단일 런치 KV 압축, QSA, SWA 링 KV, MTP·N-gram) |
| | `rust_backend/src/backend_cuda.rs` | 1,813 | 동적 `nvcuda` + `nvrtc`/`nvcc` JIT 드라이버 (Windows/Linux/WSL2, 제로카피 오버플로) |
| | `rust_backend/src/backend_rocm.rs` | 1,396 | 동적 `amdhip64` + `hiprtc` 웨이브-행 GEMV JIT 및 `.hsaco` 디스크 캐시 |
| | `rust_backend/src/backend_vulkan.rs` | 1,025 | 동적 Vulkan 1.2/1.3 컴퓨트 백엔드 (`glslc`/`shaderc` 불필요) |
| | `rust_backend/src/spirv.rs` | 860 | 11종 양자화용 런타임 메모리 내 SPIR-V 1.3 바이트코드 생성기 |
| | `rust_backend/src/backend_cpu.rs` | 491 | AVX2+FMA CPU 스레드풀 (`IQ4_NL`/`IQ4_XS` 32-way LUT, K-quant, DeltaNet) |
| | `rust_backend/src/hybrid.rs` | 508 | GPU+CPU 동시 행/MoE 분할 및 ROCm vs Vulkan `IQ4_XS` 자동 슛아웃 |
| **에이전트 하네스** | `rust_backend/src/agent.rs` | 8,588 | 전체 루프: 원장, `ThinkRouter`, 마스킹/요약, 자동 BG 수신, 게이트, 비평가, RL/RSI, MCP/A2A |
| | `rust_backend/src/agent_tools.rs` | 1,636 | 샌드박스 FS, SSH, SSRF 가드 HTTP, 아카이브, 데이터 질의, BM25 기억, Keep-Alive 클라이언트 |
| | `rust_backend/src/llm_shell.rs` | 2,167 | 상태 유지형 크로스플랫폼 `lsh`(`ferrum sh`), 무스폰 POSIX 내장 18종, 압축기, 스필 로그 |
| | `rust_backend/src/fast_index.rs` | 630 | 인메모리+디스크 캐시 2048비트 트라이그램 블룸 필터, 리터럴 검색, `repo_map`, `symbol_impact` |
| | `rust_backend/src/ssh_mux.rs` | 1,254 | 영속 프레이밍 SSH 멀티플렉서 풀 (`0.44 ms` 웜 RTT, 자동 BG, EOF 자동 복구) |
| | `rust_backend/src/tui.rs` | 3,248 | 4탭 8패널 `FERRUM · STUDIO` 순수 Rust TUI (CJK 폭 정렬, 로그 tail, `6.32 MB` WS) |
| | `rust_backend/src/installer.rs` | 815 | 대화형·CLI 인스톨러/언인스톨러 (`full` vs `backend`, 포트 점검, CSPRNG API Key) |
| | `rust_backend/src/ota.rs` | 2,890 | 릴리즈 기반 OTA: GitHub 릴리즈 감시, `SHA256SUMS`·`--version` 검증, 이름 바꾸기 교체·롤백, 요청 대기 게이트웨이, 소켓 인계 자기 업그레이드 |
| | `rust_backend/src/os.rs` | 1,589 | 헤드리스 플래그, mmap, CSPRNG, UTF-8 콘솔 VT, 서브프로세스 없는 PDH & `/proc` 텔레메트리 |
| **컴패니언** | `harness.py` / `harness_ui.py` | 12.2K / 4.6K | 선택형 Python 3.10+ 표준 라이브러리 하네스, 4탭 SVG 웹 GUI & ANSI TUI |
| | `native/qh_fast.c` / `.rs` | 1.1K / 0.8K | 자동 빌드 무의존성 트라이그램 블룸 필터 + 심볼 테이블 가속기 |

### 지원 모델 및 양자화

- **아키텍처**: `qwen4exp` (**Qwen4-35B-A3B**: 4-스트림 HC, Engram PLE, Gated DeltaNet, QSA 라이트닝 인덱서, top-K MoE, `blk.40` MTP), `qwen3` / `qwen3moe`, `qwen2` / `qwen2moe`, `muse-glimmer` (**Muse-Glimmer-1.0 / 1.5-30B**: 링버퍼 SWA, NORM RoPE + NoPE, QK-Norm, ATEM 채널), `llama` / `mistral`.
- **양자화 11종**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

---

## 에이전트 루프 및 내장 도구

```text
  계획 (todo + note) ──▶ 탐색 (실제 읽기/검색) ──▶ 실행 (원자적 편집 / lsh / 자동 BG)
          ▲                                                 │
          │            ┌── 품질 게이트 (head: + verify:) ◀───┘
          │            ▼         + 실행중 BG & 거짓 no-exec-tool 차단
          └── 보완 ────┴── 적대적 반증 프로브(자동) & fact_log 비평가
                                    │
                                    ▼
                     결론 + RL(UCB1/MemRL) + RSI + SFT/DPO/GRPO 자동 수집
```

| 분류 | 내장 도구 |
| :--- | :--- |
| **원장 · 장기기억** | `todo`, `note`, `memory_append`, `memory_search` (Okapi BM25 + 최신성 + $Q$-효용) |
| **코드 · 파일시스템** | `list_dir`, `find_files`, `read_file`, `grep`, `write_file`, `edit_file`, `multi_edit`, `fs_manage`, `repo_map`, `symbol_impact`, `git`, `git_commit` |
| **쉘 · 비동기 작업** | `llm_shell` (`lsh` / `ferrum sh`), `run_command` (소프트 타임아웃 자동 백그라운드), `bg_process` (`start`/`status`/`logs`/`wait`/`wait_any`/`stop`/`list`, 로컬·원격), `system_info`, `ask_user` |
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
# 순수 Rust 단위 · GPU · HTTP · 에이전트 · SSH mux · 비동기 BG · TUI · 인스톨러 테스트 (40개, 경고 0개)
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
