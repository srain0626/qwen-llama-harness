# qwen-llama-harness (한국어 안내)

[English README](README.md)

**Python 표준 라이브러리만** 사용해 **llama.cpp**에서 구동되는 **Qwen3 / Qwen3.5 / Qwen4**(및 OpenAI 호환 추론 모델)를 실제 코딩·조사 에이전트로 만들어 주는 초경량 하네스입니다.

## 주요 특징

- **외부 의존성 0개**: 단일 파일 코어(`harness.py`, Python 3.10+), 메모리 수십 MB 수준.
- **llama.cpp 자동 감지**: `/health`, `/v1/models`, `/props`를 조회해 모델 ID와 `n_ctx`를 자동 감지합니다(16K / 32K / 65K / 131K+ 대응).
- **실측 토큰 기반 2단계 하이브리드 컨텍스트 관리**:
  - 매 스텝 `usage.prompt_tokens`로 실제 `chars/token` 비율(`1.8~5.0`, 초기 `3.0`)을 자동 보정합니다.
  - **1단계 히스테리시스 배치 관찰 마스킹**(*The Complexity Trap*, [arXiv:2508.21433](https://arxiv.org/abs/2508.21433)): 가용 프롬프트 예산(`n_ctx - max_tokens`)의 약 72% 초과 시 최근 8개 도구 결과를 남기고 오래된 장문 관찰이 6건 이상 모였을 때만 한꺼번에 축약합니다. LLM 호출 없이 llama.cpp KV 프리픽스 캐시를 유지합니다.
  - **2단계 희소 LLM 요약 압축**: 가용 프롬프트 예산의 약 88% 초과 시에만 실행하며, `assistant(tool_calls)`/`tool` 쌍과 원장을 보존하고 비신뢰 데이터 경계 표기를 붙입니다.
- **미마스킹 중복 읽기 생략**: 동일한 SHA-1 내용의 `read_file`/`remote_read` 결과가 아직 컨텍스트에 유지 중이면 중복을 생략합니다(마스킹·압축·파일 수정 후 자동 재열람).
- **품질 게이트 & 평가자(`critic`) 루프**:
  - `todo`(`set`/`add`/`done`/`done_all`) + `note`(`plan`/`hypothesis`/`evidence`/`verify`/`reflect`/`decision`) 원장과 1줄 `[ledger: ...]` 배지.
  - 모드: `strict`(기본: 계획·증거·수정 후 검증·검증 후 반성·todo 완료·critic), `standard`(계획·검증·todo), `fast`(게이트·critic 생략).
  - 하네스가 자동 기록한 `fact_log`(명령·종료코드·`stderr` 여부·MCP/A2A 응답)를 `critic_review`가 원장·초안과 함께 대조합니다.
- **SWE-agent 스타일 편집 안전성**:
  - `.py` 문법 검사(`compile()`) 및 치환 실패 시 `difflib` 유사 구간(줄 번호·유사도)·중복 줄 번호 안내.
  - `stdout`/`[stderr]` 분리 표기, 단어 경계 기반 위험 명령 차단, 따옴표 인지 쉘 체이닝 검사 및 명령 치환(`$(`, `` ` ``) 차단.
  - `git -C <허용경로>`, `--no-pager`, 읽기 전용 서브커맨드 허용.
  - 로그·실시간 출력·상태 JSON·체크포인트 전체 비밀정보 마스킹.
  - Windows 콘솔 창 숨김(헤드리스) 및 OS별 기본 쉘 자동 선택(`fastsh` → `pwsh` → `powershell` / `bash` → `sh`).
- **등급별 스텝 예산 + 진전 판정 자동 재개(v3.3.0)**: 과제를 `scan`(32)/`standard`(64)/`verify`·`fix`(96)로 분류하고(`--tier`·`steps.tier`로 강제 가능), 예산 소진 시 해당 구간에 실제 진전(todo 완료·자격 있는 증거/검증 노트·작업 이벤트)이 있을 때만 최대 `steps.auto_resume_rounds`(기본 3)회 연장합니다. 진전 없는 구간은 토큰을 태우지 않고 중단합니다. 구 `max_steps: 48` 설정은 미설정으로 취급하며(하드 48이 필요하면 `steps.hard_cap`), 그 외 명시 `max_steps`는 연장 없는 하드 캡입니다.
- **증거 필드 강제(v3.3.0)**: `strict`/`standard` 모드에서 최종 답변에 `head: <SHA|n/a>`와 `verify: <명령> => <결과>`가 없거나, 차단/비차단 지적에 재현 프로브·`file:line` 근거가 없으면 품질 게이트가 반려합니다(`quality.evidence_fields`로 끌 수 있음).
- **작업 중 업데이트 무중단 재개(`checkpoint_schema: 2`)**: 매 도구 실행·품질 게이트 반려·`critic` 지적 시마다 마스킹된 전체 대화 `messages`, `read_records`, `seen_calls`, 재시도 횟수, 토큰 보정치를 원자적으로 저장합니다. 도구 호출 도중 재시작돼도 미응답 `tool_calls`를 자동 복구하며, 완료된 체크포인트는 재실행하지 않고 구형 체크포인트도 요약 재개로 호환됩니다.
- **최소 도구 노출**: SSH 원격 도구와 A2A 도구는 설정했을 때만 모델 스키마에 포함되어 작은 모델의 토큰 낭비를 줄입니다.
- **MCP / A2A 지원**: HTTP+SSE 및 stdio MCP 클라이언트, A2A 클라이언트 및 선택 실행 A2A 서버(`ThreadingHTTPServer`, Bearer 상수 시간 인증, 태스크별 체크포인트 격리).

## 빠른 시작

### 1. `llama-server` 실행

```bash
# Linux / macOS
./examples/start-llama-server.sh /path/to/Qwen3.5-35B-A3B.gguf

# Windows PowerShell
.\examples\start-llama-server.ps1 -ModelPath C:\models\Qwen3.5-35B-A3B.gguf
```

### 2. 실행

```bash
# 연결·모델·n_ctx·쉘·MCP 진단
python harness.py --doctor

# 선택: ~/.qwen-harness/config.json 생성
python harness.py --init

# 현재 디렉터리에서 단일 작업 수행
python harness.py "실패하는 테스트를 찾아 원인 분석 후 수정해줘"

# 대화형 REPL 모드
python harness.py --chat

# 빠른 모드 (게이트·critic 생략)
python harness.py --mode fast "src/main.py 구조 요약해줘"

# 선택: 전역 명령어로 설치 (여전히 외부 의존성 0개)
pip install .
```

## 설정 파일

탐색 순서: `--config <경로>` → `./qwen-harness.json` → `~/.qwen-harness/config.json` → 스크립트 폴더 `qwen-harness.json` → 내장 기본값.

- 최소 예제: [config.example.json](config.example.json)
- 전체 옵션 예제(원격 SSH, 읽기 별칭, MCP, A2A, 무거운 명령 래퍼): [examples/config.full.json](examples/config.full.json)
- 프로젝트 규칙/장기기억 예제: [AGENTS.example.md](AGENTS.example.md), [MEMORY.example.md](MEMORY.example.md)

## 어댑터 / 임베딩 API

외부 브리지나 오케스트레이터는 `harness.py`를 포크하지 않고 그대로 불러 쓸 수 있습니다.

- `extra_tools`: `{이름: {"schema": ..., "fn": callable, "mutating": bool}}` 형태로 커스텀 도구 등록(`fact_log`·`parse_text_tool_call` 자동 지원)
- `remote_write_guard`: 원격 쓰기 허용 경로를 세분화하는 선택적 콜백
- `remote.aliases`, `remote.bin_aliases`, `remote.env_file`, `remote.heavy_command_wrapper`, `remote.heavy_commands` 설정 지원

## 테스트

```bash
python -m unittest discover -s tests -v
```

모의 `llama-server` 종단 간 실행, 실제 stdio MCP 연동, A2A 인증/오류 처리, 토큰 예산 자동 스케일링·히스테리시스 마스킹, 체크포인트 게이트 보존, 표준 라이브러리 전용 여부 및 개인정보·내부 정보 미포함 감사를 포함합니다.

## 라이선스

[MIT](LICENSE)
