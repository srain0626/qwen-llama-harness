# qwen-llama-harness (한국어 안내)

[English README](README.md)

**Python 표준 라이브러리만**(및 외부 크레이트 0개 순수 Rust `std`)을 사용해 **llama.cpp** 또는 자체 **`ferrum`** 백엔드에서 구동되는 **Qwen3 / Qwen3.5 / Qwen4**와 **Meta Muse Glimmer (`Muse-Glimmer-1.0` / `Muse-Glimmer-1.5-30B`)**(및 OpenAI 호환 추론 모델)를 실제 코딩·조사 에이전트로 만들어 주는 초경량 하네스입니다.

## 주요 특징

- **외부 의존성 0개**: 단일 파일 코어(`harness.py`, Python 3.10+) + 외부 크레이트 0개 순수 Rust `ferrum` 단일 바이너리(약 `2 MB`, `std` 전용), 메모리 수십 MB 수준.
- **v3.18.0 / `ferrum 0.6.0` — 백엔드·하네스 단일 바이너리 통합 · 최적화 · 인스톨러**:
  - **무HTTP 인프로세스 통합 실행(Python 불필요)**: `ferrum agent -m <model.gguf> "<작업>"`으로 모델을 직접 메모리에 로드해 HTTP/TCP 직렬화 오버헤드 0으로 에이전트 루프를 실행합니다. `ferrum serve`는 `/v1/agent/run`, `/v1/agent/status`, 내장 웹 대시보드 `/ui`를 함께 제공하며, 백엔드 전용 모드(`--no-agent`)에서는 cleanly 비활성화됩니다.
  - **순수 Rust 기능 완전 이식**: 맥락형 UCB1 전술 밴딧(`rl_policy.json`), MemRL $Q$-값 에피소딕 은행(`episodic_memory.json`), 온라인 RSI 규칙 진화(`evolved_rules.json`·`--evolve`), 적대적 반증 프로브(`adversarial_probe`), `--export-dataset`(`openai-sft`/`sharegpt`/`dpo`/`grpo`), `--report`, 순수 Rust 대시보드(`ferrum tui` / `ferrum dash` / `--once`).
  - **백엔드 맞춤형 하네스 공동 최적화**: 시스템+도구 영역 BPE 프리픽스 토큰 캐시(특수 토큰 경계 100% 일치), `SlotRole`(`main`/`aux`) 멀티슬롯 격리로 `critic`/`probe`/하위 에이전트 호출 시 `slot 0` 핫 KV 캐시 100% 보존, 로컬호스트 HTTP/1.1 Keep-Alive 소켓 재사용, `ferrum_telemetry` 기반 Qwen4 Gated DeltaNet **체크포인트 정렬 관찰 마스킹**(`observe_mask_aligned`).
  - **크로스플랫폼 대화형/CLI 인스톨러(`install.ps1` / `install.sh` / `ferrum install` / `ferrum uninstall`)**: **백엔드+하네스 통합(`full`) vs 백엔드 전용(`backend`)** 선택, 바인드 호스트·**서버 포트** 선택(실시간 포트 점유 검사 및 빈 포트 추천), **OS CSPRNG API Key 자동 생성**(`fk-<40 hex>`, `BCryptGenRandom`/`/dev/urandom`, `api-key.txt` `0600` 권한 저장 및 `--api-key-file` 전달로 명령줄·로그 비밀정보 노출 원천 차단), 사용자 `PATH` 등록/제거 지원.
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
  - `stdout`/`[stderr]` 분리 표기, 기본 전체 명령 허용(`allow_all_commands: true`, `v3.8.1` — 쉘 파이프·리다이렉션·명령 치환·모든 `git` 서브커맨드/플래그 허용; 다중 원소 `argv`는 쉘 파싱 없이 직접 실행해 공백·`|`·정규식 손상 방지). 제한 화이트리스트가 필요하면 `"allow_all_commands": false`로 전환할 수 있습니다.
  - `git -C <허용경로>`, `--no-pager`, 읽기 전용 서브커맨드 허용.
  - 로그·실시간 출력·상태 JSON·체크포인트 전체 비밀정보 마스킹.
  - Windows 콘솔 창 숨김(헤드리스) 및 기본 로컬 쉘 **`lsh`**(`llm_shell` / `ferrum sh` — Windows/Linux 동일 POSIX 문법·세션 상태 유지; 명시 설정 시 `powershell`/`pwsh`/`cmd`/`bash`/`sh`/`direct`).
- **v3.17.0 / `ferrum 0.5.1` — `no-exec-tool` 근본 해결 · Local-LLM 전용 쉘(`llm_shell` / `ferrum sh`) · 단독 에이전트 기본 도구 25+ 확장**:
  - **Qwen4 단일 `<|im_start|>system` 병합(`chat.rs`)**: `Reasoning effort`, 시스템 프롬프트, `<tools>` 블록을 단일 `<|im_start|>system` 턴으로 통합해 `<tools>` 가림 및 도구 미인지 환각 차단.
  - **`no-exec-tool` 오탐 방지 & PL2 헤더 지원**: 쉘 내장어(`ls`/`cd`/`cat`/`grep` 등) 직접 실행 실패 방지, 시스템 프롬프트 `[Execution & Standalone Tools]` 명시, 채널 `context` 비신뢰 과거 이력 경계 라벨, `quality_gaps` 거짓 `no-exec-tool` 반려 가드, `evidence_field_gaps` 상단 18줄 + 하단 24줄 검사(코드 펜스 제외).
  - **Local-LLM 최적화 쉘 `llm_shell` / `ferrum sh`(`llm_shell.rs`, Python `LlmShell`)**: 세션 `cwd`·`env`·`$?` 유지, `;`/`&&`/`||`/`|`/`>`/`>>`/`<`/`2>&1` 및 문장별 지연 `$VAR` 확장(PowerShell `$env:` 호환), 무스폰 POSIX 내장 명령(`cd`, `pwd`, `export`, `source .env`, `ls`, `cat -n file:s:e`, `head`, `tail`, `wc`, `grep`, `find`, `jq`, `diff`, `sha256sum`, `stat`, `which`, `mkdir`, `cp`, `mv`, `rm`), ANSI/반복줄 압축 + 대용량 로그 스필(`.qwen-harness/shell-out/cmd-<N>.log`), `[lsh exit=<code> | cwd=<rel> | <ms>ms]` 메타 푸터.
  - **단독 에이전트 기본 도구 9종 추가 + 순수 Rust `delegate_subtasks` 패리티**: `find_files`, `multi_edit`(트랜잭션 원자적 편집), `fs_manage`, `bg_process`(백그라운드 잡 + 종료 시 자동 회수), `http_request`(SSRF 가드), `archive_tool`(Zip-Slip/Tar-Slip·폭탄 방어), `data_query`(JSON/JSONL/CSV 질의), `system_info`(비밀 env 필터링), `ask_user`(비대화형 자율 폴백).
- **등급별 스텝 예산 + 진전 판정 자동 재개(v3.3.0)**: 과제를 `scan`(32)/`standard`(64)/`verify`·`fix`(96)로 분류하고(`--tier`·`steps.tier`로 강제 가능), 예산 소진 시 해당 구간에 실제 진전(todo 완료·자격 있는 증거/검증 노트·작업 이벤트)이 있을 때만 최대 `steps.auto_resume_rounds`(기본 3)회 연장합니다. 진전 없는 구간은 토큰을 태우지 않고 중단합니다. 구 `max_steps: 48` 설정은 미설정으로 취급하며(하드 48이 필요하면 `steps.hard_cap`), 그 외 명시 `max_steps`는 연장 없는 하드 캡입니다.
- **증거 필드 강제(v3.3.0)**: `strict`/`standard` 모드에서 최종 답변에 `head: <SHA|n/a>`와 `verify: <명령> => <결과>`가 없거나, 차단/비차단 지적에 재현 프로브·`file:line` 근거가 없으면 품질 게이트가 반려합니다(`quality.evidence_fields`로 끌 수 있음).
- **적대적 PR 리뷰 모드 & 계층형 `fact_log`(v3.4.0)**: 리뷰·감사 프롬프트(또는 `--adversarial`, `quality.adversarial_review`)에서 5-벡터 차분 감사 프로토콜이 켜져 `strict` 모드에 `note(kind='hypothesis')` 제출, `git grep -E/-F` + 양성 대조군 확인, 재현기 충실도 검증을 강제합니다. `fact_log`를 최대 240건(`(xN)` 중복 병합)으로 확장하고 선두·중간 앵커·말미 계층 요약을 `critic_review`에 전달합니다. 스크래치 프로브 파일 쓰기는 `head: n/a` 오탐에서 제외(`last_repo_mutation_step`)했고, `0건`/`전건 RESOLVED` 요약 줄도 정확히 구분합니다.
- **내부 강화 학습 & 재귀적 자기 개선(v3.4.0)**:
  - **내부 강화 학습**(표준 라이브러리만, 추가 LLM 호출 0회): 밀집 에피소드 보상(`compute_episode_reward`), 맥락형 UCB1 추론 전술 밴딧(`rl_policy.json`), *MemRL* 2단계 $Q$-값 에피소딕 경험 은행(`episodic_memory.json`) 및 TD 역전파 업데이트.
  - **재귀적 자기 개선(RSI)**: 온라인 다윈식 규칙 진화(`evolved_rules.json`)가 실제 도구·게이트·비평가 마찰에서 안전 검증을 통과한 규칙을 추출하고, 보상 기반 적합도 갱신·저적합 규칙 도태·`rule_archive.jsonl` 계보 보존을 수행합니다. `--evolve`(또는 `--chat`의 `/evolve`, `learning.auto_llm_evolve: true`)로 LLM 메타 최적화를 실행합니다.
- **도구 호출 성공률 강화(v3.4.0)**: Qwen XML `<tool_call><function=...>`, 평탄 JSON, 빈 응답 시 추론 영역 말미 누출 도구 호출을 자동 복구하고, 인자 별칭 정규화·연속 파싱 실패 리셋·`todo(set)` 완료 상태 보존 및 `indices` 일괄 완료를 지원합니다. 안전한 읽기 전용 `git`(`--git-dir`, 표시 전용 `-c`, `for-each-ref`, `range-diff`, `describe`, `shortlog`, `cherry`, `name-rev`, `remote -v`/`show`), ACI 및 `git grep` 베어/BRE 복구 힌트, 읽기 전용 명령 중복 생략, 3연속 오류 `[Reasoning Pivot]`, 태스크별 체크포인트 격리(`checkpoints/ckpt-<id>.json`)를 추가했습니다.
- **자율 KV-인지 하위 에이전트(v3.4.0)**:
  - `delegate_subtasks`: 최대 4개의 읽기·프로브 전용 하위 에이전트(`read_file`/`grep`/읽기 전용 `git`/`python -c` 인라인 프로브만 허용, 수정·재귀 위임 차단)를 띄워 핵심 요약만 부모에게 반환합니다. `llama-server` `/props`의 `total_slots`와 부모 KV 여유(`kv_headroom_ratio`, 기본 `0.60`)를 자동 감지해 `total_slots >= 2`이고 여유가 있으면 `ThreadPoolExecutor` **병렬**, `-np 1`이거나 KV 점유가 높으면 컨텍스트 격리 **순차**로 자동 전환합니다.
  - **도구 장착형 적대적 반증 하위 에이전트**(`subagents.adversarial_probe: "auto"`): 적대적 리뷰·감사 과제의 최종 결론 직전 하네스가 자체 판단으로 1회 자동 기동해 실제 파일·명령으로 초안의 핵심 주장과 `0건` 검색을 직접 반증합니다.
- **코드베이스 인덱싱 & 장기기억 2.0(v3.4.0)**:
  - `repo_map`(표준 라이브러리 `ast` + Rust/TS/JS/Go/C/C++/Java/Kotlin/Lean 시그니처 스캐너, 커밋 SHA/mtime 기준 `repo_index.json` 캐싱) 및 `symbol_impact`(로컬·원격·베어 git 레포 및 `base_rev..rev` diff 기반 정의/연관 테스트/호출자 분류 추적).
  - 장기기억 2.0: Okapi BM25 + 태그 + 최신성 + $Q$-효용 하이브리드 검색(`memory_index.json`), 중복 날짜 정리·비밀정보 차단·유사 항목 병합이 적용된 `memory_append`, `MEMORY.md`/에피소딕/진화 규칙 통합 검색 `memory_search`, 고보상 결정 자동 재활용, `--evolve`(`/evolve`) 시 자동 중복 병합·저효용 아카이브.
- **네이티브 검색 가속 & 영속 SSH 멀티플렉서(v3.5.0)**:
  - 이중 소스 무의존성 네이티브 바이너리 `qh-fast`(`native/qh_fast.c` 이식형 C11 + `native/qh_fast.rs` 외부 크레이트 0개 Rust 2021 `std`): Linux/macOS/Windows에서 `gcc`/`cc`/`clang` 또는 `rustc`로 자동 빌드·캐시(`<state_dir>/bin/` 및 원격 `~/.cache/qwen-harness/`)하며, 256바이트 ASCII 소문자 트라이그램 블룸 필터와 심볼 테이블로 `query`/`candidates`/`symbols`/`impact`를 가속합니다.
  - 검색 라우터(`search.native_helper`, `search.prefer_rg`, `search.git_threads`): `qh-fast` → `rg --max-filesize 2M`(블룸 `candidates` 사전 필터 연동) / `fd`·`fdfind` → `git grep --threads=8`(베어 git 레포·특정 리비전) → Python 폴백 순으로 자동 선택합니다.
  - 크로스플랫폼 바이트 길이 프레이밍 `SshMultiplexer`(`remote.multiplex`, `remote.mux_pool_size`, `remote.mux_idle_s`, `remote.native_helper`): Windows OpenSSH `ControlMaster` 미동작 문제를 우회해 Linux/macOS/Windows 모두에서 매 호출 SSH 핸드셰이크 병목을 제거합니다. `read`/`write`/`edit`는 자식 프로세스 없이 인프로세스로 처리하고, `symbols`/`impact`(`base_rev..rev` diff 추출 포함)는 단일 왕복(RTT)으로 실행하며, 자식 `stdin` 격리·EOF 1회 자동 재시도·단발 SSH 폴백을 지원합니다.
  - `--doctor`에서 로컬 검색 도구(`native`/`rg`/`fd`/`ctags`)와 원격 SSH mux 콜드/웜 RTT, 원격 `qh-fast` 상태를 함께 점검합니다.
- **에이전트 전용 이중 계층 헤드리스 웹 브라우저(v3.6.0)**:
  - **유휴 자원 0(`0 MB`, 프로세스 0개)**: `web_search`/`web_browse` 첫 호출 시에만 지연 초기화됩니다.
  - **1계층(`MicroEngine`, 기본, 100% Python 표준 라이브러리)**: 쿠키·압축 폭탄 방어·인코딩 감지 HTTP/HTTPS 클라이언트 + 시맨틱 Markdown 및 번호형 상호작용 DOM 증류기(`[1]..[N]` 링크/입력/버튼/폼 ref, `#`~`####` 목차 오프셋, 코드 블록·표, 리더 모드 노이즈 제거, JSON 및 RSS/Atom XML 지원).
  - **2계층(`_LazyCdpEngine`, 필요 시에만 기동되는 JS 헤드리스 렌더러)**: 표준 라이브러리 RFC 6455 WebSocket + CDP 클라이언트로 시스템 Edge/Chrome/Chromium(`--headless=new`, 이미지 비활성, V8 128MB 상한, `file://` 차단, Windows `SW_HIDE`)을 제어합니다. `js=true`, JS 전용 버튼 클릭, `auto`의 미렌더링 SPA 감지 시에만 기동하며, `data-qh-ref`로 라이브 DOM과 `[ref]` 번호를 정확히 일치시킵니다. `web.cdp_idle_s`(기본 45초) 유휴 시 `Browser.close` → 프로세스 종료 → 임시 프로필 삭제까지 자동 수행해 다시 `0 MB`로 복귀합니다.
  - **최소 2개 도구 ACI**: `web_search`(`TAVILY_API_KEY` 설정 시 **Tavily** `POST /search` 우선 사용 — `depth`/`topic`/`time_range`/`include_domains`/`exclude_domains` 지원, 미설정 시 DDG Lite + Wikipedia/GitHub/HN/StackOverflow 자동 폴백, 선택적 `web.search_url`) 및 `web_browse`(`open`/`extract`/`next`/`prev`/`find`/`links`/`click`/`fill`/`submit`/`back`/`status`/`close`, `Tavily /extract` 마크다운 추출·`basic`→`advanced` 자동 재시도·HTTP `403`/`429` 자동 폴백 지원). 검색 결과가 `[1]..[N]` ref로 저장되어 바로 `web_browse(action='open'|'extract', ref=1)`로 열람 가능합니다. 읽기 전용 하위 에이전트에서도 검색·열람·추출 가능(`action='submit'` 차단).
  - **보안 가드**: 모든 리다이렉트 홉·CDP 탐색에서 사설망/루프백/링크로컬 메타데이터(`169.254.0.0/16`)/CGNAT(`100.64.0.0/10`) SSRF 차단, `tvly-*` 키 자동 마스킹, 모든 응답에 비신뢰 웹 콘텐츠 경계 헤더 부착. (`v3.6.1`에서 휴리스틱 안티봇/CAPTCHA 차단 가드 제거 — 실제 HTTP 상태와 페이지 내용을 그대로 반환)
- **도구 호출 절단 복구(`v3.10.0`)**: 토큰 상한 절단으로 도구 호출 파싱이 실패해 서버가 HTTP 400/500을 반환하면, 중단 대신 짧은 인자 지시와 함께 재시도합니다(기본 2회, `quality.tool_parse_retries`). 과대 인라인 명령(`quality.max_inline_command_chars`, 기본 6000자)은 파일로 쓰라는 안내와 함께 차단합니다.
- **KV 캐시 보존형 `think` 자동 라우팅(`v3.11.0`)**:
  - 기본 `"think": "auto"`로 별도 라우터 LLM 호출 없이(`< 0.05 ms`) 호출별 추론 강도를 조절합니다. 스탠드얼론에서 명시적으로 고정(`--think off|low|med|high|xhigh`, `--chat`의 `/think`, 설정·TUI/GUI)하면 고정 값을 유지합니다. 상위 에이전트가 본문/헤더 앞 16줄에 `think=high`, 범위(`think=low..high`, `think_floor`/`think_ceiling`), `think_budget`을 지정하면 이를 준수합니다.
  - **2계층 KV 보호**: `/props` `chat_template_caps`를 감지해 지원되지 않는 노력 수준(예: Qwen4의 `medium`) 전송 오류를 방지합니다. `think_policy.kv_switch_max_tokens`(기본 `1800`) 이상에서는 네이티브 `reasoning_effort` 프리픽스를 앵커에 고정해 KV 캐시 전량 무효화를 막고, 루틴 단계만 송신 복사본 말미에 일회성 `[Cognitive Pace: ...]` 힌트를 붙입니다. 오류·품질 게이트/비평가 반려·적대적 리뷰·최종 합성 단계는 자동으로 `high`/`xhigh`로 상향합니다.
  - `<state_dir>/think-policy.jsonl`과 `think-stats.json`에 기록·보수적 학습(표본 `n >= 8`, 보상 상승, 완료율 하락 방지)을 수행합니다.
- **파인튜닝 데이터셋 자동 수집 및 내보내기(`v3.11.0`)**:
  - 마스킹·중복 생략 이전의 원본 도구 출력과 `reasoning_content`를 포함한 멀티턴 궤적(`trajectories_sft.jsonl`, `gold`/`silver`/`rejected`, `skill_tags`), 오류·파싱·게이트·비평가 복구 DPO 쌍(`preference_dpo.jsonl`), 중복 제거 검증형 GRPO 프롬프트(`grpo_prompts.jsonl`)를 `<metrics_dir>/finetune`에 자동 저장합니다(비밀정보 자동 마스킹).
  - `python harness.py --export-dataset ./export [--dataset-format all|openai-sft|sharegpt|dpo|grpo] [--min-reward 0.35] [--only-gold] [--strip-reasoning]`로 Unsloth/TRL OpenAI JSONL, LLaMA-Factory ShareGPT JSONL + `dataset_info.json`, DPO, GRPO 형식으로 내보낼 수 있습니다(GUI·TUI 통계 탭 지원).
- **플러그형 추론 백엔드 인터페이스(`v3.11.0`)**:
  - `InferenceBackend` 및 `BackendCapabilities`로 `llama.cpp` 의존성을 분리했습니다(`backend.provider`: `"llama.cpp"`, `"ferrum"`, `"openai-compat"`, `"custom"` 모듈 로더 및 `register_backend()`).
- **`ferrum` — 외부 크레이트 0개 순수 Rust CUDA/ROCm/Vulkan/CPU 하이브리드 자체 백엔드(`v3.12.0`~`v3.17.0`, `ferrum 0.5.0`)**:
  - `rust_backend/`에 위치한 무의존성(`std` 전용, ~`1.9 MB` 스트립 바이너리) 추론 엔진 및 `llama.cpp` 호환 HTTP/SSE 서버(`/health`, `/v1/models`, `/props`, `/slots`, `/metrics`, `/tokenize`, `/detokenize`, `/v1/completions`, `/v1/chat/completions`)입니다.
  - **동적 NVIDIA CUDA (`nvcuda.dll`/`libcuda.so.1` + `nvrtc`/`nvcc`, `ferrum 0.5.0`)**: 컴파일 시 CUDA SDK 없이 실행 시 CUDA Driver API(Windows, Linux, WSL2 `/usr/lib/wsl/lib/libcuda.so.1`)와 `nvrtc` + `nvrtc-builtins`(시스템 CUDA 11~13 `bin\x64`, Conda, Python `site-packages/nvidia/cuda_nvrtc` 휠 및 `nvcc --ptx` 폴백)를 자동 탐색해 감지된 `sm_XX` 아키텍처용 헤더 없는 CUDA C++ 커널(`.cubin`/`.ptx` 캐시 및 상위 GPU용 PTX 스텝다운 호환)을 JIT 컴파일합니다. 11종 전체 양자화 GEMV(`cu_u32x2`/`cu_f32x4` 벡터 로드 + 공유 메모리 LUT)와 인라인 PTX 하드웨어 **`dp4a.s32.s32` / `dp4a.u32.s32`** 기반 60개 커널 단일 스트림 `qwen4exp` 엔진(`CU_MEMHOSTALLOC_DEVICEMAP` 제로카피 오버플로, 통합 페이징 KV, QSA 라이트닝 인덱서, MTP 추측 디코딩)을 모두 지원합니다.
  - **동적 ROCm/HIP (`amdhip64` + `hiprtc`)**: 컴파일 시 SDK 없이 실행 시 감지한 `gfx*` 아키텍처에 맞춰 배리어 없는 웨이브-행(`128`스레드 블록당 `4`행, `#pragma unroll`, `hipHostMallocMapped` 제로카피 스테이징 기본 + `FERRUM_ROCM_MAPPED=0` VRAM DMA 폴백, `max_y = 262144`) 양자화 GEMV 커널을 JIT 컴파일하고 `.hsaco`로 캐시합니다.
  - **순수 Rust Vulkan 1.2/1.3 (`vulkan-1.dll`/`libvulkan.so.1`)**: `glslc`/`shaderc` 없이 메모리에서 직접 **SPIR-V 1.3 바이트코드**(`F32`/`F16`/`BF16`/`Q4_0`/`Q4_1`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS`)를 생성하고 서브블록 병렬 리덕션(블록당 4/16스레드, `max_y = 262144`)으로 실행합니다.
  - **GPU + CPU 동시 연산 & 자동 백엔드 슛아웃**: 비동기 GPU 스트림/`VkFence`와 AVX2+FMA CPU 스레드풀(`IQ4_NL`/`IQ4_XS` `_mm256_shuffle_epi8` LUT, `Q4_K`/`Q5_K`/`Q6_K`, Gated DeltaNet 벡터화)이 밀집 행 분할(`--hybrid-auto`/`--cpu-gpu-split F`) 및 MoE 전문가 분할(`--n-cpu-moe N`, `--vram-reserve-mb N`, `-ot PATTERN=CPU|GPU`)을 병렬로 수행합니다. `--backend auto`에서 ROCm과 Vulkan이 모두 탐지되면 `IQ4_XS` 슛아웃을 수행해 더 빠른 백엔드를 자동 선택합니다.
  - **정확한 `qwen4exp` 호환 & MTP(`v3.13.0`)**: `llama`/`mistral`, `qwen2`/`qwen2moe`, `qwen3`/`qwen3moe`, 정확한 `Qwen4-35B-A3B`(`qwen4exp`: `down_inject`/`output_hc` 4-스트림 HC, CPU mmap Engram PLE XOR n-gram 해시 + 확장 깊이별 인과 conv, `attn_qkv_gate`/`ssm_beta_alpha` Gated DeltaNet, IMRoPE + sigmoid-gated GQA, 재귀 레이어 KV를 생략해 ~75% KV RAM을 절감하는 레이어별 `KvPool`, top-K MoE + 공유 전문가, `blk.40.nextn` MTP 드래프팅), 멀티 샤드 GGUF v2/v3, 멀티 슬롯 `-np`/`-kvu` LCP 프리픽스 재사용, N-gram 폴백 추측 디코딩을 지원합니다. `/props`에 `supports_per_request_thinking_budget: true` 및 `kv_prefix_mutates_on_effort_change: false`를 알리고 샘플러 단계에서 `</think>`를 주입해 사고 예산을 바꿔도 KV 캐시가 유지됩니다.
  - **단일 스트림 ROCm/HIP `qwen4exp` 엔진(`ferrum 0.3.0`, `v3.14.0`)**: `rust_backend/src/rocm_qwen4.rs`는 40개 트렁크 레이어와 `blk.40` MTP를 하나의 끊기지 않는 HIP 스트림에서 실행합니다. RDNA3/4(`gfx11*`/`gfx12*`) 하드웨어 `sudot4`(`__builtin_amdgcn_sudot4`)와 이식성 `dp4a` 폴백, GPU 내 `Q8_1` 활성화 양자화, 우선순위 기반 VRAM 적재 + MoE 전문가 제로카피 `HIP_HOST_MALLOC_MAPPED` PCIe 5.0 오버플로, 비겹침 GPU 스크래치 아레나, CSR 고유 전문가 배치 MoE(`B_TILE=8`, `FERRUM_MOE_GZ`), 퓨전 `HC-Q8_1`, 레지스터 상주 VGPR Gated DeltaNet, GPU `Q8_0`/`F16` KV 캐시 + split-K Flash-Decoding, KV 전용 MTP 프리필/리프레시 + 무동기 2-드래프트 GPU 체이닝 및 `B=3` 배치 검증(`snap_bufs[2]` 롤백), 무지연 매핑 `N-1` 재귀 프리픽스 체크포인트를 지원합니다. `Qwen4-35B-A3B-UD-IQ4_XS`(`AMD Radeon RX 9070 XT 16 GB gfx1201, ROCm 7.2, PCIe 5.0 x16`) 연속 비교 측정에서 `llama.cpp`(`llama-server` Vulkan, `-c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2`)를 전 구간 총 시간·프리필·웜/장문 생성에서 앞섰습니다:
    | 워크로드 (`temp=0`, thinking off) | 항목 | `llama.exe` (Vulkan, `65K`) | `ferrum 0.3.0` (ROCm, `16K`) | `ferrum 0.3.0` (ROCm, `65K`) |
    | --- | --- | ---: | ---: | ---: |
    | 단문 콜드 (`24–34 tok`, `gen=64`) | wall / `pp` / `tg` | `1.492s` / `82.6 t/s` (`411.5ms`) / `59.4 t/s` | `1.431s` / `135.8 t/s` (`176.7ms`) / `54.9 t/s` | `1.433s` / `135.0 t/s` (`177.8ms`) / `55.1 t/s` |
    | 단문 웜 (프리픽스 재사용) | wall / `pp` / `tg` | `0.971s` / `59.0ms` (`cache_n=30`) / `71.9 t/s` | `0.888s` / `21.2ms` (`cache_n=23`) / `77.8 t/s` | `0.929s` / `22.1ms` (`cache_n=23`) / `74.1 t/s` |
    | 장문 콜드 (`249–252 tok`, `gen=128`) | wall / `pp` / `tg` | `3.588s` / `171.7 t/s` (`1450.4ms`) / `59.7 t/s` | `3.333s` / `189.0 t/s` (`1333.3ms`) / `66.0 t/s` | `3.412s` / `184.6 t/s` (`1365.0ms`) / `64.1 t/s` |
    | 장문 웜 (프리픽스 재사용) | wall / `pp` / `tg` | `1.897s` / `56.1ms` (`cache_n=245`) / `69.1 t/s` | `1.808s` / `26.2ms` (`cache_n=251`) / `73.6 t/s` | `1.886s` / `27.0ms` (`cache_n=251`) / `70.6 t/s` |
    모델 로딩은 `36.2s`(`ferrum 0.2.0`)에서 `12.2s`(`16K`) / `13.1s`(`65K`)로 단축됐습니다. 같은 세션의 피크 클럭 구간에서는 `pp 387–392 t/s`(`643–651ms`), `tg 89.7 t/s`(`2.129s` wall)까지 기록했습니다.
  - **실운영 `llama-server` 호환(`ferrum 0.3.1`, `v3.14.1`)**: `temperature > 0`(`0.6`) 무손실 확률적 MTP 추측 샘플링(Leviathan et al. 2023) 및 `O(V)` top-K 샘플러, 공식 Qwen4 XML 도구/사고 템플릿(`<|im_start|>tool`, `<function=...><parameter=...>`, `--no-reasoning-preserve`), `stream_options.include_usage`를 포함한 실시간 SSE `delta.reasoning_content` / `delta.content` / `delta.tool_calls` 분리, 쉼표 다중 `--alias`, `llama-server` 호환 `/slots`·로그 포맷, `harness_ui.py` `ferrum` 프로세스 모니터링(Windows PDH 및 Linux `/proc`)을 지원합니다.
  - **`O(1)` 64K QSA 라이트닝 인덱서, 통합 페이징 KV & GPU Top-K(`ferrum 0.4.0`, `v3.16.0`)**: 실제 통합 페이징 KV 풀(`-kvu`, 256토큰 페이지 + 34바이트 `Q8_0` 블록 + 유휴 슬롯 꼬리 페이지 LRU 퇴거로 약 `792 MiB` VRAM과 `1.58 GiB` 미사용 호스트 RAM을 회수해 추가 MoE 레이어를 VRAM에 적재), 10개 트렁크 어텐션 레이어 및 `blk.40` MTP 전체에 적용된 정확한 GPU QSA 라이트닝 인덱서(`kpool=4`, `top_k=2048`로 64K 장문에서도 평탄한 `O(1)` 어텐션 유지), `8:1` GQA 공유 KV 더블버퍼 LDS Split-K Flash-Attention(디코드 `split_k=16` / 프리필 `split_k=4` + `q4_gemm_bf16_b8`), `temp > 0`에서 `3 MB` 로짓 복사 대신 `480 B`만 매핑 전달하는 단일 동기화 GPU 정확 Top-K(`K <= 64`), 멀티스레드 병렬 프리필 임베딩/PLE 역양자화, 정확한 Qwen4 `tiktoken` BPE 프리토크나이저(`<function`, `<parameter`, `_exec`, 단일 숫자 `\p{N}`, UTF-16 서로게이트 쌍)를 지원합니다.
  - **Meta Muse Glimmer (`muse-glimmer` / `Muse-Glimmer-1.0` & `Muse-Glimmer-1.5-30B`) 전용 최적화(`ferrum 0.5.1`, `v3.18.0`)**:
    - **추론 백엔드(`ferrum`)**: `muse-glimmer` GGUF 아키텍처 네이티브 지원(`16:1` / `32:2` GQA, `head_dim = 128`, `rope_theta = 500,000`, 최대 1M 컨텍스트), **링버퍼 슬라이딩 윈도우 어텐션(Ring-Buffer SWA) KV 캐시**(52층 중 39개 SWA 레이어에 `W = 2048`, `ring_cap = min(2W, n_ctx) = 4096` 원형 버퍼를 적용해 64K~1M 장문 KV 메모리를 약 70~75% 절감하고 SWA 디코드 연산량을 $O(1)$ 2,048 토큰으로 고정하면서 멀티턴 LCP 되감기 시 최대 `2,048` 토큰까지 덮어쓰기 오염 완벽 방지), SWA 레이어 선택적 인터리브 **NORM RoPE** + 전역 풀 어텐션 레이어 **NoPE**, QK-Norm(`attn_q_norm`/`attn_k_norm`), 이중 포스트 정규화(`attn_post_norm`/`ffn_post_norm`), 퓨전 `ffn_gate_up` SwiGLU, 채널 분리 추론(`<|start|>assistant to=self<|message|>...<|eom|>`) 및 ATEM(`<atem:tools>` / `<atem:function_calls>`) 네이티브 채팅 템플릿·실시간 `ChatSseSplitter`, `<|eom|>`(채널 경계, 절대 생성 중단 금지) vs `<|eot|>`(턴 종료) 정지 토큰 분리, 예산 도달 시 `<|eom|><|start|>assistant `를 주입하는 KV-불변 `ThinkingGuard`, 4단계 추론 강도(`low`/`medium`/`high`/`xhigh`) `/props` 광고를 지원합니다.
    - **에이전트 하네스(`ferrum agent` & `harness.py` / `harness_ui.py`)**: 병렬 ATEM `<atem:invoke name="..."><atem:parameter name="...">` 파서(추론 스트림 누출 복구 및 멀티라인 코드 들여쓰기 보존 포함), 점 표기 ATEM 도구 별칭 정규화(`bash.exec` → `run_command`, `file.edit` → `edit_file`, `file.read` → `read_file` 등), `to=self` `<|eom|>` 채널 추론 추출, `<|start|>system`의 `Reasoning strength`가 작업 도중 바뀌어 KV 캐시가 깨지지 않도록 0턴 즉시 고정하는 KV-불변 `ThinkRouter` 앵커링, Meta 권장 샘플링 자동 보정(기본값 미변경 시 `temp = 1.0`, `top_p = 0.95`, `top_k = 64`), **DFlash / DFlash-2** 추측 디코딩 설정(`backend.draft_model_path`, `backend.spec_type`: `auto` / `draft-mtp` / `draft-dflash` / `draft-dflash2`)을 지원합니다.
  - **속도 변동(지터·스톨) 제거 및 멀티슬롯 KV 안정화(`ferrum 0.5.2`, `v3.18.1`)**: 작업 중 25~45초간 멈추던 전체 재프리필 스톨과 구간별 `t/s` 급등락을 5중 최적화로 해결했습니다: (1) 시스템 프롬프트에 추론 강도가 삽입되는 `Qwen4`/`Qwen3.5`/`Muse Glimmer`에서 `kv_prefix_mutates_on_effort_change: true` + `supports_per_request_thinking_budget: true`를 함께 적용해 `wire_level`을 0턴에 고정하고 스텝별 사고 길이는 `ThinkingGuard`(`reasoning_budget`)로만 제어하여 KV 프리픽스 무효화 0% 달성, (2) 멀티슬롯(`-np 2+`) `KvPool::acquire_slot`에서 32토큰 미만의 단순 BOS 헤더 일치로 기존 대화 슬롯(`>=128` 토큰)을 덮어쓰지 않고 빈/최소 LRU 유휴 슬롯에 `critic_review`·하위 에이전트·단발 요청을 배치해 부모 에이전트의 1만+ 토큰 캐시를 100% 보존(16개 최소 간격 계층형 순환 체크포인트 및 2K 프리필 마일스톤 포함), (3) `blk.40` MTP 레이어(밀집 + MoE 전문가 전체) VRAM 최우선 상주(Tier 2/3) 및 추가 동기화 없는 GPU Draft-1 로짓 마진 기반 적응형 드래프트 깊이 조절(`B=3 → B=2 → B=1`), (4) 단일 원자적 `DecodeStepGuard`·슬롯별 `h_verify_ptr` 격리·프리필 청크 간 디코드 양보 스케줄링·Windows WDDM 384 MiB 페이징 방지 여유 공간 확보, (5) `harness_ui.py` 프리필 구간 시간 차감·연속 시간 EMA·짧은 도구 실행 구간(`<= 2.5s`) 홀드오버로 TUI/GUI `0.0 t/s` 톱니파 급락 제거.
  - **초경량 순수 Rust 에이전트 하네스(`ferrum agent`, `v3.16.0`)**: 외부 크레이트 0개(`std` 전용, `< 10 MB` RSS, 기동 지연 `0 ms`)로 `ferrum` 바이너리 내부(`rust_backend/src/agent.rs` + `agent_tools.rs`)에 에이전트 하네스 전체 루프를 구현했습니다. 원장(`todo` + `note`), KV 보존형 `ThinkRouter`, 2단계 컨텍스트 마스킹·압축, 중복 읽기 생략, 다중 포맷 도구 호출 복구(Qwen XML, `</think>` 절단, Anthropic `input`, Markdown `**tool**`, `bash`/`sh`/`cat`/`rg` 별칭 매핑), 실제 도구 실행을 강제하는 페이퍼필링 방지 품질 게이트(`ver:`/`ev:` 호환 및 마지막 보고 메타 todo 자동 완료), `critic_review` 평가자 루프, 로컬/SSH/웹/장기기억/심볼 인덱스/MCP/A2A 도구 및 `--doctor`/`--init`/`--chat`/`--a2a-server`를 포함하며 `harness.py`·GUI·TUI(`--runtime auto|rust|python`, `harness_runtime`)와 자동 연동됩니다.
  - 빌드: `rust_backend/`에서 `cargo build --release` 후 `ferrum --list-devices`, `ferrum bench --backend auto|cuda|rocm|vulkan|cpu --hybrid-auto`, `ferrum serve -m model.gguf --port 8080 -np 2 -kvu`, `ferrum agent "코드베이스 점검 및 테스트 실행"`. 설정 `"backend": {"provider": "ferrum", "ferrum_backend": "auto"}`로 연결하며 `--doctor`에서 자동 탐지됩니다. 향후 자체 백엔드를 하네스 루프 수정 없이 연결할 수 있습니다.
- **모델 비교용 영속 벤치마크 기록 & 멀티 슬롯 텔레메트리(`v3.9.0`)**:
  - 매 에이전트 작업과 LLM 호출을 마스킹된 append-only 형식으로 `<metrics_dir>/agent_runs.jsonl`, 엑셀/스프레드시트용 `agent_runs.csv`, 저수준 `llm_calls.jsonl`(프리필/생성 `t/s`, TTFT, KV hit %, LCP 유사도, MTP draft 수락률·평균 길이, VRAM/GPU/CPU/RAM/전력 스냅샷), 집계 파일 `model_comparison.json`에 저장합니다(`metrics.enabled`, `metrics.dir`, `metrics.export_csv`, `metrics.log_llm_calls`).
  - 모델×양자화별 완료율·보상·스텝 중앙값·도구 1회 성공률·게이트 반려/비평가 수정·사고 토큰 비율·완료당 토큰 수·생성 속도(`p50`/`p95`/`max`)·컨텍스트 깊이별 속도 변화(`<8k`~`64k+`)·피크 VRAM·`tok/W`·동일 과제(`task_hash`) 1:1 비교를 자동 집계합니다.
  - `python harness.py --report [--output-format json]`으로 비교 리포트를 출력하고, GUI `Analytics` 탭·TUI `[3] Statistics` 탭(`b` 키로 갱신)에서도 바로 확인할 수 있습니다.
  - `llama-server` `-np 2+` 환경에서 슬롯별(`S0`/`S1`) 상태 표시 및 동시 생성 총 처리량(`t/s`) 합산을 지원합니다.
- **통합 `llama.cpp` 대시보드 · GUI · TUI (v3.8.0)**:
  - 외부 의존성 0개(`harness_ui.py`, `--gui`/`--tui`/`--dash`/`--once`/`qwen-harness-ui` 실행 시에만 지연 로드). 기존 `llama-dash` 실시간 서버·하드웨어 모니터링과 하네스 에이전트 스튜디오를 하나로 통합했습니다.
  - **무서브프로세스 텔레메트리(`LlamaTelemetry`)**: `/slots`·`/props`·`/v1/models` keep-alive 소켓 클라이언트, `server.err.log` 증분 tail(프롬프트/생성 `t/s`, MTP draft 수락률·mean len, 그래프 재사용/realloc, 최근 완료 작업 이력), Windows PDH(`ctypes`) / Linux `/proc`·`/sys/class/drm` 하드웨어 수집(GPU 엔진·VRAM·CPU 전체/코어별·RAM/커밋·`llama` PID/WS/Private·디스크/네트워크 IO·선택적 `sensors.json`), 240샘플 링 버퍼 및 `now`/`avg`/`p50`/`p95`/`max` 통계.
  - **4탭 ANSI TUI (`--tui` / `--dash [--interval S] [--log PATH] [--pid-file PATH]`, `--once [--width W --height H]`)**: `curses` 없는 크로스플랫폼 UI, `color`/`mono` 테마(`v`), CJK 정렬 박스, 2배 해상도 반블록 면적 그래프·스파크라인·접기 지원 스트림, **비동기 추론 서버 제어(`v3.15.0`)** — **`o`** 키로 서버 켜기/끄기(실행 중 강제 종료는 **`Shift+O`**), **`f`** 키로 `ferrum` ↔ `llama.cpp` 엔진 전환(`backend.provider` 저장, 포트·실행 파일 검증 후 안전 종료, `backend.model_path`/`start_cmd`/`stop_cmd` 지원). **`[1] Live Dash`**(스트림·에이전트·슬롯/KV·최근 LLM/MTP·Throughput/KV/MTP/GPU/CPU/코어/RAM/IO), **`[2] Workspace`**(단독 작업 실행·`/` 장기기억 검색), **`[3] Statistics`**(대형 추론·MTP·KV 그래프, 최근 LLM 작업 표, 도구별 호출/오류 수평 막대, RL 보상 추세, UCB1/RSI, `--doctor`, `/evolve`), **`[4] Settings`**(그룹별 즉시 반영·`.bak` 백업).
  - **4탭 SVG 그래프 Web GUI (`--gui [--ui-port PORT] [--no-open]`)**: `127.0.0.1` 전용 `ThreadingHTTPServer`, `#token=` + `X-Harness-Token` 인증, SSE 실시간 갱신, 서버 `ON/OFF`·`Engine` 전환 버튼, 일시정지/주기/그래프 초기화 버튼, RSS 표시, CDN 없는 인라인 SVG 차트(생성·프리필 `t/s`, KV hit·MTP 수락률, GPU·VRAM, CPU·RAM·코어 그리드, 72%/88% 기준선 포함 컨텍스트 궤적, 도구별 분포, RL reward/$Q$ 추세).
- **작업 중 업데이트 무중단 재개(`checkpoint_schema: 2`)**: 매 도구 실행·품질 게이트 반려·`critic` 지적 시마다 마스킹된 전체 대화 `messages`, `read_records`, `seen_calls`, 재시도 횟수, 토큰 보정치를 원자적으로 저장합니다. 도구 호출 도중 재시작돼도 미응답 `tool_calls`를 자동 복구하며, 완료된 체크포인트는 재실행하지 않고 구형 체크포인트도 요약 재개로 호환됩니다.
- **최소 도구 노출**: SSH 원격 도구와 A2A 도구는 설정했을 때만 모델 스키마에 포함되어 작은 모델의 토큰 낭비를 줄입니다.
- **MCP / A2A 지원**: HTTP+SSE 및 stdio MCP 클라이언트, A2A 클라이언트 및 선택 실행 A2A 서버(`ThreadingHTTPServer`, Bearer 상수 시간 인증, 태스크별 체크포인트 격리).

## 빠른 시작

### 0. 원커맨드 설치 (백엔드 전용 vs 백엔드 + 하네스 통합)

```powershell
# Windows 대화형 마법사 (설치 구성 / 서버 포트 / CSPRNG API Key 선택)
.\install.ps1

# 비대화형 CLI 설치
.\bin\ferrum.exe install --mode full --port 8080 --gen-api-key --yes
.\bin\ferrum.exe install --mode backend --port 8080 --gen-api-key --yes
```

```sh
# Linux / macOS
./install.sh

# Python 없이 단일 바이너리로 무HTTP 인프로세스 실행 & 내장 TUI
ferrum agent -m /path/to/model.gguf "실패하는 테스트를 찾아 수정해줘"
ferrum tui
```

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

# 통합 실시간 대시보드 + 에이전트 스튜디오 (GUI / TUI / 1프레임 스냅샷)
python harness.py --gui
python harness.py --tui   # 또는 --dash
python harness.py --once  # 일반 텍스트 스냅샷 1프레임 출력
# 또는 pip install . 후:
qwen-harness-ui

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
