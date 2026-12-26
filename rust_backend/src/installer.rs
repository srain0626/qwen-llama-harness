//! Cross-platform zero-dependency installer & uninstaller (`ferrum install` / `ferrum uninstall`).
//!
//! Features:
//!   - Interactive bilingual wizard (or full non-interactive CLI with `--yes`)
//!   - Install mode selection: `full` (backend + harness + TUI + lsh) vs `backend` (server only)
//!   - Host & port selection (1..=65535) with live TCP availability check and next-free suggestion
//!   - OS CSPRNG API key generation (`fk-<40 hex>`) stored in `api-key.txt` (`0600` on Unix)
//!     and wired via `--api-key-file` so secrets never leak onto process command lines or logs
//!   - Idempotent user-level `PATH` registration (HKCU on Windows, `~/.local/bin` + `~/.profile` on Unix)

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::agent_tools::{atomic_write_str, expand_tilde, iso_timestamp_now};
#[cfg(windows)]
use crate::agent_tools::headless_command;
use crate::chat::json;
use crate::os::generate_api_key;
use crate::FERRUM_VERSION;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallMode {
    Full,
    BackendOnly,
}

impl InstallMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" | "all" | "harness" | "both" | "backend+harness" | "1" => Some(Self::Full),
            "backend" | "server" | "server-only" | "backend-only" | "2" => Some(Self::BackendOnly),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::BackendOnly => "backend",
        }
    }
}

#[derive(Clone, Debug)]
pub struct InstallOptions {
    pub mode: Option<InstallMode>,
    pub host: String,
    pub port: Option<u16>,
    pub gen_api_key: Option<bool>, // Some(true)=auto-gen, Some(false)=none, None=decide
    pub explicit_api_key: Option<String>,
    pub install_dir: Option<PathBuf>,
    pub model_path: Option<String>,
    pub ctx_size: usize,
    pub parallel: Option<usize>,
    pub no_path: bool,
    pub yes: bool,
    pub print_api_key: bool,
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            mode: None,
            host: "127.0.0.1".to_string(),
            port: None,
            gen_api_key: None,
            explicit_api_key: None,
            install_dir: None,
            model_path: None,
            ctx_size: 65536,
            parallel: None,
            no_path: false,
            yes: false,
            print_api_key: false,
        }
    }
}

pub fn default_install_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Ok(la) = std::env::var("LOCALAPPDATA") {
            if !la.trim().is_empty() {
                return PathBuf::from(la).join("Ferrum");
            }
        }
        expand_tilde("~/.ferrum")
    }
    #[cfg(not(windows))]
    {
        expand_tilde("~/.local/share/ferrum")
    }
}

fn connect_host_for(bind_host: &str) -> String {
    match bind_host.trim() {
        "" | "0.0.0.0" | "::" => "127.0.0.1".to_string(),
        other => other.to_string(),
    }
}

pub fn check_port_available(host: &str, port: u16) -> bool {
    if port == 0 {
        return false;
    }
    let probe_host = connect_host_for(host);
    if let Ok(mut addrs) = (probe_host.as_str(), port).to_socket_addrs() {
        if let Some(sa) = addrs.next() {
            if TcpStream::connect_timeout(&sa, Duration::from_millis(120)).is_ok() {
                return false;
            }
        }
    }
    TcpListener::bind((host, port)).is_ok()
}

pub fn suggest_free_port(host: &str, start: u16) -> u16 {
    let base = start.max(1024);
    for off in 0..200u16 {
        let p = base.saturating_add(off);
        if p == 0 {
            continue;
        }
        if check_port_available(host, p) {
            return p;
        }
    }
    TcpListener::bind((host, 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8080)
}

fn mask_key(k: &str) -> String {
    if k.len() <= 12 {
        return "<configured>".to_string();
    }
    format!("{}...{}", &k[..7], &k[k.len() - 4..])
}

fn restrict_key_file_perms(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(windows)]
    {
        // Best-effort per-user ACL restriction; ignore failure on constrained environments.
        if let Ok(user) = std::env::var("USERNAME") {
            let mut cmd = headless_command("icacls");
            cmd.args([
                &path.to_string_lossy().into_owned(),
                "/inheritance:r",
                "/grant:r",
                &format!("{}:(R,W)", user),
            ]);
            let _ = cmd.output();
        }
    }
}

#[cfg(unix)]
fn set_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o755));
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) {}

fn prompt_line(label: &str, default: &str) -> String {
    if default.is_empty() {
        print!("{}: ", label);
    } else {
        print!("{} [{}]: ", label, default);
    }
    let _ = io::stdout().flush();
    let mut line = String::new();
    let n = io::stdin().lock().read_line(&mut line).unwrap_or(0);
    if n == 0 {
        return default.to_string();
    }
    let t = line.trim();
    if t.is_empty() {
        default.to_string()
    } else {
        t.to_string()
    }
}

fn register_user_path(bin_dir: &Path, mode: InstallMode) -> Result<String, String> {
    #[cfg(windows)]
    {
        let _ = mode;
        let target = bin_dir.to_string_lossy().replace('\'', "''");
        let ps = format!(
            "$t='{0}'; $cur=[Environment]::GetEnvironmentVariable('Path','User'); \
             $parts=@(); if($cur){{$parts=$cur -split ';' | Where-Object {{$_ -ne ''}}}}; \
             $exists=$parts | Where-Object {{ $_.TrimEnd('\\') -ieq $t.TrimEnd('\\') }}; \
             if(-not $exists){{ $new=($parts + $t) -join ';'; [Environment]::SetEnvironmentVariable('Path',$new,'User'); 'added' }} else {{ 'present' }}",
            target
        );
        let mut cmd = headless_command("powershell.exe");
        cmd.args(["-NoProfile", "-Command", &ps]);
        let out = cmd.output().map_err(|e| format!("PATH update spawn failed: {}", e))?;
        let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if out.status.success() {
            Ok(format!("user PATH ({})", if msg.is_empty() { "ok" } else { &msg }))
        } else {
            Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let local_bin = expand_tilde("~/.local/bin");
        fs::create_dir_all(&local_bin).map_err(|e| e.to_string())?;
        let mut names = vec!["ferrum", "ferrum-serve"];
        if mode == InstallMode::Full {
            names.extend(["ferrum-agent", "ferrum-sh", "ferrum-tui"]);
        } else {
            for rm in ["ferrum-agent", "ferrum-sh", "ferrum-tui"] {
                let p = local_bin.join(rm);
                if p.symlink_metadata().is_ok() {
                    let _ = fs::remove_file(p);
                }
            }
        }
        for n in names {
            let src = bin_dir.join(n);
            let dst = local_bin.join(n);
            if dst.symlink_metadata().is_ok() {
                let _ = fs::remove_file(&dst);
            }
            symlink(&src, &dst).map_err(|e| format!("symlink {}: {}", dst.display(), e))?;
        }
        let path_env = std::env::var("PATH").unwrap_or_default();
        if !path_env.split(':').any(|p| Path::new(p) == local_bin) {
            let profile = expand_tilde("~/.profile");
            let cur = fs::read_to_string(&profile).unwrap_or_default();
            if !cur.contains("# >>> ferrum >>>") {
                let block = format!(
                    "{}\n# >>> ferrum >>>\nexport PATH=\"$HOME/.local/bin:$PATH\"\n# <<< ferrum <<<\n",
                    cur.trim_end()
                );
                let _ = atomic_write_str(&profile, &block);
            }
        }
        Ok(format!("symlinks in {}", local_bin.display()))
    }
}

fn unregister_user_path(bin_dir: &Path) {
    #[cfg(windows)]
    {
        let target = bin_dir.to_string_lossy().replace('\'', "''");
        let ps = format!(
            "$t='{0}'; $cur=[Environment]::GetEnvironmentVariable('Path','User'); \
             if($cur){{ $parts=$cur -split ';' | Where-Object {{ $_ -ne '' -and $_.TrimEnd('\\') -ine $t.TrimEnd('\\') }}; \
             [Environment]::SetEnvironmentVariable('Path', ($parts -join ';'), 'User') }}",
            target
        );
        let mut cmd = headless_command("powershell.exe");
        cmd.args(["-NoProfile", "-Command", &ps]);
        let _ = cmd.output();
    }
    #[cfg(unix)]
    {
        let _ = bin_dir;
        let local_bin = expand_tilde("~/.local/bin");
        for n in ["ferrum", "ferrum-serve", "ferrum-agent", "ferrum-sh", "ferrum-tui"] {
            let p = local_bin.join(n);
            if p.symlink_metadata().is_ok() {
                let _ = fs::remove_file(p);
            }
        }
    }
}

pub fn execute_install(opts: &InstallOptions) -> Result<json::Val, String> {
    let interactive = !opts.yes;
    let mode = match opts.mode {
        Some(m) => m,
        None if interactive => {
            println!("\n=== Ferrum Installer / 설치 마법사 (v{}) ===", FERRUM_VERSION);
            println!("설치 구성을 선택하세요 (Select install mode):");
            println!("  [1] 백엔드 + 에이전트 하네스 통합 설치 (Backend + Harness + TUI + lsh, 권장)");
            println!("  [2] 백엔드 추론 서버만 설치 (Backend Inference Server Only)");
            let ans = prompt_line("선택 (1/2)", "1");
            InstallMode::parse(&ans).unwrap_or(InstallMode::Full)
        }
        None => InstallMode::Full,
    };

    let host = if interactive && opts.port.is_none() {
        let h = prompt_line("바인드 호스트 (Bind host: 127.0.0.1 로컬 / 0.0.0.0 LAN)", &opts.host);
        if h.trim().is_empty() { "127.0.0.1".to_string() } else { h.trim().to_string() }
    } else {
        opts.host.clone()
    };

    let port: u16 = match opts.port {
        Some(p) if p >= 1 => p,
        Some(_) => return Err("port must be in 1..=65535".to_string()),
        None if interactive => {
            let mut chosen = 8080u16;
            loop {
                let raw = prompt_line("백엔드 서버 포트 (Backend server port)", &chosen.to_string());
                match raw.parse::<u16>() {
                    Ok(p) if p >= 1 => {
                        if check_port_available(&host, p) {
                            chosen = p;
                            break;
                        }
                        let sug = suggest_free_port(&host, p + 1);
                        println!(
                            "  [!] 포트 {}이(가) 현재 사용 중입니다. 추천 빈 포트: {}",
                            p, sug
                        );
                        let keep = prompt_line("이 포트를 그대로 사용하시겠습니까? (y=유지 / n=재입력)", "n");
                        if keep.eq_ignore_ascii_case("y") || keep.eq_ignore_ascii_case("yes") {
                            chosen = p;
                            break;
                        }
                        chosen = sug;
                    }
                    _ => println!("  [!] 1..65535 사이의 숫자를 입력하세요."),
                }
            }
            chosen
        }
        None => 8080,
    };

    let install_dir = match opts.install_dir {
        Some(ref d) => expand_tilde(&d.to_string_lossy()),
        None if interactive => {
            let def = default_install_dir();
            let raw = prompt_line("설치 경로 (Install directory)", &def.to_string_lossy());
            expand_tilde(&raw)
        }
        None => default_install_dir(),
    };
    let bin_dir = install_dir.join("bin");
    fs::create_dir_all(&bin_dir).map_err(|e| format!("mkdir {}: {}", bin_dir.display(), e))?;

    // Resolve API key policy
    let key_file_path = install_dir.join("api-key.txt");
    let resolved_key: Option<String> = if let Some(ref ek) = opts.explicit_api_key {
        let trimmed = ek.trim();
        if trimmed.is_empty() { None } else { Some(trimmed.to_string()) }
    } else if let Some(gen) = opts.gen_api_key {
        if gen { Some(generate_api_key()?) } else { None }
    } else if interactive {
        println!("\nAPI Key 보안 설정 (API key authentication):");
        println!("  [1] 보안 API Key 자동 생성 (OS CSPRNG fk-... 키 생성, 권장)");
        println!("  [2] 직접 입력 (Custom API key)");
        println!("  [3] 사용 안 함 (No API key — 로컬 무인증)");
        match prompt_line("선택 (1/2/3)", "1").as_str() {
            "2" => {
                let k = prompt_line("사용할 API Key 입력", "");
                if k.trim().is_empty() { None } else { Some(k.trim().to_string()) }
            }
            "3" => None,
            _ => Some(generate_api_key()?),
        }
    } else if key_file_path.is_file() {
        fs::read_to_string(&key_file_path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| generate_api_key().ok())
    } else {
        Some(generate_api_key()?)
    };

    let model_path = match opts.model_path {
        Some(ref mp) => mp.trim().to_string(),
        None if interactive => {
            prompt_line("기본 GGUF 모델 경로 (선택, Enter로 건너뛰기)", "")
        }
        None => String::new(),
    };

    // 1. Copy current ferrum binary into `<install_dir>/bin/`
    let exe_name = if cfg!(windows) { "ferrum.exe" } else { "ferrum" };
    let dst_exe = bin_dir.join(exe_name);
    let cur_exe = std::env::current_exe().map_err(|e| format!("current_exe: {}", e))?;
    if fs::canonicalize(&cur_exe).ok() != fs::canonicalize(&dst_exe).ok() {
        fs::copy(&cur_exe, &dst_exe)
            .map_err(|e| format!("copy {} -> {}: {}", cur_exe.display(), dst_exe.display(), e))?;
        set_executable(&dst_exe);
    }
    let mut installed_files = vec![format!("bin/{}", exe_name)];

    // 2. Write api-key.txt (never written to manifest/scripts/logs!)
    let api_key_file_rel = if let Some(ref key) = resolved_key {
        atomic_write_str(&key_file_path, &format!("{}\n", key))?;
        restrict_key_file_perms(&key_file_path);
        installed_files.push("api-key.txt".to_string());
        "api-key.txt".to_string()
    } else {
        String::new()
    };

    // 3. Write ferrum-server.json
    let parallel = opts
        .parallel
        .unwrap_or(if mode == InstallMode::Full { 2 } else { 1 })
        .max(1);
    let mut srv_cfg = BTreeMap::new();
    srv_cfg.insert("install_mode".to_string(), json::Val::Str(mode.as_str().to_string()));
    srv_cfg.insert("host".to_string(), json::Val::Str(host.clone()));
    srv_cfg.insert("port".to_string(), json::Val::Num(port as f64));
    srv_cfg.insert("api_key_file".to_string(), json::Val::Str(api_key_file_rel.clone()));
    srv_cfg.insert("model".to_string(), json::Val::Str(model_path.clone()));
    srv_cfg.insert("backend".to_string(), json::Val::Str("auto".to_string()));
    srv_cfg.insert("n_gpu_layers".to_string(), json::Val::Num(999.0));
    srv_cfg.insert("n_cpu_moe".to_string(), json::Val::Num(0.0));
    srv_cfg.insert("ctx_size".to_string(), json::Val::Num(opts.ctx_size as f64));
    srv_cfg.insert("parallel".to_string(), json::Val::Num(parallel as f64));
    srv_cfg.insert("kv_unified".to_string(), json::Val::Bool(true));
    srv_cfg.insert("spec_type".to_string(), json::Val::Str("draft-mtp".to_string()));
    srv_cfg.insert("spec_draft_n_max".to_string(), json::Val::Num(2.0));
    srv_cfg.insert("no_agent".to_string(), json::Val::Bool(mode == InstallMode::BackendOnly));
    let srv_cfg_path = install_dir.join("ferrum-server.json");
    atomic_write_str(&srv_cfg_path, &json::Val::Obj(srv_cfg).to_json())?;
    installed_files.push("ferrum-server.json".to_string());

    // 4. Write OS launcher scripts passing `--server-config` & `--api-key-file` (no raw keys!)
    #[cfg(windows)]
    {
        let key_arg = if !api_key_file_rel.is_empty() {
            " --api-key-file \"$PSScriptRoot\\api-key.txt\""
        } else {
            ""
        };
        let ps1 = format!(
            "# Auto-generated by ferrum install v{ver}\n\
             param([string]$Model = \"\")\n\
             $exe = Join-Path $PSScriptRoot \"bin\\ferrum.exe\"\n\
             $cfg = Join-Path $PSScriptRoot \"ferrum-server.json\"\n\
             $extra = @()\n\
             if ($Model) {{ $extra += @(\"-m\", $Model) }}\n\
             & $exe serve --server-config $cfg{key_arg} @extra @args\n",
            ver = FERRUM_VERSION,
            key_arg = key_arg
        );
        atomic_write_str(&install_dir.join("start-ferrum-server.ps1"), &ps1)?;
        installed_files.push("start-ferrum-server.ps1".to_string());

        let cmd_key = if !api_key_file_rel.is_empty() {
            " --api-key-file \"%~dp0..\\api-key.txt\""
        } else {
            ""
        };
        let serve_cmd = format!(
            "@echo off\r\n\"%~dp0ferrum.exe\" serve --server-config \"%~dp0..\\ferrum-server.json\"{} %*\r\n",
            cmd_key
        );
        atomic_write_str(&bin_dir.join("ferrum-serve.cmd"), &serve_cmd)?;
        installed_files.push("bin/ferrum-serve.cmd".to_string());
    }
    #[cfg(not(windows))]
    {
        let key_arg = if !api_key_file_rel.is_empty() {
            " --api-key-file \"$ROOT/api-key.txt\""
        } else {
            ""
        };
        let sh = format!(
            "#!/usr/bin/env sh\nROOT=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\nexec \"$ROOT/bin/ferrum\" serve --server-config \"$ROOT/ferrum-server.json\"{key_arg} \"$@\"\n",
            key_arg = key_arg
        );
        let sh_p = install_dir.join("start-ferrum-server.sh");
        atomic_write_str(&sh_p, &sh)?;
        set_executable(&sh_p);
        installed_files.push("start-ferrum-server.sh".to_string());

        let serve_sh = format!(
            "#!/usr/bin/env sh\nROOT=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")/..\" && pwd)\"\nexec \"$ROOT/bin/ferrum\" serve --server-config \"$ROOT/ferrum-server.json\"{key_arg} \"$@\"\n",
            key_arg = key_arg
        );
        let ss_p = bin_dir.join("ferrum-serve");
        atomic_write_str(&ss_p, &serve_sh)?;
        set_executable(&ss_p);
        installed_files.push("bin/ferrum-serve".to_string());
    }

    // 5. Harness config, memory scaffolds & convenience shims (`full` mode only)
    let connect_host = connect_host_for(&host);
    let api_base = format!("http://{}:{}/v1", connect_host, port);
    if mode == InstallMode::Full {
        #[cfg(windows)]
        {
            atomic_write_str(
                &bin_dir.join("ferrum-agent.cmd"),
                "@echo off\r\n\"%~dp0ferrum.exe\" agent -c \"%~dp0..\\ferrum-harness.json\" %*\r\n",
            )?;
            atomic_write_str(
                &bin_dir.join("ferrum-sh.cmd"),
                "@echo off\r\n\"%~dp0ferrum.exe\" sh %*\r\n",
            )?;
            atomic_write_str(
                &bin_dir.join("ferrum-tui.cmd"),
                "@echo off\r\n\"%~dp0ferrum.exe\" tui -c \"%~dp0..\\ferrum-harness.json\" %*\r\n",
            )?;
            installed_files.extend([
                "bin/ferrum-agent.cmd".to_string(),
                "bin/ferrum-sh.cmd".to_string(),
                "bin/ferrum-tui.cmd".to_string(),
            ]);
        }
        #[cfg(not(windows))]
        {
            for (name, sub) in [
                ("ferrum-agent", "agent -c \"$ROOT/ferrum-harness.json\""),
                ("ferrum-sh", "sh"),
                ("ferrum-tui", "tui -c \"$ROOT/ferrum-harness.json\""),
            ] {
                let sp = bin_dir.join(name);
                let body = format!(
                    "#!/usr/bin/env sh\nROOT=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")/..\" && pwd)\"\nexec \"$ROOT/bin/ferrum\" {} \"$@\"\n",
                    sub
                );
                atomic_write_str(&sp, &body)?;
                set_executable(&sp);
                installed_files.push(format!("bin/{}", name));
            }
        }

        let mut backend_obj = BTreeMap::new();
        backend_obj.insert("provider".to_string(), json::Val::Str("ferrum".to_string()));
        backend_obj.insert("api_base".to_string(), json::Val::Str(api_base.clone()));
        let mut hcfg = BTreeMap::new();
        hcfg.insert("api_base".to_string(), json::Val::Str(api_base.clone()));
        hcfg.insert(
            "api_key_file".to_string(),
            json::Val::Str(api_key_file_rel.clone()),
        );
        hcfg.insert("backend".to_string(), json::Val::Obj(backend_obj));
        hcfg.insert("model".to_string(), json::Val::Str("auto".to_string()));
        hcfg.insert("state_dir".to_string(), json::Val::Str(".ferrum-harness".to_string()));
        hcfg.insert("default_shell".to_string(), json::Val::Str("lsh".to_string()));
        hcfg.insert("think".to_string(), json::Val::Str("auto".to_string()));
        hcfg.insert("allow_all_commands".to_string(), json::Val::Bool(true));
        hcfg.insert(
            "quality".to_string(),
            json::parse(r#"{"mode":"strict","evidence_fields":true,"critic_rounds":1,"adversarial_probe":true,"gate_retries":6,"reflect_every":10}"#).unwrap(),
        );
        hcfg.insert("rl".to_string(), json::parse(r#"{"enabled":true}"#).unwrap());
        atomic_write_str(&install_dir.join("ferrum-harness.json"), &json::Val::Obj(hcfg).to_json())?;
        installed_files.push("ferrum-harness.json".to_string());

        let agents_md = install_dir.join("AGENTS.md");
        if !agents_md.exists() {
            atomic_write_str(&agents_md, "# Ferrum Agent Instructions\n\n- Verify changes with real probes before concluding.\n")?;
        }
        let memory_md = install_dir.join("MEMORY.md");
        if !memory_md.exists() {
            atomic_write_str(&memory_md, "# Long-Term Agent Memory\n")?;
        }
    } else {
        // Switching an existing dir from `full` -> `backend`: remove harness shims cleanly.
        for rm in [
            "ferrum-harness.json",
            "qwen-harness.json",
            "bin/ferrum-agent.cmd",
            "bin/ferrum-sh.cmd",
            "bin/ferrum-tui.cmd",
            "bin/ferrum-agent",
            "bin/ferrum-sh",
            "bin/ferrum-tui",
        ] {
            let p = install_dir.join(rm);
            if p.exists() {
                let _ = fs::remove_file(p);
            }
        }
    }

    // 6. Optional user PATH registration
    let path_status = if opts.no_path {
        "skipped (--no-path)".to_string()
    } else {
        register_user_path(&bin_dir, mode).unwrap_or_else(|e| format!("skipped ({})", e))
    };

    // 7. Write manifest (NEVER stores API key value!)
    let mut manifest = BTreeMap::new();
    manifest.insert("version".to_string(), json::Val::Str(FERRUM_VERSION.to_string()));
    manifest.insert("install_mode".to_string(), json::Val::Str(mode.as_str().to_string()));
    manifest.insert("host".to_string(), json::Val::Str(host.clone()));
    manifest.insert("port".to_string(), json::Val::Num(port as f64));
    manifest.insert("api_base".to_string(), json::Val::Str(api_base.clone()));
    manifest.insert("auth_enabled".to_string(), json::Val::Bool(resolved_key.is_some()));
    manifest.insert("install_dir".to_string(), json::Val::Str(install_dir.display().to_string()));
    manifest.insert("path_status".to_string(), json::Val::Str(path_status.clone()));
    manifest.insert("installed_at".to_string(), json::Val::Str(iso_timestamp_now()));
    manifest.insert(
        "files".to_string(),
        json::Val::Arr(installed_files.into_iter().map(json::Val::Str).collect()),
    );
    let manifest_val = json::Val::Obj(manifest);
    atomic_write_str(&install_dir.join("install-manifest.json"), &manifest_val.to_json())?;

    // Print clear summary (mask key unless interactive or explicit `--print-api-key`)
    println!("\n=== Ferrum Installation Complete ===");
    println!("  mode        : {}", mode.as_str());
    println!("  install_dir : {}", install_dir.display());
    println!("  server      : http://{}:{} (api_base: {})", host, port, api_base);
    println!("  parallel    : {} slot(s) | ctx_size: {}", parallel, opts.ctx_size);
    match &resolved_key {
        Some(k) if opts.print_api_key || interactive => {
            println!("  api_key     : {} (saved to {})", k, key_file_path.display());
        }
        Some(k) => {
            println!("  api_key     : {} (saved to {})", mask_key(k), key_file_path.display());
        }
        None => println!("  api_key     : disabled (local unauthenticated)"),
    }
    println!("  PATH        : {}", path_status);
    if cfg!(windows) {
        println!("  start cmd   : {}\\start-ferrum-server.ps1 -Model <model.gguf>", install_dir.display());
    } else {
        println!("  start cmd   : {}/start-ferrum-server.sh -m <model.gguf>", install_dir.display());
    }
    if mode == InstallMode::Full {
        println!("  harness cmd : ferrum-agent \"<task>\"  |  ferrum-tui  |  ferrum-sh");
    }
    Ok(manifest_val)
}

pub fn execute_uninstall(install_dir: &Path, purge_data: bool, no_path: bool) -> Result<(), String> {
    let bin_dir = install_dir.join("bin");
    if !no_path {
        unregister_user_path(&bin_dir);
    }
    let manifest_p = install_dir.join("install-manifest.json");
    if let Ok(txt) = fs::read_to_string(&manifest_p) {
        if let Ok(v) = json::parse(&txt) {
            if let Some(files) = v.get("files").and_then(|x| x.as_arr()) {
                for f in files {
                    if let Some(rel) = f.as_str() {
                        let p = install_dir.join(rel);
                        if p.is_file() {
                            let _ = fs::remove_file(p);
                        }
                    }
                }
            }
        }
        let _ = fs::remove_file(manifest_p);
    }
    if purge_data {
        let _ = fs::remove_dir_all(install_dir);
    } else {
        let _ = fs::remove_dir(&bin_dir);
    }
    println!("Uninstalled Ferrum from {} (purge_data={})", install_dir.display(), purge_data);
    Ok(())
}

pub fn print_install_help() {
    println!(
        "ferrum install v{} — install backend only or unified backend + agent harness\n\
         \n\
         Usage:\n\
           ferrum install                                  (interactive wizard)\n\
           ferrum install --mode full|backend [options]    (CLI / automated install)\n\
           ferrum uninstall [--install-dir DIR] [--purge-data] [--no-path]\n\
         \n\
         Options:\n\
           --mode MODE           full (backend+harness) | backend (server only)\n\
           --host HOST           Bind host (default: 127.0.0.1)\n\
           --port PORT           Backend server port 1..=65535 (default: 8080)\n\
           --gen-api-key         Auto-generate OS CSPRNG API key (fk-<40 hex>)\n\
           --api-key KEY         Use explicit custom API key\n\
           --no-api-key          Disable API key authentication\n\
           --print-api-key       Print generated API key in full after non-interactive install\n\
           --install-dir DIR     Installation directory\n\
           -m, --model PATH      Optional default GGUF model path\n\
           --ctx-size N          Default context size (default: 65536)\n\
           --parallel N          KV slots (default: 2 for full, 1 for backend)\n\
           --no-path             Skip modifying user PATH / ~/.local/bin\n\
           -y, --yes             Non-interactive mode using defaults",
        FERRUM_VERSION
    );
}

pub fn run_cli_install(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_install_help();
        return 0;
    }
    let mut opts = InstallOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize| -> String {
            if *idx + 1 < args.len() {
                *idx += 1;
                args[*idx].clone()
            } else {
                String::new()
            }
        };
        match a {
            "--mode" => {
                let raw = next(&mut i);
                match InstallMode::parse(&raw) {
                    Some(m) => opts.mode = Some(m),
                    None => {
                        eprintln!("ferrum install: invalid --mode '{}' (expected full|backend)", raw);
                        return 2;
                    }
                }
            }
            "--host" => opts.host = next(&mut i),
            "--port" => match next(&mut i).parse::<u16>() {
                Ok(p) if p >= 1 => opts.port = Some(p),
                _ => {
                    eprintln!("ferrum install: --port must be in 1..=65535");
                    return 2;
                }
            },
            "--gen-api-key" => opts.gen_api_key = Some(true),
            "--api-key" => opts.explicit_api_key = Some(next(&mut i)),
            "--no-api-key" => opts.gen_api_key = Some(false),
            "--print-api-key" => opts.print_api_key = true,
            "--install-dir" => opts.install_dir = Some(PathBuf::from(next(&mut i))),
            "-m" | "--model" => opts.model_path = Some(next(&mut i)),
            "--ctx-size" => opts.ctx_size = next(&mut i).parse().unwrap_or(65536).max(512),
            "--parallel" => opts.parallel = next(&mut i).parse().ok(),
            "--no-path" => opts.no_path = true,
            "-y" | "--yes" => opts.yes = true,
            _ => {}
        }
        i += 1;
    }
    match execute_install(&opts) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("ferrum install error: {}", e);
            1
        }
    }
}

pub fn run_cli_uninstall(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_install_help();
        return 0;
    }
    let mut dir = default_install_dir();
    let mut purge = false;
    let mut no_path = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--install-dir" if i + 1 < args.len() => {
                i += 1;
                dir = expand_tilde(&args[i]);
            }
            "--purge-data" => purge = true,
            "--no-path" => no_path = true,
            _ => {}
        }
        i += 1;
    }
    match execute_uninstall(&dir, purge, no_path) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("ferrum uninstall error: {}", e);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_backend_only_vs_full_and_uninstall() {
        let base = std::env::temp_dir().join(format!("ferrum_inst_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let dir_be = base.join("backend_only");
        let dir_full = base.join("full_suite");

        // 1. Backend-only install
        let o_be = InstallOptions {
            mode: Some(InstallMode::BackendOnly),
            host: "127.0.0.1".to_string(),
            port: Some(18481),
            gen_api_key: Some(true),
            install_dir: Some(dir_be.clone()),
            no_path: true,
            yes: true,
            ..Default::default()
        };
        let m_be = execute_install(&o_be).unwrap();
        assert_eq!(m_be.get("install_mode").unwrap().as_str().unwrap(), "backend");
        assert!(dir_be.join("ferrum-server.json").is_file());
        let sc_be = json::parse(&fs::read_to_string(dir_be.join("ferrum-server.json")).unwrap()).unwrap();
        assert_eq!(sc_be.get("no_agent").unwrap().as_bool().unwrap(), true);
        assert_eq!(sc_be.get("port").unwrap().as_usize().unwrap(), 18481);
        assert!(!dir_be.join("ferrum-harness.json").exists());
        assert!(!dir_be.join("qwen-harness.json").exists());
        assert!(!dir_be.join("bin/ferrum-agent.cmd").exists() && !dir_be.join("bin/ferrum-agent").exists());

        let key_be = fs::read_to_string(dir_be.join("api-key.txt")).unwrap().trim().to_string();
        assert!(key_be.starts_with("fk-") && key_be.len() == 43);
        let man_raw = fs::read_to_string(dir_be.join("install-manifest.json")).unwrap();
        assert!(!man_raw.contains(&key_be), "API key must NEVER appear in manifest!");
        let launcher = if cfg!(windows) {
            fs::read_to_string(dir_be.join("start-ferrum-server.ps1")).unwrap()
        } else {
            fs::read_to_string(dir_be.join("start-ferrum-server.sh")).unwrap()
        };
        assert!(launcher.contains("--api-key-file") && !launcher.contains(&key_be));

        // 2. Full backend+harness install + uninstall preserving MEMORY.md
        let o_full = InstallOptions {
            mode: Some(InstallMode::Full),
            host: "0.0.0.0".to_string(),
            port: Some(18482),
            gen_api_key: Some(true),
            install_dir: Some(dir_full.clone()),
            no_path: true,
            yes: true,
            ..Default::default()
        };
        execute_install(&o_full).unwrap();
        let sc_f = json::parse(&fs::read_to_string(dir_full.join("ferrum-server.json")).unwrap()).unwrap();
        assert_eq!(sc_f.get("no_agent").unwrap().as_bool().unwrap(), false);
        assert_eq!(sc_f.get("parallel").unwrap().as_usize().unwrap(), 2);
        let hc_f = json::parse(&fs::read_to_string(dir_full.join("ferrum-harness.json")).unwrap()).unwrap();
        assert_eq!(hc_f.get("api_base").unwrap().as_str().unwrap(), "http://127.0.0.1:18482/v1");
        assert_eq!(hc_f.get("api_key_file").unwrap().as_str().unwrap(), "api-key.txt");
        assert!(hc_f.get("write_root").is_none(), "global ferrum-harness.json must not pin write_root to install_dir");
        assert!(dir_full.join("MEMORY.md").is_file());
        if cfg!(windows) {
            assert!(dir_full.join("bin/ferrum-agent.cmd").is_file());
            assert!(dir_full.join("bin/ferrum-tui.cmd").is_file());
            assert!(dir_full.join("bin/ferrum-sh.cmd").is_file());
        } else {
            assert!(dir_full.join("bin/ferrum-agent").is_file());
            assert!(dir_full.join("bin/ferrum-tui").is_file());
            assert!(dir_full.join("bin/ferrum-sh").is_file());
        }

        execute_uninstall(&dir_full, false, true).unwrap();
        assert!(!dir_full.join("ferrum-harness.json").exists());
        assert!(dir_full.join("MEMORY.md").is_file());
        let _ = fs::remove_dir_all(&base);
    }
}
