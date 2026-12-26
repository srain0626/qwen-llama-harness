//! Local-LLM-Optimized Shell (`lsh` / `llm_shell` / `ferrum sh`).
//!
//! Pure-Rust zero-dependency cross-platform shell tailored for 30B-35B local LLMs:
//!   - Stateful persistent `cwd`, `prev_cwd`, `env` overlay, command history, and `$?`
//!   - Cross-platform `;`, `&&`, `||`, `|`, `>`, `>>`, `<`, `2>&1`, quoting & `$VAR` expansion
//!     (so `cmd1 && cmd2 | grep foo` works identically on Windows & Linux with zero PS 5.1 errors)
//!   - Zero-spawn in-process POSIX built-ins + Windows/PowerShell habit aliases
//!   - Headless external process passthrough (`CREATE_NO_WINDOW`) with `python3` -> `python` fallback
//!   - LLM-smart output condenser: ANSI/CR stripping, repeat-line folding, secret redaction,
//!     spill-to-file (`<state_dir>/shell-out/cmd-<seq>.log`), and structured footer metadata.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use crate::agent_tools::{
    atomic_write_str, expand_tilde, glob_matches, headless_command, redact_secrets,
    run_process_with_timeout, truncate_chars, walk_workspace_files,
};
use crate::chat::json;

pub const DEFAULT_SHELL_MAX_CHARS: usize = 6000;

const BLOCKED_SNIPPETS: &[&str] = &[
    "rm -rf /",
    "del /s",
    "del /q",
    "rmdir /s",
    "mkfs",
    "diskpart",
    "git push --force",
    "git reset --hard",
    "git clean -f",
    "git clean -xfd",
    "git checkout --",
    "git branch -d",
    "git add -a",
    "git add --all",
    "reg delete",
    "schtasks /delete",
];

const READONLY_EXES: &[&str] = &[
    "ls", "cat", "head", "tail", "wc", "find", "grep", "rg", "git", "diff",
    "du", "df", "sha256sum", "md5sum", "echo", "pwd", "free", "pgrep", "where",
    "which", "whoami", "dir", "type", "sort", "uniq", "cut", "tr", "stat",
];

const SUBAGENT_BLOCK_GIT_SUBS: &[&str] = &["add", "commit", "worktree", "fetch", "push", "reset"];

// ---------- Pure-Rust FIPS 180-4 SHA-256 (zero external crates) ----------
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for v in h {
        out.push_str(&format!("{:08x}", v));
    }
    out
}

// ---------- AST & Tokenizer ----------
#[derive(Clone, Debug)]
enum Token {
    Word(String),
    Semi,
    AndAnd,
    OrOr,
    Pipe,
    RedirOut,
    RedirAppend,
    RedirIn,
    ErrToOut,
    ErrNull,
}

#[derive(Clone, Debug)]
struct SimpleCmd {
    assignments: Vec<(String, String)>,
    argv: Vec<String>,
    stdin_file: Option<String>,
    stdout_file: Option<(String, bool)>, // (path, append)
    merge_stderr: bool,
    suppress_stderr: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Connector {
    Start,
    Always,
    And,
    Or,
}

#[derive(Clone, Debug)]
struct PipelineStmt {
    #[allow(dead_code)]
    conn: Connector,
    stages: Vec<SimpleCmd>,
}

fn split_top_level_stmts(src: &str) -> Vec<(Connector, String)> {
    let mut out = Vec::new();
    let mut conn = Connector::Start;
    let mut quote: Option<char> = None;
    let mut buf = String::new();
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let ch = chars[i];
        if let Some(q) = quote {
            buf.push(ch);
            if q == '"' && ch == '\\' && i + 1 < n {
                buf.push(chars[i + 1]);
                i += 2;
                continue;
            }
            if ch == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            buf.push(ch);
            i += 1;
            continue;
        }
        if ch == '#' && (buf.is_empty() || buf.ends_with(char::is_whitespace)) {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '&' && i + 1 < n && chars[i + 1] == '&' {
            let seg = buf.trim().to_string();
            if !seg.is_empty() {
                out.push((conn, seg));
            }
            buf.clear();
            conn = Connector::And;
            i += 2;
            continue;
        }
        if ch == '|' && i + 1 < n && chars[i + 1] == '|' {
            let seg = buf.trim().to_string();
            if !seg.is_empty() {
                out.push((conn, seg));
            }
            buf.clear();
            conn = Connector::Or;
            i += 2;
            continue;
        }
        if ch == ';' || ch == '\n' {
            let seg = buf.trim().to_string();
            if !seg.is_empty() {
                out.push((conn, seg));
            }
            buf.clear();
            conn = Connector::Always;
            i += 1;
            continue;
        }
        buf.push(ch);
        i += 1;
    }
    let seg = buf.trim().to_string();
    if !seg.is_empty() {
        out.push((conn, seg));
    }
    out
}

fn is_valid_env_name(k: &str) -> bool {
    let b = k.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b.iter().all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

fn expand_var_name(name: &str, env: &BTreeMap<String, String>, cwd: &Path, prev_cwd: &Path, last_exit: i32) -> String {
    match name {
        "?" | "LAST_EXIT" => last_exit.to_string(),
        "PWD" => cwd.to_string_lossy().replace('\\', "/"),
        "OLDPWD" => prev_cwd.to_string_lossy().replace('\\', "/"),
        "HOME" => std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .unwrap_or_default(),
        _ => {
            if let Some(v) = env.get(name) {
                return v.clone();
            }
            if let Ok(v) = std::env::var(name) {
                return v;
            }
            String::new()
        }
    }
}

fn tokenize_and_expand(input: &str, env: &BTreeMap<String, String>, cwd: &Path, prev_cwd: &Path, last_exit: i32) -> Vec<Token> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut cur = String::new();
    let mut has_word = false;

    let flush = |cur: &mut String, has_word: &mut bool, tokens: &mut Vec<Token>| {
        if *has_word {
            tokens.push(Token::Word(std::mem::take(cur)));
            *has_word = false;
        }
    };

    let read_var = |chars: &[char], pos: &mut usize| -> String {
        if *pos >= chars.len() {
            return "$".to_string();
        }
        if chars[*pos] == '?' {
            *pos += 1;
            return expand_var_name("?", env, cwd, prev_cwd, last_exit);
        }
        if chars[*pos] == '{' {
            *pos += 1;
            let st = *pos;
            while *pos < chars.len() && chars[*pos] != '}' {
                *pos += 1;
            }
            let raw: String = chars[st..*pos].iter().collect();
            if *pos < chars.len() {
                *pos += 1;
            }
            let clean = raw.strip_prefix("env:").or_else(|| raw.strip_prefix("ENV:")).unwrap_or(&raw);
            return expand_var_name(clean, env, cwd, prev_cwd, last_exit);
        }
        // Handle PowerShell `$env:FOO` idiom transparently
        let rem: String = chars[*pos..(*pos + 4).min(chars.len())].iter().collect();
        if rem.eq_ignore_ascii_case("env:") {
            *pos += 4;
        }
        let st = *pos;
        while *pos < chars.len() && (chars[*pos].is_ascii_alphanumeric() || chars[*pos] == '_') {
            *pos += 1;
        }
        if *pos == st {
            return "$".to_string();
        }
        let name: String = chars[st..*pos].iter().collect();
        expand_var_name(&name, env, cwd, prev_cwd, last_exit)
    };

    while i < n {
        let ch = chars[i];
        if ch.is_whitespace() {
            if ch == '\n' {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::Semi);
            } else {
                flush(&mut cur, &mut has_word, &mut tokens);
            }
            i += 1;
            continue;
        }
        if ch == '#' && !has_word {
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '\'' {
            has_word = true;
            i += 1;
            while i < n && chars[i] != '\'' {
                cur.push(chars[i]);
                i += 1;
            }
            if i < n {
                i += 1;
            }
            continue;
        }
        if ch == '"' {
            has_word = true;
            i += 1;
            while i < n && chars[i] != '"' {
                if chars[i] == '\\' && i + 1 < n && matches!(chars[i + 1], '"' | '\\' | '$' | '`') {
                    cur.push(chars[i + 1]);
                    i += 2;
                } else if chars[i] == '$' {
                    i += 1;
                    cur.push_str(&read_var(&chars, &mut i));
                } else {
                    cur.push(chars[i]);
                    i += 1;
                }
            }
            if i < n {
                i += 1;
            }
            continue;
        }
        if ch == '\\' && i + 1 < n && !cfg!(windows) {
            has_word = true;
            cur.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if ch == '$' {
            // Leave `$env:FOO=...` intact if it is a leading PowerShell assignment token
            let look: String = chars[i..n.min(i + 5)].iter().collect();
            if !has_word && look.eq_ignore_ascii_case("$env:") {
                let mut k = i + 5;
                while k < n && (chars[k].is_ascii_alphanumeric() || chars[k] == '_') {
                    k += 1;
                }
                if k < n && chars[k] == '=' {
                    let kname: String = chars[i + 5..k].iter().collect();
                    cur.push_str(&kname);
                    cur.push('=');
                    has_word = true;
                    i = k + 1;
                    continue;
                }
            }
            has_word = true;
            i += 1;
            cur.push_str(&read_var(&chars, &mut i));
            continue;
        }
        if ch == '~' && !has_word && (i + 1 == n || matches!(chars[i + 1], '/' | '\\' | ' ' | ';' | '|' | '&')) {
            has_word = true;
            cur.push_str(&expand_tilde("~").to_string_lossy().replace('\\', "/"));
            i += 1;
            continue;
        }
        // Check `2>&1` and `2>/dev/null` / `2>NUL`
        if ch == '2' && !has_word && i + 1 < n && chars[i + 1] == '>' {
            let tail: String = chars[i..n.min(i + 12)].iter().collect();
            if tail.starts_with("2>&1") {
                tokens.push(Token::ErrToOut);
                i += 4;
                continue;
            }
            if tail.starts_with("2>/dev/null") {
                tokens.push(Token::ErrNull);
                i += 11;
                continue;
            }
            if tail.to_ascii_lowercase().starts_with("2>nul") {
                tokens.push(Token::ErrNull);
                i += 5;
                continue;
            }
        }
        match ch {
            ';' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::Semi);
                i += 1;
            }
            '&' if i + 1 < n && chars[i + 1] == '&' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::AndAnd);
                i += 2;
            }
            '|' if i + 1 < n && chars[i + 1] == '|' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::OrOr);
                i += 2;
            }
            '|' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::Pipe);
                i += 1;
            }
            '>' if i + 1 < n && chars[i + 1] == '>' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::RedirAppend);
                i += 2;
            }
            '>' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::RedirOut);
                i += 1;
            }
            '<' => {
                flush(&mut cur, &mut has_word, &mut tokens);
                tokens.push(Token::RedirIn);
                i += 1;
            }
            _ => {
                has_word = true;
                cur.push(ch);
                i += 1;
            }
        }
    }
    flush(&mut cur, &mut has_word, &mut tokens);
    tokens
}

fn parse_statements(tokens: Vec<Token>) -> Vec<PipelineStmt> {
    let mut stmts = Vec::new();
    let mut conn = Connector::Start;
    let mut stages = Vec::new();
    let mut cur = SimpleCmd {
        assignments: Vec::new(),
        argv: Vec::new(),
        stdin_file: None,
        stdout_file: None,
        merge_stderr: false,
        suppress_stderr: false,
    };

    let finish_stage = |cur: &mut SimpleCmd, stages: &mut Vec<SimpleCmd>| {
        if !cur.argv.is_empty() || !cur.assignments.is_empty() || cur.stdout_file.is_some() {
            stages.push(cur.clone());
            *cur = SimpleCmd {
                assignments: Vec::new(),
                argv: Vec::new(),
                stdin_file: None,
                stdout_file: None,
                merge_stderr: false,
                suppress_stderr: false,
            };
        }
    };
    let finish_stmt = |cur: &mut SimpleCmd, stages: &mut Vec<SimpleCmd>, conn: &mut Connector, stmts: &mut Vec<PipelineStmt>, next_conn: Connector| {
        finish_stage(cur, stages);
        if !stages.is_empty() {
            stmts.push(PipelineStmt {
                conn: *conn,
                stages: std::mem::take(stages),
            });
        }
        *conn = next_conn;
    };

    let mut i = 0usize;
    while i < tokens.len() {
        match &tokens[i] {
            Token::Semi => finish_stmt(&mut cur, &mut stages, &mut conn, &mut stmts, Connector::Always),
            Token::AndAnd => finish_stmt(&mut cur, &mut stages, &mut conn, &mut stmts, Connector::And),
            Token::OrOr => finish_stmt(&mut cur, &mut stages, &mut conn, &mut stmts, Connector::Or),
            Token::Pipe => finish_stage(&mut cur, &mut stages),
            Token::ErrToOut => cur.merge_stderr = true,
            Token::ErrNull => cur.suppress_stderr = true,
            Token::RedirOut => {
                if let Some(Token::Word(w)) = tokens.get(i + 1) {
                    cur.stdout_file = Some((w.clone(), false));
                    i += 1;
                }
            }
            Token::RedirAppend => {
                if let Some(Token::Word(w)) = tokens.get(i + 1) {
                    cur.stdout_file = Some((w.clone(), true));
                    i += 1;
                }
            }
            Token::RedirIn => {
                if let Some(Token::Word(w)) = tokens.get(i + 1) {
                    cur.stdin_file = Some(w.clone());
                    i += 1;
                }
            }
            Token::Word(w) => {
                if cur.argv.is_empty() {
                    if let Some((k, v)) = w.split_once('=') {
                        if is_valid_env_name(k) {
                            cur.assignments.push((k.to_string(), v.to_string()));
                            i += 1;
                            continue;
                        }
                    }
                }
                cur.argv.push(w.clone());
            }
        }
        i += 1;
    }
    finish_stmt(&mut cur, &mut stages, &mut conn, &mut stmts, Connector::Always);
    stmts
}

// ---------- LLM-Smart Output Condenser ----------
pub fn strip_ansi_and_cr(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            i += 2;
            while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                out.push('\n');
                i += 2;
            } else {
                // Progress-bar carriage return overwrite: discard current unfinished line
                if let Some(nl) = out.rfind('\n') {
                    out.truncate(nl + 1);
                } else {
                    out.clear();
                }
                i += 1;
            }
            continue;
        }
        let ch_start = i;
        while i < bytes.len() && bytes[i] != 0x1b && bytes[i] != b'\r' {
            i += 1;
        }
        out.push_str(&String::from_utf8_lossy(&bytes[ch_start..i]));
    }
    out
}

pub fn fold_repeated_lines(text: &str) -> String {
    let mut out = Vec::new();
    let mut prev: Option<&str> = None;
    let mut run = 0usize;
    let flush_run = |out: &mut Vec<String>, run: usize| {
        if run >= 4 {
            out.push(format!("  ... [repeated {}x]", run - 1));
        } else {
            for _ in 1..run {
                if let Some(last) = out.last().cloned() {
                    out.push(last);
                }
            }
        }
    };
    for ln in text.lines() {
        if prev == Some(ln) {
            run += 1;
        } else {
            if run > 1 {
                flush_run(&mut out, run);
            }
            out.push(ln.to_string());
            prev = Some(ln);
            run = 1;
        }
    }
    if run > 1 {
        flush_run(&mut out, run);
    }
    out.join("\n")
}

fn condense_and_spill(
    raw: &str,
    max_chars: usize,
    state_dir: &Path,
    cmd_seq: usize,
    quiet_io: bool,
) -> String {
    let clean = redact_secrets(&fold_repeated_lines(&strip_ansi_and_cr(raw)));
    let cap = max_chars.clamp(1000, 24000);
    if clean.len() <= cap {
        return clean;
    }
    let lines: Vec<&str> = clean.lines().collect();
    let head_budget = (cap * 36) / 100;
    let err_budget = (cap * 24) / 100;
    let tail_budget = (cap * 32) / 100;

    let mut head = String::new();
    let mut head_end = 0usize;
    for (idx, ln) in lines.iter().enumerate() {
        if head.len() + ln.len() + 1 > head_budget {
            break;
        }
        head.push_str(ln);
        head.push('\n');
        head_end = idx + 1;
    }

    let mut tail_rev = Vec::new();
    let mut tail_len = 0usize;
    let mut tail_start = lines.len();
    for idx in (head_end..lines.len()).rev() {
        let ln = lines[idx];
        if tail_len + ln.len() + 1 > tail_budget {
            break;
        }
        tail_rev.push(ln);
        tail_len += ln.len() + 1;
        tail_start = idx;
    }
    tail_rev.reverse();

    let mut seen_err = HashSet::new();
    let mut err_lines = Vec::new();
    let mut err_len = 0usize;
    for idx in head_end..tail_start {
        let ln = lines[idx];
        let low = ln.to_ascii_lowercase();
        if (low.contains("error")
            || low.contains("failed")
            || low.contains("warning")
            || low.contains("panic")
            || low.contains("traceback")
            || low.contains("exception"))
            && seen_err.insert(ln.trim())
            && err_lines.len() < 15
        {
            let fmt = format!("L{}: {}", idx + 1, truncate_chars(ln, 160));
            if err_len + fmt.len() + 1 > err_budget {
                break;
            }
            err_len += fmt.len() + 1;
            err_lines.push(fmt);
        }
    }

    let spill_note = if !quiet_io {
        let spill_dir = state_dir.join("shell-out");
        let spill_file = spill_dir.join(format!("cmd-{}.log", cmd_seq));
        if atomic_write_str(&spill_file, &clean).is_ok() {
            format!(
                "\n... [truncated {} -> {} chars, {} lines; full output saved to {}] ...\n",
                clean.len(),
                cap,
                lines.len(),
                spill_file.to_string_lossy().replace('\\', "/")
            )
        } else {
            format!("\n... [truncated {} -> {} chars, {} lines] ...\n", clean.len(), cap, lines.len())
        }
    } else {
        format!("\n... [truncated {} -> {} chars, {} lines] ...\n", clean.len(), cap, lines.len())
    };

    let mut out = head;
    out.push_str(&spill_note);
    if !err_lines.is_empty() {
        out.push_str("[Key error/warning lines from omitted middle]\n");
        out.push_str(&err_lines.join("\n"));
        out.push('\n');
    }
    if !tail_rev.is_empty() {
        out.push_str(&tail_rev.join("\n"));
    }
    out
}

// ---------- Path Helpers ----------
pub(crate) fn strip_win_verbatim(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        if rest.len() >= 2 && rest.as_bytes()[1] == b':' {
            return PathBuf::from(rest);
        }
    }
    p.to_path_buf()
}

fn normalize_lex(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn find_exe_in_path(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    if p.is_absolute() || name.contains('/') || name.contains('\\') {
        return if p.is_file() { Some(p.to_path_buf()) } else { None };
    }
    let path_env = std::env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_string())
            .split(';')
            .map(|e| e.trim().to_string())
            .filter(|e| !e.is_empty())
            .collect()
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(&path_env) {
        let cand = dir.join(name);
        if cand.is_file() && !is_windows_store_python_stub(&cand) {
            return Some(cand);
        }
        if cfg!(windows) {
            for ext in &exts {
                let ce = dir.join(format!("{}{}", name, ext));
                if ce.is_file() && !is_windows_store_python_stub(&ce) {
                    return Some(ce);
                }
            }
        }
    }
    None
}

fn is_windows_store_python_stub(p: &Path) -> bool {
    if !cfg!(windows) {
        return false;
    }
    let s = p.to_string_lossy().to_ascii_lowercase();
    if s.contains("windowsapps") && (s.ends_with("python.exe") || s.ends_with("python3.exe")) {
        return fs::metadata(p).map(|m| m.len() == 0).unwrap_or(true);
    }
    false
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<usize, String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {}", dst.display(), e))?;
    let mut count = 0usize;
    for ent in fs::read_dir(src).map_err(|e| e.to_string())?.flatten() {
        let sp = ent.path();
        let dp = dst.join(ent.file_name());
        if sp.is_dir() {
            count += copy_dir_recursive(&sp, &dp)?;
        } else {
            fs::copy(&sp, &dp).map_err(|e| format!("copy {} -> {}: {}", sp.display(), dp.display(), e))?;
            count += 1;
        }
    }
    Ok(count)
}

// ---------- LlmShell Runtime ----------
pub struct HandedOffChild {
    pub command: String,
    pub child: std::process::Child,
    pub out_path: PathBuf,
    pub err_path: PathBuf,
    pub elapsed_s: f64,
}

pub struct LlmShell {
    pub write_root: PathBuf,
    pub roots: BTreeMap<String, PathBuf>,
    pub state_dir: PathBuf,
    pub cwd: PathBuf,
    pub prev_cwd: PathBuf,
    pub env: BTreeMap<String, String>,
    pub history: Vec<String>,
    pub last_exit: i32,
    pub cmd_seq: usize,
    pub is_subagent: bool,
    pub allow_all_commands: bool,
    pub quiet_io: bool,
    pub has_remote: bool,
    pub bg_dir: Option<PathBuf>,
    pub auto_bg_on_timeout: bool,
    pub handed_off: Vec<HandedOffChild>,
}

impl LlmShell {
    pub fn new(
        write_root: PathBuf,
        roots: BTreeMap<String, PathBuf>,
        state_dir: PathBuf,
        is_subagent: bool,
        allow_all_commands: bool,
        quiet_io: bool,
        has_remote: bool,
    ) -> Self {
        let wr = strip_win_verbatim(&write_root);
        let clean_roots = roots
            .into_iter()
            .map(|(k, v)| (k, strip_win_verbatim(&v)))
            .collect();
        let cwd = wr.clone();
        Self {
            write_root: wr,
            roots: clean_roots,
            state_dir: strip_win_verbatim(&state_dir),
            prev_cwd: cwd.clone(),
            cwd,
            env: BTreeMap::new(),
            history: Vec::new(),
            last_exit: 0,
            cmd_seq: 0,
            is_subagent,
            allow_all_commands,
            quiet_io,
            has_remote,
            bg_dir: None,
            auto_bg_on_timeout: false,
            handed_off: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.cwd = self.write_root.clone();
        self.prev_cwd = self.write_root.clone();
        self.env.clear();
        self.last_exit = 0;
    }

    pub fn display_cwd(&self) -> String {
        if self.cwd == self.write_root {
            return ".".to_string();
        }
        if let Ok(rel) = self.cwd.strip_prefix(&self.write_root) {
            return rel.to_string_lossy().replace('\\', "/");
        }
        self.cwd.to_string_lossy().replace('\\', "/")
    }

    fn resolve_path(&self, raw: &str, write: bool) -> Result<PathBuf, String> {
        let mut p = raw.trim();
        if p.is_empty() {
            p = ".";
        }
        let mut base = self.cwd.clone();
        if let Some((alias, rest)) = p.split_once(':') {
            let is_win_drive = alias.len() == 1
                && alias.as_bytes()[0].is_ascii_alphabetic()
                && (rest.starts_with('/') || rest.starts_with('\\'));
            if !is_win_drive {
                if let Some(r) = self.roots.get(alias) {
                    base = r.clone();
                    p = if rest.is_empty() { "." } else { rest };
                }
            }
        }
        let exp = expand_tilde(p);
        let joined = if exp.is_absolute() { exp } else { base.join(exp) };
        let norm = normalize_lex(&joined);
        let canon_raw = fs::canonicalize(&norm).unwrap_or_else(|_| {
            if let Some(parent) = norm.parent() {
                if let Ok(cp) = fs::canonicalize(parent) {
                    if let Some(fnm) = norm.file_name() {
                        return cp.join(fnm);
                    }
                }
            }
            norm
        });
        let canon = strip_win_verbatim(&canon_raw);
        let ok = if write {
            canon == self.write_root || canon.starts_with(&self.write_root)
        } else {
            self.roots.values().any(|r| canon == *r || canon.starts_with(r))
                || canon == self.write_root
                || canon.starts_with(&self.write_root)
        };
        if !ok {
            let hint = if cfg!(windows) && raw.trim().starts_with('/') && self.has_remote {
                " (looks like a remote POSIX path — use remote_exec)"
            } else {
                ""
            };
            return Err(format!("path outside allowed roots: {}{}", raw, hint));
        }
        Ok(canon)
    }

    pub fn execute(
        &mut self,
        command: &str,
        cwd_override: Option<&str>,
        timeout_s: u64,
        max_chars: usize,
    ) -> String {
        let t0 = Instant::now();
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return format!("[lsh exit=0 | cwd={} | 0ms]", self.display_cwd());
        }
        if let Some(co) = cwd_override.filter(|s| !s.trim().is_empty() && s.trim() != ".") {
            match self.resolve_path(co, false) {
                Ok(dir) if dir.is_dir() => {
                    self.prev_cwd = self.cwd.clone();
                    self.cwd = dir;
                }
                Ok(_) => {
                    self.last_exit = 1;
                    return format!("error: cwd is not a directory: {}\n[lsh exit=1 | cwd={} | 0ms]", co, self.display_cwd());
                }
                Err(e) => {
                    self.last_exit = 1;
                    return format!("error: {}\n[lsh exit=1 | cwd={} | 0ms]", e, self.display_cwd());
                }
            }
        }
        self.cmd_seq += 1;
        self.history.push(trimmed.to_string());
        if self.history.len() > 100 {
            self.history.remove(0);
        }

        let raw_stmts = split_top_level_stmts(trimmed);
        let mut combined_out = String::new();
        let mut last_rc = 0i32;

        for (conn, raw_s) in raw_stmts {
            let run = match conn {
                Connector::Start | Connector::Always => true,
                Connector::And => last_rc == 0,
                Connector::Or => last_rc != 0,
            };
            if !run {
                continue;
            }
            // Tokenize & expand lazily per statement so `source .env && echo $VAR` sees loaded vars!
            let tokens = tokenize_and_expand(&raw_s, &self.env, &self.cwd, &self.prev_cwd, self.last_exit);
            let stmts = parse_statements(tokens);
            for stmt in stmts {
                let (rc, out, err) = self.eval_pipeline(&stmt.stages, timeout_s.clamp(1, 600));
                last_rc = rc;
                self.last_exit = rc;
                if !out.is_empty() {
                    if !combined_out.is_empty() && !combined_out.ends_with('\n') {
                        combined_out.push('\n');
                    }
                    combined_out.push_str(&out);
                }
                if !err.is_empty() {
                    if !combined_out.is_empty() && !combined_out.ends_with('\n') {
                        combined_out.push('\n');
                    }
                    combined_out.push_str("[stderr]\n");
                    combined_out.push_str(&err);
                }
            }
        }

        let elapsed_ms = t0.elapsed().as_millis();
        let body = if combined_out.trim().is_empty() {
            "(no output)".to_string()
        } else {
            condense_and_spill(
                combined_out.trim_end(),
                if max_chars == 0 { DEFAULT_SHELL_MAX_CHARS } else { max_chars },
                &self.state_dir,
                self.cmd_seq,
                self.quiet_io,
            )
        };
        let hint = if last_rc != 0 && self.has_remote && (trimmed.contains("/data/") || trimmed.contains("wt:") || trimmed.contains("repo:")) {
            "\n[hint: command mentions a remote POSIX/alias path — run it via `remote_exec`]"
        } else {
            ""
        };
        format!(
            "{}{}\n[lsh exit={} | cwd={} | {}ms]",
            body,
            hint,
            last_rc,
            self.display_cwd(),
            elapsed_ms
        )
    }

    fn eval_pipeline(&mut self, stages: &[SimpleCmd], timeout_s: u64) -> (i32, String, String) {
        let mut piped_in: Option<Vec<u8>> = None;
        let mut last_rc = 0i32;
        let mut all_err = String::new();

        for (idx, sc) in stages.iter().enumerate() {
            let is_last = idx + 1 == stages.len();
            // Pure variable assignments (`FOO=bar`) persist in session env.
            if sc.argv.is_empty() && !sc.assignments.is_empty() {
                for (k, v) in &sc.assignments {
                    self.env.insert(k.clone(), v.clone());
                }
                continue;
            }
            if sc.argv.is_empty() {
                continue;
            }
            let stdin_bytes = if let Some(ref inf) = sc.stdin_file {
                match self.resolve_path(inf, false).and_then(|p| fs::read(&p).map_err(|e| format!("{}: {}", inf, e))) {
                    Ok(b) => Some(b),
                    Err(e) => return (1, String::new(), e),
                }
            } else {
                piped_in.take()
            };

            let (rc, mut out, mut err) = self.eval_simple(sc, stdin_bytes.as_deref(), timeout_s);
            if sc.suppress_stderr {
                err.clear();
            }
            if sc.merge_stderr && !err.is_empty() {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(&err);
                err.clear();
            }
            if !err.is_empty() {
                if !all_err.is_empty() && !all_err.ends_with('\n') {
                    all_err.push('\n');
                }
                all_err.push_str(&err);
            }
            if let Some((ref outf, append)) = sc.stdout_file {
                if self.is_subagent {
                    return (1, String::new(), "redirection disabled in read-only subagent".to_string());
                }
                match self.resolve_path(outf, true) {
                    Ok(p) => {
                        let res = if append {
                            let mut prev = fs::read_to_string(&p).unwrap_or_default();
                            prev.push_str(&out);
                            atomic_write_str(&p, &prev)
                        } else {
                            atomic_write_str(&p, &out)
                        };
                        if let Err(e) = res {
                            return (1, String::new(), e);
                        }
                        out.clear();
                    }
                    Err(e) => return (1, String::new(), e),
                }
            }
            last_rc = rc;
            if !is_last {
                piped_in = Some(out.into_bytes());
            } else {
                return (last_rc, out, all_err);
            }
        }
        (last_rc, String::new(), all_err)
    }

    fn eval_simple(&mut self, sc: &SimpleCmd, stdin: Option<&[u8]>, timeout_s: u64) -> (i32, String, String) {
        let raw_cmd = sc.argv[0].as_str();
        let args = &sc.argv[1..];
        let cmd_low = raw_cmd.to_ascii_lowercase();
        let cmd = match cmd_low.as_str() {
            "dir" => "ls",
            "type" => "cat",
            "where" => "which",
            "copy" => "cp",
            "move" => "mv",
            "del" => "rm",
            other => other,
        };

        // Handle built-ins in-process (zero child spawn!)
        let bi: Option<(i32, String, String)> = match cmd {
            "cd" => Some(self.bi_cd(args)),
            "pwd" => Some((0, format!("{}\n", self.cwd.to_string_lossy().replace('\\', "/")), String::new())),
            "export" => Some(self.bi_export(args)),
            "unset" => {
                for k in args {
                    self.env.remove(k);
                }
                Some((0, String::new(), String::new()))
            }
            "env" => {
                let mut lines = Vec::new();
                for (k, v) in &self.env {
                    lines.push(format!("{}={}", k, redact_secrets(v)));
                }
                Some((0, if lines.is_empty() { String::new() } else { format!("{}\n", lines.join("\n")) }, String::new()))
            }
            "source" | "." => Some(self.bi_source(args)),
            "history" => {
                let lines: Vec<String> = self
                    .history
                    .iter()
                    .enumerate()
                    .map(|(i, h)| format!("{}: {}", i + 1, h))
                    .collect();
                Some((0, format!("{}\n", lines.join("\n")), String::new()))
            }
            "echo" => {
                let (no_nl, rest) = if args.first().map(|s| s.as_str()) == Some("-n") {
                    (true, &args[1..])
                } else {
                    (false, args)
                };
                let mut out = rest.join(" ");
                if !no_nl {
                    out.push('\n');
                }
                Some((0, out, String::new()))
            }
            "true" => Some((0, String::new(), String::new())),
            "false" => Some((1, String::new(), String::new())),
            "sleep" => {
                let secs: f64 = args.first().and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0_f64).clamp(0.0, 30.0);
                std::thread::sleep(Duration::from_secs_f64(secs));
                Some((0, String::new(), String::new()))
            }
            "which" => Some(self.bi_which(args)),
            "ls" => Some(self.bi_ls(args)),
            "cat" => Some(self.bi_cat(args, stdin)),
            "head" => Some(self.bi_head_tail(args, stdin, false)),
            "tail" => Some(self.bi_head_tail(args, stdin, true)),
            "wc" => Some(self.bi_wc(args, stdin)),
            "stat" => Some(self.bi_stat(args)),
            "sha256sum" => Some(self.bi_sha256(args, stdin)),
            "diff" => Some(self.bi_diff(args)),
            "grep" => Some(self.bi_grep(args, stdin)),
            "find" => Some(self.bi_find(args)),
            "jq" | "json" => Some(self.bi_jq(args, stdin)),
            "mkdir" => Some(self.bi_mkdir(args)),
            "touch" => Some(self.bi_touch(args)),
            "cp" => Some(self.bi_cp(args)),
            "mv" => Some(self.bi_mv(args)),
            "rm" => Some(self.bi_rm(args)),
            _ => None,
        };
        if let Some(res) = bi {
            return res;
        }

        // External program execution (headless, persistent cwd + env overlay)
        let joined_low = sc.argv.join(" ").to_ascii_lowercase();
        if !self.allow_all_commands || self.is_subagent {
            for bad in BLOCKED_SNIPPETS {
                if joined_low.contains(bad) {
                    return (1, String::new(), format!("blocked command pattern: {}", bad));
                }
            }
        }
        let mut exe = raw_cmd.to_string();
        let exe_stem = Path::new(&exe)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if self.is_subagent {
            let ok = if exe_stem == "git" {
                let sub = args.iter().find(|a| !a.starts_with('-')).map(|s| s.to_ascii_lowercase()).unwrap_or_default();
                !SUBAGENT_BLOCK_GIT_SUBS.contains(&sub.as_str())
            } else {
                READONLY_EXES.contains(&exe_stem.as_str())
                    || (matches!(exe_stem.as_str(), "python" | "python3" | "py") && args.iter().any(|a| a == "-c"))
                    || (exe_stem == "node" && args.iter().any(|a| a == "-e"))
            };
            if !ok {
                return (1, String::new(), format!("command '{}' disabled in read-only subagent", exe_stem));
            }
        }
        if cfg!(windows) && exe_stem == "python3" && find_exe_in_path("python3").is_none() {
            if let Some(py) = find_exe_in_path("python") {
                exe = py.to_string_lossy().into_owned();
            }
        }
        let mut cmd_proc = headless_command(&exe);
        let cwd_clean = strip_win_verbatim(&self.cwd);
        cmd_proc.args(args).current_dir(&cwd_clean);
        for (k, v) in &self.env {
            cmd_proc.env(k, v);
        }
        for (k, v) in &sc.assignments {
            cmd_proc.env(k, v);
        }
        if stdin.is_none() && self.auto_bg_on_timeout && !self.is_subagent {
            if let Some(ref bg_dir) = self.bg_dir {
                let _ = fs::create_dir_all(bg_dir);
                self.cmd_seq += 1;
                let tag = format!("lsh-{}-{}", std::process::id(), self.cmd_seq);
                let out_path = bg_dir.join(format!("{}.out", tag));
                let err_path = bg_dir.join(format!("{}.err", tag));
                if let (Ok(of), Ok(ef)) = (fs::File::create(&out_path), fs::File::create(&err_path)) {
                    cmd_proc
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::from(of))
                        .stderr(std::process::Stdio::from(ef));
                    match cmd_proc.spawn() {
                        Ok(mut child) => {
                            let t_start = Instant::now();
                            let deadline = t_start + Duration::from_secs(timeout_s.max(1));
                            loop {
                                match child.try_wait() {
                                    Ok(Some(st)) => {
                                        let code = st.code().unwrap_or(1);
                                        let out_s = fs::read(&out_path)
                                            .map(|b| String::from_utf8_lossy(&b).into_owned())
                                            .unwrap_or_default();
                                        let err_s = fs::read(&err_path)
                                            .map(|b| String::from_utf8_lossy(&b).into_owned())
                                            .unwrap_or_default();
                                        let _ = fs::remove_file(&out_path);
                                        let _ = fs::remove_file(&err_path);
                                        return (code, out_s, err_s);
                                    }
                                    Ok(None) if Instant::now() >= deadline => {
                                        let idx = self.handed_off.len();
                                        let disp = if args.is_empty() {
                                            exe.clone()
                                        } else {
                                            format!("{} {}", exe, args.join(" "))
                                        };
                                        self.handed_off.push(HandedOffChild {
                                            command: disp,
                                            child,
                                            out_path,
                                            err_path,
                                            elapsed_s: t_start.elapsed().as_secs_f64(),
                                        });
                                        return (0, format!("[LSH_AUTO_BG_PLACEHOLDER idx={}]", idx), String::new());
                                    }
                                    Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                                    Err(e) => {
                                        let _ = fs::remove_file(&out_path);
                                        let _ = fs::remove_file(&err_path);
                                        return (127, String::new(), format!("wait error ({}): {}", exe, e));
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = fs::remove_file(&out_path);
                            let _ = fs::remove_file(&err_path);
                            return (127, String::new(), format!("command failed ({}): {}", exe, e));
                        }
                    }
                }
            }
        }
        match run_process_with_timeout(cmd_proc, stdin, timeout_s) {
            Ok((code, out, err)) => (code, out, err),
            Err(e) => (127, String::new(), format!("command failed ({}): {}", exe, e)),
        }
    }

    // ---------- Built-in Implementations ----------
    fn bi_cd(&mut self, args: &[String]) -> (i32, String, String) {
        let target = args.first().map(|s| s.as_str()).unwrap_or("~");
        let resolved = if target == "-" {
            Ok(self.prev_cwd.clone())
        } else {
            self.resolve_path(target, false)
        };
        match resolved {
            Ok(p) if p.is_dir() => {
                self.prev_cwd = self.cwd.clone();
                self.cwd = p;
                (0, String::new(), String::new())
            }
            Ok(_) => (1, String::new(), format!("cd: not a directory: {}", target)),
            Err(e) => (1, String::new(), format!("cd: {}", e)),
        }
    }

    fn bi_export(&mut self, args: &[String]) -> (i32, String, String) {
        if args.is_empty() {
            let lines: Vec<String> = self
                .env
                .iter()
                .map(|(k, v)| format!("export {}={}", k, redact_secrets(v)))
                .collect();
            return (0, if lines.is_empty() { String::new() } else { format!("{}\n", lines.join("\n")) }, String::new());
        }
        for a in args {
            if let Some((k, v)) = a.split_once('=') {
                if is_valid_env_name(k) {
                    self.env.insert(k.to_string(), v.to_string());
                } else {
                    return (1, String::new(), format!("export: invalid identifier '{}'", k));
                }
            }
        }
        (0, String::new(), String::new())
    }

    fn bi_source(&mut self, args: &[String]) -> (i32, String, String) {
        let Some(p_raw) = args.first() else {
            return (1, String::new(), "source: missing file path".to_string());
        };
        let p = match self.resolve_path(p_raw, false) {
            Ok(x) => x,
            Err(e) => return (1, String::new(), format!("source: {}", e)),
        };
        let txt = match fs::read_to_string(&p) {
            Ok(t) => t,
            Err(e) => return (1, String::new(), format!("source {}: {}", p_raw, e)),
        };
        let mut loaded = 0usize;
        for raw_ln in txt.lines() {
            let t = raw_ln.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let body = t.strip_prefix("export ").unwrap_or(t).trim();
            if let Some((k, v)) = body.split_once('=') {
                let key = k.trim();
                let mut val = v.trim();
                if (val.starts_with('"') && val.ends_with('"')) || (val.starts_with('\'') && val.ends_with('\'')) {
                    if val.len() >= 2 {
                        val = &val[1..val.len() - 1];
                    }
                }
                if is_valid_env_name(key) {
                    self.env.insert(key.to_string(), val.to_string());
                    loaded += 1;
                }
            }
        }
        (0, format!("sourced {} vars from {}\n", loaded, p_raw), String::new())
    }

    fn bi_which(&self, args: &[String]) -> (i32, String, String) {
        let mut out = Vec::new();
        let mut rc = 0i32;
        for name in args {
            if let Some(p) = find_exe_in_path(name) {
                out.push(p.to_string_lossy().replace('\\', "/"));
            } else {
                rc = 1;
            }
        }
        (rc, if out.is_empty() { String::new() } else { format!("{}\n", out.join("\n")) }, String::new())
    }

    fn bi_ls(&self, args: &[String]) -> (i32, String, String) {
        let mut show_all = false;
        let mut long = false;
        let mut paths = Vec::new();
        for a in args {
            if a.starts_with('-') && a.len() > 1 && !a.starts_with("--") {
                for ch in a[1..].chars() {
                    if ch == 'a' || ch == 'A' {
                        show_all = true;
                    } else if ch == 'l' {
                        long = true;
                    }
                }
            } else {
                paths.push(a.as_str());
            }
        }
        if paths.is_empty() {
            paths.push(".");
        }
        let mut out = Vec::new();
        for raw in paths {
            let p = match self.resolve_path(raw, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), format!("ls: {}", e)),
            };
            if p.is_file() {
                let sz = p.metadata().map(|m| m.len()).unwrap_or(0);
                out.push(if long { format!("- {:>8} {}", sz, raw) } else { raw.to_string() });
                continue;
            }
            let rd = match fs::read_dir(&p) {
                Ok(r) => r,
                Err(e) => return (1, String::new(), format!("ls {}: {}", raw, e)),
            };
            let mut items = Vec::new();
            for ent in rd.flatten().take(300) {
                let name = ent.file_name().to_string_lossy().into_owned();
                if !show_all && name.starts_with('.') {
                    continue;
                }
                let meta = ent.metadata().ok();
                let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
                let sz = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                let line = if long {
                    format!("{} {:>8} {}{}", if is_dir { "d" } else { "-" }, sz, name, if is_dir { "/" } else { "" })
                } else {
                    format!("{}{}", name, if is_dir { "/" } else { "" })
                };
                items.push((name.to_ascii_lowercase(), line));
            }
            items.sort_by(|a, b| a.0.cmp(&b.0));
            for (_, ln) in items {
                out.push(ln);
            }
        }
        (0, if out.is_empty() { String::new() } else { format!("{}\n", out.join("\n")) }, String::new())
    }

    fn bi_cat(&self, args: &[String], stdin: Option<&[u8]>) -> (i32, String, String) {
        let mut numbered = false;
        let mut files = Vec::new();
        for a in args {
            if a == "-n" || a == "--number" {
                numbered = true;
            } else {
                files.push(a.as_str());
            }
        }
        if files.is_empty() {
            let txt = stdin.map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default();
            if numbered {
                let out: Vec<String> = txt.lines().enumerate().map(|(i, l)| format!("{}: {}", i + 1, l)).collect();
                return (0, if out.is_empty() { String::new() } else { format!("{}\n", out.join("\n")) }, String::new());
            }
            return (0, txt, String::new());
        }
        let mut out = String::new();
        for spec in files {
            // Support `path:start:end` slice syntax (while preserving Windows `C:/...` drive prefix)
            let (path_part, slice_opt) = parse_cat_slice(spec);
            let p = match self.resolve_path(path_part, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), format!("cat: {}", e)),
            };
            let bytes = match fs::read(&p) {
                Ok(b) => b,
                Err(e) => return (1, String::new(), format!("cat {}: {}", path_part, e)),
            };
            let txt = String::from_utf8_lossy(&bytes);
            if let Some((st, ed)) = slice_opt {
                for (idx, ln) in txt.lines().enumerate() {
                    let ln_no = idx + 1;
                    if ln_no >= st && ln_no <= ed {
                        if numbered {
                            out.push_str(&format!("{}: {}\n", ln_no, ln));
                        } else {
                            out.push_str(ln);
                            out.push('\n');
                        }
                    }
                }
            } else if numbered {
                for (idx, ln) in txt.lines().enumerate() {
                    out.push_str(&format!("{}: {}\n", idx + 1, ln));
                }
            } else {
                out.push_str(&txt);
                if !txt.is_empty() && !txt.ends_with('\n') {
                    out.push('\n');
                }
            }
        }
        (0, out, String::new())
    }

    fn bi_head_tail(&self, args: &[String], stdin: Option<&[u8]>, is_tail: bool) -> (i32, String, String) {
        let mut n = 20usize;
        let mut files = Vec::new();
        let mut i = 0usize;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "-n" && i + 1 < args.len() {
                n = args[i + 1].parse().unwrap_or(20);
                i += 2;
                continue;
            }
            if let Some(num) = a.strip_prefix("-n") {
                if let Ok(v) = num.parse::<usize>() {
                    n = v;
                    i += 1;
                    continue;
                }
            }
            if let Some(num) = a.strip_prefix('-') {
                if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                    n = num.parse().unwrap_or(20);
                    i += 1;
                    continue;
                }
            }
            files.push(a);
            i += 1;
        }
        let txt = if let Some(fp) = files.first() {
            let p = match self.resolve_path(fp, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), e),
            };
            match fs::read(&p) {
                Ok(b) => String::from_utf8_lossy(&b).into_owned(),
                Err(e) => return (1, String::new(), format!("{}: {}", fp, e)),
            }
        } else {
            stdin.map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default()
        };
        let lines: Vec<&str> = txt.lines().collect();
        let picked = if is_tail {
            &lines[lines.len().saturating_sub(n)..]
        } else {
            &lines[..lines.len().min(n)]
        };
        (0, if picked.is_empty() { String::new() } else { format!("{}\n", picked.join("\n")) }, String::new())
    }

    fn bi_wc(&self, args: &[String], stdin: Option<&[u8]>) -> (i32, String, String) {
        let mut only_l = false;
        let mut only_w = false;
        let mut only_c = false;
        let mut files = Vec::new();
        for a in args {
            if a.starts_with('-') && a.len() > 1 {
                for ch in a[1..].chars() {
                    match ch {
                        'l' => only_l = true,
                        'w' => only_w = true,
                        'c' | 'm' => only_c = true,
                        _ => {}
                    }
                }
            } else {
                files.push(a.as_str());
            }
        }
        let show_all = !only_l && !only_w && !only_c;
        let fmt_counts = |bytes: &[u8], label: &str| -> String {
            let txt = String::from_utf8_lossy(bytes);
            let nl = txt.lines().count();
            let nw = txt.split_whitespace().count();
            let nc = bytes.len();
            let mut parts = Vec::new();
            if show_all || only_l { parts.push(format!("{}", nl)); }
            if show_all || only_w { parts.push(format!("{}", nw)); }
            if show_all || only_c { parts.push(format!("{}", nc)); }
            if !label.is_empty() { parts.push(label.to_string()); }
            parts.join(" ")
        };
        if files.is_empty() {
            return (0, format!("{}\n", fmt_counts(stdin.unwrap_or(&[]), "")), String::new());
        }
        let mut out = Vec::new();
        for fp in files {
            let p = match self.resolve_path(fp, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), format!("wc: {}", e)),
            };
            match fs::read(&p) {
                Ok(b) => out.push(fmt_counts(&b, fp)),
                Err(e) => return (1, String::new(), format!("wc {}: {}", fp, e)),
            }
        }
        (0, format!("{}\n", out.join("\n")), String::new())
    }

    fn bi_stat(&self, args: &[String]) -> (i32, String, String) {
        if args.is_empty() {
            return (1, String::new(), "stat: missing path".to_string());
        }
        let mut out = Vec::new();
        for fp in args {
            let p = match self.resolve_path(fp, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), format!("stat: {}", e)),
            };
            match fs::metadata(&p) {
                Ok(m) => {
                    let kind = if m.is_dir() { "dir" } else if m.is_file() { "file" } else { "other" };
                    out.push(format!("{} | type={} | size={}B | readonly={}", fp, kind, m.len(), m.permissions().readonly()));
                }
                Err(e) => return (1, String::new(), format!("stat {}: {}", fp, e)),
            }
        }
        (0, format!("{}\n", out.join("\n")), String::new())
    }

    fn bi_sha256(&self, args: &[String], stdin: Option<&[u8]>) -> (i32, String, String) {
        if args.is_empty() {
            return (0, format!("{}  -\n", sha256_hex(stdin.unwrap_or(&[]))), String::new());
        }
        let mut out = Vec::new();
        for fp in args {
            let p = match self.resolve_path(fp, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), format!("sha256sum: {}", e)),
            };
            match fs::read(&p) {
                Ok(b) => out.push(format!("{}  {}", sha256_hex(&b), fp)),
                Err(e) => return (1, String::new(), format!("sha256sum {}: {}", fp, e)),
            }
        }
        (0, format!("{}\n", out.join("\n")), String::new())
    }

    fn bi_diff(&self, args: &[String]) -> (i32, String, String) {
        let files: Vec<&str> = args.iter().map(|s| s.as_str()).filter(|a| !a.starts_with('-')).collect();
        if files.len() < 2 {
            return (2, String::new(), "diff: requires two file paths".to_string());
        }
        let p1 = match self.resolve_path(files[0], false) {
            Ok(x) => x,
            Err(e) => return (2, String::new(), e),
        };
        let p2 = match self.resolve_path(files[1], false) {
            Ok(x) => x,
            Err(e) => return (2, String::new(), e),
        };
        let a = fs::read_to_string(&p1).unwrap_or_default();
        let b = fs::read_to_string(&p2).unwrap_or_default();
        if a == b {
            return (0, String::new(), String::new());
        }
        let la: Vec<&str> = a.lines().collect();
        let lb: Vec<&str> = b.lines().collect();
        let max_l = la.len().max(lb.len());
        let mut out = vec![format!("--- {}", files[0]), format!("+++ {}", files[1])];
        let mut emitted = 0usize;
        for i in 0..max_l {
            let va = la.get(i).copied();
            let vb = lb.get(i).copied();
            if va != vb {
                if let Some(s) = va {
                    out.push(format!("-{}: {}", i + 1, s));
                    emitted += 1;
                }
                if let Some(s) = vb {
                    out.push(format!("+{}: {}", i + 1, s));
                    emitted += 1;
                }
                if emitted >= 120 {
                    out.push("... (diff truncated at 120 changed lines)".to_string());
                    break;
                }
            }
        }
        (1, format!("{}\n", out.join("\n")), String::new())
    }

    fn bi_grep(&self, args: &[String], stdin: Option<&[u8]>) -> (i32, String, String) {
        let mut icase = false;
        let mut line_no = false;
        let mut invert = false;
        let mut count_only = false;
        let mut max_hits = 100usize;
        let mut positional = Vec::new();
        let mut i = 0usize;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "-m" && i + 1 < args.len() {
                max_hits = args[i + 1].parse().unwrap_or(100);
                i += 2;
                continue;
            }
            if a.starts_with('-') && a.len() > 1 && a != "--" {
                for ch in a[1..].chars() {
                    match ch {
                        'i' => icase = true,
                        'n' => line_no = true,
                        'v' => invert = true,
                        'c' => count_only = true,
                        _ => {}
                    }
                }
                i += 1;
                continue;
            }
            positional.push(a);
            i += 1;
        }
        let Some(&pat) = positional.first() else {
            return (2, String::new(), "grep: missing pattern".to_string());
        };
        let pat_low = pat.to_ascii_lowercase();
        let is_match = |ln: &str| -> bool {
            let m = if icase { ln.to_ascii_lowercase().contains(&pat_low) } else { ln.contains(pat) };
            if invert { !m } else { m }
        };
        if positional.len() == 1 && stdin.is_some() {
            let txt = String::from_utf8_lossy(stdin.unwrap());
            let mut hits = Vec::new();
            for (idx, ln) in txt.lines().enumerate() {
                if is_match(ln) {
                    if line_no {
                        hits.push(format!("{}:{}", idx + 1, ln));
                    } else {
                        hits.push(ln.to_string());
                    }
                    if hits.len() >= max_hits && !count_only {
                        break;
                    }
                }
            }
            if count_only {
                return (0, format!("{}\n", hits.len()), String::new());
            }
            return if hits.is_empty() {
                (1, String::new(), String::new())
            } else {
                (0, format!("{}\n", hits.join("\n")), String::new())
            };
        }
        let targets: Vec<&str> = if positional.len() > 1 { positional[1..].to_vec() } else { vec!["."] };
        let mut hits = Vec::new();
        let mut total_count = 0usize;
        for raw in targets {
            let p = match self.resolve_path(raw, false) {
                Ok(x) => x,
                Err(e) => return (2, String::new(), format!("grep: {}", e)),
            };
            let files = if p.is_file() { vec![p.clone()] } else { walk_workspace_files(&p, 2000) };
            for fp in files {
                if fp.metadata().map(|m| m.len() > 2_000_000).unwrap_or(true) {
                    continue;
                }
                let Ok(bytes) = fs::read(&fp) else { continue };
                if bytes.iter().take(512).any(|&b| b == 0) {
                    continue;
                }
                let txt = String::from_utf8_lossy(&bytes);
                let rel = fp.strip_prefix(&self.cwd).unwrap_or(&fp).to_string_lossy().replace('\\', "/");
                for (idx, ln) in txt.lines().enumerate() {
                    if is_match(ln) {
                        total_count += 1;
                        if !count_only && hits.len() < max_hits {
                            if line_no || p.is_dir() {
                                hits.push(format!("{}:{}: {}", rel, idx + 1, truncate_chars(ln, 200)));
                            } else {
                                hits.push(truncate_chars(ln, 200));
                            }
                        }
                    }
                }
            }
        }
        if count_only {
            return (0, format!("{}\n", total_count), String::new());
        }
        if hits.is_empty() {
            (1, String::new(), String::new())
        } else {
            (0, format!("{}\n", hits.join("\n")), String::new())
        }
    }

    fn bi_find(&self, args: &[String]) -> (i32, String, String) {
        let mut root_raw = ".";
        let mut name_glob = "*";
        let mut ftype = "any";
        let mut max_depth = 12usize;
        let mut i = 0usize;
        if let Some(first) = args.first() {
            if !first.starts_with('-') {
                root_raw = first.as_str();
                i = 1;
            }
        }
        while i < args.len() {
            match args[i].as_str() {
                "-name" | "-iname" if i + 1 < args.len() => {
                    name_glob = args[i + 1].as_str();
                    i += 2;
                }
                "-type" if i + 1 < args.len() => {
                    ftype = args[i + 1].as_str();
                    i += 2;
                }
                "-maxdepth" if i + 1 < args.len() => {
                    max_depth = args[i + 1].parse().unwrap_or(12);
                    i += 2;
                }
                _ => i += 1,
            }
        }
        let root = match self.resolve_path(root_raw, false) {
            Ok(x) => x,
            Err(e) => return (1, String::new(), format!("find: {}", e)),
        };
        let mut out = Vec::new();
        let mut stack = vec![(root.clone(), 0usize)];
        while let Some((dir, depth)) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else { continue };
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
            entries.sort();
            for p in entries {
                let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let is_dir = p.is_dir();
                if is_dir && matches!(nm, ".git" | "target" | "node_modules" | "__pycache__" | ".venv") {
                    continue;
                }
                let type_ok = match ftype {
                    "f" => !is_dir,
                    "d" => is_dir,
                    _ => true,
                };
                if type_ok && glob_matches(name_glob, nm) {
                    let rel = p.strip_prefix(&root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                    out.push(rel);
                    if out.len() >= 200 {
                        return (0, format!("{}\n", out.join("\n")), String::new());
                    }
                }
                if is_dir && depth + 1 < max_depth {
                    stack.push((p, depth + 1));
                }
            }
        }
        (0, if out.is_empty() { String::new() } else { format!("{}\n", out.join("\n")) }, String::new())
    }

    fn bi_jq(&self, args: &[String], stdin: Option<&[u8]>) -> (i32, String, String) {
        let query = args.first().map(|s| s.as_str()).unwrap_or(".");
        let raw = if let Some(fp) = args.get(1) {
            let p = match self.resolve_path(fp, false) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), e),
            };
            match fs::read_to_string(&p) {
                Ok(t) => t,
                Err(e) => return (1, String::new(), e.to_string()),
            }
        } else {
            stdin.map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default()
        };
        let val = match json::parse(raw.trim()) {
            Ok(v) => v,
            Err(e) => return (1, String::new(), format!("jq parse error: {}", e)),
        };
        let res = query_json_path(&val, query);
        let out = match res {
            Some(json::Val::Str(s)) => format!("{}\n", s),
            Some(other) => format!("{}\n", other.to_json()),
            None => "null\n".to_string(),
        };
        (0, out, String::new())
    }

    fn bi_mkdir(&self, args: &[String]) -> (i32, String, String) {
        if self.is_subagent {
            return (1, String::new(), "mkdir disabled in read-only subagent".to_string());
        }
        for a in args {
            if a.starts_with('-') {
                continue;
            }
            match self.resolve_path(a, true) {
                Ok(p) => {
                    if let Err(e) = fs::create_dir_all(&p) {
                        return (1, String::new(), format!("mkdir {}: {}", a, e));
                    }
                }
                Err(e) => return (1, String::new(), format!("mkdir: {}", e)),
            }
        }
        (0, String::new(), String::new())
    }

    fn bi_touch(&self, args: &[String]) -> (i32, String, String) {
        if self.is_subagent {
            return (1, String::new(), "touch disabled in read-only subagent".to_string());
        }
        for a in args {
            match self.resolve_path(a, true) {
                Ok(p) => {
                    if !p.exists() {
                        if let Err(e) = atomic_write_str(&p, "") {
                            return (1, String::new(), e);
                        }
                    }
                }
                Err(e) => return (1, String::new(), format!("touch: {}", e)),
            }
        }
        (0, String::new(), String::new())
    }

    fn bi_cp(&self, args: &[String]) -> (i32, String, String) {
        if self.is_subagent {
            return (1, String::new(), "cp disabled in read-only subagent".to_string());
        }
        let mut recursive = false;
        let mut pos = Vec::new();
        for a in args {
            if a == "-r" || a == "-R" || a == "-rf" {
                recursive = true;
            } else if !a.starts_with('-') {
                pos.push(a.as_str());
            }
        }
        if pos.len() < 2 {
            return (1, String::new(), "cp: requires src and dst".to_string());
        }
        let src = match self.resolve_path(pos[0], false) {
            Ok(x) => x,
            Err(e) => return (1, String::new(), format!("cp: {}", e)),
        };
        let dst = match self.resolve_path(pos[1], true) {
            Ok(x) => x,
            Err(e) => return (1, String::new(), format!("cp: {}", e)),
        };
        if src.is_dir() {
            if !recursive {
                return (1, String::new(), "cp: omitting directory (pass -r)".to_string());
            }
            return match copy_dir_recursive(&src, &dst) {
                Ok(n) => (0, format!("copied {} file(s)\n", n), String::new()),
                Err(e) => (1, String::new(), e),
            };
        }
        let target = if dst.is_dir() {
            dst.join(src.file_name().unwrap_or_default())
        } else {
            if let Some(par) = dst.parent() {
                let _ = fs::create_dir_all(par);
            }
            dst
        };
        match fs::copy(&src, &target) {
            Ok(n) => (0, format!("copied {} bytes\n", n), String::new()),
            Err(e) => (1, String::new(), format!("cp: {}", e)),
        }
    }

    fn bi_mv(&self, args: &[String]) -> (i32, String, String) {
        if self.is_subagent {
            return (1, String::new(), "mv disabled in read-only subagent".to_string());
        }
        let pos: Vec<&str> = args.iter().map(|s| s.as_str()).filter(|a| !a.starts_with('-')).collect();
        if pos.len() < 2 {
            return (1, String::new(), "mv: requires src and dst".to_string());
        }
        let src = match self.resolve_path(pos[0], true) {
            Ok(x) => x,
            Err(e) => return (1, String::new(), format!("mv: {}", e)),
        };
        let dst = match self.resolve_path(pos[1], true) {
            Ok(x) => x,
            Err(e) => return (1, String::new(), format!("mv: {}", e)),
        };
        let target = if dst.is_dir() {
            dst.join(src.file_name().unwrap_or_default())
        } else {
            if let Some(par) = dst.parent() {
                let _ = fs::create_dir_all(par);
            }
            dst
        };
        match fs::rename(&src, &target) {
            Ok(()) => (0, String::new(), String::new()),
            Err(e) => (1, String::new(), format!("mv: {}", e)),
        }
    }

    fn bi_rm(&self, args: &[String]) -> (i32, String, String) {
        if self.is_subagent {
            return (1, String::new(), "rm disabled in read-only subagent".to_string());
        }
        let mut recursive = false;
        let mut force = false;
        let mut pos = Vec::new();
        for a in args {
            if a.starts_with('-') && a.len() > 1 {
                for ch in a[1..].chars() {
                    if ch == 'r' || ch == 'R' { recursive = true; }
                    if ch == 'f' { force = true; }
                }
            } else {
                pos.push(a.as_str());
            }
        }
        for raw in pos {
            let p = match self.resolve_path(raw, true) {
                Ok(x) => x,
                Err(e) => return (1, String::new(), format!("rm: {}", e)),
            };
            if p == self.write_root
                || p.components().any(|c| c.as_os_str() == ".git")
            {
                return (1, String::new(), format!("rm: refused to delete protected path: {}", raw));
            }
            if !p.exists() {
                if force {
                    continue;
                }
                return (1, String::new(), format!("rm: not found: {}", raw));
            }
            let res = if p.is_dir() {
                if !recursive {
                    return (1, String::new(), format!("rm: is a directory (pass -r): {}", raw));
                }
                fs::remove_dir_all(&p)
            } else {
                fs::remove_file(&p)
            };
            if let Err(e) = res {
                return (1, String::new(), format!("rm {}: {}", raw, e));
            }
        }
        (0, String::new(), String::new())
    }
}

pub fn query_json_path(val: &json::Val, query: &str) -> Option<json::Val> {
    let q = query.trim();
    if q.is_empty() || q == "." {
        return Some(val.clone());
    }
    let q = q.trim_start_matches('.');
    let mut cur = val;
    for raw_seg in q.split('.') {
        let seg = raw_seg.trim();
        if seg.is_empty() {
            continue;
        }
        if seg == "keys" {
            if let json::Val::Obj(m) = cur {
                return Some(json::Val::Arr(m.keys().cloned().map(json::Val::Str).collect()));
            }
            return None;
        }
        if seg == "len" || seg == "length" {
            let n = match cur {
                json::Val::Arr(a) => a.len(),
                json::Val::Obj(m) => m.len(),
                json::Val::Str(s) => s.len(),
                _ => 0,
            };
            return Some(json::Val::Num(n as f64));
        }
        // Handle `arr[0]` or `[0]` or `0`
        if let Some((name, rest)) = seg.split_once('[') {
            if !name.is_empty() {
                cur = cur.get(name)?;
            }
            let idx_str = rest.trim_end_matches(']');
            let idx: usize = idx_str.parse().ok()?;
            cur = cur.as_arr()?.get(idx)?;
        } else if let Ok(idx) = seg.parse::<usize>() {
            cur = cur.as_arr()?.get(idx)?;
        } else {
            cur = cur.get(seg)?;
        }
    }
    Some(cur.clone())
}

fn parse_cat_slice(spec: &str) -> (&str, Option<(usize, usize)>) {
    // Skip Windows drive colon `C:/...`
    let search_from = if spec.len() >= 2 && spec.as_bytes()[0].is_ascii_alphabetic() && spec.as_bytes()[1] == b':' {
        2
    } else {
        0
    };
    if let Some(rel) = spec[search_from..].find(':') {
        let pos = search_from + rel;
        let path = &spec[..pos];
        let rest = &spec[pos + 1..];
        if let Some((s, e)) = rest.split_once(':') {
            if let (Ok(st), Ok(ed)) = (s.parse::<usize>(), e.parse::<usize>()) {
                return (path, Some((st.max(1), ed.max(st.max(1)))));
            }
        }
    }
    (spec, None)
}

/// Standalone CLI entry point for `ferrum sh [-c "<command>"] [--cwd <dir>] [--timeout <sec>]`.
pub fn run_cli_sh(args: &[String]) -> i32 {
    let mut cmd_str: Option<String> = None;
    let mut cwd_opt: Option<String> = None;
    let mut timeout_s = 60u64;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "ferrum sh — local-LLM-optimized cross-platform stateful shell\n\
                     \n\
                     Usage:\n\
                       ferrum sh -c \"<command>\" [--cwd <dir>] [--timeout <sec>]\n\
                       ferrum sh [--cwd <dir>]"
                );
                return 0;
            }
            "-c" if i + 1 < args.len() => {
                i += 1;
                cmd_str = Some(args[i].clone());
            }
            "--cwd" if i + 1 < args.len() => {
                i += 1;
                cwd_opt = Some(args[i].clone());
            }
            "--timeout" if i + 1 < args.len() => {
                i += 1;
                timeout_s = args[i].parse().unwrap_or(60);
            }
            _ => {}
        }
        i += 1;
    }
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let root_canon = strip_win_verbatim(&fs::canonicalize(&root).unwrap_or(root));
    let mut roots = BTreeMap::new();
    roots.insert("workspace".to_string(), root_canon.clone());
    let state_dir = root_canon.join(".qwen-harness");
    let mut sh = LlmShell::new(root_canon, roots, state_dir, false, true, false, false);

    if let Some(c) = cmd_str {
        let out = sh.execute(&c, cwd_opt.as_deref(), timeout_s, DEFAULT_SHELL_MAX_CHARS);
        println!("{}", out);
        return sh.last_exit;
    }
    if let Some(co) = cwd_opt {
        let _ = sh.execute(&format!("cd \"{}\"", co), None, timeout_s, DEFAULT_SHELL_MAX_CHARS);
    }
    println!("ferrum sh (lsh) — type 'exit' to quit");
    let stdin = io::stdin();
    loop {
        print!("lsh:{}> ", sh.display_cwd());
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let t = line.trim();
        if matches!(t, "exit" | "quit") {
            break;
        }
        if !t.is_empty() {
            println!("{}", sh.execute(t, None, timeout_s, DEFAULT_SHELL_MAX_CHARS));
        }
    }
    sh.last_exit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llm_shell_stateful_builtins_pipelines_condenser_and_sandbox() {
        let tmp = std::env::temp_dir().join(format!("ferrum_lsh_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("sub")).unwrap();
        let root = fs::canonicalize(&tmp).unwrap();
        fs::write(root.join("sub/data.txt"), "alpha\nbeta needle\ngamma\ndelta needle\nepsilon\n").unwrap();
        fs::write(root.join("sub/.env"), "export APP_ENV=staging\nMY_PORT=9090\n").unwrap();
        fs::write(root.join("a.txt"), "line1\nold\nline3\n").unwrap();
        fs::write(root.join("b.txt"), "line1\nnew\nline3\n").unwrap();

        let mut roots = BTreeMap::new();
        roots.insert("workspace".to_string(), root.clone());
        let mut sh = LlmShell::new(root.clone(), roots.clone(), root.join(".qwen-harness"), false, true, false, false);

        // Persistent cd, export, source .env, &&, ||, pipe chain
        let r1 = sh.execute("cd sub && source .env && export EXTRA=ok && echo $APP_ENV:$MY_PORT:$EXTRA", None, 10, 4000);
        assert!(r1.contains("staging:9090:ok"), "got: {}", r1);
        assert!(r1.contains("exit=0 | cwd=sub"), "got: {}", r1);

        // cwd persists across separate calls!
        let r2 = sh.execute("cat -n data.txt:2:4 | grep needle | wc -l", None, 10, 4000);
        assert!(r2.starts_with('2'), "got: {}", r2);

        // Short-circuit `||` and PowerShell `$env:` idiom
        let r3 = sh.execute("false || $env:PS_OK=\"yes\" && echo $env:PS_OK", None, 10, 4000);
        assert!(r3.contains("yes"), "got: {}", r3);

        // Built-in jq query & sha256sum & diff
        let r4 = sh.execute("echo '{\"a\":{\"b\":42}}' | jq a.b", None, 10, 4000);
        assert!(r4.starts_with("42"), "got: {}", r4);
        let r5 = sh.execute("cd .. && diff -u a.txt b.txt", None, 10, 4000);
        assert!(r5.contains("-2: old") && r5.contains("+2: new") && r5.contains("exit=1"), "got: {}", r5);
        let r6 = sh.execute("sha256sum a.txt", None, 10, 4000);
        assert!(r6.contains("  a.txt") && r6.len() > 64, "got: {}", r6);
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

        // ANSI strip + repeat-line folding + spill-to-file log creation
        let mut big = String::from("\x1b[32mSTART HEADER\x1b[0m\n");
        for _ in 0..80 {
            big.push_str("verbose build progress item 01234567890123456789\n");
        }
        big.push_str("ERROR: synthetic failure marker\n");
        for i in 0..120 {
            big.push_str(&format!("tail log line {} padding abcdefghijklmnopqrstuvwxyz\n", i));
        }
        let condensed = condense_and_spill(&big, 1200, &root.join(".qwen-harness"), 7, false);
        assert!(!condensed.contains("\x1b["));
        assert!(condensed.contains("[repeated 79x]"));
        assert!(condensed.contains("ERROR: synthetic failure marker"));
        assert!(root.join(".qwen-harness/shell-out/cmd-7.log").exists());

        // Read-only subagent refuses mutating built-ins & redirection
        let mut ro = LlmShell::new(root.clone(), roots, root.join(".qwen-harness"), true, false, true, false);
        let rr1 = ro.execute("mkdir forbidden", None, 10, 4000);
        assert!(rr1.contains("disabled in read-only subagent"), "got: {}", rr1);
        let rr2 = ro.execute("echo hi > forbidden.txt", None, 10, 4000);
        assert!(rr2.contains("disabled in read-only subagent"), "got: {}", rr2);

        let _ = fs::remove_dir_all(&tmp);
    }
}
