//! In-memory + disk-cached trigram Bloom index, fast literal search, repo map,
//! and symbol impact analyzer (`ferrum` native zero-crate port of `qh-fast`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use crate::agent_tools::{fnv1a64_hex, glob_matches, headless_command, run_process_with_timeout, truncate_chars};

const QH_MAGIC: &[u8; 8] = b"QHIXR002";
const QH_MAGIC_ALT: &[u8; 8] = b"QHIXC002";
const QH_FMT_VER: u32 = 2;
const MAX_FILE_BYTES: u64 = 1_048_576;
const MAX_SYMS_PER_FILE: usize = 24;
const MAX_SIG_LEN: usize = 90;
const BLOOM_BYTES: usize = 256;
const MAX_FILES_CAP: usize = 65_536;
const MAX_IMPACT_HITS: usize = 250;
const MAX_SYMS_QUERY: usize = 12;

#[derive(Clone)]
struct FileEntry {
    rel: String,
    mtime_ns: i64,
    size: u64,
    bloom: [u8; BLOOM_BYTES],
    syms: Vec<String>,
}

struct WorkspaceIndex {
    entries: HashMap<String, FileEntry>,
}

static MEM_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<WorkspaceIndex>>>> = OnceLock::new();

fn mem_cache() -> &'static Mutex<HashMap<PathBuf, Arc<WorkspaceIndex>>> {
    MEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[inline]
fn ascii_low(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b + 32 } else { b }
}

#[inline]
fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub fn is_pure_literal(pat: &str) -> bool {
    !pat.is_empty()
        && !pat
            .bytes()
            .any(|b| matches!(b, b'.' | b'*' | b'+' | b'?' | b'^' | b'$' | b'[' | b']' | b'(' | b')' | b'{' | b'}' | b'|' | b'\\'))
}

#[inline]
fn bloom_add_trigram(bloom: &mut [u8; BLOOM_BYTES], b0: u8, b1: u8, b2: u8) {
    let x0 = ascii_low(b0) as u32;
    let x1 = ascii_low(b1) as u32;
    let x2 = ascii_low(b2) as u32;
    let h1 = ((x0.wrapping_mul(31337)) ^ (x1.wrapping_mul(1009)) ^ x2) & 2047;
    let h2 = ((x0.wrapping_mul(65599)).wrapping_add(x1.wrapping_mul(257)).wrapping_add(x2.wrapping_mul(17))) & 2047;
    bloom[(h1 >> 3) as usize] |= 1u8 << (h1 & 7);
    bloom[(h2 >> 3) as usize] |= 1u8 << (h2 & 7);
}

fn bloom_may_contain(bloom: &[u8; BLOOM_BYTES], needle: &[u8]) -> bool {
    if needle.len() < 3 {
        return true;
    }
    for w in needle.windows(3) {
        let x0 = ascii_low(w[0]) as u32;
        let x1 = ascii_low(w[1]) as u32;
        let x2 = ascii_low(w[2]) as u32;
        let h1 = ((x0.wrapping_mul(31337)) ^ (x1.wrapping_mul(1009)) ^ x2) & 2047;
        let h2 = ((x0.wrapping_mul(65599)).wrapping_add(x1.wrapping_mul(257)).wrapping_add(x2.wrapping_mul(17))) & 2047;
        if bloom[(h1 >> 3) as usize] & (1u8 << (h1 & 7)) == 0 {
            return false;
        }
        if bloom[(h2 >> 3) as usize] & (1u8 << (h2 & 7)) == 0 {
            return false;
        }
    }
    true
}

fn is_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "target" | "node_modules" | "__pycache__" | ".venv" | "dist" | "build" | ".qwen-harness" | ".ferrum-harness"
    )
}

fn is_source_ext(rel: &str) -> bool {
    let Some(pos) = rel.rfind('.') else { return false };
    matches!(
        rel[pos..].to_ascii_lowercase().as_str(),
        ".py" | ".rs" | ".ts" | ".tsx" | ".js" | ".jsx" | ".go"
            | ".c" | ".h" | ".cpp" | ".hpp" | ".java" | ".kt" | ".lean" | ".toml" | ".json" | ".md"
    )
}

fn is_def_line(line: &str) -> bool {
    let mut s = line.trim_start();
    if let Some(rest) = s.strip_prefix("pub(") {
        if let Some(end) = rest.find(')') {
            s = rest[end + 1..].trim_start();
        }
    } else if let Some(rest) = s.strip_prefix("pub ") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix("export ") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix("async ") {
        s = rest.trim_start();
    }
    for kw in [
        "fn ", "struct ", "enum ", "trait ", "impl ", "type ", "class ",
        "def ", "func ", "interface ", "function ", "theorem ", "lemma ", "inductive ",
    ] {
        if s.starts_with(kw) {
            return true;
        }
    }
    false
}

fn build_file_entry(rel: &str, mtime_ns: i64, size: u64, data: &[u8]) -> Option<FileEntry> {
    // Skip binary files containing NUL in first 8 KiB.
    let probe = &data[..data.len().min(8192)];
    if probe.contains(&0) {
        return None;
    }
    let mut bloom = [0u8; BLOOM_BYTES];
    for w in data.windows(3) {
        bloom_add_trigram(&mut bloom, w[0], w[1], w[2]);
    }
    let mut syms = Vec::new();
    if is_source_ext(rel) {
        let text = String::from_utf8_lossy(data);
        for (idx, ln) in text.lines().enumerate() {
            if is_def_line(ln) {
                let sig = truncate_chars(ln.trim(), MAX_SIG_LEN);
                syms.push(format!(":{} {}", idx + 1, sig));
                if syms.len() >= MAX_SYMS_PER_FILE {
                    break;
                }
            }
        }
    }
    Some(FileEntry {
        rel: rel.to_string(),
        mtime_ns,
        size,
        bloom,
        syms,
    })
}

fn read_u32(buf: &[u8], off: &mut usize) -> Option<u32> {
    let slice = buf.get(*off..*off + 4)?;
    *off += 4;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(buf: &[u8], off: &mut usize) -> Option<u64> {
    let slice = buf.get(*off..*off + 8)?;
    *off += 8;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3],
        slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_i64(buf: &[u8], off: &mut usize) -> Option<i64> {
    read_u64(buf, off).map(|v| v as i64)
}

fn load_index_disk(path: &Path) -> HashMap<String, FileEntry> {
    let mut map = HashMap::new();
    let Ok(buf) = fs::read(path) else { return map };
    if buf.len() < 16 {
        return map;
    }
    let magic = &buf[0..8];
    if magic != QH_MAGIC && magic != QH_MAGIC_ALT {
        return map;
    }
    let mut off = 8usize;
    if read_u32(&buf, &mut off) != Some(QH_FMT_VER) {
        return map;
    }
    let Some(count) = read_u32(&buf, &mut off) else { return map };
    let cap = (count as usize).min(MAX_FILES_CAP);
    for _ in 0..cap {
        let Some(rlen) = read_u32(&buf, &mut off) else { break };
        let Some(rbytes) = buf.get(off..off + rlen as usize) else { break };
        off += rlen as usize;
        let rel = String::from_utf8_lossy(rbytes).into_owned();
        let Some(mtime_ns) = read_i64(&buf, &mut off) else { break };
        let Some(size) = read_u64(&buf, &mut off) else { break };
        let Some(bs) = buf.get(off..off + BLOOM_BYTES) else { break };
        off += BLOOM_BYTES;
        let mut bloom = [0u8; BLOOM_BYTES];
        bloom.copy_from_slice(bs);
        let Some(nsyms) = read_u32(&buf, &mut off) else { break };
        let mut syms = Vec::with_capacity((nsyms as usize).min(MAX_SYMS_PER_FILE));
        let mut ok = true;
        for _ in 0..nsyms {
            let Some(slen) = read_u32(&buf, &mut off) else { ok = false; break };
            let Some(sb) = buf.get(off..off + slen as usize) else { ok = false; break };
            off += slen as usize;
            if syms.len() < MAX_SYMS_PER_FILE {
                syms.push(String::from_utf8_lossy(sb).into_owned());
            }
        }
        if !ok {
            break;
        }
        map.insert(rel.clone(), FileEntry { rel, mtime_ns, size, bloom, syms });
    }
    map
}

fn save_index_disk(path: &Path, entries: &HashMap<String, FileEntry>) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    let Ok(f) = File::create(&tmp) else { return };
    let mut w = BufWriter::new(f);
    let _ = w.write_all(QH_MAGIC);
    let _ = w.write_all(&QH_FMT_VER.to_le_bytes());
    let _ = w.write_all(&(entries.len() as u32).to_le_bytes());
    for e in entries.values() {
        let rb = e.rel.as_bytes();
        let _ = w.write_all(&(rb.len() as u32).to_le_bytes());
        let _ = w.write_all(rb);
        let _ = w.write_all(&e.mtime_ns.to_le_bytes());
        let _ = w.write_all(&e.size.to_le_bytes());
        let _ = w.write_all(&e.bloom);
        let _ = w.write_all(&(e.syms.len() as u32).to_le_bytes());
        for s in &e.syms {
            let sb = s.as_bytes();
            let _ = w.write_all(&(sb.len() as u32).to_le_bytes());
            let _ = w.write_all(sb);
        }
    }
    if w.flush().is_ok() {
        drop(w);
        let _ = fs::rename(&tmp, path);
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

fn walk_dir_rec(root: &Path, cur: &Path, out: &mut Vec<(String, PathBuf, i64, u64)>) {
    if out.len() >= MAX_FILES_CAP {
        return;
    }
    let Ok(rd) = fs::read_dir(cur) else { return };
    let mut items: Vec<_> = rd.filter_map(|e| e.ok()).collect();
    items.sort_by_key(|e| e.file_name());
    for ent in items {
        if out.len() >= MAX_FILES_CAP {
            break;
        }
        let name = ent.file_name().to_string_lossy().into_owned();
        let fp = ent.path();
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if !is_skip_dir(&name) {
                walk_dir_rec(root, &fp, out);
            }
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        let Ok(meta) = ent.metadata() else { continue };
        let sz = meta.len();
        if sz == 0 || sz > MAX_FILE_BYTES {
            continue;
        }
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);
        let rel = fp
            .strip_prefix(root)
            .unwrap_or(&fp)
            .to_string_lossy()
            .replace('\\', "/");
        out.push((rel, fp, mtime_ns, sz));
    }
}

fn get_or_update_index(root: &Path, state_dir: &Path) -> Arc<WorkspaceIndex> {
    let canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let idx_path = state_dir.join(format!("qhidx-{}.bin", fnv1a64_hex(canon.to_string_lossy().as_bytes())));
    let prev = {
        let g = mem_cache().lock().unwrap();
        g.get(&canon).cloned()
    };
    let mut map: HashMap<String, FileEntry> = if let Some(ref p) = prev {
        p.entries.clone()
    } else {
        load_index_disk(&idx_path)
    };

    let mut walked = Vec::new();
    walk_dir_rec(&canon, &canon, &mut walked);
    let mut seen = HashSet::with_capacity(walked.len());
    let mut dirty = false;

    for (rel, fp, mtime_ns, sz) in walked {
        seen.insert(rel.clone());
        if let Some(existing) = map.get(&rel) {
            if existing.mtime_ns == mtime_ns && existing.size == sz {
                continue;
            }
        }
        if let Ok(mut f) = File::open(&fp) {
            let mut buf = Vec::with_capacity(sz.min(MAX_FILE_BYTES) as usize);
            if f.read_to_end(&mut buf).is_ok() {
                if let Some(fe) = build_file_entry(&rel, mtime_ns, sz, &buf) {
                    map.insert(rel, fe);
                    dirty = true;
                }
            }
        }
    }
    let before = map.len();
    map.retain(|k, _| seen.contains(k));
    if map.len() != before {
        dirty = true;
    }
    if dirty || prev.is_none() {
        save_index_disk(&idx_path, &map);
    }
    let arc = Arc::new(WorkspaceIndex { entries: map });
    mem_cache().lock().unwrap().insert(canon, Arc::clone(&arc));
    arc
}

fn find_substr(hay: &[u8], ndl: &[u8], icase: bool) -> Option<usize> {
    if ndl.is_empty() || ndl.len() > hay.len() {
        return None;
    }
    let first = if icase { ascii_low(ndl[0]) } else { ndl[0] };
    let limit = hay.len() - ndl.len();
    for i in 0..=limit {
        let b = if icase { ascii_low(hay[i]) } else { hay[i] };
        if b != first {
            continue;
        }
        if icase {
            if hay[i..i + ndl.len()]
                .iter()
                .zip(ndl.iter())
                .all(|(&a, &c)| ascii_low(a) == ascii_low(c))
            {
                return Some(i);
            }
        } else if &hay[i..i + ndl.len()] == ndl {
            return Some(i);
        }
    }
    None
}

fn match_word(hay: &[u8], ndl: &[u8]) -> bool {
    let mut off = 0usize;
    while off + ndl.len() <= hay.len() {
        let Some(pos) = find_substr(&hay[off..], ndl, false) else {
            return false;
        };
        let abs = off + pos;
        let left_ok = abs == 0 || !is_ident(hay[abs - 1]);
        let right_ok = abs + ndl.len() == hay.len() || !is_ident(hay[abs + ndl.len()]);
        if left_ok && right_ok {
            return true;
        }
        off = abs + 1;
    }
    false
}

pub fn query_literal(
    root: &Path,
    state_dir: &Path,
    needle: &str,
    glob: &str,
    max_hits: usize,
    icase: bool,
) -> Result<String, String> {
    if needle.is_empty() {
        return Err("empty literal needle".to_string());
    }
    let idx = get_or_update_index(root, state_dir);
    let canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let nb = needle.as_bytes();
    let cap = max_hits.clamp(1, 200);
    let mut rels: Vec<&FileEntry> = idx.entries.values().collect();
    rels.sort_by(|a, b| a.rel.cmp(&b.rel));
    let mut hits = Vec::new();
    let mut truncated = false;
    for ent in rels {
        let fname = ent.rel.rsplit('/').next().unwrap_or(&ent.rel);
        if !glob.is_empty() && glob != "*" && !glob_matches(glob, &ent.rel) && !glob_matches(glob, fname) {
            continue;
        }
        if !bloom_may_contain(&ent.bloom, nb) {
            continue;
        }
        let fp = canon.join(&ent.rel);
        let Ok(txt) = fs::read_to_string(&fp) else { continue };
        for (lno, line) in txt.lines().enumerate() {
            if find_substr(line.as_bytes(), nb, icase).is_some() {
                hits.push(format!("{}:{}: {}", ent.rel, lno + 1, truncate_chars(line.trim(), 200)));
                if hits.len() >= cap {
                    truncated = true;
                    break;
                }
            }
        }
        if truncated {
            break;
        }
    }
    if hits.is_empty() {
        Ok("(no matches)".to_string())
    } else if truncated {
        Ok(format!("{}\n(top {})", hits.join("\n"), cap))
    } else {
        Ok(hits.join("\n"))
    }
}

pub fn query_repo_map(
    root: &Path,
    state_dir: &Path,
    query: &str,
    max_files: usize,
) -> Result<String, String> {
    let idx = get_or_update_index(root, state_dir);
    let lim = max_files.clamp(1, 200);
    let mut kws: Vec<String> = Vec::new();
    for tok in query
        .to_ascii_lowercase()
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|s| s.len() >= 2)
    {
        if !kws.iter().any(|x| x == tok) {
            kws.push(tok.to_string());
        }
        if kws.len() >= 20 {
            break;
        }
    }
    let mut scored: Vec<(f64, &FileEntry)> = Vec::new();
    for ent in idx.entries.values() {
        let low = ent.rel.to_ascii_lowercase();
        let sym_blob = ent.syms.join(" ").to_ascii_lowercase();
        let mut sc = 0.05 * ent.syms.len().min(10) as f64;
        if ["src/", "lib.", "main.", "mod.", "__init__.py", "index."]
            .iter()
            .any(|m| low.contains(m))
        {
            sc += 0.5;
        }
        for kw in &kws {
            if low.contains(kw.as_str()) {
                sc += 3.0;
            }
            if sym_blob.contains(kw.as_str()) {
                sc += 2.0;
            }
        }
        if !kws.is_empty() && sc < 1.0 && ent.syms.is_empty() {
            continue;
        }
        scored.push((sc, ent));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.rel.cmp(&b.1.rel)));
    let total_files = idx.entries.len();
    let shown = scored.len().min(lim);
    let mut lines = vec![format!("[Repo Map: . ({} files, top {})]", total_files, shown)];
    let mut tot_len = lines[0].len();
    for (_, ent) in scored.into_iter().take(lim) {
        let blk = if ent.syms.is_empty() {
            ent.rel.clone()
        } else {
            let preview: Vec<&str> = ent.syms.iter().take(12).map(|s| s.as_str()).collect();
            format!("{}\n  {}", ent.rel, preview.join(" | "))
        };
        if tot_len + blk.len() + 1 > 4500 {
            lines.push("... (truncated)".to_string());
            break;
        }
        tot_len += blk.len() + 1;
        lines.push(blk);
    }
    Ok(lines.join("\n"))
}

fn extract_changed_symbols_from_git(root: &Path, base_rev: &str, rev: &str) -> Vec<String> {
    let mut syms = Vec::new();
    let end_rev = if rev.is_empty() { "HEAD" } else { rev };
    let mut cmd = headless_command(if cfg!(windows) { "git.exe" } else { "git" });
    cmd.args(["-C", &root.to_string_lossy(), "diff", "-U0", &format!("{}..{}", base_rev, end_rev)]);
    let Ok((0, stdout, _)) = run_process_with_timeout(cmd, None, 20) else { return syms };
    for ln in stdout.lines() {
        if !(ln.starts_with("@@") || ((ln.starts_with('+') || ln.starts_with('-')) && !ln.starts_with("+++") && !ln.starts_with("---"))) {
            continue;
        }
        for kw in ["fn ", "def ", "class ", "struct ", "enum ", "trait ", "interface ", "type ", "func ", "theorem ", "lemma ", "function "] {
            if let Some(pos) = ln.find(kw) {
                let rest = &ln[pos + kw.len()..];
                let ident: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                if ident.len() >= 3 && !syms.iter().any(|x| x == &ident) {
                    syms.push(ident);
                    if syms.len() >= MAX_SYMS_QUERY {
                        return syms;
                    }
                }
            }
        }
    }
    syms
}

pub fn query_symbol_impact(
    root: &Path,
    state_dir: &Path,
    symbols: &[String],
    base_rev: &str,
    rev: &str,
) -> Result<String, String> {
    let mut syms: Vec<String> = symbols
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .take(MAX_SYMS_QUERY)
        .collect();
    if syms.is_empty() && !base_rev.is_empty() {
        syms = extract_changed_symbols_from_git(root, base_rev, rev);
    }
    if syms.is_empty() {
        return Err("symbol_impact requires non-empty 'symbols' list (or 'base_rev')".to_string());
    }
    let idx = get_or_update_index(root, state_dir);
    let canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut defs = Vec::new();
    let mut tests = Vec::new();
    let mut callers = Vec::new();
    let mut total_hits = 0usize;

    let mut ents: Vec<&FileEntry> = idx.entries.values().collect();
    ents.sort_by(|a, b| a.rel.cmp(&b.rel));
    for ent in ents {
        let mut any_may = false;
        for s in &syms {
            if bloom_may_contain(&ent.bloom, s.as_bytes()) {
                any_may = true;
                break;
            }
        }
        if !any_may {
            continue;
        }
        let fp = canon.join(&ent.rel);
        let Ok(txt) = fs::read_to_string(&fp) else { continue };
        let rel_low = ent.rel.to_ascii_lowercase();
        let is_test_file = rel_low.contains("test") || rel_low.contains("spec");
        for (lno, line) in txt.lines().enumerate() {
            let lb = line.as_bytes();
            let mut matched = false;
            for s in &syms {
                if match_word(lb, s.as_bytes()) {
                    matched = true;
                    break;
                }
            }
            if !matched {
                continue;
            }
            total_hits += 1;
            let entry = format!("- {}:{}: {}", ent.rel, lno + 1, truncate_chars(line.trim(), 140));
            if is_def_line(line) {
                if defs.len() < 16 { defs.push(entry); }
            } else if is_test_file || line.contains("#[test]") || line.contains("def test_") {
                if tests.len() < 20 { tests.push(entry); }
            } else if callers.len() < 30 {
                callers.push(entry);
            }
            if total_hits >= MAX_IMPACT_HITS {
                break;
            }
        }
        if total_hits >= MAX_IMPACT_HITS {
            break;
        }
    }
    let mut out = format!("[Symbol Impact: {} ({} hit(s))]\n", syms.join(", "), total_hits);
    for (hdr, bkt) in [("[Definitions]", &defs), ("[Related Tests]", &tests), ("[Callers & References]", &callers)] {
        out.push_str(hdr);
        out.push('\n');
        if bkt.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for line in bkt {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    Ok(truncate_chars(out.trim_end(), 4500))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_index_bloom_literal_incremental_repo_map_and_impact() {
        let base = std::env::temp_dir().join(format!("ferrum_fast_idx_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let st = base.join(".state");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&st).unwrap();
        fs::write(src.join("alpha.rs"), "pub fn compute_alpha_magic(x: i32) -> i32 { x + 42 }\n").unwrap();
        fs::write(src.join("beta.rs"), "pub fn caller_fn() -> i32 { compute_alpha_magic(1) }\n").unwrap();
        fs::write(src.join("alpha_test.rs"), "#[test]\nfn test_alpha() { assert_eq!(compute_alpha_magic(0), 42); }\n").unwrap();

        assert!(is_pure_literal("compute_alpha_magic"));
        assert!(!is_pure_literal("compute.*magic"));

        let hits = query_literal(&base, &st, "compute_alpha_magic", "*", 50, false).unwrap();
        assert!(hits.contains("src/alpha.rs:1"), "{}", hits);
        assert!(hits.contains("src/beta.rs:1"), "{}", hits);

        // Incremental update sees newly written symbol
        fs::write(src.join("gamma.rs"), "pub fn gamma_unique_token_xyz() {}\n").unwrap();
        let hits2 = query_literal(&base, &st, "gamma_unique_token_xyz", "*.rs", 10, false).unwrap();
        assert!(hits2.contains("src/gamma.rs:1"), "{}", hits2);

        let rmap = query_repo_map(&base, &st, "alpha", 10).unwrap();
        assert!(rmap.contains("src/alpha.rs"), "{}", rmap);
        assert!(rmap.contains("compute_alpha_magic"), "{}", rmap);

        let imp = query_symbol_impact(&base, &st, &["compute_alpha_magic".to_string()], "", "").unwrap();
        assert!(imp.contains("[Definitions]") && imp.contains("src/alpha.rs:1"), "{}", imp);
        assert!(imp.contains("[Related Tests]") && imp.contains("src/alpha_test.rs:2"), "{}", imp);
        assert!(imp.contains("[Callers & References]") && imp.contains("src/beta.rs:1"), "{}", imp);

        let _ = fs::remove_dir_all(&base);
    }
}
