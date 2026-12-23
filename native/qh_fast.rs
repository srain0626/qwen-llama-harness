// qh-fast (Rust 2021 std, zero external crates)
// Cross-platform native trigram Bloom index, fast literal search, symbol map,
// and symbol impact analyzer for qwen-llama-harness.
//
// Build:
//   rustc -C opt-level=3 --edition=2021 -o qh-fast native/qh_fast.rs

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::UNIX_EPOCH;

const QH_VERSION: &str = "3.5.0";
const QH_MAGIC: &[u8; 8] = b"QHIXR002";
const QH_MAGIC_ALT: &[u8; 8] = b"QHIXC002";
const QH_FMT_VER: u32 = 2;
const QH_MAX_FILE_BYTES: u64 = 1_048_576;
const QH_MAX_SYMS: usize = 24;
const QH_MAX_SIG_LEN: usize = 90;
const QH_BLOOM_BYTES: usize = 256;
const QH_MAX_HITS_DEFAULT: usize = 50;
const QH_MAX_IMPACT_HITS: usize = 250;
const QH_MAX_SYMS_QUERY: usize = 12;
const QH_MAX_FILES_CAP: usize = 65_536;

#[inline]
fn ascii_low(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b + 32 } else { b }
}

#[inline]
fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn utf8_prefix_str(bytes: &[u8], cap: usize) -> String {
    let end = if bytes.len() > cap {
        let mut n = cap;
        while n > 0 && (bytes[n] & 0xC0) == 0x80 {
            n -= 1;
        }
        n
    } else {
        bytes.len()
    };
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[inline]
fn bloom_add_trigram(bloom: &mut [u8; QH_BLOOM_BYTES], b0: u8, b1: u8, b2: u8) {
    let x0 = ascii_low(b0) as u32;
    let x1 = ascii_low(b1) as u32;
    let x2 = ascii_low(b2) as u32;
    let h1 = ((x0.wrapping_mul(31337)) ^ (x1.wrapping_mul(1009)) ^ x2) & 2047;
    let h2 = ((x0.wrapping_mul(65599)).wrapping_add(x1.wrapping_mul(257)).wrapping_add(x2.wrapping_mul(17))) & 2047;
    bloom[(h1 >> 3) as usize] |= 1u8 << (h1 & 7);
    bloom[(h2 >> 3) as usize] |= 1u8 << (h2 & 7);
}

fn bloom_may_contain(bloom: &[u8; QH_BLOOM_BYTES], needle: &[u8]) -> bool {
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
        ".git" | "target" | "node_modules" | "__pycache__" | ".venv" | "dist" | "build" | ".qwen-harness"
    )
}

fn is_source_ext(rel: &str) -> bool {
    let Some(pos) = rel.rfind('.') else { return false };
    matches!(
        rel[pos..].to_ascii_lowercase().as_str(),
        ".py" | ".rs" | ".ts" | ".tsx" | ".js" | ".jsx" | ".go"
            | ".c" | ".h" | ".cpp" | ".hpp" | ".java" | ".kt" | ".lean"
    )
}

fn glob_match_impl(pat: &[u8], s: &[u8]) -> bool {
    let (mut pi, mut si) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;
    while si < s.len() {
        if pi < pat.len() && (pat[pi] == b'?' || ascii_low(pat[pi]) == ascii_low(s[si])) {
            pi += 1;
            si += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            while pi < pat.len() && pat[pi] == b'*' {
                pi += 1;
            }
            if pi == pat.len() {
                return true;
            }
            star_pi = Some(pi);
            star_si = si;
        } else if let Some(sp) = star_pi {
            star_si += 1;
            si = star_si;
            pi = sp;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn match_glob(glob: &str, rel: &str) -> bool {
    if glob.is_empty() || glob == "*" {
        return true;
    }
    if glob_match_impl(glob.as_bytes(), rel.as_bytes()) {
        return true;
    }
    let base = rel.rsplit('/').next().unwrap_or(rel);
    glob_match_impl(glob.as_bytes(), base.as_bytes())
}

fn find_substr(hay: &[u8], ndl: &[u8], icase: bool) -> Option<usize> {
    if ndl.is_empty() || ndl.len() > hay.len() {
        return None;
    }
    let first = if icase { ascii_low(ndl[0]) } else { ndl[0] };
    let limit = hay.len() - ndl.len();
    for i in 0..=limit {
        let c = if icase { ascii_low(hay[i]) } else { hay[i] };
        if c != first {
            continue;
        }
        let mut ok = true;
        for j in 1..ndl.len() {
            let hc = if icase { ascii_low(hay[i + j]) } else { hay[i + j] };
            let nc = if icase { ascii_low(ndl[j]) } else { ndl[j] };
            if hc != nc {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(i);
        }
    }
    None
}

fn contains_word_bound(line: &[u8], tok: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + tok.len() <= line.len() {
        let Some(rel) = find_substr(&line[pos..], tok, false) else {
            return false;
        };
        let off = pos + rel;
        let left_ok = off == 0 || !is_ident(line[off - 1]);
        let right_ok = off + tok.len() == line.len() || !is_ident(line[off + tok.len()]);
        if left_ok && right_ok {
            return true;
        }
        pos = off + 1;
    }
    false
}

fn skip_ws(s: &[u8], pos: &mut usize) -> bool {
    let start = *pos;
    while *pos < s.len() && (s[*pos] == b' ' || s[*pos] == b'\t') {
        *pos += 1;
    }
    *pos > start
}

fn match_kw(s: &[u8], pos: &mut usize, kw: &[u8]) -> bool {
    if *pos + kw.len() > s.len() {
        return false;
    }
    if &s[*pos..*pos + kw.len()] != kw {
        return false;
    }
    if *pos + kw.len() < s.len() && is_ident(s[*pos + kw.len()]) {
        return false;
    }
    *pos += kw.len();
    true
}

fn parse_def_name(line: &[u8]) -> Option<&[u8]> {
    let mut p = 0usize;
    skip_ws(line, &mut p);
    if match_kw(line, &mut p, b"pub") {
        if p < line.len() && line[p] == b'(' {
            while p < line.len() && line[p] != b')' {
                p += 1;
            }
            if p < line.len() {
                p += 1;
            }
        }
        skip_ws(line, &mut p);
    }
    if match_kw(line, &mut p, b"export") {
        skip_ws(line, &mut p);
    }
    if match_kw(line, &mut p, b"async") {
        skip_ws(line, &mut p);
    }
    const KWS: &[&[u8]] = &[
        b"fn", b"struct", b"enum", b"trait", b"impl", b"type", b"class",
        b"def", b"func", b"interface", b"function", b"theorem", b"lemma",
        b"structure", b"inductive",
    ];
    let mut matched = false;
    for kw in KWS {
        let save = p;
        if match_kw(line, &mut p, kw) {
            matched = true;
            break;
        }
        p = save;
    }
    if !matched || !skip_ws(line, &mut p) || p >= line.len() {
        return None;
    }
    let c0 = line[p];
    if !(c0.is_ascii_alphabetic() || c0 == b'_') {
        return None;
    }
    let start = p;
    while p < line.len() && is_ident(line[p]) {
        p += 1;
    }
    Some(&line[start..p])
}

struct WalkItem {
    rel: String,
    size: u32,
    mtime_sec: i64,
}

fn walk_dir(_root: &Path, dir: &Path, rel_prefix: &str, out: &mut Vec<WalkItem>,
            max_mtime: &mut i64, total_size: &mut u64) {
    if out.len() >= QH_MAX_FILES_CAP {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        if out.len() >= QH_MAX_FILES_CAP {
            break;
        }
        let name_os = entry.file_name();
        let name = name_os.to_string_lossy();
        if is_skip_dir(&name) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else { continue };
        let rel = if rel_prefix.is_empty() {
            name.into_owned()
        } else {
            format!("{}/{}", rel_prefix, name)
        };
        if meta.is_dir() {
            walk_dir(_root, &path, &rel, out, max_mtime, total_size);
        } else if meta.is_file() && meta.len() <= QH_MAX_FILE_BYTES {
            let mt = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let sz = meta.len();
            if mt > *max_mtime {
                *max_mtime = mt;
            }
            *total_size = total_size.saturating_add(sz);
            out.push(WalkItem { rel, size: sz as u32, mtime_sec: mt });
        }
    }
}

struct IndexEntry {
    rel: String,
    bloom: [u8; QH_BLOOM_BYTES],
    syms: Vec<String>,
}

struct IndexData {
    entries: Vec<IndexEntry>,
}

fn read_exact_u16(r: &mut impl Read) -> Option<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).ok()?;
    Some(u16::from_le_bytes(b))
}

fn read_exact_u32(r: &mut impl Read) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_exact_u64(r: &mut impl Read) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_index_header(path: &Path) -> Option<(u32, u32, i64, u64)> {
    let mut f = File::open(path).ok()?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).ok()?;
    if &magic != QH_MAGIC && &magic != QH_MAGIC_ALT {
        return None;
    }
    let ver = read_exact_u32(&mut f)?;
    if ver != QH_FMT_VER {
        return None;
    }
    let fc = read_exact_u32(&mut f)?;
    let wc = read_exact_u32(&mut f)?;
    let mm = read_exact_u64(&mut f)? as i64;
    let ts = read_exact_u64(&mut f)?;
    Some((fc, wc, mm, ts))
}

fn load_index(path: &Path) -> Option<IndexData> {
    let mut f = File::open(path).ok()?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).ok()?;
    if &magic != QH_MAGIC && &magic != QH_MAGIC_ALT {
        return None;
    }
    let ver = read_exact_u32(&mut f)?;
    if ver != QH_FMT_VER {
        return None;
    }
    let fc = read_exact_u32(&mut f)? as usize;
    let _wc = read_exact_u32(&mut f)?;
    let _mm = read_exact_u64(&mut f)?;
    let _ts = read_exact_u64(&mut f)?;
    if fc > QH_MAX_FILES_CAP {
        return None;
    }
    let mut entries = Vec::with_capacity(fc);
    for _ in 0..fc {
        let rlen = read_exact_u16(&mut f)? as usize;
        let mut rbuf = vec![0u8; rlen];
        f.read_exact(&mut rbuf).ok()?;
        let rel = String::from_utf8_lossy(&rbuf).into_owned();
        let _sz = read_exact_u32(&mut f)?;
        let _mt = read_exact_u64(&mut f)?;
        let mut bloom = [0u8; QH_BLOOM_BYTES];
        f.read_exact(&mut bloom).ok()?;
        let sc = read_exact_u16(&mut f)? as usize;
        if sc > QH_MAX_SYMS {
            return None;
        }
        let mut syms = Vec::with_capacity(sc);
        for _ in 0..sc {
            let slen = read_exact_u16(&mut f)? as usize;
            let mut sbuf = vec![0u8; slen];
            f.read_exact(&mut sbuf).ok()?;
            syms.push(String::from_utf8_lossy(&sbuf).into_owned());
        }
        entries.push(IndexEntry { rel, bloom, syms });
    }
    Some(IndexData { entries })
}

fn build_index(root: &Path, index_path: &Path, print_info: bool) -> Result<(), String> {
    let mut items = Vec::new();
    let mut max_mtime = 0i64;
    let mut total_size = 0u64;
    walk_dir(root, root, "", &mut items, &mut max_mtime, &mut total_size);
    if let Some((old_fc, old_wc, old_mm, old_ts)) = read_index_header(index_path) {
        if old_wc as usize == items.len() && old_mm == max_mtime && old_ts == total_size {
            if print_info {
                println!("cached {}", old_fc);
            }
            return Ok(());
        }
    }
    items.sort_by(|a, b| a.rel.cmp(&b.rel));
    let tmp_path = index_path.with_extension(format!("tmp.{}", std::process::id()));
    let mut records: Vec<Vec<u8>> = Vec::with_capacity(items.len());
    for item in &items {
        let full = root.join(&item.rel);
        let Ok(bytes) = fs::read(&full) else { continue };
        if bytes.len() as u64 > QH_MAX_FILE_BYTES {
            continue;
        }
        let probe = bytes.len().min(4096);
        if bytes[..probe].contains(&0) {
            continue;
        }
        let rel_b = item.rel.as_bytes();
        if rel_b.len() > 65535 {
            continue;
        }
        let mut bloom = [0u8; QH_BLOOM_BYTES];
        for w in bytes.windows(3) {
            bloom_add_trigram(&mut bloom, w[0], w[1], w[2]);
        }
        let mut syms = Vec::new();
        if is_source_ext(&item.rel) {
            for (i, line) in bytes.split(|&b| b == b'\n').enumerate() {
                if syms.len() >= QH_MAX_SYMS {
                    break;
                }
                let mut end = line.len();
                while end > 0 && matches!(line[end - 1], b'\r' | b' ' | b'\t') {
                    end -= 1;
                }
                let mut start = 0usize;
                while start < end && matches!(line[start], b' ' | b'\t') {
                    start += 1;
                }
                if end > start && parse_def_name(&line[start..end]).is_some() {
                    let sig = format!(":{} {}", i + 1, utf8_prefix_str(&line[start..end], QH_MAX_SIG_LEN));
                    syms.push(sig);
                }
            }
        }
        let mut rec = Vec::with_capacity(2 + rel_b.len() + 4 + 8 + QH_BLOOM_BYTES + 2);
        rec.extend_from_slice(&(rel_b.len() as u16).to_le_bytes());
        rec.extend_from_slice(rel_b);
        rec.extend_from_slice(&item.size.to_le_bytes());
        rec.extend_from_slice(&(item.mtime_sec as u64).to_le_bytes());
        rec.extend_from_slice(&bloom);
        rec.extend_from_slice(&(syms.len() as u16).to_le_bytes());
        for s in &syms {
            let sb = s.as_bytes();
            rec.extend_from_slice(&(sb.len() as u16).to_le_bytes());
            rec.extend_from_slice(sb);
        }
        records.push(rec);
    }
    let kept = records.len() as u32;
    let file = File::create(&tmp_path).map_err(|e| format!("cannot create {}: {}", tmp_path.display(), e))?;
    let mut w = BufWriter::new(file);
    w.write_all(QH_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&QH_FMT_VER.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&kept.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(items.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(max_mtime as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&total_size.to_le_bytes()).map_err(|e| e.to_string())?;
    for rec in records {
        w.write_all(&rec).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    fs::rename(&tmp_path, index_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("rename failed: {}", e)
    })?;
    if print_info {
        println!("indexed {}", kept);
    }
    Ok(())
}

fn ensure_and_load(root: &Path, index_path: &Path) -> Result<IndexData, String> {
    build_index(root, index_path, false)?;
    load_index(index_path).ok_or_else(|| "failed to load index".to_string())
}

fn cmd_query(root: &Path, index_path: &Path, needle: &str, glob: &str, max_hits: usize, icase: bool) -> Result<(), String> {
    if needle.is_empty() {
        println!("(no matches)");
        return Ok(());
    }
    let idx = ensure_and_load(root, index_path)?;
    let ndl = needle.as_bytes();
    let mut hits = 0usize;
    let mut truncated = false;
    for e in &idx.entries {
        if !match_glob(glob, &e.rel) {
            continue;
        }
        if !bloom_may_contain(&e.bloom, ndl) {
            continue;
        }
        let Ok(bytes) = fs::read(root.join(&e.rel)) else { continue };
        for (i, raw_line) in bytes.split(|&b| b == b'\n').enumerate() {
            let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
            if find_substr(line, ndl, icase).is_some() {
                if hits < max_hits {
                    println!("{}:{}: {}", e.rel, i + 1, utf8_prefix_str(line, 200));
                    hits += 1;
                } else {
                    truncated = true;
                    break;
                }
            }
        }
        if truncated {
            break;
        }
    }
    if hits == 0 {
        println!("(no matches)");
    } else if truncated || hits >= max_hits {
        println!("(top {})", max_hits);
    }
    Ok(())
}

fn cmd_candidates(root: &Path, index_path: &Path, hint: &str, glob: &str) -> Result<(), String> {
    let idx = ensure_and_load(root, index_path)?;
    let h = hint.as_bytes();
    for e in &idx.entries {
        if !match_glob(glob, &e.rel) {
            continue;
        }
        if h.len() >= 3 && !bloom_may_contain(&e.bloom, h) {
            continue;
        }
        println!("{}", e.rel);
    }
    Ok(())
}

fn extract_keywords(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in query.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else {
            if cur.len() >= 2 && seen.insert(cur.clone()) {
                out.push(cur.clone());
                if out.len() >= 20 {
                    return out;
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 && seen.insert(cur.clone()) && out.len() < 20 {
        out.push(cur);
    }
    out
}

fn cmd_symbols(root: &Path, index_path: &Path, query: &str, max_files: usize) -> Result<(), String> {
    let idx = ensure_and_load(root, index_path)?;
    let limit = max_files.clamp(1, 80);
    let kws = extract_keywords(query);
    let mut scored: Vec<(i32, usize)> = idx
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let low_rel = e.rel.to_ascii_lowercase();
            let sym_blob = e.syms.join(" ").to_ascii_lowercase();
            let mut score = 5 * (e.syms.len().min(10) as i32);
            if ["src/", "lib.", "main.", "mod.", "__init__.py", "index."]
                .iter()
                .any(|tok| low_rel.contains(tok))
            {
                score += 50;
            }
            for w in &kws {
                if low_rel.contains(w.as_str()) {
                    score += 300;
                }
                if sym_blob.contains(w.as_str()) {
                    score += 200;
                }
            }
            (score, i)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let picked = scored.len().min(limit);
    let hdr = format!("[Repo Map: . ({} files, top {})]", idx.entries.len(), picked);
    println!("{}", hdr);
    let mut total_len = hdr.len();
    for &(_, i) in scored.iter().take(picked) {
        let e = &idx.entries[i];
        let mut block = e.rel.clone();
        if !e.syms.is_empty() {
            let joined = e.syms.iter().take(12).cloned().collect::<Vec<_>>().join(" | ");
            block.push_str("\n  ");
            block.push_str(&joined);
        }
        if total_len + block.len() + 1 > 4000 {
            println!("... (truncated)");
            break;
        }
        println!("{}", block);
        total_len += block.len() + 1;
    }
    Ok(())
}

fn parse_symbols_arg(arg: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for part in arg.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
        if part.len() < 3 || out.len() >= QH_MAX_SYMS_QUERY {
            continue;
        }
        let b = part.as_bytes();
        if !((b[0].is_ascii_alphabetic() || b[0] == b'_') && b.iter().all(|&c| is_ident(c))) {
            continue;
        }
        if seen.insert(part.to_string()) {
            out.push(part.to_string());
        }
    }
    out
}

fn print_bucket(label: &str, items: &[String], cap: usize, used: &mut usize) {
    if *used + label.len() + 1 <= 4500 {
        println!("{}", label);
        *used += label.len() + 1;
    }
    if items.is_empty() {
        if *used + 9 <= 4500 {
            println!("- (none)");
            *used += 9;
        }
        return;
    }
    for s in items.iter().take(cap) {
        if *used + s.len() + 3 > 4500 {
            break;
        }
        println!("- {}", s);
        *used += s.len() + 3;
    }
}

fn cmd_impact(root: &Path, index_path: &Path, symbols_arg: &str) -> Result<(), String> {
    let syms = parse_symbols_arg(symbols_arg);
    if syms.is_empty() {
        return Err("no valid symbols".to_string());
    }
    let idx = ensure_and_load(root, index_path)?;
    let (mut defs, mut tests, mut callers) = (Vec::new(), Vec::new(), Vec::new());
    let mut total_hits = 0usize;
    for e in &idx.entries {
        if total_hits >= QH_MAX_IMPACT_HITS {
            break;
        }
        if !is_source_ext(&e.rel) {
            continue;
        }
        if !syms.iter().any(|s| bloom_may_contain(&e.bloom, s.as_bytes())) {
            continue;
        }
        let Ok(bytes) = fs::read(root.join(&e.rel)) else { continue };
        let low_rel = e.rel.to_ascii_lowercase();
        let file_is_test = low_rel.contains("test") || low_rel.contains("spec");
        for (i, raw_line) in bytes.split(|&b| b == b'\n').enumerate() {
            if total_hits >= QH_MAX_IMPACT_HITS {
                break;
            }
            let mut end = raw_line.len();
            while end > 0 && matches!(raw_line[end - 1], b'\r' | b' ' | b'\t') {
                end -= 1;
            }
            let mut start = 0usize;
            while start < end && matches!(raw_line[start], b' ' | b'\t') {
                start += 1;
            }
            let line = &raw_line[start..end];
            if !syms.iter().any(|s| contains_word_bound(line, s.as_bytes())) {
                continue;
            }
            let clipped = utf8_prefix_str(line, 140);
            let fmt = format!("{}:{}: {}", e.rel, i + 1, clipped);
            let is_def = parse_def_name(line)
                .map(|nm| syms.iter().any(|s| s.as_bytes() == nm))
                .unwrap_or(false);
            if is_def {
                defs.push(fmt);
            } else if file_is_test || clipped.contains("#[test]") || clipped.contains("def test_") {
                tests.push(fmt);
            } else {
                callers.push(fmt);
            }
            total_hits += 1;
        }
    }
    let hdr = format!("[Symbol Impact: {} ({} hit(s))]", syms.join(", "), total_hits);
    println!("{}", hdr);
    let mut used = hdr.len() + 1;
    print_bucket("[Definitions]", &defs, 12, &mut used);
    print_bucket("[Related Tests]", &tests, 15, &mut used);
    print_bucket("[Callers & References]", &callers, 25, &mut used);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: qh-fast <version|index|query|candidates|symbols|impact> ...");
        std::process::exit(2);
    }
    let res = match args[1].as_str() {
        "version" => {
            println!("qh-fast {}", QH_VERSION);
            Ok(())
        }
        "index" if args.len() >= 4 => build_index(Path::new(&args[2]), Path::new(&args[3]), true),
        "query" if args.len() >= 5 => {
            let glob = args.get(5).map(|s| s.as_str()).unwrap_or("*");
            let max_hits = args.get(6).and_then(|s| s.parse::<usize>().ok()).unwrap_or(QH_MAX_HITS_DEFAULT).max(1);
            let icase = args.get(7).map(|s| matches!(s.as_str(), "1" | "true" | "icase")).unwrap_or(false);
            cmd_query(Path::new(&args[2]), Path::new(&args[3]), &args[4], glob, max_hits, icase)
        }
        "candidates" if args.len() >= 5 => {
            let glob = args.get(5).map(|s| s.as_str()).unwrap_or("*");
            cmd_candidates(Path::new(&args[2]), Path::new(&args[3]), &args[4], glob)
        }
        "symbols" if args.len() >= 4 => {
            let query = args.get(4).map(|s| s.as_str()).unwrap_or("");
            let max_files = args.get(5).and_then(|s| s.parse::<usize>().ok()).unwrap_or(40);
            cmd_symbols(Path::new(&args[2]), Path::new(&args[3]), query, max_files)
        }
        "impact" if args.len() >= 5 => cmd_impact(Path::new(&args[2]), Path::new(&args[3]), &args[4]),
        other => Err(format!("invalid arguments for '{}'", other)),
    };
    if let Err(msg) = res {
        eprintln!("qh-fast: {}", msg);
        std::process::exit(1);
    }
}
