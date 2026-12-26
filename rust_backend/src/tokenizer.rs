//! Pure-Rust GGUF tokenizer supporting GPT-2 byte-level BPE (Qwen2/3/4, Llama-3)
//! and SentencePiece BPE (Llama-2/Mistral) with special-token preservation.

use std::collections::HashMap;

use crate::gguf::GgufModelFile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Gpt2,
    Llama,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerKind {
    Qwen,
    Gpt2,
    Llama,
}

#[allow(dead_code)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub pre_kind: PreTokenizerKind,
    pub tokens: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub token_types: Vec<u32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>, // sorted longest-first
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub im_end_id: Option<u32>,
    pub think_start_id: Option<u32>,
    pub think_end_id: Option<u32>,
    pub eom_id: Option<u32>,
    pub add_bos: bool,
    pub stop_ids: Vec<u32>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xa1u8..=0xacu8 {
        bs.push(b);
    }
    for b in 0xaeu8..=0xffu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, cp) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(cp).unwrap_or('?');
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufModelFile) -> Self {
        let model_kind = gguf.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let kind = if model_kind.eq_ignore_ascii_case("llama") {
            TokenizerKind::Llama
        } else {
            TokenizerKind::Gpt2
        };
        let pre_str = gguf.get_str("tokenizer.ggml.pre").unwrap_or("").to_ascii_lowercase();

        let mut tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_array())
            .unwrap_or_default();

        if tokens.is_empty() {
            // Minimal fallback ASCII vocabulary for synthetic weight-only fixtures.
            tokens = (0u8..=127u8).map(|b| (b as char).to_string()).collect();
            tokens.push("<|endoftext|>".to_string());
        }

        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_u32_array())
            .unwrap_or_else(|| vec![1; tokens.len()]);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(tok.clone()).or_insert(id);
            let tt = token_types.get(idx).copied().unwrap_or(1);
            let looks_special = matches!(
                tok.as_str(),
                "<|im_start|>"
                    | "<|im_end|>"
                    | "<|endoftext|>"
                    | "<|begin_of_text|>"
                    | "<|end_of_text|>"
                    | "<|eot_id|>"
                    | "<|eot|>"
                    | "<|eom|>"
                    | "<|start|>"
                    | "<|message|>"
                    | "<|start_header_id|>"
                    | "<|end_header_id|>"
                    | "<think>"
                    | "</think>"
                    | "<tool_call>"
                    | "</tool_call>"
                    | "<tool_response>"
                    | "</tool_response>"
                    | "<atem:function_calls>"
                    | "</atem:function_calls>"
                    | "<s>"
                    | "</s>"
            );
            if tt == 3 || tt == 4 || looks_special {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(merge_list) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_array())
        {
            merges.reserve(merge_list.len());
            for (rank, line) in merge_list.into_iter().enumerate() {
                if let Some(sp) = line.find(' ') {
                    let a = line[..sp].to_string();
                    let b = line[sp + 1..].to_string();
                    merges.insert((a, b), rank);
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let bos_id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .filter(|&i| (i as usize) < tokens.len())
            .or_else(|| token_to_id.get("<|begin_of_text|>").copied());
        let eom_id = token_to_id.get("<|eom|>").copied();
        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .filter(|&i| (i as usize) < tokens.len() && Some(i) != eom_id)
            .or_else(|| token_to_id.get("<|eot|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|end_of_text|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .unwrap_or(0);
        let im_end_id = token_to_id
            .get("<|im_end|>")
            .or_else(|| token_to_id.get("<|eot|>"))
            .or_else(|| token_to_id.get("<|eot_id|>"))
            .copied();
        let think_start_id = token_to_id.get("<think>").copied();
        let think_end_id = token_to_id.get("</think>").copied();
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(kind == TokenizerKind::Llama);

        // `<|eom|>` (Muse Glimmer End-of-Message) closes `to=self` reasoning mid-turn and
        // MUST NEVER be treated as a terminal stop token; `<|eot|>` and `<|end_of_text|>` stop the turn.
        let mut stop_ids = Vec::new();
        if Some(eos_id) != eom_id {
            stop_ids.push(eos_id);
        }
        for cand in ["<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot|>", "<|eot_id|>", "</s>"] {
            if let Some(&id) = token_to_id.get(cand) {
                if Some(id) != eom_id && !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        let has_multi_digit_tok = token_to_id.contains_key("123") || token_to_id.contains_key("00");
        let pre_kind = if kind == TokenizerKind::Llama {
            PreTokenizerKind::Llama
        } else if (pre_str.contains("qwen")
            || token_to_id.contains_key("<tool_response>")
            || token_to_id.contains_key("<|im_start|>"))
            && !has_multi_digit_tok
        {
            PreTokenizerKind::Qwen
        } else {
            PreTokenizerKind::Gpt2
        };

        Self {
            kind,
            pre_kind,
            tokens,
            token_to_id,
            token_types,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            bos_id,
            eos_id,
            im_end_id,
            think_start_id,
            think_end_id,
            eom_id,
            add_bos,
            stop_ids,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token match (longest wins on tie because sorted longest-first).
            let mut best: Option<(usize, usize, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if sp.is_empty() {
                    continue;
                }
                if let Some(pos) = rest.find(sp.as_str()) {
                    let take = match best {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && sp.len() > bl),
                    };
                    if take {
                        best = Some((pos, sp.len(), *id));
                    }
                }
            }
            if let Some((pos, len, id)) = best {
                if pos > 0 {
                    self.encode_plain(&rest[..pos], &mut out);
                }
                out.push(id);
                rest = &rest[pos + len..];
            } else {
                self.encode_plain(rest, &mut out);
                break;
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.merges.is_empty() {
            // Greedy longest-token match with single-byte fallback.
            let mut i = 0usize;
            let bytes = text.as_bytes();
            while i < bytes.len() {
                let mut matched: Option<(usize, u32)> = None;
                let max_l = (bytes.len() - i).min(32);
                for l in (1..=max_l).rev() {
                    if let Ok(sub) = std::str::from_utf8(&bytes[i..i + l]) {
                        if let Some(&id) = self.token_to_id.get(sub) {
                            matched = Some((l, id));
                            break;
                        }
                    }
                }
                if let Some((l, id)) = matched {
                    out.push(id);
                    i += l;
                } else {
                    let bx = format!("<0x{:02X}>", bytes[i]);
                    if let Some(&id) = self.token_to_id.get(&bx) {
                        out.push(id);
                    } else if let Some(&id) = self.token_to_id.get(&(bytes[i] as char).to_string()) {
                        out.push(id);
                    } else if self.eos_id < self.tokens.len() as u32 {
                        out.push(0);
                    }
                    i += 1;
                }
            }
            return;
        }

        match self.kind {
            TokenizerKind::Gpt2 => {
                // Exact tiktoken pretokenization matching Qwen2/3/4 (`\p{N}` single-digit,
                // `[^\r\n\p{L}\p{N}]?\p{L}+` leading-punct attachment, ` ?[^\s\p{L}\p{N}]+[\r\n]*`,
                // and `\s+(?!\S)`) or Llama-3/GPT-2 (`\p{N}{1,3}`).
                let single_digit = self.pre_kind == PreTokenizerKind::Qwen;
                for chunk in pretokenize_tiktoken(text, single_digit) {
                    let mut syms: Vec<String> = chunk
                        .as_bytes()
                        .iter()
                        .map(|&b| self.byte_to_char[b as usize].to_string())
                        .collect();
                    self.apply_bpe(&mut syms);
                    for s in syms {
                        if let Some(&id) = self.token_to_id.get(&s) {
                            out.push(id);
                        } else {
                            for ch in s.chars() {
                                if let Some(&id) = self.token_to_id.get(&ch.to_string()) {
                                    out.push(id);
                                }
                            }
                        }
                    }
                }
            }
            TokenizerKind::Llama => {
                let norm = text.replace(' ', "▁");
                let mut syms: Vec<String> = norm.chars().map(|c| c.to_string()).collect();
                self.apply_bpe(&mut syms);
                for s in syms {
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    } else {
                        for &b in s.as_bytes() {
                            let bx = format!("<0x{:02X}>", b);
                            if let Some(&id) = self.token_to_id.get(&bx) {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        }
    }

    fn apply_bpe(&self, syms: &mut Vec<String>) {
        if syms.len() < 2 {
            return;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..syms.len() - 1 {
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(i) = best_idx else {
                break;
            };
            let right = syms.remove(i + 1);
            syms[i].push_str(&right);
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        let tt = self.token_types.get(id as usize).copied().unwrap_or(1);
        if tt == 6 && tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                return vec![b];
            }
        }
        if tt == 3 || tt == 4 || tok.starts_with("<|") && tok.ends_with("|>") {
            return tok.as_bytes().to_vec();
        }
        match self.kind {
            TokenizerKind::Gpt2 => {
                if self.merges.is_empty() {
                    return tok.as_bytes().to_vec();
                }
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                bytes
            }
            TokenizerKind::Llama => tok.replace('▁', " ").into_bytes(),
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(id)).into_owned()
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    #[allow(dead_code)]
    pub fn decode_skip_special(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let tt = self.token_types.get(id as usize).copied().unwrap_or(1);
            if tt == 3 {
                continue;
            }
            if let Some(tok) = self.tokens.get(id as usize) {
                if matches!(
                    tok.as_str(),
                    "<|im_end|>" | "<|endoftext|>" | "<|end_of_text|>" | "<|eot|>" | "<|eot_id|>" | "</s>"
                ) {
                    continue;
                }
            }
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Stateful UTF-8 stream decoder that buffers incomplete trailing multi-byte sequences
/// (e.g. 3-byte Hangul characters split across two byte-level BPE tokens on Muse-Glimmer)
/// until the remaining bytes arrive, preventing spurious U+FFFD replacement characters.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid);
                    }
                    match e.error_len() {
                        None => break, // Incomplete trailing UTF-8 sequence; wait for next token.
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len.min(self.pending.len()));
                        }
                    }
                }
            }
        }
        out
    }

    pub fn push_token(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.push_bytes(&tok.decode_token_bytes(id))
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[inline]
fn is_bpe_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_bpe_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_bpe_newline(c: char) -> bool {
    c == '\n' || c == '\r'
}

#[inline]
fn is_bpe_other(c: char) -> bool {
    !c.is_whitespace() && !is_bpe_letter(c) && !is_bpe_number(c)
}

/// Pure-Rust implementation of Qwen2/3/4 & Llama-3 `tiktoken` pretokenization regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// (`single_digit = true` uses `\p{N}` for Qwen2/3/4; `false` uses `\p{N}{1,3}` for Llama-3/GPT-2).
pub fn pretokenize_tiktoken(text: &str, single_digit: bool) -> Vec<&str> {
    let mut chunks = Vec::new();
    if text.is_empty() {
        return chunks;
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let end_byte = |ci: usize| -> usize {
        if ci < n { chars[ci].0 } else { text.len() }
    };
    let mut idx = 0usize;
    while idx < n {
        let start_b = chars[idx].0;
        let c0 = chars[idx].1;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c0 == '\'' && idx + 1 < n {
            let c1 = chars[idx + 1].1.to_ascii_lowercase();
            if idx + 2 < n {
                let c2 = chars[idx + 2].1.to_ascii_lowercase();
                if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    chunks.push(&text[start_b..end_byte(idx + 3)]);
                    idx += 3;
                    continue;
                }
            }
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                chunks.push(&text[start_b..end_byte(idx + 2)]);
                idx += 2;
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_bpe_letter(c0) {
            idx += 1;
            while idx < n && is_bpe_letter(chars[idx].1) {
                idx += 1;
            }
            chunks.push(&text[start_b..end_byte(idx)]);
            continue;
        }
        if !is_bpe_newline(c0) && !is_bpe_number(c0) && idx + 1 < n && is_bpe_letter(chars[idx + 1].1) {
            idx += 2;
            while idx < n && is_bpe_letter(chars[idx].1) {
                idx += 1;
            }
            chunks.push(&text[start_b..end_byte(idx)]);
            continue;
        }

        // 3. \p{N} (Qwen) or \p{N}{1,3} (GPT-2 / Llama-3)
        if is_bpe_number(c0) {
            let max_digits = if single_digit { 1 } else { 3 };
            let mut d = 0usize;
            while idx < n && d < max_digits && is_bpe_number(chars[idx].1) {
                idx += 1;
                d += 1;
            }
            chunks.push(&text[start_b..end_byte(idx)]);
            continue;
        }

        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if (c0 == ' ' && idx + 1 < n && is_bpe_other(chars[idx + 1].1)) || is_bpe_other(c0) {
            if c0 == ' ' {
                idx += 1;
            }
            while idx < n && is_bpe_other(chars[idx].1) {
                idx += 1;
            }
            while idx < n && is_bpe_newline(chars[idx].1) {
                idx += 1;
            }
            chunks.push(&text[start_b..end_byte(idx)]);
            continue;
        }

        // 5-7. Whitespace rules: `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
        if c0.is_whitespace() {
            let mut ws_end = idx;
            let mut last_nl = None;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                if is_bpe_newline(chars[ws_end].1) {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl_i) = last_nl {
                idx = nl_i + 1;
                chunks.push(&text[start_b..end_byte(idx)]);
                continue;
            }
            if ws_end == n {
                idx = ws_end;
                chunks.push(&text[start_b..end_byte(idx)]);
                continue;
            }
            if ws_end - idx > 1 {
                idx = ws_end - 1;
                chunks.push(&text[start_b..end_byte(idx)]);
                continue;
            }
            idx = ws_end;
            chunks.push(&text[start_b..end_byte(idx)]);
            continue;
        }

        idx += 1;
        chunks.push(&text[start_b..end_byte(idx)]);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};

    #[test]
    fn encode_decode_special_tokens_and_bpe() {
        let vocab = ["h", "e", "l", "o", "he", "ll", " ", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
            .iter()
            .map(|s| GgufValue::Str(s.to_string()))
            .collect();
        let merges = ["h e", "l l"]
            .iter()
            .map(|s| GgufValue::Str(s.to_string()))
            .collect();
        let raw = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_str("tokenizer.ggml.pre", "qwen4")
            .kv_arr("tokenizer.ggml.tokens", vocab)
            .kv_arr("tokenizer.ggml.merges", merges)
            .kv_u32("tokenizer.ggml.eos_token_id", 8)
            .build();
        let tmp = std::env::temp_dir().join("ferrum_tok_test.gguf");
        std::fs::write(&tmp, &raw).unwrap();
        let gf = GgufModelFile::open(&tmp).unwrap();
        let tok = Tokenizer::from_gguf(&gf);
        assert_eq!(tok.pre_kind, PreTokenizerKind::Qwen);
        let ids = tok.encode("<|im_start|><think>hello</think><|im_end|>", false);
        assert_eq!(ids, vec![7, 9, 4, 5, 3, 10, 8]);
        assert_eq!(tok.decode(&ids), "<|im_start|><think>hello</think><|im_end|>");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn qwen4_tiktoken_pretokenizer_xml_underscores_digits_and_unicode() {
        let chunks = pretokenize_tiktoken("<function=remote_exec>\n<parameter=argv>\n18972\n</parameter>\n", true);
        assert_eq!(
            chunks,
            vec![
                "<function", "=remote", "_exec", ">\n",
                "<parameter", "=argv", ">\n",
                "1", "8", "9", "7", "2", "\n",
                "</", "parameter", ">\n",
            ]
        );
        let ws_chunks = pretokenize_tiktoken("   hello — 검증→완료 42", true);
        assert_eq!(
            ws_chunks,
            vec!["  ", " hello", " —", " 검증", "→완료", " ", "4", "2"]
        );
    }

    #[test]
    fn utf8_stream_decoder_reassembles_split_hangul() {
        let src = "쿼리(Query) 데이터 🚀 검증 완료";
        let bytes = src.as_bytes();
        for chunk_sz in [1usize, 2, 3, 4, 5] {
            let mut dec = Utf8StreamDecoder::default();
            let mut out = String::new();
            for chunk in bytes.chunks(chunk_sz) {
                out.push_str(&dec.push_bytes(chunk));
            }
            out.push_str(&dec.flush());
            assert_eq!(out, src, "chunk_sz={}", chunk_sz);
            assert!(!out.contains('\u{FFFD}'));
        }
        // Invalid lone byte followed by valid Hangul emits one U+FFFD and recovers cleanly.
        let mut dec = Utf8StreamDecoder::default();
        let mut mixed = vec![0xFFu8];
        mixed.extend_from_slice("쿼".as_bytes());
        let mut out = dec.push_bytes(&mixed[..2]);
        out.push_str(&dec.push_bytes(&mixed[2..]));
        out.push_str(&dec.flush());
        assert_eq!(out, "\u{FFFD}쿼");
    }
}
