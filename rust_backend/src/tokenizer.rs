//! Pure-Rust GGUF tokenizer supporting GPT-2 byte-level BPE (Qwen2/3/4, Llama-3)
//! and SentencePiece BPE (Llama-2/Mistral) with special-token preservation.

use std::collections::HashMap;

use crate::gguf::GgufModelFile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Gpt2,
    Llama,
}

#[allow(dead_code)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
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
                    | "<|eot_id|>"
                    | "<|start_header_id|>"
                    | "<|end_header_id|>"
                    | "<think>"
                    | "</think>"
                    | "<tool_call>"
                    | "</tool_call>"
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
        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id").filter(|&i| (i as usize) < tokens.len());
        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .filter(|&i| (i as usize) < tokens.len())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .unwrap_or(0);
        let im_end_id = token_to_id
            .get("<|im_end|>")
            .or_else(|| token_to_id.get("<|eot_id|>"))
            .copied();
        let think_start_id = token_to_id.get("<think>").copied();
        let think_end_id = token_to_id.get("</think>").copied();
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(kind == TokenizerKind::Llama);

        let mut stop_ids = vec![eos_id];
        for cand in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>"] {
            if let Some(&id) = token_to_id.get(cand) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        Self {
            kind,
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
                // Split into coarse GPT-2 chunks (whitespace+word / punctuation / digits) for BPE speed.
                for chunk in pretokenize_gpt2(text) {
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
                if matches!(tok.as_str(), "<|im_end|>" | "<|endoftext|>" | "<|eot_id|>" | "</s>") {
                    continue;
                }
            }
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
        } else if b == b' ' || b == b'\t' {
            i += 1;
            if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    i += 1;
                }
            } else if i < bytes.len() && bytes[i].is_ascii_digit() {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            } else {
                while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                    i += 1;
                }
            }
        } else if b.is_ascii_alphabetic() || b >= 0x80 {
            while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                i += 1;
            }
        } else if b.is_ascii_digit() {
            let max_d = (i + 3).min(bytes.len());
            while i < max_d && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else {
            i += 1;
            while i < bytes.len()
                && !bytes[i].is_ascii_alphanumeric()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] < 0x80
            {
                i += 1;
            }
        }
        // Keep UTF-8 boundary valid.
        while i < bytes.len() && (bytes[i] & 0xc0) == 0x80 {
            i += 1;
        }
        chunks.push(&text[start..i]);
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
            .kv_arr("tokenizer.ggml.tokens", vocab)
            .kv_arr("tokenizer.ggml.merges", merges)
            .kv_u32("tokenizer.ggml.eos_token_id", 8)
            .build();
        let tmp = std::env::temp_dir().join("ferrum_tok_test.gguf");
        std::fs::write(&tmp, &raw).unwrap();
        let gf = GgufModelFile::open(&tmp).unwrap();
        let tok = Tokenizer::from_gguf(&gf);
        let ids = tok.encode("<|im_start|><think>hello</think><|im_end|>", false);
        assert_eq!(ids, vec![7, 9, 4, 5, 3, 10, 8]);
        assert_eq!(tok.decode(&ids), "<|im_start|><think>hello</think><|im_end|>");
        let _ = std::fs::remove_file(&tmp);
    }
}
