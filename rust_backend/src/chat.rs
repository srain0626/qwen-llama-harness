//! Pure-Rust RFC-8259 JSON codec, OpenAI/Qwen4 chat template renderer,
//! and `<think>` / `<tool_call>` XML & JSON extractor.

use std::collections::BTreeMap;

pub mod json {
    use std::collections::BTreeMap;

    #[derive(Clone, Debug, PartialEq)]
    pub enum Val {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Val>),
        Obj(BTreeMap<String, Val>),
    }

    impl Val {
        pub fn get(&self, key: &str) -> Option<&Val> {
            match self {
                Self::Obj(m) => m.get(key),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Self::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }
        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Self::Num(n) => Some(*n),
                _ => None,
            }
        }
        pub fn as_i64(&self) -> Option<i64> {
            self.as_f64().map(|n| n as i64)
        }
        pub fn as_usize(&self) -> Option<usize> {
            self.as_f64().and_then(|n| if n >= 0.0 { Some(n as usize) } else { None })
        }
        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Self::Bool(b) => Some(*b),
                _ => None,
            }
        }
        pub fn as_arr(&self) -> Option<&[Val]> {
            match self {
                Self::Arr(a) => Some(a.as_slice()),
                _ => None,
            }
        }
        pub fn to_json(&self) -> String {
            let mut out = String::new();
            self.write_to(&mut out);
            out
        }
        pub fn write_to(&self, out: &mut String) {
            match self {
                Self::Null => out.push_str("null"),
                Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Self::Num(n) => {
                    if n.is_finite() {
                        if n.fract() == 0.0 && n.abs() < 1e15 {
                            out.push_str(&format!("{}", *n as i64));
                        } else {
                            out.push_str(&format!("{}", n));
                        }
                    } else {
                        out.push_str("null");
                    }
                }
                Self::Str(s) => write_str(out, s),
                Self::Arr(items) => {
                    out.push('[');
                    for (i, it) in items.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        it.write_to(out);
                    }
                    out.push(']');
                }
                Self::Obj(map) => {
                    out.push('{');
                    for (i, (k, v)) in map.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        write_str(out, k);
                        out.push(':');
                        v.write_to(out);
                    }
                    out.push('}');
                }
            }
        }
    }

    pub fn write_str(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\x08' => out.push_str("\\b"),
                '\x0c' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
    }

    pub fn parse(input: &str) -> Result<Val, String> {
        let mut p = Parser { s: input.as_bytes(), i: 0 };
        p.ws();
        let v = p.val()?;
        p.ws();
        Ok(v)
    }

    struct Parser<'a> {
        s: &'a [u8],
        i: usize,
    }

    impl<'a> Parser<'a> {
        fn ws(&mut self) {
            while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
                self.i += 1;
            }
        }
        fn peek(&self) -> Option<u8> {
            self.s.get(self.i).copied()
        }
        fn expect(&mut self, ch: u8) -> Result<(), String> {
            if self.peek() == Some(ch) {
                self.i += 1;
                Ok(())
            } else {
                Err(format!("expected '{}' at {}", ch as char, self.i))
            }
        }
        fn val(&mut self) -> Result<Val, String> {
            self.ws();
            match self.peek() {
                Some(b'"') => Ok(Val::Str(self.string()?)),
                Some(b'{') => self.obj(),
                Some(b'[') => self.arr(),
                Some(b't') => { self.lit(b"true")?; Ok(Val::Bool(true)) }
                Some(b'f') => { self.lit(b"false")?; Ok(Val::Bool(false)) }
                Some(b'n') => { self.lit(b"null")?; Ok(Val::Null) }
                Some(b'-') | Some(b'0'..=b'9') => self.num(),
                Some(c) => Err(format!("unexpected '{}' at {}", c as char, self.i)),
                None => Err("unexpected EOF in JSON".to_string()),
            }
        }
        fn lit(&mut self, kw: &[u8]) -> Result<(), String> {
            if self.s[self.i..].starts_with(kw) {
                self.i += kw.len();
                Ok(())
            } else {
                Err(format!("bad literal at {}", self.i))
            }
        }
        fn string(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            while self.i < self.s.len() {
                let b = self.s[self.i];
                self.i += 1;
                if b == b'"' {
                    return Ok(out);
                }
                if b == b'\\' {
                    if self.i >= self.s.len() {
                        return Err("unterminated escape".to_string());
                    }
                    let esc = self.s[self.i];
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'u' => {
                            if self.i + 4 > self.s.len() {
                                return Err("bad \\u escape".to_string());
                            }
                            let hex = std::str::from_utf8(&self.s[self.i..self.i + 4])
                                .map_err(|_| "bad utf8 in \\u")?;
                            self.i += 4;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex in \\u")?;
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.i + 6 <= self.s.len()
                                && self.s[self.i] == b'\\'
                                && self.s[self.i + 1] == b'u'
                            {
                                if let Ok(hex2) = std::str::from_utf8(&self.s[self.i + 2..self.i + 6]) {
                                    if let Ok(low) = u32::from_str_radix(hex2, 16) {
                                        if (0xDC00..=0xDFFF).contains(&low) {
                                            self.i += 6;
                                            let cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                            if let Some(ch) = char::from_u32(cp) {
                                                out.push(ch);
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            } else {
                                out.push('\u{FFFD}');
                            }
                        }
                        other => out.push(other as char),
                    }
                } else {
                    let start = self.i - 1;
                    while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' {
                        self.i += 1;
                    }
                    let slice = std::str::from_utf8(&self.s[start..self.i])
                        .map_err(|_| "invalid utf8 in json string")?;
                    out.push_str(slice);
                }
            }
            Err("unterminated json string".to_string())
        }
        fn num(&mut self) -> Result<Val, String> {
            let start = self.i;
            while self.i < self.s.len()
                && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
            {
                self.i += 1;
            }
            let raw = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "bad number")?;
            let n = raw.parse::<f64>().map_err(|_| format!("invalid number {}", raw))?;
            Ok(Val::Num(n))
        }
        fn arr(&mut self) -> Result<Val, String> {
            self.expect(b'[')?;
            let mut items = Vec::new();
            self.ws();
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(Val::Arr(items));
            }
            loop {
                items.push(self.val()?);
                self.ws();
                match self.peek() {
                    Some(b',') => { self.i += 1; }
                    Some(b']') => { self.i += 1; return Ok(Val::Arr(items)); }
                    _ => return Err(format!("expected ',' or ']' at {}", self.i)),
                }
            }
        }
        fn obj(&mut self) -> Result<Val, String> {
            self.expect(b'{')?;
            let mut map = BTreeMap::new();
            self.ws();
            if self.peek() == Some(b'}') {
                self.i += 1;
                return Ok(Val::Obj(map));
            }
            loop {
                self.ws();
                let k = self.string()?;
                self.ws();
                self.expect(b':')?;
                let v = self.val()?;
                map.insert(k, v);
                self.ws();
                match self.peek() {
                    Some(b',') => { self.i += 1; }
                    Some(b'}') => { self.i += 1; return Ok(Val::Obj(map)); }
                    _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON object string
}

impl ToolCall {
    pub fn to_openai_json(&self) -> json::Val {
        let mut fn_map = BTreeMap::new();
        fn_map.insert("name".to_string(), json::Val::Str(self.name.clone()));
        fn_map.insert("arguments".to_string(), json::Val::Str(self.arguments.clone()));
        let mut obj = BTreeMap::new();
        obj.insert("id".to_string(), json::Val::Str(self.id.clone()));
        obj.insert("type".to_string(), json::Val::Str("function".to_string()));
        obj.insert("function".to_string(), json::Val::Obj(fn_map));
        json::Val::Obj(obj)
    }
}

/// Render a single OpenAI tool schema in canonical key order (`type` -> `function` -> `name`, `description`, `parameters`)
/// so Qwen3/4 immediately sees the tool `name` at the beginning of each `<tools>` line.
pub fn render_tool_schema_json(t: &json::Val) -> String {
    let fn_val = if let Some(f) = t.get("function") { f } else { t };
    let json::Val::Obj(fn_map) = fn_val else {
        return t.to_json();
    };
    let mut out = String::from("{\"type\":\"function\",\"function\":{");
    let mut first = true;
    let push_kv = |out: &mut String, first: &mut bool, k: &str, v: &json::Val| {
        if !*first {
            out.push(',');
        }
        *first = false;
        json::write_str(out, k);
        out.push(':');
        if k == "parameters" {
            if let json::Val::Obj(pmap) = v {
                out.push('{');
                let mut pf = true;
                for pk in ["type", "properties", "required", "additionalProperties"] {
                    if let Some(pv) = pmap.get(pk) {
                        if !pf { out.push(','); }
                        pf = false;
                        json::write_str(out, pk);
                        out.push(':');
                        pv.write_to(out);
                    }
                }
                for (pk, pv) in pmap {
                    if !matches!(pk.as_str(), "type" | "properties" | "required" | "additionalProperties") {
                        if !pf { out.push(','); }
                        pf = false;
                        json::write_str(out, pk);
                        out.push(':');
                        pv.write_to(out);
                    }
                }
                out.push('}');
                return;
            }
        }
        v.write_to(out);
    };
    for k in ["name", "description", "parameters"] {
        if let Some(v) = fn_map.get(k) {
            push_kv(&mut out, &mut first, k, v);
        }
    }
    for (k, v) in fn_map {
        if !matches!(k.as_str(), "name" | "description" | "parameters") {
            push_kv(&mut out, &mut first, k, v);
        }
    }
    out.push_str("}}");
    out
}

/// Collect tool names from an OpenAI `tools` JSON array.
pub fn collect_tool_names(tools: Option<&[json::Val]>) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(ts) = tools {
        for t in ts {
            let name = t
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| t.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !name.is_empty() {
                names.push(name.to_string());
            }
        }
    }
    names
}

fn msg_content_str(msg: &json::Val) -> String {
    match msg.get("content") {
        Some(json::Val::Str(s)) => s.clone(),
        Some(json::Val::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Detect Meta Muse Glimmer (`muse-glimmer` / `Muse-Glimmer-1.5-30B`) architecture or model alias.
pub fn is_muse_glimmer_id(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    low.contains("glimmer") || low.contains("muse-glimmer") || low.contains("muse_glimmer")
}

/// Strip at most one leading `\r\n`/`\n` and one trailing `\r\n`/`\n` without destroying
/// leading indentation on line 1 of multi-line `edit_file` code blocks.
fn strip_single_outer_newline(mut s: &str) -> &str {
    if let Some(r) = s.strip_prefix("\r\n") {
        s = r;
    } else if let Some(r) = s.strip_prefix('\n') {
        s = r;
    }
    if let Some(r) = s.strip_suffix("\r\n") {
        s = r;
    } else if let Some(r) = s.strip_suffix('\n') {
        s = r;
    }
    s
}

/// Render chat completion messages into a model prompt matching Muse Glimmer (ATEM), Qwen4, ChatML, or Llama-3.
/// Returns `(rendered_prompt, started_in_think)`.
pub fn format_chat_prompt(
    arch: &str,
    has_im_start: bool,
    has_llama3_hdr: bool,
    messages: &[json::Val],
    tools: Option<&[json::Val]>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: bool,
) -> (String, bool) {
    let is_muse = is_muse_glimmer_id(arch);
    let is_qwen4 = !is_muse && (arch.eq_ignore_ascii_case("qwen4exp") || arch.to_ascii_lowercase().contains("qwen4"));
    let use_chatml = has_im_start || arch.to_ascii_lowercase().contains("qwen") || !has_llama3_hdr;

    let is_synthetic_harness_user = |m: &json::Val| -> bool {
        let c = msg_content_str(m);
        let t = c.trim_start();
        t.starts_with("[Quality Gate]")
            || t.starts_with("[System]")
            || t.starts_with("[Periodic Reflection]")
            || t.starts_with("[Auto-Resume")
            || t.starts_with("[Evaluator Critique]")
            || t.starts_with("[Adversarial")
            || t.starts_with("[Background Task")
    };

    if is_muse {
        let norm_eff = reasoning_effort.map(|eff| match eff.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => "off",
            "low" | "minimal" => "low",
            "med" | "medium" => "medium",
            "high" => "high",
            _ => "xhigh",
        });
        let effort = match enable_thinking {
            Some(false) => "off",
            Some(true) | None => norm_eff.unwrap_or("xhigh"),
        };

        let mut sys_body = String::new();
        for m in messages {
            let r = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if r == "system" || r == "developer" {
                let c = msg_content_str(m);
                if !c.trim().is_empty() {
                    if !sys_body.is_empty() {
                        sys_body.push_str("\n\n");
                    }
                    sys_body.push_str(c.trim());
                }
            }
        }
        let tool_names = collect_tool_names(tools);
        let mut prompt = String::from("<|start|>system<|message|>");
        if !sys_body.is_empty() {
            prompt.push_str(&sys_body);
            prompt.push_str("\n\n");
        }
        if effort != "off" {
            prompt.push_str("Reasoning strength: ");
            prompt.push_str(effort);
            prompt.push_str(".\n");
        }
        prompt.push_str("# Valid recipients: \"self\", \"user\"");
        for tn in &tool_names {
            prompt.push_str(", \"");
            prompt.push_str(tn);
            prompt.push('"');
        }
        prompt.push('.');
        if let Some(ts) = tools {
            if !ts.is_empty() {
                prompt.push_str("\n\n<atem:tools>\n");
                for t in ts {
                    prompt.push_str(&render_tool_schema_json(t));
                    prompt.push('\n');
                }
                prompt.push_str(
                    "</atem:tools>\n\
                     Invoke tools via ATEM channel blocks:\n\
                     <|start|>assistant to={tool_name}<|message|>\n\
                     <atem:function_calls>\n\
                     <atem:invoke name=\"{tool_name}\">\n\
                     <atem:parameter name=\"{param_name}\">{param_value}</atem:parameter>\n\
                     </atem:invoke>\n\
                     </atem:function_calls><|eom|>",
                );
            }
        }
        prompt.push_str("<|eot|>");

        let last_user_idx = if !preserve_thinking {
            messages
                .iter()
                .enumerate()
                .filter(|(_, m)| {
                    m.get("role").and_then(|v| v.as_str()) == Some("user")
                        && !is_synthetic_harness_user(m)
                })
                .map(|(i, _)| i)
                .last()
                .map(|i| i as isize)
                .unwrap_or(-1)
        } else {
            -1
        };

        let mut call_id_to_name: BTreeMap<String, String> = BTreeMap::new();
        for (idx, m) in messages.iter().enumerate() {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if role == "system" || role == "developer" {
                continue;
            }
            if role == "user" {
                prompt.push_str("<|start|>user<|message|>");
                prompt.push_str(&msg_content_str(m));
                prompt.push_str("<|eot|>");
            } else if role == "assistant" {
                let reasoning = if !preserve_thinking && (idx as isize) < last_user_idx {
                    ""
                } else if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    rc.trim()
                } else if let Some(r) = m.get("reasoning").and_then(|v| v.as_str()) {
                    r.trim()
                } else {
                    ""
                };
                if !reasoning.is_empty() {
                    prompt.push_str("<|start|>assistant to=self<|message|>");
                    prompt.push_str(reasoning);
                    prompt.push_str("<|eom|>");
                }
                let content = msg_content_str(m);
                let tcs_opt = m.get("tool_calls").and_then(|v| v.as_arr());
                let has_tcs = tcs_opt.map(|a| !a.is_empty()).unwrap_or(false);
                if has_tcs {
                    let tcs = tcs_opt.unwrap();
                    let first_name = tcs
                        .first()
                        .and_then(|tc| {
                            tc.get("function")
                                .and_then(|f| f.get("name"))
                                .or_else(|| tc.get("name"))
                                .and_then(|v| v.as_str())
                        })
                        .unwrap_or("tool");
                    prompt.push_str("<|start|>assistant to=");
                    prompt.push_str(first_name);
                    prompt.push_str("<|message|>\n<atem:function_calls>\n");
                    for tc in tcs {
                        let fn_obj = tc.get("function");
                        let name = fn_obj
                            .and_then(|f| f.get("name"))
                            .or_else(|| tc.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if name.is_empty() {
                            continue;
                        }
                        if let Some(cid) = tc.get("id").and_then(|v| v.as_str()) {
                            call_id_to_name.insert(cid.to_string(), name.to_string());
                        }
                        prompt.push_str("  <atem:invoke name=\"");
                        prompt.push_str(name);
                        prompt.push_str("\">\n");
                        let args_val = fn_obj
                            .and_then(|f| f.get("arguments"))
                            .or_else(|| tc.get("arguments"));
                        let parsed_obj = match args_val {
                            Some(json::Val::Str(s)) => {
                                let t = s.trim();
                                if t.is_empty() { None } else { json::parse(t).ok() }
                            }
                            Some(v @ json::Val::Obj(_)) => Some(v.clone()),
                            _ => None,
                        };
                        if let Some(json::Val::Obj(map)) = parsed_obj {
                            for (k, v) in &map {
                                prompt.push_str("    <atem:parameter name=\"");
                                prompt.push_str(k);
                                prompt.push_str("\">");
                                if let json::Val::Str(s) = v {
                                    prompt.push_str(s);
                                } else {
                                    prompt.push_str(&v.to_json());
                                }
                                prompt.push_str("</atem:parameter>\n");
                            }
                        }
                        prompt.push_str("  </atem:invoke>\n");
                    }
                    prompt.push_str("</atem:function_calls><|eom|>");
                    if !content.trim().is_empty() {
                        prompt.push_str("<|start|>assistant to=user<|message|>");
                        prompt.push_str(content.trim());
                    }
                } else {
                    prompt.push_str("<|start|>assistant to=user<|message|>");
                    prompt.push_str(content.trim());
                }
                prompt.push_str("<|eot|>");
            } else if role == "tool" {
                let tname = m
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .or_else(|| {
                        m.get("tool_call_id")
                            .and_then(|v| v.as_str())
                            .and_then(|cid| call_id_to_name.get(cid).cloned())
                    })
                    .unwrap_or_else(|| "tool".to_string());
                prompt.push_str("<|start|>tool ");
                prompt.push_str(&tname);
                prompt.push_str("<|message|><tool_output name=\"");
                prompt.push_str(&tname);
                prompt.push_str("\">");
                prompt.push_str(&msg_content_str(m));
                prompt.push_str("</tool_output><|eot|>");
            }
        }
        if effort == "off" {
            prompt.push_str("<|start|>assistant to=user<|message|>");
            return (prompt, false);
        }
        prompt.push_str("<|start|>assistant to=self<|message|>");
        return (prompt, true);
    }

    if is_qwen4 {
        let norm_eff = reasoning_effort.map(|eff| match eff.trim().to_ascii_lowercase().as_str() {
            "off" => "off",
            "low" | "minimal" => "low",
            "xhigh" | "max" => "xhigh",
            _ => "high",
        });
        let effort = match enable_thinking {
            Some(false) => "off",
            Some(true) | None => norm_eff.unwrap_or("high"),
        };

        // Merge leading system/developer messages into ONE `<|im_start|>system` block alongside
        // Reasoning effort + `# Tools` so Qwen4 never sees a second system turn after `<tools>`.
        let mut lead_end = 0usize;
        let mut sys_body = String::new();
        while lead_end < messages.len() {
            let r = messages[lead_end].get("role").and_then(|v| v.as_str()).unwrap_or("");
            if r == "system" || r == "developer" {
                let c = msg_content_str(&messages[lead_end]);
                if !c.trim().is_empty() {
                    if !sys_body.is_empty() {
                        sys_body.push_str("\n\n");
                    }
                    sys_body.push_str(c.trim());
                }
                lead_end += 1;
            } else {
                break;
            }
        }

        let mut prompt = String::new();
        prompt.push_str("<|im_start|>system\nReasoning effort is set to ");
        prompt.push_str(effort);
        prompt.push('.');
        if !sys_body.is_empty() {
            prompt.push_str("\n\n");
            prompt.push_str(&sys_body);
        }
        if let Some(ts) = tools {
            if !ts.is_empty() {
                prompt.push_str(
                    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                     You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                );
                for t in ts {
                    prompt.push_str(&render_tool_schema_json(t));
                    prompt.push('\n');
                }
                prompt.push_str(
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
                     <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
                     {parameter-value}\n</parameter>\n</function>\n</tool_call>",
                );
            }
        }
        prompt.push_str("<|im_end|>\n");

        let last_user_idx = if !preserve_thinking {
            messages
                .iter()
                .enumerate()
                .filter(|(_, m)| {
                    m.get("role").and_then(|v| v.as_str()) == Some("user")
                        && !is_synthetic_harness_user(m)
                })
                .map(|(i, _)| i)
                .last()
                .map(|i| i as isize)
                .unwrap_or(-1)
        } else {
            -1
        };

        for (idx, m) in messages.iter().enumerate() {
            if idx < lead_end {
                continue;
            }
            let raw_role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let role = if raw_role == "developer" { "system" } else { raw_role };
            if role == "system" || role == "user" {
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(&msg_content_str(m));
                prompt.push_str("<|im_end|>\n");
            } else if role == "assistant" {
                let reasoning = if !preserve_thinking && (idx as isize) < last_user_idx {
                    ""
                } else if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    rc.trim()
                } else if let Some(r) = m.get("reasoning").and_then(|v| v.as_str()) {
                    r.trim()
                } else {
                    ""
                };
                let content = msg_content_str(m);
                prompt.push_str("<|im_start|>assistant\n<think>");
                prompt.push_str(reasoning);
                prompt.push_str("</think>");
                prompt.push_str(content.trim());
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                    for tc in tcs {
                        let fn_obj = tc.get("function");
                        let name = fn_obj
                            .and_then(|f| f.get("name"))
                            .or_else(|| tc.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if name.is_empty() {
                            continue;
                        }
                        prompt.push_str("<tool_call>\n<function=");
                        prompt.push_str(name);
                        prompt.push_str(">\n");
                        let args_val = fn_obj
                            .and_then(|f| f.get("arguments"))
                            .or_else(|| tc.get("arguments"));
                        let parsed_obj: Option<json::Val> = match args_val {
                            Some(json::Val::Str(s)) => {
                                let t = s.trim();
                                if t.is_empty() { None } else { json::parse(t).ok() }
                            }
                            Some(v @ json::Val::Obj(_)) => Some(v.clone()),
                            _ => None,
                        };
                        if let Some(json::Val::Obj(map)) = parsed_obj {
                            for (k, v) in &map {
                                prompt.push_str("<parameter=");
                                prompt.push_str(k);
                                prompt.push_str(">\n");
                                if let json::Val::Str(s) = v {
                                    prompt.push_str(s);
                                } else {
                                    prompt.push_str(&v.to_json());
                                }
                                prompt.push_str("\n</parameter>\n");
                            }
                        }
                        prompt.push_str("</function>\n</tool_call>");
                    }
                }
                prompt.push_str("<|im_end|>\n");
            } else if role == "tool" {
                prompt.push_str("<|im_start|>tool\n");
                prompt.push_str(&msg_content_str(m));
                prompt.push_str("\n<|im_end|>\n");
            }
        }
        prompt.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            prompt.push_str("</think>");
            return (prompt, false);
        }
        return (prompt, true);
    }

    let mut tools_block = String::new();
    if let Some(ts) = tools {
        if !ts.is_empty() {
            tools_block.push_str(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for t in ts {
                tools_block.push_str(&render_tool_schema_json(t));
                tools_block.push('\n');
            }
            tools_block.push_str(
                "</tools>\n\nFor each function call, return a json object with function name and arguments \
                 within <tool_call></tool_call> XML tags:\n<tool_call>\n\
                 {\"name\": \"<function-name>\", \"arguments\": <args-json-object>}\n</tool_call>",
            );
        }
    }

    let mut sys_parts = Vec::new();
    for m in messages {
        if m.get("role").and_then(|v| v.as_str()) == Some("system") {
            let c = msg_content_str(m);
            if !c.is_empty() {
                sys_parts.push(c);
            }
        }
    }
    if !tools_block.is_empty() {
        sys_parts.push(tools_block);
    }

    let mut prompt = String::new();
    if use_chatml {
        if !sys_parts.is_empty() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(&sys_parts.join("\n\n"));
            prompt.push_str("<|im_end|>\n");
        }
        for m in messages {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if role == "system" {
                continue;
            }
            if role == "tool" {
                prompt.push_str("<|im_start|>user\n<tool_response>\n");
                prompt.push_str(&msg_content_str(m));
                prompt.push_str("\n</tool_response><|im_end|>\n");
                continue;
            }
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            if role == "assistant" {
                if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        prompt.push_str("<think>\n");
                        prompt.push_str(rc);
                        prompt.push_str("\n</think>\n");
                    }
                }
            }
            prompt.push_str(&msg_content_str(m));
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                for tc in tcs {
                    let fn_obj = tc.get("function");
                    let name = fn_obj.and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                    let args = fn_obj.and_then(|f| f.get("arguments")).and_then(|v| v.as_str()).unwrap_or("{}");
                    if !name.is_empty() {
                        prompt.push_str("\n<tool_call>\n{\"name\":\"");
                        prompt.push_str(name);
                        prompt.push_str("\",\"arguments\":");
                        prompt.push_str(args);
                        prompt.push_str("}\n</tool_call>");
                    }
                }
            }
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
        if enable_thinking == Some(false) {
            prompt.push_str("<think>\n\n</think>\n\n");
        } else if enable_thinking == Some(true) {
            prompt.push_str("<think>\n");
        }
    } else {
        // Llama-3 header format
        if !sys_parts.is_empty() {
            prompt.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            prompt.push_str(&sys_parts.join("\n\n"));
            prompt.push_str("<|eot_id|>");
        }
        for m in messages {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if role == "system" {
                continue;
            }
            prompt.push_str("<|start_header_id|>");
            prompt.push_str(role);
            prompt.push_str("<|end_header_id|>\n\n");
            prompt.push_str(&msg_content_str(m));
            prompt.push_str("<|eot_id|>");
        }
        prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    (prompt, enable_thinking == Some(true))
}

pub const COMMON_TOOL_ALIASES: &[&str] = &[
    "bash", "sh", "shell", "terminal", "exec", "cmd", "powershell", "pwsh",
    "bash.exec", "shell.exec", "terminal.exec", "cmd.exec", "system.run", "command.run",
    "cat", "view_file", "open_file", "read", "file.read", "fs.read",
    "write", "file.write", "fs.write",
    "edit", "replace", "file.edit", "fs.edit", "file.patch",
    "rg", "search", "find_files", "search.grep", "code.grep", "fs.grep",
    "ls", "dir", "file.list", "fs.list",
    "web.search", "web.browse", "browser.open",
];

fn is_allowed_fallback_tool(name: &str, known_tools: &[String]) -> bool {
    if name.is_empty() {
        return false;
    }
    if name.starts_with("mcp__") {
        return true;
    }
    if known_tools.iter().any(|k| k == name) {
        return true;
    }
    if COMMON_TOOL_ALIASES.contains(&name) {
        return true;
    }
    if known_tools.is_empty() {
        return matches!(
            name,
            "todo" | "note" | "list_dir" | "read_file" | "grep" | "write_file" | "edit_file"
                | "run_command" | "git" | "git_commit" | "remote_exec" | "remote_read"
                | "remote_grep" | "remote_write" | "remote_edit" | "memory_append"
                | "memory_search" | "repo_map" | "symbol_impact" | "web_search" | "web_browse"
                | "a2a_send" | "a2a_get" | "a2a_card" | "delegate_subtasks" | "worktree"
                | "peerlink_claim" | "peerlink_heartbeat"
        );
    }
    false
}

/// Extract `<think>...</think>` reasoning text and `<tool_call>...</tool_call>`
/// calls (both JSON and Qwen XML `<function=...><parameter=...>`, plus truncated-think,
/// unclosed-tag, JSON-array/object, and Markdown prose tool-call rescue) from assistant output.
pub fn extract_reasoning_and_tools(raw: &str, started_in_think: bool) -> (String, String, Vec<ToolCall>) {
    extract_reasoning_and_tools_with_known(raw, started_in_think, &[])
}

fn strip_muse_channel_headers(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(st) = rest.find("<|start|>") {
        out.push_str(&rest[..st]);
        let after = &rest[st + "<|start|>".len()..];
        if let Some(mp) = after.find("<|message|>") {
            rest = &after[mp + "<|message|>".len()..];
        } else {
            break;
        }
    }
    if !rest.starts_with("<|start|>") {
        out.push_str(rest);
    }
    out.replace("<|eom|>", "")
        .replace("<|eot|>", "")
        .replace("<|end_of_text|>", "")
}

fn parse_xml_attr<'a>(tag_head: &'a str, attr: &str) -> Option<&'a str> {
    for pat in [format!("{}=\"", attr), format!("{}='", attr)] {
        if let Some(p) = tag_head.find(&pat) {
            let quote = pat.as_bytes()[pat.len() - 1] as char;
            let after = &tag_head[p + pat.len()..];
            if let Some(ed) = after.find(quote) {
                return Some(after[..ed].trim());
            }
        }
    }
    None
}

/// Parse Meta Muse Glimmer ATEM `<atem:function_calls>...<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`.
pub fn parse_atem_tool_calls(text: &str, start_idx: usize) -> (String, Vec<ToolCall>) {
    if !text.contains("<atem:invoke") {
        return (text.to_string(), Vec::new());
    }
    let mut clean = String::new();
    let mut calls = Vec::new();
    let mut rest = text;

    // Strip outer `<atem:function_calls>` wrappers while parsing every `<atem:invoke ...>` block.
    while let Some(inv_p) = rest.find("<atem:invoke") {
        let prefix = &rest[..inv_p];
        clean.push_str(&prefix.replace("<atem:function_calls>", "").replace("</atem:function_calls>", ""));
        let after_inv = &rest[inv_p + "<atem:invoke".len()..];
        let Some(gt) = after_inv.find('>') else {
            break;
        };
        let head = &after_inv[..gt];
        let name = parse_xml_attr(head, "name").unwrap_or("").to_string();
        let body_start = &after_inv[gt + 1..];
        let (inv_body, next_rest) = if let Some(ed) = body_start.find("</atem:invoke>") {
            (&body_start[..ed], &body_start[ed + "</atem:invoke>".len()..])
        } else {
            (body_start, "")
        };
        if !name.is_empty() {
            let mut args = BTreeMap::new();
            let mut p_scan = inv_body;
            while let Some(pp) = p_scan.find("<atem:parameter") {
                let after_p = &p_scan[pp + "<atem:parameter".len()..];
                let Some(pgt) = after_p.find('>') else { break };
                let phead = &after_p[..pgt];
                let pkey = parse_xml_attr(phead, "name").unwrap_or("").to_string();
                let val_start = &after_p[pgt + 1..];
                let (raw_val, rem_p) = if let Some(ped) = val_start.find("</atem:parameter>") {
                    (&val_start[..ped], &val_start[ped + "</atem:parameter>".len()..])
                } else {
                    (val_start, "")
                };
                if !pkey.is_empty() {
                    let sliced = strip_single_outer_newline(raw_val);
                    let trimmed = sliced.trim();
                    let jv = if !trimmed.is_empty()
                        && (matches!(trimmed.as_bytes()[0], b'{' | b'[' | b'"')
                            || matches!(trimmed, "true" | "false" | "null")
                            || trimmed.parse::<f64>().is_ok())
                    {
                        json::parse(trimmed).unwrap_or_else(|_| json::Val::Str(sliced.to_string()))
                    } else {
                        json::Val::Str(sliced.to_string())
                    };
                    args.insert(pkey, jv);
                }
                p_scan = rem_p;
            }
            calls.push(ToolCall {
                id: format!("call_{}", start_idx + calls.len() + 1),
                name,
                arguments: json::Val::Obj(args).to_json(),
            });
        }
        rest = next_rest;
    }
    clean.push_str(&rest.replace("<atem:function_calls>", "").replace("</atem:function_calls>", ""));
    (clean, calls)
}

pub fn extract_reasoning_and_tools_with_known(
    raw: &str,
    started_in_think: bool,
    known_tools: &[String],
) -> (String, String, Vec<ToolCall>) {
    let mut reasoning = String::new();
    let owned_rest: String;
    let mut rest = raw;

    // 0. Extract explicit Muse Glimmer `<|start|>assistant to=self<|message|>...<|eom|>` blocks when present.
    if rest.contains("to=self<|message|>") {
        let mut r_parts = Vec::new();
        let mut kept = String::with_capacity(rest.len());
        let mut cur = rest;
        while let Some( p_self ) = cur.find("to=self<|message|>") {
            let hdr_start = cur[..p_self].rfind("<|start|>").unwrap_or(p_self);
            kept.push_str(&cur[..hdr_start]);
            let after = &cur[p_self + "to=self<|message|>".len()..];
            if let Some(eom) = after.find("<|eom|>") {
                let r_chunk = after[..eom].trim();
                if !r_chunk.is_empty() {
                    r_parts.push(r_chunk.to_string());
                }
                cur = &after[eom + "<|eom|>".len()..];
            } else if let Some(at_p) = after.find("<atem:function_calls>").or_else(|| after.find("<atem:invoke")) {
                let r_chunk = after[..at_p].trim();
                if !r_chunk.is_empty() {
                    r_parts.push(r_chunk.to_string());
                }
                cur = &after[at_p..];
                break;
            } else {
                let r_chunk = after.trim();
                if !r_chunk.is_empty() {
                    r_parts.push(r_chunk.to_string());
                }
                cur = "";
                break;
            }
        }
        kept.push_str(cur);
        if !r_parts.is_empty() {
            reasoning = r_parts.join("\n");
        }
        owned_rest = kept;
        rest = &owned_rest;
    } else if started_in_think {
        let end_think = rest.find("</think>").map(|p| (p, "</think>".len()));
        let end_eom = rest.find("<|eom|>").map(|p| (p, "<|eom|>".len()));
        let chosen_end = match (end_think, end_eom) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if let Some((end_p, tag_len)) = chosen_end {
            reasoning = rest[..end_p].trim().to_string();
            rest = &rest[end_p + tag_len..];
        } else if let Some(at_p) = rest.find("<atem:function_calls>").or_else(|| rest.find("<atem:invoke")) {
            reasoning = rest[..at_p].trim().to_string();
            rest = &rest[at_p..];
        } else if let Some(tc_p) = rest.find("<tool_call>") {
            // Rescue tool calls emitted when `</think>` was omitted or truncated.
            reasoning = rest[..tc_p].trim().to_string();
            rest = &rest[tc_p..];
        } else if let Some(fn_p) = rest.find("<function=") {
            reasoning = rest[..fn_p].trim().to_string();
            rest = &rest[fn_p..];
        } else {
            return (strip_muse_channel_headers(rest).trim().to_string(), String::new(), Vec::new());
        }
    } else if let Some(st) = rest.find("<think>") {
        let after = &rest[st + "<think>".len()..];
        if let Some(ed) = after.find("</think>") {
            reasoning = after[..ed].trim().to_string();
            let mut combined = String::with_capacity(rest.len());
            combined.push_str(&rest[..st]);
            combined.push_str(&after[ed + "</think>".len()..]);
            return extract_tools_with_fallbacks(&combined, reasoning, known_tools);
        } else if let Some(tc_p) = after.find("<tool_call>") {
            reasoning = after[..tc_p].trim().to_string();
            let mut combined = String::with_capacity(rest.len());
            combined.push_str(&rest[..st]);
            combined.push_str(&after[tc_p..]);
            return extract_tools_with_fallbacks(&combined, reasoning, known_tools);
        } else {
            reasoning = after.trim().to_string();
            return (reasoning, rest[..st].trim().to_string(), Vec::new());
        }
    }
    extract_tools_with_fallbacks(rest, reasoning, known_tools)
}

fn extract_tools_with_fallbacks(
    text: &str,
    reasoning: String,
    known_tools: &[String],
) -> (String, String, Vec<ToolCall>) {
    let mut content = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;

    // 0. Meta Muse Glimmer ATEM `<atem:function_calls>...<atem:invoke name="...">` extraction
    if rest.contains("<atem:invoke") {
        let (cleaned_atem, atem_calls) = parse_atem_tool_calls(rest, 0);
        if !atem_calls.is_empty() {
            let clean_c = strip_muse_channel_headers(&cleaned_atem).trim().to_string();
            return (reasoning, clean_c, atem_calls);
        }
    }

    while let Some(st) = rest.find("<tool_call>") {
        content.push_str(&rest[..st]);
        let after = &rest[st + "<tool_call>".len()..];
        if let Some(ed) = after.find("</tool_call>") {
            let body = after[..ed].trim();
            if let Some(tc) = parse_tool_call_body(body, idx) {
                calls.push(tc);
                idx += 1;
            }
            rest = &after[ed + "</tool_call>".len()..];
        } else {
            // Rescue unclosed trailing `<tool_call><function=...>` truncated at EOS.
            let body = after.trim();
            if let Some(tc) = parse_tool_call_body(body, idx) {
                calls.push(tc);
            } else {
                content.push_str(&rest[st..]);
            }
            rest = "";
            break;
        }
    }
    content.push_str(rest);

    // Rescue bare `<function=NAME>...</function>` without outer `<tool_call>` tags.
    if calls.is_empty() && content.contains("<function=") {
        if let Some(fpos) = content.find("<function=") {
            if let Some(tc) = parse_tool_call_body(&content[fpos..], 0) {
                if is_allowed_fallback_tool(&tc.name, known_tools) {
                    let prefix = content[..fpos].trim().to_string();
                    return (reasoning, prefix, vec![tc]);
                }
            }
        }
    }

    // Rescue JSON object/array (`[{"name":"bash","input":{...}}]` or `{"tool":"...","arguments":{...}}`)
    // and Markdown `**tool_name**\n```json\n{...}\n```` when no `<tool_call>` tag was emitted.
    if calls.is_empty() {
        let rescued = rescue_prose_or_json_tool_calls(&content, known_tools);
        if !rescued.is_empty() {
            return (reasoning, String::new(), rescued);
        }
    }

    let final_content = if content.contains("<|start|>") || content.contains("<|eom|>") || content.contains("<|eot|>") {
        strip_muse_channel_headers(&content)
    } else {
        content
    };
    (reasoning, final_content.trim().to_string(), calls)
}

fn extract_json_tool_obj(v: &json::Val, idx: usize, known_tools: &[String]) -> Option<ToolCall> {
    let json::Val::Obj(map) = v else { return None };
    let name = map
        .get("name")
        .or_else(|| map.get("tool"))
        .and_then(|x| x.as_str())
        .or_else(|| map.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()))
        .unwrap_or("")
        .trim();
    if !is_allowed_fallback_tool(name, known_tools) {
        return None;
    }
    let args_val = map
        .get("arguments")
        .or_else(|| map.get("args"))
        .or_else(|| map.get("input"))
        .or_else(|| map.get("parameters"))
        .or_else(|| map.get("function").and_then(|f| f.get("arguments")));
    let args_str = match args_val {
        Some(json::Val::Str(s)) => {
            if json::parse(s).is_ok() { s.clone() } else { return None; }
        }
        Some(obj @ json::Val::Obj(_)) => obj.to_json(),
        None => {
            // Flat JSON tool call `{"tool":"read_file","path":"a.py"}` requires at least 1 extra field
            // or explicit `"tool"` key so normal prose objects `{"name":"foo"}` are never misparsed.
            if !map.contains_key("tool") && map.len() <= 1 {
                return None;
            }
            let mut flat = BTreeMap::new();
            for (k, val) in map {
                if !matches!(k.as_str(), "tool" | "name" | "id" | "type") {
                    flat.insert(k.clone(), val.clone());
                }
            }
            json::Val::Obj(flat).to_json()
        }
        _ => return None,
    };
    let id = map
        .get("id")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("call_{}", idx + 1));
    Some(ToolCall {
        id,
        name: name.to_string(),
        arguments: args_str,
    })
}

pub fn rescue_prose_or_json_tool_calls(text: &str, known_tools: &[String]) -> Vec<ToolCall> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    // 1. Direct JSON array `[{"id":"toolu_...","name":"bash","input":{...}}]` or JSON object
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end_matches("```").trim())
        .unwrap_or(trimmed);
    if stripped.starts_with('[') || stripped.starts_with('{') {
        if let Ok(v) = json::parse(stripped) {
            match v {
                json::Val::Arr(items) => {
                    let mut out = Vec::new();
                    for it in &items {
                        if let Some(tc) = extract_json_tool_obj(it, out.len(), known_tools) {
                            out.push(tc);
                        }
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
                obj @ json::Val::Obj(_) => {
                    if let Some(tc) = extract_json_tool_obj(&obj, 0, known_tools) {
                        return vec![tc];
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Markdown `**tool_name**\n```json\n{...}\n```` blocks (e.g. `**Tool calls:**\n\n**todo**\n```json...`)
    let mut md_calls = Vec::new();
    let lines: Vec<&str> = trimmed.lines().collect();
    let mut li = 0usize;
    while li < lines.len() {
        let ln = lines[li].trim();
        let cand_name = ln
            .strip_prefix("**")
            .and_then(|s| s.strip_suffix("**"))
            .or_else(|| ln.strip_prefix("### ").map(|s| s.trim_matches('`').trim_matches('*')))
            .or_else(|| ln.strip_prefix("- `").and_then(|s| s.strip_suffix('`')))
            .map(|s| s.trim().trim_end_matches(':').trim())
            .unwrap_or("");
        if is_allowed_fallback_tool(cand_name, known_tools) {
            // Look ahead up to 2 lines for a fenced JSON block or `{...}` line.
            let mut nj = li + 1;
            while nj < lines.len() && lines[nj].trim().is_empty() {
                nj += 1;
            }
            if nj < lines.len() {
                let next_ln = lines[nj].trim();
                if next_ln.starts_with("```") {
                    let mut jbody = String::new();
                    nj += 1;
                    while nj < lines.len() && !lines[nj].trim().starts_with("```") {
                        jbody.push_str(lines[nj]);
                        jbody.push('\n');
                        nj += 1;
                    }
                    if let Ok(jv @ json::Val::Obj(_)) = json::parse(jbody.trim()) {
                        md_calls.push(ToolCall {
                            id: format!("call_{}", md_calls.len() + 1),
                            name: cand_name.to_string(),
                            arguments: jv.to_json(),
                        });
                        li = nj + 1;
                        continue;
                    }
                } else if next_ln.starts_with('{') {
                    if let Ok(jv @ json::Val::Obj(_)) = json::parse(next_ln) {
                        md_calls.push(ToolCall {
                            id: format!("call_{}", md_calls.len() + 1),
                            name: cand_name.to_string(),
                            arguments: jv.to_json(),
                        });
                        li = nj + 1;
                        continue;
                    }
                }
            }
        }
        li += 1;
    }
    md_calls
}

fn parse_tool_call_body(body: &str, idx: usize) -> Option<ToolCall> {
    let id = format!("call_{}", idx + 1);
    // 1. JSON format: {"name": "...", "arguments": {...}} or {"name": "...", "input": {...}}
    if body.starts_with('{') {
        if let Ok(v) = json::parse(body) {
            let name = v
                .get("name")
                .or_else(|| v.get("tool"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            if !name.is_empty() {
                let args = match v.get("arguments").or_else(|| v.get("input")).or_else(|| v.get("args")) {
                    Some(json::Val::Str(s)) => s.clone(),
                    Some(other) => other.to_json(),
                    None => "{}".to_string(),
                };
                return Some(ToolCall { id, name, arguments: args });
            }
        }
    }
    // 2. Qwen3/4 XML format: <function=name><parameter=k>v</parameter></function>
    if let Some(fpos) = body.find("<function=") {
        let after_f = &body[fpos + "<function=".len()..];
        if let Some(gt) = after_f.find('>') {
            let name = after_f[..gt].trim().trim_matches('"').to_string();
            let mut fbody = &after_f[gt + 1..];
            if let Some(fe) = fbody.find("</function>") {
                fbody = &fbody[..fe];
            }
            let ftrimmed = fbody.trim();
            if ftrimmed.starts_with('{') && !ftrimmed.contains("<parameter=") {
                if let Ok(jv @ json::Val::Obj(_)) = json::parse(ftrimmed) {
                    if !name.is_empty() {
                        return Some(ToolCall { id, name, arguments: jv.to_json() });
                    }
                }
            }
            let mut args = BTreeMap::new();
            while let Some(ppos) = fbody.find("<parameter=") {
                let after_p = &fbody[ppos + "<parameter=".len()..];
                let Some(pgt) = after_p.find('>') else { break };
                let pkey = after_p[..pgt].trim().trim_matches('"').to_string();
                let pval_raw = &after_p[pgt + 1..];
                let (pval_slice, rest_slice) = if let Some(pe) = pval_raw.find("</parameter>") {
                    (&pval_raw[..pe], &pval_raw[pe + "</parameter>".len()..])
                } else {
                    (pval_raw, "")
                };
                let pval_s = pval_slice.trim();
                let jv = json::parse(pval_s).unwrap_or_else(|_| json::Val::Str(pval_s.to_string()));
                args.insert(pkey, jv);
                fbody = rest_slice;
            }
            if !name.is_empty() {
                return Some(ToolCall { id, name, arguments: json::Val::Obj(args).to_json() });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_think_and_both_tool_formats() {
        let raw_json = "<think>plan step</think>\n<tool_call>\n{\"name\":\"run_cmd\",\"arguments\":{\"cmd\":\"ls\"}}\n</tool_call>";
        let (r, c, tc) = extract_reasoning_and_tools(raw_json, false);
        assert_eq!(r, "plan step");
        assert!(c.is_empty());
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].name, "run_cmd");

        let raw_xml = "let's check</think><tool_call><function=read_file><parameter=path>a.rs</parameter><parameter=limit>20</parameter></function></tool_call>";
        let (r2, c2, tc2) = extract_reasoning_and_tools(raw_xml, true);
        assert_eq!(r2, "let's check");
        assert!(c2.is_empty());
        assert_eq!(tc2.len(), 1);
        assert_eq!(tc2[0].name, "read_file");
        assert!(tc2[0].arguments.contains("\"limit\":20"));
    }

    #[test]
    fn qwen4_chat_template_xml_tools_and_preserve_thinking() {
        let msgs_val = json::parse(
            r#"[
              {"role":"user","content":"first"},
              {"role":"assistant","reasoning_content":"old thought","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.rs\",\"line\":5}"}}]},
              {"role":"tool","tool_call_id":"c1","content":"ok"},
              {"role":"user","content":"second"}
            ]"#,
        ).unwrap();
        let tools_val = json::parse(r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]"#).unwrap();
        let msgs = msgs_val.as_arr().unwrap();
        let tools = tools_val.as_arr();

        let (p_drop, in_think) = format_chat_prompt("qwen4exp", true, false, msgs, tools, None, None, false);
        assert!(in_think);
        assert!(p_drop.starts_with("<|im_start|>system\nReasoning effort is set to high."));
        assert!(p_drop.contains("<function={function-name}>"));
        assert!(p_drop.contains("<tool_call>\n<function=read_file>\n"));
        assert!(p_drop.contains("<parameter=path>\na.rs\n</parameter>\n"));
        assert!(p_drop.contains("<parameter=line>\n5\n</parameter>\n"));
        assert!(p_drop.contains("<|im_start|>tool\nok\n<|im_end|>\n"));
        assert!(p_drop.contains("<think></think>"));
        assert!(!p_drop.contains("old thought"));
        assert!(p_drop.ends_with("<|im_start|>assistant\n<think>"));

        let (p_keep, in_think_off) = format_chat_prompt("qwen4exp", true, false, msgs, None, Some(false), None, true);
        assert!(!in_think_off);
        assert!(p_keep.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"));
        assert!(p_keep.contains("<think>old thought</think>"));
        assert!(p_keep.ends_with("<|im_start|>assistant\n<think></think>"));

        // Leading system message MUST be merged into the SINGLE `<|im_start|>system` block alongside `<tools>`
        let sys_msgs = json::parse(
            r#"[
              {"role":"system","content":"You are an autonomous engineering agent."},
              {"role":"developer","content":"Always verify with tools."},
              {"role":"user","content":"Run tests"}
            ]"#,
        ).unwrap();
        let (p_merged, _) = format_chat_prompt("qwen4exp", true, false, sys_msgs.as_arr().unwrap(), tools, None, Some("high"), false);
        assert_eq!(p_merged.matches("<|im_start|>system").count(), 1);
        let sys_end = p_merged.find("<|im_end|>").unwrap();
        let sys_block = &p_merged[..sys_end];
        assert!(sys_block.contains("Reasoning effort is set to high."));
        assert!(sys_block.contains("You are an autonomous engineering agent."));
        assert!(sys_block.contains("Always verify with tools."));
        assert!(sys_block.contains("<tools>"));
    }

    #[test]
    fn rescue_surrogate_pairs_missing_think_close_json_array_and_markdown_tools() {
        let parsed = json::parse(r#"{"msg":"rocket \uD83D\uDE80 ok"}"#).unwrap();
        assert_eq!(parsed.get("msg").unwrap().as_str().unwrap(), "rocket 🚀 ok");

        // Missing </think> before <tool_call> and unclosed trailing </tool_call>
        let raw_trunc = "analyzing repo...\n<tool_call>\n<function=remote_exec>\n<parameter=argv>\n[\"git\",\"status\"]\n</parameter>";
        let (r, c, tcs) = extract_reasoning_and_tools_with_known(raw_trunc, true, &[String::from("remote_exec")]);
        assert_eq!(r, "analyzing repo...");
        assert!(c.is_empty());
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "remote_exec");

        // Anthropic-style JSON array fallback
        let raw_anth = "need command</think>\n[{\"id\":\"toolu_01\",\"name\":\"bash\",\"input\":{\"command\":\"git rev-parse HEAD\"}}]";
        let (_, _, tcs2) = extract_reasoning_and_tools_with_known(raw_anth, true, &[String::from("run_command")]);
        assert_eq!(tcs2.len(), 1);
        assert_eq!(tcs2[0].name, "bash");
        assert!(tcs2[0].arguments.contains("git rev-parse HEAD"));

        // Markdown `**Tool calls:**` fallback
        let raw_md = "planning</think>\n**Tool calls:**\n\n**todo**\n```json\n{\"action\":\"set\",\"items\":[\"step 1\"]}\n```\n\n**note**\n```json\n{\"kind\":\"plan\",\"text\":\"check diff\"}\n```";
        let (_, _, tcs3) = extract_reasoning_and_tools_with_known(raw_md, true, &[String::from("todo"), String::from("note")]);
        assert_eq!(tcs3.len(), 2);
        assert_eq!(tcs3[0].name, "todo");
        assert_eq!(tcs3[1].name, "note");
    }

    #[test]
    fn muse_glimmer_atem_template_channel_reasoning_and_parallel_tools() {
        let msgs_val = json::parse(
            r#"[
              {"role":"system","content":"You are an autonomous coding agent."},
              {"role":"user","content":"Check tests"},
              {"role":"assistant","reasoning_content":"old self thought","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"run_command","arguments":"{\"command\":\"pytest -q\",\"timeout\":30}"}}]},
              {"role":"tool","tool_call_id":"c1","content":"2 passed"},
              {"role":"user","content":"[Quality Gate] Verify edge cases"}
            ]"#,
        ).unwrap();
        let tools_val = json::parse(
            r#"[{"type":"function","function":{"name":"run_command","parameters":{"type":"object"}}}]"#,
        ).unwrap();
        let (prompt, in_think) = format_chat_prompt(
            "muse-glimmer",
            false,
            false,
            msgs_val.as_arr().unwrap(),
            tools_val.as_arr(),
            Some(true),
            Some("medium"),
            false, // preserve_thinking=false must STILL keep turn after last real user when [Quality Gate] is synthetic!
        );
        assert!(in_think);
        assert!(prompt.starts_with("<|start|>system<|message|>You are an autonomous coding agent.\n\nReasoning strength: medium."));
        assert!(prompt.contains("<atem:tools>"));
        // Because `[Quality Gate]` is a synthetic harness turn, `old self thought` after `"Check tests"` stays KV-intact!
        assert!(prompt.contains("<|start|>assistant to=self<|message|>old self thought<|eom|>"));
        assert!(prompt.contains("<atem:invoke name=\"run_command\">"));
        assert!(prompt.contains("<atem:parameter name=\"command\">pytest -q</atem:parameter>"));
        assert!(prompt.contains("<|start|>tool run_command<|message|><tool_output name=\"run_command\">2 passed</tool_output><|eot|>"));
        assert!(prompt.ends_with("<|start|>assistant to=self<|message|>"));

        // Parse generated ATEM output with `started_in_think = true`, parallel invokes, and preserved indentation
        let raw_gen = "1. Inspect file\n2. Run test<|eom|><|start|>assistant to=edit_file<|message|>\n<atem:function_calls>\n  <atem:invoke name=\"edit_file\">\n    <atem:parameter name=\"path\">src/lib.rs</atem:parameter>\n    <atem:parameter name=\"old_text\">\n    let x = 1;\n</atem:parameter>\n    <atem:parameter name=\"new_text\">\n    let x = 2;\n</atem:parameter>\n  </atem:invoke>\n  <atem:invoke name=\"bash.exec\">\n    <atem:parameter name=\"command\">cargo test</atem:parameter>\n  </atem:invoke>\n</atem:function_calls><|eom|>";
        let (r, c, tcs) = extract_reasoning_and_tools(raw_gen, true);
        assert_eq!(r, "1. Inspect file\n2. Run test");
        assert!(c.is_empty(), "unexpected content leak: {:?}", c);
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0].name, "edit_file");
        let a0 = json::parse(&tcs[0].arguments).unwrap();
        assert_eq!(a0.get("old_text").unwrap().as_str().unwrap(), "    let x = 1;");
        assert_eq!(tcs[1].name, "bash.exec");
    }
}
