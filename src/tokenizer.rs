//! Byte-level BPE tokenizer of Inkling-2 (GPT-4o pre-tokenizer, merges from the GGUF, ignore_merges),
//! the control tokens split out first, and the chat prompt of the model's template.

use crate::gguf::{Gguf, Value};
use anyhow::{Context, Result};
use std::collections::HashMap;

const PRE_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokenizer of tokenizer.ggml.pre "qwen35" and "qwen4" (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35).
const QWEN35_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Pre-tokenizer of tokenizer.ggml.pre "tekken-num3" (Mistral 5, llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3):
/// Inkling's words without the contractions, numbers in right-aligned groups of 3 digits.
const TEKKEN_NUM3_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pre-tokenizer regex for a GGUF's tokenizer.ggml.pre; Inkling's when absent or unknown.
fn pre_regex(g: &Gguf) -> &'static str {
    match g.kv.get("tokenizer.ggml.pre").and_then(|v| v.as_str()) {
        Some("qwen35" | "qwen4") => QWEN35_REGEX,
        Some("tekken-num3") => TEKKEN_NUM3_REGEX,
        _ => PRE_REGEX,
    }
}

pub struct Tokenizer {
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>, // longest first
    is_special: Vec<bool>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    re: fancy_regex::Regex,
    pub eos: u32,
}

/// GPT-2 bytes_to_unicode
fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xa1..=0xac)
        .chain(0xae..=0xff)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::new();
    for (b, c) in bs.iter().zip(&cs) {
        let ch = char::from_u32(*c).unwrap();
        enc[*b as usize] = ch;
        dec.insert(ch, *b as u8);
    }
    (enc, dec)
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Self> {
        let strs = |k: &str| -> Result<Vec<String>> {
            match g.kv.get(k) {
                Some(Value::Arr(a)) => Ok(a
                    .iter()
                    .map(|v| v.as_str().unwrap_or("").to_string())
                    .collect()),
                _ => anyhow::bail!("missing {k}"),
            }
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?;
        let types: Vec<u64> = match g.kv.get("tokenizer.ggml.token_type") {
            Some(Value::Arr(a)) => a.iter().map(|v| v.as_u64().unwrap_or(1)).collect(),
            _ => vec![1; tokens.len()],
        };
        let ids: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let ranks = merges
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                m.split_once(' ')
                    .map(|(a, b)| ((a.to_string(), b.to_string()), i))
            })
            .collect();
        let is_special: Vec<bool> = types.iter().map(|&t| t == 3 || t == 4).collect();
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| is_special[*i])
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (byte_enc, byte_dec) = byte_tables();
        let eos = g.u("tokenizer.ggml.eos_token_id").unwrap_or(200006) as u32;
        Ok(Tokenizer {
            tokens,
            ids,
            ranks,
            specials,
            is_special,
            byte_enc,
            byte_dec,
            re: fancy_regex::Regex::new(pre_regex(g)).context("pre-tokenizer regex")?,
            eos,
        })
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let enc: String = word.bytes().map(|b| self.byte_enc[b as usize]).collect();
        if let Some(&id) = self.ids.get(&enc) {
            out.push(id); // ignore_merges: a whole word in the vocabulary is one token
            return;
        }
        let mut parts: Vec<String> = enc.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts[i] = merged;
            parts.remove(i + 1);
        }
        for p in parts {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                None => {
                    // unknown piece: fall back to its single bytes
                    for ch in p.chars() {
                        if let Some(&id) = self.ids.get(&ch.to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.re.find_iter(text).flatten() {
            self.bpe(m.as_str(), out);
        }
    }

    /// Encode text; control tokens written literally (e.g. "<|end_message|>") become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // earliest special token occurrence (longest at a tie)
            let mut best: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if best.is_none_or(|(bp, bs, _)| p < bp || (p == bp && s.len() > bs.len())) {
                        best = Some((p, s.as_str(), *id));
                    }
                }
            }
            match best {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break 'outer;
                }
            }
        }
        out
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    /// Bytes of a token (specials as their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        if self.is_special(id) {
            return t.as_bytes().to_vec();
        }
        t.chars()
            .filter_map(|c| self.byte_dec.get(&c).copied())
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Chat prompt in the format of the model's template (no tools, text only).
/// `history`: (role, content) with role "system", "user" or "assistant".
pub fn chat_prompt(history: &[(String, String)], effort: f32) -> String {
    let role_tok = |r: &str| match r {
        "system" => "<|message_system|>",
        "assistant" => "<|message_model|>",
        "tool" => "<|message_tool|>",
        _ => "<|message_user|>",
    };
    let effort_str = if effort == 0.0 {
        "0".to_string()
    } else {
        format!("{effort}")
    };
    let effort_msg = format!(
        "<|message_system|><|content_text|>Thinking effort level: {effort_str}<|end_message|>"
    );
    let mut s = String::new();
    let mut emitted = false;
    for (role, content) in history {
        if !emitted && role != "system" {
            s += &effort_msg;
            emitted = true;
        }
        s += role_tok(role);
        s += "<|content_text|>";
        s += content;
        s += "<|end_message|>";
        if role == "assistant" {
            s += "<|content_model_end_sampling|>";
        }
    }
    if !emitted {
        s += &effort_msg;
    }
    s
}

/// Chat prompt of Qwen4's template (GGUF tokenizer.chat_template, text only, no tools), ending with
/// the generation prompt. `effort`: "xhigh", "high", "low" or "off" (the template's reasoning_effort).
/// Past assistant turns carry no reasoning here, so they render as `<think></think>` + trimmed text.
pub fn qwen4_chat_prompt(history: &[(String, String)], effort: &str) -> String {
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
    for (role, content) in history {
        match role.as_str() {
            "assistant" => {
                s += "<|im_start|>assistant\n<think></think>";
                s += content.trim();
                s += "<|im_end|>\n";
            }
            "tool" => {
                s += "<|im_start|>tool\n";
                s += content;
                s += "\n<|im_end|>\n";
            }
            r => {
                let r = if r == "system" || r == "developer" { "system" } else { "user" };
                s += &format!("<|im_start|>{r}\n{content}<|im_end|>\n");
            }
        }
    }
    s += "<|im_start|>assistant\n<think>";
    if effort == "off" {
        s += "</think>";
    }
    s
}

/// Chat prompt of Mistral 5 Nano's template (GGUF tokenizer.chat_template, text only, no tools), ready for the
/// model's turn: the BOS, the system prompts where they stand, `[MODEL_SETTINGS]` before the first user turn,
/// `[INST]...[/INST]` around user turns, assistant turns followed by the EOS. Consecutive messages of one role
/// share one `[INST]` and are joined by a blank line. `effort`: "low", "high" or "max" (reasoning_effort).
pub fn mistral5_chat_prompt(history: &[(String, String)], effort: &str) -> String {
    let mut s = String::from("<s>");
    let mut first_user = true;
    let mut text = false;
    for (i, (role, content)) in history.iter().enumerate() {
        let role = match role.as_str() {
            "system" | "developer" => "system",
            "assistant" => "assistant",
            _ => "user",
        };
        let prev = if i > 0 { Some(history[i - 1].0.as_str()) } else { None };
        let same = |r: Option<&str>| r.map(|r| match r { "system" | "developer" => "system", "assistant" => "assistant", _ => "user" }) == Some(role);
        let first = !same(prev);
        let last = !same(history.get(i + 1).map(|m| m.0.as_str()));
        if first || role == "system" {
            text = false;
        }
        let mut body = String::new();
        if !content.is_empty() {
            if text {
                body += "\n\n";
            }
            body += content;
            text = true;
        }
        match role {
            "system" => s += &format!("[SYSTEM_PROMPT]{body}[/SYSTEM_PROMPT]"),
            "user" => {
                if first_user {
                    first_user = false;
                    s += &format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]");
                }
                if first {
                    s += "[INST]";
                }
                s += &body;
                if last {
                    s += "[/INST]";
                }
            }
            _ => {
                s += &body;
                if last {
                    s += "</s>";
                }
            }
        }
    }
    s
}

#[cfg(test)]
mod mistral5_template_tests {
    use super::mistral5_chat_prompt;

    fn h(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    // expected strings rendered from the GGUF's Jinja template with jinja2 (bos_token "<s>", eos_token "</s>")
    #[test]
    fn matches_the_jinja_template() {
        let msgs = h(&[
            ("system", "Sei un assistente."),
            ("user", "Ciao, come va?"),
            ("assistant", "Bene, grazie!"),
            ("user", "Riassumi."),
            ("user", "In breve."),
        ]);
        assert_eq!(mistral5_chat_prompt(&msgs, "high"), include_str!("testdata/mistral5_chat_1.txt"));
        assert_eq!(mistral5_chat_prompt(&msgs[1..2], "low"), include_str!("testdata/mistral5_chat_2.txt"));
    }
}

#[cfg(test)]
mod qwen4_template_tests {
    use super::qwen4_chat_prompt;

    fn h(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    // expected strings rendered from the GGUF's Jinja template with jinja2 (add_generation_prompt=True)
    #[test]
    fn matches_the_jinja_template() {
        let msgs = h(&[
            ("system", "Sei un assistente."),
            ("user", "Ciao, come va?"),
            ("assistant", "  Bene, grazie!  "),
            ("user", "Riassumi."),
        ]);
        assert_eq!(
            qwen4_chat_prompt(&msgs, "off"),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nSei un assistente.<|im_end|>\n<|im_start|>user\nCiao, come va?<|im_end|>\n<|im_start|>assistant\n<think></think>Bene, grazie!<|im_end|>\n<|im_start|>user\nRiassumi.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            qwen4_chat_prompt(&msgs[1..2], "high"),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nCiao, come va?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }
}
