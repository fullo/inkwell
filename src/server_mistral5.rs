//! Mistral 5 Nano (GGUF arch `nemochonk`) behind the same HTTP server as Inkling and Qwen4: the GGUF chat template
//! with tools and reasoning effort, the parser of its output (`[THINK]`, `[TOOL_CALLS]name[ARGS]{json}`, control
//! tokens of its vocabulary) and the worker that owns the Nano engine (mistral5_gpu.rs).
//!
//! The state is reused across requests as for Qwen4 (server_qwen4.rs): the engine's own state when the new prompt
//! continues the tokens it holds, else the longest snapshot whose tokens the prompt starts with, in host memory or
//! in the disk cache (`n5-<hash>-<tokens>.n5snap`, signed with the model, the adapter, the KV layout and the
//! context). Snapshots are taken at the end of every prompt, before its last message and after each message marked
//! with `cache_control`.

#[cfg(not(target_os = "macos"))]
use super::q4::{Rng, sample, token_cut};
use super::*;
use anyhow::bail;
#[cfg(not(target_os = "macos"))]
use crate::mistral5;

/// The model name the clients see.
pub(super) const NAME: &str = "mistral5-nano";

/// Snapshots kept in host memory, and their bytes at most (about 31 MB of recurrent state each, plus the KV rows).
pub(super) const MAX_SNAPS: usize = 8;
const MAX_SNAP_BYTES: usize = 6 << 30;

/// The template's reasoning effort for the server's 0..1 scale: low (none, minimal, low), high (medium, high) or
/// max. The template has no setting without reasoning.
pub(super) fn effort_name(e: f32) -> &'static str {
    if e <= 0.3 {
        "low"
    } else if e <= 0.9 {
        "high"
    } else {
        "max"
    }
}

/// JSON as the template's `tojson` writes it under Jinja2: keys sorted, ", " and ": " separators, non-ASCII as
/// \uXXXX, and <, >, & and ' escaped (htmlsafe_json_dumps).
fn jinja_json(v: &Value) -> String {
    let esc = |s: &str| -> String {
        let mut o = String::from("\"");
        for ch in s.chars() {
            match ch {
                '"' => o += "\\\"",
                '\\' => o += "\\\\",
                '\n' => o += "\\n",
                '\r' => o += "\\r",
                '\t' => o += "\\t",
                '\u{8}' => o += "\\b",
                '\u{c}' => o += "\\f",
                '<' | '>' | '&' | '\'' => o += &format!("\\u{:04x}", ch as u32),
                c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                    let mut b = [0u16; 2];
                    for u in c.encode_utf16(&mut b) {
                        o += &format!("\\u{:04x}", u);
                    }
                }
                c => o.push(c),
            }
        }
        o + "\""
    };
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(jinja_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            format!("{{{}}}", keys.iter().map(|k| format!("{}: {}", esc(k), jinja_json(&o[*k]))).collect::<Vec<_>>().join(", "))
        }
        Value::String(s) => esc(s),
        x => x.to_string(),
    }
}

/// The text of a message's content as the template's `content` macro writes it: text parts joined with the
/// state's separator (a blank line after earlier text of the same turn), `[THINK]...[/THINK]` for an assistant's
/// thinking part. `text`: whether text was written before in this turn (updated).
fn content(m: &Value, role: &str, text: &mut bool) -> Result<String> {
    let mut sep = if *text { "\n\n" } else { "" };
    let mut s = String::new();
    match m.get("content") {
        None | Some(Value::Null) => {}
        Some(Value::String(c)) => {
            if !c.is_empty() {
                s += sep;
                s += c;
                *text = true;
            }
        }
        Some(Value::Array(parts)) => {
            for p in parts {
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("text");
                match ty {
                    "text" | "input_text" | "output_text" => {
                        let t = p.get("text").and_then(Value::as_str).unwrap_or("");
                        if !t.is_empty() {
                            s += sep;
                            s += t;
                            sep = "";
                            *text = true;
                        }
                    }
                    "thinking" if role == "assistant" => {
                        s += "[THINK]";
                        s += p.get("thinking").and_then(Value::as_str).unwrap_or("");
                        sep = "";
                        *text = false;
                        if p.get("closed").and_then(Value::as_bool).unwrap_or(true) {
                            s += "[/THINK]";
                        }
                    }
                    // Anthropic tool blocks are turned into tool_calls / tool messages before this
                    "tool_use" | "tool_result" | "redacted_thinking" => {}
                    t => bail!("content of type {t} is not supported for {role} (Mistral 5 Nano: text only)"),
                }
            }
        }
        Some(x) => {
            s += sep;
            s += &jinja_json(x);
            *text = true;
        }
    }
    Ok(s)
}

fn role_of(m: &Value) -> &str {
    match m.get("role").and_then(Value::as_str).unwrap_or("user") {
        "developer" => "system",
        r => r,
    }
}

/// The prompt of the Nano's chat template (GGUF tokenizer.chat_template) for OpenAI- or Ollama-shaped messages.
/// The template has no generation prompt: the model's turn starts after `[/INST]` or `[/TOOL_RESULTS]`. Marks:
/// (byte offset in the prompt, 0 for a client checkpoint, 1 for the automatic one before the last message).
pub(super) fn render(messages: &[Value], tools: Option<&Vec<Value>>, effort: f32) -> Result<(String, Vec<Mark>)> {
    let effort = effort_name(effort);
    let mut marks: Vec<Mark> = Vec::new();
    let mut s = String::from("<s>");
    let mut first_user = true;
    let mut text = false;
    let mut calls: Vec<Value> = Vec::new();
    let mut results: Vec<&Value> = Vec::new();
    // the automatic cut goes before the last turn (the run of messages of the last role), where a control token
    // starts it
    let mut last_turn = messages.len().saturating_sub(1);
    while last_turn > 0 && role_of(&messages[last_turn - 1]) == role_of(&messages[last_turn]) {
        last_turn -= 1;
    }
    for (i, m) in messages.iter().enumerate() {
        let role = role_of(m);
        let first = i == 0 || role_of(&messages[i - 1]) != role;
        let last = i + 1 == messages.len() || role_of(&messages[i + 1]) != role;
        if i == last_turn && i > 0 && role != "system" && !(role == "user" && first_user) {
            marks.push((s.len(), 1));
        }
        if first || role == "system" {
            text = false;
        }
        match role {
            "system" => s += &format!("[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]", content(m, role, &mut text)?),
            "user" => {
                if first_user {
                    first_user = false;
                    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
                        let specs: Vec<String> = tools
                            .iter()
                            .map(|t| {
                                let f = t.get("function").unwrap_or(t);
                                let spec = json!({
                                    "name": f.get("name").cloned().unwrap_or(json!("")),
                                    "description": f.get("description").filter(|d| !d.is_null() && d.as_str() != Some("")).cloned().unwrap_or(json!("")),
                                    "parameters": f.get("parameters").or(f.get("input_schema")).filter(|p| !p.is_null()).cloned().unwrap_or(json!({})),
                                });
                                jinja_json(&json!({"type": "function", "function": spec}))
                            })
                            .collect();
                        s += &format!("[AVAILABLE_TOOLS][{}][/AVAILABLE_TOOLS]", specs.join(", "));
                        if tools.iter().any(|t| t.get("cache_control").is_some_and(|c| !c.is_null())) {
                            marks.push((s.len(), 0));
                        }
                    }
                    s += &format!("[MODEL_SETTINGS]{}[/MODEL_SETTINGS]", jinja_json(&json!({"reasoning_effort": effort})));
                }
                if first {
                    s += "[INST]";
                }
                s += &content(m, role, &mut text)?;
                if last {
                    s += "[/INST]";
                }
            }
            "assistant" => {
                let r = m.get("reasoning_content").or(m.get("reasoning")).and_then(Value::as_str).unwrap_or("");
                if !r.is_empty() {
                    s += &format!("[THINK]{r}[/THINK]");
                    text = false;
                }
                s += &content(m, role, &mut text)?;
                if first {
                    calls.clear();
                }
                if let Some(c) = m.get("tool_calls").and_then(Value::as_array) {
                    calls.extend(c.iter().cloned());
                }
                if last {
                    for c in &calls {
                        let f = c.get("function").filter(|f| f.is_object()).unwrap_or(c);
                        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = match f.get("arguments").or(f.get("input")) {
                            Some(Value::String(a)) => a.clone(),
                            Some(v) if !v.is_null() => jinja_json(v),
                            _ => "{}".to_string(),
                        };
                        s += &format!("[TOOL_CALLS]{name}[ARGS]{args}");
                    }
                    if !m.get("prefix").and_then(Value::as_bool).unwrap_or(false) {
                        s += "</s>";
                    }
                }
            }
            "tool" => {
                results.push(m);
                if last {
                    let ids: Vec<&str> = calls.iter().filter_map(|c| c.get("id").and_then(Value::as_str)).filter(|x| !x.is_empty()).collect();
                    let id_of = |r: &Value| r.get("tool_call_id").and_then(Value::as_str).unwrap_or("").to_string();
                    for id in &ids {
                        for r in results.iter().filter(|r| id_of(r) == *id) {
                            s += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", content(r, "tool", &mut false)?);
                        }
                    }
                    for r in results.iter().filter(|r| id_of(r).is_empty() || !ids.contains(&id_of(r).as_str())) {
                        s += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", content(r, "tool", &mut false)?);
                    }
                    results.clear();
                    calls.clear();
                }
            }
            r => bail!("unknown message role: {r}"),
        }
        if has_cache_mark(m) {
            marks.push((s.len(), 0));
        }
    }
    Ok((s, marks))
}

/// What a generated token is to the parser.
enum Piece<'a> {
    Text(&'a [u8]),
    Think,
    EndThink,
    ToolCalls,
    Args,
}

/// Splits the Nano's output into thinking, answer and tool calls as it streams. Its markers are control tokens, so
/// the parser gets them as such and never has to find them in the text.
struct Parser {
    /// 1 thinking, 2 answer, 3 tool name, 4 tool arguments
    mode: u8,
    bytes: Vec<u8>,
    answer: String,
    /// no answer text sent yet (its leading white space is dropped)
    answer_start: bool,
    /// thinking text not sent yet (trailing white space is held back until more text comes)
    think_hold: String,
    name: String,
    args: String,
    calls: usize,
}

impl Parser {
    fn new() -> Self {
        Parser { mode: 2, bytes: Vec::new(), answer: String::new(), answer_start: true, think_hold: String::new(), name: String::new(), args: String::new(), calls: 0 }
    }

    fn send_text(&mut self, mut t: &str, tx: &Sender<Ev>) {
        if self.answer_start {
            t = t.trim_start();
            if t.is_empty() {
                return;
            }
            self.answer_start = false;
        }
        self.answer += t;
        let _ = tx.send(Ev::Text(t.to_string()));
    }

    /// The complete UTF-8 of the bytes so far.
    fn take_text(&mut self, end: bool) -> String {
        let valid = match std::str::from_utf8(&self.bytes) {
            Ok(s) => s.len(),
            Err(e) => if end { self.bytes.len() } else { e.valid_up_to() },
        };
        let s = String::from_utf8_lossy(&self.bytes[..valid]).into_owned();
        self.bytes.drain(..valid);
        s
    }

    fn text(&mut self, t: String, tx: &Sender<Ev>) {
        match self.mode {
            1 => {
                self.think_hold += &t;
                let keep = self.think_hold.trim_end().len();
                if keep > 0 {
                    let out: String = self.think_hold.drain(..keep).collect();
                    let _ = tx.send(Ev::Thinking(out));
                }
            }
            2 => self.send_text(&t, tx),
            3 => self.name += &t,
            _ => self.args += &t,
        }
    }

    /// The call gathered so far, sent.
    fn end_call(&mut self, tx: &Sender<Ev>) {
        let name = std::mem::take(&mut self.name).trim().to_string();
        let args = std::mem::take(&mut self.args);
        let a = args.trim();
        match serde_json::from_str::<Value>(if a.is_empty() { "{}" } else { a }) {
            Ok(v) if !name.is_empty() => {
                self.calls += 1;
                let v = if v.is_object() { v } else { json!({"value": v}) };
                let _ = tx.send(Ev::ToolCall { name, args: v });
            }
            _ => {
                let t = format!("[TOOL_CALLS]{name}[ARGS]{args}");
                self.send_text(&t, tx);
            }
        }
    }

    fn push(&mut self, p: Piece, tx: &Sender<Ev>) {
        match p {
            Piece::Text(b) => {
                self.bytes.extend_from_slice(b);
                let t = self.take_text(false);
                if !t.is_empty() {
                    self.text(t, tx);
                }
            }
            marker => {
                let t = self.take_text(true);
                if !t.is_empty() {
                    self.text(t, tx);
                }
                match marker {
                    Piece::Think if self.mode == 2 => self.mode = 1,
                    Piece::EndThink if self.mode == 1 => {
                        self.think_hold.clear();
                        self.mode = 2;
                    }
                    Piece::ToolCalls => {
                        if self.mode >= 3 {
                            self.end_call(tx);
                        }
                        self.mode = 3;
                    }
                    Piece::Args if self.mode == 3 => self.mode = 4,
                    // a marker out of place: as text
                    Piece::Think => self.text("[THINK]".into(), tx),
                    Piece::EndThink => self.text("[/THINK]".into(), tx),
                    Piece::Args => self.text("[ARGS]".into(), tx),
                    Piece::Text(_) => {}
                }
            }
        }
    }

    fn finish(&mut self, tx: &Sender<Ev>) {
        let t = self.take_text(true);
        if !t.is_empty() {
            self.text(t, tx);
        }
        if self.mode >= 3 {
            self.end_call(tx);
            self.mode = 2;
        }
    }
}

/// Guidance for agent harnesses, served with the profile.
pub(super) fn hints() -> Value {
    json!([
        "Put stable content first and append new turns at the end: a prompt that continues the tokens in the engine, or starts like an earlier prompt up to its end, the start of its last message or a message with cache_control, resumes from there instead of reading everything again.",
        "Snapshots of the state (up to 8, 6 GB) stay in host memory; checkpoints the client asks for, and the end and the last message of prompts of at least --kv-cache-min tokens, also go to the disk cache (--kv-cache-dir, --kv-cache-gb) and survive a restart.",
        "Model 'mistral5-nano'; with serve --lora FILE, 'mistral5-nano-uncensored' turns the adapter on for that request (the state is not reused across the switch). Most of its 44.6 GiB of experts stay in RAM and are copied to the GPU when picked: generation is bound by those copies.",
        "reasoning_effort: none/minimal/low (low), medium/high (high), max/xhigh (max); the template has no setting without reasoning. Tool calls use the template's [TOOL_CALLS]name[ARGS]{json} format and come back as OpenAI/Anthropic/Ollama tool calls."
    ])
}

/// What `serve` needs to run the Nano.
pub struct N5Models {
    pub files: &'static crate::qwen4::Files,
    /// the PEFT adapter (mistral5_lora.rs), on for a model name with "uncensored"
    pub lora: Option<std::path::PathBuf>,
    pub ctx: usize,
    pub disk: Option<DiskConf>,
}

#[cfg(not(target_os = "macos"))]
struct N5 {
    eng: mistral5::gpu::Engine<'static>,
    /// host snapshots, the most recently used last
    snaps: Vec<crate::qwen4::gpu::Snap>,
    disk: Option<Disk>,
    /// the model part of the disk signature (name, file bytes, adapter, KV layout, context)
    sig_base: String,
    lora_on: bool,
    has_lora: bool,
}

#[cfg(not(target_os = "macos"))]
/// The disk cache of snapshots: files `n5-<hash>-<tokens>.n5snap` in the --kv-cache-dir folder.
struct Disk {
    conf: DiskConf,
    /// the files with this engine's signature: path and tokens
    files: Vec<(std::path::PathBuf, Vec<u32>)>,
}

#[cfg(not(target_os = "macos"))]
const EXT: &str = "n5snap";

#[cfg(not(target_os = "macos"))]
impl N5 {
    fn sig(&self) -> String {
        format!("{}:lora-{}", self.sig_base, if self.lora_on { "on" } else { "off" })
    }

    fn scan(&mut self) {
        let sig = self.sig();
        let Some(d) = self.disk.as_mut() else { return };
        d.files.clear();
        let Ok(rd) = std::fs::read_dir(&d.conf.dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some(EXT) {
                continue;
            }
            let head = std::fs::File::open(&p).map(std::io::BufReader::new).map_err(anyhow::Error::from).and_then(|mut f| crate::qwen4::gpu::Snap::read_head(&mut f));
            if let Ok((s, toks)) = head {
                if s == sig {
                    d.files.push((p, toks));
                }
            }
        }
    }

    fn keep(&mut self, s: crate::qwen4::gpu::Snap) {
        self.snaps.retain(|x| x.tokens() != s.tokens());
        self.snaps.push(s);
        while self.snaps.len() > MAX_SNAPS || (self.snaps.len() > 1 && self.snaps.iter().map(|x| x.bytes()).sum::<usize>() > MAX_SNAP_BYTES) {
            self.snaps.remove(0);
        }
    }

    /// Write the snapshots at these positions of `toks` to the disk cache (not those already there), then keep the
    /// folder within its budget (oldest files out first).
    fn save(&mut self, toks: &[u32], at: &[usize]) {
        let sig = self.sig();
        let Some(d) = self.disk.as_mut() else { return };
        for &p in at {
            if d.files.iter().any(|f| f.1[..] == toks[..p]) {
                continue;
            }
            let Some(s) = self.snaps.iter().find(|s| s.tokens() == &toks[..p]) else { continue };
            let t = Instant::now();
            let mut h: u64 = 0xcbf29ce484222325;
            for &x in &toks[..p] {
                h = (h ^ x as u64).wrapping_mul(0x100000001b3);
            }
            let path = d.conf.dir.join(format!("n5-{h:016x}-{p}.{EXT}"));
            let tmp = path.with_extension("tmp");
            let r = (|| -> Result<()> {
                let mut w = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
                s.write_to(&mut w, &sig)?;
                std::io::Write::flush(&mut w)?;
                drop(w);
                std::fs::rename(&tmp, &path)?;
                Ok(())
            })();
            match r {
                Ok(()) => {
                    eprintln!("disk cache: {} tokens saved in {:.2}s ({:.0} MB)", p, t.elapsed().as_secs_f64(), s.bytes() as f64 / 1e6);
                    d.files.push((path, toks[..p].to_vec()));
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    eprintln!("disk cache: not saved: {e:#}");
                }
            }
        }
        let mut all: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = std::fs::read_dir(&d.conf.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(EXT))
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                Some((m.modified().ok()?, m.len(), e.path()))
            })
            .collect();
        all.sort();
        let mut total: u64 = all.iter().map(|x| x.1).sum();
        for (_, n, p) in all {
            if total <= d.conf.max_bytes {
                break;
            }
            if std::fs::remove_file(&p).is_ok() {
                total -= n;
                d.files.retain(|f| f.0 != p);
                eprintln!("disk cache: {} removed (budget)", p.display());
            }
        }
    }

    /// Read `toks` from the engine's position on: in chunks when the engine has them, else one token at a time.
    /// Returns the logits of the last token.
    fn read(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        let chunk = self.eng.chunk_len();
        let mut last = Vec::new();
        if chunk > 0 {
            for piece in toks.chunks(chunk) {
                last = self.eng.forward_chunk(piece, false)?;
            }
        } else {
            for &t in toks {
                last = self.eng.forward(t)?;
            }
        }
        Ok(last)
    }
}

#[cfg(not(target_os = "macos"))]
/// Runs one request; returns the prompt's tokens and the positions of its snapshots to save to disk.
fn n5_job(q: &mut N5, tok: &Tokenizer, job: &Job, marks: &Markers, status: &Arc<Mutex<Value>>) -> Result<(Vec<u32>, Vec<usize>)> {
    let toks = tok.encode(&job.prompt);
    let max_ctx = q.eng.max_ctx();
    if toks.is_empty() {
        bail!("empty prompt");
    }
    if toks.len() + 1 >= max_ctx {
        bail!("the prompt has {} tokens, the context {max_ctx}", toks.len());
    }
    let want = crate::lora::wanted_by_name(&job.model);
    if want && !q.has_lora {
        bail!("no LoRA loaded (serve --lora FILE): use the model name '{NAME}'");
    }
    let queue_s = job.queued.elapsed().as_secs_f64();
    let t0 = Instant::now();
    // the LoRA: a state computed with the other setting is not reused
    if want != q.lora_on {
        q.eng.set_lora(want)?;
        q.lora_on = want;
        q.snaps.clear();
        q.eng.reset()?;
        q.scan();
        eprintln!("LoRA {}", if want { "on" } else { "off" });
    }
    // where to resume: the live state, or the latest snapshot the prompt starts with
    let held = q.eng.tokens().to_vec();
    let live = held.len() < toks.len() && toks[..held.len()] == held[..];
    let mut start = if live { held.len() } else { 0 };
    let mut pick = None;
    for (i, s) in q.snaps.iter().enumerate() {
        let p = s.pos;
        let rows_ok = s.has_kv() || (held.len() >= p && held[..p] == toks[..p]);
        if p > start && p < toks.len() && s.tokens() == &toks[..p] && rows_ok {
            start = p;
            pick = Some(i);
        }
    }
    let mut from_disk = None;
    if let Some(d) = &q.disk {
        for (path, ft) in &d.files {
            let p = ft.len();
            if p > start && p < toks.len() && ft[..] == toks[..p] {
                start = p;
                from_disk = Some(path.clone());
            }
        }
    }
    let mut restored = false;
    if let Some(path) = from_disk {
        let t = Instant::now();
        let sig = q.sig();
        let r = std::fs::File::open(&path).map(std::io::BufReader::new).map_err(anyhow::Error::from).and_then(|mut f| crate::qwen4::gpu::Snap::read_from(&mut f, &sig));
        match r.and_then(|s| q.eng.restore(&s).map(|_| s)) {
            Ok(s) => {
                eprintln!("disk cache: {} tokens restored in {:.2}s", s.pos, t.elapsed().as_secs_f64());
                restored = true;
                q.keep(s);
            }
            Err(e) => {
                eprintln!("disk cache: {} not usable: {e:#}", path.display());
                if let Some(d) = q.disk.as_mut() {
                    d.files.retain(|f| f.0 != path);
                }
                start = if live { held.len() } else { 0 };
                pick = q
                    .snaps
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| {
                        let p = s.pos;
                        p > start && p < toks.len() && s.tokens() == &toks[..p] && (s.has_kv() || (held.len() >= p && held[..p] == toks[..p]))
                    })
                    .max_by_key(|(_, s)| s.pos)
                    .map(|(i, _)| i);
                if let Some(i) = pick {
                    start = q.snaps[i].pos;
                }
            }
        }
    }
    if !restored {
        if let Some(i) = pick {
            let s = q.snaps.remove(i);
            q.eng.restore(&s)?;
            q.snaps.push(s);
        } else if !live {
            q.eng.reset()?;
        }
    }
    // cuts: client checkpoints, the automatic one before the last message, the end of the prompt
    let mut cuts: Vec<usize> = job.marks.iter().filter_map(|&(off, _)| token_cut(tok, &job.prompt, off, &toks)).filter(|&p| p > start).collect();
    cuts.push(toks.len());
    cuts.sort_unstable();
    cuts.dedup();
    let mut logits = Vec::new();
    let mut at = start;
    for &c in &cuts {
        logits = q.read(&toks[at..c])?;
        at = c;
        if !q.snaps.iter().any(|s| s.tokens() == &toks[..c]) {
            let s = q.eng.snapshot(true)?;
            q.keep(s);
        }
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    status.lock().unwrap()["cached_tokens"] = json!(q.eng.pos);
    let checkpoints: Vec<usize> = job
        .marks
        .iter()
        .filter(|m| m.1 == 0)
        .filter_map(|&(off, _)| token_cut(tok, &job.prompt, off, &toks))
        .filter(|&p| q.snaps.iter().any(|s| s.tokens() == &toks[..p]))
        .collect();
    let mut to_save = checkpoints.clone();
    if q.disk.as_ref().is_some_and(|d| toks.len() >= d.conf.min_tokens) {
        to_save.extend(cuts.iter().copied());
    }
    // generation
    let t1 = Instant::now();
    let mut parser = Parser::new();
    let mut rng = Rng(job.seed | 1);
    let room = max_ctx - toks.len() - 1;
    let mut guard = job.loop_guard.map(|c| (LoopGuard::new(c), LoopGuard::new(c.for_answer())));
    let mut loop_stop: Option<LoopStop> = None;
    let mut out: Vec<u32> = Vec::new();
    let mut reason = "length";
    let (_, route0) = q.eng.expert_stats();
    let ([picks0, misses0, _], _) = q.eng.expert_stats();
    while out.len() < job.max_tokens.min(room) {
        if job.cancel.load(Ordering::Relaxed) {
            reason = "cancelled";
            break;
        }
        let next = sample(&logits, job.temp, job.top_p, &mut rng);
        out.push(next);
        let n = out.len();
        // fed too when it ends the turn, so that the next turn continues from the state
        logits = q.eng.forward(next)?;
        if next == tok.eos {
            reason = "stop";
            break;
        }
        let before = parser.answer.len();
        let piece = if next == marks.think {
            Piece::Think
        } else if next == marks.end_think {
            Piece::EndThink
        } else if next == marks.tool_calls {
            Piece::ToolCalls
        } else if next == marks.args {
            Piece::Args
        } else if tok.is_special(next) {
            Piece::Text(&[])
        } else {
            let b = tok.token_bytes(next);
            parser.push(Piece::Text(&b), &job.tx);
            Piece::Text(&[])
        };
        parser.push(piece, &job.tx);
        if let Some((think, answer)) = &mut guard {
            let (fired, part) = match parser.mode {
                1 => {
                    answer.gap();
                    (think.push(next, n), "thinking")
                }
                2 => {
                    think.gap();
                    (answer.push(next, n), "answer")
                }
                _ => {
                    think.gap();
                    answer.gap();
                    (None, "")
                }
            };
            if let Some(first) = fired {
                reason = "loop";
                let (fragment, last_coherent) = loop_texts(&out, first, job.loop_guard.unwrap_or_default().ngram, |t| tok.is_special(t), |t| tok.token_bytes(t));
                let repeats = if part == "thinking" { think.max_repeats() } else { answer.max_repeats() };
                loop_stop = Some(LoopStop { part, fragment, started_at: first, last_coherent, repeats });
                eprintln!("loop guard: the {part} repeats itself, generation stopped after {n} tokens");
                break;
            }
        }
        if !job.stop.is_empty() && parser.answer.len() > before && job.stop.iter().any(|s| !s.is_empty() && parser.answer.ends_with(s.as_str())) {
            reason = "stop";
            break;
        }
    }
    parser.finish(&job.tx);
    let ([picks1, misses1, _], route1) = q.eng.expert_stats();
    eprintln!(
        "expert cache: {} experts copied in {} tokens ({:.2}% of the picks, {:.2}s of host copying)",
        misses1 - misses0,
        out.len(),
        100.0 * (misses1 - misses0) as f64 / (picks1 - picks0).max(1) as f64,
        route1 - route0
    );
    if parser.calls > 0 && reason == "stop" {
        reason = "tool_calls";
    }
    let decode_s = t1.elapsed().as_secs_f64();
    eprintln!(
        "mistral5: {} prompt tokens ({start} reused) in {prefill_s:.2}s, {} generated in {decode_s:.2}s ({:.1} tok/s), {reason}",
        toks.len(),
        out.len(),
        out.len() as f64 / decode_s.max(1e-9)
    );
    status.lock().unwrap()["cached_tokens"] = json!(q.eng.pos);
    let seen = guard.as_ref().map_or((None, None), |(t, a)| (Some(t.max_repeats()), Some(a.max_repeats())));
    let loop_info = loop_info(job, "mistral5", loop_stop.as_ref(), seen, [toks.len(), start, out.len(), max_ctx]);
    let _ = job.tx.send(Ev::Done {
        reason,
        prompt_tokens: toks.len(),
        gen_tokens: out.len(),
        prefill_s,
        decode_s,
        cached: start,
        checkpoints,
        queue_s,
        loop_info,
    });
    Ok((toks, to_save))
}

#[cfg(not(target_os = "macos"))]
/// The control tokens of the template the parser reacts to.
struct Markers {
    think: u32,
    end_think: u32,
    tool_calls: u32,
    args: u32,
}

#[cfg(not(target_os = "macos"))]
pub(super) fn worker(models: N5Models, rx: Receiver<Job>, ready: Sender<Result<(), String>>, status: Arc<Mutex<Value>>) {
    let load = || -> Result<(N5, Tokenizer)> {
        let t = Instant::now();
        let tok = Tokenizer::load(models.files.meta())?;
        let mut m = mistral5::Model::load(models.files)?;
        let lora_id = match &models.lora {
            Some(p) => {
                m.set_lora(p)?;
                m.lora.as_ref().map_or("none".to_string(), |l| l.id.clone())
            }
            None => "none".to_string(),
        };
        let has_lora = models.lora.is_some();
        let m: &'static mistral5::Model = Box::leak(Box::new(m));
        let eng = mistral5::gpu::Engine::new(m, models.ctx)?;
        eng.set_lora(false)?;
        eprintln!("mistral5 ready in {:.1}s (context {})", t.elapsed().as_secs_f64(), models.ctx);
        let g = models.files.meta();
        let sig = format!(
            "mistral5:{}:{}:adapter-{lora_id}:kv-{}:ctx-{}",
            g.kv.get("general.name").and_then(|v| v.as_str()).unwrap_or("?"),
            models.files.bytes(),
            std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into()),
            models.ctx
        );
        let disk = models.disk.clone().map(|conf| {
            let _ = std::fs::create_dir_all(&conf.dir);
            Disk { conf, files: Vec::new() }
        });
        let mut q = N5 { eng, snaps: Vec::new(), disk, sig_base: sig, lora_on: false, has_lora };
        q.scan();
        if let Some(d) = &q.disk {
            eprintln!("disk cache: {} ({} usable snapshots)", d.conf.dir.display(), d.files.len());
        }
        Ok((q, tok))
    };
    let (mut q, tok) = match load() {
        Ok(x) => x,
        Err(e) => {
            let _ = ready.send(Err(format!("{e:#}")));
            return;
        }
    };
    let id = |s: &str| tok.token_id(s).unwrap_or(u32::MAX);
    let marks = Markers { think: id("[THINK]"), end_think: id("[/THINK]"), tool_calls: id("[TOOL_CALLS]"), args: id("[ARGS]") };
    {
        let mut st = status.lock().unwrap();
        st["current_mode"] = json!("mistral5");
        st["engine"] = json!({"mode": "mistral5", "context": models.ctx, "vram_used_gib": crate::vram::gib(q.eng.vram_bytes), "all_in_vram": false});
    }
    let _ = ready.send(Ok(()));
    for job in rx {
        if job.suspend_only {
            let _ = job.tx.send(Ev::Text("mistral5: the state is kept in memory only".to_string()));
            continue;
        }
        status.lock().unwrap()["activity"] = json!("generating");
        match n5_job(&mut q, &tok, &job, &marks, &status) {
            Ok((toks, at)) => {
                drop(job);
                if !at.is_empty() {
                    status.lock().unwrap()["activity"] = json!("saving to the disk cache");
                    q.save(&toks, &at);
                }
            }
            Err(e) => {
                q.snaps.clear();
                let _ = q.eng.reset();
                let _ = job.tx.send(Ev::Error(format!("{e:#}")));
            }
        }
        status.lock().unwrap()["activity"] = Value::Null;
    }
}

/// The Nano engine is CUDA-only: on macOS `serve` with a Nano file says so and stops.
#[cfg(target_os = "macos")]
pub(super) fn worker(_models: N5Models, _rx: Receiver<Job>, ready: Sender<Result<(), String>>, _status: Arc<Mutex<Value>>) {
    let _ = ready.send(Err("Mistral 5 Nano runs on the CUDA engine only (no Metal engine yet)".to_string()));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evs(p: &mut Parser, pieces: Vec<Piece>) -> (String, String, Vec<(String, Value)>) {
        let (tx, rx) = channel();
        for x in pieces {
            p.push(x, &tx);
        }
        p.finish(&tx);
        drop(tx);
        let (mut think, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        for e in rx.iter() {
            match e {
                Ev::Thinking(t) => think += &t,
                Ev::Text(t) => text += &t,
                Ev::ToolCall { name, args } => calls.push((name, args)),
                _ => {}
            }
        }
        (think, text, calls)
    }

    #[test]
    fn parses_thinking_answer_and_tool_calls() {
        let mut p = Parser::new();
        let (think, text, calls) = evs(
            &mut p,
            vec![
                Piece::Think,
                Piece::Text(b"Penso "),
                Piece::Text(b"un po'.\n"),
                Piece::EndThink,
                Piece::Text(b"\nEcco:"),
                Piece::ToolCalls,
                Piece::Text(b"get_"),
                Piece::Text(b"weather"),
                Piece::Args,
                Piece::Text(b"{\"city\": \"Ro"),
                Piece::Text(b"ma\", \"days\": 2}"),
                Piece::ToolCalls,
                Piece::Text(b"now"),
                Piece::Args,
                Piece::Text(b"{}"),
            ],
        );
        assert_eq!(think, "Penso un po'.");
        assert_eq!(text, "Ecco:");
        assert_eq!(calls, vec![("get_weather".to_string(), json!({"city": "Roma", "days": 2})), ("now".to_string(), json!({}))]);
    }

    #[test]
    fn renders_the_text_like_the_old_prompt_builder() {
        let msgs = vec![
            json!({"role": "system", "content": "Sei un assistente."}),
            json!({"role": "user", "content": "Ciao, come va?"}),
            json!({"role": "assistant", "content": "Bene, grazie!"}),
            json!({"role": "user", "content": "Riassumi."}),
            json!({"role": "user", "content": "In breve."}),
        ];
        let (s, marks) = render(&msgs, None, 0.9).unwrap();
        assert_eq!(s, include_str!("testdata/mistral5_chat_1.txt"));
        assert_eq!(marks.len(), 1);
        assert!(s[marks[0].0..].starts_with("[INST]Riassumi."));
        let (s, _) = render(&msgs[1..2], None, 0.2).unwrap();
        assert_eq!(s, include_str!("testdata/mistral5_chat_2.txt"));
    }

    // rendered from the GGUF's Jinja template with jinja2 3.1.6 (bos_token "<s>", eos_token "</s>")
    #[test]
    fn renders_tools_and_tool_calls_like_the_jinja_template() {
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "description": "Meteo di una città <oggi>",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})];
        let msgs = vec![
            json!({"role": "user", "content": "Meteo a Roma?"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "Serve lo strumento.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Roma\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "sole, 20 gradi"}),
        ];
        let (s, _) = render(&msgs, Some(&tools), 0.99).unwrap();
        assert_eq!(s, include_str!("testdata/mistral5_chat_3.txt"));
    }
}
