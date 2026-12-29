//! HTTP server with OpenAI-compatible (/v1/...) and Ollama-compatible (/api/...) endpoints, plus a web GUI.
//!
//! One worker thread owns the GPU engine and serves the requests in order; each HTTP request runs on its own
//! thread and streams the worker's events to the client. The KV cache and the recurrent state are reused across
//! requests that share a token prefix (the usual case for chat clients and agent harnesses, which resend the
//! whole conversation every turn).

use crate::gguf::Gguf;
use crate::gpu::{self, Engine};
use crate::loopguard::{LoopConfig, LoopGuard};
use crate::tokenizer::Tokenizer;
use anyhow::{Result, anyhow};
use serde_json::{Map, Value, json};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MODEL_NAME: &str = "inkling-2-mini";

#[path = "server_qwen4.rs"]
mod q4;
pub use q4::Q4Models;
#[path = "server_mistral5.rs"]
mod n5;
pub use n5::N5Models;

/// The model family the server runs: its chat template, its names and its worker.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Family {
    Inkling,
    Qwen4,
    Nano,
}
const GUI_HTML: &str = include_str!("gui.html");
const CONSOLE_HTML: &str = include_str!("console.html");

// ------------------------------------------------------------------------------------------------
// prompt rendering (the model's chat template, with tools)
// ------------------------------------------------------------------------------------------------

fn effort_value(v: Option<&Value>, default: f32) -> f32 {
    match v {
        Some(Value::String(s)) => match s.trim() {
            "none" => 0.0,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            other => other.parse().unwrap_or(default),
        },
        Some(Value::Number(n)) => n.as_f64().map(|x| x as f32).unwrap_or(default),
        _ => default,
    }
    .clamp(0.0, 0.99)
}

fn content_parts(c: &Value) -> Vec<String> {
    match c {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a
            .iter()
            .filter_map(|p| match p {
                Value::String(s) => Some(s.clone()),
                Value::Object(o) => {
                    let ty = o.get("type").and_then(Value::as_str).unwrap_or("text");
                    if ty == "text" || ty == "input_text" {
                        Some(
                            o.get("text")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                        )
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .collect(),
        _ => vec![],
    }
}

fn sorted(v: &Value) -> Value {
    // serde_json's Map is ordered by key (BTreeMap): rebuilding the value sorts every object
    match v {
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), sorted(x))).collect()),
        Value::Array(a) => Value::Array(a.iter().map(sorted).collect()),
        x => x.clone(),
    }
}

/// Render messages (OpenAI or Ollama shape) and tools into the model's prompt.
pub fn render(messages: &[Value], tools: Option<&Vec<Value>>, effort: f32) -> Result<String> {
    Ok(render_marked(messages, tools, effort)?.0)
}

/// A message (or one of its content parts) carrying `cache_control`: the client asks for a checkpoint after it.
fn has_cache_mark(v: &Value) -> bool {
    v.get("cache_control").is_some_and(|c| !c.is_null())
        || v.get("content").and_then(Value::as_array).is_some_and(|a| a.iter().any(|p| p.get("cache_control").is_some_and(|c| !c.is_null())))
}

/// Checkpoint request: after the `k`-th `<|end_message|>` of the prompt, plus `extra` tokens (1 after an assistant
/// message, for its `<|content_model_end_sampling|>`).
pub type Mark = (usize, usize);

/// `render`, plus the checkpoints the client asked for with `cache_control` on messages, content parts or tools.
pub fn render_marked(messages: &[Value], tools: Option<&Vec<Value>>, effort: f32) -> Result<(String, Vec<Mark>)> {
    let mut marks: Vec<Mark> = Vec::new();
    let ends = |s: &str| s.matches("<|end_message|>").count();
    let mut s = String::new();
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| {
                let f = t.get("function").unwrap_or(t);
                json!({
                    "description": f.get("description").and_then(Value::as_str).unwrap_or(""),
                    "name": f.get("name").cloned().unwrap_or(Value::Null),
                    "parameters": sorted(f.get("parameters").unwrap_or(&json!({}))),
                    "type": t.get("type").and_then(Value::as_str).unwrap_or("function"),
                })
            })
            .collect();
        s += "<|message_system|>tool_declare<|content_xml|>";
        s += &serde_json::to_string(&specs)?;
        s += "<|end_message|>";
        if tools.iter().any(|t| t.get("cache_control").is_some_and(|c| !c.is_null())) {
            marks.push((ends(&s), 0));
        }
    }
    let effort_str = if effort == 0.0 {
        "0".to_string()
    } else {
        format!("{}", (effort * 100.0).round() / 100.0)
    };
    let effort_msg = format!(
        "<|message_system|><|content_text|>Thinking effort level: {effort_str}<|end_message|>"
    );
    let mut emitted = false;
    for (mi, m) in messages.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let rt = match role {
            "system" | "developer" => "<|message_system|>",
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            r => return Err(anyhow!("unknown message role: {r}")),
        };
        if !emitted && rt != "<|message_system|>" {
            s += &effort_msg;
            emitted = true;
        }
        let mut header = rt.to_string();
        if role == "tool" {
            if let Some(n) = m
                .get("name")
                .or(m.get("tool_name"))
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
            {
                header += n;
            } else if let Some(id) = m.get("tool_call_id").and_then(Value::as_str) {
                'find: for prev in &messages[..mi] {
                    for tc in prev
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        if tc.get("id").and_then(Value::as_str) == Some(id) {
                            if let Some(n) = tc.pointer("/function/name").and_then(Value::as_str) {
                                header += n;
                                break 'find;
                            }
                        }
                    }
                }
            }
        } else if role == "assistant" {
            if let Some(n) = m
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
            {
                header += n;
            }
        }
        let tool_calls = m
            .get("tool_calls")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty());
        let reasoning = m
            .get("reasoning_content")
            .or(m.get("reasoning"))
            .or(m.get("thinking"))
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty());
        if role == "assistant" {
            if let Some(r) = reasoning {
                s += &format!("{header}<|content_thinking|>{r}<|end_message|>");
            }
        }
        let content = m.get("content").unwrap_or(&Value::Null);
        let parts = content_parts(content);
        let has_text = parts.iter().any(|p| !p.is_empty());
        if has_text || !(role == "assistant" && (tool_calls.is_some() || reasoning.is_some())) {
            if parts.is_empty() {
                s += &format!("{header}<|content_text|><|end_message|>");
            }
            for p in parts {
                s += &format!("{header}<|content_text|>{p}<|end_message|>");
            }
        }
        if role == "assistant" {
            for tc in tool_calls.into_iter().flatten() {
                let f = tc.get("function").unwrap_or(tc);
                let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                let args = match f.get("arguments") {
                    Some(Value::String(a)) => serde_json::from_str(a).unwrap_or(json!({})),
                    Some(v) if v.is_object() => v.clone(),
                    _ => json!({}),
                };
                let call = json!({"name": name, "args": sorted(&args)});
                s += &format!(
                    "<|message_model|>{name}<|content_invoke_tool_json|>{}<|end_message|>",
                    serde_json::to_string(&call)?
                );
            }
            s += "<|content_model_end_sampling|>";
        }
        if has_cache_mark(m) {
            marks.push((ends(&s), usize::from(role == "assistant")));
        }
    }
    if !emitted {
        s += &effort_msg;
    }
    Ok((s, marks))
}

// ------------------------------------------------------------------------------------------------
// worker: owns the engine
// ------------------------------------------------------------------------------------------------

#[derive(Debug)]
pub enum Ev {
    Thinking(String),
    Text(String),
    ToolCall {
        name: String,
        args: Value,
    },
    Done {
        reason: &'static str,
        prompt_tokens: usize,
        gen_tokens: usize,
        prefill_s: f64,
        decode_s: f64,
        cached: usize,
        /// positions (tokens) of the checkpoints the client asked for that can be restored
        checkpoints: Vec<usize>,
        /// seconds the request waited before its prefill started (queue, saving another session, weights switch)
        queue_s: f64,
        /// `inkwell_loop` of the response (see loop_info)
        loop_info: Value,
    },
    Error(String),
}

pub struct Job {
    prompt: String,
    model: String,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    /// reasoning effort written in the prompt (None: a raw prompt)
    effort: Option<f32>,
    seed: u64,
    stop: Vec<String>,
    marks: Vec<Mark>,
    loop_guard: Option<LoopConfig>,
    /// the logical session (project) named by the client with the X-Inkwell-Session header
    session: Option<String>,
    /// not a request: save the named session now if it is the one in VRAM (POST /v1/inkwell/sessions/{name}/suspend)
    suspend_only: bool,
    queued: Instant,
    tx: Sender<Ev>,
    cancel: Arc<AtomicBool>,
}

struct Session {
    cached: Vec<u32>,
    // snapshots of the recurrent state: (position, valid)
    snap_at: [usize; 2],
    disk: Option<DiskCache>,
    /// checkpoints the clients asked for, kept in host memory: restorable while the KV rows before them hold
    /// the same tokens (a side request that diverges later does not touch them)
    mem: Vec<MemCkpt>,
}

/// Restorable state at a position asked for by a client (`cache_control`), or kept automatically before the
/// last message of a prompt.
struct MemCkpt {
    prefix: Vec<u32>,
    data: Vec<u8>,
    client: bool,
}

/// At most this many client checkpoints per request and in host memory, plus MAX_AUTO_CKPTS automatic ones
/// (about 0.4 GB each: the sliding-window rings, the 8-bit ring of the mixed KV and the convolution states).
/// The two kinds are evicted separately, least recently used first, so automatic states never push out a
/// state the client asked for.
const MAX_MARKS: usize = 4;
const MAX_MEM_CKPTS: usize = 4;
const MAX_AUTO_CKPTS: usize = 2;
/// New tokens of a named session's request that are saved to disk right after it (see run_job).
const NAMED_SAVE_MIN: usize = 16384;

impl Session {
    /// Keep a state (most recently used last); a client mark upgrades an automatic state at the same position.
    fn keep(&mut self, prefix: Vec<u32>, data: Vec<u8>, client: bool) {
        let mut client = client;
        if let Some(i) = self.mem.iter().position(|m| m.prefix == prefix) {
            client |= self.mem.remove(i).client;
        }
        self.mem.push(MemCkpt { prefix, data, client });
        for (kind, max) in [(true, MAX_MEM_CKPTS), (false, MAX_AUTO_CKPTS)] {
            while self.mem.iter().filter(|m| m.client == kind).count() > max {
                let i = self.mem.iter().position(|m| m.client == kind).unwrap();
                self.mem.remove(i);
            }
        }
    }

    /// Mark the state at `p` as recently used (and as a client one when a client names it).
    fn touch(&mut self, toks: &[u32], p: usize, client: bool) {
        if let Some(i) = self.mem.iter().position(|m| m.prefix.len() == p && toks[..p] == m.prefix[..]) {
            let mut m = self.mem.remove(i);
            m.client |= client;
            self.mem.push(m);
        }
    }
}

/// KV cache on disk (see gpu::kvdisk): long prompts are saved, and a later prompt with the same beginning
/// reloads them instead of prefilling again.
pub struct DiskCache {
    pub dir: std::path::PathBuf,
    pub max_bytes: u64,
    pub min_tokens: usize,
    /// named sessions whose files the eviction keeps before the others (--sessions-keep)
    pub keep: usize,
    pub sig: String,
    entries: Vec<gpu::kvdisk::Entry>,
    /// which files belong to which named session (sessions.json), shared with the HTTP side
    index: Arc<Mutex<crate::sessions::Index>>,
}

/// Disk cache settings from the command line.
#[derive(Clone)]
pub struct DiskConf {
    pub dir: std::path::PathBuf,
    pub max_bytes: u64,
    pub min_tokens: usize,
    pub keep: usize,
}

fn file_name(p: &std::path::Path) -> String {
    p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default()
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Splits the model's output into thinking, answer text and tool calls as it streams.
struct OutParser<'a> {
    tok: &'a Tokenizer,
    mode: u8, // 0 none/header, 1 thinking, 2 text, 3 tool json
    header: Vec<u8>,
    pending: Vec<u8>,
    tool_json: Vec<u8>,
    answer: String,
    /// the first tool call whose JSON could not be read: the request ends with this error
    invalid: Option<String>,
}

/// The members of a JSON object in the order written, duplicates kept (a plain `Value` keeps only the last one).
struct Members(Vec<(String, Value)>);

impl<'de> serde::Deserialize<'de> for Members {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Members;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut m: A) -> Result<Members, A::Error> {
                let mut v = Vec::new();
                while let Some(kv) = m.next_entry::<String, Value>()? {
                    v.push(kv);
                }
                Ok(Members(v))
            }
        }
        d.deserialize_map(V)
    }
}

/// Reads one tool call written by the model: `{"name": ..., "args": {...}}` (or `"arguments"`; an arguments value
/// that is a string holding a JSON object is accepted too). The name falls back to the message header.
///
/// Wrong shapes that Inkling-2-Mini writes are repaired (seen on 8/12: 12 and 2 of 14 unreadable calls; on 9/12 also
/// both together, with the object closed too early and the name after it):
///  - a parameter written next to "args" instead of inside it, with the brace that should close "args" left at the
///    end: `{"name":"bash","args":{"command":"ls"},"timeout":120}}`. The extra closing braces are dropped and the
///    parameter goes into the arguments (an argument of the same name already there wins);
///  - the arguments written under "name", and the name after them: `{"name":{"command":"ls"},"name":"bash"}`.
/// The third value is a short note when a repair was made. Anything else is an error whose message includes the
/// raw text, so that the client and the model can see it.
fn parse_tool_json(header: &str, raw: &[u8]) -> Result<(String, Value, Option<String>), String> {
    let text = String::from_utf8_lossy(raw);
    let shown = || {
        // the start and the end: a mistake is often in the last characters
        const HEAD: usize = 2000;
        const TAIL: usize = 1500;
        if text.len() > HEAD + TAIL + 100 {
            let mut a = HEAD;
            while !text.is_char_boundary(a) {
                a -= 1;
            }
            let mut b = text.len() - TAIL;
            while !text.is_char_boundary(b) {
                b += 1;
            }
            format!("{} [... {} bytes left out ...] {}", &text[..a], b - a, &text[b..])
        } else {
            text.to_string()
        }
    };
    let mut t = text.trim().to_string();
    let mut repairs: Vec<&str> = Vec::new();
    // a third shape (seen on 9/12): the object closed too early and more members after it,
    // `{"name":"bash","args":{...},"timeout":30},"name":"bash"}`: drop that early brace
    {
        let mut first = serde_json::Deserializer::from_str(&t).into_iter::<Members>();
        if let Some(Ok(_)) = first.next() {
            let end = first.byte_offset();
            if t[end..].trim_start().starts_with(',') && t[..end].ends_with('}') {
                t = format!("{}{}", &t[..end - 1], &t[end..]);
                repairs.push("object closed too early, the members after it read too");
            }
        }
    }
    let t = t.as_str();
    let mut stream = serde_json::Deserializer::from_str(t).into_iter::<Members>();
    let members = match stream.next() {
        Some(Ok(m)) => m.0,
        Some(Err(e)) => return Err(format!("tool call JSON is not valid ({e}); raw text of the tool call: {}", shown())),
        None => return Err(format!("tool call is empty; raw text of the tool call: {}", shown())),
    };
    let rest = &t[stream.byte_offset()..];
    if !rest.is_empty() {
        if rest.chars().all(|c| c == '}' || c.is_whitespace()) {
            repairs.push("extra closing brace dropped");
        } else {
            let e = serde_json::from_str::<Value>(t).err().map(|e| e.to_string()).unwrap_or_default();
            return Err(format!("tool call JSON is not valid ({e}); raw text of the tool call: {}", shown()));
        }
    }
    let name = members
        .iter()
        .find_map(|(k, v)| (k == "name").then(|| v.as_str()).flatten())
        .map(str::to_string)
        .unwrap_or_else(|| header.trim().to_string());
    if name.is_empty() {
        return Err(format!("tool call without a tool name; raw text of the tool call: {}", shown()));
    }
    let mut args = match members.iter().find(|(k, _)| k == "args" || k == "arguments").map(|(_, v)| v) {
        Some(a @ Value::Object(_)) => a.clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(a @ Value::Object(_)) => a,
            _ => return Err(format!("tool call arguments are a string that is not a JSON object; raw text of the tool call: {}", shown())),
        },
        Some(_) => return Err(format!("tool call arguments are not a JSON object; raw text of the tool call: {}", shown())),
        None => match members.iter().find(|(k, v)| k == "name" && v.is_object()) {
            Some((_, a)) => {
                repairs.push("arguments read from under \"name\"");
                a.clone()
            }
            None => return Err(format!("tool call without \"args\" or \"arguments\"; raw text of the tool call: {}", shown())),
        },
    };
    let obj = args.as_object_mut().expect("arguments are an object");
    for (k, v) in &members {
        if matches!(k.as_str(), "name" | "args" | "arguments" | "id" | "type") || obj.contains_key(k) {
            continue;
        }
        obj.insert(k.clone(), v.clone());
        repairs.push("parameter next to the arguments moved inside them");
    }
    repairs.dedup();
    let note = (!repairs.is_empty()).then(|| repairs.join(", "));
    Ok((name, args, note))
}

impl<'a> OutParser<'a> {
    fn push(&mut self, id: u32, tx: &Sender<Ev>) {
        if self.tok.is_special(id) {
            self.flush(tx);
            let s = String::from_utf8_lossy(&self.tok.token_bytes(id)).into_owned();
            match s.as_str() {
                "<|message_model|>" => {
                    self.mode = 0;
                    self.header.clear();
                }
                "<|content_thinking|>" => self.mode = 1,
                "<|content_text|>" => self.mode = 2,
                "<|content_invoke_tool_json|>" => {
                    self.mode = 3;
                    self.tool_json.clear();
                }
                "<|end_message|>" => {
                    if self.mode == 3 {
                        let header = String::from_utf8_lossy(&self.header).into_owned();
                        match parse_tool_json(&header, &self.tool_json) {
                            Ok((name, args, repaired)) => {
                                if let Some(r) = repaired {
                                    eprintln!("tool call repaired ({r}): {}", String::from_utf8_lossy(&self.tool_json));
                                }
                                let _ = tx.send(Ev::ToolCall { name, args });
                            }
                            Err(msg) => {
                                // no silent `{}`: the request ends with an error that carries the raw text
                                eprintln!("tool call not readable: {msg}");
                                if self.invalid.is_none() {
                                    self.invalid = Some(msg);
                                }
                            }
                        }
                    }
                    self.mode = 0;
                }
                _ => {}
            }
            return;
        }
        let b = self.tok.token_bytes(id);
        match self.mode {
            0 => self.header.extend(b),
            3 => self.tool_json.extend(b),
            _ => {
                self.pending.extend(b);
                self.flush_valid(tx);
            }
        }
    }

    fn flush_valid(&mut self, tx: &Sender<Ev>) {
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid > 0 {
            let chunk = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
            self.pending.drain(..valid);
            if self.mode == 1 {
                let _ = tx.send(Ev::Thinking(chunk));
            } else {
                self.answer += &chunk;
                let _ = tx.send(Ev::Text(chunk));
            }
        }
    }

    fn flush(&mut self, tx: &Sender<Ev>) {
        if !self.pending.is_empty() {
            let chunk = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            if self.mode == 1 {
                let _ = tx.send(Ev::Thinking(chunk));
            } else if self.mode == 2 {
                self.answer += &chunk;
                let _ = tx.send(Ev::Text(chunk));
            }
        }
    }
}

/// A save to the disk cache decided during a request and done after its answer was sent.
struct PendingSave {
    toks: Vec<u32>,
    ckpts: Vec<gpu::kvdisk::Ckpt>,
}

fn save_to_disk(eng: &Engine, sess: &mut Session, ps: PendingSave, name: Option<&str>) -> Result<()> {
    let Some(dc) = &mut sess.disk else { return Ok(()) };
    let (toks, mut ckpts) = (ps.toks, ps.ckpts);
    let n = toks.len();
    // older files of the same session that the new one continues: the new file takes over the states a client
    // asked for (cache_control, such as the end of the opening a compaction restarts from) and replaces them; their
    // automatic states (before the last message, end of a turn) are dropped, the new file has newer ones
    let older: Vec<usize> = match name {
        Some(name) => {
            let idx = dc.index.lock().unwrap();
            (0..dc.entries.len())
                .filter(|&i| {
                    let e = &dc.entries[i];
                    e.lmax < n && idx.owner(&file_name(&e.path)) == Some(name) && common_prefix(&e.tokens, &toks) >= e.lmax
                })
                .collect()
        }
        None => Vec::new(),
    };
    for &i in &older {
        let e = &dc.entries[i];
        for (ci, &(pos, _, _)) in e.ckpts.iter().enumerate() {
            if e.client[ci] && ckpts.iter().all(|c| c.pos != pos) {
                match e.read_ckpt(ci) {
                    Ok(data) => ckpts.push(gpu::kvdisk::Ckpt { pos, data, client: true }),
                    Err(err) => eprintln!("session checkpoint at {pos} not carried over from {}: {err:#}", e.path.display()),
                }
            }
        }
    }
    // at most MAX_MEM_CKPTS states a client asked for, the earliest (the start of a conversation is where a client
    // branches from; later marks are passed by the newer automatic states), plus the automatic ones of this save
    let mut marked: Vec<usize> = ckpts.iter().filter(|c| c.client).map(|c| c.pos).collect();
    marked.sort();
    if marked.len() > MAX_MEM_CKPTS {
        let last_kept = marked[MAX_MEM_CKPTS - 1];
        ckpts.retain(|c| !c.client || c.pos <= last_kept);
    }
    let covered = dc.entries.iter().any(|e| {
        e.lmax >= n && common_prefix(&e.tokens, &toks) >= n && ckpts.iter().all(|c| e.ckpts.iter().any(|x| x.0 == c.pos))
    });
    if covered {
        return Ok(());
    }
    let ts = Instant::now();
    let rows = eng.dump_rows(n)?;
    let path = dc.dir.join(format!("{:016x}-{n}.inkv", toks.iter().fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3))));
    gpu::kvdisk::write_file(&path, &dc.sig, &toks, n, &eng.row_streams(), &rows, &ckpts)?;
    drop(rows);
    eprintln!("KV saved to disk: {n} tokens, {} checkpoints, {:.1}s", ckpts.len(), ts.elapsed().as_secs_f64());
    let mut idx = dc.index.lock().unwrap();
    if let Some(name) = name {
        let new = file_name(&path);
        idx.add_file(name, &new);
        // an older file of the same session that the new one continues, with every state a client asked for (or
        // all its states, when the new file covers it whole), only takes disk space
        for e in &dc.entries {
            let f = file_name(&e.path);
            let kept = |ci: usize, c: &(usize, u64, usize)| ckpts.iter().any(|x| x.pos == c.0) || (!e.client[ci] && e.lmax < n);
            if f != new
                && idx.owner(&f) == Some(name)
                && common_prefix(&e.tokens, &toks) >= e.lmax
                && e.ckpts.iter().enumerate().all(|(ci, c)| kept(ci, c))
                && std::fs::remove_file(&e.path).is_ok()
            {
                idx.remove_file(&f);
                eprintln!("session {name}: {f} replaced by {new}");
            }
        }
    }
    crate::sessions::evict(&dc.dir, dc.max_bytes, &mut idx, dc.keep);
    idx.save();
    drop(idx);
    dc.entries = gpu::kvdisk::scan(&dc.dir, &dc.sig);
    Ok(())
}

/// Suspend the session in VRAM before another one overwrites it: its KV rows and its state at the end of what it
/// holds go to the disk cache, with the checkpoints still kept in memory for it (the client's marks), unless the
/// disk already holds that state or less than 2,048 tokens would be lost (reading them again costs less than the
/// save, about 3 s per GB: docs/measurements/2026-12-13_sessions). Returns the seconds spent, if it saved.
fn suspend(eng: &Engine, sess: &mut Session, name: Option<&str>) -> Result<Option<f64>> {
    let p = sess.cached.len();
    let Some(dc) = &sess.disk else { return Ok(None) };
    if p < dc.min_tokens {
        return Ok(None);
    }
    let on_disk = dc
        .entries
        .iter()
        .flat_map(|e| {
            let l = common_prefix(&e.tokens, &sess.cached);
            e.ckpts.iter().map(move |c| c.0).filter(move |&q| q <= l)
        })
        .max()
        .unwrap_or(0);
    if p - on_disk < 2048 {
        return Ok(None);
    }
    // the state after the last token fed (the position may already count a token sampled and not fed)
    let pos = eng.pos()?;
    if pos != p && pos != p + 1 {
        eprintln!("session not suspended: engine at {pos}, session holds {p} tokens");
        return Ok(None);
    }
    let t = Instant::now();
    let mut ckpts: Vec<gpu::kvdisk::Ckpt> = sess
        .mem
        .iter()
        .filter(|m| m.prefix.len() < p && sess.cached[..m.prefix.len()] == m.prefix[..])
        .map(|m| gpu::kvdisk::Ckpt { pos: m.prefix.len(), data: m.data.clone(), client: m.client })
        .collect();
    ckpts.sort_by_key(|c| c.pos);
    ckpts.dedup_by_key(|c| c.pos);
    ckpts.push(gpu::kvdisk::Ckpt { pos: p, data: eng.capture_ckpt(p)?, client: false });
    let toks = sess.cached.clone();
    save_to_disk(eng, sess, PendingSave { toks, ckpts }, name)?;
    Ok(Some(t.elapsed().as_secs_f64()))
}

/// Whether a job starts another session than the one in VRAM: a different name, or (when a name is missing)
/// a prompt that would overwrite at least 2,048 tokens of the KV in VRAM.
fn switches_session(active: &Option<String>, job: &Option<String>, cached: &[u32], toks: &[u32]) -> bool {
    match (active, job) {
        (Some(a), Some(b)) => a != b,
        _ => cached.len().saturating_sub(common_prefix(cached, toks)) >= 2048,
    }
}

/// Where and how the loop guard stopped a generation. Positions count the generated tokens from 1.
struct LoopStop {
    part: &'static str,
    fragment: String,
    started_at: usize,
    last_coherent: String,
    repeats: u32,
}

/// Characters of text before the loop that go into `last_coherent`.
const LAST_COHERENT: usize = 200;

/// The text of the repeated run whose first token is the `first`-th generated one (from 1), and the end of the text
/// before it in the same part: it stops at a special token, so a loop in the answer does not show the thinking.
fn loop_texts(out: &[u32], first: usize, ngram: usize, special: impl Fn(u32) -> bool, bytes: impl Fn(u32) -> Vec<u8>) -> (String, String) {
    let text = |ids: &[u32]| {
        let b: Vec<u8> = ids.iter().filter(|&&t| !special(t)).flat_map(|&t| bytes(t)).collect();
        // a character may be split between two tokens: no half characters at the ends
        String::from_utf8_lossy(&b).trim_matches('\u{fffd}').to_string()
    };
    let i = first - 1;
    let from = out[..i].iter().rposition(|&t| special(t)).map_or(0, |p| p + 1);
    let before = text(&out[from..i]);
    let skip = before.chars().count().saturating_sub(LAST_COHERENT);
    (text(&out[i..(i + ngram).min(out.len())]), before.chars().skip(skip).collect())
}

/// The reasoning effort with the name the APIs use, or the number when it has none.
fn effort_label(e: f32) -> Value {
    match ["none", "minimal", "low", "medium", "high", "max"].iter().find(|n| effort_value(Some(&json!(n)), -1.0) == e) {
        Some(n) => json!(n),
        None => short_num(e),
    }
}

/// An f32 as the client wrote it (0.3, not 0.30000001192092896).
fn short_num(x: f32) -> Value {
    json!(x.to_string().parse::<f64>().unwrap_or(x as f64))
}

/// `inkwell_loop` of a response: what the loop guard saw, with the numbers and settings a client needs to decide how
/// to go on. The fields are always the same; without a loop stop `fragment`, the positions and `last_coherent` are
/// null, and `repeats` is the highest count seen (`seen`: thinking, answer; None with the guard off).
/// `tokens`: prompt, cached, generated, context.
fn loop_info(job: &Job, mode: &str, stop: Option<&LoopStop>, seen: (Option<u32>, Option<u32>), tokens: [usize; 4]) -> Value {
    let (part, repeats) = match (stop, seen) {
        (Some(s), _) => (Some(s.part), Some(s.repeats)),
        (None, (t, a)) => (if t.max(a) <= Some(0) { None } else if a > t { Some("answer") } else { Some("thinking") }, t.max(a)),
    };
    let [prompt, cached, generated, max_context] = tokens;
    json!({
        "part": part,
        "fragment": stop.map(|s| &s.fragment),
        "repeats": repeats,
        "started_at_token": stop.map(|s| s.started_at),
        "stopped_at_token": stop.map(|_| generated),
        "last_coherent": stop.map(|s| &s.last_coherent),
        "tokens": {"prompt": prompt, "cached": cached, "generated": generated, "max_context": max_context},
        "settings": {
            "mode": mode,
            "reasoning_effort": job.effort.map(effort_label),
            "temperature": short_num(job.temp),
            "top_p": short_num(job.top_p),
            "loop_guard": job.loop_guard.map(|c| json!({"ngram": c.ngram, "thinking": c.repeats, "answer": c.for_answer().repeats})),
        },
    })
}

fn run_job(eng: &Engine, mode: Mode, tok: &Tokenizer, sess: &mut Session, job: &Job, toks: Vec<u32>) -> Result<Option<PendingSave>> {
    let queue_s = job.queued.elapsed().as_secs_f64();
    if toks.len() + 1 >= eng.max_ctx {
        return Err(anyhow!(
            "prompt of {} tokens does not fit the context of {}",
            toks.len(),
            eng.max_ctx
        ));
    }
    // reuse the longest cached prefix whose recurrent state we saved (and whose SWA ring is intact)
    let lcp = sess
        .cached
        .iter()
        .zip(&toks)
        .take_while(|(a, b)| a == b)
        .count();
    let end_msg = tok.token_id("<|end_message|>").unwrap_or(u32::MAX);
    // positions the client asked for (cache_control), the last MAX_MARKS of them
    let mut marks: Vec<usize> = Vec::new();
    if !job.marks.is_empty() {
        let ends: Vec<usize> = toks.iter().enumerate().filter(|(_, t)| **t == end_msg).map(|(i, _)| i + 1).collect();
        for &(k, extra) in &job.marks {
            if k >= 1 && k <= ends.len() {
                let p = (ends[k - 1] + extra).min(toks.len());
                if p > 0 && !marks.contains(&p) {
                    marks.push(p);
                }
            }
        }
        marks.sort();
        if marks.len() > MAX_MARKS {
            marks = marks.split_off(marks.len() - MAX_MARKS);
        }
    }
    let mem_has = |sess: &Session, p: usize| sess.mem.iter().any(|m| m.prefix.len() == p && toks[..p] == m.prefix[..]);
    let disk_has = |sess: &Session, p: usize| {
        sess.disk.as_ref().is_some_and(|dc| dc.entries.iter().any(|e| e.ckpts.iter().any(|c| c.0 == p) && common_prefix(&e.tokens, &toks) >= p))
    };
    // Pick the restore point: the latest saved state the prompt starts with. A client mark inside the reused part
    // that has no saved state yet caps it, so that the mark is crossed (and captured) during the prefill.
    // At most REREAD_MAX tokens are read again for that; a mark further back is left without a state.
    const REREAD_MAX: usize = 8192;
    let mut cap = usize::MAX;
    let mut first: Option<(usize, Option<usize>, Option<usize>, Option<(usize, usize, usize)>)> = None;
    let (start, restore, mem_pick, disk_pick) = loop {
        let mut start = 0;
        let mut restore = None;
        for i in [1usize, 0] {
            let p = sess.snap_at[i];
            if p > 0 && p <= lcp && p <= cap && p < toks.len() && sess.cached.len() - p <= eng.pt && p > start {
                start = p;
                restore = Some(i);
            }
        }
        // a checkpoint in memory: the rows before it still hold its tokens, and the prompt starts with them
        let mut mem_pick: Option<usize> = None;
        for (i, m) in sess.mem.iter().enumerate() {
            let p = m.prefix.len();
            if p > start && p <= lcp && p <= cap && p < toks.len() && toks[..p] == m.prefix[..]
                && mem_pick.is_none_or(|j| sess.mem[j].prefix.len() < p)
            {
                mem_pick = Some(i);
            }
        }
        if let Some(i) = mem_pick {
            start = sess.mem[i].prefix.len();
            restore = None;
        }
        // a longer prefix saved on disk?
        let mut disk_pick: Option<(usize, usize, usize)> = None;
        if let Some(dc) = &sess.disk {
            for (ei, e) in dc.entries.iter().enumerate() {
                let l = common_prefix(&e.tokens, &toks);
                for (ci, &(p, _, _)) in e.ckpts.iter().enumerate() {
                    if p <= l && p <= cap && p < toks.len() && p > disk_pick.map_or(start + 1024, |d| d.2) {
                        disk_pick = Some((ei, ci, p));
                    }
                }
            }
        }
        let s = disk_pick.map_or(start, |d| d.2);
        if let Some(f) = first {
            let s0 = f.3.map_or(f.0, |d| d.2);
            break if s0 - s <= REREAD_MAX { (start, restore, mem_pick, disk_pick) } else { f };
        }
        let missing = marks.iter().copied().find(|&m| m < s && !mem_has(sess, m) && !disk_has(sess, m));
        match missing {
            Some(m) => {
                cap = m;
                first = Some((start, restore, mem_pick, disk_pick));
            }
            None => break (start, restore, mem_pick, disk_pick),
        }
    };
    let mut start = start;
    let t0 = Instant::now();
    let mut ckpts: Vec<gpu::kvdisk::Ckpt> = Vec::new();
    // a file that fails its checks or checksums is deleted and the prompt is read from the start
    let disk_loaded = match (disk_pick, &mut sess.disk) {
        (Some((ei, ci, p)), Some(dc)) => {
            let tl = Instant::now();
            match eng.load_entry(&dc.entries[ei], ci) {
                Ok(()) => {
                    eprintln!("KV from disk: {p} tokens in {:.2}s ({})", tl.elapsed().as_secs_f64(), dc.entries[ei].path.display());
                    let _ = std::fs::File::open(&dc.entries[ei].path); // touch for the LRU (access time)
                    if let Some(name) = &job.session {
                        // a session that resumes from a file no session owns (an anonymous one, or one saved before
                        // the session had a name) takes it
                        let f = file_name(&dc.entries[ei].path);
                        let mut idx = dc.index.lock().unwrap();
                        if idx.owner(&f).is_none() {
                            idx.add_file(name, &f);
                            idx.save();
                        }
                    }
                    Some(p)
                }
                Err(e) => {
                    let bad = dc.entries.remove(ei);
                    eprintln!("KV from disk: {} refused ({e:#}), deleted; reading the prompt from the start", bad.path.display());
                    let _ = std::fs::remove_file(&bad.path);
                    None
                }
            }
        }
        _ => None,
    };
    let disk_failed = disk_pick.is_some() && disk_loaded.is_none();
    if let Some(p) = disk_loaded {
        start = p;
        sess.cached = toks[..p].to_vec();
        ckpts.push(gpu::kvdisk::Ckpt { pos: p, data: eng.capture_ckpt(p)?, client: false });
    } else if disk_failed {
        // the rows and the state of the engine may be half written: nothing of it is reused
        eng.reset()?;
        start = 0;
        eng.set_pos(0)?;
        sess.cached.clear();
        sess.mem.clear();
    } else if let Some(i) = mem_pick {
        eng.restore_state(&sess.mem[i].data, start)?;
        sess.cached.truncate(start);
        sess.touch(&toks, start, false);
    } else {
        match restore {
            Some(i) => eng.snapshot(i, true)?,
            None => eng.reset()?,
        }
        eng.set_pos(start)?;
        sess.cached.truncate(start);
    }
    sess.snap_at = [0, 0];
    for &m in &marks {
        sess.touch(&toks, m, true);
    }
    crate::telemetry::begin_request(toks.len(), start, eng.tracing());
    if eng.tracing() {
        let _ = eng.take_prefill_hist(); // drop counts of an earlier run that did not finish
    }
    let gpu_sampling = job.top_p >= 1.0;
    eng.set_sampling_now(job.temp, job.seed)?;
    // checkpoints at the message boundaries of a long prompt, so that a later prompt diverging after any of
    // them reloads from there
    let client_new: Vec<usize> = marks.iter().copied().filter(|&p| p >= start).collect();
    // A named session is saved when another session takes the VRAM (suspend), so after a request it is saved only
    // when a crash would cost more to read again: 16,384 new tokens are about 15 s of prefill, twice the save of a
    // 117K conversation (8.3 s, docs/measurements/2026-12-13_sessions). Saving every turn made the next request wait
    // 6.5-7.6 s (raw-pr101).
    let new_min = if job.session.is_some() { NAMED_SAVE_MIN } else { 2048 };
    let saving = sess.disk.as_ref().is_some_and(|dc| {
        toks.len() >= dc.min_tokens && (toks.len() - start >= new_min || client_new.iter().any(|&p| p < toks.len()))
    });
    // Automatic: the state right before the last message of the prompt. A side request (a question about the
    // conversation, a summary) that is then dropped diverges exactly there, and the next turn of the main
    // conversation restores it instead of reading everything again.
    let mut new_marks = client_new.clone();
    {
        let ends: Vec<usize> = toks.iter().enumerate().filter(|(_, t)| **t == end_msg).map(|(i, _)| i + 1).collect();
        if ends.len() >= 2 {
            let mut p = ends[ends.len() - 2];
            if p < toks.len() && toks[p] == tok.eos {
                p += 1; // after an assistant message: its <|content_model_end_sampling|>
            }
            if p >= start && p >= 1024 && p < toks.len() && !new_marks.contains(&p) {
                new_marks.push(p);
            }
        }
    }
    let mut cuts: Vec<usize> = Vec::new();
    if saving {
        let mut lastc = start;
        for i in start..toks.len() {
            if toks[i] == end_msg && i + 1 < toks.len() && i + 1 >= lastc + 4096 {
                cuts.push(i + 1);
                lastc = i + 1;
            }
        }
        if cuts.len() > 8 {
            cuts = cuts.split_off(cuts.len() - 8);
        }
    }
    // the client's marks are always kept (in host memory too), on top of the automatic cuts
    let mut stops: Vec<usize> = cuts.iter().copied().chain(new_marks.iter().copied().filter(|&p| p < toks.len())).collect();
    stops.sort();
    stops.dedup();
    let mut a = start;
    for &cpos in &stops {
        if cpos > a {
            eng.prefill_part(&toks[a..cpos], false)?;
            a = cpos;
        }
        let data = eng.capture_ckpt(cpos)?;
        if new_marks.contains(&cpos) {
            sess.keep(toks[..cpos].to_vec(), data.clone(), client_new.contains(&cpos));
        }
        if saving && ckpts.iter().all(|c| c.pos != cpos) {
            ckpts.push(gpu::kvdisk::Ckpt { pos: cpos, data, client: client_new.contains(&cpos) });
        }
    }
    eng.prefill_part(&toks[a..], true)?;
    if saving {
        // the state right after the prompt, before the answer changes the rings
        let pos_now = toks.len();
        let save_pos = eng.pos()?;
        let _ = save_pos;
        ckpts.push(gpu::kvdisk::Ckpt { pos: pos_now, data: eng.capture_ckpt_before_last(pos_now)?, client: false });
    }
    if new_marks.contains(&toks.len()) {
        let data = eng.capture_ckpt_before_last(toks.len())?;
        sess.keep(toks.clone(), data, client_new.contains(&toks.len()));
    }
    sess.cached.extend_from_slice(&toks[start..]);
    eng.snapshot(0, false)?;
    sess.snap_at[0] = sess.cached.len();
    let mut sampler = crate::chat::Sampler::new(job.temp, job.top_p, job.seed);
    let mut logits = if gpu_sampling {
        Vec::new()
    } else {
        eng.logits()?
    };
    let mut next = if gpu_sampling { eng.next_token()? } else { 0 };
    let prefill_s = t0.elapsed().as_secs_f64();
    let hist = if eng.tracing() { eng.take_prefill_hist()? } else { Vec::new() };
    crate::telemetry::prefill_done(prefill_s, sess.cached.len(), &hist);
    let t1 = Instant::now();
    let mut parser = OutParser {
        tok,
        mode: 0,
        header: Vec::new(),
        pending: Vec::new(),
        tool_json: Vec::new(),
        answer: String::new(),
        invalid: None,
    };
    let mut n = 0;
    let mut reason = "length";
    let room = eng.max_ctx - sess.cached.len() - 1;
    let mut tool_called = false;
    // the thinking and the answer have a guard each; the answer needs twice the repeats, because a table or a list
    // may repeat on purpose. Tool calls are not watched.
    let mut guard = job.loop_guard.map(|c| (LoopGuard::new(c), LoopGuard::new(c.for_answer())));
    let mut loop_stop: Option<LoopStop> = None;
    let lru0 = eng.lru_stats()?;
    while n < job.max_tokens.min(room) {
        if job.cancel.load(Ordering::Relaxed) {
            reason = "cancelled";
            break;
        }
        if !gpu_sampling {
            next = sampler.sample(&logits);
        }
        n += 1;
        let fed = next;
        let fed_pos = sess.cached.len();
        // feed the token (EOS too, so that a following turn continues from a consistent state)
        if gpu_sampling {
            eng.step_next()?;
        } else {
            logits = eng.forward_logits(next)?;
        }
        sess.cached.push(next);
        if next == tok.eos {
            reason = "stop";
            break;
        }
        let before = parser.answer.len();
        let tx_probe = job.tx.clone();
        // count tool calls through a tee of the channel
        let (ttx, trx) = channel();
        parser.push(next, &ttx);
        drop(ttx);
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
                let (fragment, last_coherent) = loop_texts(
                    &sess.cached[toks.len()..],
                    first,
                    job.loop_guard.unwrap_or_default().ngram,
                    |t| tok.is_special(t),
                    |t| tok.token_bytes(t),
                );
                let repeats = if part == "thinking" { think.max_repeats() } else { answer.max_repeats() };
                loop_stop = Some(LoopStop { part, fragment, started_at: first, last_coherent, repeats });
                eprintln!("loop guard: the {part} repeats itself, generation stopped after {n} tokens");
            }
        }
        for ev in trx {
            if matches!(ev, Ev::ToolCall { .. }) {
                tool_called = true;
            }
            let _ = tx_probe.send(ev);
        }
        if reason == "loop" {
            break;
        }
        if parser.invalid.is_some() {
            reason = "tool_json_invalid";
            break;
        }
        if !job.stop.is_empty() && parser.answer.len() > before {
            if job
                .stop
                .iter()
                .any(|s| !s.is_empty() && parser.answer.ends_with(s.as_str()))
            {
                reason = "stop";
                break;
            }
        }
        if gpu_sampling {
            next = eng.next_token()?;
        }
        // the console: what this token did in the layers (read after the step synchronized), then the pause
        // of the token-by-token view
        let tr = if eng.tracing() { eng.read_trace().ok() } else { None };
        crate::telemetry::token(fed, fed_pos, tr.as_ref(), tok);
        if tr.is_some() {
            crate::telemetry::pace(&job.cancel);
        }
    }
    parser.flush(&job.tx);
    if let (Some(a), Some(b)) = (lru0, eng.lru_stats()?) {
        let (sw, picks) = (b[0] - a[0], (b[1] - a[1]).max(1));
        eprintln!(
            "expert cache: {sw} experts brought from RAM in {n} tokens ({:.2}% of the picks, {:.1} MB/token)",
            100.0 * sw as f64 / picks as f64,
            (b[2] - a[2]) as f64 / 1e6 / n.max(1) as f64
        );
        if eng.tracing() {
            crate::telemetry::placement(eng.host_experts_now()?);
        }
    }
    eng.snapshot(1, false)?;
    sess.snap_at[1] = sess.cached.len();
    // the save to the disk cache happens after the answer is sent (the worker calls save_to_disk)
    let pending = (saving && !ckpts.is_empty() && sess.disk.is_some()).then(|| PendingSave { toks: toks.clone(), ckpts });
    if tool_called && reason == "stop" {
        reason = "tool_calls";
    }
    crate::telemetry::end_request(reason, t1.elapsed().as_secs_f64(), n);
    // client checkpoints stay valid while the KV rows before them hold their tokens
    let cached = &sess.cached;
    sess.mem.retain(|m| m.prefix.len() <= cached.len() && cached[..m.prefix.len()] == m.prefix[..]);
    let checkpoints: Vec<usize> = marks
        .iter()
        .copied()
        .filter(|&p| {
            sess.mem.iter().any(|m| m.prefix.len() == p && toks[..p] == m.prefix[..])
                || pending.as_ref().is_some_and(|ps| ps.ckpts.iter().any(|c| c.pos == p))
                || sess.disk.as_ref().is_some_and(|dc| {
                    dc.entries.iter().any(|e| e.ckpts.iter().any(|c| c.0 == p) && common_prefix(&e.tokens, &toks) >= p)
                })
        })
        .collect();
    if let Some(msg) = parser.invalid.take() {
        // an error instead of a tool call with empty arguments; the KV cache stays valid
        let _ = job.tx.send(Ev::Error(msg));
        return Ok(pending);
    }
    let seen = guard.as_ref().map_or((None, None), |(t, a)| (Some(t.max_repeats()), Some(a.max_repeats())));
    let loop_info = loop_info(job, mode.name(), loop_stop.as_ref(), seen, [toks.len(), start, n, eng.max_ctx]);
    let _ = job.tx.send(Ev::Done {
        reason,
        prompt_tokens: toks.len(),
        gen_tokens: n,
        prefill_s,
        decode_s: t1.elapsed().as_secs_f64(),
        cached: start,
        checkpoints,
        queue_s,
        loop_info,
    });
    Ok(pending)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Fast,
    Precise,
    /// smallest weights (UD-IQ2_XXS), for cards where the fast weights do not fit in VRAM (12 GB)
    UltraFast,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Fast => "fast",
            Mode::Precise => "precise",
            Mode::UltraFast => "ultra_fast",
        }
    }
}

/// The weight files the server can run, one at a time in VRAM.
pub struct Models {
    /// the fast weights; also the source of the tokenizer and metadata (the ultra-fast file when it is the only one)
    pub fast: &'static Gguf,
    /// false when the fast weights do not fit in VRAM next to a minimal KV cache (or there is no fast file):
    /// the ultra-fast weights take their place
    pub fast_ok: bool,
    pub precise: Option<&'static Gguf>,
    pub ultra: Option<&'static Gguf>,
    pub ctx_fast: usize,
    pub ctx_precise: usize,
    pub ctx_ultra: usize,
    /// for the profile: free VRAM at startup and, per mode, the context and the largest ones that keep every
    /// weight in VRAM (vram.rs)
    pub vram: Value,
    /// "auto", "fast", "precise" or "ultra_fast"
    pub policy: String,
}

impl Models {
    /// Precise weights whenever the conversation fits their context (the KV is compressed first, see
    /// INKWELL_KV); fast weights for the longer ones. A model name asking for a mode wins.
    fn choose(&self, job: &Job, n_prompt: usize) -> Mode {
        let name = job.model.to_lowercase();
        let forced = if name.contains("ultra") {
            Some(Mode::UltraFast)
        } else if name.contains("precis") {
            Some(Mode::Precise)
        } else if name.contains("fast") || name.contains("veloc") {
            Some(Mode::Fast)
        } else {
            None
        };
        let want = forced.unwrap_or(match self.policy.as_str() {
            "fast" => Mode::Fast,
            "precise" => Mode::Precise,
            "ultra" | "ultra_fast" | "ultra-fast" => Mode::UltraFast,
            _ => {
                let need = n_prompt + job.max_tokens.min(8192);
                if need <= self.ctx_precise { Mode::Precise } else { Mode::Fast }
            }
        });
        self.available(want)
    }

    /// The mode that actually runs for a wanted one: missing weights fall back to the nearest mode.
    fn available(&self, want: Mode) -> Mode {
        match want {
            Mode::Precise if self.precise.is_some() => Mode::Precise,
            Mode::UltraFast if self.ultra.is_some() => Mode::UltraFast,
            _ => self.base(),
        }
    }

    /// The mode for long conversations: fast weights when they fit, else ultra-fast.
    fn base(&self) -> Mode {
        if self.fast_ok || self.ultra.is_none() { Mode::Fast } else { Mode::UltraFast }
    }

    /// The context a client gets per model name (/v1/models).
    fn contexts(&self) -> ModelContexts {
        model_contexts(&self.policy, self.fast_ok, self.precise.is_some(), self.ultra.is_some(),
                       self.ctx_fast, self.ctx_precise, self.ctx_ultra)
    }
}

/// The context per model name: a name with a mode gets the context of the mode that runs for it (missing weights
/// fall back as in `Models::available`), the auto name follows the policy (in auto, the precise mode for short
/// conversations and the base mode for long ones).
fn model_contexts(policy: &str, fast_ok: bool, has_precise: bool, has_ultra: bool,
                  ctx_fast: usize, ctx_precise: usize, ctx_ultra: usize) -> ModelContexts {
    let base = if fast_ok || !has_ultra { ctx_fast } else { ctx_ultra };
    let fast = base;
    let precise = if has_precise { ctx_precise } else { base };
    let ultra = if has_ultra { ctx_ultra } else { base };
    let auto = match policy {
        "fast" => fast,
        "precise" => precise,
        "ultra" | "ultra_fast" | "ultra-fast" => ultra,
        _ => fast.max(precise),
    };
    ModelContexts { auto, fast, precise, ultra }
}

/// Context per model name, for /v1/models.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ModelContexts {
    auto: usize,
    fast: usize,
    precise: usize,
    ultra: usize,
}

struct Loaded {
    mode: Mode,
    eng: Engine,
    sess: Session,
}

/// What the loaded engine really got, for /v1/inkwell/profile.
fn engine_status(mode: Mode, eng: &Engine) -> Value {
    let experts_in_ram: usize = eng.host_experts.iter().flatten().sum();
    json!({
        "mode": mode.name(),
        "context": eng.max_ctx,
        "prefill_chunk": eng.pt,
        "experts_in_ram_gib": crate::vram::gib(experts_in_ram),
        "all_in_vram": experts_in_ram == 0,
        "vram_used_gib": crate::vram::gib(eng.vram_used),
        "kv_bytes_per_token": eng.kv_per_tok,
    })
}

fn load_mode(models: &Models, mode: Mode, disk: &Option<DiskConf>, index: &Option<Arc<Mutex<crate::sessions::Index>>>) -> Result<Loaded> {
    let t = Instant::now();
    let (g, ctx) = match mode {
        Mode::Fast => (models.fast, models.ctx_fast),
        Mode::Precise => (models.precise.ok_or_else(|| anyhow!("no precise model"))?, models.ctx_precise),
        Mode::UltraFast => (models.ultra.ok_or_else(|| anyhow!("no ultra-fast model"))?, models.ctx_ultra),
    };
    let mode_name = mode.name().to_string();
    crate::telemetry::loading(&mode_name);
    let mut eng = Engine::new(g, crate::model::Model::load(g)?.cfg, ctx)?;
    eng.set_sampling(1.0, 42)?;
    eng.capture()?;
    let gname = g.kv.get("general.name").and_then(|v| v.as_str()).unwrap_or(MODEL_NAME).to_string();
    crate::telemetry::engine_ready(&gname, &mode_name, &eng);
    let disk = disk.clone().map(|DiskConf { dir, max_bytes, min_tokens, keep }| {
        let _ = std::fs::create_dir_all(&dir);
        let sig = disk_sig(&eng, g);
        let index = index.clone().unwrap_or_else(|| Arc::new(Mutex::new(crate::sessions::Index::load(&dir))));
        crate::sessions::evict(&dir, max_bytes, &mut index.lock().unwrap(), keep); // also the .tmp files a killed server left
        let entries = gpu::kvdisk::scan(&dir, &sig);
        eprintln!("disk KV cache: {} ({} usable files, {} named sessions)", dir.display(), entries.len(), index.lock().unwrap().map.len());
        DiskCache { dir, max_bytes, min_tokens, keep, sig, entries, index }
    });
    eprintln!("{mode:?} mode ready in {:.1}s (context {ctx})", t.elapsed().as_secs_f64());
    Ok(Loaded { mode, eng, sess: Session { cached: Vec::new(), snap_at: [0, 0], disk, mem: Vec::new() } })
}

/// The disk-cache signature of the engine's state: the weights, the KV layout and, while it is on, the LoRA (a KV
/// computed with the adapter is not valid without it, and the other way round).
fn disk_sig(eng: &Engine, g: &Gguf) -> String {
    let mut model_id = format!("{}:{}", g.kv.get("general.name").and_then(|v| v.as_str()).unwrap_or("?"), g.mmap.len());
    if eng.lora_active() {
        model_id += &format!(":lora-{}", eng.lora_id().unwrap_or("?"));
    }
    eng.kv_signature(&model_id)
}

/// Turn the LoRA on or off for a request (model name with "uncensored"). The KV in VRAM was computed with the
/// other state, so the session starts clean: nothing of it is reused, and the disk cache looks only at the files
/// saved with the same state.
fn switch_lora(models: &Models, l: &mut Loaded, on: bool) -> Result<()> {
    if l.eng.lora_active() == on {
        return Ok(());
    }
    l.eng.set_lora(on)?;
    l.sess.cached.clear();
    l.sess.snap_at = [0, 0];
    l.sess.mem.clear();
    let g = match l.mode {
        Mode::Fast => models.fast,
        Mode::Precise => models.precise.unwrap_or(models.fast),
        Mode::UltraFast => models.ultra.unwrap_or(models.fast),
    };
    if let Some(dc) = l.sess.disk.as_mut() {
        dc.sig = disk_sig(&l.eng, g);
        dc.entries = gpu::kvdisk::scan(&dc.dir, &dc.sig);
    }
    eprintln!("LoRA {}", if on { "on" } else { "off" });
    Ok(())
}

fn worker(models: Models, rx: Receiver<Job>, ready: Sender<Result<(), String>>, disk: Option<DiskConf>, index: Option<Arc<Mutex<crate::sessions::Index>>>, status: Arc<Mutex<Value>>) {
    let set_status = |l: &Option<Loaded>| {
        let mut st = status.lock().unwrap();
        st["current_mode"] = json!(l.as_ref().map(|l| l.mode.name()));
        st["cached_tokens"] = json!(l.as_ref().map_or(0, |l| l.sess.cached.len()));
        // the engine in VRAM now: what was really allocated (the plan in "vram" is the estimate made at startup)
        st["engine"] = json!(l.as_ref().map(|l| engine_status(l.mode, &l.eng)));
        st["disk_cache_entries"] = json!(l.as_ref().and_then(|l| l.sess.disk.as_ref()).map(|d| d.entries.iter().map(|e| json!({"tokens": e.lmax, "checkpoints": e.ckpts.iter().map(|c| c.0).collect::<Vec<_>>()})).collect::<Vec<_>>()));
    };
    let tok = match Tokenizer::load(models.fast) {
        Ok(t) => t,
        Err(e) => {
            let _ = ready.send(Err(format!("{e:#}")));
            return;
        }
    };
    let first = match models.policy.as_str() {
        "fast" => models.available(Mode::Fast),
        "ultra" | "ultra_fast" | "ultra-fast" => models.available(Mode::UltraFast),
        _ => models.available(Mode::Precise),
    };
    let mut cur = match load_mode(&models, first, &disk, &index) {
        Ok(l) => {
            let _ = ready.send(Ok(()));
            Some(l)
        }
        Err(e) => {
            let _ = ready.send(Err(format!("{e:#}")));
            return;
        }
    };
    set_status(&cur);
    let activity = |what: Option<String>| {
        status.lock().unwrap()["activity"] = json!(what);
    };
    // the logical session whose KV is in VRAM (None: no name was given)
    let mut active: Option<String> = None;
    for job in rx {
        if let Some(dc) = cur.as_mut().and_then(|l| l.sess.disk.as_mut()) {
            // a session deleted through the API: its files are gone
            let dirty = std::mem::take(&mut dc.index.lock().unwrap().dirty);
            if dirty {
                dc.entries = gpu::kvdisk::scan(&dc.dir, &dc.sig);
            }
        }
        if job.suspend_only {
            let msg = match cur.as_mut() {
                Some(l) if job.session.is_some() && active == job.session => {
                    activity(Some(format!("saving session {} ({} tokens)", active.as_deref().unwrap_or(""), l.sess.cached.len())));
                    let r = suspend(&l.eng, &mut l.sess, active.as_deref());
                    activity(None);
                    match r {
                        Ok(Some(s)) => format!("saved in {s:.1}s"),
                        Ok(None) => "nothing to save: the disk already holds it, or it is short".to_string(),
                        Err(e) => format!("not saved: {e:#}"),
                    }
                }
                _ => "not the session in VRAM: nothing to save".to_string(),
            };
            let _ = job.tx.send(Ev::Text(msg));
            continue;
        }
        let toks = tok.encode(&job.prompt);
        // another session is about to overwrite the KV in VRAM: save it first (also before a weights switch)
        if let Some(l) = cur.as_mut() {
            if switches_session(&active, &job.session, &l.sess.cached, &toks) {
                activity(Some(format!("saving session {} ({} tokens)", active.as_deref().unwrap_or("(no name)"), l.sess.cached.len())));
                match suspend(&l.eng, &mut l.sess, active.as_deref()) {
                    Ok(Some(s)) => eprintln!("session {} suspended in {s:.1}s", active.as_deref().unwrap_or("(no name)")),
                    Ok(None) => {}
                    Err(e) => eprintln!("session {} not suspended: {e:#}", active.as_deref().unwrap_or("(no name)")),
                }
                activity(None);
            }
        }
        active = job.session.clone();
        status.lock().unwrap()["session"] = json!(active);
        if let (Some(name), Some(dc)) = (&active, cur.as_ref().and_then(|l| l.sess.disk.as_ref())) {
            dc.index.lock().unwrap().touch(name);
        }
        let mut want = models.choose(&job, toks.len());
        // a conversation that continues on the fast weights stays there (no reload, the cache is reused)
        if let Some(l) = &cur {
            if l.mode == models.base() && want == Mode::Precise && !job.model.to_lowercase().contains("precis") {
                let shared = common_prefix(&l.sess.cached, &toks);
                if shared >= 4096 {
                    want = l.mode;
                }
            }
        }
        if cur.as_ref().map(|l| l.mode) != Some(want) {
            // free the VRAM of the current weights before loading the others
            cur = None;
            match load_mode(&models, want, &disk, &index) {
                Ok(l) => cur = Some(l),
                Err(e) => {
                    let _ = job.tx.send(Ev::Error(format!("mode switch failed: {e:#}")));
                    cur = load_mode(&models, models.base(), &disk, &index).ok();
                    continue;
                }
            }
        }
        let l = cur.as_mut().unwrap();
        let want_lora = crate::lora::get().is_some() && crate::lora::wanted_by_name(&job.model);
        if let Err(e) = switch_lora(&models, l, want_lora) {
            let _ = job.tx.send(Ev::Error(format!("LoRA switch failed: {e:#}")));
            continue;
        }
        // the console's routing kernels go into the graphs only while a console is open
        let (open, alts) = crate::telemetry::wanted();
        if let Err(e) = l.eng.set_trace(open, alts) {
            eprintln!("console telemetry: {e:#}");
        }
        let pending = match run_job(&l.eng, l.mode, &tok, &mut l.sess, &job, toks) {
            Ok(p) => p,
            Err(e) => {
                crate::telemetry::failed(&format!("{e:#}"));
                l.sess.cached.clear();
                l.sess.snap_at = [0, 0];
                let _ = job.tx.send(Ev::Error(format!("{e:#}")));
                None
            }
        };
        // the answer is complete for the client once its channel closes; the save comes after it
        drop(job);
        if let Some(ps) = pending {
            activity(Some(format!("saving session {} ({} tokens)", active.as_deref().unwrap_or("(no name)"), ps.toks.len())));
            if let Err(e) = save_to_disk(&l.eng, &mut l.sess, ps, active.as_deref()) {
                eprintln!("KV not saved to disk: {e:#}");
            }
            activity(None);
        }
        set_status(&cur);
    }
}

// ------------------------------------------------------------------------------------------------
// HTTP side
// ------------------------------------------------------------------------------------------------

struct ChanReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
    cancel: Arc<AtomicBool>,
}

impl Read for ChanReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(b) => {
                    self.buf = b;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

impl Drop for ChanReader {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn header(k: &str, v: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
}

/// CORS headers for an Origin that `Access` already allowed (none without an Origin: same machine, not a browser).
const CORS_HEADERS: &str = "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta";

fn cors(mut r: tiny_http::Response<impl Read>, origin: Option<&str>) -> tiny_http::Response<impl Read> {
    if let Some(o) = origin {
        r.add_header(header("Access-Control-Allow-Origin", o));
        r.add_header(header("Vary", "Origin"));
        r.add_header(header("Access-Control-Allow-Headers", CORS_HEADERS));
        r.add_header(header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"));
    }
    r
}

fn json_response(code: u16, v: &Value) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    let mut r =
        tiny_http::Response::from_data(serde_json::to_vec(v).unwrap()).with_status_code(code);
    r.add_header(header("Content-Type", "application/json"));
    r
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn rfc3339_now() -> String {
    // UTC timestamp without external crates
    let s = now_secs() as i64;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    let (h, m, sec) = (rem / 3600, rem % 3600 / 60, rem % 60);
    // civil from days (Howard Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{sec:02}Z")
}

struct Ctx {
    family: Family,
    /// a LoRA a model name with "uncensored" turns on
    lora: bool,
    /// bytes of the weight files (Ollama's size)
    weights_bytes: usize,
    jobs: Mutex<Sender<Job>>,
    default_effort: f32,
    max_ctx: usize,
    /// context per model name (/v1/models)
    contexts: ModelContexts,
    /// max_tokens of a request that sets none
    max_tokens_default: usize,
    /// loop guard of a request that does not set inkwell_loop_guard
    loop_guard: Option<LoopConfig>,
    /// live state for /v1/inkwell/profile (current mode, contexts, cache), written by the worker
    status: Arc<Mutex<Value>>,
    /// measured profile of this machine (benchmarks), from the --profile file
    profile: Value,
    /// who may send requests (key, Host, Origin, body size)
    access: crate::access::Access,
    /// the index of the named sessions of the disk cache, and --sessions-keep
    sessions: Option<(Arc<Mutex<crate::sessions::Index>>, usize)>,
}

impl Ctx {
    /// The model name of the responses.
    fn name(&self) -> &'static str {
        match self.family {
            Family::Inkling => MODEL_NAME,
            Family::Qwen4 => q4::NAME,
            Family::Nano => n5::NAME,
        }
    }

    /// One model and its snapshots (Qwen4, the Nano) rather than Inkling's modes.
    fn single(&self) -> bool {
        self.family != Family::Inkling
    }

    /// The prompt of the family's chat template, with the checkpoints asked for.
    fn render(&self, messages: &[Value], tools: Option<&Vec<Value>>, effort: f32) -> Result<(String, Vec<Mark>)> {
        match self.family {
            Family::Inkling => render_marked(messages, tools, effort),
            Family::Qwen4 => q4::render(messages, tools, effort),
            Family::Nano => n5::render(messages, tools, effort),
        }
    }
}

/// Guidance for agent harnesses, served with the profile.
fn harness_hints() -> Value {
    json!([
        "Put stable content first (system prompt, memory files, the book or documents) and append new turns at the end: a prompt that starts like an earlier one reuses its KV (in VRAM, or from the disk cache in about a second) instead of prefilling again.",
        "Do not edit or reorder earlier messages: any change invalidates the cached state from that point on.",
        "Model 'inkling-2-mini' picks the weights automatically: precise weights while the conversation fits contexts.precise (prompt + max_tokens up to 8192), fast weights beyond (ultra_fast weights instead when the fast ones do not fit in VRAM). 'inkling-2-mini-precise' / 'inkling-2-mini-fast' / 'inkling-2-mini-ultra-fast' force a mode; switching weights takes 15-30 s.",
        "With serve --lora FILE, a model name that contains 'uncensored' (e.g. 'inkling-2-mini-uncensored', 'inkling-2-mini-fast-uncensored') turns the adapter on for that request; switching it on or off does not reload the weights, but the KV in VRAM is not reused across the switch (the prompt is read again).",
        "Short follow-up turns are cheap; very long prompts prefill at the rate given in the profile (tokens/s), plan compaction from contexts.* and those rates.",
        "A reserved context costs no speed while every weight is in VRAM: what slows generation is the number of tokens in the context. Take contexts.* as given and choose when to compact; engine.* says what the loaded engine really got (context, prefill_chunk, experts_in_ram_gib) and vram.modes.* the largest context that keeps every weight in VRAM for each prompt chunk.",
        "Sampling defaults of the model: temperature 1.0, top_p 1.0; reasoning_effort none|minimal|low|medium|high|max (low is a good default for tool use).",
        "Checkpoints: put \"cache_control\": {\"type\": \"ephemeral\"} on a message (or on a content block / tool in /v1/messages) to keep a restorable state right after it, in memory and on disk; usage.inkwell_checkpoints lists the positions (tokens) that have one. Mark the end of the part you will keep when compacting (system prompt and first messages). At most 4 per request.",
        "Loops: the generation stops when a run of tokens keeps coming back (--loop-guard, default 30 tokens seen 20 times in the thinking, twice as many in the answer; tool calls are not watched); it ends as a length stop and usage.inkwell_stop_reason is \"loop\"; usage.inkwell_loop says which part looped, the repeated text, where it started and the last text before it. Set inkwell_loop_guard per request (\"30:20\", \"off\", or {\"ngram\", \"repeats\"}). Resume with a short user message such as 'stop re-checking and answer with what you have'; keep the reasoning effort, since changing it makes Inkwell read the whole prompt again.",
        "Sessions: send the header X-Inkwell-Session: <project name> (1-64 letters, digits, '.', '_', '-') with every request of a project. When a request of another session arrives, the KV in VRAM is saved to disk first (about 3 s per GB) and the new session resumes from its own saved state; usage.inkwell_queue_s says how long the request waited, profile.activity what the engine is doing. Without the header, a prompt that would overwrite 2,048 tokens or more of the KV in VRAM counts as another session. One user only: sessions keep projects apart, not people.",
        "Side requests (a question about the conversation, a summary) that branch off and are then dropped are free: the state before the last message of every prompt is kept, so the next turn of the main conversation resumes from it (side_branches: true)."
    ])
}

struct Params {
    prompt: String,
    model: String,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    /// reasoning effort written in the prompt (None: a raw prompt)
    effort: Option<f32>,
    seed: u64,
    stop: Vec<String>,
    marks: Vec<Mark>,
    loop_guard: Option<LoopConfig>,
    session: Option<String>,
}

fn submit(ctx: &Ctx, p: Params) -> (Receiver<Ev>, Arc<AtomicBool>) {
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = Job {
        prompt: p.prompt,
        model: p.model,
        max_tokens: p.max_tokens,
        temp: p.temp,
        top_p: p.top_p,
        effort: p.effort,
        seed: p.seed,
        stop: p.stop,
        marks: p.marks,
        loop_guard: p.loop_guard,
        session: p.session,
        suspend_only: false,
        queued: Instant::now(),
        tx,
        cancel: cancel.clone(),
    };
    let _ = ctx.jobs.lock().unwrap().send(job);
    (rx, cancel)
}

fn stop_list(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect(),
        _ => vec![],
    }
}

fn random_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    t ^ 0x9E3779B97F4A7C15
}

/// OpenAI /v1/chat/completions
fn openai_chat(ctx: &Ctx, body: &Value, session: Option<String>) -> Result<tiny_http::Response<Box<dyn Read + Send>>> {
    let model_name = ctx.name();
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing messages"))?;
    let effort = effort_value(
        body.get("reasoning_effort")
            .or(body.pointer("/reasoning/effort")),
        ctx.default_effort,
    );
    let (prompt, marks) = ctx.render(
        messages,
        body.get("tools").and_then(Value::as_array),
        effort,
    )?;
    let p = Params {
        prompt,
        marks,
        loop_guard: request_loop_guard(ctx, body),
        session: session.clone(),
        model: body.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
        max_tokens: body
            .get("max_completion_tokens")
            .or(body.get("max_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(ctx.max_tokens_default),
        temp: body
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32,
        top_p: body.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        effort: Some(effort),
        seed: body
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or_else(random_seed),
        stop: stop_list(body.get("stop")),
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let id = format!("chatcmpl-{:x}", random_seed());
    let created = now_secs();
    let (rx, cancel) = submit(ctx, p);
    if !stream {
        let (mut text, mut thinking, mut calls) = (String::new(), String::new(), Vec::new());
        let mut done = None;
        for ev in rx {
            match ev {
                Ev::Text(t) => text += &t,
                Ev::Thinking(t) => thinking += &t,
                Ev::ToolCall { name, args } => calls.push(json!({
                    "id": format!("call_{:x}", random_seed() & 0xffffffffff), "type": "function",
                    "function": {"name": name, "arguments": serde_json::to_string(&args)?}})),
                Ev::Done { .. } => done = Some(ev),
                Ev::Error(e) => return Err(anyhow!(e)),
            }
        }
        let Some(Ev::Done {
            reason,
            prompt_tokens,
            gen_tokens,
            prefill_s,
            decode_s,
            cached,
            checkpoints,
            queue_s,
            loop_info,
        }) = done
        else {
            return Err(anyhow!("no result"));
        };
        let mut msg = json!({"role": "assistant", "content": text.trim()});
        if !thinking.is_empty() {
            msg["reasoning_content"] = json!(thinking.trim());
        }
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls);
        }
        let v = json!({
            "id": id, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": openai_reason(reason)}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": gen_tokens, "total_tokens": prompt_tokens + gen_tokens,
                      "prompt_tokens_details": {"cached_tokens": cached}, "inkwell_checkpoints": checkpoints, "inkwell_stop_reason": reason, "inkwell_queue_s": queue_s, "inkwell_loop": loop_info},
            "timings": {"prompt_per_second": (prompt_tokens - cached) as f64 / prefill_s, "predicted_per_second": gen_tokens as f64 / decode_s},
        });
        let r = json_response(200, &v);
        let (code, hs, len) = (r.status_code(), r.headers().to_vec(), None::<usize>);
        let data = serde_json::to_vec(&v)?;
        let _ = len;
        return Ok(tiny_http::Response::new(
            code,
            hs,
            Box::new(std::io::Cursor::new(data)) as Box<dyn Read + Send>,
            None,
            None,
        ));
    }
    // SSE stream
    let (btx, brx) = channel::<Vec<u8>>();
    std::thread::spawn(move || {
        let chunk = |delta: Value, finish: Value| {
            let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            format!("data: {}\n\n", v).into_bytes()
        };
        let _ = btx.send(chunk(
            json!({"role": "assistant", "content": ""}),
            Value::Null,
        ));
        let mut ncalls = 0;
        for ev in rx {
            let out = match ev {
                Ev::Text(t) => chunk(json!({"content": t}), Value::Null),
                Ev::Thinking(t) => chunk(json!({"reasoning_content": t}), Value::Null),
                Ev::ToolCall { name, args } => {
                    let c = chunk(
                        json!({"tool_calls": [{"index": ncalls, "id": format!("call_{:x}", random_seed() & 0xffffffffff), "type": "function",
                                               "function": {"name": name, "arguments": serde_json::to_string(&args).unwrap_or_default()}}]}),
                        Value::Null,
                    );
                    ncalls += 1;
                    c
                }
                Ev::Done {
                    reason,
                    prompt_tokens,
                    gen_tokens,
                    prefill_s,
                    decode_s,
                    cached,
                    checkpoints,
                    queue_s,
                    loop_info,
                } => {
                    let mut b = chunk(json!({}), json!(openai_reason(reason)));
                    let usage = json!({"prompt_tokens": prompt_tokens, "completion_tokens": gen_tokens, "total_tokens": prompt_tokens + gen_tokens,
                                       "prompt_tokens_details": {"cached_tokens": cached}, "inkwell_checkpoints": checkpoints, "inkwell_stop_reason": reason, "inkwell_queue_s": queue_s, "inkwell_loop": loop_info});
                    let timings = json!({"prompt_per_second": (prompt_tokens - cached) as f64 / prefill_s.max(1e-9), "predicted_per_second": gen_tokens as f64 / decode_s.max(1e-9),
                                         "prompt_n": prompt_tokens - cached, "predicted_n": gen_tokens});
                    let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                   "choices": if include_usage { json!([]) } else { json!([]) }, "usage": usage, "timings": timings});
                    if include_usage {
                        b.extend(format!("data: {v}\n\n").into_bytes());
                    } else {
                        // timings only, as llama.cpp does
                        let t = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [], "timings": timings});
                        b.extend(format!("data: {t}\n\n").into_bytes());
                    }
                    b.extend(b"data: [DONE]\n\n");
                    b
                }
                Ev::Error(e) => format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({"error": {"message": e}})
                )
                .into_bytes(),
            };
            if btx.send(out).is_err() {
                break;
            }
        }
    });
    let reader = ChanReader {
        rx: brx,
        buf: Vec::new(),
        pos: 0,
        cancel,
    };
    let hs = vec![
        header("Content-Type", "text/event-stream"),
        header("Cache-Control", "no-cache"),
    ];
    Ok(tiny_http::Response::new(
        200.into(),
        hs,
        Box::new(reader) as Box<dyn Read + Send>,
        None,
        None,
    ))
}

// ------------------------------------------------------------------------------------------------
// Anthropic Messages API (/v1/messages), for Claude Code and other Anthropic SDK clients
// ------------------------------------------------------------------------------------------------

/// Anthropic request -> OpenAI-shaped messages and tools for `render`. Tool results keep their tool_use ids, so
/// `render` finds the tool's name from the matching tool_use of the previous assistant turn.
fn anthropic_to_openai(body: &Value) -> Result<(Vec<Value>, Vec<Value>)> {
    let mut msgs = Vec::new();
    // cache_control on any block asks for a checkpoint after the message the block ends up in
    let cc = |b: &Value| b.get("cache_control").is_some_and(|c| !c.is_null());
    let mark = |mut m: Value, on: bool| {
        if on {
            m["cache_control"] = json!({"type": "ephemeral"});
        }
        m
    };
    match body.get("system") {
        Some(Value::String(s)) if !s.is_empty() => msgs.push(json!({"role": "system", "content": s})),
        Some(v @ Value::Array(a)) => {
            let t = content_parts(v).join("\n\n");
            if !t.is_empty() {
                msgs.push(mark(json!({"role": "system", "content": t}), a.iter().any(cc)));
            }
        }
        _ => {}
    }
    let blocks = |c: &Value| -> Vec<Value> {
        match c {
            Value::String(s) => vec![json!({"type": "text", "text": s})],
            Value::Array(a) => a.clone(),
            _ => vec![],
        }
    };
    for m in body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing messages"))?
    {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = blocks(m.get("content").unwrap_or(&Value::Null));
        if role == "assistant" {
            let (mut text, mut thinking, mut calls) = (Vec::new(), String::new(), Vec::new());
            for b in &content {
                match b.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => text.push(b["text"].as_str().unwrap_or("").to_string()),
                    "thinking" => thinking += b["thinking"].as_str().unwrap_or(""),
                    "tool_use" => calls.push(json!({"id": b["id"], "type": "function",
                        "function": {"name": b["name"], "arguments": b.get("input").cloned().unwrap_or(json!({}))}})),
                    _ => {}
                }
            }
            let mut a = json!({"role": "assistant", "content": text.join("")});
            if !thinking.is_empty() {
                a["reasoning_content"] = json!(thinking);
            }
            if !calls.is_empty() {
                a["tool_calls"] = json!(calls);
            }
            msgs.push(mark(a, content.iter().any(cc)));
        } else {
            // user turn: tool results become tool messages, text in between becomes user messages, in order
            let mut text: Vec<String> = Vec::new();
            let mut text_cc = false;
            for b in &content {
                match b.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => {
                        text.push(b["text"].as_str().unwrap_or("").to_string());
                        text_cc |= cc(b);
                    }
                    "tool_result" => {
                        if !text.is_empty() {
                            msgs.push(mark(json!({"role": "user", "content": text.join("\n\n")}), text_cc));
                            text.clear();
                            text_cc = false;
                        }
                        let mut r = content_parts(b.get("content").unwrap_or(&Value::Null)).join("\n");
                        if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                            r = format!("Error: {r}");
                        }
                        msgs.push(mark(json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": r}), cc(b)));
                    }
                    _ => {} // images and documents are not supported
                }
            }
            if !text.is_empty() {
                msgs.push(mark(json!({"role": "user", "content": text.join("\n\n")}), text_cc));
            }
        }
    }
    let tools = body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|t| t.get("input_schema").is_some()) // server tools (web search, ...) have no schema
        .map(|t| mark(json!({"type": "function", "function": {"name": t["name"],
            "description": t.get("description").cloned().unwrap_or(json!("")), "parameters": t["input_schema"]}}), cc(t)))
        .collect();
    Ok((msgs, tools))
}

/// Thinking effort from `thinking` ({type: enabled, budget_tokens} / disabled) or `output_config.effort`.
fn anthropic_effort(body: &Value, default: f32) -> (f32, bool) {
    if let Some(e) = body.pointer("/output_config/effort") {
        return (effort_value(Some(e), default), true);
    }
    match body.pointer("/thinking/type").and_then(Value::as_str) {
        Some("disabled") => (0.0, false),
        Some("enabled") | Some("adaptive") => {
            let budget = body.pointer("/thinking/budget_tokens").and_then(Value::as_u64).unwrap_or(8000);
            (if budget >= 16000 { 0.9 } else if budget >= 4000 { 0.7 } else { 0.2 }, true)
        }
        // no thinking requested: think at the default level, but do not send the thinking to the client
        _ => (default, false),
    }
}

/// finish_reason for OpenAI-style clients: a stop of the loop guard is reported as "length", the standard value
/// for an answer cut short; usage.inkwell_stop_reason says "loop".
fn openai_reason(reason: &str) -> &str {
    if reason == "loop" { "length" } else { reason }
}

/// Loop guard of a request: inkwell_loop_guard as "ngram:repeats" / "off" / false / {"ngram", "repeats"}, else the
/// server default (--loop-guard).
fn request_loop_guard(ctx: &Ctx, body: &Value) -> Option<LoopConfig> {
    match body.get("inkwell_loop_guard") {
        Some(Value::Bool(false)) | Some(Value::Null) => None,
        Some(Value::String(s)) => LoopConfig::parse(s).unwrap_or(ctx.loop_guard),
        Some(o @ Value::Object(_)) => {
            let d = ctx.loop_guard.unwrap_or_default();
            let ngram = o.get("ngram").and_then(Value::as_u64).map_or(d.ngram, |v| v as usize);
            let repeats = o.get("repeats").and_then(Value::as_u64).map_or(d.repeats, |v| v as u32);
            (ngram >= 2 && repeats >= 2).then_some(LoopConfig { ngram, repeats })
        }
        _ => ctx.loop_guard,
    }
}

fn anthropic_stop(reason: &str) -> &'static str {
    match reason {
        "tool_calls" => "tool_use",
        "length" | "loop" => "max_tokens",
        _ => "end_turn",
    }
}

fn tool_use_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!("toolu_{:016x}{:08x}", random_seed(), N.fetch_add(1, Ordering::Relaxed))
}

fn anthropic_prompt(ctx: &Ctx, body: &Value) -> Result<(String, Vec<Mark>, bool)> {
    let (msgs, tools) = anthropic_to_openai(body)?;
    let (effort, show_thinking) = anthropic_effort(body, ctx.default_effort);
    let (prompt, marks) = ctx.render(&msgs, Some(&tools), effort)?;
    Ok((prompt, marks, show_thinking))
}

/// POST /v1/messages/count_tokens
fn anthropic_count(ctx: &Ctx, g: &Gguf, body: &Value) -> Result<Value> {
    static TOK: std::sync::OnceLock<Tokenizer> = std::sync::OnceLock::new();
    let tok = match TOK.get() {
        Some(t) => t,
        None => {
            let t = Tokenizer::load(g)?;
            TOK.get_or_init(|| t)
        }
    };
    let (prompt, _, _) = anthropic_prompt(ctx, body)?;
    Ok(json!({"input_tokens": tok.encode(&prompt).len()}))
}

/// POST /v1/messages
fn anthropic_messages(ctx: &Ctx, body: &Value, session: Option<String>) -> Result<tiny_http::Response<Box<dyn Read + Send>>> {
    let (prompt, marks, show_thinking) = anthropic_prompt(ctx, body)?;
    let p = Params {
        prompt,
        marks,
        loop_guard: request_loop_guard(ctx, body),
        session: session.clone(),
        model: body.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
        max_tokens: body.get("max_tokens").and_then(Value::as_u64).map_or(ctx.max_tokens_default, |v| v as usize),
        temp: body.get("temperature").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        top_p: body.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        effort: Some(anthropic_effort(body, ctx.default_effort).0),
        seed: random_seed(),
        stop: stop_list(body.get("stop_sequences")),
    };
    let model = body.get("model").and_then(Value::as_str).unwrap_or(ctx.name()).to_string();
    let id = format!("msg_{:024x}", random_seed());
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let (rx, cancel) = submit(ctx, p);
    if !stream {
        let (mut text, mut thinking, mut content) = (String::new(), String::new(), Vec::new());
        for ev in rx {
            match ev {
                Ev::Text(t) => text += &t,
                Ev::Thinking(t) => thinking += &t,
                Ev::ToolCall { name, args } => {
                    content.push(json!({"type": "tool_use", "id": tool_use_id(), "name": name, "input": args}))
                }
                Ev::Error(e) => return Err(anyhow!(e)),
                Ev::Done { reason, prompt_tokens, gen_tokens, cached, checkpoints, queue_s, loop_info, .. } => {
                    let mut blocks = Vec::new();
                    if show_thinking && !thinking.trim().is_empty() {
                        blocks.push(json!({"type": "thinking", "thinking": thinking.trim(), "signature": "inkwell"}));
                    }
                    if !text.trim().is_empty() || content.is_empty() {
                        blocks.push(json!({"type": "text", "text": text.trim()}));
                    }
                    blocks.extend(content);
                    let v = json!({"id": id, "type": "message", "role": "assistant", "model": model, "content": blocks,
                        "stop_reason": anthropic_stop(reason), "stop_sequence": Value::Null,
                        "usage": {"input_tokens": prompt_tokens - cached, "cache_read_input_tokens": cached,
                                  "cache_creation_input_tokens": 0, "output_tokens": gen_tokens, "inkwell_checkpoints": checkpoints, "inkwell_stop_reason": reason, "inkwell_queue_s": queue_s, "inkwell_loop": loop_info}});
                    let data = serde_json::to_vec(&v)?;
                    return Ok(tiny_http::Response::new(
                        200.into(),
                        vec![header("Content-Type", "application/json")],
                        Box::new(std::io::Cursor::new(data)) as Box<dyn Read + Send>,
                        None,
                        None,
                    ));
                }
            }
        }
        return Err(anyhow!("no result"));
    }
    // SSE: message_start, then one content block per run of thinking / text / tool call, message_delta, message_stop
    let (btx, brx) = channel::<Vec<u8>>();
    std::thread::spawn(move || {
        let ev = |name: &str, v: Value| format!("event: {name}\ndata: {v}\n\n").into_bytes();
        let start = json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": Value::Null, "stop_sequence": Value::Null,
            "usage": {"input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 0}}});
        let mut out = ev("message_start", start);
        out.extend(ev("ping", json!({"type": "ping"})));
        if btx.send(out).is_err() {
            return;
        }
        // open block: 0 none, 1 thinking, 2 text
        let (mut open, mut index) = (0u8, 0usize);
        let close = |open: &mut u8, index: &mut usize, out: &mut Vec<u8>| {
            if *open == 1 {
                out.extend(ev("content_block_delta", json!({"type": "content_block_delta", "index": *index,
                    "delta": {"type": "signature_delta", "signature": "inkwell"}})));
            }
            if *open != 0 {
                out.extend(ev("content_block_stop", json!({"type": "content_block_stop", "index": *index})));
                *index += 1;
                *open = 0;
            }
        };
        let mut any_text = false;
        for e in rx {
            let mut out = Vec::new();
            match e {
                Ev::Thinking(t) if show_thinking => {
                    if open != 1 {
                        close(&mut open, &mut index, &mut out);
                        out.extend(ev("content_block_start", json!({"type": "content_block_start", "index": index,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""}})));
                        open = 1;
                    }
                    out.extend(ev("content_block_delta", json!({"type": "content_block_delta", "index": index,
                        "delta": {"type": "thinking_delta", "thinking": t}})));
                }
                Ev::Thinking(_) => {}
                Ev::Text(t) => {
                    // the model often starts its answer with blank lines: do not open a block for them
                    if open != 2 && t.trim().is_empty() {
                        continue;
                    }
                    if open != 2 {
                        close(&mut open, &mut index, &mut out);
                        out.extend(ev("content_block_start", json!({"type": "content_block_start", "index": index,
                            "content_block": {"type": "text", "text": ""}})));
                        open = 2;
                    }
                    any_text = true;
                    out.extend(ev("content_block_delta", json!({"type": "content_block_delta", "index": index,
                        "delta": {"type": "text_delta", "text": t}})));
                }
                Ev::ToolCall { name, args } => {
                    close(&mut open, &mut index, &mut out);
                    out.extend(ev("content_block_start", json!({"type": "content_block_start", "index": index,
                        "content_block": {"type": "tool_use", "id": tool_use_id(), "name": name, "input": {}}})));
                    out.extend(ev("content_block_delta", json!({"type": "content_block_delta", "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": serde_json::to_string(&args).unwrap_or_default()}})));
                    out.extend(ev("content_block_stop", json!({"type": "content_block_stop", "index": index})));
                    index += 1;
                    any_text = true;
                }
                Ev::Done { reason, prompt_tokens, gen_tokens, cached, checkpoints, queue_s, loop_info, .. } => {
                    close(&mut open, &mut index, &mut out);
                    if !any_text {
                        // an empty answer is still one (empty) text block
                        out.extend(ev("content_block_start", json!({"type": "content_block_start", "index": index,
                            "content_block": {"type": "text", "text": ""}})));
                        out.extend(ev("content_block_stop", json!({"type": "content_block_stop", "index": index})));
                    }
                    out.extend(ev("message_delta", json!({"type": "message_delta",
                        "delta": {"stop_reason": anthropic_stop(reason), "stop_sequence": Value::Null},
                        "usage": {"input_tokens": prompt_tokens - cached, "cache_read_input_tokens": cached,
                                  "cache_creation_input_tokens": 0, "output_tokens": gen_tokens, "inkwell_checkpoints": checkpoints, "inkwell_stop_reason": reason, "inkwell_queue_s": queue_s, "inkwell_loop": loop_info}})));
                    out.extend(ev("message_stop", json!({"type": "message_stop"})));
                }
                Ev::Error(msg) => {
                    out.extend(ev("error", json!({"type": "error", "error": {"type": "api_error", "message": msg}})));
                }
            }
            if !out.is_empty() && btx.send(out).is_err() {
                break;
            }
        }
    });
    let reader = ChanReader { rx: brx, buf: Vec::new(), pos: 0, cancel };
    let hs = vec![header("Content-Type", "text/event-stream"), header("Cache-Control", "no-cache")];
    Ok(tiny_http::Response::new(200.into(), hs, Box::new(reader) as Box<dyn Read + Send>, None, None))
}

/// Ollama /api/chat and /api/generate
fn ollama(
    ctx: &Ctx,
    body: &Value,
    generate: bool,
    session: Option<String>,
) -> Result<tiny_http::Response<Box<dyn Read + Send>>> {
    let model_name = ctx.name();
    let opts = body.get("options").cloned().unwrap_or(json!({}));
    let think = body.get("think");
    let effort = match think {
        Some(Value::Bool(false)) => 0.0,
        Some(v @ Value::String(_)) => effort_value(Some(v), ctx.default_effort),
        _ => ctx.default_effort,
    };
    let show_thinking = !matches!(think, Some(Value::Bool(false)));
    let raw = generate && body.get("raw").and_then(Value::as_bool).unwrap_or(false);
    let (prompt, marks) = if generate {
        if raw {
            (body.get("prompt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(), Vec::new())
        } else {
            let mut msgs = Vec::new();
            if let Some(sys) = body.get("system").and_then(Value::as_str) {
                msgs.push(json!({"role": "system", "content": sys}));
            }
            msgs.push(json!({"role": "user", "content": body.get("prompt").and_then(Value::as_str).unwrap_or("")}));
            (ctx.render(&msgs, None, effort)?.0, Vec::new())
        }
    } else {
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("missing messages"))?;
        ctx.render(
            messages,
            body.get("tools").and_then(Value::as_array),
            effort,
        )?
    };
    let num_predict = opts
        .get("num_predict")
        .and_then(Value::as_i64)
        .unwrap_or(-1);
    let p = Params {
        prompt,
        marks,
        loop_guard: request_loop_guard(ctx, body),
        session: session.clone(),
        model: body.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
        max_tokens: if num_predict > 0 {
            num_predict as usize
        } else {
            ctx.max_tokens_default
        },
        temp: opts
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32,
        top_p: opts.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        effort: (!raw).then_some(effort),
        seed: opts
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or_else(random_seed),
        stop: stop_list(opts.get("stop")),
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(true);
    let (rx, cancel) = submit(ctx, p);
    let line = move |content: &str, thinking: &str, calls: &[Value], done: Option<&Ev>| -> Value {
        let mut v =
            json!({"model": model_name, "created_at": rfc3339_now(), "done": done.is_some()});
        if generate {
            v["response"] = json!(content);
            if !thinking.is_empty() {
                v["thinking"] = json!(thinking);
            }
        } else {
            let mut m = json!({"role": "assistant", "content": content});
            if !thinking.is_empty() {
                m["thinking"] = json!(thinking);
            }
            if !calls.is_empty() {
                m["tool_calls"] = json!(calls);
            }
            v["message"] = m;
        }
        if let Some(Ev::Done {
            reason,
            prompt_tokens,
            gen_tokens,
            prefill_s,
            decode_s,
            checkpoints,
            queue_s,
            loop_info,
            ..
        }) = done
        {
            let ns = |s: f64| (s * 1e9) as u64;
            v["done_reason"] = json!(match *reason {
                "tool_calls" => "stop",
                r => openai_reason(r),
            });
            v["total_duration"] = json!(ns(prefill_s + decode_s));
            v["load_duration"] = json!(0);
            v["prompt_eval_count"] = json!(prompt_tokens);
            v["inkwell_checkpoints"] = json!(checkpoints);
            v["inkwell_stop_reason"] = json!(reason);
            v["inkwell_queue_s"] = json!(queue_s);
            v["inkwell_loop"] = loop_info.clone();
            v["prompt_eval_duration"] = json!(ns(*prefill_s));
            v["eval_count"] = json!(gen_tokens);
            v["eval_duration"] = json!(ns(*decode_s));
        }
        v
    };
    if !stream {
        let (mut text, mut thinking, mut calls) = (String::new(), String::new(), Vec::new());
        let mut done = None;
        for ev in rx {
            match ev {
                Ev::Text(t) => text += &t,
                Ev::Thinking(t) => thinking += &t,
                Ev::ToolCall { name, args } => {
                    calls.push(json!({"function": {"name": name, "arguments": args}}))
                }
                Ev::Done { .. } => done = Some(ev),
                Ev::Error(e) => return Err(anyhow!(e)),
            }
        }
        if !show_thinking {
            thinking.clear();
        }
        let v = line(text.trim(), thinking.trim(), &calls, done.as_ref());
        let data = serde_json::to_vec(&v)?;
        return Ok(tiny_http::Response::new(
            200.into(),
            vec![header("Content-Type", "application/json")],
            Box::new(std::io::Cursor::new(data)) as Box<dyn Read + Send>,
            None,
            None,
        ));
    }
    let (btx, brx) = channel::<Vec<u8>>();
    std::thread::spawn(move || {
        for ev in rx {
            let v = match &ev {
                Ev::Text(t) => line(t, "", &[], None),
                Ev::Thinking(t) => {
                    if !show_thinking {
                        continue;
                    }
                    line("", t, &[], None)
                }
                Ev::ToolCall { name, args } => line(
                    "",
                    "",
                    &[json!({"function": {"name": name, "arguments": args}})],
                    None,
                ),
                Ev::Done { .. } => line("", "", &[], Some(&ev)),
                Ev::Error(e) => json!({"error": e}),
            };
            if btx.send(format!("{v}\n").into_bytes()).is_err() {
                break;
            }
        }
    });
    let reader = ChanReader {
        rx: brx,
        buf: Vec::new(),
        pos: 0,
        cancel,
    };
    Ok(tiny_http::Response::new(
        200.into(),
        vec![header("Content-Type", "application/x-ndjson")],
        Box::new(reader) as Box<dyn Read + Send>,
        None,
        None,
    ))
}

fn model_info(ctx: &Ctx, g: &Gguf) -> Value {
    let size = g.mmap.len();
    if ctx.family == Family::Nano {
        return json!({
            "name": format!("{}:latest", n5::NAME), "model": format!("{}:latest", n5::NAME),
            "modified_at": rfc3339_now(), "size": ctx.weights_bytes, "digest": "mistral5",
            "details": {"format": "gguf", "family": "nemochonk", "families": ["nemochonk"], "parameter_size": "95B-A7B",
                        "quantization_level": "MXFP4"}
        });
    }
    if ctx.family == Family::Qwen4 {
        // the quantization of the file in use (llama.cpp file types; Unsloth's dynamic quants: UD-)
        let quant = match g.kv.get("general.file_type").and_then(|v| v.as_u64()) {
            Some(23) => "UD-IQ3_XXS".to_string(),
            Some(30) => "UD-IQ4_XS".to_string(),
            Some(n) => format!("file type {n}"),
            None => "unknown".to_string(),
        };
        return json!({
            "name": format!("{}:latest", q4::NAME), "model": format!("{}:latest", q4::NAME),
            "modified_at": rfc3339_now(), "size": ctx.weights_bytes, "digest": "qwen4",
            "details": {"format": "gguf", "family": "qwen4exp", "families": ["qwen4exp"], "parameter_size": "35B-A3B",
                        "quantization_level": quant}
        });
    }
    json!({
        "name": format!("{MODEL_NAME}:latest"), "model": format!("{MODEL_NAME}:latest"),
        "modified_at": rfc3339_now(), "size": size, "digest": "inkling",
        "details": {"format": "gguf", "family": "inkling2", "families": ["inkling2"], "parameter_size": "26.4B",
                    "quantization_level": "UD-IQ3_XXS"}
    })
}

/// The value of a request header.
/// The logical session named by the client (`X-Inkwell-Session`): a project name, 1-64 letters, digits, `.`, `_` or `-`.
fn session_name(req: &tiny_http::Request) -> Result<Option<String>> {
    let Some(v) = req_header(req, "X-Inkwell-Session") else { return Ok(None) };
    let v = v.trim();
    if v.is_empty() {
        return Ok(None);
    }
    if v.len() > 64 || !v.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')) {
        return Err(anyhow!("X-Inkwell-Session: 1-64 letters, digits, '.', '_' or '-'"));
    }
    Ok(Some(v.to_string()))
}

fn req_header(req: &tiny_http::Request, k: &str) -> Option<String> {
    req.headers().iter().find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(k)).map(|h| h.value.as_str().to_string())
}

/// One of the MAX_OPEN places for the requests that are being answered; dropped, it is free again.
struct Open(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for Open {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// `slot`: the place this request holds among the open ones. A request that is refused gives it back before it is
/// answered: tiny_http reads the body the client declared when the request is dropped, at the pace of the client,
/// and a client that was refused must not keep a place for that time.
fn handle(ctx: &Ctx, g: &Gguf, mut req: tiny_http::Request, slot: Open) {
    let method = req.method().clone();
    let url = req.url().split('?').next().unwrap_or("").to_string();
    let query = req.url().split_once('?').map(|(_, q)| q.to_string()).unwrap_or_default();
    let origin = req_header(&req, "Origin");
    let session_hdr = session_name(&req).map_err(|e| e.to_string());
    let sess_hdr = || session_hdr.clone().map_err(|e| anyhow!(e));
    {
        use crate::access::Verdict;
        use tiny_http::Method::{Get, Options};
        let public = matches!(method, Options)
            || (matches!(method, Get) && matches!(url.as_str(), "/" | "/index.html" | "/console" | "/console.html"));
        // a request forwarded by a proxy or a tunnel on this machine is not a local one
        let peer_loopback = req.remote_addr().is_some_and(|a| a.ip().is_loopback())
            && !crate::access::forwarded(req.headers().iter().map(|h| h.field.as_str().as_str()));
        let verdict = ctx.access.check(
            public,
            peer_loopback,
            req_header(&req, "Host").as_deref(),
            origin.as_deref(),
            req_header(&req, "Authorization").as_deref(),
            req_header(&req, "x-api-key").as_deref(),
        );
        let refuse = |req: tiny_http::Request, slot: Open, code: u16, msg: &str, origin: Option<&str>| {
            let mut r = json_response(code, &json!({"error": {"message": msg, "type": "invalid_request_error"}}));
            if code == 401 {
                r.add_header(header("WWW-Authenticate", "Bearer"));
            }
            drop(slot);
            let _ = req.respond(cors(r, origin));
        };
        match verdict {
            Verdict::Allow => {}
            // a refused Origin gets no CORS header: the page cannot even read why
            Verdict::Forbidden(why) => return refuse(req, slot, 403, why, None),
            Verdict::Unauthorized => {
                return refuse(req, slot, 401, "API key required: send 'Authorization: Bearer KEY' or 'x-api-key: KEY'", origin.as_deref());
            }
        }
        if req.body_length().is_some_and(|n| n > ctx.access.max_body) {
            return refuse(req, slot, 413, "request body too large (see --max-body-mb)", origin.as_deref());
        }
        // the pages and the preflight are answered without key: no body is read for them
        if public && (req.body_length().is_some_and(|n| n > 0) || req_header(&req, "Transfer-Encoding").is_some()) {
            return refuse(req, slot, 400, "this request takes no body", origin.as_deref());
        }
    }
    let mut raw = Vec::new();
    let _ = req.as_reader().take(ctx.access.max_body as u64 + 1).read_to_end(&mut raw);
    if raw.len() > ctx.access.max_body {
        drop(slot);
        let r = json_response(413, &json!({"error": {"message": "request body too large (see --max-body-mb)", "type": "invalid_request_error"}}));
        let _ = req.respond(cors(r, origin.as_deref()));
        return;
    }
    let body = String::from_utf8_lossy(&raw).into_owned();
    let parse = || serde_json::from_str::<Value>(if body.trim().is_empty() { "{}" } else { &body });
    use tiny_http::Method::*;
    let res: Result<tiny_http::Response<Box<dyn Read + Send>>> = (|| {
        let boxed = |r: tiny_http::Response<std::io::Cursor<Vec<u8>>>| {
            let (code, hs) = (r.status_code(), r.headers().to_vec());
            let mut data = Vec::new();
            let _ = r.into_reader().read_to_end(&mut data);
            tiny_http::Response::new(
                code,
                hs,
                Box::new(std::io::Cursor::new(data)) as Box<dyn Read + Send>,
                None,
                None,
            )
        };
        Ok(match (&method, url.as_str()) {
            (Options, _) => boxed(tiny_http::Response::from_data(Vec::new())),
            (Get, "/") | (Get, "/index.html") => {
                let mut r = tiny_http::Response::from_data(GUI_HTML.as_bytes().to_vec());
                r.add_header(header("Content-Type", "text/html; charset=utf-8"));
                boxed(r)
            }
            (Get, "/console") | (Get, "/console.html") => {
                let mut r = tiny_http::Response::from_data(CONSOLE_HTML.as_bytes().to_vec());
                r.add_header(header("Content-Type", "text/html; charset=utf-8"));
                boxed(r)
            }
            (Get, "/v1/inkwell/telemetry") | (Get, "/api/inkwell/telemetry") => {
                let since = query
                    .split('&')
                    .find_map(|kv| kv.strip_prefix("since="))
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                boxed(json_response(200, &crate::telemetry::snapshot(since)))
            }
            (Post, "/v1/inkwell/console") | (Post, "/api/inkwell/console") => boxed(json_response(200, &crate::telemetry::configure(&parse()?))),
            (Get, "/health") => boxed(json_response(200, &json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")}))),
            (Get, "/v1/inkwell/profile") | (Get, "/api/inkwell/profile") => {
                let mut v = ctx.status.lock().unwrap().clone();
                v["version"] = json!(env!("CARGO_PKG_VERSION"));
                v["measured"] = ctx.profile.clone();
                v["hints"] = match ctx.family {
                    Family::Qwen4 => q4::hints(),
                    Family::Nano => n5::hints(),
                    Family::Inkling => harness_hints(),
                };
                v["side_branches"] = json!(true);
                v["checkpoints"] = json!({"request": "cache_control on a message, content block or tool", "max_per_request": MAX_MARKS,
                                          "kept_in_memory": match ctx.family { Family::Qwen4 => q4::MAX_SNAPS, Family::Nano => n5::MAX_SNAPS, Family::Inkling => MAX_MEM_CKPTS }, "reported_in": "usage.inkwell_checkpoints"});
                v["models"] = if ctx.single() { json!({"auto": ctx.name()}) } else { json!({"auto": MODEL_NAME, "fast": format!("{MODEL_NAME}-fast"), "precise": format!("{MODEL_NAME}-precise"),
                                     "ultra_fast": format!("{MODEL_NAME}-ultra-fast")}) };
                boxed(json_response(200, &v))
            }
            (Get, "/v1/models") if ctx.single() => {
                let mut data = vec![json!({"id": ctx.name(), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.max_ctx})];
                if ctx.lora {
                    data.push(json!({"id": format!("{}-uncensored", ctx.name()), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.max_ctx}));
                }
                boxed(json_response(200, &json!({"object": "list", "data": data})))
            }
            (Get, "/v1/models") => {
                let mut data = vec![
                    json!({"id": MODEL_NAME, "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.contexts.auto}),
                    json!({"id": format!("{MODEL_NAME}-fast"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.contexts.fast}),
                    json!({"id": format!("{MODEL_NAME}-precise"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.contexts.precise}),
                    json!({"id": format!("{MODEL_NAME}-ultra-fast"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.contexts.ultra}),
                ];
                if crate::lora::get().is_some() {
                    data.push(json!({"id": format!("{MODEL_NAME}-uncensored"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.contexts.auto}));
                }
                boxed(json_response(200, &json!({"object": "list", "data": data})))
            }
            (Post, "/v1/chat/completions") => openai_chat(ctx, &parse()?, sess_hdr()?)?,
            (Post, "/v1/messages") => anthropic_messages(ctx, &parse()?, sess_hdr()?)?,
            (Post, "/v1/messages/count_tokens") => boxed(json_response(200, &anthropic_count(ctx, g, &parse()?)?)),
            (Get, "/api/version") => boxed(json_response(200, &json!({"version": "0.13.0"}))),
            (Get, "/api/tags") if ctx.single() => {
                let mut list = vec![model_info(ctx, g)];
                if ctx.lora {
                    let mut u = model_info(ctx, g);
                    u["name"] = json!(format!("{}-uncensored:latest", ctx.name()));
                    u["model"] = u["name"].clone();
                    list.push(u);
                }
                boxed(json_response(200, &json!({"models": list})))
            }
            (Get, "/api/tags") => {
                let mut fast = model_info(ctx, g);
                fast["name"] = json!(format!("{MODEL_NAME}-fast:latest"));
                fast["model"] = fast["name"].clone();
                let mut precise = model_info(ctx, g);
                precise["name"] = json!(format!("{MODEL_NAME}-precise:latest"));
                precise["model"] = precise["name"].clone();
                precise["details"]["quantization_level"] = json!("UD-Q4_K_XL");
                boxed(json_response(200, &json!({"models": [model_info(ctx, g), fast, precise]})))
            }
            (Get, "/api/ps") => boxed(json_response(200, &json!({"models": [model_info(ctx, g)]}))),
            (Post, "/api/show") => {
                let mut v = model_info(ctx, g);
                v["capabilities"] = json!(["completion", "tools", "thinking"]);
                v["model_info"] = match ctx.family {
                    Family::Inkling => json!({"general.architecture": "inkling2", "inkling2.context_length": ctx.max_ctx}),
                    Family::Qwen4 => json!({"general.architecture": "qwen4exp", "qwen4exp.context_length": ctx.max_ctx}),
                    Family::Nano => json!({"general.architecture": "nemochonk", "nemochonk.context_length": ctx.max_ctx}),
                };
                boxed(json_response(200, &v))
            }
            (Get, "/v1/inkwell/sessions") => {
                let Some((idx, keep)) = &ctx.sessions else { return Ok(boxed(json_response(404, &json!({"error": "no disk cache (--kv-cache-gb 0)"})))) };
                let active = ctx.status.lock().unwrap().get("session").and_then(Value::as_str).map(String::from);
                let tokens_of = |f: &str| f.strip_suffix(".inkv").and_then(|s| s.rsplit('-').next()).and_then(|n| n.parse().ok());
                let list = crate::sessions::listing(&idx.lock().unwrap(), &tokens_of, active.as_deref(), *keep);
                boxed(json_response(200, &json!({"object": "list", "data": list, "keep": keep, "active": active,
                    "note": "one user: sessions keep the projects of one person apart, they do not isolate people"})))
            }
            (m, u) if u.starts_with("/v1/inkwell/sessions/") => {
                let Some((idx, _)) = &ctx.sessions else { return Ok(boxed(json_response(404, &json!({"error": "no disk cache (--kv-cache-gb 0)"})))) };
                let rest = &u["/v1/inkwell/sessions/".len()..];
                let (name, action) = rest.split_once('/').unwrap_or((rest, ""));
                if !crate::sessions::valid_name(name) {
                    return Ok(boxed(json_response(400, &json!({"error": "session name: 1-64 letters, digits, '.', '_' or '-'"}))));
                }
                match (m, action) {
                    (Post, "pin") => {
                        let pinned = parse()?.get("pinned").and_then(Value::as_bool).unwrap_or(true);
                        let mut i = idx.lock().unwrap();
                        if !i.map.contains_key(name) {
                            return Ok(boxed(json_response(404, &json!({"error": format!("no session {name}")}))));
                        }
                        i.map.get_mut(name).unwrap().pinned = pinned;
                        i.save();
                        boxed(json_response(200, &json!({"name": name, "pinned": pinned})))
                    }
                    (Delete, "") => {
                        let mut i = idx.lock().unwrap();
                        let files = i.forget(name);
                        let dir = i.dir().to_path_buf();
                        let deleted = files.iter().filter(|f| std::fs::remove_file(dir.join(f)).is_ok()).count();
                        i.dirty = true;
                        i.save();
                        boxed(json_response(200, &json!({"name": name, "files_deleted": deleted})))
                    }
                    (Post, "suspend") => {
                        let (tx, rx) = channel();
                        let job = Job { prompt: String::new(), model: String::new(), max_tokens: 0, temp: 1.0, top_p: 1.0, effort: None, seed: 0,
                            stop: Vec::new(), marks: Vec::new(), loop_guard: None, session: Some(name.to_string()), suspend_only: true,
                            queued: Instant::now(), tx, cancel: Arc::new(AtomicBool::new(false)) };
                        let _ = ctx.jobs.lock().unwrap().send(job);
                        let msg = match rx.recv() {
                            Ok(Ev::Text(t)) => t,
                            _ => "no answer from the engine".to_string(),
                        };
                        boxed(json_response(200, &json!({"name": name, "result": msg})))
                    }
                    _ => boxed(json_response(404, &json!({"error": format!("not found: {url}")}))),
                }
            }
            (Post, "/api/chat") => ollama(ctx, &parse()?, false, sess_hdr()?)?,
            (Post, "/api/generate") => ollama(ctx, &parse()?, true, sess_hdr()?)?,
            _ => boxed(json_response(
                404,
                &json!({"error": format!("not found: {url}")}),
            )),
        })
    })();
    let r = match res {
        Ok(r) => r,
        Err(e) => {
            let data =
                serde_json::to_vec(&json!({"type": "error", "error": {"type": "invalid_request_error", "message": format!("{e:#}")}})).unwrap();
            tiny_http::Response::new(
                400.into(),
                vec![header("Content-Type", "application/json")],
                Box::new(std::io::Cursor::new(data)) as Box<dyn Read + Send>,
                None,
                None,
            )
        }
    };
    let streaming = r.headers().iter().any(|h| {
        h.field.equiv("Content-Type") && matches!(h.value.as_str(), "text/event-stream" | "application/x-ndjson")
    });
    if streaming {
        stream_response(req, r, origin.as_deref());
        return;
    }
    let _ = req.respond(cors(r, origin.as_deref()));
}

/// A streamed answer (SSE or NDJSON), every event sent the moment it is produced. tiny_http's own chunked writer
/// keeps 8 KB before it sends anything and never flushes in between, so a short stream reached the client only at
/// its end (an Anthropic stream with hidden reasoning: nothing for the whole reasoning, then everything at once).
/// Here the chunks are written by hand, one per event, each followed by a flush; the terminating chunk keeps the
/// connection usable for the next request.
fn stream_response(req: tiny_http::Request, r: tiny_http::Response<Box<dyn Read + Send>>, origin: Option<&str>) {
    use std::io::Write;
    let code = r.status_code().0;
    let mut head = format!("HTTP/1.1 {code} OK\r\n");
    for h in r.headers() {
        head += &format!("{}: {}\r\n", h.field, h.value);
    }
    if let Some(o) = origin {
        head += &format!(
            "Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: {CORS_HEADERS}\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
        );
    }
    head += "Transfer-Encoding: chunked\r\n\r\n";
    let mut reader = r.into_reader();
    let mut w = req.into_writer();
    if w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_err() {
        return;
    }
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        let ok = w
            .write_all(format!("{n:x}\r\n").as_bytes())
            .and_then(|_| w.write_all(&buf[..n]))
            .and_then(|_| w.write_all(b"\r\n"))
            .and_then(|_| w.flush());
        if ok.is_err() {
            // the client went away: dropping the reader cancels the generation
            return;
        }
    }
    let _ = w.write_all(b"0\r\n\r\n").and_then(|_| w.flush());
}

/// The accept loop: one thread per request, at most MAX_OPEN open at once (the others get a 503).
fn accept_loop(server: &tiny_http::Server, ctx: Arc<Ctx>, g: &'static Gguf) {
    // every request holds a thread until it is answered (most of them wait for the GPU): at most MAX_OPEN at once
    let open = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for req in server.incoming_requests() {
        if open.fetch_add(1, Ordering::SeqCst) >= crate::access::MAX_OPEN {
            open.fetch_sub(1, Ordering::SeqCst);
            let mut r = json_response(503, &json!({"error": {"message": "too many open requests, retry later", "type": "server_busy"}}));
            r.add_header(header("Retry-After", "5"));
            // a request with a body is answered in a thread of its own: tiny_http reads the declared body when the
            // request is dropped, and a client that never sends it would stop this loop
            if req.body_length().is_some_and(|n| n > 0) || req_header(&req, "Transfer-Encoding").is_some() {
                let _ = std::thread::Builder::new().spawn(move || {
                    let _ = req.respond(r);
                });
            } else {
                let _ = req.respond(r);
            }
            continue;
        }
        let ctx = ctx.clone();
        let slot = Open(open.clone());
        std::thread::spawn(move || handle(&ctx, g, req, slot));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn serve(
    models: Models,
    host: &str,
    port: u16,
    effort: f32,
    disk: Option<DiskConf>,
    profile_path: std::path::PathBuf,
    max_tokens_default: usize,
    loop_guard: Option<LoopConfig>,
    access: crate::access::Access,
) -> Result<()> {
    let (jtx, jrx) = channel::<Job>();
    let (rtx, rrx) = channel();
    let g = models.fast;
    // the largest context among the modes that can really be loaded (a fast model that does not fit, or a missing
    // precise model, must not announce its context to the clients)
    let ctx_len = (if models.fast_ok { models.ctx_fast } else { 0 })
        .max(if models.precise.is_some() { models.ctx_precise } else { 0 })
        .max(if models.ultra.is_some() { models.ctx_ultra } else { 0 });
    let has_precise = models.precise.is_some();
    let contexts = models.contexts();
    let status = Arc::new(Mutex::new(json!({
        "policy": models.policy,
        "contexts": {"fast": if models.fast_ok { json!(models.ctx_fast) } else { Value::Null },
                     "precise": if models.precise.is_some() { json!(models.ctx_precise) } else { Value::Null },
                     "ultra_fast": if models.ultra.is_some() { json!(models.ctx_ultra) } else { Value::Null }},
        "kv": std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into()),
        "vram": models.vram,
    })));
    let status_w = status.clone();
    let profile: Value = std::fs::read_to_string(&profile_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    let index = disk.as_ref().map(|d| {
        let _ = std::fs::create_dir_all(&d.dir);
        Arc::new(Mutex::new(crate::sessions::Index::load(&d.dir)))
    });
    let sessions = index.clone().zip(disk.as_ref().map(|d| d.keep));
    std::thread::spawn(move || worker(models, jrx, rtx, disk, index, status_w));
    rrx.recv()?.map_err(|e| anyhow!(e))?;
    let _ = has_precise;
    let server = tiny_http::Server::http((host, port)).map_err(|e| anyhow!("{e}"))?;
    let ctx = Arc::new(Ctx {
        family: Family::Inkling,
        lora: crate::lora::get().is_some(),
        weights_bytes: g.mmap.len(),
        jobs: Mutex::new(jtx),
        default_effort: effort,
        max_ctx: ctx_len,
        contexts,
        max_tokens_default: max_tokens_default.min(ctx_len),
        loop_guard,
        status,
        profile,
        access,
        sessions,
    });
    let auth = match (ctx.access.has_key(), ctx.access.local_is_open()) {
        (false, _) => "",
        (true, false) => ", API key required",
        (true, true) => ", API key required from other machines",
    };
    eprintln!("inkwell listening on http://{host}:{port}  (GUI: /  OpenAI: /v1  Ollama: /api{auth})");
    accept_loop(&server, ctx, g);
    Ok(())
}

/// `serve` for Qwen4: the same HTTP side, the Qwen4 worker (server_qwen4.rs).
#[allow(clippy::too_many_arguments)]
pub fn serve_q4(
    models: Q4Models,
    host: &str,
    port: u16,
    effort: f32,
    profile_path: std::path::PathBuf,
    max_tokens_default: usize,
    loop_guard: Option<LoopConfig>,
    access: crate::access::Access,
) -> Result<()> {
    let (jtx, jrx) = channel::<Job>();
    let (rtx, rrx) = channel();
    let g = models.files.meta();
    let ctx_len = models.ctx;
    let lora = models.lora.is_some();
    let weights_bytes = models.files.bytes();
    let status = Arc::new(Mutex::new(json!({
        "policy": "qwen4",
        "contexts": {"qwen4": ctx_len},
        "kv": std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into()),
    })));
    let status_w = status.clone();
    let profile: Value = std::fs::read_to_string(&profile_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    std::thread::spawn(move || q4::worker(models, jrx, rtx, status_w));
    rrx.recv()?.map_err(|e| anyhow!(e))?;
    let server = tiny_http::Server::http((host, port)).map_err(|e| anyhow!("{e}"))?;
    let ctx = Arc::new(Ctx {
        family: Family::Qwen4,
        lora,
        weights_bytes,
        jobs: Mutex::new(jtx),
        default_effort: effort,
        max_ctx: ctx_len,
        contexts: ModelContexts { auto: ctx_len, fast: ctx_len, precise: ctx_len, ultra: ctx_len },
        max_tokens_default: max_tokens_default.min(ctx_len),
        loop_guard,
        status,
        profile,
        access,
        sessions: None,
    });
    let auth = match (ctx.access.has_key(), ctx.access.local_is_open()) {
        (false, _) => "",
        (true, false) => ", API key required",
        (true, true) => ", API key required from other machines",
    };
    eprintln!("inkwell (qwen4) listening on http://{host}:{port}  (GUI: /  OpenAI: /v1  Anthropic: /v1/messages  Ollama: /api{auth})");
    accept_loop(&server, ctx, g);
    Ok(())
}

/// `serve` for Mistral 5 Nano: the same HTTP side, the Nano worker (server_mistral5.rs).
#[allow(clippy::too_many_arguments)]
pub fn serve_n5(
    models: N5Models,
    host: &str,
    port: u16,
    effort: f32,
    profile_path: std::path::PathBuf,
    max_tokens_default: usize,
    loop_guard: Option<LoopConfig>,
    access: crate::access::Access,
) -> Result<()> {
    let (jtx, jrx) = channel::<Job>();
    let (rtx, rrx) = channel();
    let g = models.files.meta();
    let ctx_len = models.ctx;
    let weights_bytes = models.files.bytes();
    let lora = models.lora.is_some();
    let status = Arc::new(Mutex::new(json!({
        "policy": "mistral5",
        "contexts": {"mistral5": ctx_len},
        "kv": std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into()),
    })));
    let status_w = status.clone();
    let profile: Value = std::fs::read_to_string(&profile_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    std::thread::spawn(move || n5::worker(models, jrx, rtx, status_w));
    rrx.recv()?.map_err(|e| anyhow!(e))?;
    let server = tiny_http::Server::http((host, port)).map_err(|e| anyhow!("{e}"))?;
    let ctx = Arc::new(Ctx {
        family: Family::Nano,
        lora,
        weights_bytes,
        jobs: Mutex::new(jtx),
        default_effort: effort,
        max_ctx: ctx_len,
        contexts: ModelContexts { auto: ctx_len, fast: ctx_len, precise: ctx_len, ultra: ctx_len },
        max_tokens_default: max_tokens_default.min(ctx_len),
        loop_guard,
        status,
        profile,
        access,
        sessions: None,
    });
    let auth = match (ctx.access.has_key(), ctx.access.local_is_open()) {
        (false, _) => "",
        (true, false) => ", API key required",
        (true, true) => ", API key required from other machines",
    };
    eprintln!("inkwell (mistral5) listening on http://{host}:{port}  (GUI: /  OpenAI: /v1  Anthropic: /v1/messages  Ollama: /api{auth})");
    accept_loop(&server, ctx, g);
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn models_report_the_context_of_their_mode() {
        // a 24 GB Mac: fast 131072 loaded, ultra-fast could take 262144, no precise file
        let c = model_contexts("auto", true, false, true, 131072, 65536, 262144);
        assert_eq!(c, ModelContexts { auto: 131072, fast: 131072, precise: 131072, ultra: 262144 });
        // a 16 GB card: the fast weights do not fit, the ultra-fast ones run for every name but precise
        let c = model_contexts("auto", false, true, true, 204800, 65536, 74752);
        assert_eq!(c, ModelContexts { auto: 74752, fast: 74752, precise: 65536, ultra: 74752 });
        // policy fast: the auto name is the fast one
        let c = model_contexts("fast", true, true, true, 156672, 65536, 262144);
        assert_eq!(c.auto, 156672);
    }

    /// A streamed answer reaches the client event by event (not when the stream ends), and the connection stays
    /// usable for a second request.
    #[test]
    fn stream_events_arrive_as_they_are_made() {
        use std::io::{BufRead, BufReader, Write};
        use std::time::{Duration, Instant};
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let port = server.server_addr().to_ip().unwrap().port();
        std::thread::spawn(move || {
            for _ in 0..2 {
                let req = server.recv().unwrap();
                let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
                std::thread::spawn(move || {
                    tx.send(b"event: a\n\n".to_vec()).unwrap();
                    std::thread::sleep(Duration::from_millis(800));
                    tx.send(b"event: b\n\n".to_vec()).unwrap();
                });
                let reader = ChanReader { rx, buf: Vec::new(), pos: 0, cancel: Arc::new(AtomicBool::new(false)) };
                let hs = vec![header("Content-Type", "text/event-stream")];
                let r = tiny_http::Response::new(200.into(), hs, Box::new(reader) as Box<dyn Read + Send>, None, None);
                stream_response(req, r, None);
            }
        });
        let mut sock = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let mut rd = BufReader::new(sock.try_clone().unwrap());
        for round in 0..2 {
            let t0 = Instant::now();
            sock.write_all(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n").unwrap();
            let mut line = String::new();
            let mut first_event = None;
            let mut body = String::new();
            loop {
                line.clear();
                rd.read_line(&mut line).unwrap();
                if line.starts_with("event: a") && first_event.is_none() {
                    first_event = Some(t0.elapsed());
                }
                body += &line;
                if line == "0\r\n" {
                    rd.read_line(&mut line).unwrap();
                    break;
                }
            }
            let first = first_event.expect("no first event");
            assert!(first < Duration::from_millis(500), "round {round}: first event after {first:?}");
            assert!(body.contains("event: b"), "round {round}: {body}");
        }
    }

    use super::*;

    /// A Claude Code style request: system blocks, a tool, a tool_use turn and its tool_result.
    #[test]
    fn anthropic_request_renders_like_openai() {
        let body = json!({
            "model": "claude-sonnet-4-5", "max_tokens": 1024,
            "system": [{"type": "text", "text": "You are a coding agent."}],
            "tools": [{"name": "Read", "description": "Read a file",
                       "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                      {"type": "web_search_20250305", "name": "web_search"}],
            "thinking": {"type": "enabled", "budget_tokens": 2000},
            "messages": [
                {"role": "user", "content": "Read main.rs"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "I should read it.", "signature": "x"},
                    {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "main.rs"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "fn main() {}"}]},
                    {"type": "text", "text": "What does it do?"}]}
            ]
        });
        let (msgs, tools) = anthropic_to_openai(&body).unwrap();
        assert_eq!(tools.len(), 1, "server tools without a schema are dropped");
        let (effort, show) = anthropic_effort(&body, 0.7);
        assert!(show && (effort - 0.2).abs() < 1e-6);
        let a = render(&msgs, Some(&tools), effort).unwrap();
        let openai = json!([
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Read main.rs"},
            {"role": "assistant", "content": "", "reasoning_content": "I should read it.",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": "{\"path\":\"main.rs\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}"},
            {"role": "user", "content": "What does it do?"}
        ]);
        let otools = vec![json!({"type": "function", "function": {"name": "Read", "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})];
        let b = render(openai.as_array().unwrap(), Some(&otools), 0.2).unwrap();
        assert_eq!(a, b);
        assert!(a.contains("<|message_tool|>Read<|content_text|>fn main() {}"));
    }

    /// Fake vocabulary for the texts of a loop: 0 is a special token, the others are the letters a, b, c...
    fn texts(out: &[u32], first: usize, ngram: usize) -> (String, String) {
        loop_texts(out, first, ngram, |t| t == 0, |t| if t == 0 { b"<|x|>".to_vec() } else { vec![b'a' + t as u8 - 1] })
    }

    #[test]
    fn loop_texts_are_the_run_and_what_came_before_it() {
        // "zz" of the thinking, a special token, then the answer "abc" + "de" "de"
        assert_eq!(texts(&[26, 26, 0, 1, 2, 3, 4, 5, 4, 5], 7, 2), ("de".to_string(), "abc".to_string()));
        // a loop from the first token of the answer: nothing coherent before it, and not the thinking
        assert_eq!(texts(&[26, 26, 0, 4, 5, 4, 5], 4, 2), ("de".to_string(), String::new()));
    }

    #[test]
    fn last_coherent_is_at_most_200_characters() {
        let mut out = vec![1; 300];
        out.extend([2, 3, 2, 3]);
        assert_eq!(texts(&out, 301, 2), ("bc".to_string(), "a".repeat(200)));
        // a character split between two tokens is not cut in half
        let (_, before) = loop_texts(&[1, 2, 3, 9, 9], 4, 1, |_| false, |t| match t {
            1 => vec![0xa8], // the end of a character
            2 => vec![0xc3],
            3 => vec![0xa8],
            _ => b"x".to_vec(),
        });
        assert_eq!(before, "è");
    }

    #[test]
    fn effort_is_reported_with_its_name() {
        for n in ["none", "minimal", "low", "medium", "high", "max"] {
            assert_eq!(effort_label(effort_value(Some(&json!(n)), 0.5)), json!(n));
        }
        assert_eq!(effort_label(0.35), json!(0.35));
    }

    /// A change of session: a different name, or without a name a prompt that overwrites 2,048 tokens or more.
    #[test]
    fn session_switch() {
        let a = Some("book".to_string());
        let b = Some("firmware".to_string());
        let cached: Vec<u32> = (0..10_000).collect();
        let mut same = cached.clone();
        same.extend(10_000..10_500);
        let mut side = cached[..9_000].to_vec(); // a side request that branches 1,000 tokens before the end
        side.push(7);
        let other: Vec<u32> = (50_000..60_000).collect();
        assert!(!switches_session(&a, &a, &cached, &other), "same name: never a switch");
        assert!(switches_session(&a, &b, &cached, &same), "another name: always a switch");
        for (act, job) in [(&None, &None), (&a, &None), (&None, &a)] {
            assert!(!switches_session(act, job, &cached, &same));
            assert!(!switches_session(act, job, &cached, &side));
            assert!(switches_session(act, job, &cached, &other));
        }
        assert!(!switches_session(&None, &None, &[], &other), "nothing in VRAM");
    }

    /// cache_control marks: after the k-th <|end_message|>, plus one token after an assistant message.
    #[test]
    fn cache_control_marks() {
        let msgs = json!([
            {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": [{"type": "text", "text": "doc", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "answer", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": "next"}
        ]);
        let (s, marks) = render_marked(msgs.as_array().unwrap(), None, 0.0).unwrap();
        assert_eq!(marks, vec![(1, 0), (3, 0), (4, 1)]);
        // the effort message sits between the system message and the first user message
        let k3 = s.match_indices("<|end_message|>").nth(2).unwrap().0;
        assert!(s[..k3].ends_with("doc"));
        // and the Anthropic shape carries the marks over
        let body = json!({"system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "doc", "cache_control": {"type": "ephemeral"}}]}]});
        let (m, t) = anthropic_to_openai(&body).unwrap();
        let (_, marks) = render_marked(&m, Some(&t), 0.0).unwrap();
        assert_eq!(marks, vec![(1, 0), (3, 0)]);
    }

    /// A tool call the model wrote in a shape that cannot be read becomes an error with the raw text, never `{}`.
    #[test]
    fn tool_json_errors_carry_the_raw_text() {
        let ok = parse_tool_json("bash", br#"{"name": "bash", "args": {"command": "ls"}}"#).unwrap();
        assert_eq!(ok, ("bash".to_string(), json!({"command": "ls"}), None));
        let ok = parse_tool_json("bash", br#" {"arguments": "{\"command\": \"ls\"}"} "#).unwrap();
        assert_eq!(ok, ("bash".to_string(), json!({"command": "ls"}), None));
        let bad = parse_tool_json("write", b"{\"name\": \"write\", \"args\": {\"content\": \"line\nnext\"").unwrap_err();
        assert!(bad.contains("not valid") && bad.contains("raw text") && bad.contains("\"content\""), "{bad}");
        let flat = parse_tool_json("bash", br#"{"name": "bash", "command": "ls"}"#).unwrap_err();
        assert!(flat.contains("without \"args\"") && flat.contains("\"command\": \"ls\""), "{flat}");
        let s = parse_tool_json("bash", br#"{"args": "ls -la"}"#).unwrap_err();
        assert!(s.contains("not a JSON object"), "{s}");
        let junk = parse_tool_json("bash", br#"{"name": "bash", "args": {"command": "ls"}} and more"#).unwrap_err();
        assert!(junk.contains("not valid") && junk.contains("and more"), "{junk}");
        let long = format!("{{\"args\": {{\"content\": \"{}END", "é".repeat(5000));
        let e = parse_tool_json("write", long.as_bytes()).unwrap_err();
        assert!(e.contains("bytes left out ...]") && e.ends_with("END"), "long raw text: start and end, cut on character boundaries");
    }

    /// The two wrong shapes seen on 8/12 (raw text from the second Anne Pro 2 run) are repaired.
    #[test]
    fn tool_json_known_shapes_are_repaired() {
        // a parameter next to "args", and the brace that should close "args" at the end (12 of 14)
        let raw = br#"{"name":"bash","args":{"command":"sleep 20 && gh pr checks 15 2>&1 | head -20"},"timeout":60}}"#;
        let (name, args, note) = parse_tool_json("bash", raw).unwrap();
        assert_eq!(name, "bash");
        assert_eq!(args, json!({"command": "sleep 20 && gh pr checks 15 2>&1 | head -20", "timeout": 60}));
        assert_eq!(note.as_deref(), Some("extra closing brace dropped, parameter next to the arguments moved inside them"));
        // the arguments under "name", the name after them (2 of 14)
        let raw = br#"{"name":{"command":"git add index.html && git push -u origin r2-task-12","timeout":120},"name":"bash"}"#;
        let (name, args, note) = parse_tool_json("bash", raw).unwrap();
        assert_eq!(name, "bash");
        assert_eq!(args, json!({"command": "git add index.html && git push -u origin r2-task-12", "timeout": 120}));
        assert_eq!(note.as_deref(), Some("arguments read from under \"name\""));
        // both mistakes together: the object closed after "timeout", then the name again (1 call on 9/12)
        let raw = br#"{"name":"bash","args":{"command":"npm test"},"timeout":30},"name":"bash"}"#;
        let (name, args, note) = parse_tool_json("bash", raw).unwrap();
        assert_eq!(name, "bash");
        assert_eq!(args, json!({"command": "npm test", "timeout": 30}));
        assert!(note.unwrap().starts_with("object closed too early"));
        // an argument already inside wins over the one next to it
        let (_, args, _) = parse_tool_json("bash", br#"{"name":"bash","args":{"command":"ls","timeout":5},"timeout":60}"#).unwrap();
        assert_eq!(args, json!({"command": "ls", "timeout": 5}));
    }
}

/// Adversarial tests of the access rules through the real accept loop and the real `handle` (issue #81, PR #90):
/// a tiny_http server on a loopback port, raw bytes on a socket. No model is loaded: only routes below the model
/// layer are called. The peer is always a loopback one here; the rules for other peers are in `access::tests`.
#[cfg(test)]
mod access_flow {
    use super::*;
    use crate::access::Access;
    use std::io::Write;
    use std::net::TcpStream;
    use std::time::Duration;

    const KEY: &str = "0123456789abcdef0123";

    fn start(access: Access) -> u16 {
        start_with(access, None)
    }

    fn start_with(access: Access, sessions: Option<(Arc<Mutex<crate::sessions::Index>>, usize)>) -> u16 {
        let (jtx, jrx) = channel::<Job>();
        std::mem::forget(jrx);
        start_jobs(access, sessions, jtx)
    }

    fn start_jobs(access: Access, sessions: Option<(Arc<Mutex<crate::sessions::Index>>, usize)>, jtx: Sender<Job>) -> u16 {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let port = server.server_addr().to_ip().unwrap().port();
        let mmap = memmap2::MmapOptions::new().len(4096).map_anon().unwrap().make_read_only().unwrap();
        let g: &'static Gguf = Box::leak(Box::new(Gguf { mmap, version: 3, kv: Default::default(), tensors: Default::default(), data_offset: 0 }));
        let ctx = Arc::new(Ctx {
            family: Family::Inkling,
            lora: false,
            weights_bytes: 0,
            jobs: Mutex::new(jtx),
            default_effort: 0.5,
            max_ctx: 1024,
            contexts: ModelContexts { auto: 1024, fast: 1024, precise: 1024, ultra: 1024 },
            max_tokens_default: 16,
            loop_guard: None,
            status: Arc::new(Mutex::new(json!({}))),
            profile: Value::Null,
            access,
            sessions,
        });
        std::thread::spawn(move || accept_loop(&server, ctx, g));
        port
    }

    fn local() -> u16 {
        start(Access::new("127.0.0.1", None, None, None, 1 << 20).unwrap())
    }

    fn connect(port: u16, wait: Duration) -> TcpStream {
        let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(wait)).unwrap();
        s
    }

    /// Everything the server answers within `wait` (or until it closes); empty when it says nothing.
    fn read_all(s: &mut TcpStream) -> String {
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match s.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => out.extend_from_slice(&buf[..n]),
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn send(port: u16, raw: &str) -> String {
        let mut s = connect(port, Duration::from_secs(3));
        s.write_all(raw.as_bytes()).unwrap();
        read_all(&mut s)
    }

    fn status(resp: &str) -> u16 {
        resp.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0)
    }

    fn get(port: u16, path: &str, headers: &str) -> String {
        send(port, &format!("GET {path} HTTP/1.1\r\n{headers}Connection: close\r\n\r\n"))
    }

    fn post(port: u16, path: &str, headers: &str, body: &str) -> String {
        send(port, &format!("POST {path} HTTP/1.1\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()))
    }

    // ---- the context of a loop stop, on every API ----

    /// An engine that answers "ok" and ends with the reason and the loop context of a real stop.
    fn fake_engine() -> u16 {
        let (jtx, jrx) = channel::<Job>();
        std::thread::spawn(move || {
            for job in jrx {
                let stop = LoopStop { part: "answer", fragment: "de".into(), started_at: 4, last_coherent: "abc".into(), repeats: 6 };
                let _ = job.tx.send(Ev::Text("ok".into()));
                let _ = job.tx.send(Ev::Done {
                    reason: "loop", prompt_tokens: 10, gen_tokens: 9, prefill_s: 1.0, decode_s: 1.0, cached: 2,
                    checkpoints: vec![], queue_s: 0.0,
                    loop_info: loop_info(&job, "fast", Some(&stop), (None, None), [10, 2, 9, 1024]),
                });
            }
        });
        start_jobs(Access::new("127.0.0.1", None, None, None, 1 << 20).unwrap(), None, jtx)
    }

    /// Every JSON object of an answer: the whole body, SSE data lines or NDJSON lines.
    fn objects(resp: &str) -> Vec<Value> {
        resp.lines()
            .filter_map(|l| serde_json::from_str::<Value>(l.strip_prefix("data: ").unwrap_or(l)).ok())
            .filter(Value::is_object)
            .collect()
    }

    #[test]
    fn a_loop_stop_carries_its_context_on_every_api() {
        let port = fake_engine();
        let msgs = json!([{"role": "user", "content": "hi"}]);
        for stream in [false, true] {
            for (path, at) in [("/v1/chat/completions", "/usage/inkwell_loop"), ("/v1/messages", "/usage/inkwell_loop"),
                               ("/api/chat", "/inkwell_loop")] {
                let body = json!({"messages": msgs, "stream": stream, "stream_options": {"include_usage": true},
                    "temperature": 0.3, "options": {"temperature": 0.3}, "reasoning_effort": "low", "think": "low",
                    "output_config": {"effort": "low"}, "inkwell_loop_guard": "2:3"});
                let r = post(port, path, "Host: 127.0.0.1\r\nContent-Type: application/json\r\n", &body.to_string());
                let found: Vec<Value> = objects(&r).iter().filter_map(|v| v.pointer(at).cloned()).collect();
                assert_eq!(found, [json!({
                    "part": "answer", "fragment": "de", "repeats": 6, "started_at_token": 4, "stopped_at_token": 9,
                    "last_coherent": "abc",
                    "tokens": {"prompt": 10, "cached": 2, "generated": 9, "max_context": 1024},
                    "settings": {"mode": "fast", "reasoning_effort": "low", "temperature": 0.3, "top_p": 1.0,
                                 "loop_guard": {"ngram": 2, "thinking": 3, "answer": 6}},
                })], "{path} stream={stream}: {r}");
            }
        }
    }

    #[test]
    fn a_normal_stop_has_the_same_fields_without_a_fragment() {
        let (tx, _rx) = channel();
        let mut job = Job { prompt: String::new(), model: String::new(), max_tokens: 0, temp: 1.0, top_p: 0.95, effort: Some(0.7), seed: 0,
            stop: Vec::new(), marks: Vec::new(), loop_guard: Some(LoopConfig::default()), session: None, suspend_only: false,
            queued: Instant::now(), tx, cancel: Arc::new(AtomicBool::new(false)) };
        let v = loop_info(&job, "precise", None, (Some(1), Some(4)), [10, 0, 90, 65536]);
        assert_eq!(v, json!({
            "part": "answer", "fragment": null, "repeats": 4, "started_at_token": null, "stopped_at_token": null,
            "last_coherent": null,
            "tokens": {"prompt": 10, "cached": 0, "generated": 90, "max_context": 65536},
            "settings": {"mode": "precise", "reasoning_effort": "medium", "temperature": 1.0, "top_p": 0.95,
                         "loop_guard": {"ngram": 30, "thinking": 20, "answer": 40}},
        }));
        // guard off: nothing was counted
        job.loop_guard = None;
        let v = loop_info(&job, "precise", None, (None, None), [10, 0, 90, 65536]);
        assert_eq!((&v["part"], &v["repeats"], &v["settings"]["loop_guard"]), (&Value::Null, &Value::Null, &Value::Null));
        // an answer shorter than a run
        job.loop_guard = Some(LoopConfig::default());
        let v = loop_info(&job, "precise", None, (Some(0), Some(0)), [10, 0, 5, 65536]);
        assert_eq!((&v["part"], &v["repeats"]), (&Value::Null, &json!(0)));
    }

    // ---- sessions (issue #79): list, pin, delete ----
    #[test]
    fn sessions_routes() {
        let d = std::env::temp_dir().join(format!("inkwell-sessions-http-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("00ab-60253.inkv"), vec![0u8; 1000]).unwrap();
        let mut idx = crate::sessions::Index::load(&d);
        idx.add_file("book", "00ab-60253.inkv");
        let idx = Arc::new(Mutex::new(idx));
        let p = start_with(Access::new("127.0.0.1", None, None, None, 1 << 20).unwrap(), Some((idx.clone(), 3)));
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        let r = get(p, "/v1/inkwell/sessions", &host);
        assert_eq!(status(&r), 200, "{r}");
        assert!(r.contains("\"name\":\"book\"") && r.contains("\"tokens\":60253") && r.contains("\"bytes\":1000"), "{r}");
        assert_eq!(status(&post(p, "/v1/inkwell/sessions/book/pin", &host, "{\"pinned\": true}")), 200);
        assert!(idx.lock().unwrap().map["book"].pinned);
        assert_eq!(status(&post(p, "/v1/inkwell/sessions/nobody/pin", &host, "{}")), 404);
        assert_eq!(status(&get(p, "/v1/inkwell/sessions/..%2Fx", &host)), 400);
        let r = send(p, &format!("DELETE /v1/inkwell/sessions/book HTTP/1.1\r\n{host}Connection: close\r\n\r\n"));
        assert_eq!(status(&r), 200, "{r}");
        assert!(r.contains("\"files_deleted\":1"), "{r}");
        assert!(!d.join("00ab-60253.inkv").exists());
        assert!(idx.lock().unwrap().dirty && !idx.lock().unwrap().map.contains_key("book"));
        let _ = std::fs::remove_dir_all(&d);
    }

    // ---- DNS rebinding: the Host of a request without key ----

    #[test]
    fn host_header_variants_through_the_socket() {
        let p = local();
        for h in ["127.0.0.1:8085", "localhost:8085", "LOCALHOST:8085", "[::1]:8085", "127.0.0.1", "192.168.68.23:8085"] {
            assert_eq!(status(&get(p, "/v1/models", &format!("Host: {h}\r\n"))), 200, "{h}");
        }
        // names (a rebinding page sends its own), numeric spellings that only a resolver turns into an address,
        // userinfo, an empty Host
        for h in ["evil.example:8085", "evil.example", "localhost.:8085", "localhost.evil.example", "127.0.0.1.evil.example:8085",
            "2130706433", "0x7f000001:8085", "0x7f.1", "017700000001", "evil@127.0.0.1:8085", "user:pw@127.0.0.1:8085", "", "localhost@evil.example"]
        {
            assert_eq!(status(&get(p, "/v1/models", &format!("Host: {h}\r\n"))), 403, "{h}");
        }
        // no Host at all (HTTP/1.0 allows it): refused
        assert_eq!(status(&send(p, "GET /v1/models HTTP/1.0\r\n\r\n")), 403);
        // the pages hold no data and are served whatever the Host is
        assert_eq!(status(&get(p, "/", "Host: evil.example\r\n")), 200);
        assert_eq!(status(&get(p, "/console", "Host: evil.example\r\n")), 200);
    }

    /// Two Host headers: the first one decides. A browser sends one, so a rebinding page cannot use this.
    #[test]
    fn duplicate_host_headers_the_first_decides() {
        let p = local();
        assert_eq!(status(&get(p, "/v1/models", "Host: evil.example\r\nHost: 127.0.0.1\r\n")), 403);
        assert_eq!(status(&get(p, "/v1/models", "Host: 127.0.0.1\r\nHost: evil.example\r\n")), 200);
    }

    // ---- pages of other sites ----

    #[test]
    fn cross_origin_simple_post_is_refused_and_gets_no_cors_header() {
        let p = local();
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        // what a form or a no-cors fetch can send without a preflight: text/plain and an Origin
        for origin in ["https://evil.example", "http://evil.example", "null", "http://127.0.0.1:9999", "http://localhost:3000", &format!("https://127.0.0.1:{p}"),
            &format!("http://127.0.0.1:{p}.evil.example"), ""]
        {
            let r = post(p, "/v1/inkwell/console", &format!("{host}Origin: {origin}\r\nContent-Type: text/plain\r\n"), "{\"mode\":\"token\"}");
            assert_eq!(status(&r), 403, "{origin}: {r}");
            assert!(!r.to_ascii_lowercase().contains("access-control-allow-origin"), "{origin}: {r}");
        }
        // its preflight too
        let r = send(p, &format!("OPTIONS /v1/chat/completions HTTP/1.1\r\n{host}Origin: https://evil.example\r\nAccess-Control-Request-Method: POST\r\nConnection: close\r\n\r\n"));
        assert_eq!(status(&r), 403);
        assert!(!r.to_ascii_lowercase().contains("access-control-allow-origin"));
    }

    #[test]
    fn the_pages_of_the_server_keep_working_without_key_on_loopback() {
        let p = local();
        for name in ["127.0.0.1", "localhost"] {
            let host = format!("Host: {name}:{p}\r\n");
            assert_eq!(status(&get(p, "/", &host)), 200);
            // what fetch() of gui.html and console.html sends: same origin, JSON
            let origin = format!("http://{name}:{p}");
            let r = post(p, "/v1/inkwell/console", &format!("{host}Origin: {origin}\r\nContent-Type: application/json\r\n"), "{}");
            assert_eq!(status(&r), 200, "{r}");
            assert!(r.contains(&format!("Access-Control-Allow-Origin: {origin}")), "{r}");
            assert!(!r.contains("Access-Control-Allow-Origin: *"));
            // the console polls with a GET (browsers send no Origin on a same-origin GET)
            assert_eq!(status(&get(p, "/v1/inkwell/telemetry?since=0", &host)), 200);
        }
    }

    #[test]
    fn a_listed_origin_gets_its_own_name_back_also_on_the_preflight() {
        let p = start(Access::new("127.0.0.1", None, Some("http://localhost:3000/"), None, 1 << 20).unwrap());
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        let r = send(p, &format!("OPTIONS /v1/chat/completions HTTP/1.1\r\n{host}Origin: http://localhost:3000\r\nAccess-Control-Request-Method: POST\r\nAccess-Control-Request-Headers: authorization,content-type\r\nConnection: close\r\n\r\n"));
        assert_eq!(status(&r), 200, "{r}");
        assert!(r.contains("Access-Control-Allow-Origin: http://localhost:3000"), "{r}");
        assert!(r.contains("Authorization, Content-Type, x-api-key"), "{r}");
        let r = get(p, "/v1/models", &format!("{host}Origin: http://localhost:3000\r\n"));
        assert_eq!(status(&r), 200);
        assert!(r.contains("Vary: Origin"));
        assert_eq!(status(&get(p, "/v1/models", &format!("{host}Origin: http://localhost:3001\r\n"))), 403);
    }

    // ---- the key through the socket (loopback peer, so the key is what lets a foreign Host through) ----

    #[test]
    fn key_headers_through_the_socket() {
        let p = start(Access::new("0.0.0.0", Some(KEY.into()), None, None, 1 << 20).unwrap());
        let bad = "Host: evil.example\r\n";
        for good in [format!("Authorization: Bearer {KEY}"), format!("authorization: bearer {KEY}"), format!("Authorization:   Bearer   {KEY}  "), format!("x-api-key: {KEY}"), format!("X-Api-Key: {KEY}")] {
            assert_eq!(status(&get(p, "/v1/models", &format!("{bad}{good}\r\n"))), 200, "{good}");
        }
        for wrong in [
            format!("Authorization: Bearer {KEY}x"),
            format!("Authorization: Bearer {}", &KEY[..KEY.len() - 1]),
            format!("Authorization: Bearer x{KEY}"),
            format!("Authorization: Basic {KEY}"),
            format!("Authorization: {KEY}"),
            format!("Authorization: Bearer{KEY}"),
            "Authorization: Bearer ".to_string(),
            "Authorization: Bearer".to_string(),
            "x-api-key: ".to_string(),
            format!("x-api-key: {KEY},{KEY}"),
            format!("x-api-key: Bearer {KEY}"),
            format!("Cookie: key={KEY}"),
        ] {
            assert_ne!(status(&get(p, "/v1/models", &format!("{bad}{wrong}\r\n"))), 200, "{wrong}");
        }
        // a key in the query string is not a key
        assert_ne!(status(&get(p, &format!("/v1/models?api_key={KEY}&key={KEY}"), bad)), 200);
        // a good key does not open the door to the page of another site
        assert_eq!(status(&get(p, "/v1/models", &format!("Host: 127.0.0.1:{p}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {KEY}\r\n"))), 403);
    }

    /// What a reverse proxy or a tunnel on this machine sends: a loopback peer, an address or localhost as Host.
    /// With a key the request needs it; with a forwarding header it is not a local request even without key.
    #[test]
    fn requests_through_a_proxy_on_this_machine() {
        let p = start(Access::new("0.0.0.0", Some(KEY.into()), None, None, 1 << 20).unwrap());
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        let r = get(p, "/v1/models", &host);
        assert_eq!(status(&r), 401, "{r}");
        assert!(r.contains("WWW-Authenticate: Bearer"));
        assert_eq!(status(&get(p, "/v1/models", &format!("{host}Authorization: Bearer {KEY}\r\n"))), 200);
        // the page is served, its fetch gets the 401 that makes it ask for the key, and works with it
        assert_eq!(status(&get(p, "/", &host)), 200);
        let page = format!("{host}Origin: http://127.0.0.1:{p}\r\nContent-Type: application/json\r\n");
        assert_eq!(status(&post(p, "/v1/inkwell/console", &page, "{}")), 401);
        assert_eq!(status(&post(p, "/v1/inkwell/console", &format!("{page}Authorization: Bearer {KEY}\r\n"), "{}")), 200);
        // --local-no-key: the programs of this machine need no key, a forwarded request does
        let p = start(Access::new("0.0.0.0", Some(KEY.into()), None, None, 1 << 20).unwrap().local_no_key(true));
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        assert_eq!(status(&get(p, "/v1/models", &host)), 200);
        for h in ["X-Forwarded-For: 203.0.113.7", "x-forwarded-proto: https", "Forwarded: for=203.0.113.7", "Via: 1.1 proxy", "CF-Connecting-IP: 203.0.113.7", "X-Real-IP: 203.0.113.7"] {
            assert_eq!(status(&get(p, "/v1/models", &format!("{host}{h}\r\n"))), 401, "{h}");
            assert_eq!(status(&get(p, "/v1/models", &format!("{host}{h}\r\nx-api-key: {KEY}\r\n"))), 200, "{h}");
        }
        // a server without key refuses what was forwarded to it (there is no key to ask for: 401 all the same)
        let p = local();
        assert_eq!(status(&get(p, "/v1/models", &format!("Host: 127.0.0.1:{p}\r\nX-Forwarded-For: 203.0.113.7\r\n"))), 401);
        assert_eq!(status(&get(p, "/v1/models", &format!("Host: 127.0.0.1:{p}\r\n"))), 200);
    }

    /// The preflight and the pages take no body.
    #[test]
    fn public_requests_take_no_body() {
        let p = local();
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        assert_eq!(status(&send(p, &format!("OPTIONS /v1/models HTTP/1.1\r\n{host}Content-Length: 2\r\nConnection: close\r\n\r\n{{}}"))), 400);
        assert_eq!(status(&send(p, &format!("GET / HTTP/1.1\r\n{host}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\n{{}}\r\n0\r\n\r\n"))), 400);
        assert_eq!(status(&send(p, &format!("OPTIONS /v1/models HTTP/1.1\r\n{host}Content-Length: 0\r\nConnection: close\r\n\r\n"))), 200);
    }

    // ---- body limits ----

    #[test]
    fn body_over_the_limit_is_refused() {
        let p = start(Access::new("127.0.0.1", None, None, None, 4096).unwrap());
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        // exactly the limit passes (and is not JSON: 400 from the route), one byte more does not
        assert_eq!(status(&post(p, "/v1/inkwell/console", &host, &"x".repeat(4096))), 400);
        assert_eq!(status(&post(p, "/v1/inkwell/console", &host, &"x".repeat(4097))), 413);
        // chunked (no Content-Length to check): the capped read stops it
        let mut req = format!("POST /v1/inkwell/console HTTP/1.1\r\n{host}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
        for _ in 0..8 {
            req += &format!("400\r\n{}\r\n", "x".repeat(1024));
        }
        req += "0\r\n\r\n";
        assert_eq!(status(&send(p, &req)), 413);
        // a Content-Length together with chunked: tiny_http ignores the length, the cap still holds
        let req = req.replace("Transfer-Encoding", "Content-Length: 5\r\nTransfer-Encoding");
        assert_eq!(status(&send(p, &req)), 413);
        // Expect: 100-continue with a declared length over the limit: the final answer comes without the body
        let mut s = connect(p, Duration::from_secs(3));
        s.write_all(format!("POST /v1/inkwell/console HTTP/1.1\r\n{host}Content-Length: 100000\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n").as_bytes()).unwrap();
        let r = read_all(&mut s);
        assert_eq!(status(&r), 413, "{r}");
    }

    /// A Content-Length smaller than what is sent: the rest is not read as a body (it is taken as the next
    /// request, which here is not one: 400 from tiny_http, or nothing).
    #[test]
    fn content_length_shorter_than_the_body() {
        let p = local();
        let host = format!("Host: 127.0.0.1:{p}\r\n");
        let r = send(p, &format!("POST /v1/inkwell/console HTTP/1.1\r\n{host}Content-Length: 2\r\n\r\n{{}}{{\"delay_ms\": 999}}\r\n\r\n"));
        assert_eq!(status(&r), 200, "{r}");
        assert_eq!(r.matches("HTTP/1.1 200").count(), 1, "{r}");
    }

    // ---- availability ----

    /// tiny_http 0.12 reads the request line and the headers with no limit of size or time, in a thread of its
    /// own per connection, before Inkwell sees anything: the cap of 64 open requests does not count these.
    /// This test documents it (it is not fixable in handle()): 200 idle connections with half a request are all
    /// kept, and the server still answers.
    #[test]
    fn half_open_requests_are_not_counted_by_the_cap() {
        let p = local();
        let mut held = Vec::new();
        for _ in 0..200 {
            let mut s = connect(p, Duration::from_millis(300));
            s.write_all(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: ").unwrap();
            held.push(s);
        }
        assert_eq!(status(&get(p, "/health", "Host: 127.0.0.1\r\n")), 200);
        // none of them was closed or answered by the server
        let mut b = [0u8; 16];
        for s in held.iter() {
            s.set_read_timeout(Some(Duration::from_millis(5))).unwrap();
        }
        let closed = held.iter_mut().filter_map(|s| s.read(&mut b).ok()).count();
        assert_eq!(closed, 0, "the server closed or answered {closed} half-open connections");
    }

    /// The same for the size: a header of 8 MB is accepted (tiny_http has no limit; --max-body-mb is about bodies).
    #[test]
    fn a_header_of_8_mb_is_accepted() {
        let p = start(Access::new("127.0.0.1", None, None, None, 4096).unwrap());
        let mut s = connect(p, Duration::from_secs(10));
        s.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: ").unwrap();
        let chunk = vec![b'a'; 1 << 20];
        for _ in 0..8 {
            s.write_all(&chunk).unwrap();
        }
        s.write_all(b"\r\nConnection: close\r\n\r\n").unwrap();
        assert_eq!(status(&read_all(&mut s)), 200);
    }

    /// 64 clients that are refused (here: a foreign Host; from the network: no key) and declare a body they never
    /// send must not take the server away from the others.
    #[test]
    fn refused_requests_with_a_body_never_sent_do_not_block_the_server() {
        let p = local();
        let mut held = Vec::new();
        // more than the places, and not in a burst: tiny_http hands connections of a burst over late (task_pool.rs)
        for _ in 0..crate::access::MAX_OPEN + 16 {
            std::thread::sleep(Duration::from_millis(2));
            let mut s = connect(p, Duration::from_secs(2));
            s.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nContent-Length: 2000\r\n\r\n").unwrap();
            held.push(s);
        }
        // they got their 403 at once (not all of them are asked: tiny_http hands some connections over late)
        let mut b = [0u8; 12];
        assert!(held[0].read(&mut b).is_ok_and(|n| n > 0));
        std::thread::sleep(Duration::from_millis(300));
        let r = get(p, "/health", "Host: 127.0.0.1\r\n");
        assert_eq!(status(&r), 200, "answer of the server to an honest client: {r:?}");
        assert!(r.contains(concat!("\"version\":\"", env!("CARGO_PKG_VERSION"), "\"")), "the version is in /health: {r:?}");
    }

    /// The same with the preflight, which needs no key: a body it never sends.
    #[test]
    fn public_requests_with_a_slow_body_do_not_hold_the_slots() {
        let p = local();
        let mut held = Vec::new();
        // more than the places, and not in a burst: tiny_http hands connections of a burst over late (task_pool.rs)
        for _ in 0..crate::access::MAX_OPEN + 16 {
            std::thread::sleep(Duration::from_millis(2));
            let mut s = connect(p, Duration::from_secs(2));
            s.write_all(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nContent-Length: 2000\r\n\r\n").unwrap();
            held.push(s);
        }
        std::thread::sleep(Duration::from_millis(300));
        let r = get(p, "/health", "Host: 127.0.0.1\r\n");
        assert_eq!(status(&r), 200, "answer of the server to an honest client: {r:?}");
    }

    /// One request, no key: a Content-Length larger than the memory of the machine. tiny_http allocates a buffer
    /// of the declared size when the unread request is dropped (EqualReader::drop: `vec![0; remaining]`), and a
    /// failed allocation aborts the process. Run in a child process, since the bug kills it.
    #[test]
    fn a_huge_content_length_does_not_kill_the_server() {
        const NAME: &str = "server::access_flow::a_huge_content_length_does_not_kill_the_server";
        if std::env::var_os("INKWELL_TEST_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture", "--test-threads", "1"])
                .env("INKWELL_TEST_CHILD", "1")
                .output()
                .unwrap();
            assert!(out.status.success(), "the server process died: {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
            return;
        }
        let p = local();
        // refused by its Host (403), by its size (413), and as a preflight
        for head in ["POST /v1/models HTTP/1.1\r\nHost: evil.example", "POST /v1/models HTTP/1.1\r\nHost: 127.0.0.1", "OPTIONS /v1/models HTTP/1.1\r\nHost: 127.0.0.1"] {
            let mut s = connect(p, Duration::from_secs(2));
            s.write_all(format!("{head}\r\nContent-Length: 1000000000000\r\n\r\n").as_bytes()).unwrap();
            let _ = s.shutdown(std::net::Shutdown::Write);
            let _ = read_all(&mut s);
            drop(s);
            std::thread::sleep(Duration::from_millis(300));
            assert_eq!(status(&get(p, "/health", "Host: 127.0.0.1\r\n")), 200, "after {head}");
        }
    }
}
