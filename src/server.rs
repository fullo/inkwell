//! HTTP server with OpenAI-compatible (/v1/...) and Ollama-compatible (/api/...) endpoints, plus a web GUI.
//!
//! One worker thread owns the GPU engine and serves the requests in order; each HTTP request runs on its own
//! thread and streams the worker's events to the client. The KV cache and the recurrent state are reused across
//! requests that share a token prefix (the usual case for chat clients and agent harnesses, which resend the
//! whole conversation every turn).

use crate::gguf::Gguf;
use crate::gpu::{self, Engine};
use crate::tokenizer::Tokenizer;
use anyhow::{Result, anyhow};
use serde_json::{Map, Value, json};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MODEL_NAME: &str = "inkling-2-mini";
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
    }
    if !emitted {
        s += &effort_msg;
    }
    Ok(s)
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
    },
    Error(String),
}

pub struct Job {
    prompt: String,
    model: String,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    stop: Vec<String>,
    tx: Sender<Ev>,
    cancel: Arc<AtomicBool>,
}

struct Session {
    cached: Vec<u32>,
    // snapshots of the recurrent state: (position, valid)
    snap_at: [usize; 2],
    disk: Option<DiskCache>,
}

/// KV cache on disk (see gpu::kvdisk): long prompts are saved, and a later prompt with the same beginning
/// reloads them instead of prefilling again.
pub struct DiskCache {
    pub dir: std::path::PathBuf,
    pub max_bytes: u64,
    pub min_tokens: usize,
    pub sig: String,
    entries: Vec<gpu::kvdisk::Entry>,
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
                        let v: Value =
                            serde_json::from_slice(&self.tool_json).unwrap_or(Value::Null);
                        let name = v
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or(header);
                        let args = v
                            .get("args")
                            .or(v.get("arguments"))
                            .cloned()
                            .unwrap_or(json!({}));
                        let _ = tx.send(Ev::ToolCall { name, args });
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

fn run_job(eng: &Engine, tok: &Tokenizer, sess: &mut Session, job: &Job, toks: Vec<u32>) -> Result<()> {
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
    let mut start = 0;
    let mut restore = None;
    for i in [1usize, 0] {
        let p = sess.snap_at[i];
        if p > 0 && p <= lcp && p < toks.len() && sess.cached.len() - p <= gpu::PT && p > start {
            start = p;
            restore = Some(i);
        }
    }
    let t0 = Instant::now();
    // a longer prefix saved on disk?
    let mut disk_pick: Option<(usize, usize, usize)> = None;
    if let Some(dc) = &sess.disk {
        for (ei, e) in dc.entries.iter().enumerate() {
            let l = common_prefix(&e.tokens, &toks);
            for (ci, &(p, _, _)) in e.ckpts.iter().enumerate() {
                if p <= l && p < toks.len() && p > disk_pick.map_or(start + 1024, |d| d.2) {
                    disk_pick = Some((ei, ci, p));
                }
            }
        }
    }
    let mut ckpts: Vec<gpu::kvdisk::Ckpt> = Vec::new();
    if let (Some((ei, ci, p)), Some(dc)) = (disk_pick, &sess.disk) {
        let tl = Instant::now();
        eng.load_entry(&dc.entries[ei], ci)?;
        eprintln!("KV from disk: {p} tokens in {:.2}s ({})", tl.elapsed().as_secs_f64(), dc.entries[ei].path.display());
        let _ = std::fs::File::open(&dc.entries[ei].path); // touch for the LRU (access time)
        start = p;
        sess.cached = toks[..p].to_vec();
        ckpts.push(gpu::kvdisk::Ckpt { pos: p, data: eng.capture_ckpt()? });
    } else {
        match restore {
            Some(i) => eng.snapshot(i, true)?,
            None => eng.reset()?,
        }
        eng.set_pos(start)?;
        sess.cached.truncate(start);
    }
    sess.snap_at = [0, 0];
    crate::telemetry::begin_request(toks.len(), start, eng.tracing());
    if eng.tracing() {
        let _ = eng.take_prefill_hist(); // drop counts of an earlier run that did not finish
    }
    let gpu_sampling = job.top_p >= 1.0;
    eng.set_sampling_now(job.temp, job.seed)?;
    // checkpoints at the message boundaries of a long prompt, so that a later prompt diverging after any of
    // them reloads from there
    let saving = sess.disk.as_ref().is_some_and(|dc| toks.len() >= dc.min_tokens && toks.len() - start >= 2048);
    let mut cuts: Vec<usize> = Vec::new();
    if saving {
        let end_msg = tok.token_id("<|end_message|>").unwrap_or(u32::MAX);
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
    let mut a = start;
    for &cpos in &cuts {
        eng.prefill_part(&toks[a..cpos], false)?;
        ckpts.push(gpu::kvdisk::Ckpt { pos: cpos, data: eng.capture_ckpt()? });
        a = cpos;
    }
    eng.prefill_part(&toks[a..], true)?;
    if saving {
        // the state right after the prompt, before the answer changes the rings
        let pos_now = toks.len();
        let save_pos = eng.pos()?;
        let _ = save_pos;
        ckpts.push(gpu::kvdisk::Ckpt { pos: pos_now, data: eng.capture_ckpt_before_last()? });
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
    };
    let mut n = 0;
    let mut reason = "length";
    let room = eng.max_ctx - sess.cached.len() - 1;
    let mut tool_called = false;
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
        for ev in trx {
            if matches!(ev, Ev::ToolCall { .. }) {
                tool_called = true;
            }
            let _ = tx_probe.send(ev);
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
    eng.snapshot(1, false)?;
    sess.snap_at[1] = sess.cached.len();
    if saving && !ckpts.is_empty() {
        if let Some(dc) = &mut sess.disk {
            let n = toks.len();
            let covered = dc.entries.iter().any(|e| e.lmax >= n && e.ckpts.iter().any(|c| c.0 == n) && common_prefix(&e.tokens, &toks) >= n);
            if !covered {
                let ts = Instant::now();
                let rows = eng.dump_rows(n)?;
                let path = dc.dir.join(format!("{:016x}-{n}.inkv", toks.iter().fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3))));
                gpu::kvdisk::write_file(&path, &dc.sig, &toks, n, &rows, &ckpts)?;
                drop(rows);
                eprintln!("KV saved to disk: {n} tokens, {} checkpoints, {:.1}s", ckpts.len(), ts.elapsed().as_secs_f64());
                gpu::kvdisk::evict(&dc.dir, dc.max_bytes);
                dc.entries = gpu::kvdisk::scan(&dc.dir, &dc.sig);
            }
        }
    }
    if tool_called && reason == "stop" {
        reason = "tool_calls";
    }
    crate::telemetry::end_request(reason, t1.elapsed().as_secs_f64(), n);
    let _ = job.tx.send(Ev::Done {
        reason,
        prompt_tokens: toks.len(),
        gen_tokens: n,
        prefill_s,
        decode_s: t1.elapsed().as_secs_f64(),
        cached: start,
    });
    Ok(())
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
}

struct Loaded {
    mode: Mode,
    eng: Engine,
    sess: Session,
}

fn load_mode(models: &Models, mode: Mode, disk: &Option<(std::path::PathBuf, u64, usize)>) -> Result<Loaded> {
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
    let disk = disk.clone().map(|(dir, max_bytes, min_tokens)| {
        let _ = std::fs::create_dir_all(&dir);
        let model_id = format!("{}:{}", g.kv.get("general.name").and_then(|v| v.as_str()).unwrap_or("?"), g.mmap.len());
        let sig = eng.kv_signature(&model_id);
        let entries = gpu::kvdisk::scan(&dir, &sig);
        eprintln!("disk KV cache: {} ({} usable files)", dir.display(), entries.len());
        DiskCache { dir, max_bytes, min_tokens, sig, entries }
    });
    eprintln!("{mode:?} mode ready in {:.1}s (context {ctx})", t.elapsed().as_secs_f64());
    Ok(Loaded { mode, eng, sess: Session { cached: Vec::new(), snap_at: [0, 0], disk } })
}

fn worker(models: Models, rx: Receiver<Job>, ready: Sender<Result<(), String>>, disk: Option<(std::path::PathBuf, u64, usize)>, status: Arc<Mutex<Value>>) {
    let set_status = |l: &Option<Loaded>| {
        let mut st = status.lock().unwrap();
        st["current_mode"] = json!(l.as_ref().map(|l| l.mode.name()));
        st["cached_tokens"] = json!(l.as_ref().map_or(0, |l| l.sess.cached.len()));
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
    let mut cur = match load_mode(&models, first, &disk) {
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
    for job in rx {
        let toks = tok.encode(&job.prompt);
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
            match load_mode(&models, want, &disk) {
                Ok(l) => cur = Some(l),
                Err(e) => {
                    let _ = job.tx.send(Ev::Error(format!("mode switch failed: {e:#}")));
                    cur = load_mode(&models, models.base(), &disk).ok();
                    continue;
                }
            }
        }
        let l = cur.as_mut().unwrap();
        // the console's routing kernels go into the graphs only while a console is open
        if let Err(e) = l.eng.set_trace(crate::telemetry::is_open()) {
            eprintln!("console telemetry: {e:#}");
        }
        if let Err(e) = run_job(&l.eng, &tok, &mut l.sess, &job, toks) {
            crate::telemetry::failed(&format!("{e:#}"));
            l.sess.cached.clear();
            l.sess.snap_at = [0, 0];
            let _ = job.tx.send(Ev::Error(format!("{e:#}")));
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

fn cors(mut r: tiny_http::Response<impl Read>) -> tiny_http::Response<impl Read> {
    r.add_header(header("Access-Control-Allow-Origin", "*"));
    r.add_header(header("Access-Control-Allow-Headers", "*"));
    r.add_header(header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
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
    jobs: Mutex<Sender<Job>>,
    default_effort: f32,
    max_ctx: usize,
    /// live state for /v1/inkwell/profile (current mode, contexts, cache), written by the worker
    status: Arc<Mutex<Value>>,
    /// measured profile of this machine (benchmarks), from the --profile file
    profile: Value,
}

/// Guidance for agent harnesses, served with the profile.
fn harness_hints() -> Value {
    json!([
        "Put stable content first (system prompt, memory files, the book or documents) and append new turns at the end: a prompt that starts like an earlier one reuses its KV (in VRAM, or from the disk cache in about a second) instead of prefilling again.",
        "Do not edit or reorder earlier messages: any change invalidates the cached state from that point on.",
        "Model 'inkling-2-mini' picks the weights automatically: precise weights while the conversation fits contexts.precise (prompt + max_tokens up to 8192), fast weights beyond (ultra_fast weights instead when the fast ones do not fit in VRAM). 'inkling-2-mini-precise' / 'inkling-2-mini-fast' / 'inkling-2-mini-ultra-fast' force a mode; switching weights takes 15-30 s.",
        "Short follow-up turns are cheap; very long prompts prefill at the rate given in the profile (tokens/s), plan compaction from contexts.* and those rates.",
        "Sampling defaults of the model: temperature 1.0, top_p 1.0; reasoning_effort none|minimal|low|medium|high|max (low is a good default for tool use)."
    ])
}

struct Params {
    prompt: String,
    model: String,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    stop: Vec<String>,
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
        seed: p.seed,
        stop: p.stop,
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
fn openai_chat(ctx: &Ctx, body: &Value) -> Result<tiny_http::Response<Box<dyn Read + Send>>> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing messages"))?;
    let effort = effort_value(
        body.get("reasoning_effort")
            .or(body.pointer("/reasoning/effort")),
        ctx.default_effort,
    );
    let prompt = render(
        messages,
        body.get("tools").and_then(Value::as_array),
        effort,
    )?;
    let p = Params {
        prompt,
        model: body.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
        max_tokens: body
            .get("max_completion_tokens")
            .or(body.get("max_tokens"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(ctx.max_ctx),
        temp: body
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32,
        top_p: body.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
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
            "id": id, "object": "chat.completion", "created": created, "model": MODEL_NAME,
            "choices": [{"index": 0, "message": msg, "finish_reason": reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": gen_tokens, "total_tokens": prompt_tokens + gen_tokens,
                      "prompt_tokens_details": {"cached_tokens": cached}},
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
            let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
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
                } => {
                    let mut b = chunk(json!({}), json!(reason));
                    let usage = json!({"prompt_tokens": prompt_tokens, "completion_tokens": gen_tokens, "total_tokens": prompt_tokens + gen_tokens,
                                       "prompt_tokens_details": {"cached_tokens": cached}});
                    let timings = json!({"prompt_per_second": (prompt_tokens - cached) as f64 / prefill_s.max(1e-9), "predicted_per_second": gen_tokens as f64 / decode_s.max(1e-9),
                                         "prompt_n": prompt_tokens - cached, "predicted_n": gen_tokens});
                    let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                                   "choices": if include_usage { json!([]) } else { json!([]) }, "usage": usage, "timings": timings});
                    if include_usage {
                        b.extend(format!("data: {v}\n\n").into_bytes());
                    } else {
                        // timings only, as llama.cpp does
                        let t = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME, "choices": [], "timings": timings});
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
    match body.get("system") {
        Some(Value::String(s)) if !s.is_empty() => msgs.push(json!({"role": "system", "content": s})),
        Some(v @ Value::Array(_)) => {
            let t = content_parts(v).join("\n\n");
            if !t.is_empty() {
                msgs.push(json!({"role": "system", "content": t}));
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
            msgs.push(a);
        } else {
            // user turn: tool results become tool messages, text in between becomes user messages, in order
            let mut text: Vec<String> = Vec::new();
            for b in &content {
                match b.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" => text.push(b["text"].as_str().unwrap_or("").to_string()),
                    "tool_result" => {
                        if !text.is_empty() {
                            msgs.push(json!({"role": "user", "content": text.join("\n\n")}));
                            text.clear();
                        }
                        let mut r = content_parts(b.get("content").unwrap_or(&Value::Null)).join("\n");
                        if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                            r = format!("Error: {r}");
                        }
                        msgs.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": r}));
                    }
                    _ => {} // images and documents are not supported
                }
            }
            if !text.is_empty() {
                msgs.push(json!({"role": "user", "content": text.join("\n\n")}));
            }
        }
    }
    let tools = body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|t| t.get("input_schema").is_some()) // server tools (web search, ...) have no schema
        .map(|t| json!({"type": "function", "function": {"name": t["name"],
            "description": t.get("description").cloned().unwrap_or(json!("")), "parameters": t["input_schema"]}}))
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

fn anthropic_stop(reason: &str) -> &'static str {
    match reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

fn tool_use_id() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!("toolu_{:016x}{:08x}", random_seed(), N.fetch_add(1, Ordering::Relaxed))
}

fn anthropic_prompt(ctx: &Ctx, body: &Value) -> Result<(String, bool)> {
    let (msgs, tools) = anthropic_to_openai(body)?;
    let (effort, show_thinking) = anthropic_effort(body, ctx.default_effort);
    Ok((render(&msgs, Some(&tools), effort)?, show_thinking))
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
    let (prompt, _) = anthropic_prompt(ctx, body)?;
    Ok(json!({"input_tokens": tok.encode(&prompt).len()}))
}

/// POST /v1/messages
fn anthropic_messages(ctx: &Ctx, body: &Value) -> Result<tiny_http::Response<Box<dyn Read + Send>>> {
    let (prompt, show_thinking) = anthropic_prompt(ctx, body)?;
    let p = Params {
        prompt,
        model: body.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
        max_tokens: body.get("max_tokens").and_then(Value::as_u64).map_or(ctx.max_ctx, |v| v as usize),
        temp: body.get("temperature").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        top_p: body.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        seed: random_seed(),
        stop: stop_list(body.get("stop_sequences")),
    };
    let model = body.get("model").and_then(Value::as_str).unwrap_or(MODEL_NAME).to_string();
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
                Ev::Done { reason, prompt_tokens, gen_tokens, cached, .. } => {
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
                                  "cache_creation_input_tokens": 0, "output_tokens": gen_tokens}});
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
                Ev::Done { reason, prompt_tokens, gen_tokens, cached, .. } => {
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
                                  "cache_creation_input_tokens": 0, "output_tokens": gen_tokens}})));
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
) -> Result<tiny_http::Response<Box<dyn Read + Send>>> {
    let opts = body.get("options").cloned().unwrap_or(json!({}));
    let think = body.get("think");
    let effort = match think {
        Some(Value::Bool(false)) => 0.0,
        Some(v @ Value::String(_)) => effort_value(Some(v), ctx.default_effort),
        _ => ctx.default_effort,
    };
    let show_thinking = !matches!(think, Some(Value::Bool(false)));
    let prompt = if generate {
        if body.get("raw").and_then(Value::as_bool).unwrap_or(false) {
            body.get("prompt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        } else {
            let mut msgs = Vec::new();
            if let Some(sys) = body.get("system").and_then(Value::as_str) {
                msgs.push(json!({"role": "system", "content": sys}));
            }
            msgs.push(json!({"role": "user", "content": body.get("prompt").and_then(Value::as_str).unwrap_or("")}));
            render(&msgs, None, effort)?
        }
    } else {
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("missing messages"))?;
        render(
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
        model: body.get("model").and_then(Value::as_str).unwrap_or("").to_string(),
        max_tokens: if num_predict > 0 {
            num_predict as usize
        } else {
            ctx.max_ctx
        },
        temp: opts
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32,
        top_p: opts.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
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
            json!({"model": MODEL_NAME, "created_at": rfc3339_now(), "done": done.is_some()});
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
            ..
        }) = done
        {
            let ns = |s: f64| (s * 1e9) as u64;
            v["done_reason"] = json!(if *reason == "tool_calls" {
                "stop"
            } else {
                *reason
            });
            v["total_duration"] = json!(ns(prefill_s + decode_s));
            v["load_duration"] = json!(0);
            v["prompt_eval_count"] = json!(prompt_tokens);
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

fn model_info(g: &Gguf) -> Value {
    let size = g.mmap.len();
    json!({
        "name": format!("{MODEL_NAME}:latest"), "model": format!("{MODEL_NAME}:latest"),
        "modified_at": rfc3339_now(), "size": size, "digest": "inkling",
        "details": {"format": "gguf", "family": "inkling2", "families": ["inkling2"], "parameter_size": "26.4B",
                    "quantization_level": "UD-IQ3_XXS"}
    })
}

fn handle(ctx: &Ctx, g: &Gguf, mut req: tiny_http::Request) {
    let method = req.method().clone();
    let url = req.url().split('?').next().unwrap_or("").to_string();
    let query = req.url().split_once('?').map(|(_, q)| q.to_string()).unwrap_or_default();
    let mut raw = Vec::new();
    let _ = req.as_reader().read_to_end(&mut raw);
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
            (Get, "/health") => boxed(json_response(200, &json!({"status": "ok"}))),
            (Get, "/v1/inkwell/profile") | (Get, "/api/inkwell/profile") => {
                let mut v = ctx.status.lock().unwrap().clone();
                v["measured"] = ctx.profile.clone();
                v["hints"] = harness_hints();
                v["models"] = json!({"auto": MODEL_NAME, "fast": format!("{MODEL_NAME}-fast"), "precise": format!("{MODEL_NAME}-precise"),
                                     "ultra_fast": format!("{MODEL_NAME}-ultra-fast")});
                boxed(json_response(200, &v))
            }
            (Get, "/v1/models") => boxed(json_response(
                200,
                &json!({"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.max_ctx},
                {"id": format!("{MODEL_NAME}-fast"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.max_ctx},
                {"id": format!("{MODEL_NAME}-precise"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.max_ctx},
                {"id": format!("{MODEL_NAME}-ultra-fast"), "object": "model", "created": now_secs(), "owned_by": "inkwell", "context_length": ctx.max_ctx}]}),
            )),
            (Post, "/v1/chat/completions") => openai_chat(ctx, &parse()?)?,
            (Post, "/v1/messages") => anthropic_messages(ctx, &parse()?)?,
            (Post, "/v1/messages/count_tokens") => boxed(json_response(200, &anthropic_count(ctx, g, &parse()?)?)),
            (Get, "/api/version") => boxed(json_response(200, &json!({"version": "0.13.0"}))),
            (Get, "/api/tags") => {
                let mut fast = model_info(g);
                fast["name"] = json!(format!("{MODEL_NAME}-fast:latest"));
                fast["model"] = fast["name"].clone();
                let mut precise = model_info(g);
                precise["name"] = json!(format!("{MODEL_NAME}-precise:latest"));
                precise["model"] = precise["name"].clone();
                precise["details"]["quantization_level"] = json!("UD-Q4_K_XL");
                boxed(json_response(200, &json!({"models": [model_info(g), fast, precise]})))
            }
            (Get, "/api/ps") => boxed(json_response(200, &json!({"models": [model_info(g)]}))),
            (Post, "/api/show") => {
                let mut v = model_info(g);
                v["capabilities"] = json!(["completion", "tools", "thinking"]);
                v["model_info"] = json!({"general.architecture": "inkling2", "inkling2.context_length": ctx.max_ctx});
                boxed(json_response(200, &v))
            }
            (Post, "/api/chat") => ollama(ctx, &parse()?, false)?,
            (Post, "/api/generate") => ollama(ctx, &parse()?, true)?,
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
    let _ = req.respond(cors(r));
}

pub fn serve(
    models: Models,
    host: &str,
    port: u16,
    effort: f32,
    disk: Option<(std::path::PathBuf, u64, usize)>,
    profile_path: std::path::PathBuf,
) -> Result<()> {
    let (jtx, jrx) = channel::<Job>();
    let (rtx, rrx) = channel();
    let g = models.fast;
    let ctx_len = models.ctx_fast.max(models.ctx_precise).max(if models.ultra.is_some() { models.ctx_ultra } else { 0 });
    let has_precise = models.precise.is_some();
    let status = Arc::new(Mutex::new(json!({
        "policy": models.policy,
        "contexts": {"fast": if models.fast_ok { json!(models.ctx_fast) } else { Value::Null },
                     "precise": if models.precise.is_some() { json!(models.ctx_precise) } else { Value::Null },
                     "ultra_fast": if models.ultra.is_some() { json!(models.ctx_ultra) } else { Value::Null }},
        "kv": std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into()),
    })));
    let status_w = status.clone();
    let profile: Value = std::fs::read_to_string(&profile_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
    std::thread::spawn(move || worker(models, jrx, rtx, disk, status_w));
    rrx.recv()?.map_err(|e| anyhow!(e))?;
    let _ = has_precise;
    let server = tiny_http::Server::http((host, port)).map_err(|e| anyhow!("{e}"))?;
    let ctx = Arc::new(Ctx {
        jobs: Mutex::new(jtx),
        default_effort: effort,
        max_ctx: ctx_len,
        status,
        profile,
    });
    eprintln!("inkwell listening on http://{host}:{port}  (GUI: /  OpenAI: /v1  Ollama: /api)");
    for req in server.incoming_requests() {
        let ctx = ctx.clone();
        std::thread::spawn(move || handle(&ctx, g, req));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
}
