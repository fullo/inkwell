//! Qwen4 (GGUF arch `qwen4exp`) behind the same HTTP server as Inkling: the chat template with tools and reasoning
//! effort, the parser of its output (`<think>`, `<tool_call>` XML) and the worker that owns the Qwen4 engine.
//!
//! The worker reuses the state across requests: the engine's own state when the new prompt continues the tokens it
//! holds, else the longest snapshot (qwen4_gpu.rs `Snap`: the recurrent state and the KV rows) whose tokens the
//! prompt starts with, in host memory or in the disk cache. Snapshots are taken at the end of every prompt, before
//! its last message and after each message marked with `cache_control`; the client's ones and, for prompts of at
//! least --kv-cache-min tokens, the other two go to the disk cache after the answer (files signed with the model,
//! the LoRA state and the KV layout).

use super::*;
use anyhow::bail;
use crate::qwen4;

/// The model name the clients see.
pub(super) const NAME: &str = "qwen4-35b-a3b";

/// The template's markers the parser looks for (control tokens in Qwen4's vocabulary).
const MARKERS: [&[u8]; 4] = [b"<think>", b"</think>", b"<tool_call>", b"</tool_call>"];

/// Snapshots kept in host memory, and their bytes at most (66 MB of recurrent state each, plus the KV rows).
pub(super) const MAX_SNAPS: usize = 8;
const MAX_SNAP_BYTES: usize = 6 << 30;

/// The template's reasoning effort for the server's 0..1 scale (none 0, minimal 0.1, low 0.2, medium 0.7, high 0.9,
/// max 0.99): off, low, high or xhigh.
pub(super) fn effort_name(e: f32) -> &'static str {
    if e <= 0.0 {
        "off"
    } else if e <= 0.3 {
        "low"
    } else if e <= 0.9 {
        "high"
    } else {
        "xhigh"
    }
}

/// JSON as Python's `json.dumps(ensure_ascii=False)` writes it (the template's `tojson`): ", " and ": " separators.
fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter().map(|(k, x)| format!("{}: {}", Value::String(k.clone()), py_json(x))).collect::<Vec<_>>().join(", ")
        ),
        x => x.to_string(),
    }
}

/// A function spec in the usual key order (name, description, parameters, then the rest).
fn py_function(f: &Value) -> String {
    let Some(o) = f.as_object() else { return py_json(f) };
    let mut parts = Vec::new();
    for k in ["name", "description", "parameters"] {
        if let Some(x) = o.get(k) {
            parts.push(format!("\"{k}\": {}", py_json(x)));
        }
    }
    for (k, x) in o {
        if !["name", "description", "parameters"].contains(&k.as_str()) {
            parts.push(format!("{}: {}", Value::String(k.clone()), py_json(x)));
        }
    }
    format!("{{{}}}", parts.join(", "))
}

fn content_text(c: &Value) -> String {
    match c {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(_) => content_parts(c).concat(),
        x => py_json(x),
    }
}

fn reasoning_text(m: &Value) -> String {
    let r = m.get("reasoning_content").or(m.get("reasoning")).or(m.get("thinking"));
    match r {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(a)) => a
            .iter()
            .map(|p| match p {
                Value::String(s) => s.clone(),
                Value::Object(o) => o.get("text").or(o.get("thinking")).and_then(Value::as_str).unwrap_or("").to_string(),
                _ => String::new(),
            })
            .collect::<String>()
            .trim()
            .to_string(),
        _ => String::new(),
    }
}

fn render_tool_calls(calls: &[Value]) -> String {
    let mut s = String::new();
    for tc in calls {
        let f = tc.get("function").filter(|f| f.is_object()).unwrap_or(tc);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        let args = match f.get("arguments").or(f.get("input")) {
            Some(Value::String(a)) => serde_json::from_str(a).unwrap_or(json!({})),
            Some(v) => v.clone(),
            None => json!({}),
        };
        s += &format!("<tool_call>\n<function={name}>\n");
        if let Some(o) = args.as_object() {
            for (k, v) in o {
                let v = match v {
                    Value::String(x) => x.clone(),
                    x => py_json(x),
                };
                s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
            }
        }
        s += "</function>\n</tool_call>";
    }
    s
}

/// The prompt of Qwen4's chat template (GGUF tokenizer.chat_template) for OpenAI- or Ollama-shaped messages, with
/// the generation prompt. Marks: (byte offset in the prompt, 0 for a client checkpoint, 1 for the automatic one
/// before the last message).
pub(super) fn render(messages: &[Value], tools: Option<&Vec<Value>>, effort: f32) -> Result<(String, Vec<Mark>)> {
    let effort = effort_name(effort);
    let mut marks: Vec<Mark> = Vec::new();
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for t in tools {
            let f = match t.get("function") {
                Some(f) => f,
                None => t,
            };
            s += &format!("{{\"type\": \"function\", \"function\": {}}}\n", py_function(f));
        }
        s += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    s += "<|im_end|>\n";
    if tools.is_some_and(|t| t.iter().any(|t| t.get("cache_control").is_some_and(|c| !c.is_null()))) {
        marks.push((s.len(), 0));
    }
    for (i, m) in messages.iter().enumerate() {
        if i + 1 == messages.len() && i > 0 {
            marks.push((s.len(), 1));
        }
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = content_text(m.get("content").unwrap_or(&Value::Null));
        match role {
            "system" | "developer" => s += &format!("<|im_start|>system\n{content}<|im_end|>\n"),
            "user" => s += &format!("<|im_start|>user\n{content}<|im_end|>\n"),
            "assistant" => {
                s += &format!("<|im_start|>assistant\n<think>{}</think>{}", reasoning_text(m), content.trim());
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    s += &render_tool_calls(calls);
                }
                s += "<|im_end|>\n";
            }
            "tool" => s += &format!("<|im_start|>tool\n{content}\n<|im_end|>\n"),
            r => return Err(anyhow!("unknown message role: {r}")),
        }
        if has_cache_mark(m) {
            marks.push((s.len(), 0));
        }
    }
    s += "<|im_start|>assistant\n<think>";
    if effort == "off" {
        s += "</think>";
    }
    Ok((s, marks))
}

/// A parameter value of a tool call: JSON when it reads as an object, an array, a number, true, false or null,
/// else the text.
fn param_value(v: &str) -> Value {
    let t = v.trim();
    let json_like = t.starts_with('{') || t.starts_with('[') || matches!(t, "true" | "false" | "null") || t.parse::<f64>().is_ok();
    if json_like {
        if let Ok(x) = serde_json::from_str::<Value>(t) {
            return x;
        }
    }
    Value::String(v.to_string())
}

/// `<function=NAME>\n<parameter=P>\nV\n</parameter>\n...</function>` (the text between `<tool_call>` and
/// `</tool_call>`).
pub(super) fn parse_tool_call(inner: &str) -> Option<(String, Value)> {
    let a = inner.find("<function=")? + "<function=".len();
    let b = a + inner[a..].find('>')?;
    let name = inner[a..b].trim().to_string();
    let mut args = Map::new();
    let mut rest = &inner[b + 1..];
    while let Some(p) = rest.find("<parameter=") {
        let k0 = p + "<parameter=".len();
        let k1 = k0 + rest[k0..].find('>')?;
        let key = rest[k0..k1].trim().to_string();
        let body = &rest[k1 + 1..];
        let end = body.find("</parameter>").unwrap_or(body.len());
        let mut v = &body[..end];
        v = v.strip_prefix('\n').unwrap_or(v);
        v = v.strip_suffix('\n').unwrap_or(v);
        args.insert(key, param_value(v));
        rest = &body[(end + "</parameter>".len()).min(body.len())..];
    }
    (!name.is_empty()).then_some((name, Value::Object(args)))
}

/// Splits Qwen4's output into thinking, answer and tool calls as it streams.
struct Parser {
    /// 1 thinking, 2 answer, 3 inside a tool call
    mode: u8,
    bytes: Vec<u8>,
    pending: String,
    answer: String,
    /// no answer text sent yet (its leading white space is dropped)
    answer_start: bool,
    calls: usize,
}

impl Parser {
    fn new(thinking: bool) -> Self {
        Parser { mode: if thinking { 1 } else { 2 }, bytes: Vec::new(), pending: String::new(), answer: String::new(), answer_start: true, calls: 0 }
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

    fn push(&mut self, piece: &[u8], tx: &Sender<Ev>) {
        self.bytes.extend_from_slice(piece);
        // complete UTF-8 only
        let valid = match std::str::from_utf8(&self.bytes) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        let s = String::from_utf8_lossy(&self.bytes[..valid]).into_owned();
        self.bytes.drain(..valid);
        self.pending += &s;
        self.drain(tx, false);
    }

    fn drain(&mut self, tx: &Sender<Ev>, end: bool) {
        loop {
            let marker = match self.mode {
                1 => "</think>",
                2 => "<tool_call>",
                _ => "</tool_call>",
            };
            if let Some(p) = self.pending.find(marker) {
                let before: String = self.pending[..p].to_string();
                self.pending.drain(..p + marker.len());
                match self.mode {
                    1 => {
                        let t = before.trim_end();
                        if !t.is_empty() {
                            let _ = tx.send(Ev::Thinking(t.to_string()));
                        }
                        self.mode = 2;
                    }
                    2 => {
                        let t = before.trim_end();
                        if !t.is_empty() {
                            self.send_text(t, tx);
                        }
                        self.mode = 3;
                    }
                    _ => {
                        match parse_tool_call(&before) {
                            Some((name, args)) => {
                                self.calls += 1;
                                let _ = tx.send(Ev::ToolCall { name, args });
                            }
                            None => self.send_text(&format!("<tool_call>{before}</tool_call>"), tx),
                        }
                        self.mode = 2;
                    }
                }
                continue;
            }
            // send what cannot be the start of the marker; inside a tool call, keep everything
            if self.mode == 3 {
                if end {
                    let t = format!("<tool_call>{}", std::mem::take(&mut self.pending));
                    self.send_text(&t, tx);
                }
                return;
            }
            let mut keep = 0;
            if !end {
                for k in (1..marker.len()).rev() {
                    if self.pending.len() >= k && self.pending.is_char_boundary(self.pending.len() - k) && marker.starts_with(&self.pending[self.pending.len() - k..]) {
                        keep = k;
                        break;
                    }
                }
            }
            let mut cut = self.pending.len() - keep;
            if !end {
                // white space right before a marker is dropped with it: hold it back too
                cut = self.pending[..cut].trim_end().len();
            }
            if cut == 0 {
                return;
            }
            let t: String = self.pending.drain(..cut).collect();
            if self.mode == 1 {
                let _ = tx.send(Ev::Thinking(t));
            } else {
                self.send_text(&t, tx);
            }
            return;
        }
    }
}

/// xorshift64*
pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

/// The next token: greedy at temperature 0, else from the softmax at the temperature within top_p.
pub(super) fn sample(logits: &[f32], temp: f32, top_p: f32, rng: &mut Rng) -> u32 {
    let (mut best, mut mx) = (0usize, f32::NEG_INFINITY);
    for (i, &l) in logits.iter().enumerate() {
        if l > mx {
            mx = l;
            best = i;
        }
    }
    if temp <= 0.0 {
        return best as u32;
    }
    // tokens within e^-16 of the best one (the rest weigh less than 1e-7 each)
    let floor = mx - 16.0 * temp;
    let mut c: Vec<(u32, f32)> = logits.iter().enumerate().filter(|&(_, &l)| l >= floor).map(|(i, &l)| (i as u32, ((l - mx) / temp).exp())).collect();
    if top_p < 1.0 {
        // the most likely first, cut where they reach top_p
        c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let total: f32 = c.iter().map(|x| x.1).sum();
        let mut acc = 0.0;
        let mut keep = c.len();
        for (i, x) in c.iter().enumerate() {
            acc += x.1 / total;
            if acc >= top_p {
                keep = i + 1;
                break;
            }
        }
        c.truncate(keep);
    }
    let total: f32 = c.iter().map(|x| x.1).sum();
    let mut r = rng.next_f32() * total;
    for x in &c {
        r -= x.1;
        if r <= 0.0 {
            return x.0;
        }
    }
    c[c.len() - 1].0
}

/// Guidance for agent harnesses, served with the profile.
pub(super) fn hints() -> Value {
    json!([
        "Put stable content first and append new turns at the end: a prompt that continues the tokens in the engine, or starts like an earlier prompt up to its end, the start of its last message or a message with cache_control, resumes from there instead of reading everything again.",
        "Snapshots of the state (up to 8, 6 GB) stay in host memory; checkpoints the client asks for, and the end and the last message of prompts of at least --kv-cache-min tokens, also go to the disk cache (--kv-cache-dir, --kv-cache-gb) and survive a restart.",
        "Model 'qwen4-35b-a3b'; with serve --lora FILE, 'qwen4-35b-a3b-uncensored' turns the adapter on for that request (the state is not reused across the switch).",
        "reasoning_effort: none (off), minimal/low (low), medium/high (high), max/xhigh (xhigh). Tool calls use the template's XML format and come back as OpenAI/Anthropic/Ollama tool calls."
    ])
}

/// What `serve` needs to run Qwen4.
pub struct Q4Models {
    pub files: &'static qwen4::Files,
    pub lora: Option<std::path::PathBuf>,
    pub ctx: usize,
    pub disk: Option<DiskConf>,
}

struct Q4 {
    eng: qwen4::gpu::Engine<'static>,
    lora_on: bool,
    has_lora: bool,
    /// host snapshots, the most recently used last
    snaps: Vec<qwen4::gpu::Snap>,
    disk: Option<Disk>,
    /// the model part of the disk signature (name, file bytes, LoRA id, KV layout, context)
    sig_base: String,
}

/// The disk cache of snapshots: files `q4-<hash>-<tokens>.q4snap` in the --kv-cache-dir folder.
struct Disk {
    conf: DiskConf,
    /// the files with this engine's signature: path and tokens
    files: Vec<(std::path::PathBuf, Vec<u32>)>,
}

impl Q4 {
    fn sig(&self) -> String {
        format!("{}:lora-{}", self.sig_base, if self.lora_on { "on" } else { "off" })
    }

    /// Scan the cache folder for the files of the current signature.
    fn scan(&mut self) {
        let sig = self.sig();
        let Some(d) = self.disk.as_mut() else { return };
        d.files.clear();
        let Ok(rd) = std::fs::read_dir(&d.conf.dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("q4snap") {
                continue;
            }
            let head = std::fs::File::open(&p).map(std::io::BufReader::new).map_err(anyhow::Error::from).and_then(|mut f| qwen4::gpu::Snap::read_head(&mut f));
            if let Ok((s, toks)) = head {
                if s == sig {
                    d.files.push((p, toks));
                }
            }
        }
    }

    fn keep(&mut self, s: qwen4::gpu::Snap) {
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
            let path = d.conf.dir.join(format!("q4-{h:016x}-{p}.q4snap"));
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
        // the budget, over every .q4snap file of the folder
        let mut all: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = std::fs::read_dir(&d.conf.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("q4snap"))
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
}

/// The token position of a byte offset of the prompt, when the tokens of the text before it are a prefix of the
/// prompt's tokens (a cut right before a control token).
pub(super) fn token_cut(tok: &Tokenizer, prompt: &str, off: usize, toks: &[u32]) -> Option<usize> {
    if off == 0 || off >= prompt.len() || !prompt.is_char_boundary(off) {
        return None;
    }
    let t = tok.encode(&prompt[..off]);
    (t.len() < toks.len() && toks[..t.len()] == t[..]).then_some(t.len())
}

/// Runs one request; returns the prompt's tokens and the positions of its snapshots to save to disk.
fn q4_job(q: &mut Q4, tok: &Tokenizer, job: &Job, im_end: u32, status: &Arc<Mutex<Value>>) -> Result<(Vec<u32>, Vec<usize>)> {
    let toks = tok.encode(&job.prompt);
    let max_ctx = q.eng.max_ctx();
    if toks.is_empty() {
        bail!("empty prompt");
    }
    if toks.len() + 1 >= max_ctx {
        bail!("the prompt has {} tokens, the context {max_ctx}", toks.len());
    }
    let queue_s = job.queued.elapsed().as_secs_f64();
    let t0 = Instant::now();
    // the LoRA: a state computed with the other setting is not reused
    let want = q.has_lora && crate::lora::wanted_by_name(&job.model);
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
    // a longer one on disk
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
    let mut disk_s = None;
    if let Some(path) = from_disk {
        let t = Instant::now();
        let sig = q.sig();
        let r = std::fs::File::open(&path).map(std::io::BufReader::new).map_err(anyhow::Error::from).and_then(|mut f| qwen4::gpu::Snap::read_from(&mut f, &sig));
        match r.and_then(|s| q.eng.restore(&s).map(|_| s)) {
            Ok(s) => {
                eprintln!("disk cache: {} tokens restored in {:.2}s", s.pos, t.elapsed().as_secs_f64());
                disk_s = Some(t.elapsed().as_secs_f64());
                q.keep(s);
            }
            Err(e) => {
                eprintln!("disk cache: {} not usable: {e:#}", path.display());
                if let Some(d) = q.disk.as_mut() {
                    d.files.retain(|f| f.0 != path);
                }
                // back to what memory offers
                start = if live { held.len() } else { 0 };
                pick = q.snaps.iter().enumerate().filter(|(_, s)| {
                    let p = s.pos;
                    p > start && p < toks.len() && s.tokens() == &toks[..p] && (s.has_kv() || (held.len() >= p && held[..p] == toks[..p]))
                }).max_by_key(|(_, s)| s.pos).map(|(i, _)| i);
                if let Some(i) = pick {
                    start = q.snaps[i].pos;
                }
            }
        }
    }
    if disk_s.is_none() {
        if let Some(i) = pick {
            let s = q.snaps.remove(i);
            q.eng.restore(&s)?;
            q.snaps.push(s);
        } else if !live {
            q.eng.reset()?;
        }
    }
    let _ = disk_s;
    // cuts: client checkpoints, the automatic one before the last message, the end of the prompt
    let mut cuts: Vec<usize> = job.marks.iter().filter_map(|&(off, _)| token_cut(tok, &job.prompt, off, &toks)).filter(|&p| p > start).collect();
    cuts.push(toks.len());
    cuts.sort_unstable();
    cuts.dedup();
    let mut logits = Vec::new();
    let mut at = start;
    for &c in &cuts {
        let rows = q.eng.prefill(&toks[at..c], false)?;
        logits = rows.into_iter().last().unwrap_or_default();
        at = c;
        if !q.snaps.iter().any(|s| s.tokens() == &toks[..c]) {
            let s = q.eng.snapshot(true)?;
            q.keep(s);
        }
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    {
        let mut st = status.lock().unwrap();
        st["cached_tokens"] = json!(q.eng.pos);
    }
    let checkpoints: Vec<usize> = job
        .marks
        .iter()
        .filter(|m| m.1 == 0)
        .filter_map(|&(off, _)| token_cut(tok, &job.prompt, off, &toks))
        .filter(|&p| q.snaps.iter().any(|s| s.tokens() == &toks[..p]))
        .collect();
    // to the disk cache after the answer: the client's checkpoints; the end and the last message of long prompts
    let mut to_save = checkpoints.clone();
    if q.disk.as_ref().is_some_and(|d| toks.len() >= d.conf.min_tokens) {
        to_save.extend(cuts.iter().copied());
    }
    // generation
    let t1 = Instant::now();
    let thinking = job.prompt.ends_with("<think>");
    let mut parser = Parser::new(thinking);
    let mut rng = Rng(job.seed | 1);
    let room = max_ctx - toks.len() - 1;
    let mut guard = job.loop_guard.map(|c| (LoopGuard::new(c), LoopGuard::new(c.for_answer())));
    let mut loop_stop: Option<LoopStop> = None;
    let mut out: Vec<u32> = Vec::new();
    let mut reason = "length";
    let lru0 = q.eng.lru_stats()?;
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
        if next == im_end || next == tok.eos {
            reason = "stop";
            break;
        }
        let before = parser.answer.len();
        // the markers of the template are control tokens: their text goes to the parser, other control tokens are dropped
        let piece = tok.token_bytes(next);
        let piece = if tok.is_special(next) && !MARKERS.contains(&piece.as_slice()) { Vec::new() } else { piece };
        parser.push(&piece, &job.tx);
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
    parser.drain(&job.tx, true);
    if let (Some(a), Some(b)) = (lru0, q.eng.lru_stats()?) {
        let (sw, picks) = (b[0] - a[0], (b[1] - a[1]).max(1));
        eprintln!(
            "expert cache: {sw} experts brought from RAM in {} tokens ({:.2}% of the picks)",
            out.len(),
            100.0 * sw as f64 / picks as f64
        );
    }
    if parser.calls > 0 && reason == "stop" {
        reason = "tool_calls";
    }
    let decode_s = t1.elapsed().as_secs_f64();
    eprintln!(
        "qwen4: {} prompt tokens ({start} reused) in {prefill_s:.2}s, {} generated in {decode_s:.2}s ({:.1} tok/s), {reason}",
        toks.len(),
        out.len(),
        out.len() as f64 / decode_s.max(1e-9)
    );
    status.lock().unwrap()["cached_tokens"] = json!(q.eng.pos);
    let seen = guard.as_ref().map_or((None, None), |(t, a)| (Some(t.max_repeats()), Some(a.max_repeats())));
    let loop_info = loop_info(job, "qwen4", loop_stop.as_ref(), seen, [toks.len(), start, out.len(), max_ctx]);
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

pub(super) fn worker(models: Q4Models, rx: Receiver<Job>, ready: Sender<Result<(), String>>, status: Arc<Mutex<Value>>) {
    let load = || -> Result<(Q4, Tokenizer)> {
        let t = Instant::now();
        let tok = Tokenizer::load(models.files.meta())?;
        let mut m = qwen4::Model::load(models.files)?;
        let has_lora = match &models.lora {
            Some(p) => {
                m.set_lora(p)?;
                true
            }
            None => false,
        };
        let m: &'static qwen4::Model = Box::leak(Box::new(m));
        let eng = qwen4::gpu::Engine::new(m, models.ctx)?;
        if has_lora {
            eng.set_lora(false)?;
        }
        eprintln!("qwen4 ready in {:.1}s (context {})", t.elapsed().as_secs_f64(), models.ctx);
        let g = models.files.meta();
        let lora_id = models.lora.as_ref().map_or("none".to_string(), |p| {
            format!("{}:{}", p.file_name().and_then(|n| n.to_str()).unwrap_or("?"), std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        });
        let sig_base = format!(
            "qwen4:{}:{}:adapter-{lora_id}:kv-{}:ctx-{}",
            g.kv.get("general.name").and_then(|v| v.as_str()).unwrap_or("?"),
            models.files.bytes(),
            std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into()),
            models.ctx
        );
        let disk = models.disk.clone().map(|conf| {
            let _ = std::fs::create_dir_all(&conf.dir);
            Disk { conf, files: Vec::new() }
        });
        let mut q = Q4 { eng, lora_on: false, has_lora, snaps: Vec::new(), disk, sig_base };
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
    let im_end = tok.token_id("<|im_end|>").unwrap_or(u32::MAX);
    {
        let mut st = status.lock().unwrap();
        st["current_mode"] = json!("qwen4");
        st["engine"] = json!({"mode": "qwen4", "context": models.ctx, "vram_used_gib": crate::vram::gib(q.eng.vram_bytes),
                              "experts_in_ram_gib": crate::vram::gib(q.eng.host_bytes), "all_in_vram": q.eng.host_bytes == 0});
    }
    let _ = ready.send(Ok(()));
    for job in rx {
        if job.suspend_only {
            let _ = job.tx.send(Ev::Text("qwen4: the state is kept in memory only".to_string()));
            continue;
        }
        status.lock().unwrap()["activity"] = json!("generating");
        match q4_job(&mut q, &tok, &job, im_end, &status) {
            Ok((toks, at)) => {
                // the answer is complete for the client once its channel closes; the save comes after it
                drop(job);
                if !at.is_empty() {
                    status.lock().unwrap()["activity"] = json!("saving to the disk cache");
                    q.save(&toks, &at);
                }
            }
            Err(e) => {
                // a failed step leaves the state unknown: start clean
                q.snaps.clear();
                let _ = q.eng.reset();
                let _ = job.tx.send(Ev::Error(format!("{e:#}")));
            }
        }
        status.lock().unwrap()["activity"] = Value::Null;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_like_the_jinja_template() {
        let msgs = vec![
            json!({"role": "system", "content": "Sei un assistente."}),
            json!({"role": "user", "content": "Ciao, come va?"}),
            json!({"role": "assistant", "content": "  Bene, grazie!  "}),
            json!({"role": "user", "content": "Riassumi."}),
        ];
        let (s, marks) = render(&msgs, None, 0.0).unwrap();
        assert_eq!(
            s,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nSei un assistente.<|im_end|>\n<|im_start|>user\nCiao, come va?<|im_end|>\n<|im_start|>assistant\n<think></think>Bene, grazie!<|im_end|>\n<|im_start|>user\nRiassumi.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(marks.len(), 1);
        assert!(s[marks[0].0..].starts_with("<|im_start|>user\nRiassumi."));
        let (s, _) = render(&msgs[1..2], None, 0.9).unwrap();
        assert_eq!(s, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nCiao, come va?<|im_end|>\n<|im_start|>assistant\n<think>");
    }

    #[test]
    fn renders_tools_and_tool_calls() {
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})];
        let msgs = vec![
            json!({"role": "user", "content": "Meteo a Roma?"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Roma\", \"days\": 2}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "sole, 20 gradi"}),
        ];
        let (s, _) = render(&msgs, Some(&tools), 0.2).unwrap();
        let want = "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather of a city\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"], \"type\": \"object\"}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nMeteo a Roma?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nRoma\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nsole, 20 gradi\n<|im_end|>\n<|im_start|>assistant\n<think>";
        assert_eq!(s, want);
    }

    #[test]
    fn parses_the_output() {
        let (tx, rx) = channel();
        let mut p = Parser::new(true);
        for piece in ["Penso", " un po'.</th", "ink>\n\nEcco:", " <tool", "_call>\n<function=get_weather>\n<parameter=city>\nRoma\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"] {
            p.push(piece.as_bytes(), &tx);
        }
        p.drain(&tx, true);
        drop(tx);
        let evs: Vec<Ev> = rx.iter().collect();
        let mut think = String::new();
        let mut text = String::new();
        let mut calls = Vec::new();
        for e in evs {
            match e {
                Ev::Thinking(t) => think += &t,
                Ev::Text(t) => text += &t,
                Ev::ToolCall { name, args } => calls.push((name, args)),
                _ => {}
            }
        }
        assert_eq!(think, "Penso un po'.");
        assert_eq!(text, "Ecco:");
        assert_eq!(calls, vec![("get_weather".to_string(), json!({"city": "Roma", "days": 2}))]);
    }
}
