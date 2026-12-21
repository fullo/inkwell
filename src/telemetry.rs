//! Telemetry for the teaching console (`/console`): what the engine is doing, how the experts are routed and
//! where the memory goes. The cheap numbers (phases, times, token counts) are always kept; the expert routing
//! is recorded on the GPU only while a console polls `/v1/inkwell/telemetry` (see `Engine::set_trace`), and
//! the GPU sensors (NVML) are read once a second only then.

use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A console counts as open while it polled within this time.
const OPEN_FOR: Duration = Duration::from_secs(5);
/// Tokens kept for the token-by-token view.
const KEEP_TOKENS: usize = 256;
/// Finished requests kept.
const KEEP_REQUESTS: usize = 20;
/// Upper bound of the pause between tokens in token-by-token mode.
const MAX_DELAY_MS: u64 = 5000;

struct TokenRec {
    seq: u64,
    pos: usize,
    text: String,
    /// expert ids and weights per visit, in visit order: [visit][k]
    ids: Vec<i32>,
    w: Vec<f32>,
    alts: Vec<(String, f32)>,
    /// bytes read over PCIe for the experts of this token kept in host memory
    pcie_bytes: usize,
}

#[derive(Default)]
struct Static {
    model: String,
    mode: String,
    max_ctx: usize,
    n_expert: usize,
    k: usize,
    /// (slot, layer, pass, swa) in visit order
    visits: Vec<(usize, usize, usize, bool)>,
    expert_bytes: Vec<usize>,
    host_expert_bytes: Vec<usize>,
    host_experts: Vec<Vec<usize>>,
    layer_dense_bytes: Vec<usize>,
    head_bytes: usize,
    vram_used: usize,
    host_weight_bytes: usize,
    kv_desc: String,
    kv_reserve: usize,
    kv_per_tok: usize,
}

struct Request {
    id: u64,
    started: Instant,
    prompt_tokens: usize,
    reused: usize,
    prefill_s: Option<f64>,
    gen_tokens: usize,
    decode_started: Option<Instant>,
    decode_s: f64,
    reason: String,
    traced: bool,
    /// bytes of experts read from RAM over PCIe by the generated tokens, and how many tokens were counted
    pcie_bytes: u64,
    pcie_tokens: usize,
    /// true when `pcie_bytes` comes from the expert cache (experts move between RAM and VRAM)
    expert_cache: bool,
}

struct Console {
    last_poll: Option<Instant>,
    token_mode: bool,
    delay_ms: u64,
    st: Static,
    phase: &'static str,
    phase_since: Instant,
    pos: usize,
    req: Option<Request>,
    next_req: u64,
    done: VecDeque<Value>,
    /// per slot × expert counts, for the current/last request and since the console reset
    hist_pre: Vec<u64>,
    hist_dec: Vec<u64>,
    total_pre: Vec<u64>,
    total_dec: Vec<u64>,
    tokens: VecDeque<TokenRec>,
    token_seq: u64,
    gpu: Value,
    /// expert cache: its byte counter at the last token
    lru_bytes: Option<u64>,
}

fn console() -> &'static Mutex<Console> {
    static C: OnceLock<Mutex<Console>> = OnceLock::new();
    C.get_or_init(|| {
        Mutex::new(Console {
            last_poll: None,
            token_mode: false,
            delay_ms: 400,
            st: Static::default(),
            phase: "loading",
            phase_since: Instant::now(),
            pos: 0,
            req: None,
            next_req: 1,
            done: VecDeque::new(),
            hist_pre: Vec::new(),
            hist_dec: Vec::new(),
            total_pre: Vec::new(),
            total_dec: Vec::new(),
            tokens: VecDeque::new(),
            token_seq: 0,
            gpu: Value::Null,
            lru_bytes: None,
        })
    })
}

fn lock() -> std::sync::MutexGuard<'static, Console> {
    console().lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a console is watching (the worker records the routing kernels only then), and whether it is in the
/// token-by-token view (only that one shows the next-token candidates).
pub fn wanted() -> (bool, bool) {
    let c = lock();
    let open = c.last_poll.is_some_and(|t| t.elapsed() < OPEN_FOR);
    (open, open && c.token_mode)
}

fn set_phase(c: &mut Console, p: &'static str) {
    if c.phase != p {
        c.phase = p;
        c.phase_since = Instant::now();
    }
}

pub fn loading(mode: &str) {
    let mut c = lock();
    c.st.mode = mode.to_string();
    set_phase(&mut c, "loading");
}

/// The weights of a mode are loaded: what the console needs to draw the model and its memory.
pub fn engine_ready(model: &str, mode: &str, eng: &crate::gpu::Engine) {
    let mut c = lock();
    let ns = eng.n_slots();
    c.st = Static {
        model: model.to_string(),
        mode: mode.to_string(),
        max_ctx: eng.max_ctx,
        n_expert: eng.cfg.n_expert,
        k: eng.cfg.n_expert_used,
        visits: eng.visits(),
        expert_bytes: eng.expert_bytes.clone(),
        host_expert_bytes: eng.host_expert_bytes.clone(),
        host_experts: eng.host_experts.clone(),
        layer_dense_bytes: eng.layer_dense_bytes.clone(),
        head_bytes: eng.head_bytes,
        vram_used: eng.vram_used,
        host_weight_bytes: eng.host_weight_bytes,
        kv_desc: eng.kv_desc.clone(),
        kv_reserve: eng.kv_reserve,
        kv_per_tok: eng.kv_per_tok,
    };
    let n = ns * eng.cfg.n_expert;
    let c = &mut *c;
    for h in [&mut c.hist_pre, &mut c.hist_dec, &mut c.total_pre, &mut c.total_dec] {
        if h.len() != n {
            *h = vec![0; n];
        }
    }
    set_phase(c, "idle");
}

pub fn begin_request(prompt_tokens: usize, reused: usize, traced: bool) {
    let mut c = lock();
    let id = c.next_req;
    c.next_req += 1;
    c.req = Some(Request {
        id,
        started: Instant::now(),
        prompt_tokens,
        reused,
        prefill_s: None,
        gen_tokens: 0,
        decode_started: None,
        decode_s: 0.0,
        reason: String::new(),
        traced,
        pcie_bytes: 0,
        pcie_tokens: 0,
        expert_cache: false,
    });
    c.hist_pre.iter_mut().for_each(|x| *x = 0);
    c.hist_dec.iter_mut().for_each(|x| *x = 0);
    c.pos = reused;
    set_phase(&mut c, "prefill");
}

/// Prefill finished; `hist` is the per-slot × expert count read from the GPU (empty when not traced).
pub fn prefill_done(prefill_s: f64, pos: usize, hist: &[i32]) {
    let mut c = lock();
    let c = &mut *c;
    if hist.len() == c.hist_pre.len() {
        for (i, &h) in hist.iter().enumerate() {
            c.hist_pre[i] += h.max(0) as u64;
            c.total_pre[i] += h.max(0) as u64;
        }
    }
    c.pos = pos;
    if let Some(r) = &mut c.req {
        r.prefill_s = Some(prefill_s);
        r.decode_started = Some(Instant::now());
    }
    set_phase(c, "decode");
}

/// One decoded token: `fed` went through the layers at position `pos`, `tr` is what it did.
pub fn token(fed: u32, pos: usize, tr: Option<&crate::gpu::TokenTrace>, tok: &crate::tokenizer::Tokenizer) {
    let mut c = lock();
    let c = &mut *c;
    c.pos = pos + 1;
    if let Some(r) = &mut c.req {
        r.gen_tokens += 1;
    }
    let Some(tr) = tr else { return };
    let k = c.st.k;
    let ne = c.st.n_expert;
    let mut ids = Vec::with_capacity(c.st.visits.len() * k);
    let mut w = Vec::with_capacity(c.st.visits.len() * k);
    let mut pcie = 0usize;
    for &(slot, layer, _, _) in &c.st.visits {
        for j in 0..k {
            let e = tr.ids.get(slot * k + j).copied().unwrap_or(-1);
            ids.push(e);
            w.push(tr.w.get(slot * k + j).copied().unwrap_or(0.0));
            if e >= 0 && (e as usize) < ne {
                let i = slot * ne + e as usize;
                if i < c.hist_dec.len() {
                    c.hist_dec[i] += 1;
                    c.total_dec[i] += 1;
                }
                if tr.lru_bytes.is_none() {
                    pcie += c.st.host_experts.get(layer).and_then(|h| h.get(e as usize)).copied().unwrap_or(0);
                }
            }
        }
    }
    if let Some(b) = tr.lru_bytes {
        // expert cache: what it brought from RAM for this token
        pcie = b.saturating_sub(c.lru_bytes.unwrap_or(b)) as usize;
        c.lru_bytes = Some(b);
    }
    if let Some(r) = &mut c.req {
        r.pcie_bytes += pcie as u64;
        r.pcie_tokens += 1;
        r.expert_cache = tr.lru_bytes.is_some();
    }
    let alts = tr.alt_ids.iter().zip(&tr.alt_p).map(|(&id, &p)| (token_text(tok, id), p)).collect();
    c.token_seq += 1;
    let seq = c.token_seq;
    c.tokens.push_back(TokenRec { seq, pos, text: token_text(tok, fed), ids, w, alts, pcie_bytes: pcie });
    while c.tokens.len() > KEEP_TOKENS {
        c.tokens.pop_front();
    }
}

/// A token as text; a token holding only part of a UTF-8 character shows its bytes (<0xE2>) instead of "\u{fffd}".
fn token_text(tok: &crate::tokenizer::Tokenizer, id: u32) -> String {
    let b = tok.token_bytes(id);
    match std::str::from_utf8(&b) {
        Ok(s) => s.to_string(),
        Err(_) => {
            let s = String::from_utf8_lossy(&b);
            let mut out = String::new();
            let mut i = 0;
            // keep the valid part, show the bytes of the invalid ones
            for ch in s.chars() {
                if ch == '\u{fffd}' {
                    let n = std::str::from_utf8(&b[i..]).err().and_then(|e| e.error_len()).unwrap_or(b.len() - i).max(1);
                    for x in &b[i..i + n] {
                        out += &format!("<0x{x:02X}>");
                    }
                    i += n;
                } else {
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
            out
        }
    }
}

/// In token-by-token mode, wait between tokens so that a person can follow them (returns early on cancel).
/// Only while the console is open: a closed or paused page never slows generation.
pub fn pace(cancel: &AtomicBool) {
    let (on, ms) = {
        let c = lock();
        let open = c.last_poll.is_some_and(|t| t.elapsed() < OPEN_FOR);
        (open && c.token_mode, c.delay_ms)
    };
    if !on || ms == 0 {
        return;
    }
    let end = Instant::now() + Duration::from_millis(ms);
    while Instant::now() < end && !cancel.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(20).min(end - Instant::now()));
    }
}

/// With the expert cache the experts in RAM change during generation: the placement now (from Engine::host_experts_now).
pub fn placement(host_experts: Vec<Vec<usize>>) {
    let mut c = lock();
    let ne = c.st.n_expert.max(1);
    c.st.host_expert_bytes = host_experts.iter().map(|l| l.iter().sum::<usize>() / ne).collect();
    c.st.host_experts = host_experts;
}

pub fn end_request(reason: &str, decode_s: f64, gen_tokens: usize) {
    let mut c = lock();
    let c = &mut *c;
    if let Some(mut r) = c.req.take() {
        r.decode_s = decode_s;
        r.gen_tokens = gen_tokens;
        r.reason = reason.to_string();
        let v = request_json(&r, false);
        c.done.push_front(v);
        while c.done.len() > KEEP_REQUESTS {
            c.done.pop_back();
        }
        c.req = Some(r);
    }
    set_phase(c, "idle");
}

pub fn failed(msg: &str) {
    let n = lock().req.as_ref().map_or(0, |r| r.gen_tokens);
    end_request(&format!("error: {msg}"), 0.0, n);
}

fn request_json(r: &Request, live: bool) -> Value {
    let decode_s = if live { r.decode_started.map_or(0.0, |t| t.elapsed().as_secs_f64()) } else { r.decode_s };
    json!({
        "id": r.id,
        "prompt_tokens": r.prompt_tokens,
        "reused": r.reused,
        "prefill_s": r.prefill_s,
        "prefill_tps": r.prefill_s.filter(|&s| s > 0.0).map(|s| (r.prompt_tokens - r.reused) as f64 / s),
        "gen_tokens": r.gen_tokens,
        "decode_s": decode_s,
        "decode_tps": if decode_s > 0.0 { Some(r.gen_tokens as f64 / decode_s) } else { None },
        "elapsed_s": r.started.elapsed().as_secs_f64(),
        "reason": r.reason,
        "traced": r.traced,
        "pcie_bytes": r.pcie_bytes,
        "pcie_tokens": r.pcie_tokens,
        "expert_cache": r.expert_cache,
    })
}

/// POST /v1/inkwell/console: {"mode": "cumulative" | "token", "delay_ms": n, "reset": true}
pub fn configure(body: &Value) -> Value {
    let mut c = lock();
    if let Some(m) = body.get("mode").and_then(Value::as_str) {
        c.token_mode = m == "token";
    }
    if let Some(d) = body.get("delay_ms").and_then(Value::as_u64) {
        c.delay_ms = d.min(MAX_DELAY_MS);
    }
    if body.get("reset").and_then(Value::as_bool) == Some(true) {
        let c = &mut *c;
        for h in [&mut c.total_pre, &mut c.total_dec] {
            h.iter_mut().for_each(|x| *x = 0);
        }
        c.tokens.clear();
    }
    json!({"mode": if c.token_mode { "token" } else { "cumulative" }, "delay_ms": c.delay_ms})
}

fn hist_in_visit_order(st: &Static, h: &[u64]) -> Vec<Vec<u64>> {
    let ne = st.n_expert;
    st.visits.iter().map(|&(slot, ..)| h.get(slot * ne..(slot + 1) * ne).map_or_else(Vec::new, |s| s.to_vec())).collect()
}

/// GET /v1/inkwell/telemetry?since=N: everything the console draws; tokens newer than N only. Marks the console open.
pub fn snapshot(since: u64) -> Value {
    let first = {
        let mut c = lock();
        let first = !c.last_poll.is_some_and(|t| t.elapsed() < OPEN_FOR);
        c.last_poll = Some(Instant::now());
        first
    };
    if first {
        start_sensors();
    }
    let c = lock();
    let st = &c.st;
    let k = st.k;
    // bytes read per decoded token: every visit reads its dense weights and k experts, plus the output head
    let weights_per_tok: usize = st
        .visits
        .iter()
        .map(|&(_, l, _, _)| st.layer_dense_bytes.get(l).copied().unwrap_or(0) + k * st.expert_bytes.get(l).copied().unwrap_or(0))
        .sum::<usize>()
        + st.head_bytes;
    let pcie_expected: usize = st.visits.iter().map(|&(_, l, _, _)| k * st.host_expert_bytes.get(l).copied().unwrap_or(0)).sum();
    let tokens: Vec<Value> = c
        .tokens
        .iter()
        .filter(|t| t.seq > since)
        .map(|t| {
            json!({
                "seq": t.seq, "pos": t.pos, "text": t.text, "ids": t.ids,
                "w": t.w.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                "alts": t.alts.iter().map(|(s, p)| json!([s, (p * 10000.0).round() / 10000.0])).collect::<Vec<_>>(),
                "pcie_bytes": t.pcie_bytes,
            })
        })
        .collect();
    json!({
        "open_for_s": OPEN_FOR.as_secs(),
        "tracing_note": "the routing is recorded from the next request after the console opens",
        "config": {"mode": if c.token_mode { "token" } else { "cumulative" }, "delay_ms": c.delay_ms},
        "model": {
            "name": st.model, "version": env!("CARGO_PKG_VERSION"), "mode": st.mode, "max_ctx": st.max_ctx, "n_expert": st.n_expert, "k": k,
            "visits": st.visits.iter().map(|&(slot, layer, pass, swa)| json!({"slot": slot, "layer": layer, "pass": pass, "attn": if swa { "window" } else { "global" }})).collect::<Vec<_>>(),
            "expert_bytes": st.expert_bytes,
            "host_expert_bytes": st.host_expert_bytes,
            "host_experts": st.host_experts,
        },
        "memory": {
            "vram_used": st.vram_used,
            "host_weight_bytes": st.host_weight_bytes,
            "kv_type": st.kv_desc,
            "kv_reserved": st.kv_reserve,
            "kv_per_token": st.kv_per_tok,
            "kv_used": st.kv_per_tok * c.pos,
            "weights_read_per_token": weights_per_tok,
            "kv_read_per_token": st.kv_per_tok * c.pos,
            "pcie_per_token_expected": pcie_expected,
        },
        "state": {
            "phase": c.phase,
            "phase_s": c.phase_since.elapsed().as_secs_f64(),
            "pos": c.pos,
            "request": c.req.as_ref().map(|r| request_json(r, c.phase == "decode")),
        },
        "requests": c.done,
        "routing": {
            "request_prefill": hist_in_visit_order(st, &c.hist_pre),
            "request_decode": hist_in_visit_order(st, &c.hist_dec),
            "total_prefill": hist_in_visit_order(st, &c.total_pre),
            "total_decode": hist_in_visit_order(st, &c.total_dec),
        },
        "tokens": tokens,
        "last_token_seq": c.token_seq,
        "gpu": c.gpu,
    })
}

// ------------------------------------------------------------------------------------------------ NVML
// The driver's own library (nvml.dll / libnvidia-ml.so.1), loaded at run time: no new build dependency and no
// CUDA Toolkit. Read in its own thread once a second while a console is open, so it never touches the GPU stream.

static SENSORS: AtomicBool = AtomicBool::new(false);

fn start_sensors() {
    if SENSORS.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        #[cfg(not(target_os = "macos"))]
        let nv = Nvml::open();
        #[cfg(target_os = "macos")]
        let mac = apple::Gpu::open();
        loop {
            #[cfg(not(target_os = "macos"))]
            let v = nv.as_ref().map_or_else(|| json!({"error": "NVML not available"}), |n| n.read());
            #[cfg(target_os = "macos")]
            let v = mac.as_ref().map_or_else(|| json!({"error": "no Metal device"}), |g| g.read());
            {
                let mut c = lock();
                c.gpu = v;
                if !c.last_poll.is_some_and(|t| t.elapsed() < OPEN_FOR) {
                    break;
                }
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        SENSORS.store(false, Ordering::SeqCst);
    });
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
#[repr(C)]
#[derive(Default)]
struct Util {
    gpu: u32,
    mem: u32,
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
#[repr(C)]
#[derive(Default)]
struct Mem {
    total: u64,
    free: u64,
    used: u64,
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
type Dev = *mut std::ffi::c_void;

#[cfg_attr(target_os = "macos", allow(dead_code))]
struct Nvml {
    _lib: libloading::Library,
    dev: Dev,
    util: unsafe extern "C" fn(Dev, *mut Util) -> i32,
    mem: unsafe extern "C" fn(Dev, *mut Mem) -> i32,
    temp: unsafe extern "C" fn(Dev, u32, *mut u32) -> i32,
    power: unsafe extern "C" fn(Dev, *mut u32) -> i32,
    limit: unsafe extern "C" fn(Dev, *mut u32) -> i32,
    pcie: unsafe extern "C" fn(Dev, u32, *mut u32) -> i32,
    clock: unsafe extern "C" fn(Dev, u32, *mut u32) -> i32,
    link_gen: unsafe extern "C" fn(Dev, *mut u32) -> i32,
    width: unsafe extern "C" fn(Dev, *mut u32) -> i32,
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
impl Nvml {
    fn open() -> Option<Nvml> {
        let names: &[&str] = if cfg!(windows) {
            &["nvml.dll", "C:\\Windows\\System32\\nvml.dll", "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"]
        } else {
            &["libnvidia-ml.so.1", "libnvidia-ml.so"]
        };
        let lib = names.iter().find_map(|n| unsafe { libloading::Library::new(*n).ok() })?;
        unsafe {
            let init: libloading::Symbol<unsafe extern "C" fn() -> i32> = lib.get(b"nvmlInit_v2\0").ok()?;
            if init() != 0 {
                return None;
            }
            let handle: libloading::Symbol<unsafe extern "C" fn(u32, *mut Dev) -> i32> = lib.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            // the device CUDA uses as 0 (CUDA_VISIBLE_DEVICES aside, the same order on a one-card machine)
            let mut dev: Dev = std::ptr::null_mut();
            if handle(0, &mut dev) != 0 {
                return None;
            }
            macro_rules! sym {
                ($n:literal) => {
                    *lib.get($n).ok()?
                };
            }
            Some(Nvml {
                dev,
                util: sym!(b"nvmlDeviceGetUtilizationRates\0"),
                mem: sym!(b"nvmlDeviceGetMemoryInfo\0"),
                temp: sym!(b"nvmlDeviceGetTemperature\0"),
                power: sym!(b"nvmlDeviceGetPowerUsage\0"),
                limit: sym!(b"nvmlDeviceGetEnforcedPowerLimit\0"),
                pcie: sym!(b"nvmlDeviceGetPcieThroughput\0"),
                clock: sym!(b"nvmlDeviceGetClockInfo\0"),
                link_gen: sym!(b"nvmlDeviceGetCurrPcieLinkGeneration\0"),
                width: sym!(b"nvmlDeviceGetCurrPcieLinkWidth\0"),
                _lib: lib,
            })
        }
    }

    fn read(&self) -> Value {
        let d = self.dev;
        let one = |f: unsafe extern "C" fn(Dev, *mut u32) -> i32| {
            let mut v = 0u32;
            (unsafe { f(d, &mut v) } == 0).then_some(v)
        };
        let arg = |f: unsafe extern "C" fn(Dev, u32, *mut u32) -> i32, a: u32| {
            let mut v = 0u32;
            (unsafe { f(d, a, &mut v) } == 0).then_some(v)
        };
        let mut u = Util::default();
        let util_ok = unsafe { (self.util)(d, &mut u) } == 0;
        let mut m = Mem::default();
        let mem_ok = unsafe { (self.mem)(d, &mut m) } == 0;
        json!({
            "util": util_ok.then_some(u.gpu),
            "mem_util": util_ok.then_some(u.mem),
            "vram_total": mem_ok.then_some(m.total),
            "vram_used": mem_ok.then_some(m.used),
            "temp_c": arg(self.temp, 0),
            "power_w": one(self.power).map(|mw| mw as f64 / 1000.0),
            "power_limit_w": one(self.limit).map(|mw| mw as f64 / 1000.0),
            // NVML_PCIE_UTIL_TX_BYTES = 0 (GPU -> host), RX = 1 (host -> GPU), in KB/s over a 20 ms window
            "pcie_rx_mb_s": arg(self.pcie, 1).map(|kb| kb as f64 / 1024.0),
            "pcie_tx_mb_s": arg(self.pcie, 0).map(|kb| kb as f64 / 1024.0),
            "pcie_gen": one(self.link_gen),
            "pcie_width": one(self.width),
            // NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2
            "clock_sm_mhz": arg(self.clock, 1),
            "clock_mem_mhz": arg(self.clock, 2),
        })
    }
}

// the device handle is only used from the sensor thread
unsafe impl Send for Nvml {}

// ------------------------------------------------------------------------------------------------ Apple GPU
// NVML exists only for NVIDIA cards. On the Mac, Metal gives the memory the GPU may use for this process
// (recommendedMaxWorkingSetSize) and what this process has allocated on it (currentAllocatedSize). Load, power, temperature and frequencies have no public API without root
// (powermetrics must run as root), so they are reported as not available.
#[cfg(target_os = "macos")]
mod apple {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    use serde_json::{Value, json};

    pub struct Gpu(Retained<ProtocolObject<dyn MTLDevice>>);

    // the device object is only used from the sensor thread; Metal device objects are thread-safe
    unsafe impl Send for Gpu {}

    impl Gpu {
        pub fn open() -> Option<Gpu> {
            MTLCreateSystemDefaultDevice().map(Gpu)
        }
        pub fn read(&self) -> Value {
            let d = &self.0;
            json!({
                "apple": true,
                "name": d.name().to_string(),
                "working_set": d.recommendedMaxWorkingSetSize(),
                "allocated": d.currentAllocatedSize() as u64,
            })
        }
    }
}
