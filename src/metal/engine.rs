//! The Metal engine for Inkling-2-Mini: the same order of kernels as the CUDA engine's first decode path
//! (gpu.rs `layer`, INKWELL_V1) for one token at a time, and the prompt read in chunks (engine/prefill.rs).
//!
//! The work of a token is encoded again for every token (no counterpart of the CUDA graph yet, issue #66),
//! and the KV cache of the global-attention layers follows INKWELL_KV (f16, or q8 / q4 / mix as the CUDA engine
//! stores them, see KVD in kernels.metal). The weights are the memory-mapped GGUF file itself (unified memory, no copy).

use super::dev::{A, Batch, Buf, Dev};
use super::{TokenTrace, Weights, gemv_name, kvdisk, source};
use crate::gguf::{GgmlType, Gguf, TensorInfo};
use crate::model::Config;
use crate::quant;
use anyhow::{Context, Result, bail};
use objc2_metal::MTLBuffer;
use std::cell::RefCell;

mod prefill;
use prefill::PBufs;

/// Kernels a recorded token may hold (about 1,700 on Inkling-2-Mini, more with the console tracing).
const ICB_CAP: usize = 4096;

/// Threadgroups a GEMV aims at (INKWELL_METAL_GEMV_TG, default 512): see `gemv`. With 2 rows per simdgroup, on an
/// M5 Pro the ultra-fast model wrote 48.9 tok/s with 512 against 48.4 with 256 (not measured again on the M1 Pro:
/// INKWELL_METAL_GEMV_TG=256 INKWELL_METAL_GEMV_R=1 is the GEMV of v0.7.2).
fn gemv_tg() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INKWELL_METAL_GEMV_TG").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(1))
}

/// Rows a simdgroup of the GEMV works on at once (INKWELL_METAL_GEMV_R: 1, 2 or 4, default 2): see `gemv_impl`
/// in kernels.metal. The same results whatever the value (every row sums in the same order).
fn gemv_r() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let r = std::env::var("INKWELL_METAL_GEMV_R").ok().and_then(|v| v.parse::<usize>().ok());
        r.filter(|r| matches!(r, 1 | 2 | 4)).unwrap_or(2)
    })
}

/// rows of the depth-attention pool (gpu.rs POOL)
const POOL: usize = 16;

#[derive(Clone, Copy, Debug)]
struct GT {
    ptr: u64,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    mat_stride: usize,
}

struct GLayer {
    swa: bool,
    attn_norm: u64,
    q_inp_norm: u64,
    k_inp_norm: u64,
    v_inp_norm: u64,
    k_conv_proj: Option<GT>,
    v_conv_proj: Option<GT>,
    wq: GT,
    wk: GT,
    wv: GT,
    wo: GT,
    wgate: GT,
    wrel: GT,
    sink_proj: GT,
    q_clip: u64,
    rel_bias: u64,
    rel_clip: u64,
    k_conv: u64,
    v_conv: u64,
    attn_post_conv: u64,
    ffn_post_conv: u64,
    attn_res_query: Option<u64>,
    ffn_res_query: u64,
    ffn_norm: u64,
    gate_inp: GT,
    exp_probs_b: u64,
    gate_up: GT,
    gate_up_scale: u64,
    down: GT,
    down_scale: u64,
}

struct GLoop {
    down: [GT; 4],
    gain: [GT; 4],
    forget: [GT; 4],
    query: u64,
}

struct GSlot {
    hist_k: u64,
    hist_v: u64,
    hist_attn: u64,
    hist_ffn: u64,
    kcache: u64,
    vcache: u64,
    cache_len: usize,
    /// quantized KV of a full-attention layer (INKWELL_KV q8 | q4 | mix): the address of its KVD descriptor
    /// (kernels.metal), 0 for an f16 cache in kcache/vcache
    kvd: u64,
    /// the position-indexed streams (address, bytes per position) and the state captured whole by a checkpoint
    /// (address, bytes), as the CUDA engine's GSlot (kvdisk.rs)
    rows: Vec<(u64, usize)>,
    blobs: Vec<(u64, usize)>,
}

struct Bufs {
    cur: u64,
    pool: u64,
    inbuf: u64,
    ctlout: u64,
    msg: u64,
    cat: u64,
    ctlg: u64,
    ga: u64,
    fo: u64,
    normed: u64,
    q: u64,
    kr: u64,
    vr: u64,
    kd: u64,
    vd: u64,
    kbuf: u64,
    vbuf: u64,
    r: u64,
    sinks: u64,
    gate: u64,
    att: u64,
    ao: u64,
    ffn_inp: u64,
    x: u64,
    xn: u64,
    rlog: u64,
    ids: u64,
    w: u64,
    gu: u64,
    h: u64,
    dy: u64,
    moe: u64,
    rng: u64,
    temp_d: u64,
    logits: u64,
    tok: u64,
    pos: u64,
    gen_buf: u64,
}

/// All the engine's own memory: one buffer in unified memory, handed out in 256-byte aligned pieces addressed
/// by GPU address; the CPU reaches a piece through the buffer's contents at the same offset.
struct Arena {
    buf: Buf,
    base: u64,
    size: usize,
    next: std::cell::Cell<usize>,
}

impl Arena {
    fn alloc(&self, n: usize) -> Result<u64> {
        let off = self.next.get().next_multiple_of(256);
        if off + n > self.size {
            bail!("Metal arena full ({} bytes)", self.size);
        }
        self.next.set(off + n.max(4));
        Ok(self.base + off as u64)
    }
    fn host(&self, addr: u64) -> *mut u8 {
        assert!(addr >= self.base && addr < self.base + self.size as u64, "address outside the Metal arena");
        unsafe { (self.buf.contents().as_ptr() as *mut u8).add((addr - self.base) as usize) }
    }
}

pub struct Engine {
    pub vram_used: usize,
    pub host_weight_bytes: usize,
    pub cfg: Config,
    pub pt: usize,
    pub max_ctx: usize,
    pub temp: f32,
    pub expert_bytes: Vec<usize>,
    pub host_expert_bytes: Vec<usize>,
    pub host_experts: Vec<Vec<usize>>,
    pub kv_desc: String,
    pub kv_reserve: usize,
    pub kv_per_tok: usize,
    pub layer_dense_bytes: Vec<usize>,
    pub head_bytes: usize,
    dev: Dev,
    _weights: Weights,
    arena: Arena,
    batch: RefCell<Option<Batch>>,
    tok_embd: GT,
    tok_norm: u64,
    output: GT,
    output_norm: u64,
    output_res_query: u64,
    layers: Vec<GLayer>,
    loops: Vec<GLoop>,
    slots: Vec<GSlot>,
    b: Bufs,
    /// activations of a prompt chunk (own buffer, see prefill.rs)
    pb: PBufs,
    /// logits of 32 rows for eval_nll_chunked (allocated on first use)
    eval_buf: RefCell<Option<(Buf, u64)>>,
    /// INKWELL profile of the kernels: name -> (launches, GPU seconds), when on (each kernel waited for)
    prof: RefCell<Option<std::collections::HashMap<String, (usize, f64)>>>,
    /// the profile names of the kernels launched under the timestamp profile, in launch order
    prof_keys: RefCell<Vec<String>>,
    /// INKWELL_METAL_ICB: the recorded token, with the (tracing, alternatives) it was recorded for
    icb: RefCell<Option<((bool, bool), super::dev::Recording)>>,
    icb_failed: std::cell::Cell<bool>,
    /// a token is being recorded (flush sends nothing)
    recording: std::cell::Cell<bool>,
    /// `together`: 0 outside, 1 before its first kernel, 2 after it (no barrier)
    group: std::cell::Cell<u8>,
    /// the last batch sent by `flush` and not waited for
    pending: RefCell<Option<super::dev::Pending>>,
    /// calls of `flush` in this token
    fcount: std::cell::Cell<usize>,
    /// rows of a sliding-window ring past the window (the larger of the chunk and PT)
    ring_pt: usize,
    hist_all: u64,
    hist_bytes: usize,
    snaps: [u64; 2],
    /// the console's telemetry (kernels12.cu on CUDA): encoded only while `trace_on`
    tr: TraceBufs,
    trace_on: std::cell::Cell<bool>,
    alts_on: std::cell::Cell<bool>,
    /// LoRA on the attention output (lora.rs): per physical layer A and B in the arena, the rank, the on/off number
    /// read by the kernel, and the adapter id (None: no adapter)
    lora_w: Vec<Option<(u64, u64)>>,
    lora_rank: usize,
    lora_on_d: u64,
    lora_id: Option<String>,
    lora_on: std::cell::Cell<bool>,
}

/// Where the console's telemetry lands: [slot][k] expert ids and weights of the last decoded token, the
/// per-visit expert counts of the prompt chunks ([slot][expert]), the top-5 next tokens (5 ids, 5 probabilities).
struct TraceBufs {
    ids: u64,
    w: u64,
    hist_pre: u64,
    alts: u64,
}

impl Engine {
    pub fn new(g: &'static Gguf, cfg: Config, max_ctx: usize) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let fast_math = std::env::var_os("INKWELL_METAL_FAST_MATH").is_some();
        let dev = Dev::new(&source(), fast_math)?;
        eprintln!("Metal: {} kernels compiled in {:.2?}", dev.info().name, t0.elapsed());
        let t0 = std::time::Instant::now();
        let weights = Weights::map(&dev, g)?;
        eprintln!("Metal: model file mapped in {} view(s) in {:.2?}", weights.n_views(), t0.elapsed());

        let gt = |t: &TensorInfo| -> GT {
            let cols = t.dims[0] as usize;
            let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
            let row_bytes = quant::row_bytes(t.ty, cols);
            GT { ptr: weights.addr(t), ty: t.ty, rows, cols, row_bytes, mat_stride: rows * row_bytes }
        };
        let w = |n: &str| -> Result<GT> { Ok(gt(g.tensor(n)?)) };
        let opt = |n: &str| -> Option<GT> { g.tensors.get(n).map(gt) };

        // sizes of the engine's own memory, then one buffer for all of it
        let n_core = cfg.core_end - cfg.core_start;
        let n_slots = cfg.n_phys + (cfg.n_passes - 1) * n_core;
        let d = cfg.n_embd;
        let kvd = cfg.n_head_kv * cfg.head_dim;
        let mut layers_swa = Vec::new();
        for i in 0..cfg.n_phys {
            layers_swa.push(g.tensors.contains_key(&format!("blk.{i}.attn_norm.weight")));
        }
        let slot_phys = |s: usize| if s < cfg.n_phys { s } else { cfg.core_start + (s - cfg.n_phys) % n_core };
        // the SWA rings hold n_swa + max(chunk, PT) rows, so the chunk fits (at least PT: a 512-token ring is the
        // layout of the KV files of v0.7.1, kept when the chunk is 512 or smaller)
        let ring_of = |pt: usize| pt.max(crate::shared::PT);
        let cache_len_of = |s: usize, pt: usize| if layers_swa[slot_phys(s)] { cfg.n_swa + ring_of(pt) } else { max_ctx };
        // the full-attention caches: f16, or quantized as the CUDA engine's (an 8-bit ring of the r8 latest
        // positions and/or a 4-bit store of every position, f16 scales per 32 values)
        let kv_mode = crate::shared::KvMode::from_env();
        let nkv = cfg.n_head_kv;
        let quant_of = |pt: usize| -> (usize, usize) {
            match kv_mode {
                crate::shared::KvMode::F16 => (0, 0),
                crate::shared::KvMode::Q8 => (max_ctx, 0),
                crate::shared::KvMode::Q4 => (0, max_ctx),
                crate::shared::KvMode::Mix(r) => (r.max(pt).min(max_ctx), max_ctx),
            }
        };
        let quant = kvd == nkv * 128 && !matches!(kv_mode, crate::shared::KvMode::F16);
        let kv_bytes_of = |pt: usize| -> usize {
            let (r8, c4) = quant_of(pt);
            (0..n_slots)
                .map(|s| {
                    if quant && !layers_swa[slot_phys(s)] {
                        2 * (r8 * nkv * (128 + 8) + c4 * nkv * (64 + 8)) + 10 * 256
                    } else {
                        2 * 2 * cache_len_of(s, pt) * kvd + 512
                    }
                })
                .sum()
        };
        let hist_per_slot = 3 * (2 * kvd + 2 * d);
        let hist_bytes = 4 * hist_per_slot * n_slots;
        let nh = cfg.n_head * cfg.head_dim;
        let k = cfg.n_expert_used;
        let n_loop_q = 4 * d * n_core;
        let output_rows = g.tensor("output.weight")?.dims[1] as usize;
        // (+ 8 * d + 512: the scratch of the second and third loop controller, see `controls`)
        // (+ 4 * d * n_core: the messages of every core layer of a pass, see `record`)
        let bufs_f32 = d * (1 + POOL + 3 + 3 + 4 + 2 + 2 + 3 + 6) + 8 * d + 4 * d * n_core + 512 + 256 + 4 * nh + 2 * kvd * 2 + 128 + cfg.n_head * (cfg.n_rel + 1)
            + cfg.n_expert + k * (2 + 3 * cfg.n_ff_exp + d) + output_rows + n_loop_q + 64;
        // the console's telemetry (TraceBufs), each rounded up to the arena's 256-byte alignment
        let trace_bytes = 2 * (4 * n_slots * k).next_multiple_of(256) + (4 * n_slots * cfg.n_expert).next_multiple_of(256) + 256;
        // the LoRA's A and B (lora.rs), each rounded up to the arena's alignment, and its on/off number
        let lora_bytes: usize = crate::lora::get()
            .map_or(0, |lo| lo.layers.values().map(|l| (4 * l.a.len()).next_multiple_of(256) + (4 * l.b.len()).next_multiple_of(256)).sum())
            + 256;
        let size_of = |pt: usize| -> usize {
            kv_bytes_of(pt) + 3 * hist_bytes + 4 * bufs_f32 + 4 * max_ctx + 256 * 64 + (1 << 20) + PBufs::bytes(&cfg, pt) + trace_bytes + lora_bytes
        };
        // the prompt chunk: the largest that fits next to the weights and this context in what Metal may use
        // (see metal_chunk); what is already allocated counts, the mapped file at least
        let info = dev.info();
        let budget = (info.working_set as usize).saturating_sub((info.allocated as usize).max(g.mmap.len()));
        let pt = prefill::metal_chunk(|pt| size_of(pt) + prefill::CHUNK_HEADROOM <= budget);
        let ring_pt = ring_of(pt);
        let cache_len = |s: usize| cache_len_of(s, pt);
        let kv_bytes = kv_bytes_of(pt);
        let pbytes = PBufs::bytes(&cfg, pt);
        let size = size_of(pt);
        let (buf, base) = dev.alloc(size)?;
        let arena = Arena { buf, base, size, next: std::cell::Cell::new(0) };
        let f = |n: usize| arena.alloc(4 * n);

        let tok_embd = w("token_embd.weight")?;
        let tok_norm = w("token_embd_norm.weight")?.ptr;
        let output = w("output.weight")?;
        let output_norm = w("output_norm.weight")?.ptr;
        let output_res_query = w("output_res_query.weight")?.ptr;

        let mut layers = Vec::new();
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(GLayer {
                swa: layers_swa[i],
                attn_norm: opt(&p("attn_norm.weight")).map_or(0, |t| t.ptr),
                q_inp_norm: opt(&p("attn_q_inp_norm.weight")).map_or(0, |t| t.ptr),
                k_inp_norm: opt(&p("attn_k_inp_norm.weight")).map_or(0, |t| t.ptr),
                v_inp_norm: opt(&p("attn_v_inp_norm.weight")).map_or(0, |t| t.ptr),
                k_conv_proj: opt(&p("attn_k_conv_proj.weight")),
                v_conv_proj: opt(&p("attn_v_conv_proj.weight")),
                wq: w(&p("attn_q.weight"))?,
                wk: w(&p("attn_k.weight"))?,
                wv: w(&p("attn_v.weight"))?,
                wo: w(&p("attn_output.weight"))?,
                wgate: w(&p("attn_gate.weight"))?,
                wrel: w(&p("attn_rel.weight"))?,
                sink_proj: w(&p("attn_sink_proj.weight"))?,
                q_clip: w(&p("attn_q_clip.weight"))?.ptr,
                rel_bias: w(&p("attn_rel_bias.weight"))?.ptr,
                rel_clip: w(&p("attn_rel_clip.weight"))?.ptr,
                k_conv: w(&p("attn_k_conv.weight"))?.ptr,
                v_conv: w(&p("attn_v_conv.weight"))?.ptr,
                attn_post_conv: w(&p("attn_post_conv.weight"))?.ptr,
                ffn_post_conv: w(&p("ffn_post_conv.weight"))?.ptr,
                attn_res_query: opt(&p("attn_res_query.weight")).map(|t| t.ptr),
                ffn_res_query: w(&p("ffn_res_query.weight"))?.ptr,
                ffn_norm: w(&p("ffn_norm.weight"))?.ptr,
                gate_inp: w(&p("ffn_gate_inp.weight"))?,
                exp_probs_b: w(&p("exp_probs_b.bias"))?.ptr,
                gate_up: w(&p("ffn_gate_up_exps.weight"))?,
                gate_up_scale: opt(&p("ffn_gate_up_exps.scale")).map_or(0, |t| t.ptr),
                down: w(&p("ffn_down_exps.weight"))?,
                down_scale: opt(&p("ffn_down_exps.scale")).map_or(0, |t| t.ptr),
            });
        }
        for l in &layers {
            for t in [&l.wq, &l.wk, &l.wv, &l.wo, &l.gate_inp, &l.gate_up, &l.down, &output, &tok_embd] {
                if gemv_name(t.ty).is_none() {
                    bail!("weight type {:?} has no Metal kernel", t.ty);
                }
            }
        }

        // loop controllers; legacy message queries: core layer i takes rows res[2i], kv[2i], kv[2i+1], res[2i+1]
        let legacy = g.tensors.contains_key("loop_res_query.weight");
        let (lrq, lkq) = if legacy {
            (
                crate::model::W::from_tensor(g, g.tensor("loop_res_query.weight")?).to_f32(),
                crate::model::W::from_tensor(g, g.tensor("loop_kv_res_query.weight")?).to_f32(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut loops = Vec::new();
        for i in 0..n_core {
            let il = cfg.core_start + i;
            let names: [&str; 4] = if legacy { ["attn", "k", "v", "mlp"] } else { ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"] };
            let get = |kind: &str| -> Result<[GT; 4]> {
                Ok([
                    w(&format!("blk.{il}.loop_{}_{kind}.weight", names[0]))?,
                    w(&format!("blk.{il}.loop_{}_{kind}.weight", names[1]))?,
                    w(&format!("blk.{il}.loop_{}_{kind}.weight", names[2]))?,
                    w(&format!("blk.{il}.loop_{}_{kind}.weight", names[3]))?,
                ])
            };
            let (down, gain, forget) = (get("down")?, get("gain")?, get("forget")?);
            let q: Vec<f32> = if legacy {
                let mut q = Vec::with_capacity(4 * d);
                q.extend_from_slice(&lrq[(2 * i) * d..(2 * i + 1) * d]);
                q.extend_from_slice(&lkq[(2 * i) * d..(2 * i + 1) * d]);
                q.extend_from_slice(&lkq[(2 * i + 1) * d..(2 * i + 2) * d]);
                q.extend_from_slice(&lrq[(2 * i + 1) * d..(2 * i + 2) * d]);
                q
            } else {
                crate::model::W::from_tensor(g, g.tensor(&format!("blk.{il}.loop_msg_query.weight"))?).to_f32()
            };
            let query = f(q.len())?;
            unsafe { std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, arena.host(query), 4 * q.len()) };
            loops.push(GLoop { down, gain, forget, query });
        }

        let hist_all = arena.alloc(hist_bytes)?;
        let snaps = [arena.alloc(hist_bytes)?, arena.alloc(hist_bytes)?];
        let mut slots = Vec::new();
        let (r8, c4) = quant_of(pt);
        for s in 0..n_slots {
            let hb = hist_all + (4 * hist_per_slot * s) as u64;
            let cl = cache_len(s);
            let swa = layers_swa[slot_phys(s)];
            let (mut rows, mut blobs) = (Vec::new(), Vec::new());
            let (kcache, vcache, kvdesc) = if quant && !swa {
                let a8 = |n: usize| if r8 > 0 { arena.alloc(n) } else { Ok(0) };
                let a4 = |n: usize| if c4 > 0 { arena.alloc(n) } else { Ok(0) };
                let (k8, v8, k8s, v8s) = (a8(r8 * nkv * 128)?, a8(r8 * nkv * 128)?, a8(r8 * nkv * 8)?, a8(r8 * nkv * 8)?);
                let (k4, v4, k4s, v4s) = (a4(c4 * nkv * 64)?, a4(c4 * nkv * 64)?, a4(c4 * nkv * 8)?, a4(c4 * nkv * 8)?);
                let desc = arena.alloc(8 * 8 + 16)?;
                let mut bytes: Vec<u8> = [k8, v8, k8s, v8s, k4, v4, k4s, v4s].iter().flat_map(|a| a.to_le_bytes()).collect();
                for v in [r8 as i32, c4 as i32, nkv as i32, 0] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), arena.host(desc), bytes.len()) };
                if c4 > 0 {
                    rows.extend([(k4, nkv * 64), (v4, nkv * 64), (k4s, nkv * 8), (v4s, nkv * 8)]);
                }
                if r8 >= max_ctx {
                    rows.extend([(k8, nkv * 128), (v8, nkv * 128), (k8s, nkv * 8), (v8s, nkv * 8)]);
                } else if r8 > 0 {
                    blobs.extend([(k8, r8 * nkv * 128), (v8, r8 * nkv * 128), (k8s, r8 * nkv * 8), (v8s, r8 * nkv * 8)]);
                }
                (0, 0, desc)
            } else {
                let (kc, vc) = (arena.alloc(2 * cl * kvd)?, arena.alloc(2 * cl * kvd)?);
                if swa {
                    blobs.extend([(kc, 2 * cl * kvd), (vc, 2 * cl * kvd)]);
                } else {
                    rows.extend([(kc, 2 * kvd), (vc, 2 * kvd)]);
                }
                (kc, vc, 0)
            };
            slots.push(GSlot {
                hist_k: hb,
                hist_v: hb + (4 * 3 * kvd) as u64,
                hist_attn: hb + (4 * 6 * kvd) as u64,
                hist_ffn: hb + (4 * (6 * kvd + 3 * d)) as u64,
                kcache,
                vcache,
                cache_len: cl,
                kvd: kvdesc,
                rows,
                blobs,
            });
        }
        let b = Bufs {
            cur: f(d)?,
            pool: f(POOL * d)?,
            inbuf: f(3 * d)?,
            ctlout: f(3 * d)?,
            msg: f(4 * d * n_core)?,
            cat: f(3 * 2 * d)?,
            ctlg: f(3 * 256)?,
            ga: f(3 * d)?,
            fo: f(3 * d)?,
            normed: f(3 * d)?,
            q: f(nh)?,
            kr: f(kvd)?,
            vr: f(kvd)?,
            kd: f(64)?,
            vd: f(64)?,
            kbuf: f(kvd)?,
            vbuf: f(kvd)?,
            r: f(cfg.n_head * cfg.n_rel)?,
            sinks: f(cfg.n_head)?,
            gate: f(nh)?,
            att: f(nh)?,
            ao: f(d)?,
            ffn_inp: f(d)?,
            x: f(d)?,
            xn: f(d)?,
            rlog: f(cfg.n_expert)?,
            ids: arena.alloc(4 * k)?,
            w: f(k)?,
            gu: f(k * 2 * cfg.n_ff_exp)?,
            h: f(k * cfg.n_ff_exp)?,
            dy: f(k * d)?,
            moe: f(d)?,
            rng: arena.alloc(8)?,
            temp_d: f(1)?,
            logits: f(output_rows)?,
            tok: arena.alloc(4)?,
            pos: arena.alloc(4)?,
            gen_buf: arena.alloc(4 * max_ctx)?,
        };
        // the activations of a prompt chunk, in the same arena: the host side of every buffer (write, read) goes
        // through this one arena
        let pb = PBufs::layout(&cfg, pt, &mut |n| arena.alloc(n))?;
        let tr = TraceBufs {
            ids: arena.alloc(4 * n_slots * k)?,
            w: arena.alloc(4 * n_slots * k)?,
            hist_pre: arena.alloc(4 * n_slots * cfg.n_expert)?,
            alts: arena.alloc(4 * 10)?,
        };
        let kv_desc = if quant { format!("{kv_mode:?}") } else { "F16".to_string() };
        let kv_per_tok: usize = slots.iter().flat_map(|s| s.rows.iter().map(|r| r.1)).sum();
        let file = g.mmap.len();
        eprintln!(
            "Metal: weights {:.2} GiB (mapped file), engine memory {:.2} GiB (prompt chunk {pt}: {:.2} GiB), context {max_ctx}, KV {}",
            file as f64 / (1u64 << 30) as f64,
            size as f64 / (1u64 << 30) as f64,
            pbytes as f64 / (1u64 << 30) as f64,
            kv_desc
        );
        let mut one_expert = vec![0usize; cfg.n_phys];
        for t in g.tensors.values().filter(|t| t.name.contains("_exps.weight")) {
            let il: usize = t.name.split('.').nth(1).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
            if il < cfg.n_phys {
                one_expert[il] += t.size / cfg.n_expert;
            }
        }
        let mut dense = vec![0usize; cfg.n_phys];
        for t in g.tensors.values().filter(|t| t.name.starts_with("blk.") && !t.name.contains("_exps.")) {
            let il: usize = t.name.split('.').nth(1).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
            if il < cfg.n_phys {
                dense[il] += t.size;
            }
        }
        let head_bytes = g.tensor("output.weight")?.size + g.tensor("output_norm.weight")?.size;
        let n_phys = cfg.n_phys;
        let mut lora_w = vec![None; cfg.n_phys];
        let (mut lora_rank, mut lora_id) = (0, None);
        let lora_on_d = arena.alloc(4)?;
        let put = |addr: u64, v: &[f32]| unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, arena.host(addr), 4 * v.len())
        };
        put(lora_on_d, &[if crate::lora::default_on() { 1.0 } else { 0.0 }]);
        if let Some(lo) = crate::lora::get() {
            lo.check(cfg.n_head * cfg.head_dim, cfg.n_embd, cfg.n_phys)?;
            for (&il, ll) in &lo.layers {
                let (a, b) = (arena.alloc(4 * ll.a.len())?, arena.alloc(4 * ll.b.len())?);
                put(a, &ll.a);
                put(b, &ll.b);
                lora_w[il] = Some((a, b));
            }
            lora_rank = lo.rank;
            lora_id = Some(lo.id.clone());
        }
        let e = Engine {
            lora_w,
            lora_rank,
            lora_on_d,
            lora_id,
            lora_on: std::cell::Cell::new(crate::lora::default_on()),
            vram_used: file + size,
            host_weight_bytes: 0,
            cfg,
            pt,
            max_ctx,
            temp: 0.0,
            expert_bytes: one_expert,
            host_expert_bytes: vec![0; n_phys],
            host_experts: vec![Vec::new(); n_phys],
            kv_desc,
            kv_reserve: kv_bytes,
            kv_per_tok,
            layer_dense_bytes: dense,
            head_bytes,
            dev,
            _weights: weights,
            arena,
            batch: RefCell::new(None),
            tok_embd,
            tok_norm,
            output,
            output_norm,
            output_res_query,
            layers,
            loops,
            slots,
            b,
            pb,
            eval_buf: RefCell::new(None),
            prof: RefCell::new(None),
            prof_keys: RefCell::new(Vec::new()),
            icb: RefCell::new(None),
            icb_failed: std::cell::Cell::new(false),
            recording: std::cell::Cell::new(false),
            group: std::cell::Cell::new(0),
            pending: RefCell::new(None),
            fcount: std::cell::Cell::new(0),
            ring_pt,
            hist_all,
            hist_bytes,
            snaps,
            tr,
            trace_on: std::cell::Cell::new(false),
            alts_on: std::cell::Cell::new(false),
        };
        e.reset()?;
        // the counts start at zero (the arena is not cleared)
        unsafe { std::ptr::write_bytes(e.arena.host(e.tr.hist_pre), 0, 4 * e.slots.len() * e.cfg.n_expert) };
        Ok(e)
    }

    // ---------------------------------------------------------------------------------------------------
    // host side of the buffers

    /// Wait for the queued kernels (the counterpart of a CUDA stream synchronize).
    fn sync(&self) -> Result<()> {
        if let Some(b) = self.batch.borrow_mut().take() {
            b.wait()?;
        }
        if let Some(p) = self.pending.borrow_mut().take() {
            p.wait()?;
        }
        Ok(())
    }
    /// Send the kernels queued so far to the GPU and go on encoding: the GPU works on the first layers of a token
    /// while the CPU encodes the rest (~1700 kernels, 0.65 ms of encoding on an M5 Pro). Called after every layer;
    /// by default only the call after the second layer sends: on the M5 Pro 48.3 tok/s against 46.9 with one
    /// batch per token and 48.1 with a batch per layer (on the M1 Pro a batch per layer was slower than one per
    /// token, 19.3 against 19.7: every batch boundary costs). INKWELL_METAL_FLUSH=1: after every layer, 0: never.
    fn flush(&self) {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("INKWELL_METAL_FLUSH").as_deref() {
            Ok("1") => 1,
            Ok("0") => 0,
            _ => 2,
        });
        let k = self.fcount.get();
        self.fcount.set(k + 1);
        if self.recording.get() {
            return;
        }
        if mode == 0 || (mode == 2 && k != 1) {
            return;
        }
        if let Some(b) = self.batch.borrow_mut().take() {
            // the batches run in order: only the last one needs waiting for
            *self.pending.borrow_mut() = Some(self.dev.commit(b));
        }
    }
    fn write<T: Copy>(&self, addr: u64, v: &[T]) -> Result<()> {
        self.sync()?;
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.arena.host(addr), std::mem::size_of_val(v)) };
        Ok(())
    }
    fn read<T: Copy + Default>(&self, addr: u64, n: usize) -> Result<Vec<T>> {
        self.sync()?;
        let mut v = vec![T::default(); n];
        unsafe { std::ptr::copy_nonoverlapping(self.arena.host(addr), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
        Ok(v)
    }

    fn launch(&self, name: &str, grid: (u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        self.launch_k(name, grid, block, smem, args, name)
    }
    /// `launch` with the profile entry named `key` (e.g. the kernel with the matrix shape)
    fn launch_k(&self, name: &str, grid: (u32, u32), block: u32, smem: u32, args: &[A], key: &str) -> Result<()> {
        {
            let mut cur = self.batch.borrow_mut();
            if cur.is_none() {
                *cur = Some(self.dev.batch()?);
            }
            let g = self.group.get();
            self.dev.launch_after(cur.as_ref().unwrap(), name, (grid.0, grid.1, 1), block, smem, args, g != 2)?;
            if g == 1 {
                self.group.set(2);
            }
        }
        self.prof_mark(key)
    }

    /// Run `f`, whose kernels are independent of each other (none reads or writes what another one writes):
    /// one barrier before the first, then they may overlap on the GPU. Only for single-kernel calls in `f`.
    fn together(&self, f: impl FnOnce() -> Result<()>) -> Result<()> {
        self.group.set(1);
        let r = f();
        self.group.set(0);
        r
    }

    /// With the profile on: wait for the kernel just queued (and anything before it) and add its GPU time; with the
    /// timestamp profile, only note its name (the times are read at the end).
    fn prof_mark(&self, key: &str) -> Result<()> {
        if self.prof.borrow().is_none() {
            return Ok(());
        }
        if self.dev.stamping() {
            self.prof_keys.borrow_mut().push(key.to_string());
            return Ok(());
        }
        let Some(b) = self.batch.borrow_mut().take() else { return Ok(()) };
        let dt = b.wait_timed()?;
        if let Some(m) = self.prof.borrow_mut().as_mut() {
            let e = m.entry(key.to_string()).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += dt;
        }
        Ok(())
    }

    /// Start collecting the GPU time of every kernel (each kernel then runs alone: slower, for measuring only).
    /// By default from GPU timestamps at the start and end of each kernel's own encoder, all in the usual batches;
    /// INKWELL_METAL_PROF=cb (or a GPU without counter sampling at encoder boundaries): one command buffer per
    /// kernel, timed by its GPU start and end, which adds the cost of a command buffer to every kernel.
    pub fn prof_start(&self) -> Result<()> {
        self.sync()?;
        *self.prof.borrow_mut() = Some(std::collections::HashMap::new());
        self.prof_keys.borrow_mut().clear();
        if std::env::var("INKWELL_METAL_PROF").as_deref() != Ok("cb") && self.dev.can_stamp() {
            self.dev.stamps_start()?;
        }
        Ok(())
    }

    /// The way the running profile times the kernels.
    pub fn prof_method(&self) -> &'static str {
        if self.dev.stamping() { "GPU timestamps, one encoder per kernel" } else { "one command buffer per kernel" }
    }

    /// Stop and return (name, launches, GPU seconds), the costliest first.
    pub fn prof_take(&self) -> Vec<(String, usize, f64)> {
        if self.dev.stamping() {
            let _ = self.sync();
            let keys = std::mem::take(&mut *self.prof_keys.borrow_mut());
            match self.dev.stamps_take() {
                Ok(times) => {
                    if times.len() != keys.len() {
                        eprintln!("Metal profile: {} kernels named, {} timed", keys.len(), times.len());
                    }
                    let mut m = self.prof.borrow_mut();
                    let m = m.get_or_insert_with(Default::default);
                    let mut lost = 0;
                    for (k, t) in keys.into_iter().zip(times) {
                        let e = m.entry(k).or_insert((0, 0.0));
                        e.0 += 1;
                        match t {
                            Some(t) => e.1 += t,
                            None => lost += 1,
                        }
                    }
                    if lost > 0 {
                        eprintln!("Metal profile: {lost} kernels without timestamps");
                    }
                }
                Err(e) => eprintln!("Metal profile: {e:#}"),
            }
        }
        let m = self.prof.borrow_mut().take().unwrap_or_default();
        let mut v: Vec<_> = m.into_iter().map(|(k, (n, t))| (k, n, t)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    // ---------------------------------------------------------------------------------------------------
    // the kernels of one token (gpu.rs: gemv, mv, rmsnorm, mix, copy, conv, control, layer, record)

    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, w: &GT, ids: u64, x: u64, x_stride: usize, y: u64, y_stride: usize, n_slots: usize) -> Result<()> {
        let name = gemv_name(w.ty).with_context(|| format!("no gemv for {:?}", w.ty))?;
        let groups = w.cols / 8;
        // rows <= 256: q8_0 384x2304 measured 35% slower in gemvs than in the regular GEMV, f32 64x4608 44% faster.
        // Off by default: 2.4% faster writing on the M1 Pro, but its other order of the sums moved the perplexity of
        // the one-token path from 3.8796 to 3.8872 (4,000 tokens of docs/storia.md). INKWELL_METAL_GEMVS=1 turns it on.
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var_os("INKWELL_METAL_GEMVS").is_some());
        if on && (w.rows <= 256 || groups < 32) {
            // short or narrow matrix: several threads per row (gemvs_*)
            let tpr = groups.next_power_of_two().clamp(1, 256);
            let rpt = 256 / tpr;
            let sname = name.replacen("gemv_", "gemvs_", 1);
            let key = if self.prof.borrow().is_some() { format!("{sname} {}x{} x{n_slots}", w.rows, w.cols) } else { String::new() };
            return self.launch_k(
                &sname,
                (w.rows.div_ceil(rpt) as u32, n_slots as u32),
                256,
                0,
                &[
                    A::P(w.ptr),
                    A::L(w.mat_stride as i64),
                    A::I(w.row_bytes as i32),
                    A::P(ids),
                    A::P(x),
                    A::I(x_stride as i32),
                    A::P(y),
                    A::I(y_stride as i32),
                    A::I(w.rows as i32),
                    A::I(w.cols as i32),
                    A::I(tpr as i32),
                ],
                &key,
            );
        }
        // rows per threadgroup: every threadgroup first copies the input row (and the IQ grid) into threadgroup
        // memory, 9 KB + up to 8 KB for 2304 columns, while 8 rows of a 2-bit matrix are 5 KB of weights: with 8
        // rows the copies cost more than the weights. So as many rows as keep ~GEMV_TG threadgroups in flight.
        let tg = gemv_tg();
        let r = gemv_r();
        // rows per threadgroup: a multiple of 8 simdgroups x r rows
        let step = 8 * r;
        let rpc = ((w.rows * n_slots / tg) / step * step).clamp(step, 256.max(step));
        let grid = (w.rows.div_ceil(rpc) as u32, n_slots as u32);
        let kname = match r {
            2 => format!("{name}_r2"),
            4 => format!("{name}_r4"),
            _ => name.to_string(),
        };
        let key = if self.prof.borrow().is_some() { format!("{name} {}x{} x{n_slots}", w.rows, w.cols) } else { String::new() };
        self.launch_k(
            &kname,
            grid,
            256,
            (w.cols * 4) as u32,
            &[
                A::P(w.ptr),
                A::L(w.mat_stride as i64),
                A::I(w.row_bytes as i32),
                A::P(ids),
                A::P(x),
                A::I(x_stride as i32),
                A::P(y),
                A::I(y_stride as i32),
                A::I(w.rows as i32),
                A::I(w.cols as i32),
                A::I(rpc as i32),
            ],
            &key,
        )
    }

    fn mv(&self, w: &GT, x: u64, y: u64) -> Result<()> {
        self.gemv(w, 0, x, 0, y, 0, 1)
    }

    fn rmsnorm(&self, x: u64, w: u64, y: u64, n: usize, count: usize) -> Result<()> {
        self.launch("rmsnorm", (count as u32, 1), 256, 0, &[A::P(x), A::P(w), A::P(y), A::I(n as i32), A::F(self.cfg.eps)])
    }

    fn mix(&self, blocks: &[usize], cur: u64, queries: u64, nq: usize, out: u64) -> Result<()> {
        if blocks.len() > 6 {
            bail!("too many blocks for mix");
        }
        let mut idx = [0i32; 6];
        for (i, &b) in blocks.iter().enumerate() {
            idx[i] = b as i32;
        }
        let mut args = vec![A::P(self.b.pool)];
        args.extend(idx.iter().map(|&v| A::I(v)));
        args.extend([A::I(blocks.len() as i32), A::P(cur), A::P(queries), A::I(nq as i32), A::P(out), A::I(self.cfg.n_embd as i32)]);
        self.launch("mix", (1, 1), 512, 0, &args)
    }

    fn pool(&self, i: usize) -> u64 {
        self.b.pool + (i * self.cfg.n_embd * 4) as u64
    }

    fn copy(&self, src: u64, dst: u64, n: usize) -> Result<()> {
        self.launch("copy_f32", (n.div_ceil(256) as u32, 1), 256, 0, &[A::P(src), A::P(dst), A::I(n as i32)])
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, cur: u64, w: u64, dynamic: Option<(u64, usize)>, hist: u64, resid: u64, out: u64, c: usize) -> Result<()> {
        let nc = self.cfg.n_conv;
        let div = ((if dynamic.is_some() { 2 } else { 1 } * nc + 1) as f32).sqrt();
        let (dy, nh) = dynamic.unwrap_or((0, 1));
        self.launch(
            "conv",
            (c.div_ceil(256) as u32, 1),
            256,
            0,
            &[A::P(cur), A::P(w), A::P(dy), A::I(nh as i32), A::P(hist), A::P(resid), A::P(out), A::I(c as i32), A::F(div)],
        )
    }

    fn control(&self, cur: u64, msg: u64, lp: &GLoop, j: usize, out: u64) -> Result<()> {
        self.controls(&[(cur, msg, j, out)], lp)
    }

    /// The loop controllers `c` (input, message, controller j, output), at most 3, independent of each other: each
    /// has its own scratch, and their kernels go step by step side by side (ctl_cat, down, gain and forget, combine:
    /// 4 steps for the three controllers of q, k and v, not 12). The same kernels on the same inputs as one after
    /// the other.
    fn controls(&self, c: &[(u64, u64, usize, u64)], lp: &GLoop) -> Result<()> {
        let d = self.cfg.n_embd;
        let b = &self.b;
        let cat = |k: usize| b.cat + (k * 2 * d * 4) as u64;
        let ctlg = |k: usize| b.ctlg + (k * 256 * 4) as u64;
        let ga = |k: usize| b.ga + (k * d * 4) as u64;
        let fo = |k: usize| b.fo + (k * d * 4) as u64;
        self.together(|| {
            for (k, &(cur, msg, _, _)) in c.iter().enumerate() {
                self.launch("ctl_cat", (1, 1), 512, 0, &[A::P(cur), A::P(msg), A::P(cat(k)), A::I(d as i32)])?;
            }
            Ok(())
        })?;
        self.together(|| {
            for (k, &(_, _, j, _)) in c.iter().enumerate() {
                self.mv(&lp.down[j], cat(k), ctlg(k))?;
            }
            Ok(())
        })?;
        self.together(|| {
            for (k, &(_, _, j, _)) in c.iter().enumerate() {
                self.mv(&lp.gain[j], ctlg(k), ga(k))?;
                self.mv(&lp.forget[j], ctlg(k), fo(k))?;
            }
            Ok(())
        })?;
        self.together(|| {
            for (k, &(cur, msg, _, out)) in c.iter().enumerate() {
                self.launch(
                    "ctl_combine",
                    (d.div_ceil(256) as u32, 1),
                    256,
                    0,
                    &[A::P(cur), A::P(msg), A::P(ga(k)), A::P(fo(k)), A::P(out), A::I(d as i32)],
                )?;
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, il: usize, ip: usize, slot: usize, blocks: &mut Vec<usize>, pool_next: &mut usize, msgs: Option<(&GLoop, u64)>) -> Result<()> {
        let c = &self.cfg;
        let b = &self.b;
        let l = &self.layers[il];
        let s = &self.slots[slot];
        let d = c.n_embd;
        let fd = (d * 4) as u64;
        let kvd = c.n_head_kv * c.head_dim;

        let mut inp = [b.cur; 3];
        if let Some(q) = l.attn_res_query {
            let nq = if l.swa { 1 } else { 3 };
            self.mix(blocks, b.cur, q, nq, b.inbuf)?;
            inp = if l.swa { [b.inbuf; 3] } else { [b.inbuf, b.inbuf + fd, b.inbuf + 2 * fd] };
        }
        if let Some((lp, msg)) = msgs {
            let mut c = [(0u64, 0u64, 0usize, 0u64); 3];
            for j in 0..3 {
                let out = b.ctlout + j as u64 * fd;
                c[j] = (inp[j], msg + j as u64 * fd, j, out);
                inp[j] = out;
            }
            self.controls(&c, lp)?;
        }
        let normed = [b.normed, b.normed + fd, b.normed + 2 * fd];
        let n_in = if l.swa {
            if msgs.is_some() {
                // each reads its input and writes its own buffer
                self.together(|| {
                    for j in 0..3 {
                        self.rmsnorm(inp[j], l.attn_norm, normed[j], d, 1)?;
                    }
                    Ok(())
                })?;
                normed
            } else {
                self.rmsnorm(inp[0], l.attn_norm, normed[0], d, 1)?;
                [normed[0]; 3]
            }
        } else {
            self.together(|| {
                self.rmsnorm(inp[0], l.q_inp_norm, normed[0], d, 1)?;
                self.rmsnorm(inp[1], l.k_inp_norm, normed[1], d, 1)?;
                self.rmsnorm(inp[2], l.v_inp_norm, normed[2], d, 1)
            })?;
            normed
        };

        // the projections read the normed inputs and write each its own buffer
        let (mut kdyn, mut vdyn) = (None, None);
        if l.k_conv_proj.is_some() && l.v_conv_proj.is_some() {
            kdyn = Some((b.kd, c.n_head_kv));
            vdyn = Some((b.vd, c.n_head_kv));
        }
        self.together(|| {
            self.mv(&l.wq, n_in[0], b.q)?;
            self.mv(&l.wk, n_in[1], b.kr)?;
            self.mv(&l.wv, n_in[2], b.vr)?;
            self.mv(&l.wrel, n_in[0], b.r)?;
            self.mv(&l.sink_proj, n_in[0], b.sinks)?;
            self.mv(&l.wgate, n_in[0], b.gate)?;
            if let (Some(kp), Some(vp)) = (&l.k_conv_proj, &l.v_conv_proj) {
                self.mv(kp, n_in[1], b.kd)?;
                self.mv(vp, n_in[2], b.vd)?;
            }
            Ok(())
        })?;
        self.together(|| {
            self.conv(b.kr, l.k_conv, kdyn, s.hist_k, 0, b.kbuf, kvd)?;
            self.conv(b.vr, l.v_conv, vdyn, s.hist_v, 0, b.vbuf, kvd)
        })?;
        let rows = 2 * c.n_head + 2 * c.n_head_kv;
        self.launch(
            "qkvr_post",
            ((rows * 32).div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(b.q),
                A::P(b.kbuf),
                A::P(b.vbuf),
                A::P(b.r),
                A::P(l.q_clip),
                A::P(l.rel_clip),
                A::I(c.n_head as i32),
                A::I(c.n_head_kv as i32),
                A::I(c.head_dim as i32),
                A::I(c.n_rel as i32),
                A::F(c.qk_clip),
                A::F(c.rel_clip),
                A::F(c.eps),
                A::I(!l.swa as i32),
                A::F(c.log_floor),
                A::F(c.log_alpha),
                A::P(b.pos),
                A::P(s.kcache),
                A::P(s.vcache),
                A::I(s.cache_len as i32),
                A::P(s.kvd),
            ],
        )?;
        let extent = if l.swa { c.n_swa } else { c.rel_extent };
        self.launch(
            "attn_decode",
            (c.n_head as u32, 1),
            256,
            0,
            &[
                A::P(b.q),
                A::P(b.r),
                A::P(b.sinks),
                A::P(b.gate),
                A::P(s.kcache),
                A::P(s.vcache),
                A::P(l.rel_bias),
                A::P(b.pos),
                A::P(b.att),
                A::I(c.n_head as i32),
                A::I(c.n_head_kv as i32),
                A::I(c.head_dim as i32),
                A::I(c.n_rel as i32),
                A::I(extent as i32),
                A::I(if l.swa { c.n_swa as i32 } else { 0 }),
                A::I(s.cache_len as i32),
                A::F(1.0 / (c.head_dim as f32).sqrt()),
                A::P(s.kvd),
            ],
        )?;
        self.mv(&l.wo, b.att, b.ao)?;
        self.lora_o(il, b.att, b.ao, 1)?;
        if ip % c.block == 0 {
            let p = *pool_next;
            *pool_next += 1;
            self.copy(b.cur, self.pool(p), d)?;
            blocks.push(p);
            self.conv(b.ao, l.attn_post_conv, None, s.hist_attn, 0, b.cur, d)?;
        } else {
            self.conv(b.ao, l.attn_post_conv, None, s.hist_attn, b.cur, b.cur, d)?;
        }
        // both read cur, each writes its own buffer
        self.together(|| {
            self.copy(b.cur, b.ffn_inp, d)?;
            self.mix(blocks, b.cur, l.ffn_res_query, 1, b.x)
        })?;
        let mut xp = b.x;
        if let Some((lp, msg)) = msgs {
            self.control(b.x, msg + 3 * fd, lp, 3, b.ctlout)?;
            xp = b.ctlout;
        }
        self.rmsnorm(xp, l.ffn_norm, b.xn, d, 1)?;

        // MoE
        let k = c.n_expert_used;
        self.mv(&l.gate_inp, b.xn, b.rlog)?;
        self.launch(
            "moe_route",
            (1, 1),
            32,
            0,
            &[A::P(b.rlog), A::P(l.exp_probs_b), A::P(b.ids), A::P(b.w), A::I(c.n_expert as i32), A::I(k as i32), A::F(c.expert_w_scale)],
        )?;
        if self.trace_on.get() {
            self.launch(
                "route_trace",
                (1, 1),
                32,
                0,
                &[A::P(b.ids), A::P(b.w), A::P(self.tr.ids), A::P(self.tr.w), A::I(slot as i32), A::I(k as i32)],
            )?;
        }
        self.gemv(&l.gate_up, b.ids, b.xn, 0, b.gu, 2 * c.n_ff_exp, k)?;
        self.launch(
            "moe_situ",
            (c.n_ff_exp.div_ceil(256) as u32, k as u32),
            256,
            0,
            &[A::P(b.gu), A::P(l.gate_up_scale), A::P(b.ids), A::P(b.h), A::I(c.n_ff_exp as i32), A::F(c.situ_beta), A::F(c.situ_lb)],
        )?;
        self.gemv(&l.down, b.ids, b.h, c.n_ff_exp, b.dy, d, k)?;
        self.launch(
            "moe_combine",
            (d.div_ceil(256) as u32, 1),
            256,
            0,
            &[A::P(b.dy), A::P(b.w), A::P(l.down_scale), A::P(b.ids), A::I(k as i32), A::P(b.moe), A::I(d as i32)],
        )?;
        self.conv(b.moe, l.ffn_post_conv, None, s.hist_ffn, b.ffn_inp, b.cur, d)?;
        Ok(())
    }

    /// One token: the token in d_tok at the position in d_pos; leaves the logits, the next token in d_tok and
    /// pos + 1 (gpu.rs `record`, with the V1 layers and mix + rmsnorm in place of mix2 for the output).
    fn record(&self) -> Result<()> {
        self.fcount.set(0);
        let c = &self.cfg;
        let b = &self.b;
        let d = c.n_embd;
        self.launch(
            "embed_q4k",
            (1, 1),
            (d / 8).next_multiple_of(32) as u32,
            0,
            &[
                A::P(self.tok_embd.ptr),
                A::I(self.tok_embd.row_bytes as i32),
                A::P(b.tok),
                A::P(self.tok_norm),
                A::P(b.cur),
                A::I(d as i32),
                A::F(c.eps),
                A::I(type_code(self.tok_embd.ty)),
            ],
        )?;
        let mut blocks: Vec<usize> = Vec::new();
        let mut pool_next = 0usize;
        for il in 0..c.core_start {
            self.layer(il, il, il, &mut blocks, &mut pool_next, None)?;
            self.flush();
        }
        let prelude = pool_next;
        pool_next += 1;
        self.copy(b.cur, self.pool(prelude), d)?;
        let prelude_blocks = blocks.clone();
        let n_core = c.core_end - c.core_start;
        for pass in 0..c.n_passes {
            if pass > 0 {
                let bo = pool_next;
                pool_next += 1;
                self.copy(b.cur, self.pool(bo), d)?;
                // the messages of every core layer of this pass read only the bank (pool rows that this pass does
                // not write): all of them at once, side by side with the copy of the prelude state into cur
                let bk = blocks[prelude_blocks.len() + 1..].to_vec();
                self.together(|| {
                    self.copy(self.pool(prelude), b.cur, d)?;
                    for (k, lp) in self.loops.iter().enumerate() {
                        self.mix(&bk, self.pool(bo), lp.query, 4, b.msg + (k * 4 * d * 4) as u64)?;
                    }
                    Ok(())
                })?;
                blocks = prelude_blocks.clone();
            }
            for ip in c.core_start..c.core_end {
                let slot = if pass == 0 { ip } else { c.n_phys + (pass - 1) * n_core + (ip - c.core_start) };
                let k = ip - c.core_start;
                let lp = &self.loops[k];
                let msgs = (pass > 0).then(|| (lp, b.msg + (k * 4 * d * 4) as u64));
                self.layer(ip, ip, slot, &mut blocks, &mut pool_next, msgs)?;
                self.flush();
            }
        }
        for il in c.core_end..c.n_phys {
            self.layer(il, il, il, &mut blocks, &mut pool_next, None)?;
            self.flush();
        }
        if pool_next > POOL {
            bail!("pool overflow");
        }
        self.mix(&blocks, b.cur, self.output_res_query, 1, b.x)?;
        self.rmsnorm(b.x, self.output_norm, b.xn, d, 1)?;
        self.mv(&self.output, b.xn, b.logits)?;
        if self.trace_on.get() && self.alts_on.get() {
            // before the sampling, which softcaps the logits in place
            self.launch("top_alts", (1, 1), 1024, 0, &[A::P(b.logits), A::I(c.n_vocab as i32), A::F(c.softcap), A::P(self.tr.alts)])?;
        }
        self.launch(
            "logits_sample",
            (1, 1),
            1024,
            0,
            &[
                A::P(b.logits),
                A::I(c.n_vocab as i32),
                A::F(c.softcap),
                A::P(b.temp_d),
                A::P(b.rng),
                A::P(b.tok),
                A::P(b.pos),
                A::P(b.gen_buf),
            ],
        )
    }

    fn step(&self) -> Result<()> {
        if Self::icb_on() && self.prof.borrow().is_none() {
            return self.step_replayed();
        }
        self.record()?;
        self.sync()
    }

    /// INKWELL_METAL_ICB=1: the kernels of a token are encoded once (indirect command buffer) and replayed for every
    /// token instead of being encoded again (issue #66). Off by default until measured.
    fn icb_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("INKWELL_METAL_ICB").as_deref() == Ok("1"))
    }

    /// A token from the recording, made at the first token and again whenever the console tracing changes the
    /// kernels of a token; if a token cannot be recorded, every token is encoded as before.
    fn step_replayed(&self) -> Result<()> {
        // what is queued runs before the token
        self.sync()?;
        let key = (self.trace_on.get(), self.alts_on.get());
        let stale = self.icb.borrow().as_ref().is_none_or(|(k, _)| *k != key);
        if stale && !self.icb_failed.get() {
            self.sync()?;
            *self.icb.borrow_mut() = None;
            self.dev.rec_start(ICB_CAP)?;
            self.recording.set(true);
            let r = self.record();
            self.recording.set(false);
            let rec = self.dev.rec_finish();
            // the batch opened while recording holds no kernel
            if let Some(b) = self.batch.borrow_mut().take() {
                b.discard();
            }
            match (r, rec) {
                (Ok(()), Some(rec)) => {
                    eprintln!("Metal: the kernels of a token recorded once ({} kernels), replayed for every token", rec.n);
                    *self.icb.borrow_mut() = Some((key, rec));
                }
                (r, _) => {
                    eprintln!("Metal: the kernels of a token cannot be recorded ({:?}), encoded for every token", r.err());
                    self.icb_failed.set(true);
                }
            }
        }
        let icb = self.icb.borrow();
        let Some((_, rec)) = icb.as_ref() else {
            drop(icb);
            self.record()?;
            return self.sync();
        };
        let b = self.dev.batch()?;
        self.dev.replay(&b, rec);
        drop(icb);
        b.wait()
    }

    fn set_tok(&self, tok: u32) -> Result<()> {
        self.write(self.b.tok, &[tok as i32])
    }

    // ---------------------------------------------------------------------------------------------------
    // public interface (same as gpu.rs)

    pub fn set_sampling(&mut self, temp: f32, seed: u64) -> Result<()> {
        self.temp = temp;
        self.set_sampling_now(temp, seed)
    }
    /// The loaded adapter's id (lora.rs), if there is one.
    pub fn lora_id(&self) -> Option<&str> {
        self.lora_id.as_deref()
    }

    pub fn lora_active(&self) -> bool {
        self.lora_on.get()
    }

    /// Turn the adapter on or off for the next steps: the kernel reads the number (a recorded token stays valid).
    pub fn set_lora(&self, on: bool) -> Result<()> {
        if on && self.lora_id.is_none() {
            bail!("no LoRA loaded (serve --lora FILE)");
        }
        self.write(self.lora_on_d, &[if on { 1.0f32 } else { 0.0 }])?;
        self.lora_on.set(on);
        Ok(())
    }

    /// y += B (A x) for `n` tokens when layer `il` has a LoRA (lora_add in kernels.metal).
    pub(crate) fn lora_o(&self, il: usize, x: u64, y: u64, n: usize) -> Result<()> {
        let Some((a, bm)) = self.lora_w.get(il).copied().flatten() else { return Ok(()) };
        let c = &self.cfg;
        self.launch(
            "lora_add",
            (n as u32, 1),
            256,
            0,
            &[
                A::P(x),
                A::P(a),
                A::P(bm),
                A::P(y),
                A::P(self.lora_on_d),
                A::I((c.n_head * c.head_dim) as i32),
                A::I(self.lora_rank as i32),
                A::I(c.n_embd as i32),
            ],
        )
    }

    pub fn set_sampling_now(&self, temp: f32, seed: u64) -> Result<()> {
        self.write(self.b.rng, &[seed])?;
        self.write(self.b.temp_d, &[temp])
    }
    pub fn set_pos(&self, pos: usize) -> Result<()> {
        self.write(self.b.pos, &[pos as i32])
    }
    pub fn snapshot(&self, i: usize, restore: bool) -> Result<()> {
        self.sync()?;
        let (src, dst) = if restore { (self.snaps[i], self.hist_all) } else { (self.hist_all, self.snaps[i]) };
        unsafe { std::ptr::copy_nonoverlapping(self.arena.host(src), self.arena.host(dst), self.hist_bytes) };
        Ok(())
    }
    pub fn reset(&self) -> Result<()> {
        self.sync()?;
        unsafe { std::ptr::write_bytes(self.arena.host(self.hist_all), 0, self.hist_bytes) };
        self.set_pos(0)
    }
    pub fn next_token(&self) -> Result<u32> {
        Ok(self.read::<i32>(self.b.tok, 1)?[0] as u32)
    }
    pub fn step_next(&self) -> Result<()> {
        self.step()
    }
    /// The CUDA engine records a graph here; the Metal engine encodes every token anew (for now).
    pub fn capture(&mut self) -> Result<()> {
        Ok(())
    }
    pub fn pos(&self) -> Result<usize> {
        Ok(self.read::<i32>(self.b.pos, 1)?[0] as usize)
    }
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.read::<f32>(self.b.logits, self.cfg.n_vocab)
    }
    pub fn forward_logits(&self, tok: u32) -> Result<Vec<f32>> {
        self.set_tok(tok)?;
        self.step()?;
        self.logits()
    }
    /// Prompt reading: chunks of up to `pt` tokens (prefill.rs); the next token ends up in d_tok.
    /// INKWELL_METAL_TOKEN_PREFILL=1 reads it one token at a time (the reference for the checks).
    pub fn prefill(&self, toks: &[u32]) -> Result<()> {
        self.prefill_part(toks, true)
    }
    /// The prompt one token at a time, every token through the one-token path (the reference of the checks).
    pub fn prefill_one_by_one(&self, toks: &[u32]) -> Result<()> {
        for &t in toks {
            self.set_tok(t)?;
            self.step()?;
            if self.trace_on.get() {
                // the console: these prompt tokens count in the prompt's routing map, as a chunk's would
                let (k, ne) = (self.cfg.n_expert_used, self.cfg.n_expert);
                let ids = self.read::<i32>(self.tr.ids, self.slots.len() * k)?;
                let h = self.arena.host(self.tr.hist_pre) as *mut i32;
                for (i, &e) in ids.iter().enumerate() {
                    if e >= 0 && (e as usize) < ne {
                        unsafe { *h.add((i / k) * ne + e as usize) += 1 };
                    }
                }
            }
        }
        Ok(())
    }
    pub fn prefill_chunk(&self, toks: &[u32], last: bool) -> Result<()> {
        self.prefill_part(toks, last)
    }
    pub fn prefill_part(&self, toks: &[u32], last: bool) -> Result<()> {
        // a few tokens (a chat turn after a checkpoint) are faster one at a time than in a mostly empty chunk
        // (measured on an M1 Pro: 5 tokens 7.6-8.0 tok/s one by one, 3.9 in a chunk; 40 tokens 14.4 in a chunk)
        if toks.len() < 16 || std::env::var_os("INKWELL_METAL_TOKEN_PREFILL").is_some() {
            // every token is sampled, as before; without `last` the position still ends after the tokens
            return self.prefill_one_by_one(toks);
        }
        let n = toks.len();
        let mut i = 0;
        while i < n {
            let e = (i + self.pt).min(n);
            self.chunk(&toks[i..e], last && e == n)?;
            i = e;
        }
        Ok(())
    }
    pub fn generate(&self, prompt: &[u32], n: usize) -> Result<(Vec<u32>, f64, f64)> {
        let start = self.pos()?;
        if start + prompt.len() + n > self.max_ctx {
            bail!("context full");
        }
        let t0 = std::time::Instant::now();
        self.prefill(prompt)?;
        let t_pp = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        for _ in 1..n {
            self.step()?;
        }
        let t_tg = t1.elapsed().as_secs_f64();
        let first = start + prompt.len() - 1;
        let v = self.read::<i32>(self.b.gen_buf + (4 * first) as u64, n)?;
        Ok((v.into_iter().map(|t| t as u32).collect(), t_pp, t_tg))
    }

    /// The kernel micro-benchmarks of the CUDA engine (readbw, host reads of experts in RAM, kernel variants): CUDA
    /// only. On a Mac `profile` and `pprof` give the time of every kernel, and `metal-test` checks them.
    pub fn kbench(&self) -> Result<()> {
        bail!("kbench: CUDA only (on a Mac use profile, pprof and metal-test)")
    }

    /// Print a profile as the CUDA engine does: time, launches, time per launch, name; the costliest first.
    fn print_prof(v: &[(String, usize, f64)], top: usize) {
        for (k, n, t) in v.iter().take(top) {
            println!("{:>8.3} ms {:5}x {:>8.1} us  {k}", t * 1e3, n, t / *n as f64 * 1e6);
        }
    }

    /// One chunk of prompt at the current position with every kernel timed, as gpu.rs `profile_chunk`; the position
    /// is put back afterwards. Also the wall time of the same chunk without the profile, to check the sum.
    pub fn profile_chunk(&self, toks: &[u32]) -> Result<()> {
        let p0 = self.pos()?;
        let t = std::time::Instant::now();
        self.chunk(toks, false)?;
        self.sync()?;
        let plain = t.elapsed().as_secs_f64();
        self.set_pos(p0)?;
        self.prof_start()?;
        let t = std::time::Instant::now();
        self.chunk(toks, false)?;
        self.sync()?;
        let total = t.elapsed().as_secs_f64();
        let method = self.prof_method();
        let v = self.prof_take();
        self.set_pos(p0)?;
        let sum: f64 = v.iter().map(|x| x.2).sum();
        println!(
            "eager chunk of {}: {:.2} ms (kernels {:.2} ms in {} launches; without the profile {:.2} ms; {method})",
            toks.len(),
            total * 1e3,
            sum * 1e3,
            v.iter().map(|x| x.1).sum::<usize>(),
            plain * 1e3
        );
        Self::print_prof(&v, 25);
        Ok(())
    }

    /// One decode step at the current position with every kernel timed, as gpu.rs `profile`; the position and the
    /// token are put back afterwards. Also the wall time of a step without the profile, to check the sum.
    pub fn profile(&self, tok: u32) -> Result<()> {
        let p0 = self.pos()?;
        let mut plain = f64::MAX;
        for _ in 0..3 {
            self.set_pos(p0)?;
            self.set_tok(tok)?;
            let t = std::time::Instant::now();
            self.step()?;
            plain = plain.min(t.elapsed().as_secs_f64());
        }
        self.set_pos(p0)?;
        self.set_tok(tok)?;
        self.prof_start()?;
        let t = std::time::Instant::now();
        self.step()?;
        let total = t.elapsed().as_secs_f64();
        let method = self.prof_method();
        let v = self.prof_take();
        self.set_pos(p0)?;
        let sum: f64 = v.iter().map(|x| x.2).sum();
        println!(
            "eager token: {:.2} ms (kernels {:.2} ms in {} launches; a step without the profile {:.2} ms; {method})",
            total * 1e3,
            sum * 1e3,
            v.iter().map(|x| x.1).sum::<usize>(),
            plain * 1e3
        );
        Self::print_prof(&v, 30);
        Ok(())
    }
    /// Turn the console telemetry on or off. Metal encodes every token anew, so the telemetry kernels are
    /// simply encoded or not from the next token on; while it is off, nothing of it runs.
    pub fn set_trace(&mut self, on: bool, alts: bool) -> Result<()> {
        self.trace_on.set(on);
        self.alts_on.set(on && alts);
        Ok(())
    }
    pub fn tracing(&self) -> bool {
        self.trace_on.get()
    }
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }
    /// The visits in the order a token goes through them: (slot, physical layer, pass, sliding-window attention).
    pub fn visits(&self) -> Vec<(usize, usize, usize, bool)> {
        let c = &self.cfg;
        let n_core = c.core_end - c.core_start;
        let mut v = Vec::new();
        for il in 0..c.core_start {
            v.push((il, il, 0, self.layers[il].swa));
        }
        for pass in 0..c.n_passes {
            for ip in c.core_start..c.core_end {
                let slot = if pass == 0 { ip } else { c.n_phys + (pass - 1) * n_core + (ip - c.core_start) };
                v.push((slot, ip, pass, self.layers[ip].swa));
            }
        }
        for il in c.core_end..c.n_phys {
            v.push((il, il, 0, self.layers[il].swa));
        }
        v
    }
    /// After a decode step: what the token just computed did.
    pub fn read_trace(&self) -> Result<TokenTrace> {
        let n = self.slots.len() * self.cfg.n_expert_used;
        let ids = self.read::<i32>(self.tr.ids, n)?;
        let w = self.read::<f32>(self.tr.w, n)?;
        let n_alt = if self.alts_on.get() { 5 } else { 0 };
        let alts = if n_alt > 0 { self.read::<f32>(self.tr.alts, 10)? } else { vec![0.0; 10] };
        Ok(TokenTrace {
            ids,
            w,
            alt_ids: alts[..n_alt].iter().map(|x| x.to_bits()).collect(),
            alt_p: alts[5..5 + n_alt].to_vec(),
            lru_bytes: None,
        })
    }
    /// The expert cache of the CUDA engine (counters since the load): none on Metal, every expert stays in the
    /// memory the GPU may use.
    pub fn lru_stats(&self) -> Result<Option<[u64; 3]>> {
        Ok(None)
    }
    /// Bytes of each expert in RAM now, per physical layer: always the placement of the load on Metal.
    pub fn host_experts_now(&self) -> Result<Vec<Vec<usize>>> {
        Ok(self.host_experts.clone())
    }
    /// The per-visit expert counts accumulated by the prompt chunks since the last call ([slot][expert]), then
    /// zero them.
    pub fn take_prefill_hist(&self) -> Result<Vec<i32>> {
        let n = self.slots.len() * self.cfg.n_expert;
        let h = self.read::<i32>(self.tr.hist_pre, n)?;
        unsafe { std::ptr::write_bytes(self.arena.host(self.tr.hist_pre), 0, 4 * n) };
        Ok(h)
    }
    pub fn spec_verify(&self, _cur: u32, _drafts: &[u32], _u01: &mut dyn FnMut() -> f32) -> Result<Vec<u32>> {
        bail!("speculative decoding: CUDA only")
    }
    pub fn eval_nll(&self, toks: &[u32]) -> Result<(Vec<f32>, Vec<u32>)> {
        // token by token: the NLL of each next token from the softcapped logits
        let mut nll = Vec::new();
        let mut arg = Vec::new();
        for i in 0..toks.len().saturating_sub(1) {
            let lg = self.forward_logits(toks[i])?;
            let m = lg.iter().cloned().fold(f32::MIN, f32::max);
            let z: f64 = lg.iter().map(|&v| ((v - m) as f64).exp()).sum();
            nll.push((z.ln() - (lg[toks[i + 1] as usize] - m) as f64) as f32);
            arg.push(lg.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32);
        }
        Ok((nll, arg))
    }
    /// The checkpoints hold the sliding-window rings as they are: a ring sized for a chunk past PT is another
    /// layout (the signature of v0.7.1 stays for an f16 cache with the 512-token ring, so its KV files are still
    /// read). A quantized cache names its streams as the CUDA engine does (bytes per position of every stream,
    /// bytes of the checkpointed state).
    pub fn kv_signature(&self, model_id: &str) -> String {
        if self.slots.iter().any(|s| s.kvd != 0) {
            let rows: Vec<String> =
                self.slots.iter().map(|s| s.rows.iter().map(|r| r.1.to_string()).collect::<Vec<_>>().join(".")).collect();
            let blobs: usize = self.slots.iter().flat_map(|s| s.blobs.iter().map(|b| b.1)).sum();
            format!("{model_id}|metal|{}|{}|{}", rows.join(","), blobs, self.hist_bytes)
        } else if self.ring_pt == crate::shared::PT {
            format!("{model_id}|metal-f16")
        } else {
            format!("{model_id}|metal-f16|ring{}", self.ring_pt)
        }
    }
    /// The part of the state that is not one KV row per position: the rings of the sliding-window layers, the
    /// 8-bit ring of the mixed KV and the convolution histories (the same content as the CUDA checkpoint, in this
    /// engine's own layout).
    /// The non-positional state; `_fed` (tokens fed) is used by the CUDA backend, which keeps only the last window
    /// of each sliding-window ring. Here the rings are saved whole, as before.
    pub fn capture_ckpt(&self, _fed: usize) -> Result<Vec<u8>> {
        self.sync()?;
        let mut out = Vec::new();
        for &(p, n) in self.slots.iter().flat_map(|s| s.blobs.iter()) {
            let start = out.len();
            out.resize(start + n, 0u8);
            unsafe { std::ptr::copy_nonoverlapping(self.arena.host(p), out[start..].as_mut_ptr(), n) };
        }
        let start = out.len();
        out.resize(start + self.hist_bytes, 0u8);
        unsafe { std::ptr::copy_nonoverlapping(self.arena.host(self.hist_all), out[start..].as_mut_ptr(), self.hist_bytes) };
        Ok(out)
    }
    /// After a prompt the sampled token is not processed yet, so the state is still the one after the prompt.
    pub fn capture_ckpt_before_last(&self, fed: usize) -> Result<Vec<u8>> {
        self.capture_ckpt(fed)
    }
    fn restore_ckpt(&self, data: &[u8]) -> Result<()> {
        self.sync()?;
        let blobs: usize = self.slots.iter().flat_map(|s| s.blobs.iter().map(|b| b.1)).sum();
        if data.len() != blobs + self.hist_bytes {
            bail!("checkpoint of {} bytes, this engine expects {}", data.len(), blobs + self.hist_bytes);
        }
        let mut o = 0;
        for &(p, n) in self.slots.iter().flat_map(|s| s.blobs.iter()) {
            unsafe { std::ptr::copy_nonoverlapping(data[o..].as_ptr(), self.arena.host(p), n) };
            o += n;
        }
        unsafe { std::ptr::copy_nonoverlapping(data[o..].as_ptr(), self.arena.host(self.hist_all), self.hist_bytes) };
        Ok(())
    }
    /// Restore a checkpoint taken at `pos` while the KV rows before it are still in place.
    pub fn restore_state(&self, data: &[u8], pos: usize) -> Result<()> {
        self.restore_ckpt(data)?;
        self.set_pos(pos)
    }
    /// The rows [0, lmax) of every position-indexed stream (f16: K then V of every global-attention cache),
    /// stream after stream.
    pub fn dump_rows(&self, lmax: usize) -> Result<Vec<u8>> {
        self.sync()?;
        let mut out = Vec::new();
        for &(p, rb) in self.slots.iter().flat_map(|s| s.rows.iter()) {
            let n = rb * lmax.min(self.max_ctx);
            let start = out.len();
            out.resize(start + rb * lmax, 0u8);
            unsafe { std::ptr::copy_nonoverlapping(self.arena.host(p), out[start..].as_mut_ptr(), n) };
        }
        Ok(out)
    }
    /// Bytes of one position of every position-indexed stream, in the order of `dump_rows`.
    pub fn row_streams(&self) -> Vec<usize> {
        self.slots.iter().flat_map(|s| s.rows.iter().map(|r| r.1)).collect()
    }
    /// Load the first rows of every position-indexed stream and the checkpoint `ckpt` of a file; the engine is
    /// then at its position. The file is checked against this engine first, and its checksums while it is read:
    /// on an error the state of the engine is undefined (the caller resets it).
    pub fn load_entry(&self, e: &kvdisk::Entry, ckpt: usize) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        self.sync()?;
        let blobs: usize = self.slots.iter().flat_map(|s| s.blobs.iter().map(|b| b.1)).sum();
        e.check(ckpt, &self.row_streams(), blobs + self.hist_bytes, self.max_ctx)?;
        let (pos, off, len) = e.ckpts[ckpt];
        let mut chk = e.row_check(ckpt);
        let mut f = std::fs::File::open(&e.path)?;
        let mut stream_off = e.rows_off;
        for &(p, rb) in self.slots.iter().flat_map(|s| s.rows.iter()) {
            f.seek(SeekFrom::Start(stream_off))?;
            let dst = unsafe { std::slice::from_raw_parts_mut(self.arena.host(p), rb * pos) };
            f.read_exact(dst)?;
            if let Some(c) = &mut chk {
                c.feed(dst)?;
            }
            stream_off += (rb * e.lmax) as u64;
        }
        let mut data = vec![0u8; len];
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut data)?;
        if let Some(c) = chk {
            c.finish(&data)?;
        }
        self.restore_ckpt(&data)?;
        self.set_pos(pos)
    }
}

fn type_code(t: GgmlType) -> i32 {
    match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::BF16 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q4_K => 4,
        GgmlType::Q5_K => 5,
        GgmlType::Q6_K => 6,
        GgmlType::IQ2_XXS => 7,
        GgmlType::IQ2_XS => 8,
        GgmlType::IQ2_S => 9,
        GgmlType::IQ3_XXS => 10,
        GgmlType::IQ4_NL => 11,
        GgmlType::NVFP4 => 12,
        GgmlType::Q2_0 => 13,
        GgmlType::IQ1_S => 14,
        GgmlType::IQ4_XS => 15,
        GgmlType::IQ3_S | GgmlType::MXFP4 | GgmlType::Other(_) => -1,
    }
}
