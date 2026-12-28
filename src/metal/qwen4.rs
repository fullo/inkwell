//! Metal decode path of Qwen4 (GGUF arch `qwen4exp`), one token per forward, checked against the CPU reference in
//! qwen4.rs (its parent module, whose weights and helpers it reads). The macOS counterpart of qwen4_gpu.rs (CUDA),
//! with the same order of kernels: every step is one kernel of kernels_qwen4.metal or one GEMV of kernels.metal,
//! queued in one command buffer per token with a barrier between kernels.
//!
//! The weights are the memory-mapped GGUF parts themselves, wrapped without a copy (unified memory), as the Inkling
//! engine does; a part whose only tensor the GPU does not read (the PLE n-gram table, 11.5 GB of the second part of
//! Unsloth's split) is not wrapped, so it stays a file mapping the CPU reads 16 rows of per token. The small f32
//! vectors (norms, convolution weights) and all the state live in the engine's own buffers.
//!
//! The Inkling engine (engine.rs) is untouched: this path compiles kernels.metal followed by kernels_qwen4.metal into
//! a library of its own, with the one weight type Inkling has no kernel for (IQ3_S, the down experts of UD-IQ3_XXS).

use super::{Hc, Mixer, Model};
use crate::gguf::{GgmlType, Gguf};
use crate::gpu::Weights;
use crate::gpu::dev::{A, Batch, Buf, Dev};
use crate::model::W;
use anyhow::{Context, Result, bail};
use objc2_metal::MTLBuffer;
use std::cell::RefCell;

const KERNELS_QWEN4: &str = include_str!("kernels_qwen4.metal");

/// The MSL source of this path: Inkling's kernels (with their tables), then the Qwen4 kernels with the IQ3_S grid.
pub fn source() -> String {
    let grid: Vec<String> = crate::tables::IQ3S_GRID.iter().map(|x| format!("0x{x:x}u")).collect();
    let t = format!("constant uint IQ3S_GRID[512] = {{{}}};\n", grid.join(","));
    format!("{}\n{}", crate::gpu::source(), KERNELS_QWEN4.replacen("// @Q4TABLES@", &t, 1))
}

/// The kernels' code for a weight type (kernels.metal T_*; T_IQ3_S = 16 in kernels_qwen4.metal).
fn type_code(t: GgmlType) -> Result<i32> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::BF16 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q4_K => 4,
        GgmlType::Q5_K => 5,
        GgmlType::Q6_K => 6,
        GgmlType::IQ3_XXS => 10,
        GgmlType::IQ4_NL => 11,
        GgmlType::IQ4_XS => 15,
        GgmlType::IQ3_S => 16,
        t => bail!("Qwen4 Metal path: no kernel for weight type {t:?}"),
    })
}

/// GEMV kernel name stem for a type (the `_r2` variants of kernels.metal, `gemvd_` for the wide rows).
fn gemv_stem(t: GgmlType) -> Result<&'static str> {
    Ok(match t {
        GgmlType::F32 => "f32",
        GgmlType::F16 => "f16",
        GgmlType::BF16 => "bf16",
        GgmlType::Q8_0 => "q8_0",
        GgmlType::Q4_K => "q4_k",
        GgmlType::Q5_K => "q5_k",
        GgmlType::Q6_K => "q6_k",
        GgmlType::IQ3_XXS => "iq3_xxs",
        GgmlType::IQ4_NL => "iq4_nl",
        GgmlType::IQ4_XS => "iq4_xs",
        GgmlType::IQ3_S => "iq3_s",
        t => bail!("Qwen4 Metal path: no GEMV for weight type {t:?}"),
    })
}

/// A weight seen by the GPU: its address, bytes between the matrices of an expert tensor in `ms` (0 for a matrix).
#[derive(Clone, Copy)]
struct T {
    ptr: u64,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    ms: i64,
}

/// The engine's own memory: buffers of at least 256 MiB in unified memory handed out in 256-byte aligned pieces,
/// all allocated before the first batch (a batch declares the buffers that exist when it starts).
struct Arena<'d> {
    dev: &'d Dev,
    chunks: RefCell<Vec<(Buf, u64, usize, usize)>>, // (buffer, GPU address, size, used)
    bytes: std::cell::Cell<usize>,
}

impl Arena<'_> {
    fn alloc(&self, n: usize) -> Result<u64> {
        let n = n.max(16).next_multiple_of(256);
        let mut ch = self.chunks.borrow_mut();
        if let Some(c) = ch.last_mut().filter(|c| c.3 + n <= c.2) {
            let a = c.1 + c.3 as u64;
            c.3 += n;
            return Ok(a);
        }
        let size = n.max(256 << 20);
        let (b, addr) = self.dev.alloc(size)?;
        self.bytes.set(self.bytes.get() + size);
        ch.push((b, addr, size, n));
        Ok(addr)
    }
    /// the CPU pointer of a GPU address in the arena
    fn host(&self, addr: u64) -> *mut u8 {
        let ch = self.chunks.borrow();
        let c = ch.iter().find(|c| addr >= c.1 && addr < c.1 + c.2 as u64).expect("address outside the Qwen4 arena");
        unsafe { (c.0.contents().as_ptr() as *mut u8).add((addr - c.1) as usize) }
    }
    fn write<V: Copy>(&self, addr: u64, v: &[V]) {
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.host(addr), std::mem::size_of_val(v)) };
    }
    fn read<V: Copy + Default>(&self, addr: u64, n: usize) -> Vec<V> {
        let mut v = vec![V::default(); n];
        unsafe { std::ptr::copy_nonoverlapping(self.host(addr), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<V>()) };
        v
    }
    #[allow(dead_code)]
    fn zero(&self, addr: u64, bytes: usize) {
        unsafe { std::ptr::write_bytes(self.host(addr), 0, bytes) };
    }
    fn up_f32(&self, v: &[f32]) -> Result<u64> {
        let a = self.alloc(v.len() * 4)?;
        self.write(a, v);
        Ok(a)
    }
}

/// The quantized KV of one full-attention layer: its buffers and the Q4KV struct the kernels read
/// (kernels_qwen4.metal), as kv_quant of qwen4_gpu.rs: [q8 K, q8 V, s8 K, s8 V, q4 K, q4 V, s4 K, s4 V, tag].
fn kv_quant(arena: &Arena, r8: usize, c4: usize, nkv: usize, hd: usize) -> Result<(u64, [u64; 9])> {
    let g = hd / 32;
    let mut d = [0u64; 9];
    for isv in 0..2 {
        if r8 > 0 {
            d[isv] = arena.alloc(r8 * nkv * hd)?;
            d[2 + isv] = arena.alloc(r8 * nkv * g * 2)?;
        }
        if c4 > 0 {
            d[4 + isv] = arena.alloc(c4 * nkv * hd / 2)?;
            d[6 + isv] = arena.alloc(c4 * nkv * g * 2)?;
        }
    }
    if r8 > 0 {
        // no ring row holds a position yet
        d[8] = arena.alloc(r8 * 4)?;
        arena.write(d[8], &vec![-1i32; r8]);
    }
    let mut bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
    for v in [r8 as i32, c4 as i32, nkv as i32, 0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let p = arena.alloc(bytes.len())?;
    arena.write(p, &bytes);
    Ok((p, d))
}

/// The GGUF parts wrapped for the GPU (None: a part the GPU does not read).
struct Parts {
    parts: Vec<(&'static Gguf, Option<Weights>)>,
}

impl Parts {
    /// GPU address of a weight's data, inside one of the wrapped parts.
    fn addr(&self, w: &W) -> Option<u64> {
        let p = w.data.as_ptr() as usize;
        self.parts.iter().find_map(|(g, wt)| {
            let base = g.mmap.as_ptr() as usize;
            let inside = p >= base && p + w.data.len() <= base + g.mmap.len();
            if inside { wt.as_ref().and_then(|wt| wt.addr_at(p - base, w.data.len())) } else { None }
        })
    }
}

struct HcG {
    norm: u64,
    down: T,
    up: T,
}

struct PleG {
    key: T,
    value: T,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv: u64,
    ring: u64,
}

enum Mx {
    Lin { qkvz: T, ba: T, a: u64, dt_bias: u64, conv: u64, norm: u64, out: T, s: u64, hist: u64 },
    Full { q: T, k: T, v: T, q_norm: u64, k_norm: u64, o: T, iq: T, ik: T, iq_norm: u64, ik_norm: u64, kc: u64, vc: u64, kraw: u64, pooled: u64, kq: u64 },
}

struct LG {
    hca: HcG,
    hcf: HcG,
    ple: Option<PleG>,
    mx: Mx,
    router: T,
    gate_exps: T,
    up_exps: T,
    down_exps: T,
    shexp_gate: T,
    gate_shexp: T,
    up_shexp: T,
    down_shexp: T,
}

/// Work buffers (GPU addresses), sized for the largest use.
struct Bufs {
    res: u64,
    xn: u64,
    lo: u64,
    gate: u64,
    x: u64,
    y: u64,
    qkvz: u64,
    ba: u64,
    mixed: u64,
    o: u64,
    qg: u64,
    kk: u64,
    vv: u64,
    q: u64,
    ag: u64,
    ao: u64,
    qv: u64,
    score: u64,
    cells: u64,
    rl: u64,
    ids: u64,
    wts: u64,
    eg: u64,
    eu: u64,
    eh: u64,
    ed: u64,
    shg: u64,
    shu: u64,
    shh: u64,
    shy: u64,
    sg: u64,
    ple_emb: u64,
    pk: u64,
    pv: u64,
    pq: u64,
    pg: u64,
    pgated: u64,
    pn: u64,
    logits: u64,
    /// the step's parameters [pos, token], read by the kernels (so that the recorded token replays unchanged)
    par: u64,
    /// the raw indexer key of the token, copied to its row by q4_qk_post
    kr: u64,
    /// the QSA selection: [cells, cells used (0: every cell 0..pos)]
    meta: u64,
}

/// Where the rows of one full-attention layer live, for the snapshots that carry the KV: regions indexed by
/// position (bytes per row), the 8-bit ring (rows by slot), the pooled QSA keys (bytes per block).
struct KvRows {
    by_pos: Vec<(u64, usize)>,
    ring: Vec<(u64, usize)>,
    r8: usize,
    pooled: (u64, usize),
}

/// The activations of a prompt chunk of up to `t` tokens (every buffer holds t rows), as Cb of qwen4_gpu.rs.
struct Cb {
    t: usize,
    toks: u64,
    ple: u64,
    res: u64,
    xn: u64,
    lo: u64,
    lo2: u64,
    gate: u64,
    x: u64,
    y: u64,
    qkvz: u64,
    ba: u64,
    mixed: u64,
    o: u64,
    qg: u64,
    kk: u64,
    vv: u64,
    kr: u64,
    q: u64,
    ag: u64,
    ao: u64,
    qv: u64,
    score: u64,
    cells: u64,
    meta: u64,
    rl: u64,
    ids: u64,
    wts: u64,
    off: u64,
    alist: u64,
    tiles: u64,
    eg: u64,
    eu: u64,
    eh: u64,
    ed: u64,
    shg: u64,
    shu: u64,
    shh: u64,
    shy: u64,
    sg: u64,
    pk: u64,
    pv: u64,
    pq: u64,
    pg: u64,
    pgated: u64,
    pn: u64,
}

pub struct Engine<'m> {
    m: &'m Model,
    /// declared before the device's users so it drops first (fields drop in order)
    batch: RefCell<Option<Batch>>,
    arena: Arena<'static>,
    _parts: Parts,
    dev: &'static Dev,
    layers: Vec<LG>,
    embd: T,
    head: HcG,
    output: T,
    b: Bufs,
    cb: Cb,
    max_ctx: usize,
    pub pos: usize,
    toks: Vec<u32>,
    dense: bool,
    /// the prompt GEMMs on the Metal 4 matrix units (gemmt_, M5 and later; INKWELL_Q4_TENSOR=1)
    tensor: bool,
    gemv_prefill: bool,
    /// state to clear on reset and to copy in a snapshot: (address, bytes)
    state: Vec<(u64, usize)>,
    /// the KV rows of the full-attention layers, for the snapshots that carry them
    kv_rows: Vec<KvRows>,
    /// bytes the GPU reads (the server's profile names them as the CUDA engine's): all of it in unified memory
    pub vram_bytes: usize,
    pub host_bytes: usize,
    /// bytes the GPU reads: the wrapped weights (mapped file, no copy) and the engine's own buffers
    pub mapped_bytes: usize,
    pub own_bytes: usize,
    /// kernels queued for the last token
    pub kernels: std::cell::Cell<usize>,
    /// the kernels of a token recorded once into an indirect command buffer and replayed (INKWELL_Q4_NO_ICB=1:
    /// launched kernel by kernel for every token)
    rec: RefCell<Option<crate::gpu::dev::Recording>>,
    no_icb: bool,
    /// set by `alongside` for the next kernel; `concurrent` false (INKWELL_Q4_SERIAL=1): a barrier before every kernel
    conc: std::cell::Cell<bool>,
    concurrent: bool,
    /// gate, up and swiglu in one kernel (q4_gemv2_*; INKWELL_Q4_FFN_FUSED=0: three)
    ffn_fused: bool,
    /// INKWELL_Q4_ROUTER_GEMM=1: the router of a prompt chunk by the GEMM (default: GEMVs, as token by token)
    router_gemm: bool,
    /// the LoRA of the model (qwen4_lora.rs, INKWELL_Q4_LORA), in the arena: per layer the mixer output (A, B) and
    /// the FFN (A shared, A experts, B); the rank, and the on/off number the kernels read (1.0: on)
    lora_w: Vec<Option<(u64, u64)>>,
    lora_ffn: Vec<Option<(u64, u64, u64)>>,
    lora_rank: usize,
    lora_on_d: u64,
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        let _ = self.sync();
    }
}

impl<'m> Engine<'m> {
    pub fn new(m: &'m Model, max_ctx: usize) -> Result<Self> {
        let c = &m.cfg;
        if c.head_dim != 256 || c.d_state != 128 || c.idx_dim > 128 || c.idx_heads > 4 || c.n_expert > 1024 || c.n_expert % 32 != 0 || c.n_rot > c.head_dim || c.n_expert_used > 64 {
            bail!(
                "Qwen4 Metal path: unsupported shape (head_dim {}, d_state {}, indexer {}x{}, experts {})",
                c.head_dim,
                c.d_state,
                c.idx_heads,
                c.idx_dim,
                c.n_expert
            );
        }
        let t0 = std::time::Instant::now();
        // leaked: the engine is made once per process, and the arena and the parts borrow the device
        let dev: &'static Dev = Box::leak(Box::new(Dev::new(&source(), std::env::var_os("INKWELL_METAL_FAST_MATH").is_some())?));
        eprintln!("qwen4 metal: {} kernels compiled in {:.2?}", dev.info().name, t0.elapsed());

        // wrap every part the GPU reads: all of them but one holding only the PLE table
        let mut parts = Vec::new();
        let mut mapped_bytes = 0;
        for g in &m.files {
            let gpu_reads = g.tensors.keys().any(|n| n != "per_layer_token_embd.weight");
            let wt = if gpu_reads {
                mapped_bytes += g.mmap.len();
                Some(Weights::map(dev, g)?)
            } else {
                None
            };
            parts.push((*g, wt));
        }
        let parts = Parts { parts };
        let arena = Arena { dev, chunks: RefCell::new(Vec::new()), bytes: std::cell::Cell::new(0) };
        // a weight: its address in a wrapped part, or a copy in the arena (a tensor of a part that is not wrapped)
        let wt = |w: &W| -> Result<T> {
            type_code(w.ty)?;
            let ptr = match parts.addr(w) {
                Some(a) => a,
                None => {
                    let a = arena.alloc(w.data.len())?;
                    arena.write(a, w.data);
                    a
                }
            };
            let ms = w.rows * w.row_bytes;
            Ok(T { ptr, ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, ms: if w.data.len() > ms { ms as i64 } else { 0 } })
        };
        let row = |v: &[f32]| -> Result<T> { Ok(T { ptr: arena.up_f32(v)?, ty: GgmlType::F32, rows: 1, cols: v.len(), row_bytes: v.len() * 4, ms: 0 }) };
        let hcg = |h: &Hc| -> Result<HcG> { Ok(HcG { norm: arena.up_f32(&h.norm)?, down: wt(&h.down_inject)?, up: wt(&h.up)? }) };

        let (d, hc) = (c.n_embd, c.hc);
        let hd = hc * d;
        let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
        let kvd = c.n_head_kv * c.head_dim;
        let ple_hist = (c.ple_kernel - 1) * c.ple_ngram;
        // the KV of the full-attention layers (INKWELL_KV): f16, or the 8-bit ring of r8 positions and/or the
        // 4-bit store of c4 (Q4KV of kernels_qwen4.metal), as the CUDA engine
        let kvq: Option<(usize, usize)> = match crate::shared::KvMode::from_env() {
            crate::shared::KvMode::F16 => None,
            crate::shared::KvMode::Q8 => Some((max_ctx, 0)),
            crate::shared::KvMode::Q4 => Some((0, max_ctx)),
            crate::shared::KvMode::Mix(n) if n >= max_ctx => Some((max_ctx, 0)),
            crate::shared::KvMode::Mix(n) => Some((n, max_ctx)),
        };
        let mut kv_rows: Vec<KvRows> = Vec::new();
        let mut state = Vec::new();
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in &m.layers {
            let ple = match &l.ple {
                Some(p) => {
                    let ring = arena.alloc(ple_hist * hd * 4)?;
                    state.push((ring, ple_hist * hd * 4));
                    Some(PleG {
                        key: wt(&p.key)?,
                        value: wt(&p.value)?,
                        norm_key: arena.up_f32(&p.norm_key)?,
                        norm_query: arena.up_f32(&p.norm_query)?,
                        norm_conv: arena.up_f32(&p.norm_conv)?,
                        conv: arena.up_f32(&p.conv)?,
                        ring,
                    })
                }
                None => None,
            };
            let mx = match &l.mixer {
                Mixer::Linear { qkv_gate, beta_alpha, a, dt_bias, conv, norm, out } => {
                    let s_bytes = c.v_heads * c.d_state * c.d_state * 4;
                    let h_bytes = (c.n_conv - 1) * channels * 4;
                    let (s, hist) = (arena.alloc(s_bytes)?, arena.alloc(h_bytes)?);
                    state.push((s, s_bytes));
                    state.push((hist, h_bytes));
                    Mx::Lin {
                        qkvz: wt(qkv_gate)?,
                        ba: wt(beta_alpha)?,
                        a: arena.up_f32(a)?,
                        dt_bias: arena.up_f32(dt_bias)?,
                        conv: arena.up_f32(conv)?,
                        norm: arena.up_f32(norm)?,
                        out: wt(out)?,
                        s,
                        hist,
                    }
                }
                Mixer::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm } => {
                    let f16_rows = if kvq.is_some() { 0 } else { max_ctx };
                    let (kc, vc) = (arena.alloc(f16_rows * kvd * 2)?, arena.alloc(f16_rows * kvd * 2)?);
                    let kraw = arena.alloc(max_ctx * c.idx_dim * 4)?;
                    let pooled = arena.alloc((max_ctx / c.qsa_block + 1) * c.idx_dim * 4)?;
                    let mut rows = KvRows { by_pos: Vec::new(), ring: Vec::new(), r8: 0, pooled: (pooled, c.idx_dim * 4) };
                    let kq = match kvq {
                        Some((r8, c4)) => {
                            let (p, d) = kv_quant(&arena, r8, c4, c.n_head_kv, c.head_dim)?;
                            let g = c.head_dim / 32;
                            if c4 > 0 {
                                for isv in 0..2 {
                                    rows.by_pos.push((d[4 + isv], kvd / 2));
                                    rows.by_pos.push((d[6 + isv], c.n_head_kv * g * 2));
                                }
                            }
                            if r8 > 0 {
                                for isv in 0..2 {
                                    rows.ring.push((d[isv], kvd));
                                    rows.ring.push((d[2 + isv], c.n_head_kv * g * 2));
                                }
                                rows.ring.push((d[8], 4));
                            }
                            rows.r8 = r8;
                            p
                        }
                        None => {
                            rows.by_pos = vec![(kc, kvd * 2), (vc, kvd * 2)];
                            0
                        }
                    };
                    rows.by_pos.push((kraw, c.idx_dim * 4));
                    kv_rows.push(rows);
                    Mx::Full {
                    q: wt(q)?,
                    k: wt(k)?,
                    v: wt(v)?,
                    q_norm: arena.up_f32(q_norm)?,
                    k_norm: arena.up_f32(k_norm)?,
                    o: wt(o)?,
                    iq: wt(iq)?,
                    ik: wt(ik)?,
                    iq_norm: arena.up_f32(iq_norm)?,
                    ik_norm: arena.up_f32(ik_norm)?,
                    kc,
                    vc,
                    kraw,
                    pooled,
                    kq,
                    }
                }
            };
            layers.push(LG {
                hca: hcg(&l.hc_attn)?,
                hcf: hcg(&l.hc_ffn)?,
                ple,
                mx,
                router: wt(&l.router)?,
                gate_exps: wt(&l.gate_exps)?,
                up_exps: wt(&l.up_exps)?,
                down_exps: wt(&l.down_exps)?,
                shexp_gate: row(&l.shexp_gate_inp)?,
                gate_shexp: wt(&l.gate_shexp)?,
                up_shexp: wt(&l.up_shexp)?,
                down_shexp: wt(&l.down_shexp)?,
            });
        }
        let embd = wt(&m.tok_embd)?;
        let head = HcG { norm: arena.up_f32(&m.head_norm)?, down: wt(&m.head_down)?, up: wt(&m.head_up)? };
        let output = wt(&m.output)?;
        let ff = m.layers[0].gate_exps.rows;
        let fs = m.layers[0].gate_shexp.rows;
        let k = c.n_expert_used;
        let n_blocks = max_ctx / c.qsa_block + 1;
        let n_lo_max = layers.iter().flat_map(|l| [l.hca.down.rows, l.hcf.down.rows]).chain([head.down.rows]).max().unwrap_or(0);
        let ple_in = m.layers.iter().filter_map(|l| l.ple.as_ref()).map(|p| p.key.cols).max().unwrap_or(16);
        let f4 = |n: usize| arena.alloc(n * 4);
        let b = Bufs {
            res: f4(hd)?,
            xn: f4(hd)?,
            lo: f4(n_lo_max)?,
            gate: f4(hd)?,
            x: f4(d)?,
            y: f4(d)?,
            qkvz: f4(2 * channels)?,
            ba: f4(2 * c.v_heads)?,
            mixed: f4(channels)?,
            o: f4(c.v_heads * c.d_state)?,
            qg: f4(2 * c.n_head * c.head_dim)?,
            kk: f4(kvd)?,
            vv: f4(kvd)?,
            q: f4(c.n_head * c.head_dim)?,
            ag: f4(c.n_head * c.head_dim)?,
            ao: f4(c.n_head * c.head_dim)?,
            qv: f4(c.idx_heads * c.idx_dim)?,
            score: f4(n_blocks)?,
            cells: f4(max_ctx + 16)?,
            rl: f4(c.n_expert)?,
            ids: f4(k)?,
            wts: f4(k)?,
            eg: f4(k * ff)?,
            eu: f4(k * ff)?,
            eh: f4(k * ff)?,
            ed: f4(k * d)?,
            shg: f4(fs)?,
            shu: f4(fs)?,
            shh: f4(fs)?,
            shy: f4(d)?,
            sg: f4(16)?,
            ple_emb: f4(ple_in)?,
            pk: f4(hd)?,
            pv: f4(d)?,
            pq: f4(hd)?,
            pg: f4(16)?,
            pgated: f4(hd)?,
            pn: f4(hd)?,
            logits: f4(c.n_vocab)?,
            par: f4(16)?,
            kr: f4(c.idx_dim)?,
            meta: f4(4)?,
        };
        // the prompt chunk: INKWELL_Q4_PT tokens (default 512, as the CUDA engine)
        let pt: usize = std::env::var("INKWELL_Q4_PT").ok().and_then(|v| v.parse().ok()).unwrap_or(512).clamp(1, 4096);
        let cstride = c.qsa_budget + c.qsa_block;
        let cb = {
            let fc = |n: usize| arena.alloc(n * 4 * pt);
            Cb {
                t: pt,
                toks: fc(1)?,
                ple: fc(ple_in)?,
                res: fc(hd)?,
                xn: fc(hd)?,
                lo: fc(n_lo_max)?,
                lo2: fc(n_lo_max)?,
                gate: fc(hd)?,
                x: fc(d)?,
                y: fc(d)?,
                qkvz: fc(m.layers.iter().filter_map(|l| if let Mixer::Linear { qkv_gate, .. } = &l.mixer { Some(qkv_gate.rows) } else { None }).max().unwrap_or(0))?,
                ba: fc(2 * c.v_heads)?,
                mixed: fc(channels)?,
                o: fc(c.v_heads * c.d_state)?,
                qg: fc(2 * c.n_head * c.head_dim)?,
                kk: fc(kvd)?,
                vv: fc(kvd)?,
                kr: fc(c.idx_dim)?,
                q: fc(c.n_head * c.head_dim)?,
                ag: fc(c.n_head * c.head_dim)?,
                ao: fc(c.n_head * c.head_dim)?,
                qv: fc(c.idx_heads * c.idx_dim)?,
                score: fc(n_blocks)?,
                cells: fc(cstride)?,
                meta: fc(2)?,
                rl: fc(c.n_expert)?,
                ids: fc(k)?,
                wts: fc(k)?,
                off: arena.alloc(4 * (2 * c.n_expert + 3))?,
                alist: fc(k)?,
                tiles: arena.alloc(4 * (k * pt / 32 + c.n_expert + 2))?,
                eg: fc(k * ff)?,
                eu: fc(k * ff)?,
                eh: fc(k * ff)?,
                ed: fc(k * d)?,
                shg: fc(fs)?,
                shu: fc(fs)?,
                shh: fc(fs)?,
                shy: fc(d)?,
                sg: fc(1)?,
                pk: fc(hd)?,
                pv: fc(d)?,
                pq: fc(hd)?,
                pg: fc(hc)?,
                pgated: fc(hd)?,
                pn: fc(hd)?,
            }
        };
        let lora_on_d = arena.up_f32(&[if m.lora.is_some() && m.lora_on { 1.0 } else { 0.0 }])?;
        let (mut lora_w, mut lora_ffn, mut lora_rank) = (vec![None; c.n_layer], vec![None; c.n_layer], 0);
        if let Some(lo) = &m.lora {
            lora_rank = lo.rank;
            for (&il, l) in &lo.layers {
                if let Some((a, bm)) = &l.mix {
                    lora_w[il] = Some((arena.up_f32(a)?, arena.up_f32(bm)?));
                }
                if let Some((a_sh, a_ex, bm)) = &l.ffn {
                    lora_ffn[il] = Some((arena.up_f32(a_sh)?, arena.up_f32(a_ex)?, arena.up_f32(bm)?));
                }
            }
        }
        let own_bytes = arena.bytes.get();
        eprintln!(
            "qwen4 metal: {:.2} GiB of weights mapped without a copy, {:.2} GiB of own buffers (context {max_ctx}), {:.2} GiB recommended for the GPU",
            mapped_bytes as f64 / 1073741824.0,
            own_bytes as f64 / 1073741824.0,
            dev.info().working_set as f64 / 1073741824.0
        );
        Ok(Self {
            m,
            batch: RefCell::new(None),
            arena,
            _parts: parts,
            dev,
            layers,
            embd,
            head,
            output,
            b,
            cb,
            max_ctx,
            pos: 0,
            toks: Vec::new(),
            dense: std::env::var_os("INKWELL_QSA_DENSE").is_some(),
            tensor: dev.has_tensor() && std::env::var_os("INKWELL_Q4_TENSOR").is_some(),
            gemv_prefill: std::env::var_os("INKWELL_Q4_GEMV").is_some(),
            state,
            kv_rows,
            vram_bytes: mapped_bytes + own_bytes,
            host_bytes: 0,
            mapped_bytes,
            own_bytes,
            kernels: std::cell::Cell::new(0),
            rec: RefCell::new(None),
            no_icb: std::env::var_os("INKWELL_Q4_NO_ICB").is_some(),
            conc: std::cell::Cell::new(false),
            concurrent: std::env::var_os("INKWELL_Q4_SERIAL").is_none(),
            ffn_fused: std::env::var("INKWELL_Q4_FFN_FUSED").map_or(true, |v| v != "0"),
            router_gemm: std::env::var("INKWELL_Q4_ROUTER_GEMM").is_ok_and(|v| v == "1"),
            lora_w,
            lora_ffn,
            lora_rank,
            lora_on_d,
        })
    }

    /// What Metal reports as allocated by this process (the wrapped file mappings included).
    pub fn gpu_allocated(&self) -> usize {
        self.dev.info().allocated
    }

    /// Wait for the queued kernels.
    fn sync(&self) -> Result<()> {
        if let Some(b) = self.batch.borrow_mut().take() {
            b.wait()?;
        }
        Ok(())
    }

    /// Forget the conversation: clear the recurrent states, the conv histories and the PLE ring.
    pub fn reset(&mut self) -> Result<()> {
        self.sync()?;
        for &(p, n) in &self.state {
            self.arena.zero(p, n);
        }
        self.pos = 0;
        self.toks.clear();
        Ok(())
    }

    fn launch(&self, name: &str, grid: (u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let mut cur = self.batch.borrow_mut();
        if cur.is_none() {
            *cur = Some(self.dev.batch()?);
        }
        self.kernels.set(self.kernels.get() + 1);
        let after = !(self.conc.replace(false) && self.concurrent);
        self.dev.launch_after(cur.as_ref().unwrap(), name, (grid.0, grid.1, 1), block, smem, args, after).with_context(|| format!("kernel {name}"))
    }

    /// The next kernel neither reads what the kernels since the last barrier write nor writes what they read or
    /// write: it may run alongside them (no barrier before it)
    fn alongside(&self) {
        self.conc.set(true);
    }

    /// `launch` of an element-wise kernel over n threads
    fn launch_n(&self, name: &str, n: usize, args: &[A]) -> Result<()> {
        self.launch(name, (n.div_ceil(256) as u32, 1), 256, 0, args)
    }

    /// y[slot] = W[ids[slot]] . x[slot] for n_slots slots (ids = 0: a plain matrix), as the Inkling engine's GEMV:
    /// the input row in threadgroup memory, 2 rows per simdgroup, about 512 threadgroups. Rows too wide for the
    /// threadgroup memory (32 KB with the IQ grids) read the input from device memory (gemvd_).
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, w: &T, ids: u64, x: u64, x_stride: usize, y: u64, y_stride: usize, n_slots: usize) -> Result<()> {
        let stem = gemv_stem(w.ty)?;
        let wide = w.cols * 4 + 2048 + 512 > 32768;
        let (name, rpc, smem) = if wide {
            (format!("gemvd_{stem}"), 8, 0)
        } else {
            let (tg, step) = (512, 16);
            let rpc = ((w.rows * n_slots / tg) / step * step).clamp(step, 256);
            (format!("gemv_{stem}_r2"), rpc, (w.cols * 4) as u32)
        };
        self.launch(
            &name,
            (w.rows.div_ceil(rpc) as u32, n_slots as u32),
            256,
            smem,
            &[
                A::P(w.ptr),
                A::L(w.ms),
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
        )
    }

    fn mv(&self, w: &T, x: u64, y: u64) -> Result<()> {
        self.gemv(w, 0, x, 0, y, 0, 1)
    }

    /// h = silu(g . x) * (u . x) for n_slots slots in one kernel (q4_gemv2_*); false when the two matrices differ in
    /// type or shape, or the rows are too wide for the input in threadgroup memory (then nothing is launched)
    fn gemv2_swiglu(&self, g: &T, u: &T, ids: u64, x: u64, h: u64, n_slots: usize) -> Result<bool> {
        if !self.ffn_fused || g.ty != u.ty || g.rows != u.rows || g.cols != u.cols || g.row_bytes != u.row_bytes || g.cols * 4 + 2048 + 512 > 32768 {
            return Ok(false);
        }
        let name = format!("q4_gemv2_{}", gemv_stem(g.ty)?);
        let (tg, step) = (512, 16);
        let rpc = ((g.rows * n_slots / tg) / step * step).clamp(step, 256);
        self.launch(
            &name,
            (g.rows.div_ceil(rpc) as u32, n_slots as u32),
            256,
            (g.cols * 4) as u32,
            &[
                A::P(g.ptr),
                A::L(g.ms),
                A::P(u.ptr),
                A::L(u.ms),
                A::I(g.row_bytes as i32),
                A::P(ids),
                A::P(x),
                A::I(0),
                A::P(h),
                A::I(g.rows as i32),
                A::I(g.rows as i32),
                A::I(g.cols as i32),
                A::I(rpc as i32),
            ],
        )
        .map(|_| true)
    }

    fn gnorm(&self, x: u64, w: u64, y: u64, n: usize, count: usize) -> Result<()> {
        self.launch("q4_gnorm", (count as u32, 1), 256, 0, &[A::P(x), A::P(w), A::P(y), A::I(n as i32), A::F(self.m.cfg.eps)])
    }

    /// hc_mix of the reference: writes the block input to b.x; the inject weights (with `inject`) are b.lo[n_lo..]
    fn hc_mix(&self, h: &HcG, inject: bool) -> Result<usize> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let b = &self.b;
        self.gnorm(b.res, h.norm, b.xn, d, hc)?;
        self.mv(&h.down, b.xn, b.lo)?;
        let n = h.down.rows;
        let n_lo = if inject { n - hc } else { n };
        if h.up.cols != n_lo {
            bail!("hc up: {} columns, {n_lo} low-rank values", h.up.cols);
        }
        self.launch("q4_hc_lo", (1, 1), 256, 0, &[A::P(b.lo), A::I(n_lo as i32), A::I(n as i32), A::F(1.0 / hc as f32)])?;
        self.mv(&h.up, b.lo, b.gate)?;
        self.launch_n("q4_hc_mixed", d, &[A::P(b.xn), A::P(b.gate), A::P(b.x), A::I(d as i32), A::I(hc as i32)])?;
        Ok(n_lo)
    }

    fn hc_combine(&self, n_lo: usize) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        self.launch_n("q4_hc_combine", c.n_embd, &[A::P(b.res), A::P(b.y), A::P(b.lo + 4 * n_lo as u64), A::I(c.n_embd as i32), A::I(c.hc as i32)])
    }

    fn ple(&self, p: &PleG) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let hd = d * hc;
        let b = &self.b;
        self.mv(&p.key, b.ple_emb, b.pk)?;
        self.alongside();
        self.mv(&p.value, b.ple_emb, b.pv)?;
        self.alongside();
        self.gnorm(b.res, p.norm_query, b.pq, d, hc)?;
        self.gnorm(b.pk, p.norm_key, b.pk, d, hc)?;
        self.launch("q4_ple_gate", (hc as u32, 1), 256, 0, &[A::P(b.pk), A::P(b.pq), A::P(b.pg), A::I(d as i32)])?;
        self.launch_n("q4_ple_gated", d, &[A::P(b.pv), A::P(b.pg), A::P(b.pgated), A::I(d as i32), A::I(hc as i32)])?;
        self.gnorm(b.pgated, p.norm_conv, b.pn, d, hc)?;
        let hist = (c.ple_kernel - 1) * c.ple_ngram;
        self.launch_n(
            "q4_ple_conv",
            hd,
            &[
                A::P(b.res),
                A::P(b.pgated),
                A::P(b.pn),
                A::P(p.conv),
                A::P(p.ring),
                A::P(b.par),
                A::I(hd as i32),
                A::I(c.ple_kernel as i32),
                A::I(c.ple_ngram as i32),
                A::I(hist as i32),
            ],
        )
    }

    /// Turn the LoRA on or off (no effect without one).
    pub fn set_lora(&self, on: bool) -> Result<()> {
        self.sync()?;
        self.arena.write(self.lora_on_d, &[if on { 1.0f32 } else { 0.0 }]);
        Ok(())
    }

    /// y += B (A x) of layer il's adapter on the attention output (x: its n_in inputs, y: the n_embd outputs)
    fn lora(&self, il: usize, x: u64, n_in: usize) -> Result<()> {
        let Some((a, bm)) = self.lora_w.get(il).copied().flatten() else { return Ok(()) };
        self.launch(
            "lora_add",
            (1, 1),
            256,
            0,
            &[A::P(x), A::P(a), A::P(bm), A::P(self.b.y), A::P(self.lora_on_d), A::I(n_in as i32), A::I(self.lora_rank as i32), A::I(self.m.cfg.n_embd as i32)],
        )
    }

    /// The mixer of layer il: reads b.x, writes b.y.
    fn mixer(&self, il: usize, mx: &Mx) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        match mx {
            Mx::Lin { qkvz, ba, a, dt_bias, conv, norm, out, s, hist } => {
                let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
                self.mv(qkvz, b.x, b.qkvz)?;
                self.alongside();
                self.mv(ba, b.x, b.ba)?;
                self.launch_n("q4_gdn_conv", channels, &[A::P(b.qkvz), A::P(*conv), A::P(*hist), A::P(b.mixed), A::I(channels as i32), A::I(c.n_conv as i32)])?;
                self.launch(
                    "q4_gdn_step",
                    (c.v_heads as u32, 1),
                    c.d_state as u32,
                    0,
                    &[
                        A::P(b.mixed),
                        A::P(b.ba),
                        A::P(b.qkvz + 4 * channels as u64),
                        A::P(*a),
                        A::P(*dt_bias),
                        A::P(*norm),
                        A::P(*s),
                        A::P(b.o),
                        A::I(c.k_heads as i32),
                        A::I(c.v_heads as i32),
                        A::F(c.eps),
                    ],
                )?;
                self.mv(out, b.o, b.y)?;
                self.lora(il, b.o, out.cols)
            }
            Mx::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm, kc, vc, kraw, pooled, kq } => {
                let (bs, id) = (c.qsa_block, c.idx_dim);
                self.mv(q, b.x, b.qg)?;
                self.alongside();
                self.mv(k, b.x, b.kk)?;
                self.alongside();
                self.mv(v, b.x, b.vv)?;
                self.alongside();
                self.mv(ik, b.x, b.kr)?;
                if !self.dense {
                    self.alongside();
                    self.mv(iq, b.x, b.qv)?;
                }
                self.launch(
                    "q4_qk_post",
                    ((c.n_head + c.n_head_kv) as u32, 1),
                    256,
                    0,
                    &[
                        A::P(b.qg),
                        A::P(b.kk),
                        A::P(b.vv),
                        A::P(*q_norm),
                        A::P(*k_norm),
                        A::P(b.q),
                        A::P(b.ag),
                        A::P(*kc),
                        A::P(*vc),
                        A::P(b.par),
                        A::I(c.n_head as i32),
                        A::I(c.n_head_kv as i32),
                        A::I(c.n_rot as i32),
                        A::F(c.rope_base),
                        A::F(c.eps),
                        A::P(b.kr),
                        A::P(*kraw),
                        A::I(id as i32),
                        A::P(*kq),
                    ],
                )?;
                self.launch(
                    "q4_qsa_pool",
                    (1, 1),
                    128,
                    0,
                    &[A::P(*kraw), A::P(*ik_norm), A::P(*pooled), A::P(b.par), A::I(bs as i32), A::I(id as i32), A::I(c.n_rot as i32), A::F(c.rope_base), A::F(c.eps)],
                )?;
                // the selection on the GPU (q4_qsa_score, q4_qsa_select): nothing while every block is kept
                let keep_blocks = c.qsa_budget / bs;
                let dense = self.dense as i32;
                self.launch(
                    "q4_qsa_score",
                    (64, 1),
                    256,
                    0,
                    &[
                        A::P(b.qv),
                        A::P(*iq_norm),
                        A::P(*pooled),
                        A::P(b.score),
                        A::P(b.par),
                        A::I(keep_blocks as i32),
                        A::I(bs as i32),
                        A::I(dense),
                        A::I(c.idx_heads as i32),
                        A::I(id as i32),
                        A::I(c.n_rot as i32),
                        A::F(c.rope_base),
                        A::F(c.eps),
                    ],
                )?;
                self.launch("q4_qsa_select", (1, 1), 1024, 0, &[A::P(b.score), A::P(b.par), A::I(keep_blocks as i32), A::I(bs as i32), A::I(dense), A::P(b.cells), A::P(b.meta)])?;
                self.launch(
                    "q4_attn",
                    (c.n_head as u32, 1),
                    256,
                    0,
                    &[
                        A::P(b.q),
                        A::P(b.ag),
                        A::P(*kc),
                        A::P(*vc),
                        A::P(b.cells),
                        A::P(b.meta),
                        A::P(b.ao),
                        A::I(c.n_head as i32),
                        A::I(c.n_head_kv as i32),
                        A::F(1.0 / (c.head_dim as f32).sqrt()),
                        A::P(*kq),
                    ],
                )?;
                self.mv(o, b.ao, b.y)?;
                self.lora(il, b.ao, o.cols)
            }
        }
    }

    fn moe(&self, il: usize, l: &LG) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        let (d, k) = (c.n_embd, c.n_expert_used);
        let ff = l.gate_exps.rows;
        // the router and the shared expert read only x: alongside one another
        let fs = l.gate_shexp.rows;
        self.mv(&l.router, b.x, b.rl)?;
        self.alongside();
        self.mv(&l.shexp_gate, b.x, b.sg)?;
        self.alongside();
        if !self.gemv2_swiglu(&l.gate_shexp, &l.up_shexp, 0, b.x, b.shh, 1)? {
            self.mv(&l.gate_shexp, b.x, b.shg)?;
            self.alongside();
            self.mv(&l.up_shexp, b.x, b.shu)?;
            self.launch_n("q4_swiglu", fs, &[A::P(b.shg), A::P(b.shu), A::P(b.shh), A::I(fs as i32)])?;
        }
        self.launch("q4_topk", (1, 1), c.n_expert as u32, 0, &[A::P(b.rl), A::I(c.n_expert as i32), A::I(k as i32), A::P(b.ids), A::P(b.wts)])?;
        if !self.gemv2_swiglu(&l.gate_exps, &l.up_exps, b.ids, b.x, b.eh, k)? {
            self.gemv(&l.gate_exps, b.ids, b.x, 0, b.eg, ff, k)?;
            self.alongside();
            self.gemv(&l.up_exps, b.ids, b.x, 0, b.eu, ff, k)?;
            self.launch_n("q4_swiglu", k * ff, &[A::P(b.eg), A::P(b.eu), A::P(b.eh), A::I((k * ff) as i32)])?;
        }
        self.gemv(&l.down_exps, b.ids, b.eh, ff, b.ed, d, k)?;
        self.alongside();
        self.mv(&l.down_shexp, b.shh, b.shy)?;
        self.launch_n("q4_moe_out", d, &[A::P(b.ed), A::P(b.wts), A::P(b.shy), A::P(b.sg), A::P(b.y), A::I(d as i32), A::I(k as i32)])?;
        if let Some((a_sh, a_ex, bm)) = self.lora_ffn[il] {
            self.launch(
                "q4_lora_moe",
                (1, 1),
                256,
                0,
                &[
                    A::P(b.eh),
                    A::P(b.ids),
                    A::P(b.wts),
                    A::P(a_ex),
                    A::P(b.shh),
                    A::P(b.sg),
                    A::P(a_sh),
                    A::P(bm),
                    A::P(b.y),
                    A::P(self.lora_on_d),
                    A::I(k as i32),
                    A::I(ff as i32),
                    A::I(self.lora_rank as i32),
                    A::I(d as i32),
                ],
            )?;
        }
        Ok(())
    }

    /// The kernels of one token, on the parameters in Bufs::par (recorded once, see `rec`).
    fn record(&self) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        self.launch(
            "q4_embed",
            (1, 1),
            256,
            0,
            &[A::P(self.embd.ptr), A::I(self.embd.row_bytes as i32), A::I(type_code(self.embd.ty)?), A::P(b.par), A::P(b.res), A::I(c.n_embd as i32), A::I(c.hc as i32)],
        )?;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.ple(p)?;
            }
            let n_lo = self.hc_mix(&l.hca, true)?;
            self.mixer(il, &l.mx)?;
            self.hc_combine(n_lo)?;
            let n_lo = self.hc_mix(&l.hcf, true)?;
            self.moe(il, l)?;
            self.hc_combine(n_lo)?;
        }
        self.hc_mix(&self.head, false)?;
        self.mv(&self.output, b.x, b.logits)
    }

    /// One token in, the logits of the next one out (as Model::forward).
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let c = &self.m.cfg;
        if self.pos >= self.max_ctx {
            bail!("context full ({} tokens)", self.max_ctx);
        }
        if token as usize >= c.n_vocab {
            bail!("token {token} out of the vocabulary");
        }
        self.sync()?;
        let b = &self.b;
        self.arena.write(b.par, &[self.pos as i32, token as i32]);
        if self.layers.iter().any(|l| l.ple.is_some()) {
            // the PLE n-gram rows, gathered on the CPU from the memory-mapped table
            let e = self.m.ple_emb(&self.toks, token);
            self.arena.write(b.ple_emb, &e);
        }
        if self.no_icb {
            self.kernels.set(0);
            self.record()?;
        } else {
            if self.rec.borrow().is_none() {
                self.kernels.set(0);
                self.dev.rec_start(4096)?;
                let r = self.record();
                let rec = self.dev.rec_finish();
                r?;
                *self.rec.borrow_mut() = rec;
            }
            let mut cur = self.batch.borrow_mut();
            if cur.is_none() {
                *cur = Some(self.dev.batch()?);
            }
            self.dev.replay(cur.as_ref().unwrap(), self.rec.borrow().as_ref().context("recording")?);
        }
        self.sync()?;
        let logits = self.arena.read(b.logits, c.n_vocab);
        self.toks.push(token);
        self.pos += 1;
        Ok(logits)
    }
}

/// Prompt reading in chunks (Engine::prefill of qwen4_gpu.rs): every matrix product of a chunk is a tiled GEMM
/// (kernels.metal gemm_impl, gemm_iq3_s of kernels_qwen4.metal), the experts grouped by expert (moe_sort); the other
/// steps are the `_b` kernels of kernels_qwen4.metal. No staging: on unified memory every expert is where the GPU
/// reads it.
impl Engine<'_> {
    fn launch2(&self, name: &str, grid: (u32, u32), block: u32, args: &[A]) -> Result<()> {
        self.launch(name, grid, block, 0, args)
    }

    /// Y[a][r] = W[r] . X[a / x_div] for a < n (dense), or grouped by expert (the assignments sorted by moe_sort)
    fn gemm(&self, w: &T, x: u64, x_div: usize, y: u64, n: usize, grouped: bool) -> Result<()> {
        if w.cols % 32 != 0 {
            bail!("gemm: {} columns, not a multiple of 32", w.cols);
        }
        if self.gemv_prefill {
            // INKWELL_Q4_GEMV=1: one GEMV per row of activations, the arithmetic of the one-token path (checks)
            let cb = &self.cb;
            if !grouped {
                return self.gemv(w, 0, x, w.cols, y, w.rows, n);
            }
            let mut xs = x;
            if x_div > 1 {
                // the experts' input row of every assignment: ed is free until the down projection writes it
                self.launch("rows_repeat", (w.cols.div_ceil(256) as u32, n as u32), 256, 0, &[A::P(x), A::P(cb.ed), A::I(w.cols as i32), A::I(x_div as i32), A::I(n as i32)])?;
                xs = cb.ed;
            }
            return self.gemv(w, cb.ids, xs, w.cols, y, w.rows, n);
        }
        let mut name = format!("gemm_{}", gemv_stem(w.ty)?);
        if self.tensor && w.ty != GgmlType::IQ3_S {
            name = name.replacen("gemm_", "gemmt_", 1);
        }
        let cb = &self.cb;
        let (alist, off, tiles, gy) = if grouped { (cb.alist, cb.off, cb.tiles, n / 32 + self.m.cfg.n_expert.min(n)) } else { (0, 0, 0, n.div_ceil(32)) };
        self.launch(
            &name,
            (w.rows.div_ceil(64) as u32, gy as u32),
            128,
            0,
            &[
                A::P(w.ptr),
                A::L(if grouped { w.ms } else { 0 }),
                A::I(w.row_bytes as i32),
                A::I(w.rows as i32),
                A::I(w.cols as i32),
                A::P(x),
                A::I(x_div as i32),
                A::P(y),
                A::I(n as i32),
                A::P(alist),
                A::P(off),
                A::P(tiles),
            ],
        )
    }

    fn gnorm_b(&self, x: u64, w: u64, y: u64, n: usize, blocks: usize, wblocks: usize) -> Result<()> {
        self.launch2("q4_gnorm_b", (blocks as u32, 1), 256, &[A::P(x), A::P(w), A::P(y), A::I(n as i32), A::F(self.m.cfg.eps), A::I(wblocks as i32)])
    }

    /// hc_mix over the chunk: cb.res -> cb.x; returns n_lo
    fn hc_mix_b(&self, h: &HcG, inject: bool, t: usize) -> Result<usize> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let b = &self.cb;
        self.gnorm_b(b.res, h.norm, b.xn, d, t * hc, hc)?;
        let n = h.down.rows;
        self.gemm(&h.down, b.xn, 1, b.lo, t, false)?;
        let n_lo = if inject { n - hc } else { n };
        if h.up.cols != n_lo {
            bail!("hc up: {} columns, {n_lo} low-rank values", h.up.cols);
        }
        self.launch2("q4_hc_lo_b", (t as u32, 1), 256, &[A::P(b.lo), A::P(b.lo2), A::I(n_lo as i32), A::I(n as i32), A::F(1.0 / hc as f32)])?;
        self.gemm(&h.up, b.lo2, 1, b.gate, t, false)?;
        self.launch2("q4_hc_mixed_b", (d.div_ceil(256) as u32, t as u32), 256, &[A::P(b.xn), A::P(b.gate), A::P(b.x), A::I(d as i32), A::I(hc as i32)])?;
        Ok(n_lo)
    }

    fn hc_combine_b(&self, h: &HcG, n_lo: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.cb;
        self.launch2(
            "q4_hc_combine_b",
            (c.n_embd.div_ceil(256) as u32, t as u32),
            256,
            &[A::P(b.res), A::P(b.y), A::P(b.lo), A::I(h.down.rows as i32), A::I(n_lo as i32), A::I(c.n_embd as i32), A::I(c.hc as i32)],
        )
    }

    fn lora_b(&self, il: usize, x: u64, n_in: usize, t: usize) -> Result<()> {
        let Some((a, bm)) = self.lora_w.get(il).copied().flatten() else { return Ok(()) };
        let d = self.m.cfg.n_embd;
        self.launch2(
            "q4_lora_b",
            (d.div_ceil(256) as u32, t as u32),
            256,
            &[A::P(x), A::I(n_in as i32), A::P(a), A::P(bm), A::I(self.lora_rank as i32), A::I(d as i32), A::P(self.cb.y), A::P(self.lora_on_d)],
        )
    }

    fn ple_b(&self, p: &PleG, p0: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let hd = d * hc;
        let b = &self.cb;
        self.gemm(&p.key, b.ple, 1, b.pk, t, false)?;
        self.gnorm_b(b.pk, p.norm_key, b.pk, d, t * hc, hc)?;
        self.gemm(&p.value, b.ple, 1, b.pv, t, false)?;
        self.gnorm_b(b.res, p.norm_query, b.pq, d, t * hc, hc)?;
        self.launch2("q4_ple_gate_b", (hc as u32, t as u32), 256, &[A::P(b.pk), A::P(b.pq), A::P(b.pg), A::I(d as i32), A::I(hc as i32)])?;
        self.launch2("q4_ple_gated_b", (d.div_ceil(256) as u32, t as u32), 256, &[A::P(b.pv), A::P(b.pg), A::P(b.pgated), A::I(d as i32), A::I(hc as i32)])?;
        self.gnorm_b(b.pgated, p.norm_conv, b.pn, d, t * hc, hc)?;
        let hist = (c.ple_kernel - 1) * c.ple_ngram;
        self.launch2(
            "q4_ple_conv_b",
            (hd.div_ceil(256) as u32, 1),
            256,
            &[
                A::P(b.res),
                A::P(b.pgated),
                A::P(b.pn),
                A::P(p.conv),
                A::P(p.ring),
                A::I(p0 as i32),
                A::I(hd as i32),
                A::I(c.ple_kernel as i32),
                A::I(c.ple_ngram as i32),
                A::I(hist as i32),
                A::I(t as i32),
            ],
        )
    }

    fn mixer_b(&self, il: usize, mx: &Mx, p0: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.cb;
        match mx {
            Mx::Lin { qkvz, ba, a, dt_bias, conv, norm, out, s, hist } => {
                let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
                self.gemm(qkvz, b.x, 1, b.qkvz, t, false)?;
                self.gemm(ba, b.x, 1, b.ba, t, false)?;
                self.launch2(
                    "q4_gdn_conv_b",
                    (channels.div_ceil(256) as u32, 1),
                    256,
                    &[A::P(b.qkvz), A::I(qkvz.rows as i32), A::P(*conv), A::P(*hist), A::P(b.mixed), A::I(channels as i32), A::I(c.n_conv as i32), A::I(t as i32)],
                )?;
                self.launch2(
                    "q4_gdn_scan",
                    (c.v_heads as u32, 1),
                    c.d_state as u32,
                    &[
                        A::P(b.mixed),
                        A::I(channels as i32),
                        A::P(b.ba),
                        A::P(b.qkvz),
                        A::I(qkvz.rows as i32),
                        A::I(channels as i32),
                        A::P(*a),
                        A::P(*dt_bias),
                        A::P(*norm),
                        A::P(*s),
                        A::P(b.o),
                        A::I(c.k_heads as i32),
                        A::I(c.v_heads as i32),
                        A::F(c.eps),
                        A::I(t as i32),
                    ],
                )?;
                self.gemm(out, b.o, 1, b.y, t, false)?;
                self.lora_b(il, b.o, out.cols, t)
            }
            Mx::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm, kc, vc, kraw, pooled, kq } => {
                let (bs, id) = (c.qsa_block, c.idx_dim);
                self.gemm(q, b.x, 1, b.qg, t, false)?;
                self.gemm(k, b.x, 1, b.kk, t, false)?;
                self.gemm(v, b.x, 1, b.vv, t, false)?;
                self.gemm(ik, b.x, 1, b.kr, t, false)?;
                self.launch2(
                    "q4_qk_post_b",
                    ((c.n_head + c.n_head_kv) as u32, t as u32),
                    256,
                    &[
                        A::P(b.qg),
                        A::P(b.kk),
                        A::P(b.vv),
                        A::P(*q_norm),
                        A::P(*k_norm),
                        A::P(b.q),
                        A::P(b.ag),
                        A::P(*kc),
                        A::P(*vc),
                        A::I(p0 as i32),
                        A::I(c.n_head as i32),
                        A::I(c.n_head_kv as i32),
                        A::I(c.n_rot as i32),
                        A::F(c.rope_base),
                        A::F(c.eps),
                        A::P(b.kr),
                        A::P(*kraw),
                        A::I(id as i32),
                        A::P(*kq),
                    ],
                )?;
                self.launch2(
                    "q4_qsa_pool_b",
                    (t as u32, 1),
                    128,
                    &[A::P(*kraw), A::P(*ik_norm), A::P(*pooled), A::I(p0 as i32), A::I(bs as i32), A::I(id as i32), A::I(c.n_rot as i32), A::F(c.rope_base), A::F(c.eps)],
                )?;
                let keep = c.qsa_budget / bs;
                let nbmax = self.max_ctx / bs + 1;
                let last = p0 + t - 1;
                let selects = !self.dense && (last + 1) / bs > keep;
                if selects {
                    self.gemm(iq, b.x, 1, b.qv, t, false)?;
                    self.launch2(
                        "q4_qsa_score_b",
                        (16, t as u32),
                        256,
                        &[
                            A::P(b.qv),
                            A::P(*iq_norm),
                            A::P(*pooled),
                            A::P(b.score),
                            A::I(nbmax as i32),
                            A::I(p0 as i32),
                            A::I(keep as i32),
                            A::I(bs as i32),
                            A::I(c.idx_heads as i32),
                            A::I(id as i32),
                            A::I(c.n_rot as i32),
                            A::F(c.rope_base),
                            A::F(c.eps),
                        ],
                    )?;
                }
                let cstride = c.qsa_budget + bs;
                self.launch2(
                    "q4_qsa_select_b",
                    (t as u32, 1),
                    1024,
                    &[A::P(b.score), A::I(nbmax as i32), A::I(p0 as i32), A::I(keep as i32), A::I(bs as i32), A::I((!selects) as i32), A::P(b.cells), A::I(cstride as i32), A::P(b.meta)],
                )?;
                self.launch2(
                    "q4_attn_b",
                    (c.n_head as u32, t as u32),
                    256,
                    &[
                        A::P(b.q),
                        A::P(b.ag),
                        A::P(*kc),
                        A::P(*vc),
                        A::P(b.cells),
                        A::I(cstride as i32),
                        A::P(b.meta),
                        A::P(b.ao),
                        A::I(c.n_head as i32),
                        A::I(c.n_head_kv as i32),
                        A::F(1.0 / (c.head_dim as f32).sqrt()),
                        A::P(*kq),
                    ],
                )?;
                self.gemm(o, b.ao, 1, b.y, t, false)?;
                self.lora_b(il, b.ao, o.cols, t)
            }
        }
    }

    fn moe_b(&self, il: usize, l: &LG, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.cb;
        let (d, k) = (c.n_embd, c.n_expert_used);
        let ff = l.gate_exps.rows;
        if self.router_gemm {
            self.gemm(&l.router, b.x, 1, b.rl, t, false)?;
        } else {
            // the router logits by the GEMV of the one-token path, one row per token: the expert picks of a chunk
            // are then the ones token by token would make
            self.gemv(&l.router, 0, b.x, l.router.cols, b.rl, l.router.rows, t)?;
        }
        self.launch2("q4_topk_b", (t as u32, 1), c.n_expert as u32, &[A::P(b.rl), A::I(c.n_expert as i32), A::I(k as i32), A::P(b.ids), A::P(b.wts)])?;
        self.launch2("moe_sort", (1, 1), 1024, &[A::P(b.ids), A::I((t * k) as i32), A::I(c.n_expert as i32), A::P(b.off), A::P(b.alist), A::P(b.tiles)])?;
        self.gemm(&l.gate_exps, b.x, k, b.eg, t * k, true)?;
        self.gemm(&l.up_exps, b.x, k, b.eu, t * k, true)?;
        self.launch_n("q4_swiglu", t * k * ff, &[A::P(b.eg), A::P(b.eu), A::P(b.eh), A::I((t * k * ff) as i32)])?;
        self.gemm(&l.down_exps, b.eh, 1, b.ed, t * k, true)?;
        let fs = l.gate_shexp.rows;
        self.gemm(&l.gate_shexp, b.x, 1, b.shg, t, false)?;
        self.gemm(&l.up_shexp, b.x, 1, b.shu, t, false)?;
        self.launch_n("q4_swiglu", t * fs, &[A::P(b.shg), A::P(b.shu), A::P(b.shh), A::I((t * fs) as i32)])?;
        self.gemm(&l.down_shexp, b.shh, 1, b.shy, t, false)?;
        self.gemm(&l.shexp_gate, b.x, 1, b.sg, t, false)?;
        self.launch2("q4_moe_out_b", (d.div_ceil(256) as u32, t as u32), 256, &[A::P(b.ed), A::P(b.wts), A::P(b.shy), A::P(b.sg), A::P(b.y), A::I(d as i32), A::I(k as i32)])?;
        if let Some((a_sh, a_ex, bm)) = self.lora_ffn[il] {
            self.launch2(
                "q4_lora_moe_b",
                (d.div_ceil(256) as u32, t as u32),
                256,
                &[
                    A::P(b.eh),
                    A::P(b.ids),
                    A::P(b.wts),
                    A::I(k as i32),
                    A::P(a_ex),
                    A::P(b.shh),
                    A::P(b.sg),
                    A::P(a_sh),
                    A::I(ff as i32),
                    A::P(bm),
                    A::I(self.lora_rank as i32),
                    A::I(d as i32),
                    A::P(b.y),
                    A::P(self.lora_on_d),
                ],
            )?;
        }
        Ok(())
    }

    /// The PLE rows of a chunk's tokens (None without a PLE layer), its tokens added to the history
    fn ple_rows(&mut self, chunk: &[u32], has_ple: bool, secs: &mut f64) -> Option<Vec<f32>> {
        if !has_ple {
            self.toks.extend_from_slice(chunk);
            return None;
        }
        let t0 = std::time::Instant::now();
        let mut e = Vec::with_capacity(chunk.len() * 2048);
        for &tk in chunk {
            e.extend(self.m.ple_emb(&self.toks, tk));
            self.toks.push(tk);
        }
        *secs += t0.elapsed().as_secs_f64();
        Some(e)
    }

    /// Reads the tokens in chunks of up to Cb::t. Returns the logits of the last token, or (all = true) of every
    /// position.
    pub fn prefill(&mut self, toks: &[u32], all: bool) -> Result<Vec<Vec<f32>>> {
        let c = &self.m.cfg;
        if self.pos + toks.len() > self.max_ctx {
            bail!("context full ({} tokens)", self.max_ctx);
        }
        if let Some(&t) = toks.iter().find(|&&t| t as usize >= c.n_vocab) {
            bail!("token {t} out of the vocabulary");
        }
        let (d, hc) = (c.n_embd, c.hc);
        let mut out = Vec::new();
        let has_ple = self.layers.iter().any(|l| l.ple.is_some());
        let nch = toks.len().div_ceil(self.cb.t);
        // INKWELL_Q4_PROF=1: seconds of each kind of step, with a wait after each
        let mut prof = std::env::var_os("INKWELL_Q4_PROF").map(|_| (std::time::Instant::now(), [0f64; 7]));
        self.sync()?;
        self.kernels.set(0);
        let chunks: Vec<&[u32]> = toks.chunks(self.cb.t).collect();
        // the PLE rows of a chunk (CPU hash lookups in the 11.5 GB table) are computed while the GPU reads the
        // chunk before it
        let mut ple_secs = 0f64;
        let mut ple_next = self.ple_rows(chunks[0], has_ple, &mut ple_secs);
        for (ci, &chunk) in chunks.iter().enumerate() {
            let t = chunk.len();
            let p0 = self.pos;
            let ids: Vec<i32> = chunk.iter().map(|&x| x as i32).collect();
            if let Some(pr) = prof.as_mut() {
                let now = std::time::Instant::now();
                pr.1[6] += now.duration_since(pr.0).as_secs_f64();
                pr.0 = now;
            }
            self.arena.write(self.cb.toks, &ids);
            if let Some(e) = ple_next.take() {
                self.arena.write(self.cb.ple, &e);
            }
            let b = &self.cb;
            self.launch2(
                "q4_embed_b",
                (t as u32, 1),
                256,
                &[A::P(self.embd.ptr), A::I(self.embd.row_bytes as i32), A::I(type_code(self.embd.ty)?), A::P(b.toks), A::P(b.res), A::I(d as i32), A::I(hc as i32)],
            )?;
            let mut tick = |k: usize| -> Result<()> {
                if let Some(pr) = prof.as_mut() {
                    self.sync()?;
                    let now = std::time::Instant::now();
                    pr.1[k] += now.duration_since(pr.0).as_secs_f64();
                    pr.0 = now;
                }
                Ok(())
            };
            tick(0)?;
            for (il, l) in self.layers.iter().enumerate() {
                if let Some(p) = &l.ple {
                    self.ple_b(p, p0, t)?;
                }
                let n_lo = self.hc_mix_b(&l.hca, true, t)?;
                tick(1)?;
                self.mixer_b(il, &l.mx, p0, t)?;
                tick(if matches!(l.mx, Mx::Lin { .. }) { 2 } else { 3 })?;
                self.hc_combine_b(&l.hca, n_lo, t)?;
                let n_lo = self.hc_mix_b(&l.hcf, true, t)?;
                tick(1)?;
                self.moe_b(il, l, t)?;
                tick(4)?;
                self.hc_combine_b(&l.hcf, n_lo, t)?;
            }
            tick(1)?;
            self.hc_mix_b(&self.head, false, t)?;
            let rows: Vec<usize> = if all { (0..t).collect() } else if ci + 1 == nch { vec![t - 1] } else { vec![] };
            for r in rows {
                self.mv(&self.output, self.cb.x + (r * d * 4) as u64, self.b.logits)?;
                self.sync()?;
                out.push(self.arena.read(self.b.logits, c.n_vocab));
            }
            if let Some(&next) = chunks.get(ci + 1) {
                let pending = self.batch.borrow_mut().take().map(|b| self.dev.commit(b));
                ple_next = self.ple_rows(next, has_ple, &mut ple_secs);
                if let Some(p) = pending {
                    p.wait()?;
                }
            }
            self.sync()?;
            self.pos += t;
        }
        if let Some(pr) = prof.as_mut() {
            // the PLE rows run between the steps the profile times: out of the time of the output rows
            pr.1[5] = ple_secs;
            pr.1[6] -= ple_secs;
        }
        if let Some((_, p)) = prof {
            eprintln!(
                "prefill time: PLE rows (CPU) {:.3}s, embed {:.3}s, hc mix/combine {:.3}s, delta net {:.3}s, full attention {:.3}s, moe {:.3}s, output {:.3}s",
                p[5], p[0], p[1], p[2], p[3], p[4], p[6]
            );
        }
        Ok(out)
    }
}

/// The state at a position, in host memory: the recurrent part (delta-net states, convolution histories, PLE ring)
/// and, when taken with `kv`, the KV rows, indexer keys and pooled blocks before the position. Without the KV a
/// snapshot can be restored only while the engine still holds its tokens in those rows. The same type and file
/// format as Snap of qwen4_gpu.rs (the CUDA engine).
pub struct Snap {
    pub pos: usize,
    toks: Vec<u32>,
    data: Vec<u8>,
    kv: Vec<u8>,
}

const SNAP_MAGIC: &[u8; 8] = b"Q4SNAP01";

impl Snap {
    pub fn bytes(&self) -> usize {
        self.data.len() + self.kv.len()
    }

    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn has_kv(&self) -> bool {
        !self.kv.is_empty()
    }

    /// The snapshot as a file: magic, the signature (model, LoRA, KV layout), the tokens, the state.
    pub fn write_to(&self, w: &mut impl std::io::Write, sig: &str) -> Result<()> {
        if !self.has_kv() {
            bail!("a snapshot without its KV rows cannot be saved");
        }
        w.write_all(SNAP_MAGIC)?;
        for n in [sig.len(), self.pos, self.data.len(), self.kv.len()] {
            w.write_all(&(n as u64).to_le_bytes())?;
        }
        w.write_all(sig.as_bytes())?;
        w.write_all(&self.toks.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
        w.write_all(&self.data)?;
        w.write_all(&self.kv)?;
        Ok(())
    }

    /// The signature and the tokens of a snapshot file (without reading its state).
    pub fn read_head(r: &mut impl std::io::Read) -> Result<(String, Vec<u32>)> {
        let (sig, toks, _, _) = Self::head(r)?;
        Ok((sig, toks))
    }

    fn head(r: &mut impl std::io::Read) -> Result<(String, Vec<u32>, usize, usize)> {
        let mut m = [0u8; 8];
        r.read_exact(&mut m)?;
        if &m != SNAP_MAGIC {
            bail!("not a Qwen4 snapshot");
        }
        let mut n = [0usize; 4];
        for x in n.iter_mut() {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            *x = u64::from_le_bytes(b) as usize;
        }
        let mut sig = vec![0u8; n[0]];
        r.read_exact(&mut sig)?;
        let mut tb = vec![0u8; n[1] * 4];
        r.read_exact(&mut tb)?;
        let toks = tb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok((String::from_utf8_lossy(&sig).into_owned(), toks, n[2], n[3]))
    }

    /// Read a snapshot file written with the signature `sig`.
    pub fn read_from(r: &mut impl std::io::Read, sig: &str) -> Result<Snap> {
        let (s, toks, nd, nk) = Self::head(r)?;
        if s != sig {
            bail!("snapshot of another model, LoRA or KV layout");
        }
        let mut data = vec![0u8; nd];
        r.read_exact(&mut data)?;
        let mut kv = vec![0u8; nk];
        r.read_exact(&mut kv)?;
        Ok(Snap { pos: toks.len(), toks, data, kv })
    }
}

impl Engine<'_> {
    /// The tokens the engine has read, in order (the KV rows 0..pos hold them).
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// No expert cache on unified memory: every expert is where the GPU reads it.
    pub fn lru_stats(&self) -> Result<Option<[u64; 3]>> {
        Ok(None)
    }

    /// The regions of the KV rows before `pos`, in a fixed order: (address, bytes).
    fn kv_regions(&self, pos: usize) -> Vec<(u64, usize)> {
        let bs = self.m.cfg.qsa_block;
        let mut v = Vec::new();
        for r in &self.kv_rows {
            for &(a, b) in &r.by_pos {
                v.push((a, pos * b));
            }
            for &(a, b) in &r.ring {
                v.push((a, pos.min(r.r8) * b));
            }
            v.push((r.pooled.0, (pos / bs) * r.pooled.1));
        }
        v
    }

    /// Bytes of a snapshot with its KV at `pos`.
    pub fn snapshot_bytes(&self, pos: usize) -> usize {
        self.state.iter().map(|s| s.1).sum::<usize>() + self.kv_regions(pos).iter().map(|r| r.1).sum::<usize>()
    }

    /// Copy the state to host memory; `kv`: with the KV rows before the position.
    pub fn snapshot(&self, kv: bool) -> Result<Snap> {
        self.sync()?;
        let read = |regions: &[(u64, usize)]| -> Vec<u8> {
            let n: usize = regions.iter().map(|s| s.1).sum();
            let mut data = Vec::with_capacity(n);
            for &(p, b) in regions {
                if b > 0 {
                    data.extend_from_slice(unsafe { std::slice::from_raw_parts(self.arena.host(p), b) });
                }
            }
            data
        };
        let data = read(&self.state);
        let kv = if kv { read(&self.kv_regions(self.pos)) } else { Vec::new() };
        Ok(Snap { pos: self.pos, toks: self.toks.clone(), data, kv })
    }

    /// Go back to a snapshot. Without its KV the engine must still hold the snapshot's tokens in its rows.
    pub fn restore(&mut self, s: &Snap) -> Result<()> {
        let holds = self.toks.len() >= s.pos && self.toks[..s.pos] == s.toks[..];
        if s.toks.len() != s.pos || s.pos > self.max_ctx || (!holds && !s.has_kv()) {
            bail!("snapshot at {} does not match the engine", s.pos);
        }
        self.sync()?;
        let write = |regions: &[(u64, usize)], data: &[u8]| -> Result<()> {
            let n: usize = regions.iter().map(|s| s.1).sum();
            if n != data.len() {
                bail!("snapshot of another layout ({} bytes, {n} expected)", data.len());
            }
            let mut o = 0;
            for &(p, b) in regions {
                if b > 0 {
                    unsafe { std::ptr::copy_nonoverlapping(data[o..o + b].as_ptr(), self.arena.host(p), b) };
                }
                o += b;
            }
            Ok(())
        };
        write(&self.state, &s.data)?;
        if !holds {
            write(&self.kv_regions(s.pos), &s.kv)?;
        }
        self.pos = s.pos;
        self.toks = s.toks.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::dev::{A, Dev};

    /// The Qwen4 library compiles, and its IQ3_S GEMV (threadgroup grid and device-input variants) gives the values of
    /// the CPU dequantization (quant.rs, itself checked against llama.cpp) on the golden IQ3_S blocks.
    #[test]
    fn qwen4_metal_iq3s_gemv() {
        let Ok(dev) = Dev::new(&super::source(), false) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let g: serde_json::Value = serde_json::from_str(include_str!("../testdata/dequant_iq3s_golden.json")).unwrap();
        let hex = g["bytes"].as_str().unwrap();
        let src: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect();
        // 4 blocks: a matrix of 2 rows of 512 columns
        let (rows, cols) = (2usize, 512usize);
        let mut deq = vec![0f32; rows * cols];
        crate::quant::dequant(crate::gguf::GgmlType::IQ3_S, &src, &mut deq);
        let x: Vec<f32> = (0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let want: Vec<f32> = (0..rows).map(|r| deq[r * cols..(r + 1) * cols].iter().zip(&x).map(|(a, b)| a * b).sum()).collect();
        let (wb, wa) = dev.alloc(src.len()).unwrap();
        let (xb, xa) = dev.alloc(cols * 4).unwrap();
        let (yb, ya) = dev.alloc(rows * 4 * 2).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), objc2_metal::MTLBuffer::contents(&*wb).as_ptr() as *mut u8, src.len());
            std::ptr::copy_nonoverlapping(x.as_ptr(), objc2_metal::MTLBuffer::contents(&*xb).as_ptr() as *mut f32, cols);
        }
        let rb = src.len() / rows;
        for (name, smem, y) in [("gemv_iq3_s_r2", cols * 4, ya), ("gemvd_iq3_s", 0, ya + 8)] {
            let args = [A::P(wa), A::L(0), A::I(rb as i32), A::P(0), A::P(xa), A::I(0), A::P(y), A::I(0), A::I(rows as i32), A::I(cols as i32), A::I(16)];
            dev.run(name, (1, 1, 1), 256, smem as u32, &args).unwrap();
        }
        let got = unsafe { std::slice::from_raw_parts(objc2_metal::MTLBuffer::contents(&*yb).as_ptr() as *const f32, 4) }.to_vec();
        for r in 0..rows {
            for (k, v) in [got[r], got[2 + r]].iter().enumerate() {
                assert!((v - want[r]).abs() <= 1e-4 * want[r].abs().max(1.0), "row {r} kernel {k}: {v} on the GPU, {} on the CPU", want[r]);
            }
        }
    }
}
