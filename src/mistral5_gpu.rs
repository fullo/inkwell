//! CUDA decode path of Mistral 5 Nano (GGUF arch `nemochonk`), one token per forward, checked against the CPU
//! reference in mistral5.rs (its parent module, whose weights it reads).
//!
//! First version, written for correctness: every step is one kernel of kernels_mistral5.cu or one GEMV of kernels.cu,
//! launched one after the other on one stream. Weights stay in their GGUF block layout (MXFP4 experts, Q8_0, BF16,
//! F32). Everything but the routed experts and the token embedding goes to VRAM; the embedding row of each token is
//! dequantized by the host from the memory-mapped file. The routed experts (44.6 GiB) do not fit in VRAM nor in
//! pinned RAM next to the system: as many as fit get a VRAM slot, the others stay in the memory-mapped file. After
//! the router of each MoE layer the host reads the picks and copies the missing experts into staging slots, then
//! gives the expert GEMVs a table of the ten addresses.

use super::{Ffn, Hc, Mixer, Model};
use crate::gguf::GgmlType;
use crate::model::W;
use anyhow::{Context, Result, bail};
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaStream, LaunchConfig, PushKernelArg, result, sys};
use std::collections::HashMap;
use std::sync::Arc;

const KERNELS: &str = include_str!("kernels.cu");
const KERNELS_N5: &str = include_str!("kernels_mistral5.cu");
const KERNELS5: &str = include_str!("kernels5.cu");

/// The NVRTC source of this path: the shared lookup tables, the dequantizers and GEMVs of Inkling, the tiled GEMMs of
/// the chunked prompt (kernels5.cu), the Nano kernels.
pub fn source() -> String {
    let i = KERNELS5.find("#define GBM 128").expect("kernels5.cu marker");
    let j = i + KERNELS5[i..].find("// causal short convolution over a chunk").expect("kernels5.cu marker");
    format!("{}\n{}\n{}\n{}", crate::gpu::tables_cuda(), KERNELS.trim_start_matches('\u{feff}'), &KERNELS5[i..j], KERNELS_N5)
}

/// Compiles the kernels (no GPU needed: NVRTC only).
pub fn compile() -> Result<cudarc::nvrtc::Ptx> {
    cudarc::nvrtc::compile_ptx_with_opts(source(), cudarc::nvrtc::CompileOptions { arch: Some("compute_120"), ..Default::default() })
        .map_err(|e| anyhow::anyhow!("NVRTC: {e:?}"))
}

const FUNCS: &[&str] = &[
    "gemv_f32", "gemv_bf16", "gemv_q8_0", "gemv_mxfp4", "n5_embed", "n5_read", "n5_write", "n5_conv", "n5_dp_step", "n5_lnorm",
    "n5_kv_store", "n5_idx_score", "n5_idx_select", "n5_attn", "n5_relu_sqr_k", "n5_add", "n5_topk", "n5_moe_comb",
    "gemm_f32", "gemm_bf16", "gemm_q8_0", "n5_gemm_mxfp4", "n5_lnorm_b", "n5_idx_score_b", "n5_idx_select_b", "n5_embed_b",
    "n5_read_b", "n5_write_b", "n5_conv_b", "n5_dp_b", "n5_kv_store_b", "n5_meta_dense_b", "n5_attn_b", "n5_add_b",
    "n5_relu_sqr_b", "n5_topk_b", "n5_moe_comb_b", "n5_lora", "n5_lora_b",
];

fn check_type(t: GgmlType) -> Result<()> {
    match t {
        GgmlType::F32 | GgmlType::BF16 | GgmlType::Q8_0 | GgmlType::MXFP4 => Ok(()),
        t => bail!("Mistral 5 GPU path: no kernel for weight type {t:?}"),
    }
}

/// A weight on the device: `ptr` (VRAM; for ms = -1 a table of one address per matrix), bytes between the matrices
/// of an expert tensor in `ms` (0 for a plain matrix).
#[derive(Clone, Copy)]
struct T {
    ptr: u64,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    ms: i64,
}

#[derive(Clone, Copy)]
enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

/// Device and pinned host allocations, freed on drop.
/// The quantized KV of one attention layer (kernels_mistral5.cu N5KV, one KV head of hd): the 8-bit ring of r8
/// positions and/or the 4-bit store of c4. Returns the device struct and its parts: [q8 K, q8 V, s8 K, s8 V, q4 K,
/// q4 V, s4 K, s4 V, tag].
fn kv_quant(mem: &mut Mem, r8: usize, c4: usize, hd: usize) -> Result<(u64, [u64; 9])> {
    let g = hd / 32;
    let mut d = [0u64; 9];
    for isv in 0..2 {
        if r8 > 0 {
            d[isv] = mem.dev(r8 * hd)?;
            d[2 + isv] = mem.dev(r8 * g * 2)?;
        }
        if c4 > 0 {
            d[4 + isv] = mem.dev(c4 * hd / 2)?;
            d[6 + isv] = mem.dev(c4 * g * 2)?;
        }
    }
    if r8 > 0 {
        // no ring row holds a position yet
        d[8] = mem.dev(r8 * 4)?;
        unsafe { result::memset_d8_sync(d[8], 0xff, r8 * 4) }?;
    }
    let mut bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
    for v in [r8 as i32, c4 as i32, 1, 0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((mem.up(&bytes)?, d))
}

struct Mem {
    list: Vec<(u64, bool)>,
    vram: usize,
    host: usize,
}

impl Mem {
    fn dev(&mut self, bytes: usize) -> Result<u64> {
        let n = bytes.max(16);
        let p = unsafe { result::malloc_sync(n) }?;
        self.list.push((p, false));
        unsafe { result::memset_d8_sync(p, 0, n) }?;
        self.vram += n;
        Ok(p)
    }
    fn up(&mut self, data: &[u8]) -> Result<u64> {
        let p = self.dev(data.len())?;
        unsafe { result::memcpy_htod_sync(p, data) }?;
        Ok(p)
    }
    fn up_f32(&mut self, v: &[f32]) -> Result<u64> {
        let p = self.dev(v.len() * 4)?;
        unsafe { result::memcpy_htod_sync(p, v) }?;
        Ok(p)
    }
    /// pinned host memory (not mapped), for the asynchronous copies
    fn pinned(&mut self, bytes: usize) -> Result<*mut u8> {
        let h = unsafe { result::malloc_host(bytes.max(16), 0) }? as *mut u8;
        self.list.push((h as u64, true));
        unsafe { std::ptr::write_bytes(h, 0, bytes.max(16)) };
        Ok(h)
    }
    fn w(&mut self, w: &W) -> Result<T> {
        check_type(w.ty)?;
        Ok(T { ptr: self.up(w.data)?, ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, ms: 0 })
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        for &(p, host) in &self.list {
            unsafe {
                if host {
                    let _ = sys::cuMemFreeHost(p as *mut std::ffi::c_void);
                } else {
                    let _ = sys::cuMemFree_v2(p);
                }
            }
        }
    }
}

/// One hyper-connection of a block on the device: read weights, rms norm weight, write weights, 3x3 mix (f32)
#[derive(Clone, Copy)]
struct HcG {
    read: u64,
    norm: u64,
    write: u64,
    mix: u64,
}

enum Mx {
    /// proj: q, k, v, beta, alpha and gate as one matrix (the same rows in that order), when their types match
    Dp { q: T, k: T, v: T, gate: T, out: T, conv: u64, alpha: T, beta: T, a: u64, dt_bias: u64, norm: u64, s: u64, hist: u64, proj: Option<T> },
    /// proj: q, k, v and the indexer key as one matrix, when their types match
    /// kc, vc: the f16 KV (empty with a quantized KV); kq: the quantized KV (kernels_mistral5.cu N5KV), 0 for f16
    Attn { q: T, k: T, v: T, o: T, iqn: (u64, u64), ikn: (u64, u64), iq: T, ik: T, iproj: T, kc: u64, vc: u64, kq: u64, kidx: u64, slot: usize, proj: Option<T> },
}

enum FfnG {
    None,
    Dense { up: T, down: T },
    Moe { moe_read: u64, pre_norm: u64, router: T, bias: u64, ld: T, lu: T, rnorm: u64, up: T, down: T, up_sh: T, down_sh: T, moe: usize },
}

struct LG {
    hca: HcG,
    mx: Mx,
    hcf: Option<HcG>,
    ffn: FfnG,
    /// the LoRA of the block (mistral5_lora.rs): A, B and the input width of the mixer output, the latent up and
    /// the shared expert's down projection
    lora: [Option<(u64, u64, usize)>; 3],
}

/// Work buffers (device addresses), sized for the largest use.
struct Bufs {
    res: u64,
    x: u64,
    routed: u64,
    y: u64,
    qkv: u64,
    mixed: u64,
    beta: u64,
    alpha: u64,
    gate: u64,
    o: u64,
    q: u64,
    kk: u64,
    vv: u64,
    kr: u64,
    ao: u64,
    lnx: u64,
    iqv: u64,
    iw: u64,
    score: u64,
    sc: u64,
    rl: u64,
    ids: u64,
    wts: u64,
    ident: u64,
    lat: u64,
    eu: u64,
    ed: u64,
    lat2: u64,
    shu: u64,
    shy: u64,
    ffu: u64,
    logits: u64,
    /// the step's parameters [pos, token, -, -] then the f32 embedding row
    par: u64,
    /// per attention layer: [cells used, sparse] then the cells
    meta: Vec<u64>,
}

/// The routed experts: VRAM slots for some, the memory-mapped file for the others. Expert g = moe * n_expert + e.
struct Experts {
    k: usize,
    ne: usize,
    up_bytes: usize,
    down_bytes: usize,
    /// per MoE layer: the up and down tensors in the file
    src: Vec<(&'static [u8], &'static [u8])>,
    /// the VRAM slots: address, expert held (-1: none), last use (the tick of the MoE call)
    slot_addr: Vec<u64>,
    owner: Vec<i64>,
    age: Vec<u64>,
    /// per expert: its slot, or -1
    loc: Vec<i32>,
    tick: u64,
    /// the cache: a missing expert takes the slot used longest ago (INKWELL_N5_NO_LRU=1: the slots keep their
    /// first experts and a missing expert goes to the staging slots)
    lru: bool,
    /// VRAM for k experts [up | down], for the misses when the cache is off
    stage: u64,
    /// pinned host memory for k experts, where the host threads copy the misses before the DMA (0: the misses are
    /// copied by the driver straight from the mapped file; INKWELL_N5_PIN_STAGE=0)
    pin_stage: u64,
    /// device tables [moe][up k | down k] of addresses, and their pinned host copies
    tab: u64,
    tab_h: *mut u64,
    /// pinned host copy of the picks
    ids_h: *mut i32,
    /// picks per expert since the load (INKWELL_N5_COUNT writes them as a profile)
    count: Vec<u32>,
    /// INKWELL_N5_TRACE=FILE: one line per MoE call, "pos moe e0 .. e(k-1)"
    trace: Option<std::io::BufWriter<std::fs::File>>,
    source: String,
    picks: u64,
    misses: u64,
    route_s: f64,
    /// of route_s, the time spent waiting for the GPU to reach the router
    wait_s: f64,
}

/// The buffers of the prompt read in chunks of up to `t` tokens ([token][...] device arrays), the pinned host
/// copies of the embeddings, picks and expert tables, and the pinned staging for the misses (two halves of `g`
/// experts, freed by the events `ev`).
#[derive(Clone, Copy)]
struct Chunk {
    t: usize,
    res: u64,
    x: u64,
    routed: u64,
    y: u64,
    lnx: u64,
    proj: u64,
    mixed: u64,
    o: u64,
    ao: u64,
    iqv: u64,
    iw: u64,
    score: u64,
    meta: u64,
    rl: u64,
    ids: u64,
    wts: u64,
    lat: u64,
    eu: u64,
    ed: u64,
    lat2: u64,
    shu: u64,
    shy: u64,
    ffu: u64,
    emb: u64,
    emb_h: *mut f32,
    ids_h: *mut i32,
    addr: u64,
    off: u64,
    alist: u64,
    addr_h: *mut u64,
    off_h: *mut i32,
    alist_h: *mut i32,
    stage_h: *mut u8,
    g: usize,
    ev: [sys::CUevent; 2],
    ev_ids: sys::CUevent,
}

pub struct Engine<'m> {
    m: &'m Model,
    /// first, so that it is freed while the context is alive (fields drop in order)
    mem: Mem,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    f: HashMap<&'static str, CudaFunction>,
    layers: Vec<LG>,
    head: HcG,
    output: T,
    b: Bufs,
    ex: Experts,
    max_ctx: usize,
    pub pos: usize,
    dense: bool,
    /// pinned host copy of Bufs::par, and of the per-layer meta blocks
    hp: *mut u8,
    hmeta: Vec<*mut i32>,
    /// bytes of state to clear on reset: (address, bytes)
    state: Vec<(u64, usize)>,
    pub vram_bytes: usize,
    /// the indexer's top-k on the GPU (INKWELL_N5_HOST_SELECT=1: on the host, which also turns the graph off)
    gpu_select: bool,
    /// the step as CUDA graphs, one piece per MoE layer (it ends at the router) and the last one, captured at the
    /// first step (INKWELL_NO_GRAPH=1: launched kernel by kernel)
    no_graph: bool,
    graphs: Vec<CudaGraph>,
    capturing: bool,
    prof: Option<(std::time::Instant, [f64; 8])>,
    /// the prompt in chunks (INKWELL_N5_CHUNK=T, default 512; 0 or 1: token by token)
    ch: Option<Chunk>,
    ch_pend: [bool; 2],
    /// the KV mode (INKWELL_KV) and, with a quantized KV, the parts of each attention layer (kv_quant, r8, c4)
    pub kv_mode: crate::gpu::KvMode,
    kv_parts: Vec<([u64; 9], usize, usize)>,
    /// the tokens read, in order (the KV rows 0..pos hold them)
    toks: Vec<u32>,
    /// the LoRA switch on the device (an i32) and the rank
    lora_on: u64,
    lora_rank: usize,
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if let Some(ch) = self.ch {
            for ev in [ch.ev[0], ch.ev[1], ch.ev_ids] {
                unsafe {
                    let _ = sys::cuEventDestroy_v2(ev);
                }
            }
        }
    }
}

fn hcg(mem: &mut Mem, h: &Hc, norm: &[f32]) -> Result<HcG> {
    Ok(HcG { read: mem.up_f32(&h.read)?, norm: mem.up_f32(norm)?, write: mem.up_f32(&h.write)?, mix: mem.up_f32(&h.mix)? })
}

/// The matrices `ws` uploaded as one stack (their rows one after the other) when they have the same type and width,
/// so that one GEMV of the stack computes every row as the separate GEMVs do (INKWELL_N5_FUSED=0: never); then the
/// separate matrices are views into it. Else each is uploaded on its own.
fn fuse(mem: &mut Mem, ws: &[&W]) -> Result<(Option<T>, Vec<T>)> {
    let w0 = ws[0];
    if std::env::var("INKWELL_N5_FUSED").is_ok_and(|v| v == "0") || ws.iter().any(|w| w.ty != w0.ty || w.cols != w0.cols || w.row_bytes != w0.row_bytes || w.data.len() != w.rows * w.row_bytes) {
        return Ok((None, ws.iter().map(|w| mem.w(w)).collect::<Result<_>>()?));
    }
    check_type(w0.ty)?;
    let total: usize = ws.iter().map(|w| w.data.len()).sum();
    let p = mem.dev(total)?;
    let mut off = 0;
    let mut views = Vec::new();
    for w in ws {
        unsafe { result::memcpy_htod_sync(p + off as u64, w.data) }?;
        views.push(T { ptr: p + off as u64, ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, ms: 0 });
        off += w.data.len();
    }
    Ok((Some(T { ptr: p, ty: w0.ty, rows: ws.iter().map(|w| w.rows).sum(), cols: w0.cols, row_bytes: w0.row_bytes, ms: 0 }), views))
}

impl<'m> Engine<'m> {
    pub fn new(m: &'m Model, max_ctx: usize) -> Result<Self> {
        let c = &m.cfg;
        let ctx = CudaContext::new(0)?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let module = ctx.load_module(compile()?)?;
        let mut f = HashMap::new();
        for &n in FUNCS {
            f.insert(n, module.load_function(n).with_context(|| format!("kernel {n}"))?);
        }
        if c.dp_key != 128 || c.dp_val != 64 || c.dp_r != 3 || c.head_dim != 256 || c.idx_dim % 32 != 0 || c.idx_dim > 256 || c.n_expert > 1024 || c.n_expert_used > 64 || c.hc > 8
        {
            bail!("Mistral 5 GPU path: unsupported shape (DeltaProduct {}x{}x{}, head {}, indexer {}, experts {})", c.dp_key, c.dp_val, c.dp_r, c.head_dim, c.idx_dim, c.n_expert);
        }
        let (d, hc) = (c.n_embd, c.hc);
        let mut mem = Mem { list: Vec::new(), vram: 0, host: 0 };
        let mut state = Vec::new();
        let channels = c.dp_heads * (c.dp_key + c.dp_r * (c.dp_key + c.dp_val));
        let k = c.n_expert_used;
        let mut layers = Vec::with_capacity(c.n_layer);
        let mut n_attn = 0;
        // the KV of the attention layers (INKWELL_KV): f16, or the 8-bit ring of r8 positions and/or the 4-bit store
        // of c4 positions (kernels_mistral5.cu N5KV)
        let kv_mode = crate::gpu::KvMode::from_env();
        let kvq: Option<(usize, usize)> = match kv_mode {
            crate::gpu::KvMode::F16 => None,
            crate::gpu::KvMode::Q8 => Some((max_ctx, 0)),
            crate::gpu::KvMode::Q4 => Some((0, max_ctx)),
            crate::gpu::KvMode::Mix(n) if n >= max_ctx => Some((max_ctx, 0)),
            crate::gpu::KvMode::Mix(n) => Some((n, max_ctx)),
        };
        let mut kv_parts: Vec<([u64; 9], usize, usize)> = Vec::new();
        let mut moe_src = Vec::new();
        let (mut up_bytes, mut down_bytes, mut ff_exp, mut ff_dense, mut ff_sh) = (0, 0, 0, 0, 0);
        for (il, l) in m.layers.iter().enumerate() {
            let mx = match &l.mixer {
                Mixer::DeltaProduct { q, k: kw, v, gate, out, conv, alpha, beta, a, dt_bias, norm } => {
                    let s_bytes = c.dp_heads * c.dp_val * c.dp_key * 4;
                    let h_bytes = (c.n_conv - 1) * channels * 4;
                    let (s, hist) = (mem.dev(s_bytes)?, mem.dev(h_bytes)?);
                    state.push((s, s_bytes));
                    state.push((hist, h_bytes));
                    if q.rows + kw.rows + v.rows != channels {
                        bail!("blk.{il}: DeltaProduct projections {} + {} + {}, expected {channels}", q.rows, kw.rows, v.rows);
                    }
                    let (proj, pv) = fuse(&mut mem, &[q, kw, v, beta, alpha, gate])?;
                    Mx::Dp {
                        q: pv[0],
                        k: pv[1],
                        v: pv[2],
                        gate: pv[5],
                        out: mem.w(out)?,
                        conv: mem.up_f32(conv)?,
                        alpha: pv[4],
                        beta: pv[3],
                        a: mem.up_f32(a)?,
                        dt_bias: mem.up_f32(dt_bias)?,
                        norm: mem.up_f32(norm)?,
                        s,
                        hist,
                        proj,
                    }
                }
                Mixer::Attention { q, k: kw, v, o, iq_norm, ik_norm, iq, ik, iproj } => {
                    if kw.rows != c.head_dim || v.rows != c.head_dim || q.rows != c.n_head * c.head_dim || iq.rows != c.idx_heads * c.idx_dim || ik.rows != c.idx_dim {
                        bail!("blk.{il}: attention shapes");
                    }
                    n_attn += 1;
                    let (proj, pv) = fuse(&mut mem, &[q, kw, v, ik])?;
                    Mx::Attn {
                        q: pv[0],
                        k: pv[1],
                        v: pv[2],
                        o: mem.w(o)?,
                        iqn: (mem.up_f32(&iq_norm.0)?, mem.up_f32(&iq_norm.1)?),
                        ikn: (mem.up_f32(&ik_norm.0)?, mem.up_f32(&ik_norm.1)?),
                        iq: mem.w(iq)?,
                        ik: pv[3],
                        iproj: mem.w(iproj)?,
                        kc: mem.dev(if kvq.is_some() { 0 } else { max_ctx * c.head_dim * 2 })?,
                        vc: mem.dev(if kvq.is_some() { 0 } else { max_ctx * c.head_dim * 2 })?,
                        kq: match kvq {
                            Some((r8, c4)) => {
                                let (p, d) = kv_quant(&mut mem, r8, c4, c.head_dim)?;
                                kv_parts.push((d, r8, c4));
                                p
                            }
                            None => 0,
                        },
                        kidx: mem.dev(max_ctx * c.idx_dim * 4)?,
                        slot: n_attn - 1,
                        proj,
                    }
                }
            };
            let ffn = match &l.ffn {
                Ffn::None => FfnG::None,
                Ffn::Dense { up, down } => {
                    ff_dense = ff_dense.max(up.rows);
                    FfnG::Dense { up: mem.w(up)?, down: mem.w(down)? }
                }
                Ffn::Moe { moe_read, pre_norm, router, probs_bias, latent_down, latent_up, routed_norm, up_exps, down_exps, up_shexp, down_shexp } => {
                    check_type(up_exps.ty)?;
                    check_type(down_exps.ty)?;
                    let (ub, db) = (up_exps.data.len() / c.n_expert, down_exps.data.len() / c.n_expert);
                    if up_exps.data.len() % c.n_expert != 0 || down_exps.data.len() % c.n_expert != 0 || ub != up_exps.rows * up_exps.row_bytes || db != down_exps.rows * down_exps.row_bytes {
                        bail!("blk.{il}: expert tensors are not {} matrices", c.n_expert);
                    }
                    if (up_bytes, down_bytes) != (0, 0) && (up_bytes, down_bytes) != (ub, db) {
                        bail!("blk.{il}: experts of another size than the previous layers");
                    }
                    if up_exps.cols != c.latent || down_exps.rows != c.latent {
                        bail!("blk.{il}: experts do not work in the latent of {}", c.latent);
                    }
                    (up_bytes, down_bytes) = (ub, db);
                    ff_exp = up_exps.rows;
                    ff_sh = ff_sh.max(up_shexp.rows);
                    let moe = moe_src.len();
                    moe_src.push((up_exps.data, down_exps.data));
                    let tw = |w: &W| T { ptr: 0, ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, ms: -1 };
                    FfnG::Moe {
                        moe_read: mem.up_f32(moe_read)?,
                        pre_norm: mem.up_f32(pre_norm)?,
                        router: mem.w(router)?,
                        bias: mem.up_f32(probs_bias)?,
                        ld: mem.w(latent_down)?,
                        lu: mem.w(latent_up)?,
                        rnorm: mem.up_f32(routed_norm)?,
                        up: tw(up_exps),
                        down: tw(down_exps),
                        up_sh: mem.w(up_shexp)?,
                        down_sh: mem.w(down_shexp)?,
                        moe,
                    }
                }
            };
            let mut lora = [None; 3];
            if let Some(lo) = &m.lora {
                let ll = &lo.layers[layers.len()];
                for (k, p) in [&ll.o, &ll.lu, &ll.sh].into_iter().enumerate() {
                    if let Some((a, bm)) = p {
                        lora[k] = Some((mem.up_f32(a)?, mem.up_f32(bm)?, a.len() / lo.rank));
                    }
                }
            }
            layers.push(LG { hca: hcg(&mut mem, &l.hc_attn, &l.attn_norm)?, mx, hcf: l.hc_ffn.as_ref().map(|h| hcg(&mut mem, h, &l.ffn_norm)).transpose()?, ffn, lora });
        }
        let head = HcG { read: mem.up_f32(&m.head_read)?, norm: mem.up_f32(&m.out_norm)?, write: 0, mix: 0 };
        let output = mem.w(&m.output)?;
        let lora_on = mem.dev(16)?;
        unsafe { result::memcpy_htod_sync(lora_on, &[(m.lora_on && m.lora.is_some()) as i32]) }?;
        check_type(m.tok_embd.ty)?;
        let f4 = |n: usize| n * 4;
        let n_heads_attn = c.n_head * c.head_dim;
        let max_cells = max_ctx.max(c.idx_topk);
        let mut b = Bufs {
            res: mem.dev(f4(hc * d))?,
            x: mem.dev(f4(d))?,
            routed: mem.dev(f4(d))?,
            y: mem.dev(f4(d))?,
            qkv: mem.dev(f4(channels + c.dp_r * c.dp_heads + c.dp_heads + c.dp_heads * c.dp_val))?,
            mixed: mem.dev(f4(channels))?,
            beta: 0,
            alpha: 0,
            gate: 0,
            o: mem.dev(f4(c.dp_heads * c.dp_val))?,
            q: mem.dev(f4(n_heads_attn + 2 * c.head_dim + c.idx_dim))?,
            kk: 0,
            vv: 0,
            kr: 0,
            ao: mem.dev(f4(n_heads_attn))?,
            lnx: mem.dev(f4(d))?,
            iqv: mem.dev(f4(c.idx_heads * c.idx_dim))?,
            iw: mem.dev(f4(c.idx_heads))?,
            score: mem.dev(f4(max_ctx))?,
            sc: mem.dev(f4(c.n_head * max_cells))?,
            rl: mem.dev(f4(c.n_expert))?,
            ids: mem.dev(4 * k)?,
            wts: mem.dev(f4(k))?,
            ident: 0,
            lat: mem.dev(f4(c.latent))?,
            eu: mem.dev(f4(k * ff_exp.max(1)))?,
            ed: mem.dev(f4(k * c.latent))?,
            lat2: mem.dev(f4(c.latent))?,
            shu: mem.dev(f4(ff_sh.max(1)))?,
            shy: mem.dev(f4(d))?,
            ffu: mem.dev(f4(ff_dense.max(1)))?,
            logits: mem.dev(f4(c.n_vocab))?,
            par: mem.dev(16 + f4(d))?,
            meta: Vec::new(),
        };
        // the outputs of the stacked projections, in the order of their rows
        b.beta = b.qkv + f4(channels) as u64;
        b.alpha = b.beta + f4(c.dp_r * c.dp_heads) as u64;
        b.gate = b.alpha + f4(c.dp_heads) as u64;
        b.kk = b.q + f4(n_heads_attn) as u64;
        b.vv = b.kk + f4(c.head_dim) as u64;
        b.kr = b.vv + f4(c.head_dim) as u64;
        let ident: Vec<i32> = (0..k as i32).collect();
        b.ident = mem.up(&ident.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let hp = mem.pinned(16 + f4(d))?;
        let mut hmeta = Vec::new();
        for _ in 0..n_attn {
            b.meta.push(mem.dev(4 * (2 + c.idx_topk))?);
            hmeta.push(mem.pinned(4 * (2 + c.idx_topk))? as *mut i32);
        }
        // the chunked prompt's buffers, when every mixer has its stacked projection
        let chunk_t: usize = std::env::var("INKWELL_N5_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(512).min(max_ctx);
        let stacked = layers.iter().all(|l| match &l.mx {
            Mx::Dp { proj, .. } | Mx::Attn { proj, .. } => proj.is_some(),
        });
        let mut ch = None;
        if chunk_t > 1 && stacked {
            let t = chunk_t;
            let pstride = layers
                .iter()
                .map(|l| match &l.mx {
                    Mx::Dp { proj, .. } | Mx::Attn { proj, .. } => proj.map_or(0, |p| p.rows),
                })
                .max()
                .unwrap_or(0);
            let g = 32;
            let blk = up_bytes + down_bytes;
            let mk = || -> Result<sys::CUevent> {
                let mut ev: sys::CUevent = std::ptr::null_mut();
                unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }.result()?;
                Ok(ev)
            };
            ch = Some(Chunk {
                t,
                res: mem.dev(f4(t * hc * d))?,
                x: mem.dev(f4(t * d))?,
                routed: mem.dev(f4(t * d))?,
                y: mem.dev(f4(t * d))?,
                lnx: mem.dev(f4(t * d))?,
                proj: mem.dev(f4(t * pstride))?,
                mixed: mem.dev(f4(t * channels))?,
                o: mem.dev(f4(t * c.dp_heads * c.dp_val))?,
                ao: mem.dev(f4(t * n_heads_attn))?,
                iqv: mem.dev(f4(t * c.idx_heads * c.idx_dim))?,
                iw: mem.dev(f4(t * c.idx_heads))?,
                score: mem.dev(f4(t * max_ctx))?,
                meta: mem.dev(4 * t * (2 + c.idx_topk))?,
                rl: mem.dev(f4(t * c.n_expert))?,
                ids: mem.dev(4 * t * k)?,
                wts: mem.dev(f4(t * k))?,
                lat: mem.dev(f4(t * c.latent))?,
                eu: mem.dev(f4(t * k * ff_exp.max(1)))?,
                ed: mem.dev(f4(t * k * c.latent))?,
                lat2: mem.dev(f4(t * c.latent))?,
                shu: mem.dev(f4(t * ff_sh.max(1)))?,
                shy: mem.dev(f4(t * d))?,
                ffu: mem.dev(f4(t * ff_dense.max(1)))?,
                emb: mem.dev(f4(t * d))?,
                emb_h: mem.pinned(f4(t * d))? as *mut f32,
                ids_h: mem.pinned(4 * t * k)? as *mut i32,
                addr: mem.dev(8 * c.n_expert)?,
                off: mem.dev(4 * (c.n_expert + 1))?,
                alist: mem.dev(4 * t * k)?,
                addr_h: mem.pinned(8 * c.n_expert)? as *mut u64,
                off_h: mem.pinned(4 * (c.n_expert + 1))? as *mut i32,
                alist_h: mem.pinned(4 * t * k)? as *mut i32,
                stage_h: mem.pinned(2 * g * blk)?,
                g,
                ev: [mk()?, mk()?],
                ev_ids: mk()?,
            });
        }
        // the experts: staging for one layer's picks, tables, then VRAM slots while VRAM lasts
        // (INKWELL_N5_RESERVE_MB kept free, default 768; INKWELL_N5_VRAM_EXPERTS=N at most N experts in VRAM)
        let n_moe = moe_src.len();
        let block = up_bytes + down_bytes;
        let stage = mem.dev(k * block)?;
        let tab = mem.dev(n_moe * 2 * k * 8)?;
        let tab_h = mem.pinned(n_moe * 2 * k * 8)? as *mut u64;
        let ids_h = mem.pinned(4 * k)? as *mut i32;
        let pin_stage = if std::env::var("INKWELL_N5_PIN_STAGE").map_or(true, |v| v != "0") { mem.pinned(k * block)? as u64 } else { 0 };
        for l in layers.iter_mut() {
            if let FfnG::Moe { up, down, moe, .. } = &mut l.ffn {
                up.ptr = tab + (*moe * 2 * k * 8) as u64;
                down.ptr = up.ptr + (k * 8) as u64;
            }
        }
        let reserve = std::env::var("INKWELL_N5_RESERVE_MB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(768) << 20;
        let cap: usize = std::env::var("INKWELL_N5_VRAM_EXPERTS").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
        let free = ctx.mem_get_info()?.0;
        let ne = c.n_expert;
        let n_g = n_moe * ne;
        let n_fit = if block == 0 { 0 } else { (free.saturating_sub(reserve) / block).min(cap).min(n_g) };
        // which experts fill the slots first: the most picked of a profile (INKWELL_N5_PROFILE=FILE, the JSON that
        // INKWELL_N5_COUNT writes), else the same number of every layer, the lowest ids first
        let (prof, source) = match std::env::var("INKWELL_N5_PROFILE") {
            Ok(p) => (crate::experts::parse(&std::fs::read_to_string(&p).with_context(|| p.clone())?, n_moe, ne)?, p),
            Err(_) => (None, "none".to_string()),
        };
        let share = |g: usize| -> f64 {
            match &prof {
                Some(p) => {
                    let row = &p[g / ne];
                    row[g % ne] / row.iter().sum::<f64>().max(1e-30)
                }
                None => -(((g % ne) * n_moe + g / ne) as f64),
            }
        };
        let mut order: Vec<usize> = (0..n_g).collect();
        order.sort_by(|&a, &b| share(b).total_cmp(&share(a)).then(a.cmp(&b)));
        let mut slot_addr = Vec::with_capacity(n_fit);
        let mut owner = Vec::with_capacity(n_fit);
        let mut loc = vec![-1i32; n_g];
        for piece in order[..n_fit].chunks(64) {
            let base = mem.dev(piece.len() * block)?;
            for (i, &g) in piece.iter().enumerate() {
                let (up_src, down_src) = moe_src[g / ne];
                let e = g % ne;
                let a = base + (i * block) as u64;
                unsafe { result::memcpy_htod_sync(a, &up_src[e * up_bytes..(e + 1) * up_bytes]) }?;
                unsafe { result::memcpy_htod_sync(a + up_bytes as u64, &down_src[e * down_bytes..(e + 1) * down_bytes]) }?;
                loc[g] = slot_addr.len() as i32;
                slot_addr.push(a);
                owner.push(g as i64);
            }
        }
        // initial ages: the last placed (the least picked) are the oldest
        let age: Vec<u64> = (0..n_fit).map(|s| (n_fit - s) as u64).collect();
        let lru = n_fit > k && std::env::var_os("INKWELL_N5_NO_LRU").is_none();
        // a chunk brings every expert it picks in one layer into VRAM at once
        if ch.is_some() && (!lru || n_fit < ne + k) {
            eprintln!("mistral5 gpu: the prompt goes token by token ({n_fit} expert slots, the chunks need the cache and {} slots)", ne + k);
            ch = None;
        }
        let trace = match std::env::var("INKWELL_N5_TRACE") {
            Ok(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
            Err(_) => None,
        };
        eprintln!(
            "mistral5 gpu: {:.2} GiB in VRAM, {n_fit} of {n_g} experts in VRAM slots (profile {source}, cache {}), the others read from the file, context {max_ctx}, KV {}",
            mem.vram as f64 / 1073741824.0,
            if lru { "on" } else { "off" },
            match kv_mode {
                crate::gpu::KvMode::F16 => "f16".to_string(),
                crate::gpu::KvMode::Q8 => "q8".to_string(),
                crate::gpu::KvMode::Q4 => "q4".to_string(),
                crate::gpu::KvMode::Mix(n) => format!("mix:{n}"),
            }
        );
        let ex = Experts {
            k,
            ne,
            up_bytes,
            down_bytes,
            src: moe_src,
            tick: n_fit as u64 + 1,
            slot_addr,
            owner,
            age,
            loc,
            lru,
            stage,
            pin_stage,
            tab,
            tab_h,
            ids_h,
            count: vec![0; n_g],
            trace,
            source,
            picks: 0,
            misses: 0,
            route_s: 0.0,
            wait_s: 0.0,
        };
        let vram_bytes = mem.vram;
        let gpu_select = std::env::var_os("INKWELL_N5_HOST_SELECT").is_none();
        Ok(Self {
            m,
            mem,
            _ctx: ctx,
            stream,
            f,
            layers,
            head,
            output,
            b,
            ex,
            max_ctx,
            pos: 0,
            dense: std::env::var_os("INKWELL_NANO_DENSE").is_some(),
            hp,
            hmeta,
            state,
            vram_bytes,
            gpu_select,
            no_graph: !gpu_select || std::env::var_os("INKWELL_NO_GRAPH").is_some(),
            graphs: Vec::new(),
            capturing: false,
            prof: (std::env::var_os("INKWELL_NO_GRAPH").is_some() && std::env::var_os("INKWELL_N5_PROF").is_some()).then(|| (std::time::Instant::now(), [0f64; 8])),
            ch,
            ch_pend: [false; 2],
            kv_mode,
            kv_parts,
            toks: Vec::new(),
            lora_on,
            lora_rank: m.lora.as_ref().map_or(0, |l| l.rank),
        })
    }

    /// Turn the LoRA on or off (no effect without one). The state computed with the other setting is not valid:
    /// the caller resets or restores.
    pub fn set_lora(&self, on: bool) -> Result<()> {
        self.stream.synchronize()?;
        unsafe { result::memcpy_htod_sync(self.lora_on, &[(on && self.lora_rank > 0) as i32]) }?;
        Ok(())
    }

    pub fn has_lora(&self) -> bool {
        self.lora_rank > 0
    }

    /// y += B (A x) for target k of block il (one token)
    fn lora(&self, il: usize, k: usize, x: u64, y: u64) -> Result<()> {
        let Some((a, bm, n_in)) = self.layers[il].lora[k] else { return Ok(()) };
        let d = self.m.cfg.n_embd;
        self.launch(
            "n5_lora",
            d.div_ceil(256) as u32,
            256,
            0,
            &[A::P(x), A::I(n_in as i32), A::P(a), A::P(bm), A::I(self.lora_rank as i32), A::I(d as i32), A::P(y), A::P(self.lora_on)],
        )
    }

    /// the same over the n tokens of a chunk
    fn lora_b(&self, il: usize, k: usize, x: u64, y: u64, n: usize) -> Result<()> {
        let Some((a, bm, n_in)) = self.layers[il].lora[k] else { return Ok(()) };
        let d = self.m.cfg.n_embd;
        self.launch3(
            "n5_lora_b",
            (d.div_ceil(256) as u32, n as u32, 1),
            256,
            0,
            &[A::P(x), A::I(n_in as i32), A::P(a), A::P(bm), A::I(self.lora_rank as i32), A::I(d as i32), A::P(y), A::P(self.lora_on)],
        )
    }

    /// [picks, misses, experts resident in VRAM] and the seconds the host spent routing (waiting and copying)
    pub fn expert_stats(&self) -> ([u64; 3], f64) {
        ([self.ex.picks, self.ex.misses, self.ex.slot_addr.len() as u64], self.ex.route_s - self.ex.wait_s)
    }

    /// The picks per MoE layer and expert since the load, [moe][expert]
    pub fn counts(&self) -> Vec<Vec<u32>> {
        self.ex.count.chunks(self.ex.ne).map(|r| r.to_vec()).collect()
    }

    /// Where the first placement came from and whether the cache swaps
    pub fn cache_info(&self) -> (String, bool) {
        (self.ex.source.clone(), self.ex.lru)
    }

    /// Flush the pick trace (INKWELL_N5_TRACE)
    pub fn flush_trace(&mut self) -> Result<()> {
        if let Some(w) = self.ex.trace.as_mut() {
            use std::io::Write;
            w.flush()?;
        }
        Ok(())
    }

    /// Forget the conversation: clear the recurrent states and the conv histories.
    pub fn reset(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        for &(p, n) in &self.state {
            unsafe { result::memset_d8_sync(p, 0, n) }?;
        }
        self.pos = 0;
        self.toks.clear();
        Ok(())
    }

    fn launch(&self, name: &str, grid: u32, block: u32, smem: u32, args: &[A]) -> Result<()> {
        self.launch3(name, (grid, 1, 1), block, smem, args)
    }

    fn launch3(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let f = self.f.get(name).with_context(|| format!("no kernel {name}"))?;
        let mut lb = self.stream.launch_builder(f);
        for a in args {
            match a {
                A::P(v) => lb.arg(v),
                A::I(v) => lb.arg(v),
                A::L(v) => lb.arg(v),
                A::F(v) => lb.arg(v),
            };
        }
        let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: smem };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// y[slot] = W[ids[slot]] . x[slot] for n_slots slots (ids = 0: a plain matrix), as gpu.rs
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, w: &T, ids: u64, x: u64, x_stride: usize, y: u64, y_stride: usize, n_slots: usize) -> Result<()> {
        let name = match w.ty {
            GgmlType::F32 => "gemv_f32",
            GgmlType::BF16 => "gemv_bf16",
            GgmlType::Q8_0 => "gemv_q8_0",
            GgmlType::MXFP4 => "gemv_mxfp4",
            t => bail!("no gemv for {t:?}"),
        };
        if w.cols % 8 != 0 || w.cols * 4 > 48 * 1024 {
            bail!("gemv: {} columns", w.cols);
        }
        let rpc = if w.rows * n_slots >= 36 * 4 * 32 { 32 } else { 8 };
        let f = self.f.get(name).unwrap();
        let mut lb = self.stream.launch_builder(f);
        let (ms, rb, xs, ys, rows, cols, rpc_i) = (w.ms, w.row_bytes as i32, x_stride as i32, y_stride as i32, w.rows as i32, w.cols as i32, rpc as i32);
        lb.arg(&w.ptr).arg(&ms).arg(&rb).arg(&ids).arg(&x).arg(&xs).arg(&y).arg(&ys).arg(&rows).arg(&cols).arg(&rpc_i);
        let cfg = LaunchConfig { grid_dim: (w.rows.div_ceil(rpc) as u32, n_slots as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: (w.cols * 4) as u32 };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn mv(&self, w: &T, x: u64, y: u64) -> Result<()> {
        self.gemv(w, 0, x, 0, y, 0, 1)
    }

    /// y = rms_norm(sum_s read[s] stream_s) * norm
    fn read(&self, read: u64, norm: u64, y: u64) -> Result<()> {
        let c = &self.m.cfg;
        self.launch("n5_read", 1, 1024, 0, &[A::P(self.b.res), A::P(read), A::P(norm), A::P(y), A::I(c.n_embd as i32), A::I(c.hc as i32), A::F(c.eps)])
    }

    /// the streams after a block, from b.y
    fn write(&self, h: &HcG) -> Result<()> {
        let c = &self.m.cfg;
        self.launch("n5_write", c.n_embd.div_ceil(256) as u32, 256, 0, &[A::P(self.b.res), A::P(h.mix), A::P(h.write), A::P(self.b.y), A::I(c.n_embd as i32), A::I(c.hc as i32)])
    }

    fn relu_sqr(&self, x: u64, n: usize) -> Result<()> {
        self.launch("n5_relu_sqr_k", n.div_ceil(256) as u32, 256, 0, &[A::P(x), A::I(n as i32)])
    }

    /// The mixer of a layer: reads b.x, writes b.y.
    fn mixer(&self, mx: &Mx) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        match mx {
            Mx::Dp { q, k, v, gate, out, conv, alpha, beta, a, dt_bias, norm, s, hist, proj } => {
                let channels = q.rows + k.rows + v.rows;
                if let Some(p) = proj {
                    self.mv(p, b.x, b.qkv)?;
                } else {
                    self.mv(q, b.x, b.qkv)?;
                    self.mv(k, b.x, b.qkv + 4 * q.rows as u64)?;
                    self.mv(v, b.x, b.qkv + 4 * (q.rows + k.rows) as u64)?;
                    self.mv(beta, b.x, b.beta)?;
                    self.mv(alpha, b.x, b.alpha)?;
                    self.mv(gate, b.x, b.gate)?;
                }
                self.launch("n5_conv", channels.div_ceil(256) as u32, 256, 0, &[A::P(b.qkv), A::P(*conv), A::P(*hist), A::P(b.mixed), A::I(channels as i32), A::I(c.n_conv as i32)])?;
                self.launch(
                    "n5_dp_step",
                    c.dp_heads as u32,
                    256,
                    0,
                    &[
                        A::P(b.mixed),
                        A::P(b.beta),
                        A::P(b.alpha),
                        A::P(*a),
                        A::P(*dt_bias),
                        A::P(b.gate),
                        A::P(*norm),
                        A::P(*s),
                        A::P(b.o),
                        A::I(c.dp_heads as i32),
                        A::F(c.decay_min),
                        A::F(c.eps),
                    ],
                )?;
                self.mv(out, b.o, b.y)
            }
            Mx::Attn { q, k, v, o, iqn, ikn, iq, ik, iproj, kc, vc, kq, kidx, slot, proj } => {
                let (id, ih) = (c.idx_dim, c.idx_heads);
                if let Some(p) = proj {
                    self.mv(p, b.x, b.q)?;
                } else {
                    self.mv(q, b.x, b.q)?;
                    self.mv(k, b.x, b.kk)?;
                    self.mv(v, b.x, b.vv)?;
                    self.mv(ik, b.x, b.kr)?;
                }
                self.launch(
                    "n5_kv_store",
                    1,
                    256,
                    0,
                    &[A::P(b.kk), A::P(b.vv), A::P(b.kr), A::P(ikn.0), A::P(ikn.1), A::P(*kc), A::P(*vc), A::P(*kidx), A::P(b.par), A::I(c.head_dim as i32), A::I(id as i32), A::F(c.ln_eps), A::P(*kq)],
                )?;
                let n = self.pos + 1;
                let meta = b.meta[*slot];
                let hm = self.hmeta[*slot];
                let wsc = 1.0 / ((id * ih) as f32).sqrt();
                if self.gpu_select {
                    // the scores and the top-k on the GPU, every step the same launches (a fixed graph): the select
                    // kernel keeps every cell while pos + 1 <= top_k
                    self.launch("n5_lnorm", 1, 1024, 0, &[A::P(b.x), A::P(iqn.0), A::P(iqn.1), A::P(b.lnx), A::I(c.n_embd as i32), A::F(c.ln_eps)])?;
                    self.mv(iq, b.lnx, b.iqv)?;
                    self.mv(iproj, b.x, b.iw)?;
                    self.launch("n5_idx_score", 256, 256, 0, &[A::P(b.iqv), A::P(b.iw), A::P(*kidx), A::P(b.score), A::P(b.par), A::I(ih as i32), A::I(id as i32), A::F(wsc)])?;
                    self.launch("n5_idx_select", 1, 1024, 0, &[A::P(b.score), A::P(b.par), A::I(c.idx_topk as i32), A::I(self.dense as i32), A::P(meta)])?;
                } else if n <= c.idx_topk || self.dense {
                    unsafe {
                        *hm = n as i32;
                        *hm.add(1) = 0;
                    }
                    unsafe { sys::cuMemcpyHtoDAsync_v2(meta, hm as *const std::ffi::c_void, 8, self.stream.cu_stream()) }.result()?;
                } else {
                    // INKWELL_N5_HOST_SELECT=1: the scores on the GPU, the top-k on the host (sort by score, ties to
                    // the lower cell), as the CPU reference
                    self.launch("n5_lnorm", 1, 1024, 0, &[A::P(b.x), A::P(iqn.0), A::P(iqn.1), A::P(b.lnx), A::I(c.n_embd as i32), A::F(c.ln_eps)])?;
                    self.mv(iq, b.lnx, b.iqv)?;
                    self.mv(iproj, b.x, b.iw)?;
                    self.launch("n5_idx_score", 256, 256, 0, &[A::P(b.iqv), A::P(b.iw), A::P(*kidx), A::P(b.score), A::P(b.par), A::I(ih as i32), A::I(id as i32), A::F(wsc)])?;
                    let mut score = vec![0f32; n];
                    unsafe { result::memcpy_dtoh_async(&mut score, b.score, self.stream.cu_stream()) }?;
                    self.stream.synchronize()?;
                    let mut order: Vec<usize> = (0..n).collect();
                    order.sort_by(|&x, &y| score[y].partial_cmp(&score[x]).unwrap().then(x.cmp(&y)));
                    let mut picked = order[..c.idx_topk].to_vec();
                    picked.sort_unstable();
                    unsafe {
                        *hm = c.idx_topk as i32;
                        *hm.add(1) = 1;
                        for (i, &t) in picked.iter().enumerate() {
                            *hm.add(2 + i) = t as i32;
                        }
                    }
                    unsafe { sys::cuMemcpyHtoDAsync_v2(meta, hm as *const std::ffi::c_void, 4 * (2 + c.idx_topk), self.stream.cu_stream()) }.result()?;
                }
                let max_cells = self.max_ctx.max(c.idx_topk);
                self.launch(
                    "n5_attn",
                    c.n_head as u32,
                    256,
                    0,
                    &[A::P(b.q), A::P(*kc), A::P(*vc), A::P(meta + 8), A::P(meta), A::P(b.sc), A::P(b.ao), A::I(max_cells as i32), A::F(1.0 / (c.head_dim as f32).sqrt()), A::P(*kq)],
                )?;
                self.mv(o, b.ao, b.y)
            }
        }
    }

    /// After the router of MoE layer `moe`: read the picks, copy the experts that are not in VRAM into the staging
    /// slots and upload the layer's table of addresses.
    fn route(&mut self, moe: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let ex = &mut self.ex;
        let k = ex.k;
        let cs = self.stream.cu_stream();
        unsafe { sys::cuMemcpyDtoHAsync_v2(ex.ids_h as *mut std::ffi::c_void, self.b.ids, 4 * k, cs) }.result()?;
        self.stream.synchronize()?;
        ex.wait_s += t0.elapsed().as_secs_f64();
        let tab_h = unsafe { ex.tab_h.add(moe * 2 * k) };
        let block = ex.up_bytes + ex.down_bytes;
        let ids: Vec<usize> = (0..k).map(|s| unsafe { *ex.ids_h.add(s) } as usize).collect();
        if let Some(i) = ids.iter().position(|&e| e >= ex.ne) {
            bail!("expert id {} out of range", ids[i]);
        }
        if let Some(w) = ex.trace.as_mut() {
            use std::io::Write;
            writeln!(w, "{} {moe} {}", self.pos, ids.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" "))?;
        }
        ex.tick += 1;
        let tick = ex.tick;
        // the hits first, so that a miss never takes the slot of another pick of this call
        let mut addr = vec![0u64; k];
        for (s, &e) in ids.iter().enumerate() {
            let g = moe * ex.ne + e;
            ex.count[g] += 1;
            ex.picks += 1;
            if ex.loc[g] >= 0 {
                let sl = ex.loc[g] as usize;
                ex.age[sl] = tick;
                addr[s] = ex.slot_addr[sl];
            }
        }
        // the misses: (pick, VRAM address)
        let mut miss: Vec<(usize, u64)> = Vec::new();
        for (s, &e) in ids.iter().enumerate() {
            if addr[s] != 0 {
                continue;
            }
            let g = moe * ex.ne + e;
            let a = if ex.lru {
                // the slot used longest ago
                let sl = (0..ex.age.len()).min_by_key(|&i| (ex.age[i], i)).unwrap();
                if ex.age[sl] == tick {
                    bail!("expert cache: no free slot");
                }
                if ex.owner[sl] >= 0 {
                    ex.loc[ex.owner[sl] as usize] = -1;
                }
                ex.owner[sl] = g as i64;
                ex.loc[g] = sl as i32;
                ex.age[sl] = tick;
                ex.slot_addr[sl]
            } else {
                ex.stage + (s * block) as u64
            };
            ex.misses += 1;
            addr[s] = a;
            miss.push((s, a));
        }
        let (up, down) = ex.src[moe];
        let (ub, db) = (ex.up_bytes, ex.down_bytes);
        if ex.pin_stage != 0 {
            // the host threads copy the experts from the mapped file into pinned staging, then one DMA each
            use rayon::prelude::*;
            let pin = ex.pin_stage;
            miss.par_iter().enumerate().for_each(|(i, &(s, _))| {
                let e = ids[s];
                let dst = (pin + (i * block) as u64) as *mut u8;
                unsafe {
                    std::ptr::copy_nonoverlapping(up[e * ub..].as_ptr(), dst, ub);
                    std::ptr::copy_nonoverlapping(down[e * db..].as_ptr(), dst.add(ub), db);
                }
            });
            for (i, &(_, a)) in miss.iter().enumerate() {
                unsafe { sys::cuMemcpyHtoDAsync_v2(a, (pin + (i * block) as u64) as *const std::ffi::c_void, block, cs) }.result()?;
            }
        } else {
            for &(s, a) in &miss {
                let e = ids[s];
                let us = &up[e * ub..(e + 1) * ub];
                let ds = &down[e * db..(e + 1) * db];
                unsafe { sys::cuMemcpyHtoDAsync_v2(a, us.as_ptr() as *const std::ffi::c_void, us.len(), cs) }.result()?;
                unsafe { sys::cuMemcpyHtoDAsync_v2(a + ub as u64, ds.as_ptr() as *const std::ffi::c_void, ds.len(), cs) }.result()?;
            }
        }
        for (s, &a) in addr.iter().enumerate() {
            unsafe {
                *tab_h.add(s) = a;
                *tab_h.add(k + s) = a + ex.up_bytes as u64;
            }
        }
        unsafe { sys::cuMemcpyHtoDAsync_v2(ex.tab + (moe * 2 * k * 8) as u64, tab_h as *const std::ffi::c_void, 2 * k * 8, cs) }.result()?;
        ex.route_s += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// The FFN of a layer: reads b.x (and b.routed), writes b.y.
    fn ffn(&mut self, il: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, k) = (c.n_embd, c.n_expert_used);
        let b = &self.b;
        match &self.layers[il].ffn {
            FfnG::None => Ok(()),
            FfnG::Dense { up, down } => {
                self.mv(up, b.x, b.ffu)?;
                self.relu_sqr(b.ffu, up.rows)?;
                self.mv(down, b.ffu, b.y)
            }
            FfnG::Moe { router, bias, moe, .. } => {
                let (router, bias, moe) = (*router, *bias, *moe);
                self.mv(&router, b.routed, b.rl)?;
                self.launch(
                    "n5_topk",
                    1,
                    (c.n_expert.div_ceil(32) * 32) as u32,
                    0,
                    &[A::P(b.rl), A::P(bias), A::I(c.n_expert as i32), A::I(k as i32), A::I(c.bias_on_logits as i32), A::I(c.w_norm as i32), A::F(c.w_scale), A::P(b.ids), A::P(b.wts)],
                )?;
                self.tick(4)?;
                // the step's graph ends at the router: the host reads the picks and brings the experts
                if self.capturing {
                    let g = self.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?.context("graph capture")?;
                    g.launch()?;
                    self.graphs.push(g);
                }
                self.route(moe)?;
                self.tick(6)?;
                if self.capturing {
                    self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                }
                let b = &self.b;
                let FfnG::Moe { ld, lu, rnorm, up, down, up_sh, down_sh, .. } = &self.layers[il].ffn else { unreachable!() };
                self.mv(ld, b.routed, b.lat)?;
                self.gemv(up, b.ident, b.lat, 0, b.eu, up.rows, k)?;
                self.relu_sqr(b.eu, k * up.rows)?;
                self.gemv(down, b.ident, b.eu, up.rows, b.ed, c.latent, k)?;
                self.launch("n5_moe_comb", 1, 256, 0, &[A::P(b.ed), A::P(b.wts), A::P(*rnorm), A::P(b.lat2), A::I(c.latent as i32), A::I(k as i32), A::F(c.eps)])?;
                self.mv(lu, b.lat2, b.y)?;
                self.lora(il, 1, b.lat2, b.y)?;
                self.mv(up_sh, b.x, b.shu)?;
                self.relu_sqr(b.shu, up_sh.rows)?;
                self.mv(down_sh, b.shu, b.shy)?;
                self.lora(il, 2, b.shu, b.shy)?;
                self.launch("n5_add", d.div_ceil(256) as u32, 256, 0, &[A::P(b.y), A::P(b.shy), A::I(d as i32)])?;
                self.tick(4)
            }
        }
    }

    /// One token in, the logits of the next one out (as Model::forward).
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        let c = &self.m.cfg;
        let d = c.n_embd;
        if self.pos >= self.max_ctx {
            bail!("context full ({} tokens)", self.max_ctx);
        }
        if token as usize >= c.n_vocab {
            bail!("token {token} out of the vocabulary");
        }
        // the parameters and the embedding row, through the pinned buffer (the previous step is over)
        unsafe {
            let h = self.hp as *mut i32;
            *h = self.pos as i32;
            *h.add(1) = token as i32;
            let t = &self.m.tok_embd;
            let o = token as usize * t.row_bytes;
            let row = std::slice::from_raw_parts_mut(self.hp.add(16) as *mut f32, d);
            crate::quant::dequant(t.ty, &t.data[o..o + t.row_bytes], row);
        }
        let cs = self.stream.cu_stream();
        unsafe { sys::cuMemcpyHtoDAsync_v2(self.b.par, self.hp as *const std::ffi::c_void, 16 + 4 * d, cs) }.result()?;
        if self.no_graph {
            self.record()?;
        } else if self.graphs.is_empty() {
            // the first step: captured in pieces, one per MoE layer and the last one, each launched as it is closed
            self.capturing = true;
            self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = self.record();
            let g = self.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
            self.capturing = false;
            r?;
            let g = g?.context("graph capture")?;
            g.launch()?;
            self.graphs.push(g);
        } else {
            let n = self.graphs.len();
            for j in 0..n {
                self.graphs[j].launch()?;
                if j + 1 < n {
                    self.route(j)?;
                }
            }
        }
        let mut logits = vec![0f32; c.n_vocab];
        unsafe { result::memcpy_dtoh_async(&mut logits, self.b.logits, cs) }?;
        self.stream.synchronize()?;
        self.pos += 1;
        self.toks.push(token);
        Ok(logits)
    }

    /// INKWELL_N5_PROF=1 (with INKWELL_NO_GRAPH=1): add the time since the last tick to part k, after a
    /// synchronization. Parts: embed, hc, delta product, attention, MoE on the GPU, dense FFN, expert routing, head.
    fn tick(&mut self, k: usize) -> Result<()> {
        if let Some(p) = self.prof.as_mut() {
            self.stream.synchronize()?;
            let now = std::time::Instant::now();
            p.1[k] += now.duration_since(p.0).as_secs_f64();
            p.0 = now;
        }
        Ok(())
    }

    /// The decode profile (INKWELL_N5_PROF): seconds per part, see `tick`.
    pub fn profile(&self) -> Option<[f64; 8]> {
        self.prof.map(|p| p.1)
    }

    /// Start the profile again (to leave the prompt out).
    pub fn reset_profile(&mut self) {
        if let Some(p) = self.prof.as_mut() {
            *p = (std::time::Instant::now(), [0f64; 8]);
        }
    }

    /// The kernels of one step, on the parameters in Bufs::par.
    fn record(&mut self) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.n_embd;
        self.launch("n5_embed", d.div_ceil(256) as u32, 256, 0, &[A::P(self.b.par), A::P(self.b.res), A::I(d as i32), A::I(c.hc as i32)])?;
        self.tick(0)?;
        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            let (hca, hcf) = (l.hca, l.hcf);
            let moe_rd = match &l.ffn {
                FfnG::Moe { moe_read, pre_norm, .. } => Some((*moe_read, *pre_norm)),
                _ => None,
            };
            let is_dp = matches!(l.mx, Mx::Dp { .. });
            let is_moe = moe_rd.is_some();
            self.read(hca.read, hca.norm, self.b.x)?;
            // the experts' input is read from the streams as they are before this layer's attention
            if let Some((r, n)) = moe_rd {
                self.read(r, n, self.b.routed)?;
            }
            self.tick(1)?;
            self.mixer(&self.layers[il].mx)?;
            self.lora(il, 0, if is_dp { self.b.o } else { self.b.ao }, self.b.y)?;
            self.tick(if is_dp { 2 } else { 3 })?;
            self.write(&hca)?;
            if let Some(h) = hcf {
                self.read(h.read, h.norm, self.b.x)?;
                self.tick(1)?;
                self.ffn(il)?;
                if !is_moe {
                    self.tick(5)?;
                }
                self.write(&h)?;
            }
            self.tick(1)?;
        }
        self.read(self.head.read, self.head.norm, self.b.x)?;
        self.mv(&self.output, self.b.x, self.b.logits)?;
        self.tick(7)
    }
}
/// The prompt in chunks: every layer runs on all the chunk's tokens at once (tiled GEMMs instead of GEMVs), the
/// recurrent states walk the tokens inside one kernel, and each MoE layer brings every expert the chunk picks into
/// VRAM once.
impl Engine<'_> {
    /// The most tokens of one chunk (0: the prompt goes token by token)
    pub fn chunk_len(&self) -> usize {
        self.ch.map_or(0, |c| c.t)
    }

    /// Y [n][rows] = X [n][cols] . W^T with the tiled GEMM of kernels5.cu
    fn gemm(&self, w: &T, x: u64, y: u64, n: usize) -> Result<()> {
        let name = match w.ty {
            GgmlType::F32 => "gemm_f32",
            GgmlType::BF16 => "gemm_bf16",
            GgmlType::Q8_0 => "gemm_q8_0",
            t => bail!("no gemm for {t:?}"),
        };
        if w.cols % 32 != 0 || w.ms != 0 {
            bail!("gemm: {} columns", w.cols);
        }
        self.launch3(
            name,
            (w.rows.div_ceil(128) as u32, n.div_ceil(64) as u32, 1),
            256,
            0,
            &[A::P(w.ptr), A::L(0), A::I(w.row_bytes as i32), A::I(w.rows as i32), A::I(w.cols as i32), A::P(x), A::I(1), A::P(y), A::I(n as i32), A::P(0), A::P(0)],
        )
    }

    fn read_b(&self, ch: &Chunk, read: u64, norm: u64, y: u64, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        self.launch("n5_read_b", n as u32, 1024, 0, &[A::P(ch.res), A::P(read), A::P(norm), A::P(y), A::I(c.n_embd as i32), A::I(c.hc as i32), A::F(c.eps)])
    }

    fn write_b(&self, ch: &Chunk, h: &HcG, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        self.launch3("n5_write_b", (c.n_embd.div_ceil(256) as u32, n as u32, 1), 256, 0, &[A::P(ch.res), A::P(h.mix), A::P(h.write), A::P(ch.y), A::I(c.n_embd as i32), A::I(c.hc as i32)])
    }

    fn relu_sqr_b(&self, x: u64, len: usize) -> Result<()> {
        self.launch("n5_relu_sqr_b", len.div_ceil(256) as u32, 256, 0, &[A::P(x), A::L(len as i64)])
    }

    /// `tokens` at positions pos.. in one pass; the logits of every token (all) or of the last one, [rows][vocab]
    pub fn forward_chunk(&mut self, tokens: &[u32], all: bool) -> Result<Vec<f32>> {
        let ch = self.ch.context("the chunked prompt is off")?;
        let c = &self.m.cfg;
        let (d, n, vocab) = (c.n_embd, tokens.len(), c.n_vocab);
        if n == 0 || n > ch.t {
            bail!("chunk of {n} tokens (at most {})", ch.t);
        }
        if self.pos + n > self.max_ctx {
            bail!("context full ({} tokens)", self.max_ctx);
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= c.n_vocab) {
            bail!("token {t} out of the vocabulary");
        }
        // the embedding rows through the pinned buffer (the previous work is over)
        self.stream.synchronize()?;
        let te = &self.m.tok_embd;
        for (i, &tk) in tokens.iter().enumerate() {
            let o = tk as usize * te.row_bytes;
            let row = unsafe { std::slice::from_raw_parts_mut(ch.emb_h.add(i * d), d) };
            crate::quant::dequant(te.ty, &te.data[o..o + te.row_bytes], row);
        }
        let cs = self.stream.cu_stream();
        unsafe { sys::cuMemcpyHtoDAsync_v2(ch.emb, ch.emb_h as *const std::ffi::c_void, 4 * n * d, cs) }.result()?;
        self.launch3("n5_embed_b", (d.div_ceil(256) as u32, n as u32, 1), 256, 0, &[A::P(ch.emb), A::P(ch.res), A::I(d as i32), A::I(c.hc as i32)])?;
        for il in 0..self.layers.len() {
            let l = &self.layers[il];
            let (hca, hcf) = (l.hca, l.hcf);
            if let FfnG::Moe { moe_read, pre_norm, .. } = &l.ffn {
                let (r, nm) = (*moe_read, *pre_norm);
                self.read_b(&ch, hca.read, hca.norm, ch.x, n)?;
                self.read_b(&ch, r, nm, ch.routed, n)?;
            } else {
                self.read_b(&ch, hca.read, hca.norm, ch.x, n)?;
            }
            self.mixer_b(&ch, il, n)?;
            let mo = if matches!(self.layers[il].mx, Mx::Dp { .. }) { ch.o } else { ch.ao };
            self.lora_b(il, 0, mo, ch.y, n)?;
            self.write_b(&ch, &hca, n)?;
            if let Some(h) = hcf {
                self.read_b(&ch, h.read, h.norm, ch.x, n)?;
                self.ffn_b(&ch, il, n)?;
                self.write_b(&ch, &h, n)?;
            }
        }
        self.read_b(&ch, self.head.read, self.head.norm, ch.x, n)?;
        let rows: Vec<usize> = if all { (0..n).collect() } else { vec![n - 1] };
        let mut out = vec![0f32; rows.len() * vocab];
        for (j, &r) in rows.iter().enumerate() {
            self.mv(&self.output, ch.x + (4 * r * d) as u64, self.b.logits)?;
            unsafe { result::memcpy_dtoh_async(&mut out[j * vocab..(j + 1) * vocab], self.b.logits, cs) }?;
        }
        self.stream.synchronize()?;
        self.pos += n;
        self.toks.extend_from_slice(tokens);
        Ok(out)
    }

    fn mixer_b(&self, ch: &Chunk, il: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let p0 = self.pos;
        match &self.layers[il].mx {
            Mx::Dp { q, k, v, out, conv, a, dt_bias, norm, s, hist, proj, .. } => {
                let p = proj.context("no stacked projection")?;
                let channels = q.rows + k.rows + v.rows;
                let stride = p.rows;
                let oa = channels + c.dp_r * c.dp_heads;
                self.gemm(&p, ch.x, ch.proj, n)?;
                self.launch(
                    "n5_conv_b",
                    channels.div_ceil(256) as u32,
                    256,
                    0,
                    &[A::P(ch.proj), A::I(stride as i32), A::P(*conv), A::P(*hist), A::P(ch.mixed), A::I(channels as i32), A::I(c.n_conv as i32), A::I(n as i32)],
                )?;
                self.launch(
                    "n5_dp_b",
                    c.dp_heads as u32,
                    256,
                    0,
                    &[
                        A::P(ch.mixed),
                        A::I(channels as i32),
                        A::P(ch.proj),
                        A::I(stride as i32),
                        A::I(channels as i32),
                        A::I(oa as i32),
                        A::I((oa + c.dp_heads) as i32),
                        A::P(*a),
                        A::P(*dt_bias),
                        A::P(*norm),
                        A::P(*s),
                        A::P(ch.o),
                        A::I(c.dp_heads as i32),
                        A::F(c.decay_min),
                        A::F(c.eps),
                        A::I(n as i32),
                    ],
                )?;
                self.gemm(out, ch.o, ch.y, n)
            }
            Mx::Attn { q, k, v, o, iqn, ikn, iq, iproj, kc, vc, kq, kidx, proj, .. } => {
                let p = proj.context("no stacked projection")?;
                let (id, ih) = (c.idx_dim, c.idx_heads);
                let stride = p.rows;
                let (ok, ov) = (q.rows, q.rows + k.rows);
                let oi = ov + v.rows;
                self.gemm(&p, ch.x, ch.proj, n)?;
                self.launch(
                    "n5_kv_store_b",
                    n as u32,
                    256,
                    0,
                    &[
                        A::P(ch.proj),
                        A::I(stride as i32),
                        A::I(ok as i32),
                        A::I(ov as i32),
                        A::I(oi as i32),
                        A::P(ikn.0),
                        A::P(ikn.1),
                        A::P(*kc),
                        A::P(*vc),
                        A::P(*kidx),
                        A::I(p0 as i32),
                        A::I(c.head_dim as i32),
                        A::I(id as i32),
                        A::F(c.ln_eps),
                        A::P(*kq),
                    ],
                )?;
                let mstride = 2 + c.idx_topk;
                if self.dense || p0 + n <= c.idx_topk {
                    self.launch("n5_meta_dense_b", n.div_ceil(256) as u32, 256, 0, &[A::P(ch.meta), A::I(mstride as i32), A::I(p0 as i32), A::I(n as i32)])?;
                } else {
                    let wsc = 1.0 / ((id * ih) as f32).sqrt();
                    self.launch("n5_lnorm_b", n as u32, 1024, 0, &[A::P(ch.x), A::P(iqn.0), A::P(iqn.1), A::P(ch.lnx), A::I(c.n_embd as i32), A::F(c.ln_eps)])?;
                    self.gemm(iq, ch.lnx, ch.iqv, n)?;
                    self.gemm(iproj, ch.x, ch.iw, n)?;
                    self.launch3(
                        "n5_idx_score_b",
                        (16, n as u32, 1),
                        256,
                        0,
                        &[A::P(ch.iqv), A::P(ch.iw), A::I(iproj.rows as i32), A::P(*kidx), A::P(ch.score), A::I(self.max_ctx as i32), A::I(p0 as i32), A::I(ih as i32), A::I(id as i32), A::F(wsc)],
                    )?;
                    self.launch(
                        "n5_idx_select_b",
                        n as u32,
                        1024,
                        0,
                        &[A::P(ch.score), A::I(self.max_ctx as i32), A::I(p0 as i32), A::I(c.idx_topk as i32), A::I(0), A::P(ch.meta), A::I(mstride as i32)],
                    )?;
                }
                self.launch3(
                    "n5_attn_b",
                    (c.n_head as u32, n as u32, 1),
                    256,
                    0,
                    &[A::P(ch.proj), A::I(stride as i32), A::P(*kc), A::P(*vc), A::P(ch.meta), A::I(mstride as i32), A::P(ch.ao), A::I(c.n_head as i32), A::F(1.0 / (c.head_dim as f32).sqrt()), A::P(*kq)],
                )?;
                self.gemm(o, ch.ao, ch.y, n)
            }
        }
    }

    fn ffn_b(&mut self, ch: &Chunk, il: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, k) = (c.n_embd, c.n_expert_used);
        match &self.layers[il].ffn {
            FfnG::None => Ok(()),
            FfnG::Dense { up, down } => {
                self.gemm(up, ch.x, ch.ffu, n)?;
                self.relu_sqr_b(ch.ffu, n * up.rows)?;
                self.gemm(down, ch.ffu, ch.y, n)
            }
            FfnG::Moe { router, bias, ld, up_sh, down_sh, .. } => {
                self.gemm(router, ch.routed, ch.rl, n)?;
                self.launch(
                    "n5_topk_b",
                    n as u32,
                    (c.n_expert.div_ceil(32) * 32) as u32,
                    0,
                    &[A::P(ch.rl), A::P(*bias), A::I(c.n_expert as i32), A::I(k as i32), A::I(c.bias_on_logits as i32), A::I(c.w_norm as i32), A::F(c.w_scale), A::P(ch.ids), A::P(ch.wts)],
                )?;
                let cs = self.stream.cu_stream();
                unsafe { sys::cuMemcpyDtoHAsync_v2(ch.ids_h as *mut std::ffi::c_void, ch.ids, 4 * n * k, cs) }.result()?;
                unsafe { sys::cuEventRecord(ch.ev_ids, cs) }.result()?;
                // the work that does not need the picks runs while the host routes
                self.gemm(ld, ch.routed, ch.lat, n)?;
                self.gemm(up_sh, ch.x, ch.shu, n)?;
                self.relu_sqr_b(ch.shu, n * up_sh.rows)?;
                self.gemm(down_sh, ch.shu, ch.shy, n)?;
                self.lora_b(il, 2, ch.shu, ch.shy, n)?;
                self.route_chunk(ch, il, n)?;
                let FfnG::Moe { lu, rnorm, .. } = &self.layers[il].ffn else { unreachable!() };
                self.launch("n5_moe_comb_b", n as u32, 256, 0, &[A::P(ch.ed), A::P(ch.wts), A::P(*rnorm), A::P(ch.lat2), A::I(c.latent as i32), A::I(k as i32), A::F(c.eps)])?;
                self.gemm(lu, ch.lat2, ch.y, n)?;
                self.lora_b(il, 1, ch.lat2, ch.y, n)?;
                self.launch("n5_add_b", (n * d).div_ceil(256) as u32, 256, 0, &[A::P(ch.y), A::P(ch.shy), A::L((n * d) as i64)])
            }
        }
    }

    /// The routed experts of a chunk in MoE layer il: read the picks, take a VRAM slot for every expert picked
    /// that is not there (the cache's oldest), group the assignments by expert and run the expert GEMMs, the hits
    /// first and then the misses in groups of g as their copies land.
    fn route_chunk(&mut self, ch: &Chunk, il: usize, n: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        unsafe { sys::cuEventSynchronize(ch.ev_ids) }.result()?;
        self.ex.wait_s += t0.elapsed().as_secs_f64();
        let FfnG::Moe { up, down, moe, .. } = &self.layers[il].ffn else { unreachable!() };
        let (up, down, moe) = (*up, *down, *moe);
        let p0 = self.pos;
        let ex = &mut self.ex;
        let (k, ne) = (ex.k, ex.ne);
        let na = n * k;
        let ids: Vec<usize> = (0..na).map(|a| unsafe { *ch.ids_h.add(a) } as usize).collect();
        if let Some(i) = ids.iter().position(|&e| e >= ne) {
            bail!("expert id {} out of range", ids[i]);
        }
        if let Some(w) = ex.trace.as_mut() {
            use std::io::Write;
            for t in 0..n {
                writeln!(w, "{} {moe} {}", p0 + t, ids[t * k..(t + 1) * k].iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" "))?;
            }
        }
        let mut per: Vec<Vec<i32>> = vec![Vec::new(); ne];
        for (a, &e) in ids.iter().enumerate() {
            per[e].push(a as i32);
            ex.count[moe * ne + e] += 1;
        }
        ex.picks += na as u64;
        ex.tick += 1;
        let tick = ex.tick;
        let used: Vec<usize> = (0..ne).filter(|&e| !per[e].is_empty()).collect();
        // (expert, VRAM address): the hits, then the misses
        let mut order: Vec<(usize, u64)> = Vec::with_capacity(used.len());
        for &e in &used {
            let g = moe * ne + e;
            if ex.loc[g] >= 0 {
                let sl = ex.loc[g] as usize;
                ex.age[sl] = tick;
                order.push((e, ex.slot_addr[sl]));
            }
        }
        let n_hit = order.len();
        for &e in &used {
            let g = moe * ne + e;
            if ex.loc[g] >= 0 {
                continue;
            }
            let sl = (0..ex.age.len()).min_by_key(|&i| (ex.age[i], i)).unwrap();
            if ex.age[sl] == tick {
                bail!("expert cache: no free slot");
            }
            if ex.owner[sl] >= 0 {
                ex.loc[ex.owner[sl] as usize] = -1;
            }
            ex.owner[sl] = g as i64;
            ex.loc[g] = sl as i32;
            ex.age[sl] = tick;
            ex.misses += 1;
            order.push((e, ex.slot_addr[sl]));
        }
        // the tables: addresses and offsets in the order above, the assignments grouped by expert
        let mut na_done = 0usize;
        for (i, &(e, a)) in order.iter().enumerate() {
            unsafe {
                *ch.addr_h.add(i) = a;
                *ch.off_h.add(i) = na_done as i32;
                for (j, &x) in per[e].iter().enumerate() {
                    *ch.alist_h.add(na_done + j) = x;
                }
            }
            na_done += per[e].len();
        }
        unsafe { *ch.off_h.add(order.len()) = na_done as i32 };
        let cs = self.stream.cu_stream();
        let nu = order.len();
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(ch.addr, ch.addr_h as *const std::ffi::c_void, 8 * nu, cs).result()?;
            sys::cuMemcpyHtoDAsync_v2(ch.off, ch.off_h as *const std::ffi::c_void, 4 * (nu + 1), cs).result()?;
            sys::cuMemcpyHtoDAsync_v2(ch.alist, ch.alist_h as *const std::ffi::c_void, 4 * na, cs).result()?;
        }
        let (ub, db) = (ex.up_bytes, ex.down_bytes);
        let block = ub + db;
        let (src_up, src_down) = ex.src[moe];
        let maxc = |z0: usize, z1: usize| order[z0..z1].iter().map(|&(e, _)| per[e].len()).max().unwrap_or(0);
        let gemms = |z0: usize, z1: usize| -> Result<()> {
            if z1 <= z0 {
                return Ok(());
            }
            let gy = maxc(z0, z1).div_ceil(64) as u32;
            let z = (z1 - z0) as u32;
            self.launch3(
                "n5_gemm_mxfp4",
                (up.rows.div_ceil(128) as u32, gy, z),
                256,
                0,
                &[A::P(ch.addr + 8 * z0 as u64), A::L(0), A::I(up.row_bytes as i32), A::I(up.rows as i32), A::I(up.cols as i32), A::P(ch.lat), A::I(k as i32), A::P(ch.eu), A::P(ch.alist), A::P(ch.off + 4 * z0 as u64), A::I(1)],
            )?;
            self.launch3(
                "n5_gemm_mxfp4",
                (down.rows.div_ceil(128) as u32, gy, z),
                256,
                0,
                &[A::P(ch.addr + 8 * z0 as u64), A::L(ub as i64), A::I(down.row_bytes as i32), A::I(down.rows as i32), A::I(down.cols as i32), A::P(ch.eu), A::I(1), A::P(ch.ed), A::P(ch.alist), A::P(ch.off + 4 * z0 as u64), A::I(0)],
            )
        };
        gemms(0, n_hit)?;
        let mut pend = self.ch_pend;
        for (gi, z0) in (n_hit..nu).step_by(ch.g).enumerate() {
            let z1 = (z0 + ch.g).min(nu);
            let half = gi % 2;
            if pend[half] {
                unsafe { sys::cuEventSynchronize(ch.ev[half]) }.result()?;
            }
            let base = ch.stage_h as u64 + (half * ch.g * block) as u64;
            {
                use rayon::prelude::*;
                order[z0..z1].par_iter().enumerate().for_each(|(i, &(e, _))| {
                    let dst = (base + (i * block) as u64) as *mut u8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_up[e * ub..].as_ptr(), dst, ub);
                        std::ptr::copy_nonoverlapping(src_down[e * db..].as_ptr(), dst.add(ub), db);
                    }
                });
            }
            for (i, &(_, a)) in order[z0..z1].iter().enumerate() {
                unsafe { sys::cuMemcpyHtoDAsync_v2(a, (base + (i * block) as u64) as *const std::ffi::c_void, block, cs) }.result()?;
            }
            unsafe { sys::cuEventRecord(ch.ev[half], cs) }.result()?;
            pend[half] = true;
            gemms(z0, z1)?;
        }
        self.ch_pend = pend;
        self.ex.route_s += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

/// Checkpoints: the state at a position in host memory (qwen4_gpu.rs `Snap`, the same format), the recurrent part
/// (DeltaProduct states, conv histories) and, taken with `kv`, the KV rows and indexer keys before the position.
impl Engine<'_> {
    /// The tokens the engine has read, in order.
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// The device regions of the KV rows before `pos`, in a fixed order: (address, bytes).
    fn kv_regions(&self, pos: usize) -> Vec<(u64, usize)> {
        let c = &self.m.cfg;
        let (hd, g) = (c.head_dim, c.head_dim / 32);
        let mut v = Vec::new();
        for l in &self.layers {
            let Mx::Attn { kc, vc, kidx, slot, .. } = &l.mx else { continue };
            match self.kv_parts.get(*slot) {
                None => {
                    v.push((*kc, pos * hd * 2));
                    v.push((*vc, pos * hd * 2));
                }
                Some(&(d, r8, c4)) => {
                    if c4 > 0 {
                        for isv in 0..2 {
                            v.push((d[4 + isv], pos * hd / 2));
                            v.push((d[6 + isv], pos * g * 2));
                        }
                    }
                    if r8 > 0 {
                        let n = pos.min(r8);
                        for isv in 0..2 {
                            v.push((d[isv], n * hd));
                            v.push((d[2 + isv], n * g * 2));
                        }
                        v.push((d[8], n * 4));
                    }
                }
            }
            v.push((*kidx, pos * c.idx_dim * 4));
        }
        v
    }

    /// Bytes of a snapshot with its KV at `pos`.
    pub fn snapshot_bytes(&self, pos: usize) -> usize {
        self.state.iter().map(|s| s.1).sum::<usize>() + self.kv_regions(pos).iter().map(|r| r.1).sum::<usize>()
    }

    /// Copy the state to host memory; `kv`: with the KV rows before the position.
    pub fn snapshot(&self, kv: bool) -> Result<crate::qwen4::gpu::Snap> {
        self.stream.synchronize()?;
        let read = |regions: &[(u64, usize)]| -> Result<Vec<u8>> {
            let n: usize = regions.iter().map(|s| s.1).sum();
            let mut data = vec![0u8; n];
            let mut o = 0;
            for &(p, b) in regions {
                if b > 0 {
                    unsafe { result::memcpy_dtoh_sync(&mut data[o..o + b], p) }?;
                }
                o += b;
            }
            Ok(data)
        };
        let data = read(&self.state)?;
        let kv = if kv { read(&self.kv_regions(self.pos))? } else { Vec::new() };
        Ok(crate::qwen4::gpu::Snap { pos: self.pos, toks: self.toks.clone(), data, kv })
    }

    /// Go back to a snapshot. Without its KV the engine must still hold the snapshot's tokens in its rows.
    pub fn restore(&mut self, s: &crate::qwen4::gpu::Snap) -> Result<()> {
        let holds = self.toks.len() >= s.pos && self.toks[..s.pos] == s.toks[..];
        if s.toks.len() != s.pos || s.pos > self.max_ctx || (!holds && !s.has_kv()) {
            bail!("snapshot at {} does not match the engine", s.pos);
        }
        self.stream.synchronize()?;
        let write = |regions: &[(u64, usize)], data: &[u8]| -> Result<()> {
            let n: usize = regions.iter().map(|s| s.1).sum();
            if n != data.len() {
                bail!("snapshot of another layout ({} bytes, {n} expected)", data.len());
            }
            let mut o = 0;
            for &(p, b) in regions {
                if b > 0 {
                    unsafe { result::memcpy_htod_sync(p, &data[o..o + b]) }?;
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
    /// The kernels compile with NVRTC (no GPU needed). Skipped when libnvrtc cannot be loaded, as for Qwen4.
    #[test]
    fn mistral5_kernels_compile() {
        crate::gpu::setup_cuda_path();
        match std::panic::catch_unwind(super::compile) {
            Ok(r) => assert!(r.expect("NVRTC compile").to_src().contains("gemv_mxfp4")),
            Err(_) => eprintln!("libnvrtc not found: skipped"),
        }
    }
}
