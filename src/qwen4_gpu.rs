//! CUDA decode path of Qwen4 (GGUF arch `qwen4exp`), one token per forward, checked against the CPU reference in
//! qwen4.rs (its parent module, whose weights and helpers it reads).
//!
//! First version, written for correctness: every step is one kernel of kernels_qwen4.cu or one GEMV of kernels.cu,
//! launched one after the other on one stream; no CUDA graph, no batched prompt reading (the prompt is read one token
//! at a time). Weights stay in their GGUF block layout. The experts of as many layers as fit go to VRAM, the others
//! stay in pinned host memory that the kernels read over PCIe. The PLE n-gram rows are gathered on the CPU from the
//! memory-mapped table (16 rows of 72 bytes per token) and uploaded.

use super::{Hc, Mixer, Model};
use crate::gguf::GgmlType;
use crate::model::W;
use anyhow::{Context, Result, bail};
use cudarc::driver::{CudaContext, CudaFunction, CudaGraph, CudaStream, LaunchConfig, PushKernelArg, result, sys};
use std::collections::HashMap;
use std::sync::Arc;

const KERNELS: &str = include_str!("kernels.cu");
const KERNELS_QWEN4: &str = include_str!("kernels_qwen4.cu");
const KERNELS5: &str = include_str!("kernels5.cu");

/// The NVRTC source of this path: the shared lookup tables, the dequantizers and GEMVs of Inkling, the Qwen4 kernels.
pub fn source() -> String {
    // from kernels5.cu only the tiled GEMM and moe_sort (the rest needs other files of Inkling)
    let k5 = KERNELS5;
    let cut = |from: &str, to: &str| -> &str {
        let i = k5.find(from).expect("kernels5.cu marker");
        let j = i + k5[i..].find(to).expect("kernels5.cu marker");
        &k5[i..j]
    };
    let gemm = cut("#define GBM 128", "// causal short convolution over a chunk");
    let sort = cut("extern \"C\" __global__ void moe_sort(", "// h[a][i] = situ(");
    format!("{}\n{}\n{}\n{}\n{}", crate::gpu::tables_cuda(), KERNELS.trim_start_matches('\u{feff}'), gemm, sort, KERNELS_QWEN4)
}

/// Compiles the kernels (no GPU needed: NVRTC only).
pub fn compile() -> Result<cudarc::nvrtc::Ptx> {
    cudarc::nvrtc::compile_ptx_with_opts(source(), cudarc::nvrtc::CompileOptions { arch: Some("compute_120"), ..Default::default() })
        .map_err(|e| anyhow::anyhow!("NVRTC: {e:?}"))
}

const FUNCS: &[&str] = &[
    "gemv_f32", "gemv_f16", "gemv_bf16", "gemv_q8_0", "gemv_q4_k", "gemv_q5_k", "gemv_q6_k", "gemv_iq4_nl", "gemv_iq4_xs", "gemv_iq3_xxs", "gemv_iq3_s",
    "q4_embed", "q4_gnorm", "q4_hc_lo", "q4_hc_mixed", "q4_hc_down", "q4_hc_mixed_n", "q4_gemv2_q8_0", "q4_gemv2_q4_k", "q4_gemv2_q5_k",
    "q4_gemv2_q6_k", "q4_gemv2_iq4_nl", "q4_gemv2_iq4_xs", "q4_gemv2_iq3_xxs", "q4_gemv2_iq3_s", "q4_hc_combine", "q4_gdn_conv", "q4_gdn_step", "q4_qk_post",
    "q4_qsa_pool", "q4_qsa_score", "q4_attn", "q4_topk", "q4_swiglu", "q4_moe_out", "q4_ple_gate", "q4_ple_gated",
    "q4_ple_conv", "q4_lora", "q4_lora_moe", "q4_lru", "q4_swap", "q4_count", "q4_qsa_select",
    // prompt reading in chunks
    "gemm_f32", "gemm_f16", "gemm_bf16", "gemm_q8_0", "gemm_q4_k", "gemm_q5_k", "gemm_q6_k", "gemm_iq4_nl", "gemm_iq4_xs", "gemm_iq3_xxs", "gemm_iq3_s",
    "moe_sort", "q4_embed_b", "q4_gnorm_b", "q4_hc_lo_b", "q4_hc_mixed_b", "q4_hc_combine_b", "q4_gdn_conv_b", "q4_gdn_scan",
    "q4_qk_post_b", "q4_qsa_pool_b", "q4_qsa_score_b", "q4_qsa_select_b", "q4_attn_b", "q4_topk_b", "q4_moe_out_b",
    "q4_ple_gate_b", "q4_ple_gated_b", "q4_ple_conv_b", "q4_lora_b", "q4_lora_moe_b",
];

fn type_code(t: GgmlType) -> Result<i32> {
    Ok(match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::BF16 => 2,
        GgmlType::Q8_0 => 3,
        GgmlType::Q4_K => 4,
        GgmlType::Q5_K => 5,
        GgmlType::Q6_K => 6,
        GgmlType::IQ4_NL => 11,
        GgmlType::IQ3_XXS => 10,
        GgmlType::IQ4_XS => 15,
        GgmlType::IQ3_S => 16,
        t => bail!("Qwen4 GPU path: no kernel for weight type {t:?}"),
    })
}

/// A weight on the device: `ptr` (VRAM, or the device address of mapped pinned host memory), bytes between the
/// matrices of an expert tensor in `ms` (0 for a plain matrix).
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
    /// pinned host memory mapped into the device address space, filled with `data`; returns the device address
    fn mapped(&mut self, data: &[u8]) -> Result<u64> {
        let h = unsafe { result::malloc_host(data.len(), 0x02 /* CU_MEMHOSTALLOC_DEVICEMAP */) }? as *mut u8;
        self.list.push((h as u64, true));
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), h, data.len()) };
        let mut d: sys::CUdeviceptr = 0;
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, h as *mut std::ffi::c_void, 0) }.result()?;
        self.host += data.len();
        Ok(d)
    }
    fn w(&mut self, w: &W, host: bool) -> Result<T> {
        type_code(w.ty)?;
        let ms = w.rows * w.row_bytes;
        let ptr = if host { self.mapped(w.data)? } else { self.up(w.data)? };
        Ok(T { ptr, ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, ms: if w.data.len() > ms { ms as i64 } else { 0 } })
    }
    /// an f32 vector used as a 1-row matrix
    fn row(&mut self, v: &[f32]) -> Result<T> {
        Ok(T { ptr: self.up_f32(v)?, ty: GgmlType::F32, rows: 1, cols: v.len(), row_bytes: v.len() * 4, ms: 0 })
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

/// A layer's LoRA on the device (qwen4_lora.rs): the mixer output (A, B) and the FFN (A shared, A experts, B)
#[derive(Default)]
struct LoraG {
    mix: Option<(u64, u64)>,
    ffn: Option<(u64, u64, u64)>,
}

struct LG {
    lora: LoraG,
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

/// Work buffers (device addresses), sized for the largest use.
struct Bufs {
    /// q4_hc_down: partial dots, sums of squares, scales; and its done counter
    hcp: u64,
    hc_done: u64,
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
    /// the step's parameters [pos, token, -, -] then the PLE rows, filled from `hp` before each step
    par: u64,
    ple_emb: u64,
    /// QSA: this token's raw indexer key, [cells used, number of cells]
    kr: u64,
    meta: u64,
    pk: u64,
    pv: u64,
    pq: u64,
    pg: u64,
    pgated: u64,
    pn: u64,
    logits: u64,
}

/// Work buffers of the prompt reading, for chunks of up to `t` tokens ([token][...] each).
struct Cb {
    t: usize,
    toks: u64,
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
    eg: u64,
    eu: u64,
    eh: u64,
    ed: u64,
    shg: u64,
    shu: u64,
    shh: u64,
    shy: u64,
    sg: u64,
    ple: u64,
    pk: u64,
    pv: u64,
    pq: u64,
    pg: u64,
    pgated: u64,
    pn: u64,
}

pub struct Engine<'m> {
    m: &'m Model,
    /// first, so that it is freed while the context is alive (fields drop in order)
    mem: Mem,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    f: HashMap<&'static str, CudaFunction>,
    layers: Vec<LG>,
    embd: T,
    head: HcG,
    output: T,
    b: Bufs,
    max_ctx: usize,
    pub pos: usize,
    toks: Vec<u32>,
    dense: bool,
    /// device int: the LoRA acts (1) or not (0); its rank
    lora_on: u64,
    lora_rank: usize,
    /// bytes of state to clear on reset: (address, bytes)
    state: Vec<(u64, usize)>,
    /// the KV rows of the full-attention layers, for the snapshots that carry them
    kv_rows: Vec<KvRows>,
    pub vram_bytes: usize,
    pub host_bytes: usize,
    pub host_expert_layers: usize,
    lru: Option<Lru>,
    cb: Cb,
    /// device counters of the picks (INKWELL_Q4_COUNT), 0 when off
    counts: u64,
    /// pinned host copy of the step's parameters (Bufs::par)
    hp: *mut u8,
    /// the step as one CUDA graph, captured at the first step (INKWELL_NO_GRAPH=1: launched kernel by kernel)
    graph: Option<CudaGraph>,
    no_graph: bool,
    /// hc_mix in fewer launches (INKWELL_Q4_HC_FUSED=0: kernel by kernel)
    hc_fused: bool,
    /// gate, up and swiglu of the experts in one launch (INKWELL_Q4_FFN_FUSED=0: three)
    ffn_fused: bool,
    /// INKWELL_Q4_PROF=1 with INKWELL_NO_GRAPH=1: seconds of each part of the decode steps (embed, hc, delta net,
    /// attention, moe, head, PLE), with a synchronization after each
    dprof: std::cell::RefCell<Option<(std::time::Instant, [f64; 7])>>,
}

/// The quantized KV of one full-attention layer: buffers and the Q4KV struct the kernels read (kernels_qwen4.cu).
fn kv_quant(mem: &mut Mem, r8: usize, c4: usize, nkv: usize, hd: usize) -> Result<(u64, [u64; 9])> {
    let g = hd / 32;
    let mut d = [0u64; 9];
    for isv in 0..2 {
        if r8 > 0 {
            d[isv] = mem.dev(r8 * nkv * hd)?;
            d[2 + isv] = mem.dev(r8 * nkv * g * 2)?;
        }
        if c4 > 0 {
            d[4 + isv] = mem.dev(c4 * nkv * hd / 2)?;
            d[6 + isv] = mem.dev(c4 * nkv * g * 2)?;
        }
    }
    if r8 > 0 {
        // no ring row holds a position yet
        d[8] = mem.dev(r8 * 4)?;
        unsafe { result::memset_d8_sync(d[8], 0xff, r8 * 4) }?;
    }
    let mut bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
    for v in [r8 as i32, c4 as i32, nkv as i32, 0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok((mem.up(&bytes)?, d))
}

/// Where the rows of one full-attention layer live, for the snapshots that carry the KV: regions indexed by
/// position (bytes per row), the 8-bit ring (rows by slot), the pooled QSA keys (bytes per block).
struct KvRows {
    by_pos: Vec<(u64, usize)>,
    ring: Vec<(u64, usize)>,
    r8: usize,
    pooled: (u64, usize),
}

/// floats of PLE rows per token at most
const PLE_MAX: usize = 4096;

/// The expert cache (kernels_qwen4.cu q4_lru): device state and sizes.
struct Lru {
    loc: u64,
    owner: u64,
    age: u64,
    slot_cls: u64,
    g_cls: u64,
    slot_addr: u64,
    host_addr: u64,
    tabs: u64,
    cls: u64,
    tick: u64,
    swaps: u64,
    stats: u64,
    n_slots: usize,
    n_host: usize,
    /// swaps on (INKWELL_Q4_NO_LRU=1: the placement of the profile stays fixed)
    on: bool,
    source: String,
    /// host side, for the prompt reading: device addresses of the slots and places, CPU addresses of the places,
    /// per layer the bytes of the three parts of an expert and the device addresses of its three tables
    slot_addr_h: Vec<u64>,
    host_addr_h: Vec<u64>,
    host_cpu: Vec<u64>,
    sizes: Vec<[usize; 3]>,
    tabs_h: Vec<u64>,
    /// staging of the prompt reading: VRAM for `stage_n` experts of the largest block (the experts in RAM a chunk
    /// uses are copied there by DMA instead of being read over PCIe by the GEMMs)
    stage: u64,
    stage_n: usize,
    stage_blk: usize,
}

/// The profile of the picks shipped with Inkwell for Qwen4 (profiles/qwen4-35b-a3b-experts.json).
const Q4_PROFILE: &str = include_str!("../profiles/qwen4-35b-a3b-experts.json");

/// Puts every expert of every layer, as one block [gate | up | down], in a VRAM slot or in pinned host memory: the
/// most picked experts of the profile (per byte) in VRAM while it lasts (`reserve` kept free), the others in RAM.
/// The expert tensors of the layers become address tables (ms = -1). Returns the cache state.
fn place_experts(mem: &mut Mem, ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, m: &Model, layers: &mut [LG], reserve: usize) -> Result<Option<Lru>> {
    let c = &m.cfg;
    let ne = c.n_expert;
    let nl = c.n_layer;
    let n_g = nl * ne;
    // the profile: INKWELL_Q4_PROFILE=<file> or off (no profile: the first layers first, as the split by layers)
    let (prof, source): (Option<Vec<Vec<f64>>>, String) = match std::env::var("INKWELL_Q4_PROFILE") {
        Ok(v) if v == "off" || v == "0" => (None, "off".into()),
        Ok(p) => (crate::experts::parse(&std::fs::read_to_string(&p).with_context(|| p.clone())?, nl, ne)?, p),
        Err(_) => (crate::experts::parse(Q4_PROFILE, nl, ne).ok().flatten(), "built-in".into()),
    };
    let share = |g: usize| -> f64 {
        match &prof {
            Some(p) => {
                let row = &p[g / ne];
                let tot: f64 = row.iter().sum::<f64>().max(1e-30);
                row[g % ne] / tot
            }
            None => (nl - g / ne) as f64,
        }
    };
    // size classes: (gate, up, down) bytes of one expert
    let mut classes: Vec<[usize; 3]> = Vec::new();
    let mut g_cls = vec![0i32; n_g];
    let mut sizes = vec![[0usize; 3]; nl];
    for (il, l) in m.layers.iter().enumerate() {
        let s = [l.gate_exps.data.len() / ne, l.up_exps.data.len() / ne, l.down_exps.data.len() / ne];
        if s.iter().any(|x| x % 16 != 0) || l.gate_exps.data.len() % ne != 0 {
            bail!("layer {il}: expert parts not a multiple of 16 bytes");
        }
        sizes[il] = s;
        let ci = classes.iter().position(|x| *x == s).unwrap_or_else(|| {
            classes.push(s);
            classes.len() - 1
        });
        for e in 0..ne {
            g_cls[il * ne + e] = ci as i32;
        }
    }
    let block = |g: usize| sizes[g / ne].iter().sum::<usize>();
    // VRAM order: the most picked per byte first
    let mut order: Vec<usize> = (0..n_g).collect();
    order.sort_by(|&a, &b| (share(b) / block(b) as f64).total_cmp(&(share(a) / block(a) as f64)).then(a.cmp(&b)));
    // the staging buffer of the prompt reading (INKWELL_Q4_STAGE experts, default 128; 0: the GEMMs read RAM)
    let stage_blk = (0..nl).map(|il| sizes[il].iter().sum::<usize>()).max().unwrap_or(0);
    let stage_n: usize = std::env::var("INKWELL_Q4_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let stage = if stage_n > 0 { mem.dev(stage_n * stage_blk)? } else { 0 };
    let free = ctx.mem_get_info()?.0;
    // the tables, the counters and the cache state: a few MB, taken from the budget too
    let mut budget = free.saturating_sub(reserve + (16 << 20));
    let mut in_vram = vec![false; n_g];
    for &g in &order {
        let b = block(g);
        if b > budget {
            break;
        }
        budget -= b;
        in_vram[g] = true;
    }
    let src = |g: usize, part: usize| -> &[u8] {
        let (il, e) = (g / ne, g % ne);
        let l = &m.layers[il];
        let w = [&l.gate_exps, &l.up_exps, &l.down_exps][part];
        let n = sizes[il][part];
        &w.data[e * n..(e + 1) * n]
    };
    // slots: VRAM in pieces of up to 64 blocks; places: pinned host memory, same
    let (mut slot_addr, mut owner, mut slot_cls, mut slot_age_share) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut host_addr = Vec::new();
    let mut host_cpu = Vec::new();
    let mut loc = vec![0i32; n_g];
    let mut addr = vec![0u64; n_g];
    for want_vram in [true, false] {
        let gs: Vec<usize> = (0..n_g).filter(|&g| in_vram[g] == want_vram).collect();
        for piece in gs.chunks(64) {
            let total: usize = piece.iter().map(|&g| block(g)).sum();
            let (base, hbase) = if want_vram {
                (mem.dev(total)?, 0u64)
            } else {
                let h = unsafe { result::malloc_host(total, 0x02) }? as *mut u8;
                mem.list.push((h as u64, true));
                mem.host += total;
                let mut d: sys::CUdeviceptr = 0;
                unsafe { sys::cuMemHostGetDevicePointer_v2(&mut d, h as *mut std::ffi::c_void, 0) }.result()?;
                (d, h as u64)
            };
            let mut off = 0usize;
            for &g in piece {
                let mut o2 = 0usize;
                for part in 0..3 {
                    let s = src(g, part);
                    if want_vram {
                        unsafe { result::memcpy_htod_sync(base + (off + o2) as u64, s) }?;
                    } else {
                        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), (hbase as *mut u8).add(off + o2), s.len()) };
                    }
                    o2 += s.len();
                }
                let a = base + off as u64;
                addr[g] = a;
                if want_vram {
                    loc[g] = slot_addr.len() as i32;
                    slot_addr.push(a);
                    owner.push(g as i32);
                    slot_cls.push(g_cls[g]);
                    slot_age_share.push(share(g));
                } else {
                    loc[g] = -(host_addr.len() as i32) - 1;
                    host_addr.push(a);
                    host_cpu.push(hbase + off as u64);
                }
                off += block(g);
            }
        }
    }
    // the address tables of the three expert tensors of every layer
    let mut tabs = vec![0u64; 3 * nl];
    for il in 0..nl {
        let l = &m.layers[il];
        for (part, w) in [&l.gate_exps, &l.up_exps, &l.down_exps].into_iter().enumerate() {
            let off: usize = sizes[il][..part].iter().sum();
            let tab: Vec<u64> = (0..ne).map(|e| addr[il * ne + e] + off as u64).collect();
            let p = mem.dev(ne * 8)?;
            unsafe { result::memcpy_htod_sync(p, &tab) }?;
            tabs[3 * il + part] = p;
            let t = T { ptr: p, ty: w.ty, rows: w.rows, cols: w.cols, row_bytes: w.row_bytes, ms: -1 };
            type_code(w.ty)?;
            match part {
                0 => layers[il].gate_exps = t,
                1 => layers[il].up_exps = t,
                _ => layers[il].down_exps = t,
            }
        }
    }
    let n_slots = slot_addr.len();
    let n_host = host_addr.len();
    // initial ages: the least picked of the profile are the oldest, the first to leave
    let mut ord: Vec<usize> = (0..n_slots).collect();
    ord.sort_by(|&a, &b| slot_age_share[a].total_cmp(&slot_age_share[b]).then(a.cmp(&b)));
    let mut age = vec![0u32; n_slots];
    for (r, &s) in ord.iter().enumerate() {
        age[s] = r as u32 + 1;
    }
    let cls: Vec<u32> = classes.iter().flat_map(|s| [((s[0] + s[1] + s[2]) / 16) as u32, s[0] as u32, (s[0] + s[1]) as u32]).collect();
    let up = |mem: &mut Mem, bytes: &[u8]| mem.up(bytes);
    let b32 = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let bu32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let b64 = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let _ = stream;
    let lr = Lru {
        loc: up(mem, &b32(&loc))?,
        owner: up(mem, &b32(&owner))?,
        age: up(mem, &bu32(&age))?,
        slot_cls: up(mem, &b32(&slot_cls))?,
        g_cls: up(mem, &b32(&g_cls))?,
        slot_addr: up(mem, &b64(&slot_addr))?,
        host_addr: up(mem, &b64(&host_addr))?,
        tabs: up(mem, &b64(&tabs))?,
        cls: up(mem, &bu32(&cls))?,
        tick: up(mem, &bu32(&[n_slots as u32 + 1]))?,
        swaps: mem.dev(512)?,
        stats: mem.dev(32)?,
        n_slots,
        n_host,
        on: n_host > 0 && n_slots > 0 && std::env::var_os("INKWELL_Q4_NO_LRU").is_none(),
        source,
        slot_addr_h: slot_addr.clone(),
        host_addr_h: host_addr.clone(),
        host_cpu,
        sizes: sizes.clone(),
        tabs_h: tabs.clone(),
        stage,
        stage_n,
        stage_blk,
    };
    Ok(Some(lr))
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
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
        if c.head_dim != 256 || c.d_state != 128 || c.idx_dim > 128 || c.idx_heads > 4 || c.n_expert > 1024 || c.n_expert % 32 != 0 || c.n_rot > c.head_dim {
            bail!("Qwen4 GPU path: unsupported shape (head_dim {}, d_state {}, indexer {}x{}, experts {})", c.head_dim, c.d_state, c.idx_heads, c.idx_dim, c.n_expert);
        }
        let (d, hc) = (c.n_embd, c.hc);
        let hd = hc * d;
        let mut mem = Mem { list: Vec::new(), vram: 0, host: 0 };
        let mut state = Vec::new();
        let hcg = |mem: &mut Mem, h: &Hc| -> Result<HcG> { Ok(HcG { norm: mem.up_f32(&h.norm)?, down: mem.w(&h.down_inject, false)?, up: mem.w(&h.up, false)? }) };
        // everything but the experts first, then the experts layer by layer while VRAM lasts
        let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
        let kvd = c.n_head_kv * c.head_dim;
        // the KV of the full-attention layers (INKWELL_KV): f16, or the 8-bit ring of r8 positions and/or the
        // 4-bit store of c4 (kernels_qwen4.cu Q4KV)
        let kv_mode = crate::gpu::KvMode::from_env();
        let kvq: Option<(usize, usize)> = match kv_mode {
            crate::gpu::KvMode::F16 => None,
            crate::gpu::KvMode::Q8 => Some((max_ctx, 0)),
            crate::gpu::KvMode::Q4 => Some((0, max_ctx)),
            crate::gpu::KvMode::Mix(n) if n >= max_ctx => Some((max_ctx, 0)),
            crate::gpu::KvMode::Mix(n) => Some((n, max_ctx)),
        };
        let ple_hist = (c.ple_kernel - 1) * c.ple_ngram;
        let mut kv_rows: Vec<KvRows> = Vec::new();
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in &m.layers {
            let ple = match &l.ple {
                Some(p) => {
                    let ring = mem.dev(ple_hist * hd * 4)?;
                    state.push((ring, ple_hist * hd * 4));
                    Some(PleG {
                        key: mem.w(&p.key, false)?,
                        value: mem.w(&p.value, false)?,
                        norm_key: mem.up_f32(&p.norm_key)?,
                        norm_query: mem.up_f32(&p.norm_query)?,
                        norm_conv: mem.up_f32(&p.norm_conv)?,
                        conv: mem.up_f32(&p.conv)?,
                        ring,
                    })
                }
                None => None,
            };
            let mx = match &l.mixer {
                Mixer::Linear { qkv_gate, beta_alpha, a, dt_bias, conv, norm, out } => {
                    let s_bytes = c.v_heads * c.d_state * c.d_state * 4;
                    let h_bytes = (c.n_conv - 1) * channels * 4;
                    let (s, hist) = (mem.dev(s_bytes)?, mem.dev(h_bytes)?);
                    state.push((s, s_bytes));
                    state.push((hist, h_bytes));
                    Mx::Lin {
                        qkvz: mem.w(qkv_gate, false)?,
                        ba: mem.w(beta_alpha, false)?,
                        a: mem.up_f32(a)?,
                        dt_bias: mem.up_f32(dt_bias)?,
                        conv: mem.up_f32(conv)?,
                        norm: mem.up_f32(norm)?,
                        out: mem.w(out, false)?,
                        s,
                        hist,
                    }
                }
                Mixer::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm } => Mx::Full {
                    q: mem.w(q, false)?,
                    k: mem.w(k, false)?,
                    v: mem.w(v, false)?,
                    q_norm: mem.up_f32(q_norm)?,
                    k_norm: mem.up_f32(k_norm)?,
                    o: mem.w(o, false)?,
                    iq: mem.w(iq, false)?,
                    ik: mem.w(ik, false)?,
                    iq_norm: mem.up_f32(iq_norm)?,
                    ik_norm: mem.up_f32(ik_norm)?,
                    kc: mem.dev(if kvq.is_some() { 0 } else { max_ctx * kvd * 2 })?,
                    vc: mem.dev(if kvq.is_some() { 0 } else { max_ctx * kvd * 2 })?,
                    kq: match kvq {
                        Some((r8, c4)) => {
                            let (p, d) = kv_quant(&mut mem, r8, c4, c.n_head_kv, c.head_dim)?;
                            let g = c.head_dim / 32;
                            let mut rows = KvRows { by_pos: Vec::new(), ring: Vec::new(), r8, pooled: (0, 0) };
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
                            kv_rows.push(rows);
                            p
                        }
                        None => 0,
                    },
                    kraw: mem.dev(max_ctx * c.idx_dim * 4)?,
                    pooled: mem.dev((max_ctx / c.qsa_block + 1) * c.idx_dim * 4)?,
                },
            };
            let dummy = T { ptr: 0, ty: GgmlType::F32, rows: 0, cols: 0, row_bytes: 0, ms: 0 };
            layers.push(LG {
                lora: LoraG::default(),
                hca: hcg(&mut mem, &l.hc_attn)?,
                hcf: hcg(&mut mem, &l.hc_ffn)?,
                ple,
                mx,
                router: mem.w(&l.router, false)?,
                gate_exps: dummy,
                up_exps: dummy,
                down_exps: dummy,
                shexp_gate: mem.row(&l.shexp_gate_inp)?,
                gate_shexp: mem.w(&l.gate_shexp, false)?,
                up_shexp: mem.w(&l.up_shexp, false)?,
                down_shexp: mem.w(&l.down_shexp, false)?,
            });
            if let Some(LG { mx: Mx::Full { kc, vc, kq, kraw, pooled, .. }, .. }) = layers.last() {
                if *kq == 0 {
                    kv_rows.push(KvRows { by_pos: vec![(*kc, kvd * 2), (*vc, kvd * 2)], ring: Vec::new(), r8: 0, pooled: (0, 0) });
                }
                let r = kv_rows.last_mut().context("kv rows")?;
                r.by_pos.push((*kraw, c.idx_dim * 4));
                r.pooled = (*pooled, c.idx_dim * 4);
            }
        }
        let embd = mem.w(&m.tok_embd, false)?;
        let head = HcG { norm: mem.up_f32(&m.head_norm)?, down: mem.w(&m.head_down, false)?, up: mem.w(&m.head_up, false)? };
        let output = mem.w(&m.output, false)?;
        let ff = m.layers[0].gate_exps.rows;
        let k = c.n_expert_used;
        let n_blocks = max_ctx / c.qsa_block + 1;
        let f4 = |n: usize| n * 4;
        let mut b = Bufs {
            hcp: mem.dev(f4(4096))?,
            hc_done: mem.dev(16)?,
            res: mem.dev(f4(hd))?,
            xn: mem.dev(f4(hd))?,
            lo: mem.dev(f4(1024))?,
            gate: mem.dev(f4(hd))?,
            x: mem.dev(f4(d))?,
            y: mem.dev(f4(d))?,
            qkvz: mem.dev(f4(2 * channels))?,
            ba: mem.dev(f4(2 * c.v_heads))?,
            mixed: mem.dev(f4(channels))?,
            o: mem.dev(f4(c.v_heads * c.d_state))?,
            qg: mem.dev(f4(2 * c.n_head * c.head_dim))?,
            kk: mem.dev(f4(kvd))?,
            vv: mem.dev(f4(kvd))?,
            q: mem.dev(f4(c.n_head * c.head_dim))?,
            ag: mem.dev(f4(c.n_head * c.head_dim))?,
            ao: mem.dev(f4(c.n_head * c.head_dim))?,
            qv: mem.dev(f4(c.idx_heads * c.idx_dim))?,
            score: mem.dev(f4(n_blocks))?,
            cells: mem.dev(f4(max_ctx + 16))?,
            rl: mem.dev(f4(c.n_expert))?,
            ids: mem.dev(f4(k))?,
            wts: mem.dev(f4(k))?,
            eg: mem.dev(f4(k * ff))?,
            eu: mem.dev(f4(k * ff))?,
            eh: mem.dev(f4(k * ff))?,
            ed: mem.dev(f4(k * d))?,
            shg: mem.dev(f4(ff.max(4096)))?,
            shu: mem.dev(f4(ff.max(4096)))?,
            shh: mem.dev(f4(ff.max(4096)))?,
            shy: mem.dev(f4(d))?,
            sg: mem.dev(f4(16))?,
            par: 0,
            ple_emb: 0,
            kr: mem.dev(f4(c.idx_dim))?,
            meta: mem.dev(f4(4))?,
            pk: mem.dev(f4(hd))?,
            pv: mem.dev(f4(d))?,
            pq: mem.dev(f4(hd))?,
            pg: mem.dev(f4(16))?,
            pgated: mem.dev(f4(hd))?,
            pn: mem.dev(f4(hd))?,
            logits: mem.dev(f4(c.n_vocab))?,
        };
        b.par = mem.dev(16 + f4(PLE_MAX))?;
        b.ple_emb = b.par + 16;
        let hp = unsafe { result::malloc_host(16 + f4(PLE_MAX), 0) }? as *mut u8;
        mem.list.push((hp as u64, true));
        // the LoRA, a few MB
        let lora_on = mem.dev(16)?;
        let mut lora_rank = 0;
        if let Some(lo) = &m.lora {
            lora_rank = lo.rank;
            for (&il, ll) in &lo.layers {
                let lg = &mut layers[il];
                if let Some((a, b)) = &ll.mix {
                    lg.lora.mix = Some((mem.up_f32(a)?, mem.up_f32(b)?));
                }
                if let Some((a_sh, a_ex, b)) = &ll.ffn {
                    lg.lora.ffn = Some((mem.up_f32(a_sh)?, mem.up_f32(a_ex)?, mem.up_f32(b)?));
                }
            }
            unsafe { result::memcpy_htod_sync(lora_on, &[m.lora_on as i32]) }?;
        }
        // the chunk buffers of the prompt reading (INKWELL_Q4_PT tokens, default 512), before the experts take VRAM
        let pt: usize = std::env::var("INKWELL_Q4_PT").ok().and_then(|v| v.parse().ok()).unwrap_or(512).clamp(1, 4096);
        let cb = {
            let t = pt;
            let ple_n = c.ple_per_gram * (c.ple_ngram - 1) * c.ple_head_dim;
            let lo_n = m.layers[0].hc_attn.down_inject.rows.max(m.head_down.rows);
            let fs = m.layers[0].gate_shexp.rows;
            Cb {
                t,
                toks: mem.dev(4 * t)?,
                res: mem.dev(f4(t * hd))?,
                xn: mem.dev(f4(t * hd))?,
                lo: mem.dev(f4(t * lo_n))?,
                lo2: mem.dev(f4(t * lo_n))?,
                gate: mem.dev(f4(t * hd))?,
                x: mem.dev(f4(t * d))?,
                y: mem.dev(f4(t * d))?,
                qkvz: mem.dev(f4(t * (2 * channels).max(m.layers.iter().map(|l| match &l.mixer { Mixer::Linear { qkv_gate, .. } => qkv_gate.rows, _ => 0 }).max().unwrap_or(0))))?,
                ba: mem.dev(f4(t * 2 * c.v_heads))?,
                mixed: mem.dev(f4(t * channels))?,
                o: mem.dev(f4(t * c.v_heads * c.d_state))?,
                qg: mem.dev(f4(t * 2 * c.n_head * c.head_dim))?,
                kk: mem.dev(f4(t * kvd))?,
                vv: mem.dev(f4(t * kvd))?,
                kr: mem.dev(f4(t * c.idx_dim))?,
                q: mem.dev(f4(t * c.n_head * c.head_dim))?,
                ag: mem.dev(f4(t * c.n_head * c.head_dim))?,
                ao: mem.dev(f4(t * c.n_head * c.head_dim))?,
                qv: mem.dev(f4(t * c.idx_heads * c.idx_dim))?,
                score: mem.dev(f4(t * (max_ctx / c.qsa_block + 1)))?,
                cells: mem.dev(4 * t * (c.qsa_budget + c.qsa_block))?,
                meta: mem.dev(8 * t)?,
                rl: mem.dev(f4(t * c.n_expert))?,
                ids: mem.dev(4 * t * c.n_expert_used)?,
                wts: mem.dev(f4(t * c.n_expert_used))?,
                off: mem.dev(4 * (2 * c.n_expert + 2))?,
                alist: mem.dev(4 * t * c.n_expert_used)?,
                eg: mem.dev(f4(t * c.n_expert_used * ff))?,
                eu: mem.dev(f4(t * c.n_expert_used * ff))?,
                eh: mem.dev(f4(t * c.n_expert_used * ff))?,
                ed: mem.dev(f4(t * c.n_expert_used * d))?,
                shg: mem.dev(f4(t * fs))?,
                shu: mem.dev(f4(t * fs))?,
                shh: mem.dev(f4(t * fs))?,
                shy: mem.dev(f4(t * d))?,
                sg: mem.dev(f4(t))?,
                ple: mem.dev(f4(t * ple_n.max(1)))?,
                pk: mem.dev(f4(t * hd))?,
                pv: mem.dev(f4(t * d))?,
                pq: mem.dev(f4(t * hd))?,
                pg: mem.dev(f4(t * hc))?,
                pgated: mem.dev(f4(t * hd))?,
                pn: mem.dev(f4(t * hd))?,
            }
        };
        // the experts: VRAM while it lasts (INKWELL_Q4_RESERVE_MB kept free, default 768), then pinned host memory;
        // INKWELL_Q4_VRAM_EXPERT_LAYERS=N puts the experts of the first N layers in VRAM and the rest in RAM
        let reserve = std::env::var("INKWELL_Q4_RESERVE_MB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(768) << 20;
        let force: Option<usize> = std::env::var("INKWELL_Q4_VRAM_EXPERT_LAYERS").ok().and_then(|s| s.parse().ok());
        let mut host_layers = 0;
        let per_expert = std::env::var("INKWELL_Q4_LAYER_SPLIT").is_err() && force.is_none();
        let mut lru = None;
        if per_expert {
            lru = place_experts(&mut mem, &ctx, &stream, m, &mut layers, reserve)?;
        } else {
            for (il, l) in m.layers.iter().enumerate() {
                let bytes = l.gate_exps.data.len() + l.up_exps.data.len() + l.down_exps.data.len();
                let free = ctx.mem_get_info()?.0;
                let host = match force {
                    Some(n) => il >= n,
                    None => free < bytes + reserve,
                };
                host_layers += host as usize;
                let lg = &mut layers[il];
                lg.gate_exps = mem.w(&l.gate_exps, host)?;
                lg.up_exps = mem.w(&l.up_exps, host)?;
                lg.down_exps = mem.w(&l.down_exps, host)?;
            }
        }
        let n_g = c.n_layer * c.n_expert;
        let counts = if std::env::var_os("INKWELL_Q4_COUNT").is_some() { mem.dev(n_g * 4)? } else { 0 };
        match &lru {
            Some(lr) => eprintln!(
                "qwen4 gpu: {:.2} GiB in VRAM, {:.2} GiB of experts in RAM ({} of {} experts; {} slots in VRAM, profile {}, cache {})",
                mem.vram as f64 / 1073741824.0,
                mem.host as f64 / 1073741824.0,
                lr.n_host,
                n_g,
                lr.n_slots,
                lr.source,
                if lr.on { "on" } else { "off" }
            ),
            None => eprintln!(
                "qwen4 gpu: {:.2} GiB in VRAM, {:.2} GiB of experts in RAM ({host_layers} of {} layers), context {max_ctx}",
                mem.vram as f64 / 1073741824.0,
                mem.host as f64 / 1073741824.0,
                c.n_layer
            ),
        }
        let (vram_bytes, host_bytes) = (mem.vram, mem.host);
        Ok(Self {
            m,
            mem,
            _ctx: ctx,
            stream,
            f,
            layers,
            embd,
            head,
            output,
            b,
            max_ctx,
            pos: 0,
            kv_rows,
            toks: Vec::new(),
            dense: std::env::var_os("INKWELL_QSA_DENSE").is_some(),
            lora_on,
            lora_rank,
            state,
            vram_bytes,
            host_bytes,
            host_expert_layers: host_layers,
            lru,
            cb,
            counts,
            hp,
            graph: None,
            no_graph: std::env::var_os("INKWELL_NO_GRAPH").is_some(),
            hc_fused: std::env::var("INKWELL_Q4_HC_FUSED").map_or(true, |v| v != "0"),
            ffn_fused: std::env::var("INKWELL_Q4_FFN_FUSED").map_or(true, |v| v != "0"),
            dprof: std::cell::RefCell::new(
                (std::env::var_os("INKWELL_NO_GRAPH").is_some() && std::env::var_os("INKWELL_Q4_PROF").is_some()).then(|| (std::time::Instant::now(), [0f64; 7])),
            ),
        })
    }

    /// [swaps, picks, bytes brought into VRAM] of the expert cache since the load
    pub fn lru_stats(&self) -> Result<Option<[u64; 3]>> {
        let Some(lr) = &self.lru else { return Ok(None) };
        self.stream.synchronize()?;
        let mut s = [0u64; 3];
        unsafe { result::memcpy_dtoh_sync(&mut s, lr.stats) }?;
        Ok(Some(s))
    }

    /// The picks counted with INKWELL_Q4_COUNT, [layer][expert]
    pub fn counts(&self) -> Result<Option<Vec<Vec<u32>>>> {
        if self.counts == 0 {
            return Ok(None);
        }
        self.stream.synchronize()?;
        let ne = self.m.cfg.n_expert;
        let mut v = vec![0u32; self.m.cfg.n_layer * ne];
        unsafe { result::memcpy_dtoh_sync(&mut v, self.counts) }?;
        Ok(Some(v.chunks(ne).map(|r| r.to_vec()).collect()))
    }

    /// Forget the conversation: clear the recurrent states, the conv histories and the PLE ring.
    pub fn reset(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        for &(p, n) in &self.state {
            unsafe { result::memset_d8_sync(p, 0, n) }?;
        }
        self.pos = 0;
        self.toks.clear();
        Ok(())
    }

    /// Switch the LoRA on or off (no effect without one).
    pub fn set_lora(&self, on: bool) -> Result<()> {
        self.stream.synchronize()?;
        unsafe { result::memcpy_htod_sync(self.lora_on, &[on as i32]) }?;
        Ok(())
    }

    /// y += B (A x) of a mixer LoRA
    fn lora_mix(&self, l: &LoraG, x: u64, n_in: usize) -> Result<()> {
        let Some((a, bm)) = l.mix else { return Ok(()) };
        let d = self.m.cfg.n_embd;
        self.launch(
            "q4_lora",
            d.div_ceil(256) as u32,
            256,
            0,
            &[A::P(x), A::I(n_in as i32), A::P(a), A::P(bm), A::I(self.lora_rank as i32), A::I(d as i32), A::P(self.b.y), A::P(self.lora_on)],
        )
    }

    fn launch(&self, name: &str, grid: u32, block: u32, smem: u32, args: &[A]) -> Result<()> {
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
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: smem };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// y[slot] = W[ids[slot]] . x[slot] for n_slots slots (ids = 0: a plain matrix), as gpu.rs
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, w: &T, ids: u64, x: u64, x_stride: usize, y: u64, y_stride: usize, n_slots: usize) -> Result<()> {
        let name = match w.ty {
            GgmlType::F32 => "gemv_f32",
            GgmlType::F16 => "gemv_f16",
            GgmlType::BF16 => "gemv_bf16",
            GgmlType::Q8_0 => "gemv_q8_0",
            GgmlType::Q4_K => "gemv_q4_k",
            GgmlType::Q5_K => "gemv_q5_k",
            GgmlType::Q6_K => "gemv_q6_k",
            GgmlType::IQ4_NL => "gemv_iq4_nl",
            GgmlType::IQ4_XS => "gemv_iq4_xs",
            GgmlType::IQ3_XXS => "gemv_iq3_xxs",
            GgmlType::IQ3_S => "gemv_iq3_s",
            t => bail!("no gemv for {t:?}"),
        };
        let rpc = if w.rows * n_slots >= 36 * 4 * 32 { 32 } else { 8 };
        let f = self.f.get(name).unwrap();
        let mut lb = self.stream.launch_builder(f);
        let (ms, rb, xs, ys, rows, cols, rpc_i) =
            (w.ms, w.row_bytes as i32, x_stride as i32, y_stride as i32, w.rows as i32, w.cols as i32, rpc as i32);
        lb.arg(&w.ptr).arg(&ms).arg(&rb).arg(&ids).arg(&x).arg(&xs).arg(&y).arg(&ys).arg(&rows).arg(&cols).arg(&rpc_i);
        let cfg = LaunchConfig {
            grid_dim: (w.rows.div_ceil(rpc) as u32, n_slots as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: (w.cols * 4) as u32,
        };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// h = silu(g . x) * (u . x) for n_slots slots in one launch (q4_gemv2_*); false when the two matrices differ in
    /// type or shape, or the type has no such kernel (then nothing is launched)
    fn gemv2_swiglu(&self, g: &T, u: &T, ids: u64, x: u64, h: u64, n_slots: usize) -> Result<bool> {
        if !self.ffn_fused || g.ty != u.ty || g.rows != u.rows || g.cols != u.cols || g.row_bytes != u.row_bytes {
            return Ok(false);
        }
        let name = match g.ty {
            GgmlType::Q8_0 => "q4_gemv2_q8_0",
            GgmlType::Q4_K => "q4_gemv2_q4_k",
            GgmlType::Q5_K => "q4_gemv2_q5_k",
            GgmlType::Q6_K => "q4_gemv2_q6_k",
            GgmlType::IQ4_NL => "q4_gemv2_iq4_nl",
            GgmlType::IQ4_XS => "q4_gemv2_iq4_xs",
            GgmlType::IQ3_XXS => "q4_gemv2_iq3_xxs",
            GgmlType::IQ3_S => "q4_gemv2_iq3_s",
            _ => return Ok(false),
        };
        let rpc = if g.rows * n_slots >= 36 * 4 * 32 { 32 } else { 8 };
        let f = self.f.get(name).unwrap();
        let mut lb = self.stream.launch_builder(f);
        let (msg, msu, rb, rows, cols, rpc_i, st) = (g.ms, u.ms, g.row_bytes as i32, g.rows as i32, g.cols as i32, rpc as i32, 0i32);
        let hs = g.rows as i32;
        lb.arg(&g.ptr).arg(&msg).arg(&u.ptr).arg(&msu).arg(&rb).arg(&ids).arg(&x).arg(&st).arg(&h).arg(&hs).arg(&rows).arg(&cols).arg(&rpc_i);
        let cfg = LaunchConfig { grid_dim: (g.rows.div_ceil(rpc) as u32, n_slots as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: (g.cols * 4) as u32 };
        unsafe { lb.launch(cfg) }?;
        Ok(true)
    }

    fn mv(&self, w: &T, x: u64, y: u64) -> Result<()> {
        self.gemv(w, 0, x, 0, y, 0, 1)
    }

    fn gnorm(&self, x: u64, w: u64, y: u64, n: usize, count: usize) -> Result<()> {
        self.launch("q4_gnorm", count as u32, 256, 0, &[A::P(x), A::P(w), A::P(y), A::I(n as i32), A::F(self.m.cfg.eps)])
    }

    /// hc_mix of the reference: writes the block input to b.x; the inject weights (with `inject`) are b.lo[n_lo..]
    fn hc_mix(&self, h: &HcG, inject: bool) -> Result<usize> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let b = &self.b;
        let n = h.down.rows;
        let n_lo = if inject { n - hc } else { n };
        if h.up.cols != n_lo {
            bail!("hc up: {} columns, {n_lo} low-rank values", h.up.cols);
        }
        // one launch for norm, down projection and silu (Q8_0 rows, the shapes of Qwen4); else kernel by kernel
        let fused = self.hc_fused && h.down.ty == GgmlType::Q8_0 && (d * hc / 8) % 256 == 0 && d % 256 == 0 && hc <= 8 && n * hc + 2 * hc <= 4096;
        if fused {
            let ctas = n.div_ceil(4) + hc;
            self.launch(
                "q4_hc_down",
                ctas as u32,
                256,
                0,
                &[
                    A::P(b.res),
                    A::P(h.norm),
                    A::P(h.down.ptr),
                    A::I(h.down.row_bytes as i32),
                    A::P(b.hcp),
                    A::P(b.hc_done),
                    A::P(b.lo),
                    A::I(d as i32),
                    A::I(hc as i32),
                    A::I(n as i32),
                    A::I(n_lo as i32),
                    A::F(1.0 / hc as f32),
                    A::F(c.eps),
                ],
            )?;
            self.mv(&h.up, b.lo, b.gate)?;
            let scale = b.hcp + 4 * (n * hc + hc) as u64;
            return self
                .launch("q4_hc_mixed_n", d.div_ceil(256) as u32, 256, 0, &[A::P(b.res), A::P(h.norm), A::P(scale), A::P(b.gate), A::P(b.x), A::I(d as i32), A::I(hc as i32)])
                .map(|_| n_lo);
        }
        self.gnorm(b.res, h.norm, b.xn, d, hc)?;
        self.mv(&h.down, b.xn, b.lo)?;
        self.launch("q4_hc_lo", 1, 256, 0, &[A::P(b.lo), A::I(n_lo as i32), A::I(n as i32), A::F(1.0 / hc as f32)])?;
        self.mv(&h.up, b.lo, b.gate)?;
        self.launch("q4_hc_mixed", d.div_ceil(256) as u32, 256, 0, &[A::P(b.xn), A::P(b.gate), A::P(b.x), A::I(d as i32), A::I(hc as i32)])?;
        Ok(n_lo)
    }

    fn hc_combine(&self, n_lo: usize) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        self.launch(
            "q4_hc_combine",
            c.n_embd.div_ceil(256) as u32,
            256,
            0,
            &[A::P(b.res), A::P(b.y), A::P(b.lo + 4 * n_lo as u64), A::I(c.n_embd as i32), A::I(c.hc as i32)],
        )
    }

    fn ple(&self, p: &PleG) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let hd = d * hc;
        let b = &self.b;
        self.mv(&p.key, b.ple_emb, b.pk)?;
        self.gnorm(b.pk, p.norm_key, b.pk, d, hc)?;
        self.mv(&p.value, b.ple_emb, b.pv)?;
        self.gnorm(b.res, p.norm_query, b.pq, d, hc)?;
        self.launch("q4_ple_gate", hc as u32, 256, 0, &[A::P(b.pk), A::P(b.pq), A::P(b.pg), A::I(d as i32)])?;
        self.launch("q4_ple_gated", d.div_ceil(256) as u32, 256, 0, &[A::P(b.pv), A::P(b.pg), A::P(b.pgated), A::I(d as i32), A::I(hc as i32)])?;
        self.gnorm(b.pgated, p.norm_conv, b.pn, d, hc)?;
        let hist = (c.ple_kernel - 1) * c.ple_ngram;
        self.launch(
            "q4_ple_conv",
            hd.div_ceil(256) as u32,
            256,
            0,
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

    /// The mixer of a layer: reads b.x, writes b.y.
    fn mixer(&self, mx: &Mx, lo: &LoraG) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        match mx {
            Mx::Lin { qkvz, ba, a, dt_bias, conv, norm, out, s, hist } => {
                let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
                self.mv(qkvz, b.x, b.qkvz)?;
                self.mv(ba, b.x, b.ba)?;
                self.launch(
                    "q4_gdn_conv",
                    channels.div_ceil(256) as u32,
                    256,
                    0,
                    &[A::P(b.qkvz), A::P(*conv), A::P(*hist), A::P(b.mixed), A::I(channels as i32), A::I(c.n_conv as i32)],
                )?;
                self.launch(
                    "q4_gdn_step",
                    c.v_heads as u32,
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
                self.lora_mix(lo, b.o, c.v_heads * c.d_state)
            }
            Mx::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm, kc, vc, kraw, pooled, kq } => {
                let (bs, id) = (c.qsa_block, c.idx_dim);
                self.mv(q, b.x, b.qg)?;
                self.mv(k, b.x, b.kk)?;
                self.mv(v, b.x, b.vv)?;
                self.mv(ik, b.x, b.kr)?;
                self.launch(
                    "q4_qk_post",
                    (c.n_head + c.n_head_kv) as u32,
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
                    1,
                    128,
                    0,
                    &[A::P(*kraw), A::P(*ik_norm), A::P(*pooled), A::P(b.par), A::I(bs as i32), A::I(id as i32), A::I(c.n_rot as i32), A::F(c.rope_base), A::F(c.eps)],
                )?;
                // the selection on the GPU (q4_qsa_score, q4_qsa_select): nothing while every block is kept
                let keep_blocks = c.qsa_budget / bs;
                let dense = self.dense as i32;
                if !self.dense {
                    self.mv(iq, b.x, b.qv)?;
                }
                self.launch(
                    "q4_qsa_score",
                    64,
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
                self.launch("q4_qsa_select", 1, 1024, 0, &[A::P(b.score), A::P(b.par), A::I(keep_blocks as i32), A::I(bs as i32), A::I(dense), A::P(b.cells), A::P(b.meta)])?;
                // INKWELL_Q4_SELCHECK=1 (with INKWELL_NO_GRAPH=1): the GPU selection against the reference's sort
                if self.no_graph && std::env::var_os("INKWELL_Q4_SELCHECK").is_some() {
                    self.stream.synchronize()?;
                    let pos = self.pos;
                    let nb = (pos + 1) / bs;
                    let mut meta = [0i32; 2];
                    unsafe { result::memcpy_dtoh_sync(&mut meta, b.meta) }?;
                    let want: Vec<i32> = if nb <= keep_blocks || self.dense {
                        (0..=pos as i32).collect()
                    } else {
                        let mut score = vec![0f32; nb];
                        unsafe { result::memcpy_dtoh_sync(&mut score, b.score) }?;
                        let mut order: Vec<usize> = (0..nb).collect();
                        order.sort_by(|&x, &y| score[y].partial_cmp(&score[x]).unwrap().then(x.cmp(&y)));
                        let mut picked = order[..keep_blocks].to_vec();
                        picked.sort_unstable();
                        picked.iter().flat_map(|&bk| bk * bs..(bk + 1) * bs).chain(nb * bs..pos + 1).map(|t| t as i32).collect()
                    };
                    let got: Vec<i32> = if meta[1] == 0 {
                        (0..meta[0]).collect()
                    } else {
                        let mut v = vec![0i32; meta[0] as usize];
                        unsafe { result::memcpy_dtoh_sync(&mut v, b.cells) }?;
                        v
                    };
                    if got != want {
                        eprintln!("selcheck pos {pos}: GPU {} cells, reference {} cells, differ", got.len(), want.len());
                    }
                }
                self.launch(
                    "q4_attn",
                    c.n_head as u32,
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
                self.lora_mix(lo, b.ao, c.n_head * c.head_dim)
            }
        }
    }

    fn moe(&self, il: usize, l: &LG) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        let (d, k) = (c.n_embd, c.n_expert_used);
        let ff = l.gate_exps.rows;
        self.mv(&l.router, b.x, b.rl)?;
        if self.no_graph && std::env::var_os("INKWELL_Q4_ROUTER_AT").is_some() {
            self.stream.synchronize()?;
            let mut rl = vec![0f32; c.n_expert];
            unsafe { result::memcpy_dtoh_sync(&mut rl, b.rl) }?;
            crate::qwen4::router_at("gpu", il, self.pos, &rl, k);
        }
        self.launch("q4_topk", 1, c.n_expert as u32, 0, &[A::P(b.rl), A::I(c.n_expert as i32), A::I(k as i32), A::P(b.ids), A::P(b.wts)])?;
        if self.counts != 0 {
            self.launch("q4_count", 1, 32, 0, &[A::P(b.ids), A::I(k as i32), A::I(il as i32), A::I(c.n_expert as i32), A::P(self.counts)])?;
        }
        if let Some(lr) = self.lru.as_ref().filter(|lr| lr.on) {
            self.launch(
                "q4_lru",
                1,
                256,
                0,
                &[
                    A::I(il as i32),
                    A::P(b.ids),
                    A::I(k as i32),
                    A::I(c.n_expert as i32),
                    A::I(lr.n_slots as i32),
                    A::P(lr.loc),
                    A::P(lr.owner),
                    A::P(lr.age),
                    A::P(lr.slot_cls),
                    A::P(lr.g_cls),
                    A::P(lr.slot_addr),
                    A::P(lr.host_addr),
                    A::P(lr.tabs),
                    A::P(lr.cls),
                    A::P(lr.tick),
                    A::P(lr.swaps),
                    A::P(lr.stats),
                ],
            )?;
            let g: u32 = std::env::var("INKWELL_LRU_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
            let f = self.f.get("q4_swap").unwrap();
            let mut lb = self.stream.launch_builder(f);
            lb.arg(&lr.swaps);
            unsafe { lb.launch(LaunchConfig { grid_dim: (g, k as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        if !self.gemv2_swiglu(&l.gate_exps, &l.up_exps, b.ids, b.x, b.eh, k)? {
            self.gemv(&l.gate_exps, b.ids, b.x, 0, b.eg, ff, k)?;
            self.gemv(&l.up_exps, b.ids, b.x, 0, b.eu, ff, k)?;
            self.launch("q4_swiglu", (k * ff).div_ceil(256) as u32, 256, 0, &[A::P(b.eg), A::P(b.eu), A::P(b.eh), A::I((k * ff) as i32)])?;
        }
        self.gemv(&l.down_exps, b.ids, b.eh, ff, b.ed, d, k)?;
        let fs = l.gate_shexp.rows;
        if !self.gemv2_swiglu(&l.gate_shexp, &l.up_shexp, 0, b.x, b.shh, 1)? {
            self.mv(&l.gate_shexp, b.x, b.shg)?;
            self.mv(&l.up_shexp, b.x, b.shu)?;
            self.launch("q4_swiglu", fs.div_ceil(256) as u32, 256, 0, &[A::P(b.shg), A::P(b.shu), A::P(b.shh), A::I(fs as i32)])?;
        }
        self.mv(&l.down_shexp, b.shh, b.shy)?;
        self.mv(&l.shexp_gate, b.x, b.sg)?;
        self.launch("q4_moe_out", d.div_ceil(256) as u32, 256, 0, &[A::P(b.ed), A::P(b.wts), A::P(b.shy), A::P(b.sg), A::P(b.y), A::I(d as i32), A::I(k as i32)])?;
        if let Some((a_sh, a_ex, bm)) = l.lora.ffn {
            self.launch(
                "q4_lora_moe",
                d.div_ceil(256) as u32,
                256,
                0,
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
                    A::P(self.lora_on),
                ],
            )?;
        }
        Ok(())
    }

    /// The kernels of one step, on the parameters in Bufs::par (captured once as a graph).
    fn record(&self) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.b;
        self.launch(
            "q4_embed",
            1,
            256,
            0,
            &[A::P(self.embd.ptr), A::I(self.embd.row_bytes as i32), A::I(type_code(self.embd.ty)?), A::P(b.par), A::P(b.res), A::I(c.n_embd as i32), A::I(c.hc as i32)],
        )?;
        let tick = |k: usize| -> Result<()> {
            if let Some(pr) = self.dprof.borrow_mut().as_mut() {
                self.stream.synchronize()?;
                let now = std::time::Instant::now();
                pr.1[k] += now.duration_since(pr.0).as_secs_f64();
                pr.0 = now;
            }
            Ok(())
        };
        tick(0)?;
        for (il, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.ple(p)?;
                tick(6)?;
            }
            let n_lo = self.hc_mix(&l.hca, true)?;
            tick(1)?;
            self.mixer(&l.mx, &l.lora)?;
            tick(if matches!(l.mx, Mx::Lin { .. }) { 2 } else { 3 })?;
            self.hc_combine(n_lo)?;
            let n_lo = self.hc_mix(&l.hcf, true)?;
            tick(1)?;
            self.moe(il, l)?;
            tick(4)?;
            self.hc_combine(n_lo)?;
            tick(1)?;
        }
        self.hc_mix(&self.head, false)?;
        self.mv(&self.output, b.x, b.logits)?;
        tick(5)
    }

    /// The decode profile (INKWELL_Q4_PROF with INKWELL_NO_GRAPH): seconds per part, see `dprof`.
    pub fn decode_profile(&self) -> Option<[f64; 7]> {
        self.dprof.borrow().map(|p| p.1)
    }

    /// Start the decode profile again (the prompt's steps are left out).
    pub fn reset_decode_profile(&self) {
        if let Some(p) = self.dprof.borrow_mut().as_mut() {
            *p = (std::time::Instant::now(), [0f64; 7]);
        }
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
        // the parameters, through the pinned buffer (the previous step is over: its logits were read)
        let mut n = 16;
        unsafe {
            let h = self.hp as *mut i32;
            *h = self.pos as i32;
            *h.add(1) = token as i32;
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            let e = self.m.ple_emb(&self.toks, token);
            if e.len() > PLE_MAX {
                bail!("PLE rows: {} floats, at most {PLE_MAX}", e.len());
            }
            unsafe { std::ptr::copy_nonoverlapping(e.as_ptr() as *const u8, self.hp.add(16), e.len() * 4) };
            n += e.len() * 4;
        }
        unsafe { sys::cuMemcpyHtoDAsync_v2(self.b.par, self.hp as *const std::ffi::c_void, n, self.stream.cu_stream()) }.result()?;
        if self.no_graph {
            self.record()?;
        } else {
            if self.graph.is_none() {
                self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = self.record();
                let g = self.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                r?;
                self.graph = g;
            }
            self.graph.as_ref().context("graph capture")?.launch()?;
        }
        let mut logits = vec![0f32; c.n_vocab];
        unsafe { result::memcpy_dtoh_async(&mut logits, self.b.logits, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        self.toks.push(token);
        self.pos += 1;
        Ok(logits)
    }
}


/// Prompt reading in chunks (kernels_qwen4.cu, the `_b` kernels): every step of a layer over up to Cb::t tokens at
/// once, the matrix products as tiled GEMMs; the delta rule and the convolutions walk the chunk in order.
impl Engine<'_> {
    /// Y[a][r] = W[r] . X[a / x_div] for a < n (dense), or grouped by expert (alist, off from moe_sort)
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, w: &T, x: u64, x_div: usize, y: u64, n: usize, grouped: Option<(u64, u64)>) -> Result<()> {
        let (name, bn) = match w.ty {
            GgmlType::F32 => ("gemm_f32", 64),
            GgmlType::F16 => ("gemm_f16", 64),
            GgmlType::BF16 => ("gemm_bf16", 64),
            GgmlType::Q8_0 => ("gemm_q8_0", 64),
            GgmlType::Q4_K => ("gemm_q4_k", 64),
            GgmlType::Q5_K => ("gemm_q5_k", 64),
            GgmlType::Q6_K => ("gemm_q6_k", 64),
            GgmlType::IQ4_NL => ("gemm_iq4_nl", 32),
            GgmlType::IQ4_XS => ("gemm_iq4_xs", 64),
            GgmlType::IQ3_XXS => ("gemm_iq3_xxs", 32),
            GgmlType::IQ3_S => ("gemm_iq3_s", 32),
            t => bail!("no gemm for {t:?}"),
        };
        let f = self.f.get(name).unwrap();
        let mut lb = self.stream.launch_builder(f);
        let (alist, off) = grouped.unwrap_or((0, 0));
        let (ms, rb, rows, cols, xd, ni) = (w.ms, w.row_bytes as i32, w.rows as i32, w.cols as i32, x_div as i32, n as i32);
        lb.arg(&w.ptr).arg(&ms).arg(&rb).arg(&rows).arg(&cols).arg(&x).arg(&xd).arg(&y).arg(&ni).arg(&alist).arg(&off);
        let z = if grouped.is_some() { self.m.cfg.n_expert as u32 } else { 1 };
        // grouped: an expert gets at most one assignment per token
        let ny = if grouped.is_some() { (n / self.m.cfg.n_expert_used).div_ceil(bn) } else { n.div_ceil(bn) };
        let cfg = LaunchConfig { grid_dim: (w.rows.div_ceil(128) as u32, ny as u32, z), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    fn launch2(&self, name: &str, grid: (u32, u32), block: u32, args: &[A]) -> Result<()> {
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
        unsafe { lb.launch(LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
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
        self.gemm(&h.down, b.xn, 1, b.lo, t, None)?;
        let n_lo = if inject { n - hc } else { n };
        self.launch2("q4_hc_lo_b", (t as u32, 1), 256, &[A::P(b.lo), A::P(b.lo2), A::I(n_lo as i32), A::I(n as i32), A::F(1.0 / hc as f32)])?;
        self.gemm(&h.up, b.lo2, 1, b.gate, t, None)?;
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

    fn lora_b(&self, l: &LoraG, x: u64, n_in: usize, t: usize) -> Result<()> {
        let Some((a, bm)) = l.mix else { return Ok(()) };
        let d = self.m.cfg.n_embd;
        self.launch2(
            "q4_lora_b",
            (d.div_ceil(256) as u32, t as u32),
            256,
            &[A::P(x), A::I(n_in as i32), A::P(a), A::P(bm), A::I(self.lora_rank as i32), A::I(d as i32), A::P(self.cb.y), A::P(self.lora_on)],
        )
    }

    fn ple_b(&self, p: &PleG, p0: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let hd = d * hc;
        let b = &self.cb;
        self.gemm(&p.key, b.ple, 1, b.pk, t, None)?;
        self.gnorm_b(b.pk, p.norm_key, b.pk, d, t * hc, hc)?;
        self.gemm(&p.value, b.ple, 1, b.pv, t, None)?;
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

    fn mixer_b(&self, mx: &Mx, lo: &LoraG, p0: usize, t: usize) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.cb;
        match mx {
            Mx::Lin { qkvz, ba, a, dt_bias, conv, norm, out, s, hist } => {
                let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
                self.gemm(qkvz, b.x, 1, b.qkvz, t, None)?;
                self.gemm(ba, b.x, 1, b.ba, t, None)?;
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
                self.gemm(out, b.o, 1, b.y, t, None)?;
                self.lora_b(lo, b.o, c.v_heads * c.d_state, t)
            }
            Mx::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm, kc, vc, kraw, pooled, kq } => {
                let (bs, id) = (c.qsa_block, c.idx_dim);
                self.gemm(q, b.x, 1, b.qg, t, None)?;
                self.gemm(k, b.x, 1, b.kk, t, None)?;
                self.gemm(v, b.x, 1, b.vv, t, None)?;
                self.gemm(ik, b.x, 1, b.kr, t, None)?;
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
                    self.gemm(iq, b.x, 1, b.qv, t, None)?;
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
                self.gemm(o, b.ao, 1, b.y, t, None)?;
                self.lora_b(lo, b.ao, c.n_head * c.head_dim, t)
            }
        }
    }

    /// The three address tables of layer `il` (gate, up, down), each n_expert entries.
    fn set_tabs(&self, il: usize, tabs: &[Vec<u64>; 3]) -> Result<()> {
        let lr = self.lru.as_ref().unwrap();
        for part in 0..3 {
            unsafe { result::memcpy_htod_async(lr.tabs_h[3 * il + part], &tabs[part], self.stream.cu_stream()) }?;
        }
        Ok(())
    }

    /// Before the expert GEMMs of a chunk: the experts of layer `il` in RAM that the chunk picks are copied by DMA
    /// to the staging buffer and the tables point there; returns the tables to put back after the GEMMs.
    fn stage_experts(&self, il: usize, t: usize, loc: &[i32]) -> Result<Option<[Vec<u64>; 3]>> {
        let Some(lr) = self.lru.as_ref().filter(|lr| lr.stage_n > 0) else { return Ok(None) };
        let c = &self.m.cfg;
        let ne = c.n_expert;
        let k = c.n_expert_used;
        let mut ids = vec![0i32; t * k];
        unsafe { result::memcpy_dtoh_async(&mut ids, self.cb.ids, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        let mut used = vec![false; ne];
        for &e in &ids {
            used[e as usize] = true;
        }
        let sz = lr.sizes[il];
        let blk: usize = sz.iter().sum();
        let orig = |e: usize| -> u64 {
            let l = loc[il * ne + e];
            if l >= 0 { lr.slot_addr_h[l as usize] } else { lr.host_addr_h[(-l - 1) as usize] }
        };
        let tabs0: [Vec<u64>; 3] = std::array::from_fn(|part| {
            let off: usize = sz[..part].iter().sum();
            (0..ne).map(|e| orig(e) + off as u64).collect()
        });
        let mut tabs = tabs0.clone();
        let mut n = 0;
        for e in 0..ne {
            let l = loc[il * ne + e];
            if !used[e] || l >= 0 || n >= lr.stage_n {
                continue;
            }
            let dst = lr.stage + (n * lr.stage_blk) as u64;
            let src = lr.host_cpu[(-l - 1) as usize];
            unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src as *const std::ffi::c_void, blk, self.stream.cu_stream()) }.result()?;
            let mut off = 0u64;
            for part in 0..3 {
                tabs[part][e] = dst + off;
                off += sz[part] as u64;
            }
            n += 1;
        }
        if n == 0 {
            return Ok(None);
        }
        self.set_tabs(il, &tabs)?;
        Ok(Some(tabs0))
    }

    fn moe_b(&self, il: usize, l: &LG, t: usize, loc: &[i32]) -> Result<()> {
        let c = &self.m.cfg;
        let b = &self.cb;
        let (d, k) = (c.n_embd, c.n_expert_used);
        let ff = l.gate_exps.rows;
        self.gemm(&l.router, b.x, 1, b.rl, t, None)?;
        self.launch2("q4_topk_b", (t as u32, 1), c.n_expert as u32, &[A::P(b.rl), A::I(c.n_expert as i32), A::I(k as i32), A::P(b.ids), A::P(b.wts)])?;
        self.launch2("moe_sort", (1, 1), 1024, &[A::P(b.ids), A::I((t * k) as i32), A::I(c.n_expert as i32), A::P(b.off), A::P(b.alist)])?;
        let restore = self.stage_experts(il, t, loc)?;
        let g = Some((b.alist, b.off));
        self.gemm(&l.gate_exps, b.x, k, b.eg, t * k, g)?;
        self.gemm(&l.up_exps, b.x, k, b.eu, t * k, g)?;
        self.launch("q4_swiglu", (t * k * ff).div_ceil(256) as u32, 256, 0, &[A::P(b.eg), A::P(b.eu), A::P(b.eh), A::I((t * k * ff) as i32)])?;
        self.gemm(&l.down_exps, b.eh, 1, b.ed, t * k, g)?;
        if let Some(tabs) = restore {
            self.set_tabs(il, &tabs)?;
        }
        let fs = l.gate_shexp.rows;
        self.gemm(&l.gate_shexp, b.x, 1, b.shg, t, None)?;
        self.gemm(&l.up_shexp, b.x, 1, b.shu, t, None)?;
        self.launch("q4_swiglu", (t * fs).div_ceil(256) as u32, 256, 0, &[A::P(b.shg), A::P(b.shu), A::P(b.shh), A::I((t * fs) as i32)])?;
        self.gemm(&l.down_shexp, b.shh, 1, b.shy, t, None)?;
        self.gemm(&l.shexp_gate, b.x, 1, b.sg, t, None)?;
        self.launch2("q4_moe_out_b", (d.div_ceil(256) as u32, t as u32), 256, &[A::P(b.ed), A::P(b.wts), A::P(b.shy), A::P(b.sg), A::P(b.y), A::I(d as i32), A::I(k as i32)])?;
        if let Some((a_sh, a_ex, bm)) = l.lora.ffn {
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
                    A::P(self.lora_on),
                ],
            )?;
        }
        Ok(())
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
        // where every expert is now (the cache moves them during generation)
        let loc: Vec<i32> = match &self.lru {
            Some(lr) => {
                self.stream.synchronize()?;
                let mut v = vec![0i32; c.n_layer * c.n_expert];
                unsafe { result::memcpy_dtoh_sync(&mut v, lr.loc) }?;
                v
            }
            None => Vec::new(),
        };
        let nch = toks.len().div_ceil(self.cb.t);
        let mut prof = std::env::var_os("INKWELL_Q4_PROF").map(|_| (std::time::Instant::now(), [0f64; 7]));
        for (ci, chunk) in toks.chunks(self.cb.t).enumerate() {
            let t = chunk.len();
            let p0 = self.pos;
            let ids: Vec<i32> = chunk.iter().map(|&x| x as i32).collect();
            if let Some(pr) = prof.as_mut() {
                self.stream.synchronize()?;
                let now = std::time::Instant::now();
                pr.1[6] += now.duration_since(pr.0).as_secs_f64();
                pr.0 = now;
            }
            unsafe { result::memcpy_htod_sync(self.cb.toks, &ids) }?;
            if has_ple {
                let mut e = Vec::new();
                for &tk in chunk {
                    e.extend(self.m.ple_emb(&self.toks, tk));
                    self.toks.push(tk);
                }
                unsafe { result::memcpy_htod_sync(self.cb.ple, &e) }?;
                if let Some(pr) = prof.as_mut() {
                    let now = std::time::Instant::now();
                    pr.1[5] += now.duration_since(pr.0).as_secs_f64();
                    pr.0 = now;
                }
            } else {
                self.toks.extend_from_slice(chunk);
            }
            let b = &self.cb;
            self.launch2(
                "q4_embed_b",
                (t as u32, 1),
                256,
                &[A::P(self.embd.ptr), A::I(self.embd.row_bytes as i32), A::I(type_code(self.embd.ty)?), A::P(b.toks), A::P(b.res), A::I(d as i32), A::I(hc as i32)],
            )?;
            // INKWELL_Q4_PROF=1: time of each kind of step (with a synchronization after each)
            let mut tick = |k: usize| -> Result<()> {
                if let Some(pr) = prof.as_mut() {
                    self.stream.synchronize()?;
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
                self.mixer_b(&l.mx, &l.lora, p0, t)?;
                tick(if matches!(l.mx, Mx::Lin { .. }) { 2 } else { 3 })?;
                self.hc_combine_b(&l.hca, n_lo, t)?;
                let n_lo = self.hc_mix_b(&l.hcf, true, t)?;
                tick(1)?;
                self.moe_b(il, l, t, &loc)?;
                tick(4)?;
                self.hc_combine_b(&l.hcf, n_lo, t)?;
            }
            tick(1)?;
            self.hc_mix_b(&self.head, false, t)?;
            let rows: Vec<usize> = if all { (0..t).collect() } else if ci + 1 == nch { vec![t - 1] } else { vec![] };
            for r in rows {
                self.mv(&self.output, self.cb.x + (r * d * 4) as u64, self.b.logits)?;
                let mut logits = vec![0f32; c.n_vocab];
                unsafe { result::memcpy_dtoh_async(&mut logits, self.b.logits, self.stream.cu_stream()) }?;
                self.stream.synchronize()?;
                out.push(logits);
            }
            self.stream.synchronize()?;
            self.pos += t;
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
/// snapshot can be restored only while the engine still holds its tokens in those rows.
/// The same format holds the Mistral 5 Nano's state (mistral5_gpu.rs), told apart by the signature.
pub struct Snap {
    pub pos: usize,
    pub(crate) toks: Vec<u32>,
    pub(crate) data: Vec<u8>,
    pub(crate) kv: Vec<u8>,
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

    /// The device regions of the KV rows before `pos`, in a fixed order: (address, bytes).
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
        Ok(Snap { pos: self.pos, toks: self.toks.clone(), data, kv })
    }

    /// Go back to a snapshot. Without its KV the engine must still hold the snapshot's tokens in its rows.
    pub fn restore(&mut self, s: &Snap) -> Result<()> {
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
    /// The kernels compile with NVRTC (no GPU needed). Skipped when libnvrtc cannot be loaded.
    #[test]
    fn qwen4_kernels_compile() {
        match std::panic::catch_unwind(super::compile) {
            Ok(r) => {
                r.expect("NVRTC compile");
            }
            Err(_) => eprintln!("libnvrtc not found: skipped"),
        }
    }
}
