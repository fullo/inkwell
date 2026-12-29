//! CUDA decode engine for Inkling-2-Mini on one GPU.
//!
//! All weights live in VRAM in their GGUF block layout and are dequantized inside the GEMV kernels.
//! The forward pass of one token reads the token and the position from device memory, so it is recorded
//! once into a CUDA graph and replayed for every token; greedy decoding never leaves the GPU.

use crate::gguf::{GgmlType, Gguf, TensorInfo, Value};
use crate::model::Config;
use crate::quant;
use crate::tables::*;
use anyhow::{Context, Result, bail};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaStream, LaunchConfig, PushKernelArg, result, sys,
};
use std::collections::HashMap;
use std::sync::Arc;

const KERNELS: &str = include_str!("kernels.cu");
const KVQ: &str = include_str!("kvq.cu");
const KERNELS2: &str = include_str!("kernels2.cu");
const KERNELS3: &str = include_str!("kernels3.cu");
const KERNELS4: &str = include_str!("kernels4.cu");
const KERNELS5: &str = include_str!("kernels5.cu");
const KERNELS6: &str = include_str!("kernels6.cu");
const KERNELS8: &str = include_str!("kernels8.cu");
const KERNELS9: &str = include_str!("kernels9.cu");
const KERNELS10: &str = include_str!("kernels10.cu");
const KERNELS11: &str = include_str!("kernels11.cu");
const KERNELS12: &str = include_str!("kernels12.cu");
const KERNELS13: &str = include_str!("kernels13.cu");
const KERNELS14: &str = include_str!("kernels14.cu");
const KERNELS15: &str = include_str!("kernels15.cu");
const KERNELS16: &str = include_str!("kernels16.cu");

#[path = "prefill.rs"]
mod prefill;
#[path = "kvdisk.rs"]
pub mod kvdisk;
pub use crate::shared::{KvMode, PT, PT_MAX, forced_chunk};
const POOL: usize = 16;
/// Prompt chunks of at most this many tokens (chat turns, verification of drafted tokens) keep buffers of their own
/// when the others lend theirs to the experts, so the places in the chunk buffers stay with the experts between
/// short turns; INKWELL_LOAN_SMALL changes it (at least 16, the CUDA graphs of small chunks).
fn small_pt() -> usize {
    std::env::var("INKWELL_LOAN_SMALL").ok().and_then(|v| v.parse().ok()).unwrap_or(256).max(16)
}
/// splits of the decode attention over the full-context layers (attn_split grid: kv heads x AS_SPLITS)
const AS_SPLITS: usize = 72;
/// shared memory of attn_flash_b: Q (48x129) K (32x129) V (32x128) S (48x33) R (48x16) M/L/C (3x48) floats
const FLASH_SMEM: usize = (48 * 129 + 32 * 129 + 32 * 128 + 48 * 33 + 48 * 16 + 3 * 48) * 4;
const QRPC: usize = 32;

/// Make NVRTC loadable from INKWELL_CUDA_LIB_DIR. The loader reads LD_LIBRARY_PATH only at process start,
/// so on Linux the process re-executes itself once with the directory added.
#[cfg(unix)]
pub fn setup_cuda_path() {
    use std::os::unix::process::CommandExt;
    let Ok(dir) = std::env::var("INKWELL_CUDA_LIB_DIR") else { return };
    let cur = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    if cur.split(':').any(|p| p == dir) || std::env::var_os("INKWELL_REEXEC").is_some() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let err = std::process::Command::new(exe)
        .args(std::env::args_os().skip(1))
        .env("LD_LIBRARY_PATH", if cur.is_empty() { dir.clone() } else { format!("{dir}:{cur}") })
        .env("INKWELL_REEXEC", "1")
        .exec();
    eprintln!("could not re-execute with LD_LIBRARY_PATH={dir}: {err}");
}

/// Make the NVRTC shipped with PyTorch (Unsloth Studio) loadable when no CUDA toolkit is installed.
#[cfg(windows)]
pub fn setup_cuda_path() {
    let candidates = [
        std::env::var("INKWELL_CUDA_LIB_DIR").ok(),
        std::env::var("USERPROFILE")
            .ok()
            .map(|h| format!(r"{h}\.unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib")),
    ];
    for c in candidates.into_iter().flatten() {
        if std::path::Path::new(&c).join("nvrtc64_130_0.dll").exists() {
            let path = std::env::var("PATH").unwrap_or_default();
            // SAFETY: called at startup before any other thread exists
            unsafe { std::env::set_var("PATH", format!("{c};{path}")) };
            return;
        }
    }
}

/// Prepend `griddepcontrol.wait; griddepcontrol.launch_dependents;` to every extern "C" kernel body.
fn inject_pdl(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 16384);
    out += "#define PDL_ENTRY asm volatile(\"griddepcontrol.wait;\" ::: \"memory\"); asm volatile(\"griddepcontrol.launch_dependents;\");\n";
    let mut rest = src;
    while let Some(i) = rest.find("extern \"C\" __global__") {
        let j = i + rest[i..].find('{').unwrap();
        out += &rest[..=j];
        out += " PDL_ENTRY ";
        rest = &rest[j + 1..];
    }
    out += rest;
    out
}

pub(crate) fn tables_cuda() -> String {
    fn arr<T: std::fmt::Display>(name: &str, ty: &str, v: &[T], hex: bool) -> String {
        let body: Vec<String> = v
            .iter()
            .map(|x| {
                if hex {
                    format!("0x{:x}ull", x.to_string().parse::<u64>().unwrap())
                } else {
                    x.to_string()
                }
            })
            .collect();
        format!(
            "__device__ __align__(16) {ty} {name}[{}] = {{{}}};\n",
            v.len(),
            body.join(",")
        )
    }
    let mut s = String::new();
    s += &arr("KSIGNS_IQ2XS", "unsigned char", &KSIGNS_IQ2XS, false);
    s += &arr("IQ2XXS_GRID", "unsigned long long", &IQ2XXS_GRID, true);
    s += &arr("IQ2XS_GRID", "unsigned long long", &IQ2XS_GRID, true);
    s += &arr("IQ2S_GRID", "unsigned long long", &IQ2S_GRID, true);
    s += &arr("IQ3XXS_GRID", "unsigned int", &IQ3XXS_GRID, false);
    s += &arr("IQ3S_GRID", "unsigned int", &IQ3S_GRID, false);
    s += &arr("KVALUES_IQ4NL", "signed char", &KVALUES_IQ4NL, false);
    s += &arr("KVALUES_FP4", "signed char", &KVALUES_FP4, false);
    s += &arr("IQ1S_GRID", "unsigned long long", &IQ1S_GRID, true);
    // byte masks for applying signs to 8 packed int8 at once: bit j of the sign byte -> 0xff in byte j
    let expand = |b: u64| (0..8).fold(0u64, |m, j| if (b >> j) & 1 == 1 { m | (0xffu64 << (8 * j)) } else { m });
    let ks64: Vec<u64> = KSIGNS_IQ2XS.iter().map(|&b| expand(b as u64)).collect();
    let bits64: Vec<u64> = (0..256u64).map(expand).collect();
    s += &arr("KSIGNS64", "unsigned long long", &ks64, true);
    s += &arr("BITS64", "unsigned long long", &bits64, true);
    s
}

/// Bytes of the weights the engine wants in VRAM: every tensor but the token embeddings, which stay in RAM.
pub fn vram_weight_bytes(g: &Gguf) -> usize {
    g.tensors.values().filter(|t| t.name != "token_embd.weight").map(|t| t.size).sum()
}

/// Environment switches, read once (the hot paths call these per kernel launch).
pub fn env_flag(name: &str) -> bool {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, bool>>> = std::sync::OnceLock::new();
    let m = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut g = m.lock().unwrap();
    *g.entry(name.to_string()).or_insert_with(|| std::env::var_os(name).is_some())
}

fn skip_kernel(name: &str) -> bool {
    static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let list = SKIP.get_or_init(|| {
        std::env::var("INKWELL_SKIP").map(|v| v.split(',').filter(|x| !x.is_empty()).map(str::to_string).collect()).unwrap_or_default()
    });
    !list.is_empty() && list.iter().any(|s| name.starts_with(s.as_str()))
}

/// Every device and pinned host allocation of the engine (raw pointers), freed when the Engine is dropped,
/// so that another Engine (other weights) fits afterwards. One Engine exists at a time.
static ALLOCS: std::sync::Mutex<Vec<(u64, bool)>> = std::sync::Mutex::new(Vec::new());

trait Tracked {
    fn tracked(self) -> u64;
}

impl Tracked for u64 {
    fn tracked(self) -> u64 {
        ALLOCS.lock().unwrap().push((self, false));
        self
    }
}

fn track_host(p: u64) {
    ALLOCS.lock().unwrap().push((p, true));
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        self.graph = None;
        self.pgraphs.borrow_mut().clear();
        let list: Vec<(u64, bool)> = std::mem::take(&mut *ALLOCS.lock().unwrap());
        let _ = self._ctx.bind_to_thread();
        for (p, host) in list {
            unsafe {
                if host {
                    let _ = sys::cuMemFreeHost(p as *mut std::ffi::c_void);
                } else {
                    let _ = sys::cuMemFree_v2(p);
                }
            }
        }
        let _ = self.stream.synchronize();
        if let Ok((free, _)) = self._ctx.mem_get_info() {
            eprintln!("VRAM released: {:.2} GiB free", free as f64 / 1073741824.0);
        }
    }
}

/// The expert cache over the split expert tensors (see ExpertLru). None (fixed placement) when an expert's size is
/// not a multiple of 16 bytes (the swap kernel moves 16-byte units).
fn build_lru(
    stream: &Arc<CudaStream>,
    cfg: &Config,
    layers: &[GLayer],
    cold: &[Vec<bool>],
    addr: &HashMap<(usize, usize), (Vec<u64>, Vec<u64>, usize)>,
    share: Option<&[Vec<f64>]>,
    stage_bytes: &HashMap<String, usize>,
    kv_rows: &[(u64, usize)],
    max_ctx: usize,
    loan_regions: &[(u64, usize)],
) -> Result<Option<ExpertLru>> {
    let ne = cfg.n_expert;
    let n_g = cfg.n_phys * ne;
    if cfg.n_expert_used > 8 {
        return Ok(None); // LruSwaps holds 8 swaps
    }
    let mut classes: Vec<[usize; 2]> = Vec::new();
    let (mut slot_gu_h, mut slot_dn_h, mut owner, mut slot_cls, mut slot_share) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut hs_gu_dev, mut hs_dn_dev, mut hs_gu_cpu, mut hs_dn_cpu) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut loc = vec![i32::MIN; n_g];
    let mut g_cls = vec![-1i32; n_g];
    let mut ms = vec![[0usize; 2]; cfg.n_phys];
    let mut tabs = vec![0u64; 2 * cfg.n_phys];
    for il in 0..cfg.n_phys {
        let (Some(gu), Some(dn)) = (addr.get(&(il, 0)), addr.get(&(il, 1))) else { continue };
        if gu.2 % 16 != 0 || dn.2 % 16 != 0 {
            eprintln!("expert cache off: experts of layer {il} are not a multiple of 16 bytes");
            return Ok(None);
        }
        ms[il] = [gu.2, dn.2];
        let c = match classes.iter().position(|x| *x == ms[il]) {
            Some(c) => c,
            None => {
                classes.push(ms[il]);
                classes.len() - 1
            }
        };
        tabs[2 * il] = layers[il].gate_up.ptr;
        tabs[2 * il + 1] = layers[il].down.ptr;
        for e in 0..ne {
            let g = il * ne + e;
            g_cls[g] = c as i32;
            if cold[il][e] {
                loc[g] = -(hs_gu_dev.len() as i32) - 1;
                hs_gu_dev.push(gu.0[e]);
                hs_dn_dev.push(dn.0[e]);
                hs_gu_cpu.push(gu.1[e]);
                hs_dn_cpu.push(dn.1[e]);
            } else {
                loc[g] = slot_gu_h.len() as i32;
                slot_gu_h.push(gu.0[e]);
                slot_dn_h.push(dn.0[e]);
                owner.push(g as i32);
                slot_cls.push(c as i32);
                slot_share.push(share.and_then(|s| s.get(il)).and_then(|r| r.get(e)).copied().unwrap_or(0.0));
            }
        }
    }
    let n_base = slot_gu_h.len();
    if n_base == 0 || hs_gu_dev.is_empty() {
        return Ok(None);
    }
    let share_of = |g: usize| share.and_then(|s| s.get(g / ne)).and_then(|r| r.get(g % ne)).copied().unwrap_or(0.0);
    // elastic places in the part of the KV streams past the conversation (see kernels15.cu): carved from the end of
    // the streams, the farthest first, one per expert in RAM at most; the most used experts in RAM fill them now
    let mut home = vec![-1i32; n_g];
    let mut el_tok: Vec<usize> = Vec::new();
    let mut el_pieces: Vec<[(u64, usize); 2]> = Vec::new();
    if !kv_rows.is_empty() {
        let mut cold_g: Vec<usize> = (0..n_g).filter(|&g| loc[g] < 0 && loc[g] != i32::MIN).collect();
        cold_g.sort_by(|&a, &b| share_of(b).total_cmp(&share_of(a)).then(a.cmp(&b)));
        // per stream: bytes per row and the lowest offset taken so far
        let mut top: Vec<usize> = kv_rows.iter().map(|r| r.1 * max_ctx).collect();
        let take = |n: usize, top: &mut Vec<usize>| -> Option<(u64, usize, usize)> {
            // the stream whose next piece starts at the highest position
            let mut best: Option<(usize, usize, usize)> = None; // (token, stream, offset)
            for (i, &(_, rb)) in kv_rows.iter().enumerate() {
                if top[i] < n {
                    continue;
                }
                let off = (top[i] - n) & !255;
                let tok = off / rb;
                if best.is_none_or(|b| tok > b.0) {
                    best = Some((tok, i, off));
                }
            }
            let (tok, i, off) = best?;
            top[i] = off;
            Some((kv_rows[i].0 + off as u64, n, tok))
        };
        for &g in &cold_g {
            let m = ms[g / ne];
            let Some(a) = take(m[0], &mut top) else { break };
            let Some(b) = take(m[1], &mut top) else { break };
            let tok = a.2.min(b.2);
            if tok < ELASTIC_MARGIN {
                break;
            }
            let s = slot_gu_h.len();
            let h = (-loc[g] - 1) as usize;
            // the copy in RAM stays: the expert's home
            unsafe {
                result::memcpy_htod_async(a.0, std::slice::from_raw_parts(hs_gu_cpu[h] as *const u8, m[0]), stream.cu_stream())?;
                result::memcpy_htod_async(b.0, std::slice::from_raw_parts(hs_dn_cpu[h] as *const u8, m[1]), stream.cu_stream())?;
            }
            home[g] = h as i32;
            loc[g] = s as i32;
            slot_gu_h.push(a.0);
            slot_dn_h.push(b.0);
            owner.push(g as i32);
            slot_cls.push(g_cls[g]);
            slot_share.push(share_of(g));
            el_tok.push(tok);
            el_pieces.push([(a.0, a.1), (b.0, b.1)]);
        }
        stream.synchronize()?;
    }
    // places lent by the prompt reading (its chunk buffers, then its staging buffers: the first region is the block
    // of chunk buffers), idle while tokens are generated: the most used experts still in RAM fill them now; they go
    // back to the prompt reading before each chunk that needs them (Engine::chunk_bufs)
    let n_kv_el = el_tok.len();
    let mut loan_pieces: Vec<[(u64, usize); 2]> = Vec::new();
    let mut loan_cls: Vec<i32> = Vec::new();
    // places [0, n_loan_block) are in the block of chunk buffers, the others in the staging buffers
    let mut n_loan_block = 0usize;
    if !loan_regions.is_empty() {
        let mut cold_g: Vec<usize> = (0..n_g).filter(|&g| loc[g] < 0 && loc[g] != i32::MIN).collect();
        cold_g.sort_by(|&a, &b| share_of(b).total_cmp(&share_of(a)).then(a.cmp(&b)));
        // per region: the lowest free offset (pieces are 256-byte aligned)
        let mut low: Vec<usize> = vec![0; loan_regions.len()];
        // regions [r0, r1): the block first (pass 0), then the staging buffers (pass 1), so that the places in the
        // block come first
        let take = |n: usize, low: &mut Vec<usize>, r0: usize, r1: usize| -> Option<u64> {
            let i = (r0..r1).find(|&i| low[i] + n <= loan_regions[i].1)?;
            let a = loan_regions[i].0 + low[i] as u64;
            low[i] = (low[i] + n).next_multiple_of(256);
            Some(a)
        };
        let mut picks: Vec<(usize, u64, u64)> = Vec::new();
        let mut placed = vec![false; cold_g.len()];
        for (r0, r1) in [(0, 1), (1, loan_regions.len())] {
            for (i, &g) in cold_g.iter().enumerate() {
                if placed[i] {
                    continue;
                }
                let m = ms[g / ne];
                let mut low2 = low.clone();
                let (Some(a), Some(b)) = (take(m[0], &mut low2, r0, r1), take(m[1], &mut low2, r0, r1)) else { continue };
                low = low2;
                placed[i] = true;
                picks.push((g, a, b));
            }
            if r0 == 0 {
                n_loan_block = picks.len();
            }
        }
        for &(g, a, b) in &picks {
            let m = ms[g / ne];
            let s = slot_gu_h.len();
            let h = (-loc[g] - 1) as usize;
            unsafe {
                result::memcpy_htod_async(a, std::slice::from_raw_parts(hs_gu_cpu[h] as *const u8, m[0]), stream.cu_stream())?;
                result::memcpy_htod_async(b, std::slice::from_raw_parts(hs_dn_cpu[h] as *const u8, m[1]), stream.cu_stream())?;
            }
            home[g] = h as i32;
            loc[g] = s as i32;
            slot_gu_h.push(a);
            slot_dn_h.push(b);
            owner.push(g as i32);
            slot_cls.push(g_cls[g]);
            slot_share.push(share_of(g));
            loan_pieces.push([(a, m[0]), (b, m[1])]);
            loan_cls.push(g_cls[g]);
        }
        stream.synchronize()?;
    }
    let n_slots = slot_gu_h.len();
    // initial ages: the least used experts of the profile are the oldest, the first to leave
    let mut order: Vec<usize> = (0..n_slots).collect();
    order.sort_by(|&a, &b| slot_share[a].total_cmp(&slot_share[b]).then(a.cmp(&b)));
    let mut age = vec![0u32; n_slots];
    for (r, &s) in order.iter().enumerate() {
        age[s] = r as u32 + 1;
    }
    let cls_n16: Vec<u32> = classes.iter().flat_map(|c| [(c[0] / 16) as u32, (c[1] / 16) as u32]).collect();
    let up_i32 = |v: &[i32]| -> Result<u64> { Ok(stream.clone_htod(v)?.leak().tracked()) };
    let up_u32 = |v: &[u32]| -> Result<u64> { Ok(stream.clone_htod(v)?.leak().tracked()) };
    let up_u64 = |v: &[u64]| -> Result<u64> { Ok(stream.clone_htod(v)?.leak().tracked()) };
    // the tables hold the address of every expert: the elastic places changed some
    for il in 0..cfg.n_phys {
        if ms[il][0] == 0 {
            continue;
        }
        for (kind, (sl, hs)) in [(&slot_gu_h, &hs_gu_dev), (&slot_dn_h, &hs_dn_dev)].into_iter().enumerate() {
            let tab: Vec<u64> = (0..ne)
                .map(|e| { let x = loc[il * ne + e]; if x >= 0 { sl[x as usize] } else { hs[(-x - 1) as usize] } })
                .collect();
            unsafe { result::memcpy_htod_async(tabs[2 * il + kind], &tab, stream.cu_stream()) }?;
        }
    }
    stream.synchronize()?;
    let n_el = n_kv_el;
    let n_loan = loan_pieces.len();
    let lr = ExpertLru {
        loc: up_i32(&loc)?,
        owner: up_i32(&owner)?,
        age: up_u32(&age)?,
        slot_cls: up_i32(&slot_cls)?,
        g_cls: up_i32(&g_cls)?,
        slot_gu: up_u64(&slot_gu_h)?,
        slot_dn: up_u64(&slot_dn_h)?,
        hs_gu: up_u64(&hs_gu_dev)?,
        hs_dn: up_u64(&hs_dn_dev)?,
        tabs: up_u64(&tabs)?,
        cls_n16: up_u32(&cls_n16)?,
        tick: up_u32(&[n_slots as u32 + 1])?,
        swaps: stream.alloc_zeros::<u8>(512)?.leak().tracked(),
        stats: stream.alloc_zeros::<u8>(32)?.leak().tracked(),
        n_slots,
        n_base,
        home: up_i32(&home)?,
        el: (n_el > 0).then(|| Elastic {
            base: 0,
            what: "elastic expert places",
            lazy: false,
            cls: Vec::new(),
            tok: el_tok,
            pieces: el_pieces,
            n_active: std::cell::Cell::new(n_el),
            share: (0..n_g).map(share_of).collect(),
            g_cls: g_cls.clone(),
            tabs: tabs.clone(),
        }),
        loan_block: n_loan_block,
        loan: (n_loan > 0).then(|| Elastic {
            base: n_el,
            what: "expert places lent by the prompt reading",
            lazy: !env_flag("INKWELL_LOAN_FILL"),
            cls: loan_cls,
            tok: vec![usize::MAX; n_loan],
            pieces: loan_pieces,
            n_active: std::cell::Cell::new(n_loan),
            share: (0..n_g).map(share_of).collect(),
            g_cls: g_cls.clone(),
            tabs: tabs.clone(),
        }),
        slot_gu_h,
        slot_dn_h,
        hs_gu_cpu,
        hs_dn_cpu,
        hs_gu_dev,
        hs_dn_dev,
        ms,
        stage_cap: [
            stage_bytes.get("ffn_gate_up_exps").copied().unwrap_or(0),
            stage_bytes.get("ffn_down_exps").copied().unwrap_or(0),
        ],
        dirty: std::cell::Cell::new(true),
        stage_ops: std::cell::RefCell::new(Vec::new()),
    };
    eprintln!(
        "expert cache on the GPU: {n_base} places in VRAM, {} in RAM, least recently used out (INKWELL_NO_EXPERT_LRU=1: fixed placement)",
        lr.hs_gu_dev.len()
    );
    if n_el > 0 {
        eprintln!(
            "elastic expert places: {n_el} in the part of the KV cache past the conversation, filled with the most used experts in RAM; they leave as the context grows (INKWELL_NO_ELASTIC=1: off)"
        );
    }
    if n_loan > 0 {
        eprintln!(
            "expert places lent by the prompt reading: {n_loan} in its buffers, used while tokens are generated, given back before each prompt chunk of more than {} tokens (INKWELL_LOAN=1)", small_pt()
        );
    }
    Ok(Some(lr))
}

/// Free VRAM of device 0 in bytes (a short-lived context; used to pick the weights before loading them).
pub fn free_vram() -> Result<usize> {
    let ctx = CudaContext::new(0)?;
    Ok(ctx.mem_get_info()?.0)
}

/// type codes of the device-side dequantizers (enum in kernels.cu)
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

#[derive(Clone, Copy)]
enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

#[derive(Clone, Copy)]
struct GT {
    ptr: u64,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    mat_stride: usize,
    /// expert tensor split between VRAM and host memory: `ptr` is a table of one address per expert
    table: bool,
    /// split tensors: the cold experts, contiguous in pinned host memory (host address, bytes), and two more tables
    /// in which they point into staging buffer 0 or 1 in VRAM (prompt reading copies them there once per layer)
    cold_host: u64,
    cold_bytes: usize,
    stage_tab: [u64; 2],
    /// staging buffers 0 and 1 of this tensor kind
    stage_dst: [u64; 2],
}

/// Copies of the cold experts to VRAM during prompt reading: a second stream for the copies, and per staging
/// buffer an event "copied" (recorded on the copy stream) and an event "free" (recorded on the main stream after the
/// last kernel that reads it). Visit v uses buffer v % 2; the copy of visit v + 1 runs while visit v computes.
pub(crate) struct StageRt {
    pub(crate) copy: Arc<CudaStream>,
    pub(crate) copied: [sys::CUevent; 2],
    pub(crate) free: [sys::CUevent; 2],
    /// on for the current chunk, and the index of the next layer visit
    pub(crate) on: std::cell::Cell<bool>,
    pub(crate) v: std::cell::Cell<usize>,
}

/// The tokens of KV kept clear of elastic places past the position, and the extra ones cleared or given back at once.
const ELASTIC_MARGIN: usize = 4096;
const ELASTIC_STEP: usize = 8192;

/// Host side of the elastic places of the expert cache (slots n_base.. of ExpertLru, in the KV streams past the
/// conversation). `tok[k]`: the first position whose KV would reach place k (descending in k); places [0, n_active)
/// are in use.
pub(crate) struct Elastic {
    /// the first place is slot n_base + base of ExpertLru; the name of the places in the log
    base: usize,
    what: &'static str,
    /// put to use empty (owner -1, the oldest age): the expert cache fills them on its misses, a one-way copy each,
    /// instead of a copy of all of them at once; the size class of each place
    lazy: bool,
    cls: Vec<i32>,
    tok: Vec<usize>,
    /// (VRAM address, bytes) of the gate_up and down parts of each place
    pieces: Vec<[(u64, usize); 2]>,
    n_active: std::cell::Cell<usize>,
    /// the profile's share of the picks per expert (layer * n_expert + e) and its size class
    share: Vec<f64>,
    g_cls: Vec<i32>,
    /// per layer: the address tables of gate_up and down
    tabs: Vec<u64>,
}

/// The expert cache managed by the GPU (kernels15.cu): with experts in RAM, the VRAM places of the experts are the
/// slots of one LRU cache over all layers, updated after every router of generation inside the CUDA graph. A miss
/// swaps the picked expert in RAM with the least recently used one in VRAM: RAM and VRAM use stay the same.
/// INKWELL_NO_EXPERT_LRU=1 keeps the fixed placement of 0.7 (the frequency profile).
pub(crate) struct ExpertLru {
    /// device state (see expert_lru): loc [layer * n_expert + e], owner/age/slot class [slot], class [layer * n_expert + e]
    loc: u64,
    owner: u64,
    age: u64,
    slot_cls: u64,
    g_cls: u64,
    /// VRAM addresses of the slots and mapped host addresses of the places in RAM, gate_up and down parts
    slot_gu: u64,
    slot_dn: u64,
    hs_gu: u64,
    hs_dn: u64,
    /// per layer: the address tables of gate_up and down
    tabs: u64,
    cls_n16: u64,
    tick: u64,
    swaps: u64,
    /// [swaps, picks, bytes brought into VRAM] since the load
    stats: u64,
    n_slots: usize,
    /// slots [n_base, n_slots) are the elastic places; home [layer * n_expert + e]: the place in RAM of an expert in one
    n_base: usize,
    home: u64,
    el: Option<Elastic>,
    /// the places in the buffers of prompt reading (after the elastic ones): [0, loan_block) in the chunk buffers, in
    /// use unless a large chunk is read, the others in the staging buffers, in use unless a chunk is staged
    loan: Option<Elastic>,
    loan_block: usize,
    /// host side, for the copies of prompt reading: per slot and place, the addresses (slots: VRAM; places: CPU and
    /// mapped), and per layer the bytes of one expert's gate_up and down parts
    slot_gu_h: Vec<u64>,
    slot_dn_h: Vec<u64>,
    hs_gu_cpu: Vec<u64>,
    hs_dn_cpu: Vec<u64>,
    hs_gu_dev: Vec<u64>,
    hs_dn_dev: Vec<u64>,
    ms: Vec<[usize; 2]>,
    /// bytes of each staging buffer of prompt reading, gate_up and down
    stage_cap: [usize; 2],
    /// generation ran since the staging of prompt reading was last rebuilt from the placement
    pub(crate) dirty: std::cell::Cell<bool>,
    /// per layer and kind (0 gate_up, 1 down): the copies of prompt reading, (CPU source, offset in the staging
    /// buffer, bytes)
    pub(crate) stage_ops: std::cell::RefCell<Vec<[Vec<(u64, u64, usize)>; 2]>>,
}

impl GT {
    /// the stride argument of the kernels: bytes between experts, or -1 when `ptr` is a table of addresses
    fn ms(&self) -> i64 {
        if self.table { -1 } else { self.mat_stride as i64 }
    }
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
    /// gemv_multi job tables of the attention projections: inputs all from normed[0], or from normed[0..3]
    jobs_same: (u64, usize, usize),
    jobs_sep: (u64, usize, usize),
    qjobs_same: (u64, usize, usize),
    qjobs_sep: (u64, usize, usize),
    qjob_wo: (u64, usize, usize),
}

struct GLoop {
    down: [GT; 4],
    gain: [GT; 4],
    forget: [GT; 4],
    query: u64, // [4][n_embd] legacy message queries
}

struct GSlot {
    hist_k: u64,
    hist_v: u64,
    hist_attn: u64,
    hist_ffn: u64,
    kcache: u64,
    vcache: u64,
    cache_len: usize,
    /// quantized KV descriptor (device pointer) of a full-attention slot, 0 for an f16 cache
    kvd: u64,
    /// KV streams indexed by position (row r = position r): (device pointer, bytes per row)
    rows: Vec<(u64, usize)>,
    /// state that is not indexed by position (the 8-bit ring of the mixed KV): (device pointer, bytes), saved whole
    blobs: Vec<(u64, usize)>,
    /// sliding-window rings (position p at row p % cache_len): (device pointer, bytes per row). A checkpoint keeps
    /// only the last `ring_keep` positions, so its size does not depend on the prompt chunk
    rings: Vec<(u64, usize)>,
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
    xq: u64,
    xd: u64,
    xqa: u64,
    xda: u64,
    xsa: u64,
    counter: u64,
    /// mix3: grid barrier (2 words) and partial sums
    mixbar: u64,
    mixpart: u64,
    part_ml: u64,
    part_acc: u64,
    rng: u64,
    temp_d: u64,
    lsbuf: u64,
    logits: u64,
    tok: u64,
    pos: u64,
    gen_buf: u64,
}

pub struct Engine {
    /// device memory in use after loading (weights, KV, buffers), and weights kept in pinned host memory
    pub vram_used: usize,
    pub host_weight_bytes: usize,
    pub cfg: Config,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    funcs: HashMap<String, CudaFunction>,
    tok_embd: GT,
    tok_norm: u64,
    output: GT,
    output_norm: u64,
    output_res_query: u64,
    qjob_lm: (u64, usize, usize),
    layers: Vec<GLayer>,
    loops: Vec<GLoop>,
    slots: Vec<GSlot>,
    b: Bufs,
    /// the buffers of prompt reading; with `pbig`, `pb` serves chunks of at most small_pt() tokens and `pbig` the
    /// others (`big_on`: the chunk being read uses `pbig`)
    pb: prefill::PBufs,
    pbig: Option<prefill::PBufs>,
    big_on: std::cell::Cell<bool>,
    small_pt: usize,
    /// tokens per prefill chunk, chosen at startup (PT..=PT_MAX)
    pub pt: usize,
    n_vocab_pad: usize,
    pub max_ctx: usize,
    graph: Option<CudaGraph>,
    /// sampling temperature baked into the graph (<= 0: greedy)
    pub temp: f32,
    pdl: bool,
    spec_on: std::cell::Cell<bool>,
    hseq_all: u64,
    /// (x, rows, cols) of the activations last quantized for gemvt; any other kernel invalidates it
    pub(crate) qcache: std::cell::Cell<(u64, usize, usize)>,
    pgraphs: std::cell::RefCell<HashMap<(usize, bool), CudaGraph>>,
    pub(crate) stage: Option<StageRt>,
    pub(crate) lru: Option<ExpertLru>,
    /// the position as the host knows it, and whether it went down since the last write of KV (elastic places)
    kv_at: std::cell::Cell<usize>,
    kv_lowered: std::cell::Cell<bool>,
    hist_all: u64,
    hist_bytes: usize,
    snaps: [u64; 2],
    prof: std::cell::RefCell<Option<HashMap<String, (usize, f64)>>>,
    /// telemetry for the teaching console (telemetry.rs); its kernels are recorded only while this is on
    trace_on: bool,
    /// also the top-5 next tokens (token-by-token view only: one CTA over the whole vocabulary costs a few %)
    alts_on: bool,
    tr: TraceBufs,
    /// per physical layer: bytes of one expert (gate+up and down), and the part of them kept in pinned host memory
    pub expert_bytes: Vec<usize>,
    pub host_expert_bytes: Vec<usize>,
    /// per physical layer and expert: bytes of it in pinned host memory (read over PCIe when it is picked)
    pub host_experts: Vec<Vec<usize>>,
    /// KV cache type and the VRAM reserved for it (and the attention buffers) at load
    pub kv_desc: String,
    pub kv_reserve: usize,
    /// KV bytes per position of the global-attention visits (all of them together)
    pub kv_per_tok: usize,
    /// per physical layer: bytes of the weights that are not experts; and of the output head + final norm
    pub layer_dense_bytes: Vec<usize>,
    pub head_bytes: usize,
    /// LoRA on the attention output (lora.rs): per physical layer the device A and B, the rank, the on/off
    /// number read by the kernel, and the adapter id (None: no adapter loaded)
    lora_w: Vec<Option<(u64, u64)>>,
    lora_rank: usize,
    lora_on_d: u64,
    lora_id: Option<String>,
    lora_on: std::cell::Cell<bool>,
}

/// Device buffers of the console's telemetry: the experts and weights chosen at every visit of the last decoded
/// token, the per-visit expert counts of the prefill, and the top-5 next tokens.
struct TraceBufs {
    ids: u64,
    w: u64,
    hist_pre: u64,
    alts: u64,
}

/// What one decoded token did, read back after the step (see Engine::read_trace).
pub struct TokenTrace {
    /// [visit slot][k] expert ids and router weights
    pub ids: Vec<i32>,
    pub w: Vec<f32>,
    /// top-5 next-token candidates and their probabilities
    pub alt_ids: Vec<u32>,
    pub alt_p: Vec<f32>,
    /// with the expert cache: bytes it has brought from RAM into VRAM since the load
    pub lru_bytes: Option<u64>,
}

impl Engine {
    pub fn new(g: &'static Gguf, cfg: Config, max_ctx: usize) -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        // raw device pointers everywhere: we order the work on a single stream ourselves
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;

        let t0 = std::time::Instant::now();
        let src = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
            tables_cuda(),
            KERNELS.trim_start_matches('\u{feff}'),
            KVQ,
            KERNELS2,
            KERNELS3,
            KERNELS4,
            KERNELS5,
            KERNELS6,
            KERNELS8,
            KERNELS9,
            KERNELS10,
            KERNELS11,
            KERNELS12,
            KERNELS13,
            KERNELS14,
            KERNELS15,
            KERNELS16
        );
        let src = inject_pdl(&src);
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            src,
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_120"),
                ..Default::default()
            },
        )
        .map_err(|e| anyhow::anyhow!("NVRTC: {e:?}"))?;
        let module = ctx.load_module(ptx)?;
        let mut funcs = HashMap::new();
        for name in [
            "lora_add",
            "gemv_f32",
            "gemv_f16",
            "gemv_bf16",
            "gemv_q8_0",
            "gemv_q4_k",
            "gemv_q5_k",
            "gemv_q6_k",
            "gemv_iq2_xxs",
            "gemv_iq2_xs",
            "gemv_iq2_s",
            "gemv_iq3_xxs",
            "gemv_iq4_nl",
            "gemv_nvfp4",
            "gemv_q2_0",
            "gemv_iq1_s",
            "gemv_iq4_xs",
            "embed_q4k",
            "rmsnorm",
            "mix",
            "ctl_cat",
            "ctl_combine",
            "conv",
            "qkvr_post",
            "attn_decode",
            "moe_route",
            "moe_situ",
            "moe_combine",
            "copy_f32",
            "logits_argmax",
            "mix2",
            "mix3",
            "ctl_down",
            "ctl_down2",
            "ctl_up",
            "gemv_multi",
            "qkv_conv_post",
            "down_situ_nvfp4",
            "down_situ_iq4_nl",
            "conv_moe",
            "quant_q8",
            "situ_q8",
            "moe_q8_iq2_xxs",
            "moe_q8_iq2_xs",
            "moe_q8_iq2_s",
            "moe_q8_iq3_xxs",
            "moe_q8_nvfp4",
            "moe_q8_iq4_nl",
            "moe_q8_q2_0",
            "moe_q8_iq1_s",
            "moe_q8_iq4_xs",
            "moe_q8s_iq2_xxs",
            "moe_q8s_iq2_xs",
            "moe_q8s_iq2_s",
            "moe_q8s_iq3_xxs",
            "moe_q8s_nvfp4",
            "moe_q8s_iq4_nl",
            "moe_q8s_q2_0",
            "moe_q8s_iq1_s",
            "moe_q8s_iq4_xs",
            "readbw",
            "quant_q8s",
            "gemv_qmulti",
            "router_topk",
            "expert_lru",
            "expert_swap",
            "route_trace",
            "route_hist_b",
            "top_alts",
            "embed_b",
            "mix2_b",
            "ctl_down_b",
            "ctl_up_b",
            "gemm_f32",
            "gemm_f32b",
            "splitk_sum",
            "gemm_bf16",
            "gemm_q8_0",
            "gemm_q4_k",
            "gemm_q5_k",
            "gemm_q6_k",
            "gemm_iq2_xxs",
            "gemm_iq2_xs",
            "gemm_iq2_s",
            "gemm_iq3_xxs",
            "gemm_iq4_nl",
            "gemm_nvfp4",
            "gemmq_q8_0_32",
            "gemmq_q8_0_64",
            "gemmq_q8_0_128",
            "gemmq_q6_k_32",
            "gemmq_q6_k_64",
            "gemmq_q6_k_128",
            "gemmq_iq2_xxs_32",
            "gemmq_iq2_xxs_64",
            "gemmq_iq2_xxs_128",
            "gemmq_iq2_xs_32",
            "gemmq_iq2_xs_64",
            "gemmq_iq2_xs_128",
            "gemmq_iq2_s_32",
            "gemmq_iq2_s_64",
            "gemmq_iq2_s_128",
            "gemmq_iq3_xxs_32",
            "gemmq_iq3_xxs_64",
            "gemmq_iq3_xxs_128",
            "gemmq_iq4_nl_32",
            "gemmq_iq4_nl_64",
            "gemmq_iq4_nl_128",
            "gemmq_iq4_xs_32",
            "gemmq_iq4_xs_64",
            "gemmq_iq4_xs_128",
            "gemmq_nvfp4_32",
            "gemmq_nvfp4_64",
            "gemmq_nvfp4_128",
            "gemmq2_iq3_xxs",
            "gemmq2_iq3_xxs_n128",
            "gemmq2_iq2_xxs",
            "gemmq2_iq2_xxs_n128",
            "gemmq2_iq2_xs",
            "gemmq2_iq2_xs_n128",
            "gemmq2_iq2_s",
            "gemmq2_iq2_s_n128",
            "gemmq2_nvfp4",
            "gemmq2_nvfp4_n128",
            "gemmq2_q8_0",
            "gemmq2_q8_0_n128",
            "gemmq_q2_0_32",
            "gemmq_q2_0_64",
            "gemmq_q2_0_128",
            "gemm_q2_0",
            "gemm_iq1_s",
            "gemm_iq4_xs",
            "conv_b",
            "conv_b2",
            "conv_b_hist",
            "qkvr_post_b",
            "attn_b",
            "moe_route_b",
            "moe_sort",
            "situ_b",
            "moe_combine_b",
            "pos_add",
            "ctl_cat_b",
            "ctl_combine_b",
            "attn_split",
            "attn_split_dq",
            "attn_combine",
            "logits_sample",
            "nll_rows",
            "attn_flash_b",
            "attn_tc_b",
            "attn_tc_merge",
            "lsamp1",
            "lsamp2",
            "lsamp3",
            "spec_rows",
            "rng_bump",
            "gemvt_f32_1",
            "gemvt_f32_2",
            "gemvt_f32_4",
            "gemvt_f32_8",
            "gemvt_f32_16",
            "gemvt_bf16_1",
            "gemvt_bf16_2",
            "gemvt_bf16_4",
            "gemvt_bf16_8",
            "gemvt_bf16_16",
            "gemvt_q8_0_1",
            "gemvt_q8_0_2",
            "gemvt_q8_0_4",
            "gemvt_q8_0_8",
            "gemvt_q8_0_16",
            "gemvt_q4_k_1",
            "gemvt_q4_k_2",
            "gemvt_q4_k_4",
            "gemvt_q4_k_8",
            "gemvt_q4_k_16",
            "gemvt_q5_k_1",
            "gemvt_q5_k_2",
            "gemvt_q5_k_4",
            "gemvt_q5_k_8",
            "gemvt_q5_k_16",
            "gemvt_q6_k_1",
            "gemvt_q6_k_2",
            "gemvt_q6_k_4",
            "gemvt_q6_k_8",
            "gemvt_q6_k_16",
            "gemvt_iq2_xxs_1",
            "gemvt_iq2_xxs_2",
            "gemvt_iq2_xxs_4",
            "gemvt_iq2_xxs_8",
            "gemvt_iq2_xxs_16",
            "gemvt_iq2_xs_1",
            "gemvt_iq2_xs_2",
            "gemvt_iq2_xs_4",
            "gemvt_iq2_xs_8",
            "gemvt_iq2_xs_16",
            "gemvt_iq2_s_1",
            "gemvt_iq2_s_2",
            "gemvt_iq2_s_4",
            "gemvt_iq2_s_8",
            "gemvt_iq2_s_16",
            "gemvt_iq3_xxs_1",
            "gemvt_iq3_xxs_2",
            "gemvt_iq3_xxs_4",
            "gemvt_iq3_xxs_8",
            "gemvt_iq3_xxs_16",
            "gemvt_iq4_nl_1",
            "gemvt_iq4_nl_2",
            "gemvt_iq4_nl_4",
            "gemvt_iq4_nl_8",
            "gemvt_iq4_nl_16",
            "gemvt_nvfp4_1",
            "gemvt_nvfp4_2",
            "gemvt_nvfp4_4",
            "gemvt_nvfp4_8",
            "gemvt_nvfp4_16",
            "gemvt_q2_0_1",
            "gemvt_q2_0_2",
            "gemvt_q2_0_4",
            "gemvt_q2_0_8",
            "gemvt_q2_0_16",
            "gemvt_iq1_s_1",
            "gemvt_iq1_s_2",
            "gemvt_iq1_s_4",
            "gemvt_iq1_s_8",
            "gemvt_iq1_s_16",
            "gemvt_iq4_xs_1",
            "gemvt_iq4_xs_2",
            "gemvt_iq4_xs_4",
            "gemvt_iq4_xs_8",
            "gemvt_iq4_xs_16",
        ] {
            funcs.insert(name.to_string(), module.load_function(name)?);
        }
        funcs["attn_flash_b"].set_attribute(
            sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            FLASH_SMEM as i32,
        )?;
        eprintln!("kernels compiled in {:.2?}", t0.elapsed());

        let t0 = std::time::Instant::now();
        // Weight placement: everything in VRAM if it fits next to the KV cache and the buffers; otherwise the
        // experts of the layers visited once per token (outside the loop) move to pinned host memory, read by the
        // kernels over PCIe. Prefill reads each weight once per chunk, so it barely notices.
        let kv_reserve: usize;
        let kv_per_tok: usize;
        let pt: usize;
        // per physical layer, size of one expert (all its expert tensors together)
        let mut one_expert = vec![0usize; cfg.n_phys];
        for t in g.tensors.values().filter(|t| t.name.contains("_exps.weight")) {
            let il: usize = t.name.split('.').nth(1).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
            if il < cfg.n_phys {
                one_expert[il] += t.size / cfg.n_expert;
            }
        }
        // experts in host memory one by one (the least used, from the profile): [layer][expert]
        let mut cold: Vec<Vec<bool>> = Vec::new();
        // prompt reading with experts in RAM: per expert tensor kind, the bytes of the largest set of cold experts of
        // one layer, i.e. the size of each of the two VRAM staging buffers (0: no staging)
        let mut stage_bytes: HashMap<String, usize> = HashMap::new();
        let staging = std::env::var_os("INKWELL_NO_STAGE_EXPERTS").is_none();
        // INKWELL_STAGE_MB caps each staging buffer: per layer only the first experts of its cold block that fit are
        // copied, the others are still read over PCIe. Smaller buffers leave more VRAM to the experts.
        // Default 128 MB: the best of 32 / 64 / 128 / no cap measured on 9/12 (measurement I2: prompt reading as fast as
        // with no cap, generation 2-4% below no staging instead of 6-12%). 0 means no cap.
        let stage_cap: usize = match std::env::var("INKWELL_STAGE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(128) {
            0 => usize::MAX,
            mb => mb << 20,
        };
        // per layer: how many of its cold experts are copied (a prefix of its cold block)
        let mut stage_n: Vec<usize> = Vec::new();
        // the profile's share of the picks per expert, for the initial ages of the expert cache
        let mut prof_share: Option<Vec<Vec<f64>>> = None;
        let host_set: std::collections::HashSet<String> = {
            // the sizes of the KV cache and of the buffers come from vram.rs, shared with `serve --ctx auto`
            let plan = crate::vram::Plan::new(&cfg, KvMode::from_env());
            let (free, _) = ctx.mem_get_info()?;
            let total = vram_weight_bytes(g);
            // the largest chunk that keeps every weight in VRAM; INKWELL_PT forces one
            pt = match forced_chunk() {
                Some(p) => p,
                None => plan.engine_chunk(total, free, max_ctx, crate::shared::loan_enabled()),
            };
            let (kv_r, reserve) = plan.reserve(pt, max_ctx);
            kv_reserve = kv_r;
            kv_per_tok = plan.per_tok;
            let mut set = std::collections::HashSet::new();
            let forced: Option<f64> = std::env::var("INKWELL_HOST_GB").ok().and_then(|v| v.parse().ok());
            let mut need = total + reserve;
            let target = match forced {
                Some(gb) => total.saturating_sub((gb * 1073741824.0) as usize) + reserve,
                None => free,
            };
            let profile = if need > target { crate::experts::load(cfg.n_phys, cfg.n_expert) } else { None };
            if let Some(p) = profile.filter(|_| need > target) {
                prof_share = Some(p.decode.clone());
                let visits: Vec<usize> =
                    (0..cfg.n_phys).map(|il| if il >= cfg.core_start && il < cfg.core_end { cfg.n_passes } else { 1 }).collect();
                let pw: f64 = std::env::var("INKWELL_EXPERT_PREFILL_WEIGHT").ok().and_then(|v| v.parse().ok()).unwrap_or(4.0);
                // the two staging buffers take VRAM too: choose, size the buffers, choose again with that much more to
                // free, until the buffers needed fit in what was set aside
                // the small chunk buffers kept apart from the lent block (Engine::chunk_bufs) take VRAM too
                let mut extra = if crate::shared::loan_enabled() && pt > small_pt() {
                    prefill::PBufs::block_bytes(&cfg, small_pt())
                } else {
                    0
                };
                let small_extra = extra;
                for _ in 0..4 {
                    cold = crate::experts::choose_cold(&p, &one_expert, &visits, cfg.n_expert_used, pt, pw, need - target + extra);
                    stage_bytes.clear();
                    if !staging {
                        break;
                    }
                    stage_n = cold
                        .iter()
                        .enumerate()
                        .map(|(il, c)| c.iter().filter(|&&x| x).count().min(stage_cap / one_expert[il].max(1)))
                        .collect();
                    for t in g.tensors.values().filter(|t| t.name.contains("_exps.weight")) {
                        let il: usize = t.name.split('.').nth(1).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
                        let Some(&m) = stage_n.get(il) else { continue };
                        let kind = t.name.split('.').nth(2).unwrap_or("").to_string();
                        let b = m * (t.size / cfg.n_expert);
                        let e = stage_bytes.entry(kind).or_insert(0);
                        *e = (*e).max(b);
                    }
                    let want = 2 * stage_bytes.values().sum::<usize>() + small_extra;
                    if want <= extra {
                        break;
                    }
                    extra = want;
                }
                let n: usize = cold.iter().map(|l| l.iter().filter(|&&c| c).count()).sum();
                let bytes: usize = cold.iter().enumerate().map(|(il, l)| l.iter().filter(|&&c| c).count() * one_expert[il]).sum();
                let n_loop: usize = cold[cfg.core_start..cfg.core_end].iter().map(|l| l.iter().filter(|&&c| c).count()).sum();
                eprintln!(
                    "weights in RAM (PCIe): {n} least used experts ({n_loop} in the looped layers; profile: {}, prefill weight {pw}), {:.2} GiB (free VRAM {:.2} GiB, KV+buffers {:.2} GiB)",
                    p.source,
                    bytes as f64 / 1073741824.0,
                    free as f64 / 1073741824.0,
                    reserve as f64 / 1073741824.0
                );
            } else if need > target {
                // candidates: experts of layers outside the loop first, then inside; largest first
                let mut cands: Vec<(bool, usize, String)> = g
                    .tensors
                    .values()
                    .filter(|t| t.name.contains("_exps.weight"))
                    .map(|t| {
                        let il: usize = t.name.split('.').nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
                        let looped = il >= cfg.core_start && il < cfg.core_end;
                        (looped, usize::MAX - t.size, t.name.clone())
                    })
                    .collect();
                cands.sort();
                for (_, _, name) in cands {
                    if need <= target {
                        break;
                    }
                    need -= g.tensors[&name].size;
                    set.insert(name);
                }
                let host_bytes: usize = set.iter().map(|n| g.tensors[n].size).sum();
                eprintln!(
                    "weights in RAM (PCIe): {} expert tensors, {:.2} GiB (free VRAM {:.2} GiB, KV+buffers {:.2} GiB)",
                    set.len(),
                    host_bytes as f64 / 1073741824.0,
                    free as f64 / 1073741824.0,
                    reserve as f64 / 1073741824.0
                );
                if need > target {
                    bail!("the model does not fit even with every expert in RAM: lower --ctx");
                }
            }
            set
        };
        // the expert cache: on when single experts went to RAM (split tensors), unless INKWELL_NO_EXPERT_LRU is set
        let lru_want = cold.iter().flatten().any(|&c| c) && std::env::var_os("INKWELL_NO_EXPERT_LRU").is_none();
        // with the cache every expert tensor is split (a table of addresses), also in layers with no expert in RAM yet:
        // per (layer, kind 0 gate_up / 1 down), the address of each expert (VRAM or mapped host), its CPU address
        // (host only, else 0) and the bytes of one expert
        type LruAddrs = HashMap<(usize, usize), (Vec<u64>, Vec<u64>, usize)>;
        let lru_addr: std::cell::RefCell<LruAddrs> = std::cell::RefCell::new(HashMap::new());
        let expert_bytes = one_expert.clone();
        // per layer and expert: bytes of it in host memory. Split experts: all of it or nothing; whole tensors: the
        // part of every expert in the tensors moved (e.g. only ffn_gate_up_exps of a layer)
        let host_experts: Vec<Vec<usize>> = (0..cfg.n_phys)
            .map(|il| {
                if let Some(c) = cold.get(il) {
                    c.iter().map(|&x| if x { one_expert[il] } else { 0 }).collect()
                } else {
                    let part: usize = g
                        .tensors
                        .values()
                        .filter(|t| {
                            t.name.contains("_exps.weight")
                                && host_set.contains(&t.name)
                                && t.name.split('.').nth(1).and_then(|x| x.parse::<usize>().ok()) == Some(il)
                        })
                        .map(|t| t.size / cfg.n_expert)
                        .sum();
                    vec![part; cfg.n_expert]
                }
            })
            .collect();
        // per layer: bytes in host memory per expert, averaged over the 128 (what a uniform pick would read)
        let host_expert_bytes: Vec<usize> =
            host_experts.iter().map(|l| l.iter().sum::<usize>() / cfg.n_expert.max(1)).collect();
        let cold_ref = &cold;
        // the two staging buffers of each expert tensor kind (gate_up, down)
        let mut stage_buf: HashMap<String, [u64; 2]> = HashMap::new();
        // VRAM idle while tokens are generated: the staging buffers and the chunk buffers of prompt reading
        let mut loan_regions: Vec<(u64, usize)> = Vec::new();
        for (kind, &b) in &stage_bytes {
            if b > 0 {
                let a0 = stream.alloc_zeros::<u8>(b)?.leak().tracked();
                let a1 = stream.alloc_zeros::<u8>(b)?.leak().tracked();
                stage_buf.insert(kind.clone(), [a0, a1]);
                loan_regions.push((a0, b));
                loan_regions.push((a1, b));
            }
        }
        if !stage_buf.is_empty() {
            eprintln!(
                "prompt reading: experts in RAM copied to VRAM once per layer, 2 x {:.0} MB of staging buffers",
                stage_bytes.values().sum::<usize>() as f64 / 1e6
            );
        }
        let stage_ref = &stage_buf;
        let stage_n_ref = &stage_n;
        let stage = if stage_buf.is_empty() {
            None
        } else {
            let mk = || -> Result<sys::CUevent> {
                let mut ev: sys::CUevent = std::ptr::null_mut();
                unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }.result()?;
                Ok(ev)
            };
            Some(StageRt {
                copy: ctx.new_stream()?,
                copied: [mk()?, mk()?],
                free: [mk()?, mk()?],
                on: std::cell::Cell::new(false),
                v: std::cell::Cell::new(0),
            })
        };
        let mut layer_dense_bytes = vec![0usize; cfg.n_phys];
        let mut head_bytes = 0usize;
        for t in g.tensors.values().filter(|t| !t.name.contains("_exps.weight") && t.name != "token_embd.weight") {
            match t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|x| x.parse::<usize>().ok()) {
                Some(il) if il < cfg.n_phys => layer_dense_bytes[il] += t.size,
                Some(_) => {}
                None => head_bytes += t.size,
            }
        }
        let uploaded = std::cell::Cell::new(0usize);
        let up = |t: &TensorInfo| -> Result<GT> {
            let data = g.data(t);
            let cols = t.dims[0] as usize;
            let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
            let row_bytes = quant::row_bytes(t.ty, cols);
            let il: usize = t.name.split('.').nth(1).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
            let split = t.name.contains("_exps.weight") && cold_ref.get(il).is_some_and(|c| lru_want || c.iter().any(|&x| x));
            if split {
                // hot experts in one VRAM block, cold ones in one pinned host block, and a table of addresses
                let c = &cold_ref[il];
                let ms = rows * row_bytes;
                if ms * cfg.n_expert != data.len() {
                    bail!("{}: {} bytes, not {} experts of {ms}", t.name, data.len(), cfg.n_expert);
                }
                let n_cold = c.iter().filter(|&&x| x).count();
                let n_hot = cfg.n_expert - n_cold;
                let (host, hdev) = if n_cold > 0 {
                    let host = unsafe { result::malloc_host(n_cold * ms, 0x02) }? as *mut u8;
                    track_host(host as u64);
                    let mut hdev: sys::CUdeviceptr = 0;
                    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut hdev, host as *mut std::ffi::c_void, 0) }.result()?;
                    (host, hdev)
                } else {
                    (std::ptr::null_mut(), 0)
                };
                let mut hot_bytes = Vec::with_capacity(n_hot * ms);
                let (mut ih, mut ic) = (0usize, 0usize);
                let mut addr = vec![0u64; cfg.n_expert];
                for e in 0..cfg.n_expert {
                    let src = &data[e * ms..(e + 1) * ms];
                    if c[e] {
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), host.add(ic * ms), ms) };
                        addr[e] = hdev + (ic * ms) as u64;
                        ic += 1;
                    } else {
                        hot_bytes.extend_from_slice(src);
                        addr[e] = ih as u64 * ms as u64; // offset, made absolute below
                        ih += 1;
                    }
                }
                let hot = if n_hot > 0 { stream.clone_htod(&hot_bytes)?.leak().tracked() } else { 0 };
                for e in 0..cfg.n_expert {
                    if !c[e] {
                        addr[e] += hot;
                    }
                }
                let table = stream.clone_htod(&addr)?.leak().tracked();
                uploaded.set(uploaded.get() + n_hot * ms + addr.len() * 8);
                let kind = t.name.split('.').nth(2).unwrap_or("");
                if lru_want {
                    let ki = if kind.contains("down") { 1 } else { 0 };
                    let mut cpu = vec![0u64; cfg.n_expert];
                    let mut ic = 0usize;
                    for e in 0..cfg.n_expert {
                        if c[e] {
                            cpu[e] = host as u64 + (ic * ms) as u64;
                            ic += 1;
                        }
                    }
                    lru_addr.borrow_mut().insert((il, ki), (addr.clone(), cpu, ms));
                }
                let mut stage_tab = [0u64; 2];
                let m = stage_n_ref.get(il).copied().unwrap_or(0);
                if let Some(bufs) = stage_ref.get(kind).filter(|_| m > 0 || lru_want) {
                    for (k, tab) in stage_tab.iter_mut().enumerate() {
                        let mut a = addr.clone();
                        let mut ic = 0usize;
                        for e in 0..cfg.n_expert {
                            if c[e] {
                                if ic < m {
                                    a[e] = bufs[k] + (ic * ms) as u64;
                                }
                                ic += 1;
                            }
                        }
                        *tab = stream.clone_htod(&a)?.leak().tracked();
                    }
                }
                return Ok(GT { ptr: table, ty: t.ty, rows, cols, row_bytes, mat_stride: rows * row_bytes, table: true, cold_host: host as u64, cold_bytes: if stage_tab[0] != 0 { m * ms } else { n_cold * ms }, stage_tab, stage_dst: stage_ref.get(kind).copied().unwrap_or([0; 2]) });
            }
            let dev = if host_set.contains(&t.name) {
                let host = unsafe { result::malloc_host(data.len(), 0x02) }? as *mut u8;
                track_host(host as u64);
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host, data.len()) };
                let mut dptr: sys::CUdeviceptr = 0;
                unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, host as *mut std::ffi::c_void, 0) }.result()?;
                dptr
            } else {
                stream.clone_htod(data)?.leak().tracked()
            };
            uploaded.set(uploaded.get() + data.len());
            Ok(GT {
                ptr: dev,
                ty: t.ty,
                rows,
                cols,
                row_bytes,
                mat_stride: rows * row_bytes,
                table: false,
                cold_host: 0,
                cold_bytes: 0,
                stage_tab: [0; 2],
                stage_dst: [0; 2],
            })
        };
        let mut w = |n: &str| -> Result<GT> { up(g.tensor(n)?) };
        // macro-like helpers need the same closure; collect names first
        // the embedding table (one row read per token) stays in pinned host memory mapped into the GPU
        // address space: 260 MB of VRAM more for the KV cache, at no measurable cost
        let tok_embd = if std::env::var_os("INKWELL_EMBED_GPU").is_some() {
            w("token_embd.weight")?
        } else {
            let t = g.tensor("token_embd.weight")?;
            let data = g.data(t);
            let host = unsafe { result::malloc_host(data.len(), 0x02 /* CU_MEMHOSTALLOC_DEVICEMAP */) }? as *mut u8;
            track_host(host as u64);
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), host, data.len()) };
            let mut dptr: sys::CUdeviceptr = 0;
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, host as *mut std::ffi::c_void, 0) }.result()?;
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let row_bytes = quant::row_bytes(t.ty, cols);
            GT { ptr: dptr, ty: t.ty, rows, cols, row_bytes, mat_stride: rows * row_bytes, table: false, cold_host: 0, cold_bytes: 0, stage_tab: [0; 2], stage_dst: [0; 2] }
        };
        let tok_norm = w("token_embd_norm.weight")?.ptr;
        let output = w("output.weight")?;
        let output_norm = w("output_norm.weight")?.ptr;
        let output_res_query = w("output_res_query.weight")?.ptr;

        let n_core = cfg.core_end - cfg.core_start;
        let mut layers = Vec::new();
        for i in 0..cfg.n_phys {
            let p = |s: &str| format!("blk.{i}.{s}");
            let opt = |w: &mut dyn FnMut(&str) -> Result<GT>, n: &str| -> Result<Option<GT>> {
                if g.tensors.contains_key(n) {
                    Ok(Some(w(n)?))
                } else {
                    Ok(None)
                }
            };
            let swa = g.tensors.contains_key(&p("attn_norm.weight"));
            let attn_norm = opt(&mut w, &p("attn_norm.weight"))?.map_or(0, |t| t.ptr);
            layers.push(GLayer {
                swa,
                attn_norm,
                q_inp_norm: opt(&mut w, &p("attn_q_inp_norm.weight"))?.map_or(0, |t| t.ptr),
                k_inp_norm: opt(&mut w, &p("attn_k_inp_norm.weight"))?.map_or(0, |t| t.ptr),
                v_inp_norm: opt(&mut w, &p("attn_v_inp_norm.weight"))?.map_or(0, |t| t.ptr),
                k_conv_proj: opt(&mut w, &p("attn_k_conv_proj.weight"))?,
                v_conv_proj: opt(&mut w, &p("attn_v_conv_proj.weight"))?,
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
                attn_res_query: opt(&mut w, &p("attn_res_query.weight"))?.map(|t| t.ptr),
                ffn_res_query: w(&p("ffn_res_query.weight"))?.ptr,
                ffn_norm: w(&p("ffn_norm.weight"))?.ptr,
                gate_inp: w(&p("ffn_gate_inp.weight"))?,
                exp_probs_b: w(&p("exp_probs_b.bias"))?.ptr,
                gate_up: w(&p("ffn_gate_up_exps.weight"))?,
                gate_up_scale: opt(&mut w, &p("ffn_gate_up_exps.scale"))?.map_or(0, |t| t.ptr),
                down: w(&p("ffn_down_exps.weight"))?,
                down_scale: opt(&mut w, &p("ffn_down_exps.scale"))?.map_or(0, |t| t.ptr),
                jobs_same: (0, 0, 0),
                jobs_sep: (0, 0, 0),
                qjobs_same: (0, 0, 0),
                qjobs_sep: (0, 0, 0),
                qjob_wo: (0, 0, 0),
            });
        }
        // legacy message queries: core layer i takes rows res[2i], kv[2i], kv[2i+1], res[2i+1]
        let legacy = g.tensors.contains_key("loop_res_query.weight");
        let (lrq, lkq) = if legacy {
            (
                crate::model::W::from_tensor(g, g.tensor("loop_res_query.weight")?).to_f32(),
                crate::model::W::from_tensor(g, g.tensor("loop_kv_res_query.weight")?).to_f32(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let d = cfg.n_embd;
        let mut loops = Vec::new();
        for i in 0..n_core {
            let il = cfg.core_start + i;
            let names: [&str; 4] = if legacy { ["attn", "k", "v", "mlp"] } else { ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"] };
            let mut get = |kind: &str| -> Result<[GT; 4]> {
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
            let query = stream.clone_htod(&q)?.leak().tracked();
            loops.push(GLoop {
                down,
                gain,
                forget,
                query,
            });
        }
        eprintln!(
            "uploaded {:.2} GiB of weights in {:.2?}",
            uploaded.get() as f64 / (1u64 << 30) as f64,
            t0.elapsed()
        );

        let alloc = |n: usize| -> Result<u64> { Ok(stream.alloc_zeros::<u8>(n.max(4))?.leak().tracked()) };
        let f = |n: usize| alloc(4 * n);
        let kvd = cfg.n_head_kv * cfg.head_dim;
        let n_slots = cfg.n_phys + (cfg.n_passes - 1) * n_core;
        let kv_mode = KvMode::from_env();
        eprintln!("KV cache of the global-attention layers: {kv_mode:?}");
        let mut slots = Vec::new();
        let hist_per_slot = 3 * (2 * kvd + 2 * d);
        let hist_bytes = 4 * hist_per_slot * n_slots;
        let hist_all = alloc(hist_bytes)?;
        let snaps = [alloc(hist_bytes)?, alloc(hist_bytes)?];
        let hseq_all = alloc(16 * hist_bytes)?;
        let tr = TraceBufs {
            ids: alloc(4 * n_slots * cfg.n_expert_used)?,
            w: alloc(4 * n_slots * cfg.n_expert_used)?,
            hist_pre: alloc(4 * n_slots * cfg.n_expert)?,
            alts: alloc(4 * 10)?,
        };
        for s in 0..n_slots {
            let hb = hist_all + (4 * hist_per_slot * s) as u64;
            let phys = if s < cfg.n_phys {
                s
            } else {
                cfg.core_start + (s - cfg.n_phys) % n_core
            };
            let cache_len = if layers[phys].swa {
                cfg.n_swa + pt
            } else {
                max_ctx
            };
            // full-attention slots: f16, or quantized (8-bit ring of the recent positions and/or 4-bit store)
            let (r8, c4) = match kv_mode {
                KvMode::F16 => (0, 0),
                KvMode::Q8 => (max_ctx, 0),
                KvMode::Q4 => (0, max_ctx),
                KvMode::Mix(r) => (r.max(pt).min(max_ctx), max_ctx),
            };
            let quantized = !layers[phys].swa && (r8 > 0 || c4 > 0);
            let mut rows: Vec<(u64, usize)> = Vec::new();
            let mut blobs: Vec<(u64, usize)> = Vec::new();
            let mut rings: Vec<(u64, usize)> = Vec::new();
            let (kcache, vcache, kvdesc) = if quantized {
                let nkv = cfg.n_head_kv;
                let mut desc: Vec<u64> = Vec::new();
                let a8 = |n: usize| if r8 > 0 { alloc(n) } else { Ok(0) };
                let a4 = |n: usize| if c4 > 0 { alloc(n) } else { Ok(0) };
                let (k8, v8, k8s, v8s) = (a8(r8 * nkv * 128)?, a8(r8 * nkv * 128)?, a8(r8 * nkv * 8)?, a8(r8 * nkv * 8)?);
                let (k4, v4, k4s, v4s) = (a4(c4 * nkv * 64)?, a4(c4 * nkv * 64)?, a4(c4 * nkv * 8)?, a4(c4 * nkv * 8)?);
                desc.extend([k8, v8, k8s, v8s, k4, v4, k4s, v4s]);
                desc.push((r8 as u64) | ((c4 as u64) << 32));
                desc.push(nkv as u64);
                if c4 > 0 {
                    rows.extend([(k4, nkv * 64), (v4, nkv * 64), (k4s, nkv * 8), (v4s, nkv * 8)]);
                }
                if r8 >= max_ctx {
                    rows.extend([(k8, nkv * 128), (v8, nkv * 128), (k8s, nkv * 8), (v8s, nkv * 8)]);
                } else if r8 > 0 {
                    blobs.extend([(k8, r8 * nkv * 128), (v8, r8 * nkv * 128), (k8s, r8 * nkv * 8), (v8s, r8 * nkv * 8)]);
                }
                (0, 0, stream.clone_htod(&desc)?.leak().tracked())
            } else {
                let (kc, vc) = (alloc(2 * cache_len * kvd)?, alloc(2 * cache_len * kvd)?);
                if layers[phys].swa {
                    rings.extend([(kc, 2 * kvd), (vc, 2 * kvd)]);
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
                cache_len,
                kvd: kvdesc,
                rows,
                blobs,
                rings,
            });
        }
        // the expert cache, with its elastic places in the large KV streams (not with an f16 cache: expert bytes read
        // as f16 past the position could be NaN)
        // with experts in RAM the chunk buffers of prompt reading live in one block that lends its VRAM to the
        // expert cache while tokens are generated; chunks of at most small_pt() tokens (chat turns, verification of
        // drafted tokens) have buffers of their own
        let loan_on = lru_want && pt > small_pt() && crate::shared::loan_enabled();
        let pblock = if loan_on {
            let n = prefill::PBufs::block_bytes(&cfg, pt);
            let a = stream.alloc_zeros::<u8>(n)?.leak().tracked();
            loan_regions.insert(0, (a, n));
            Some(a)
        } else {
            None
        };
        if !loan_on {
            loan_regions.clear();
        }
        let lru = if lru_want {
            let kv_rows: Vec<(u64, usize)> = if !matches!(kv_mode, KvMode::F16) && !env_flag("INKWELL_NO_ELASTIC") {
                slots.iter().flat_map(|s| s.rows.iter().copied()).filter(|r| r.1 >= 512).collect()
            } else {
                Vec::new()
            };
            build_lru(&stream, &cfg, &layers, &cold, &lru_addr.borrow(), prof_share.as_deref(), &stage_bytes, &kv_rows, max_ctx, &loan_regions)?
        } else {
            None
        };
        let nh = cfg.n_head * cfg.head_dim;
        let k = cfg.n_expert_used;
        let b = Bufs {
            cur: f(d)?,
            pool: f(POOL * d)?,
            inbuf: f(3 * d)?,
            ctlout: f(3 * d)?,
            msg: f(4 * d)?,
            cat: f(2 * d)?,
            ctlg: f(256)?,
            ga: f(d)?,
            fo: f(d)?,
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
            ids: alloc(4 * k)?,
            w: f(k)?,
            gu: f(k * 2 * cfg.n_ff_exp)?,
            h: f(k * cfg.n_ff_exp)?,
            dy: f(k * d)?,
            moe: f(d)?,
            xq: alloc(k * d.max(cfg.n_ff_exp))?,
            xd: f(k * d.max(cfg.n_ff_exp) / 32)?,
            xqa: alloc(3 * nh.max(d))?,
            xda: f(3 * nh.max(d) / 32)?,
            xsa: f(3 * nh.max(d) / 32)?,
            counter: alloc(4)?,
            mixbar: alloc(8)?,
            mixpart: f(64 * 40)?,
            part_ml: f(cfg.n_head * AS_SPLITS * 2)?,
            part_acc: f(cfg.n_head * AS_SPLITS * 128)?,
            rng: alloc(8)?,
            temp_d: f(1)?,
            lsbuf: f(3 * 96)?,
            logits: f(output.rows)?,
            tok: alloc(4)?,
            pos: alloc(4)?,
            gen_buf: alloc(4 * max_ctx)?,
        };
        // gemv_multi job tables for the attention projections of every layer
        let fd = (d * 4) as u64;
        for l in layers.iter_mut() {
            for sep in [false, true] {
                let xin = |j: u64| if sep { b.normed + j * fd } else { b.normed };
                let mut list: Vec<(GT, u64, u64)> = vec![
                    (l.wq, xin(0), b.q),
                    (l.wk, xin(1), b.kr),
                    (l.wv, xin(2), b.vr),
                    (l.wrel, xin(0), b.r),
                    (l.sink_proj, xin(0), b.sinks),
                    (l.wgate, xin(0), b.gate),
                ];
                if let (Some(kp), Some(vp)) = (l.k_conv_proj, l.v_conv_proj) {
                    list.push((kp, xin(1), b.kd));
                    list.push((vp, xin(2), b.vd));
                }
                let mut tab: Vec<u64> = Vec::new();
                let mut cta = 0usize;
                let mut maxc = 0usize;
                for (wt, x, y) in list {
                    let code: u64 = match type_code(wt.ty) {
                        -1 => bail!("gemv_multi: unsupported type {:?}", wt.ty),
                        c => c as u64,
                    };
                    tab.extend([
                        wt.ptr,
                        x,
                        y,
                        code | ((wt.row_bytes as u64) << 8),
                        wt.rows as u64 | ((wt.cols as u64) << 32),
                        cta as u64,
                        0,
                        0,
                    ]);
                    cta += wt.rows.div_ceil(32);
                    maxc = maxc.max(wt.cols);
                }
                let n = tab.len() / 8;
                let dev = stream.clone_htod(&tab)?.leak().tracked();
                if sep {
                    l.jobs_sep = (dev, n, cta)
                } else {
                    l.jobs_same = (dev, n, cta)
                }
                let _ = maxc;
            }
        }
        let qrpc = QRPC;
        let make_qjobs = |list: Vec<(GT, u64, u64, u64, u64)>| -> Result<(u64, usize, usize)> {
            let mut tab: Vec<u64> = Vec::new();
            let mut cta = 0usize;
            for (wt, xq, xd, xs, y) in list {
                let code: u64 = match wt.ty {
                    GgmlType::F32 => 0,
                    GgmlType::BF16 => 2,
                    GgmlType::Q8_0 => 3,
                    GgmlType::Q4_K => 4,
                    GgmlType::Q5_K => 5,
                    GgmlType::Q6_K => 6,
                    _ => return Ok((0, 0, 0)),
                };
                tab.extend([
                    wt.ptr,
                    xq,
                    y,
                    code | ((wt.row_bytes as u64) << 8),
                    wt.rows as u64 | ((wt.cols as u64) << 32),
                    cta as u64,
                    xd,
                    xs,
                ]);
                cta += wt.rows.div_ceil(qrpc);
            }
            let n = tab.len() / 8;
            Ok((stream.clone_htod(&tab)?.leak().tracked(), n, cta))
        };
        let xs32 = (d / 32 * 4) as u64;
        for l in layers.iter_mut() {
            for sep in [false, true] {
                let xin = |j: u64| {
                    if sep {
                        (b.xqa + j * d as u64, b.xda + j * xs32, b.xsa + j * xs32)
                    } else {
                        (b.xqa, b.xda, b.xsa)
                    }
                };
                let mut list: Vec<(GT, u64, u64, u64, u64)> = Vec::new();
                let mut push = |w: GT, j: u64, y: u64| {
                    let (q, dd, ss) = xin(j);
                    list.push((w, q, dd, ss, y));
                };
                push(l.wq, 0, b.q);
                push(l.wk, 1, b.kr);
                push(l.wv, 2, b.vr);
                push(l.wrel, 0, b.r);
                push(l.sink_proj, 0, b.sinks);
                push(l.wgate, 0, b.gate);
                if let (Some(kp), Some(vp)) = (l.k_conv_proj, l.v_conv_proj) {
                    push(kp, 1, b.kd);
                    push(vp, 2, b.vd);
                }
                let t = make_qjobs(list)?;
                if sep {
                    l.qjobs_sep = t
                } else {
                    l.qjobs_same = t
                }
            }
            l.qjob_wo = make_qjobs(vec![(l.wo, b.xqa, b.xda, b.xsa, b.ao)])?;
        }
        let qjob_lm = make_qjobs(vec![(output, b.xqa, b.xda, b.xsa, b.logits)])?;
        let (pb, pbig) = match pblock {
            Some(base) => {
                let small = prefill::PBufs::new(&stream, &cfg, small_pt())?;
                let big = prefill::PBufs::in_block(&cfg, pt, base, &small)?;
                (small, Some(big))
            }
            None => (prefill::PBufs::new(&stream, &cfg, pt)?, None),
        };
        eprintln!("prefill chunk: {pt} tokens");
        stream.synchronize()?;
        let (free, total) = ctx.mem_get_info()?;
        eprintln!(
            "VRAM: {:.2} GiB free of {:.2} GiB",
            free as f64 / 1073741824.0,
            total as f64 / 1073741824.0
        );
        // whole tensors in host memory, the experts split out one by one, and the embedding table
        let cold_bytes: usize = cold.iter().enumerate().map(|(il, l)| l.iter().filter(|&&c| c).count() * one_expert[il]).sum();
        let host_weight_bytes: usize =
            host_set.iter().map(|n| g.tensors[n].size).sum::<usize>() + cold_bytes + tok_embd.rows * tok_embd.row_bytes;
        let mut lora_w = vec![None; cfg.n_phys];
        let (mut lora_rank, mut lora_id) = (0, None);
        let lora_on_d = alloc(4)?;
        if let Some(lo) = crate::lora::get() {
            lo.check(cfg.n_head * cfg.head_dim, cfg.n_embd, cfg.n_phys)?;
            for (&il, ll) in &lo.layers {
                let up = |v: &[f32]| -> Result<u64> {
                    let ptr = alloc(4 * v.len())?;
                    unsafe { result::memcpy_htod_async(ptr, v, stream.cu_stream()) }?;
                    Ok(ptr)
                };
                lora_w[il] = Some((up(&ll.a)?, up(&ll.b)?));
            }
            lora_rank = lo.rank;
            lora_id = Some(lo.id.clone());
            let on = [if crate::lora::default_on() { 1.0f32 } else { 0.0 }];
            unsafe { result::memcpy_htod_async(lora_on_d, &on, stream.cu_stream()) }?;
            stream.synchronize()?;
        }
        Ok(Engine {
            lora_w,
            lora_rank,
            lora_on_d,
            lora_id,
            lora_on: std::cell::Cell::new(crate::lora::default_on()),
            vram_used: total - free,
            host_weight_bytes,
            n_vocab_pad: output.rows,
            cfg,
            _ctx: ctx,
            stream,
            funcs,
            tok_embd,
            tok_norm,
            output,
            output_norm,
            output_res_query,
            qjob_lm,
            layers,
            loops,
            slots,
            b,
            pb,
            pbig,
            big_on: std::cell::Cell::new(false),
            small_pt: small_pt(),
            max_ctx,
            pt,
            graph: None,
            temp: 0.0,
            pdl: std::env::var_os("INKWELL_NO_PDL").is_none(),
            spec_on: std::cell::Cell::new(false),
            hseq_all,
            qcache: std::cell::Cell::new((0, 0, 0)),
            pgraphs: std::cell::RefCell::new(HashMap::new()),
            stage,
            lru,
            kv_at: std::cell::Cell::new(0),
            kv_lowered: std::cell::Cell::new(false),
            hist_all,
            hist_bytes,
            snaps,
            prof: std::cell::RefCell::new(None),
            trace_on: false,
            alts_on: false,
            tr,
            expert_bytes,
            host_expert_bytes,
            host_experts,
            kv_desc: format!("{:?}", KvMode::from_env()),
            kv_reserve,
            kv_per_tok,
            layer_dense_bytes,
            head_bytes,
        })
    }

    fn launch(
        &self,
        name: &str,
        grid: (u32, u32),
        block: u32,
        smem: u32,
        args: &[A],
    ) -> Result<()> {
        // ablation timing: INKWELL_SKIP=name1,name2 drops those kernels (results become garbage)
        if skip_kernel(name) {
            return Ok(());
        }
        if !name.starts_with("gemvt") && name != "quant_q8s" {
            self.qcache.set((0, 0, 0));
        }
        let f = self
            .funcs
            .get(name)
            .with_context(|| format!("no kernel {name}"))?;
        let mut lb = self.stream.launch_builder(f);
        for a in args {
            match a {
                A::P(v) => lb.arg(v),
                A::I(v) => lb.arg(v),
                A::L(v) => lb.arg(v),
                A::F(v) => lb.arg(v),
            };
        }
        let cfg = LaunchConfig {
            grid_dim: (grid.0, grid.1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: smem,
        };
        let profiling = self.prof.borrow().is_some();
        if profiling {
            self.stream.synchronize()?;
            let t = std::time::Instant::now();
            unsafe { lb.launch(cfg) }?;
            self.stream.synchronize()?;
            let dt = t.elapsed().as_secs_f64();
            // key by kernel and weight type/shape class so that the GEMVs separate
            let key = if name.starts_with("gemv") {
                format!("{name} g{}x{}", grid.0, grid.1)
            } else {
                name.to_string()
            };
            let mut p = self.prof.borrow_mut();
            let e = p.as_mut().unwrap().entry(key).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += dt;
        } else if self.pdl {
            drop(lb);
            self.raw_launch(f, (grid.0, grid.1, 1), block, smem, args)?;
        } else {
            unsafe { lb.launch(cfg) }?;
        }
        Ok(())
    }

    /// Launch with programmatic dependent launch: the next kernel may be scheduled while this one drains;
    /// every kernel starts with griddepcontrol.wait (PDL_ENTRY), so it still sees all the previous writes.
    fn raw_launch(&self, f: &CudaFunction, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let mut store: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                A::P(v) => v,
                A::L(v) => v as u64,
                A::I(v) => v as u32 as u64,
                A::F(v) => v.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<*mut std::ffi::c_void> = store.iter_mut().map(|v| v as *mut u64 as *mut std::ffi::c_void).collect();
        let mut attr: sys::CUlaunchAttribute = unsafe { std::mem::zeroed() };
        attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        let mut cfg: sys::CUlaunchConfig = unsafe { std::mem::zeroed() };
        cfg.gridDimX = grid.0;
        cfg.gridDimY = grid.1;
        cfg.gridDimZ = grid.2;
        cfg.blockDimX = block;
        cfg.blockDimY = 1;
        cfg.blockDimZ = 1;
        cfg.sharedMemBytes = smem;
        cfg.hStream = self.stream.cu_stream();
        cfg.attrs = &mut attr;
        cfg.numAttrs = 1;
        unsafe { sys::cuLaunchKernelEx(&cfg, f.cu_function(), ptrs.as_mut_ptr(), std::ptr::null_mut()) }.result()?;
        Ok(())
    }

    fn launch3(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[A]) -> Result<()> {
        if skip_kernel(name) {
            return Ok(());
        }
        if !name.starts_with("gemvt") && name != "quant_q8s" {
            self.qcache.set((0, 0, 0));
        }
        let f = self
            .funcs
            .get(name)
            .with_context(|| format!("no kernel {name}"))?;
        let mut lb = self.stream.launch_builder(f);
        for a in args {
            match a {
                A::P(v) => lb.arg(v),
                A::I(v) => lb.arg(v),
                A::L(v) => lb.arg(v),
                A::F(v) => lb.arg(v),
            };
        }
        if self.prof.borrow().is_some() {
            drop(lb);
            self.stream.synchronize()?;
            let t = std::time::Instant::now();
            self.raw_launch(f, grid, block, 0, args)?;
            self.stream.synchronize()?;
            let dt = t.elapsed().as_secs_f64();
            let mut p = self.prof.borrow_mut();
            let e = p.as_mut().unwrap().entry(if std::env::var_os("INKWELL_PROF_GRID").is_some() { format!("{name} {grid:?}") } else { name.to_string() }).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += dt;
            return Ok(());
        }
        if self.pdl {
            drop(lb);
            return self.raw_launch(f, grid, block, 0, args);
        }
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { lb.launch(cfg) }?;
        Ok(())
    }

    /// Time the GEMVs of a few representative weights in isolation (200 launches each) and print GB/s.
    pub fn kbench(&self) -> Result<()> {
        let ids: Vec<i32> = (0..self.cfg.n_expert_used as i32)
            .map(|i| i * 13 % 128)
            .collect();
        unsafe { result::memcpy_htod_async(self.b.ids, &ids, self.stream.cu_stream()) }?;
        let k = self.cfg.n_expert_used;
        let mut cases: Vec<(String, GT, bool)> = Vec::new();
        for (il, l) in self.layers.iter().enumerate() {
            let tag = |n: &str, w: &GT| format!("blk{il}.{n} {:?} {}x{}", w.ty, w.rows, w.cols);
            if [0, 1, 4, 9, 20].contains(&il) {
                cases.push((tag("gate_up", &l.gate_up), l.gate_up, true));
                cases.push((tag("down", &l.down), l.down, true));
            }
            if il == 0 {
                for (n, w) in [
                    ("q", &l.wq),
                    ("k", &l.wk),
                    ("gate", &l.wgate),
                    ("o", &l.wo),
                    ("rel", &l.wrel),
                    ("sink", &l.sink_proj),
                    ("router", &l.gate_inp),
                ] {
                    cases.push((tag(n, w), *w, false));
                }
            }
        }
        cases.push(("lm_head".into(), self.output, false));
        // VRAM read bandwidth on one whole expert tensor (none left whole when the experts are split: skipped)
        if let Some(w) = self.layers.iter().map(|l| &l.gate_up).skip(9).chain(self.layers.iter().map(|l| &l.gate_up)).find(|w| !w.table) {
            let n = (w.mat_stride * 128 / 16) as i64;
            for blocks in [144u32, 288, 576, 1152] {
                self.launch(
                    "readbw",
                    (blocks, 1),
                    256,
                    0,
                    &[A::P(w.ptr), A::L(n), A::P(self.b.ids)],
                )?;
                self.stream.synchronize()?;
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    self.launch(
                        "readbw",
                        (blocks, 1),
                        256,
                        0,
                        &[A::P(w.ptr), A::L(n), A::P(self.b.ids)],
                    )?;
                }
                self.stream.synchronize()?;
                let dt = t.elapsed().as_secs_f64() / 20.0;
                println!(
                    "readbw {blocks} CTAs: {:.1} GB/s",
                    (n * 16) as f64 / dt / 1e9
                );
            }
        }
        // experts in RAM: kernel reads of the mapped host memory (what generation does) against one DMA copy to VRAM
        // (what prompt reading does with staging), on the largest block of cold experts
        if let Some(w) = self.layers.iter().flat_map(|l| [&l.gate_up, &l.down]).filter(|w| w.cold_bytes > 0).max_by_key(|w| w.cold_bytes) {
            let mut dptr: sys::CUdeviceptr = 0;
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dptr, w.cold_host as *mut std::ffi::c_void, 0) }.result()?;
            let n = (w.cold_bytes / 16) as i64;
            for blocks in [144u32, 576] {
                self.launch("readbw", (blocks, 1), 256, 0, &[A::P(dptr), A::L(n), A::P(self.b.ids)])?;
                self.stream.synchronize()?;
                let t = std::time::Instant::now();
                for _ in 0..5 {
                    self.launch("readbw", (blocks, 1), 256, 0, &[A::P(dptr), A::L(n), A::P(self.b.ids)])?;
                }
                self.stream.synchronize()?;
                let dt = t.elapsed().as_secs_f64() / 5.0;
                println!("host read by kernel {blocks} CTAs: {:.1} GB/s ({:.0} MB)", w.cold_bytes as f64 / dt / 1e9, w.cold_bytes as f64 / 1e6);
            }
            if w.stage_dst[0] != 0 {
                let cs = self.stream.cu_stream();
                let t = std::time::Instant::now();
                for _ in 0..5 {
                    unsafe { sys::cuMemcpyHtoDAsync_v2(w.stage_dst[0], w.cold_host as *const std::ffi::c_void, w.cold_bytes, cs) }.result()?;
                }
                self.stream.synchronize()?;
                let dt = t.elapsed().as_secs_f64() / 5.0;
                println!("host to VRAM copy (DMA): {:.1} GB/s ({:.0} MB)", w.cold_bytes as f64 / dt / 1e9, w.cold_bytes as f64 / 1e6);
            }
        }
        // graph launch overhead: 1000 tiny kernels in one graph
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        for _ in 0..1000 {
            self.copy(self.b.x, self.b.xn, 32)?;
        }
        let gr = self
            .stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )?
            .unwrap();
        gr.launch()?;
        self.stream.synchronize()?;
        let t = std::time::Instant::now();
        for _ in 0..10 {
            gr.launch()?;
        }
        self.stream.synchronize()?;
        println!(
            "graph node overhead: {:.2} us per tiny kernel",
            t.elapsed().as_secs_f64() / 10.0 / 1000.0 * 1e6
        );
        for (name, w, moe) in cases {
            let n_slots = if moe { k } else { 1 };
            let (xs, ys) = if moe && w.cols == self.cfg.n_ff_exp {
                (w.cols, w.rows)
            } else if moe {
                (0, w.rows)
            } else {
                (0, 0)
            };
            let x = if w.cols == self.cfg.n_ff_exp {
                self.b.h
            } else if w.cols == 2 * self.cfg.n_embd {
                self.b.cat
            } else if w.cols == self.cfg.n_head * self.cfg.head_dim {
                self.b.att
            } else {
                self.b.xn
            };
            let y = if moe {
                if w.cols == self.cfg.n_ff_exp {
                    self.b.dy
                } else {
                    self.b.gu
                }
            } else {
                self.b.logits
            };
            let ids = if moe { self.b.ids } else { 0 };
            for _ in 0..10 {
                self.gemv(&w, ids, x, xs, y, ys, n_slots)?;
            }
            self.stream.synchronize()?;
            let t = std::time::Instant::now();
            let n = 200;
            for _ in 0..n {
                self.gemv(&w, ids, x, xs, y, ys, n_slots)?;
            }
            self.stream.synchronize()?;
            let dt = t.elapsed().as_secs_f64() / n as f64;
            let bytes = (w.rows * w.row_bytes * n_slots) as f64;
            println!(
                "{name:48} {:8.1} us {:7.1} GB/s",
                dt * 1e6,
                bytes / dt / 1e9
            );
        }
        Ok(())
    }

    /// Profile one eager prefill chunk of `toks` at the current position.
    pub fn profile_chunk(&self, toks: &[u32]) -> Result<()> {
        *self.prof.borrow_mut() = Some(HashMap::new());
        let p0 = self.pos()?;
        self.chunk_bufs(toks.len())?;
        let tv: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        unsafe { result::memcpy_htod_async(self.pb_tok(), &tv, self.stream.cu_stream()) }?;
        let t = std::time::Instant::now();
        self.chunk_body_pub(toks.len())?;
        let total = t.elapsed().as_secs_f64();
        self.set_pos(p0)?;
        let p = self.prof.borrow_mut().take().unwrap();
        let mut v: Vec<_> = p.into_iter().collect();
        v.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
        println!("eager chunk of {}: {:.2} ms", toks.len(), total * 1e3);
        for (k, (n, t)) in v.iter().take(25) {
            println!("{:>8.3} ms {:5}x {:>8.1} us  {k}", t * 1e3, n, t / *n as f64 * 1e6);
        }
        Ok(())
    }

    /// Run one token eagerly with a sync around every kernel and print where the time goes.
    pub fn profile(&self, tok: u32) -> Result<()> {
        self.set_tok(tok)?;
        // warm-up
        self.record()?;
        self.stream.synchronize()?;
        *self.prof.borrow_mut() = Some(HashMap::new());
        self.set_tok(tok)?;
        let t = std::time::Instant::now();
        self.record()?;
        let total = t.elapsed().as_secs_f64();
        let p = self.prof.borrow_mut().take().unwrap();
        let mut v: Vec<_> = p.into_iter().collect();
        v.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
        let sum: f64 = v.iter().map(|x| x.1.1).sum();
        println!(
            "eager token: {:.2} ms (kernels incl. launch+sync {:.2} ms)",
            total * 1e3,
            sum * 1e3
        );
        for (k, (n, t)) in v.iter().take(30) {
            println!(
                "{:>8.3} ms {:5}x {:>8.1} us  {k}",
                t * 1e3,
                n,
                t / *n as f64 * 1e6
            );
        }
        Ok(())
    }

    /// y[slot] = W[ids[slot]] . x[slot] for n_slots slots (ids = 0: a plain matrix)
    #[allow(clippy::too_many_arguments)]
    fn gemv(
        &self,
        w: &GT,
        ids: u64,
        x: u64,
        x_stride: usize,
        y: u64,
        y_stride: usize,
        n_slots: usize,
    ) -> Result<()> {
        let name = match w.ty {
            GgmlType::F32 => "gemv_f32",
            GgmlType::F16 => "gemv_f16",
            GgmlType::BF16 => "gemv_bf16",
            GgmlType::Q8_0 => "gemv_q8_0",
            GgmlType::Q4_K => "gemv_q4_k",
            GgmlType::Q5_K => "gemv_q5_k",
            GgmlType::Q6_K => "gemv_q6_k",
            GgmlType::IQ2_XXS => "gemv_iq2_xxs",
            GgmlType::IQ2_XS => "gemv_iq2_xs",
            GgmlType::IQ2_S => "gemv_iq2_s",
            GgmlType::IQ3_XXS => "gemv_iq3_xxs",
            GgmlType::IQ4_NL => "gemv_iq4_nl",
            GgmlType::NVFP4 => "gemv_nvfp4",
            GgmlType::Q2_0 => "gemv_q2_0",
            GgmlType::IQ1_S => "gemv_iq1_s",
            GgmlType::IQ4_XS => "gemv_iq4_xs",
            GgmlType::IQ3_S => bail!("no gemv for type IQ3_S"),
            GgmlType::MXFP4 => bail!("no gemv for type MXFP4"),
            GgmlType::Other(t) => bail!("no gemv for type {t}"),
        };
        // enough CTAs to fill the 36 SMs: small matrices get fewer rows per CTA
        let rpc = if w.rows * n_slots >= 36 * 4 * 32 {
            32
        } else {
            8
        };
        let grid = (w.rows.div_ceil(rpc) as u32, n_slots as u32);
        self.launch(
            name,
            grid,
            256,
            (w.cols * 4) as u32,
            &[
                A::P(w.ptr),
                A::L(w.ms()),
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

    fn mv(&self, w: &GT, x: u64, y: u64) -> Result<()> {
        self.gemv(w, 0, x, 0, y, 0, 1)
    }

    fn rmsnorm(&self, x: u64, w: u64, y: u64, n: usize, count: usize) -> Result<()> {
        self.launch(
            "rmsnorm",
            (count as u32, 1),
            256,
            0,
            &[
                A::P(x),
                A::P(w),
                A::P(y),
                A::I(n as i32),
                A::F(self.cfg.eps),
            ],
        )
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
        args.extend([
            A::I(blocks.len() as i32),
            A::P(cur),
            A::P(queries),
            A::I(nq as i32),
            A::P(out),
            A::I(self.cfg.n_embd as i32),
        ]);
        self.launch("mix", (1, 1), 512, 0, &args)
    }

    fn pool(&self, i: usize) -> u64 {
        self.b.pool + (i * self.cfg.n_embd * 4) as u64
    }

    /// y += B (A x) for `n` tokens when layer `il` has a LoRA (lora.rs); the kernel reads the on/off number.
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
                A::I((c.n_head * c.head_dim) as i32),
                A::P(a),
                A::P(bm),
                A::I(self.lora_rank as i32),
                A::I(c.n_embd as i32),
                A::P(y),
                A::P(self.lora_on_d),
            ],
        )
    }

    /// The loaded adapter's id, if there is one.
    pub fn lora_id(&self) -> Option<&str> {
        self.lora_id.as_deref()
    }

    pub fn lora_active(&self) -> bool {
        self.lora_on.get()
    }

    /// Turn the adapter on or off for the next steps (no new graph: the kernel reads the number).
    pub fn set_lora(&self, on: bool) -> Result<()> {
        if on && self.lora_id.is_none() {
            bail!("no LoRA loaded (serve --lora FILE)");
        }
        let v = [if on { 1.0f32 } else { 0.0 }];
        unsafe { result::memcpy_htod_async(self.lora_on_d, &v, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        self.lora_on.set(on);
        Ok(())
    }

    fn copy(&self, src: u64, dst: u64, n: usize) -> Result<()> {
        self.launch(
            "copy_f32",
            (n.div_ceil(256) as u32, 1),
            256,
            0,
            &[A::P(src), A::P(dst), A::I(n as i32)],
        )
    }

    fn conv(
        &self,
        cur: u64,
        w: u64,
        dynamic: Option<(u64, usize)>,
        hist: u64,
        resid: u64,
        out: u64,
        c: usize,
    ) -> Result<()> {
        let nc = self.cfg.n_conv;
        let div = ((if dynamic.is_some() { 2 } else { 1 } * nc + 1) as f32).sqrt();
        let (dy, nh) = dynamic.unwrap_or((0, 1));
        self.launch(
            "conv",
            (c.div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(cur),
                A::P(w),
                A::P(dy),
                A::I(nh as i32),
                A::P(hist),
                A::P(resid),
                A::P(out),
                A::I(c as i32),
                A::F(div),
            ],
        )
    }

    fn control(&self, cur: u64, msg: u64, lp: &GLoop, j: usize, out: u64) -> Result<()> {
        let d = self.cfg.n_embd;
        self.launch(
            "ctl_cat",
            (1, 1),
            512,
            0,
            &[A::P(cur), A::P(msg), A::P(self.b.cat), A::I(d as i32)],
        )?;
        self.mv(&lp.down[j], self.b.cat, self.b.ctlg)?;
        self.mv(&lp.gain[j], self.b.ctlg, self.b.ga)?;
        self.mv(&lp.forget[j], self.b.ctlg, self.b.fo)?;
        self.launch(
            "ctl_combine",
            (d.div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(cur),
                A::P(msg),
                A::P(self.b.ga),
                A::P(self.b.fo),
                A::P(out),
                A::I(d as i32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        il: usize,
        ip: usize,
        slot: usize,
        blocks: &mut Vec<usize>,
        pool_next: &mut usize,
        msgs: Option<&GLoop>,
    ) -> Result<()> {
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
            inp = if l.swa {
                [b.inbuf; 3]
            } else {
                [b.inbuf, b.inbuf + fd, b.inbuf + 2 * fd]
            };
        }
        if let Some(lp) = msgs {
            for j in 0..3 {
                let out = b.ctlout + j as u64 * fd;
                self.control(inp[j], b.msg + j as u64 * fd, lp, j, out)?;
                inp[j] = out;
            }
        }
        let normed = [b.normed, b.normed + fd, b.normed + 2 * fd];
        let n_in = if l.swa {
            if msgs.is_some() {
                for j in 0..3 {
                    self.rmsnorm(inp[j], l.attn_norm, normed[j], d, 1)?;
                }
                normed
            } else {
                self.rmsnorm(inp[0], l.attn_norm, normed[0], d, 1)?;
                [normed[0]; 3]
            }
        } else {
            self.rmsnorm(inp[0], l.q_inp_norm, normed[0], d, 1)?;
            self.rmsnorm(inp[1], l.k_inp_norm, normed[1], d, 1)?;
            self.rmsnorm(inp[2], l.v_inp_norm, normed[2], d, 1)?;
            normed
        };

        self.mv(&l.wq, n_in[0], b.q)?;
        self.mv(&l.wk, n_in[1], b.kr)?;
        self.mv(&l.wv, n_in[2], b.vr)?;
        self.mv(&l.wrel, n_in[0], b.r)?;
        self.mv(&l.sink_proj, n_in[0], b.sinks)?;
        self.mv(&l.wgate, n_in[0], b.gate)?;
        let (mut kdyn, mut vdyn) = (None, None);
        if let (Some(kp), Some(vp)) = (&l.k_conv_proj, &l.v_conv_proj) {
            self.mv(kp, n_in[1], b.kd)?;
            self.mv(vp, n_in[2], b.vd)?;
            kdyn = Some((b.kd, c.n_head_kv));
            vdyn = Some((b.vd, c.n_head_kv));
        }
        self.conv(b.kr, l.k_conv, kdyn, s.hist_k, 0, b.kbuf, kvd)?;
        self.conv(b.vr, l.v_conv, vdyn, s.hist_v, 0, b.vbuf, kvd)?;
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
        self.copy(b.cur, b.ffn_inp, d)?;
        self.mix(blocks, b.cur, l.ffn_res_query, 1, b.x)?;
        let mut xp = b.x;
        if let Some(lp) = msgs {
            self.control(b.x, b.msg + 3 * fd, lp, 3, b.ctlout)?;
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
            &[
                A::P(b.rlog),
                A::P(l.exp_probs_b),
                A::P(b.ids),
                A::P(b.w),
                A::I(c.n_expert as i32),
                A::I(k as i32),
                A::F(c.expert_w_scale),
            ],
        )?;
        self.trace_route(slot)?;
        self.gemv(&l.gate_up, b.ids, b.xn, 0, b.gu, 2 * c.n_ff_exp, k)?;
        self.launch(
            "moe_situ",
            (c.n_ff_exp.div_ceil(256) as u32, k as u32),
            256,
            0,
            &[
                A::P(b.gu),
                A::P(l.gate_up_scale),
                A::P(b.ids),
                A::P(b.h),
                A::I(c.n_ff_exp as i32),
                A::F(c.situ_beta),
                A::F(c.situ_lb),
            ],
        )?;
        self.gemv(&l.down, b.ids, b.h, c.n_ff_exp, b.dy, d, k)?;
        self.launch(
            "moe_combine",
            (d.div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(b.dy),
                A::P(b.w),
                A::P(l.down_scale),
                A::P(b.ids),
                A::I(k as i32),
                A::P(b.moe),
                A::I(d as i32),
            ],
        )?;
        self.conv(
            b.moe,
            l.ffn_post_conv,
            None,
            s.hist_ffn,
            b.ffn_inp,
            b.cur,
            d,
        )?;
        Ok(())
    }

    /// mix2: attention over the depth into `out`, and the RMS-normalized copy with weights `w` into `outn`.
    fn mix2(
        &self,
        blocks: &[usize],
        cur: u64,
        queries: u64,
        nq: usize,
        out: u64,
        w: [u64; 3],
        outn: u64,
    ) -> Result<()> {
        self.mix2c(blocks, cur, queries, nq, out, w, outn, None)
    }

    /// mix2 with the short convolution that writes `cur` done first in the same kernel:
    /// conv = (x, weights, hist, residual or 0)
    #[allow(clippy::too_many_arguments)]
    fn mix2c(
        &self,
        blocks: &[usize],
        cur: u64,
        queries: u64,
        nq: usize,
        out: u64,
        w: [u64; 3],
        outn: u64,
        conv: Option<(u64, u64, u64, u64)>,
    ) -> Result<()> {
        if blocks.len() > 5 {
            bail!("too many blocks for mix");
        }
        let (cx, cw, ch, cr) = conv.unwrap_or((0, 0, 0, 0));
        let cdiv = ((self.cfg.n_conv + 1) as f32).sqrt();
        let mut idx = [0i32; 6];
        for (i, &b) in blocks.iter().enumerate() {
            idx[i] = b as i32;
        }
        let mut args = vec![A::P(self.b.pool)];
        args.extend(idx.iter().map(|&v| A::I(v)));
        args.extend([
            A::I(blocks.len() as i32),
            A::P(cur),
            A::P(queries),
            A::I(nq as i32),
            A::P(out),
            A::I(self.cfg.n_embd as i32),
            A::P(w[0]),
            A::P(w[1]),
            A::P(w[2]),
            A::F(self.cfg.eps),
            A::P(outn),
            A::P(cx),
            A::P(cw),
            A::P(ch),
            A::P(cr),
            A::F(cdiv),
        ]);
        // spread over several CTAs (mix3, grid barrier) unless INKWELL_MIX_CTAS=1
        let nc: usize = std::env::var("INKWELL_MIX_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(9).clamp(1, 36);
        if nc > 1 {
            args.extend([A::P(self.b.mixpart), A::P(self.b.mixbar)]);
            return self.launch("mix3", (nc as u32, 1), 256, 0, &args);
        }
        self.launch("mix2", (1, 1), 1024, 0, &args)
    }

    /// Loop controllers j0..j0+n (q, k, v = 0, 1, 2; ffn = 3) on inputs inp[i] with messages msg + (j0+i)*d.
    fn control2(&self, lp: &GLoop, j0: usize, inp: &[u64], outs: &[u64]) -> Result<()> {
        let d = self.cfg.n_embd;
        let fd = (d * 4) as u64;
        let n = inp.len();
        let pick = |v: &[u64], i: usize| v[i.min(n - 1)];
        let msg = |i: usize| self.b.msg + (j0 + i.min(n - 1)) as u64 * fd;
        let rank = lp.down[0].rows;
        let v2 = d % 4 == 0 && !env_flag("INKWELL_CTL1");
        self.launch(
            if v2 { "ctl_down2" } else { "ctl_down" },
            if v2 { (rank as u32, n as u32) } else { (rank.div_ceil(4) as u32, n as u32) },
            if v2 { 256 } else { 128 },
            0,
            &[
                A::P(pick(inp, 0)),
                A::P(pick(inp, 1)),
                A::P(pick(inp, 2)),
                A::P(msg(0)),
                A::P(msg(1)),
                A::P(msg(2)),
                A::P(lp.down[j0].ptr),
                A::P(lp.down[(j0 + 1).min(3)].ptr),
                A::P(lp.down[(j0 + 2).min(3)].ptr),
                A::P(self.b.ctlg),
                A::I(rank as i32),
                A::I(d as i32),
            ],
        )?;
        self.launch(
            "ctl_up",
            (d.div_ceil(8) as u32, n as u32),
            256,
            0,
            &[
                A::P(pick(inp, 0)),
                A::P(pick(inp, 1)),
                A::P(pick(inp, 2)),
                A::P(msg(0)),
                A::P(msg(1)),
                A::P(msg(2)),
                A::P(lp.gain[j0].ptr),
                A::P(lp.gain[(j0 + 1).min(3)].ptr),
                A::P(lp.gain[(j0 + 2).min(3)].ptr),
                A::P(lp.forget[j0].ptr),
                A::P(lp.forget[(j0 + 1).min(3)].ptr),
                A::P(lp.forget[(j0 + 2).min(3)].ptr),
                A::P(self.b.ctlg),
                A::P(pick(outs, 0)),
                A::P(pick(outs, 1)),
                A::P(pick(outs, 2)),
                A::I(rank as i32),
                A::I(d as i32),
            ],
        )
    }

    fn run_layer(
        &self,
        il: usize,
        ip: usize,
        slot: usize,
        blocks: &mut Vec<usize>,
        pool_next: &mut usize,
        msgs: Option<&GLoop>,
    ) -> Result<()> {
        if env_flag("INKWELL_V1") {
            self.layer(il, ip, slot, blocks, pool_next, msgs)
        } else {
            self.layer2(il, ip, slot, blocks, pool_next, msgs)
        }
    }

    fn quant(&self, x: u64, n: usize, nvec: usize) -> Result<()> {
        self.launch(
            "quant_q8s",
            (1, nvec as u32),
            256,
            0,
            &[
                A::P(x),
                A::P(self.b.xqa),
                A::P(self.b.xda),
                A::P(self.b.xsa),
                A::I(n as i32),
            ],
        )
    }

    fn qmulti(&self, jobs: (u64, usize, usize), max_row_bytes: usize) -> Result<()> {
        self.launch(
            "gemv_qmulti",
            (jobs.2 as u32, 1),
            256,
            {
                let _ = max_row_bytes;
                0
            },
            &[A::P(jobs.0), A::I(jobs.1 as i32), A::I(QRPC as i32)],
        )
    }

    /// One layer visit with the fused kernels.
    #[allow(clippy::too_many_arguments)]
    fn layer2(
        &self,
        il: usize,
        ip: usize,
        slot: usize,
        blocks: &mut Vec<usize>,
        pool_next: &mut usize,
        msgs: Option<&GLoop>,
    ) -> Result<()> {
        let c = &self.cfg;
        let b = &self.b;
        let l = &self.layers[il];
        let s = &self.slots[slot];
        let d = c.n_embd;
        let fd = (d * 4) as u64;
        let normed = [b.normed, b.normed + fd, b.normed + 2 * fd];
        let norm_w = if l.swa {
            [l.attn_norm, l.attn_norm, l.attn_norm]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };

        // attention inputs, normalized into `normed`
        let sep;
        match (l.attn_res_query, msgs) {
            (Some(q), None) => {
                let nq = if l.swa { 1 } else { 3 };
                self.mix2(blocks, b.cur, q, nq, b.inbuf, norm_w, b.normed)?;
                sep = !l.swa;
            }
            (Some(q), Some(lp)) => {
                let nq = if l.swa { 1 } else { 3 };
                self.mix2(blocks, b.cur, q, nq, b.inbuf, [0; 3], 0)?;
                let inp: Vec<u64> = if l.swa {
                    vec![b.inbuf; 3]
                } else {
                    vec![b.inbuf, b.inbuf + fd, b.inbuf + 2 * fd]
                };
                let outs = [b.ctlout, b.ctlout + fd, b.ctlout + 2 * fd];
                self.control2(lp, 0, &inp, &outs)?;
                for j in 0..3 {
                    self.rmsnorm(outs[j], norm_w[j], normed[j], d, 1)?;
                }
                sep = true;
            }
            (None, None) => {
                if !l.swa {
                    bail!("layer without attention residual query must be a SWA layer");
                }
                self.rmsnorm(b.cur, l.attn_norm, normed[0], d, 1)?;
                sep = false;
            }
            (None, Some(_)) => bail!("looped layer without attention residual query"),
        }
        let qdense = env_flag("INKWELL_Q8_DENSE");
        if qdense {
            self.quant(b.normed, d, if sep { 3 } else { 1 })?;
            let maxrb = [l.wq, l.wk, l.wv, l.wgate, l.wrel, l.sink_proj]
                .iter()
                .chain(l.k_conv_proj.iter())
                .map(|w| w.row_bytes)
                .max()
                .unwrap();
            self.qmulti(if sep { l.qjobs_sep } else { l.qjobs_same }, maxrb)?;
        } else {
            let (jobs, njobs, ctas) = if sep { l.jobs_sep } else { l.jobs_same };
            self.launch(
                "gemv_multi",
                (ctas as u32, 1),
                256,
                (d * 4) as u32,
                &[A::P(jobs), A::I(njobs as i32)],
            )?;
        }
        let rows = 2 * c.n_head + 2 * c.n_head_kv;
        let full = l.k_conv_proj.is_some();
        self.launch(
            "qkv_conv_post",
            ((rows * 32).div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(b.q),
                A::P(b.kr),
                A::P(b.vr),
                A::P(b.r),
                A::P(l.q_clip),
                A::P(l.rel_clip),
                A::P(l.k_conv),
                A::P(l.v_conv),
                A::P(if full { b.kd } else { 0 }),
                A::P(if full { b.vd } else { 0 }),
                A::P(s.hist_k),
                A::P(s.hist_v),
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
        if env_flag("INKWELL_ATTN_V1") {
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
                ],
            )?;
        } else {
            // the kernel divides the keys visible now among the splits; window layers 16 (8 left the GPU half idle:
            // 64 CTAs), full layers 72 splits = whole waves
            // of 2 x 36 SMs (8 kv heads x 72 = 576 CTAs)
            let nsplit = if l.swa { std::env::var("INKWELL_SWA_SPLITS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16).clamp(1, AS_SPLITS) } else { AS_SPLITS };
            let chunk = 0usize;
            // quantized full-context layers: Q.K in integers (attn_split_dq) unless INKWELL_ATTN_FP32=1
            let an = if !l.swa && s.kvd != 0 && !env_flag("INKWELL_ATTN_FP32") { "attn_split_dq" } else { "attn_split" };
            self.launch(
                an,
                (c.n_head_kv as u32, nsplit as u32),
                128,
                0,
                &[
                    A::P(b.q),
                    A::P(b.r),
                    A::P(s.kcache),
                    A::P(s.vcache),
                    A::P(l.rel_bias),
                    A::P(b.pos),
                    A::P(b.part_ml),
                    A::P(b.part_acc),
                    A::I(c.n_head as i32),
                    A::I(c.n_head_kv as i32),
                    A::I(c.n_rel as i32),
                    A::I(extent as i32),
                    A::I(if l.swa { c.n_swa as i32 } else { 0 }),
                    A::I(s.cache_len as i32),
                    A::F(1.0 / (c.head_dim as f32).sqrt()),
                    A::I(chunk as i32),
                    A::I(nsplit as i32),
                    A::P(s.kvd),
                ],
            )?;
            self.launch(
                "attn_combine",
                (c.n_head as u32, 1),
                128,
                0,
                &[
                    A::P(b.part_ml),
                    A::P(b.part_acc),
                    A::P(b.sinks),
                    A::P(b.gate),
                    A::P(b.att),
                    A::I(nsplit as i32),
                ],
            )?;
        }
        if qdense {
            let nh = c.n_head * c.head_dim;
            self.quant(b.att, nh, 1)?;
            self.qmulti(l.qjob_wo, l.wo.row_bytes)?;
        } else {
            self.mv(&l.wo, b.att, b.ao)?;
        }
        self.lora_o(il, b.att, b.ao, 1)?;
        // the attention output into ffn_inp: a new block starts (cur joins the blocks) or the residual adds;
        // the convolution runs inside mix2 (INKWELL_CONV_SEP=1: its own kernel)
        let resid = if ip % c.block == 0 {
            let p = *pool_next;
            *pool_next += 1;
            self.copy(b.cur, self.pool(p), d)?;
            blocks.push(p);
            0
        } else {
            b.cur
        };
        let cv = if env_flag("INKWELL_CONV_SEP") {
            self.conv(b.ao, l.attn_post_conv, None, s.hist_attn, resid, b.ffn_inp, d)?;
            None
        } else {
            Some((b.ao, l.attn_post_conv, s.hist_attn, resid))
        };
        match msgs {
            None => self.mix2c(
                blocks,
                b.ffn_inp,
                l.ffn_res_query,
                1,
                b.x,
                [l.ffn_norm, 0, 0],
                b.xn,
                cv,
            )?,
            Some(lp) => {
                self.mix2c(blocks, b.ffn_inp, l.ffn_res_query, 1, b.x, [0; 3], 0, cv)?;
                self.control2(lp, 3, &[b.x], &[b.ctlout])?;
                self.rmsnorm(b.ctlout, l.ffn_norm, b.xn, d, 1)?;
            }
        }
        // MoE
        let k = c.n_expert_used;
        self.launch(
            "router_topk",
            (c.n_expert as u32, 1),
            128,
            0,
            &[
                A::P(l.gate_inp.ptr),
                A::P(b.xn),
                A::P(b.rlog),
                A::P(l.exp_probs_b),
                A::P(b.ids),
                A::P(b.w),
                A::I(c.n_expert as i32),
                A::I(k as i32),
                A::F(c.expert_w_scale),
                A::I(d as i32),
                A::P(b.counter),
                A::P(b.xq),
                A::P(b.xd),
            ],
        )?;
        self.trace_route(slot)?;
        if let Some(lr) = &self.lru {
            self.lru_visit(lr, il)?;
        }
        let stage = !env_flag("INKWELL_NO_STAGE");
        let rpc: usize = std::env::var("INKWELL_RPC")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if stage { 4 } else { 32 });
        // threads per expert CTA: one warp per staged row (INKWELL_MOE_THREADS overrides)
        let mt: u32 = std::env::var("INKWELL_MOE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        let smem = |w: &GT| {
            if stage {
                (rpc * w.row_bytes + 32) as u32
            } else {
                0
            }
        };
        let kname = |n: &'static str| -> String {
            if stage {
                n.replace("moe_q8_", "moe_q8s_")
            } else {
                n.to_string()
            }
        };
        let q8_name = |t: GgmlType| -> Result<&'static str> {
            Ok(match t {
                GgmlType::IQ2_XXS => "moe_q8_iq2_xxs",
                GgmlType::IQ2_XS => "moe_q8_iq2_xs",
                GgmlType::IQ2_S => "moe_q8_iq2_s",
                GgmlType::IQ3_XXS => "moe_q8_iq3_xxs",
                GgmlType::NVFP4 => "moe_q8_nvfp4",
                GgmlType::IQ4_NL => "moe_q8_iq4_nl",
                GgmlType::Q2_0 => "moe_q8_q2_0",
                GgmlType::IQ1_S => "moe_q8_iq1_s",
                GgmlType::IQ4_XS => "moe_q8_iq4_xs",
                _ => "",
            })
        };
        // experts of other types (e.g. a fine-tuned GGUF exported as Q4_K_M): the float GEMV path
        let gu_int = !q8_name(l.gate_up.ty)?.is_empty();
        let dn_int = !q8_name(l.down.ty)?.is_empty();
        // (xn quantized into xq by router_topk)
        let gt = &l.gate_up;
        if !gu_int {
            self.gemv(gt, b.ids, b.xn, 0, b.gu, 2 * c.n_ff_exp, k)?;
        } else {
            self.launch(
                &kname(q8_name(gt.ty)?),
                (gt.rows.div_ceil(rpc) as u32, k as u32),
                mt,
                smem(gt),
                &[
                    A::P(gt.ptr),
                    A::L(gt.ms()),
                    A::I(gt.row_bytes as i32),
                    A::P(b.ids),
                    A::P(b.xq),
                    A::P(b.xd),
                    A::I(0),
                    A::P(b.gu),
                    A::I(gt.rows as i32),
                    A::I(gt.cols as i32),
                    A::I(rpc as i32),
                ],
            )?;
        }
        let dt = &l.down;
        if !dn_int {
            self.launch(
                "moe_situ",
                (c.n_ff_exp.div_ceil(256) as u32, k as u32),
                256,
                0,
                &[
                    A::P(b.gu),
                    A::P(l.gate_up_scale),
                    A::P(b.ids),
                    A::P(b.h),
                    A::I(c.n_ff_exp as i32),
                    A::F(c.situ_beta),
                    A::F(c.situ_lb),
                ],
            )?;
            self.gemv(dt, b.ids, b.h, c.n_ff_exp, b.dy, d, k)?;
        } else {
            self.launch(
                "situ_q8",
                (1, k as u32),
                256,
                0,
                &[
                    A::P(b.gu),
                    A::P(l.gate_up_scale),
                    A::P(b.ids),
                    A::F(c.situ_beta),
                    A::F(c.situ_lb),
                    A::P(b.xq),
                    A::P(b.xd),
                    A::I(c.n_ff_exp as i32),
                ],
            )?;
            self.launch(
                &kname(q8_name(dt.ty)?),
                (dt.rows.div_ceil(rpc) as u32, k as u32),
                mt,
                smem(dt),
                &[
                    A::P(dt.ptr),
                    A::L(dt.ms()),
                    A::I(dt.row_bytes as i32),
                    A::P(b.ids),
                    A::P(b.xq),
                    A::P(b.xd),
                    A::I(c.n_ff_exp as i32),
                    A::P(b.dy),
                    A::I(dt.rows as i32),
                    A::I(dt.cols as i32),
                    A::I(rpc as i32),
                ],
            )?;
        }
        self.launch(
            "conv_moe",
            (d.div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(b.dy),
                A::P(b.w),
                A::P(l.down_scale),
                A::P(b.ids),
                A::I(k as i32),
                A::P(l.ffn_post_conv),
                A::P(s.hist_ffn),
                A::P(b.ffn_inp),
                A::P(b.cur),
                A::I(d as i32),
            ],
        )?;
        Ok(())
    }

    /// Record the forward pass of the token in d_tok at d_pos, ending with the argmax (next token) and pos += 1.
    fn record(&self) -> Result<()> {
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
            self.run_layer(il, il, il, &mut blocks, &mut pool_next, None)?;
        }
        let prelude = pool_next;
        pool_next += 1;
        self.copy(b.cur, self.pool(prelude), d)?;
        let prelude_blocks = blocks.clone();
        let n_core = c.core_end - c.core_start;
        for pass in 0..c.n_passes {
            let mut bank: Option<(Vec<usize>, usize)> = None;
            if pass > 0 {
                let bo = pool_next;
                pool_next += 1;
                self.copy(b.cur, self.pool(bo), d)?;
                bank = Some((blocks[prelude_blocks.len() + 1..].to_vec(), bo));
                self.copy(self.pool(prelude), b.cur, d)?;
                blocks = prelude_blocks.clone();
            }
            for ip in c.core_start..c.core_end {
                let slot = if pass == 0 {
                    ip
                } else {
                    c.n_phys + (pass - 1) * n_core + (ip - c.core_start)
                };
                let lp = &self.loops[ip - c.core_start];
                let msgs = if let Some((bk, bo)) = &bank {
                    self.mix2(bk, self.pool(*bo), lp.query, 4, b.msg, [0; 3], 0)?;
                    Some(lp)
                } else {
                    None
                };
                self.run_layer(ip, ip, slot, &mut blocks, &mut pool_next, msgs)?;
            }
        }
        for il in c.core_end..c.n_phys {
            self.run_layer(il, il, il, &mut blocks, &mut pool_next, None)?;
        }
        if pool_next > POOL {
            bail!("pool overflow");
        }
        self.mix2(
            &blocks,
            b.cur,
            self.output_res_query,
            1,
            b.x,
            [self.output_norm, 0, 0],
            b.xn,
        )?;
        if env_flag("INKWELL_Q8_DENSE") {
            self.quant(b.xn, d, 1)?;
            self.qmulti(self.qjob_lm, self.output.row_bytes)?;
        } else {
            self.mv(&self.output, b.xn, b.logits)?;
        }
        if self.trace_on && self.alts_on {
            self.launch(
                "top_alts",
                (1, 1),
                1024,
                0,
                &[A::P(b.logits), A::I(c.n_vocab as i32), A::F(c.softcap), A::P(self.tr.alts)],
            )?;
        }
        self.sample_kernel()?;
        Ok(())
    }

    /// Expert cache, after the router of a generation visit of layer `il`: mark the picks, swap the ones in RAM into
    /// the least recently used VRAM places (kernels15.cu).
    fn lru_visit(&self, lr: &ExpertLru, il: usize) -> Result<()> {
        if lr.ms.get(il).is_none_or(|m| m[0] == 0) {
            return Ok(());
        }
        let c = &self.cfg;
        self.launch(
            "expert_lru",
            (1, 1),
            256,
            0,
            &[
                A::I(il as i32),
                A::P(self.b.ids),
                A::I(c.n_expert_used as i32),
                A::I(c.n_expert as i32),
                A::I(lr.n_slots as i32),
                A::P(lr.loc),
                A::P(lr.owner),
                A::P(lr.age),
                A::P(lr.slot_cls),
                A::P(lr.g_cls),
                A::P(lr.slot_gu),
                A::P(lr.slot_dn),
                A::P(lr.hs_gu),
                A::P(lr.hs_dn),
                A::P(lr.tabs),
                A::P(lr.cls_n16),
                A::P(lr.tick),
                A::P(lr.swaps),
                A::P(lr.stats),
                A::I(lr.n_base as i32),
                A::P(lr.home),
            ],
        )?;
        let g: u32 = std::env::var("INKWELL_LRU_CTAS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        self.launch("expert_swap", (g, 2 * c.n_expert_used as u32), 256, 0, &[A::P(lr.swaps)])
    }

    /// Before `n` more positions of KV are written at the position: elastic places too close to the end of the KV
    /// leave, and, when the position went down (a new or shorter conversation), the places past it come back.
    pub(crate) fn kv_write(&self, n: usize) -> Result<()> {
        let end = self.kv_at.get() + n;
        self.kv_at.set(end);
        self.kv_reach(end)
    }

    /// The KV rows [0, end) are about to be written (or hold the conversation): see `kv_write`.
    pub(crate) fn kv_reach(&self, end: usize) -> Result<()> {
        let Some(lr) = &self.lru else { return Ok(()) };
        let Some(el) = &lr.el else { return Ok(()) };
        let need = end + ELASTIC_MARGIN;
        let keep = el.tok.iter().take_while(|&&t| t >= need + ELASTIC_STEP).count();
        let act = el.n_active.get();
        if self.kv_lowered.replace(false) && keep > act {
            self.elastic_set(lr, el, act, keep, true)?;
        } else if act > 0 && el.tok[act - 1] < need {
            self.elastic_set(lr, el, keep, act, false)?;
        }
        Ok(())
    }

    /// Elastic places [a, b): put to use and fill with the most used experts in RAM (`on`), or retire (their
    /// experts go back to their places in RAM, no bytes move) and clear them.
    fn elastic_set(&self, lr: &ExpertLru, el: &Elastic, a: usize, b: usize, on: bool) -> Result<()> {
        let ne = self.cfg.n_expert;
        let n_g = self.cfg.n_phys * ne;
        let cs = self.stream.cu_stream();
        let (mut loc, mut owner, mut home, mut cls, mut age, mut tick) =
            (vec![0i32; n_g], vec![0i32; lr.n_slots], vec![0i32; n_g], vec![0i32; lr.n_slots], vec![0u32; lr.n_slots], [0u32]);
        self.stream.synchronize()?;
        unsafe {
            result::memcpy_dtoh_async(&mut loc, lr.loc, cs)?;
            result::memcpy_dtoh_async(&mut owner, lr.owner, cs)?;
            result::memcpy_dtoh_async(&mut home, lr.home, cs)?;
            result::memcpy_dtoh_async(&mut cls, lr.slot_cls, cs)?;
            result::memcpy_dtoh_async(&mut age, lr.age, cs)?;
            result::memcpy_dtoh_async(&mut tick, lr.tick, cs)?;
        }
        self.stream.synchronize()?;
        let mut moved = 0usize;
        if on {
            // the experts in RAM, most used first
            let mut cold: Vec<usize> = (0..n_g).filter(|&g| loc[g] < 0 && loc[g] != i32::MIN && el.g_cls[g] >= 0).collect();
            cold.sort_by(|&x, &y| el.share[y].total_cmp(&el.share[x]).then(x.cmp(&y)));
            let mut used = vec![false; cold.len()];
            for k in a..b {
                let s = lr.n_base + el.base + k;
                if el.lazy {
                    owner[s] = -1;
                    cls[s] = el.cls[k];
                    age[s] = 0;
                    continue;
                }
                let [(pa, na), (pb, nb)] = el.pieces[k];
                // a place takes an expert of the size it was carved for
                let pick = cold.iter().enumerate().find(|&(i, &g)| !used[i] && lr.ms[g / ne] == [na, nb]);
                cls[s] = -1;
                owner[s] = -1;
                age[s] = 0;
                if let Some((i, &g)) = pick {
                    used[i] = true;
                    let h = (-loc[g] - 1) as usize;
                    unsafe {
                        result::memcpy_htod_async(pa, std::slice::from_raw_parts(lr.hs_gu_cpu[h] as *const u8, na), cs)?;
                        result::memcpy_htod_async(pb, std::slice::from_raw_parts(lr.hs_dn_cpu[h] as *const u8, nb), cs)?;
                    }
                    home[g] = h as i32;
                    loc[g] = s as i32;
                    owner[s] = g as i32;
                    cls[s] = el.g_cls[g];
                    age[s] = tick[0];
                    moved += na + nb;
                }
            }
        } else {
            for k in a..b {
                let s = lr.n_base + el.base + k;
                let go = owner[s];
                if go >= 0 {
                    loc[go as usize] = -home[go as usize] - 1;
                }
                owner[s] = -1;
                cls[s] = -1;
                for &(p, n) in &el.pieces[k] {
                    unsafe { result::memset_d8_async(p, 0, n, cs) }?;
                }
            }
        }
        unsafe {
            result::memcpy_htod_async(lr.loc, &loc, cs)?;
            result::memcpy_htod_async(lr.owner, &owner, cs)?;
            result::memcpy_htod_async(lr.home, &home, cs)?;
            result::memcpy_htod_async(lr.slot_cls, &cls, cs)?;
            result::memcpy_htod_async(lr.age, &age, cs)?;
        }
        for il in 0..self.cfg.n_phys {
            if lr.ms[il][0] == 0 {
                continue;
            }
            for (kind, (sl, hs)) in [(&lr.slot_gu_h, &lr.hs_gu_dev), (&lr.slot_dn_h, &lr.hs_dn_dev)].into_iter().enumerate() {
                let tab: Vec<u64> = (0..ne)
                    .map(|e| { let x = loc[il * ne + e]; if x >= 0 { sl[x as usize] } else { hs[(-x - 1) as usize] } })
                    .collect();
                unsafe { result::memcpy_htod_async(el.tabs[2 * il + kind], &tab, cs) }?;
            }
        }
        self.stream.synchronize()?;
        el.n_active.set(if on { b } else { a });
        lr.dirty.set(true);
        if env_flag("INKWELL_ELASTIC_LOG") {
            eprintln!(
                "{}: {} {} (now {} in use), {:.0} MB copied",
                el.what,
                if on { "filled" } else { "retired" },
                b - a,
                el.n_active.get(),
                moved as f64 / 1e6
            );
        }
        Ok(())
    }

    /// The buffers of prompt reading for the chunk being read.
    pub(crate) fn pbuf(&self) -> &prefill::PBufs {
        match &self.pbig {
            Some(b) if self.big_on.get() => b,
            _ => &self.pb,
        }
    }

    /// Before a chunk of `t` tokens: pick its buffers; a chunk that needs lent ones takes them back from the expert
    /// cache (their experts go back to RAM, no bytes move): a large chunk all of them, a staged one those in the
    /// staging buffers.
    pub(crate) fn chunk_bufs(&self, t: usize) -> Result<()> {
        let big = self.pbig.is_some() && t > self.small_pt;
        self.big_on.set(big);
        let Some(lr) = &self.lru else { return Ok(()) };
        let Some(l) = &lr.loan else { return Ok(()) };
        let keep = if big {
            0
        } else if self.stage.is_some() && t >= prefill::STAGE_MIN_TOKENS {
            lr.loan_block
        } else {
            return Ok(());
        };
        let n = l.n_active.get();
        if n > keep {
            self.elastic_set(lr, l, keep, n, false)?;
        }
        Ok(())
    }

    /// Before a step of generation: the lent places go back to the expert cache, filled with the most used experts
    /// in RAM.
    fn loan_out(&self) -> Result<()> {
        let Some(lr) = &self.lru else { return Ok(()) };
        let Some(l) = &lr.loan else { return Ok(()) };
        let n = l.n_active.get();
        if n < l.pieces.len() {
            // the staging copies of the last chunk are done before their buffers take experts
            if let Some(st) = &self.stage {
                st.copy.synchronize()?;
            }
            self.elastic_set(lr, l, n, l.pieces.len(), true)?;
        }
        Ok(())
    }

    /// Expert cache counters since the load: [swaps, picks, bytes brought into VRAM]. None without the cache.
    pub fn lru_stats(&self) -> Result<Option<[u64; 3]>> {
        let Some(lr) = &self.lru else { return Ok(None) };
        let mut v = [0u64; 3];
        self.stream.synchronize()?;
        unsafe { result::memcpy_dtoh_async(&mut v, lr.stats, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(Some(v))
    }

    /// Per physical layer and expert: bytes of it in RAM now (the placement changes with the expert cache).
    pub fn host_experts_now(&self) -> Result<Vec<Vec<usize>>> {
        let Some(lr) = &self.lru else { return Ok(self.host_experts.clone()) };
        let ne = self.cfg.n_expert;
        let mut loc = vec![0i32; self.cfg.n_phys * ne];
        self.stream.synchronize()?;
        unsafe { result::memcpy_dtoh_async(&mut loc, lr.loc, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok((0..self.cfg.n_phys)
            .map(|il| (0..ne).map(|e| if loc[il * ne + e] < 0 && lr.ms[il][0] > 0 { self.expert_bytes[il] } else { 0 }).collect())
            .collect())
    }

    /// Prompt reading with the expert cache: when generation may have moved experts since the last time, rebuild
    /// from the placement on the GPU which experts of each layer the staging copies (the first ones of the layer in
    /// RAM, as many as a staging buffer holds) and the tables that read them from the staging buffers.
    pub(crate) fn lru_restage(&self) -> Result<()> {
        let (Some(lr), Some(st)) = (&self.lru, &self.stage) else { return Ok(()) };
        if !lr.dirty.get() {
            return Ok(());
        }
        self.stream.synchronize()?;
        st.copy.synchronize()?;
        let ne = self.cfg.n_expert;
        let n_phys = self.cfg.n_phys;
        let mut loc = vec![0i32; n_phys * ne];
        let cs = self.stream.cu_stream();
        unsafe { result::memcpy_dtoh_async(&mut loc, lr.loc, cs) }?;
        self.stream.synchronize()?;
        let mut ops: Vec<[Vec<(u64, u64, usize)>; 2]> = vec![[Vec::new(), Vec::new()]; n_phys];
        let mut tabs: Vec<(u64, Vec<u64>)> = Vec::new();
        for il in 0..n_phys {
            if lr.ms[il][0] == 0 {
                continue;
            }
            let l = &self.layers[il];
            // the experts of the layer in RAM, in the order of their places
            let mut cold: Vec<(usize, usize)> =
                (0..ne).filter_map(|e| { let x = loc[il * ne + e]; (x < 0).then(|| ((-x - 1) as usize, e)) }).collect();
            cold.sort_unstable();
            for (kind, w) in [&l.gate_up, &l.down].into_iter().enumerate() {
                if w.stage_tab[0] == 0 {
                    continue;
                }
                let ms = lr.ms[il][kind];
                let m = cold.len().min(lr.stage_cap[kind] / ms);
                let (slot_h, hs_dev, hs_cpu) =
                    if kind == 0 { (&lr.slot_gu_h, &lr.hs_gu_dev, &lr.hs_gu_cpu) } else { (&lr.slot_dn_h, &lr.hs_dn_dev, &lr.hs_dn_cpu) };
                for (i, &(h, _)) in cold[..m].iter().enumerate() {
                    let (src, off) = (hs_cpu[h], (i * ms) as u64);
                    match ops[il][kind].last_mut() {
                        Some(last) if last.0 + last.2 as u64 == src && last.1 + last.2 as u64 == off => last.2 += ms,
                        _ => ops[il][kind].push((src, off, ms)),
                    }
                }
                for k in 0..2 {
                    let mut tab: Vec<u64> = (0..ne)
                        .map(|e| {
                            let x = loc[il * ne + e];
                            if x >= 0 { slot_h[x as usize] } else { hs_dev[(-x - 1) as usize] }
                        })
                        .collect();
                    for (i, &(_, e)) in cold[..m].iter().enumerate() {
                        tab[e] = w.stage_dst[k] + (i * ms) as u64;
                    }
                    tabs.push((w.stage_tab[k], tab));
                }
            }
        }
        for (dst, tab) in &tabs {
            unsafe { result::memcpy_htod_async(*dst, tab, cs) }?;
        }
        self.stream.synchronize()?;
        *lr.stage_ops.borrow_mut() = ops;
        lr.dirty.set(false);
        Ok(())
    }

    /// Console telemetry: keep the experts chosen at this visit (decode), recorded only while tracing.
    fn trace_route(&self, slot: usize) -> Result<()> {
        if !self.trace_on {
            return Ok(());
        }
        let k = self.cfg.n_expert_used;
        self.launch(
            "route_trace",
            (1, 1),
            32,
            0,
            &[A::P(self.b.ids), A::P(self.b.w), A::P(self.tr.ids), A::P(self.tr.w), A::I(slot as i32), A::I(k as i32)],
        )
    }

    /// Console telemetry: count the experts chosen by the `n` (token, expert) pairs of a prefill chunk at a visit.
    pub(crate) fn trace_prefill(&self, ids: u64, n: usize, slot: usize) -> Result<()> {
        if !self.trace_on {
            return Ok(());
        }
        let ne = self.cfg.n_expert;
        self.launch(
            "route_hist_b",
            ((n.div_ceil(256) as u32).min(64), 1),
            256,
            0,
            &[A::P(ids), A::I(n as i32), A::I(ne as i32), A::P(self.tr.hist_pre + (4 * ne * slot) as u64)],
        )
    }

    /// Turn the console telemetry on or off. The kernels are part of the CUDA graphs, so the graphs are
    /// recorded again; while it is off, nothing of it runs.
    pub fn set_trace(&mut self, on: bool, alts: bool) -> Result<()> {
        let alts = on && alts;
        if on == self.trace_on && alts == self.alts_on {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.trace_on = on;
        self.alts_on = alts;
        self.pgraphs.borrow_mut().clear();
        if self.graph.is_some() {
            self.graph = None;
            self.capture()?;
        }
        Ok(())
    }

    pub fn tracing(&self) -> bool {
        self.trace_on
    }

    /// Number of layer visits per token (physical layers + the extra passes of the loop).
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

    /// After a decode step (the stream synchronized): what the token just computed did.
    pub fn read_trace(&self) -> Result<TokenTrace> {
        let n = self.slots.len() * self.cfg.n_expert_used;
        let mut ids = vec![0i32; n];
        let mut w = vec![0f32; n];
        let mut alts = [0f32; 10];
        let mut lru = [0u64; 3];
        let cs = self.stream.cu_stream();
        unsafe {
            result::memcpy_dtoh_async(&mut ids, self.tr.ids, cs)?;
            result::memcpy_dtoh_async(&mut w, self.tr.w, cs)?;
            if self.alts_on {
                result::memcpy_dtoh_async(&mut alts, self.tr.alts, cs)?;
            }
            if let Some(lr) = &self.lru {
                result::memcpy_dtoh_async(&mut lru, lr.stats, cs)?;
            }
        }
        self.stream.synchronize()?;
        let n_alt = if self.alts_on { 5 } else { 0 };
        Ok(TokenTrace {
            ids,
            w,
            alt_ids: alts[..n_alt].iter().map(|x| x.to_bits()).collect(),
            alt_p: alts[5..5 + n_alt].to_vec(),
            lru_bytes: self.lru.as_ref().map(|_| lru[2]),
        })
    }

    /// The per-visit expert counts accumulated by the prefill since the last call ([slot][expert]), then zero them.
    pub fn take_prefill_hist(&self) -> Result<Vec<i32>> {
        let n = self.slots.len() * self.cfg.n_expert;
        let mut h = vec![0i32; n];
        let cs = self.stream.cu_stream();
        unsafe {
            result::memcpy_dtoh_async(&mut h, self.tr.hist_pre, cs)?;
            result::memset_d8_async(self.tr.hist_pre, 0, 4 * n, cs)?;
        }
        self.stream.synchronize()?;
        Ok(h)
    }

    /// Softcap + greedy/sampled next token into d_tok, recorded at gen[pos], pos += 1.
    fn sample_kernel(&self) -> Result<()> {
        let b = &self.b;
        let c = &self.cfg;
        if !env_flag("INKWELL_SAMPLE_V1") {
            let parts = 96usize;
            let (pm, pi, ps) = (b.lsbuf, b.lsbuf + 4 * parts as u64, b.lsbuf + 8 * parts as u64);
            self.launch("lsamp1", (parts as u32, 1), 256, 0, &[A::P(b.logits), A::I(c.n_vocab as i32), A::F(c.softcap), A::P(pm), A::P(pi)])?;
            self.launch("lsamp2", (parts as u32, 1), 256, 0, &[A::P(b.logits), A::I(c.n_vocab as i32), A::P(b.temp_d), A::P(pm), A::P(ps)])?;
            return self.launch(
                "lsamp3",
                (1, 1),
                256,
                0,
                &[
                    A::P(b.logits),
                    A::I(c.n_vocab as i32),
                    A::P(b.temp_d),
                    A::P(b.rng),
                    A::P(pm),
                    A::P(pi),
                    A::P(ps),
                    A::I(parts as i32),
                    A::P(b.tok),
                    A::P(b.pos),
                    A::P(b.gen_buf),
                ],
            );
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

    /// Set the sampling temperature and seed; call before capture().
    pub fn set_sampling(&mut self, temp: f32, seed: u64) -> Result<()> {
        self.set_sampling_now(temp, seed)
    }

    /// Temperature and RNG seed live in device memory: they can change between requests without a new graph.
    pub fn set_sampling_now(&self, temp: f32, seed: u64) -> Result<()> {
        let v = [seed];
        unsafe { result::memcpy_htod_async(self.b.rng, &v, self.stream.cu_stream()) }?;
        let t = [temp];
        unsafe { result::memcpy_htod_async(self.b.temp_d, &t, self.stream.cu_stream()) }?;
        Ok(())
    }

    /// Set the position (the KV entries past it are overwritten by the next tokens).
    pub fn set_pos(&self, pos: usize) -> Result<()> {
        if pos < self.kv_at.get() {
            self.kv_lowered.set(true);
        }
        self.kv_at.set(pos);
        let v = [pos as i32];
        unsafe { result::memcpy_htod_async(self.b.pos, &v, self.stream.cu_stream()) }?;
        Ok(())
    }

    /// Copy the recurrent (convolution) state of every slot into snapshot i, or back from it.
    pub fn snapshot(&self, i: usize, restore: bool) -> Result<()> {
        let (src, dst) = if restore {
            (self.snaps[i], self.hist_all)
        } else {
            (self.hist_all, self.snaps[i])
        };
        unsafe { result::memcpy_dtod_async(dst, src, self.hist_bytes, self.stream.cu_stream()) }?;
        Ok(())
    }

    /// Clear the recurrent state and the position (a new conversation).
    pub fn reset(&self) -> Result<()> {
        unsafe {
            result::memset_d8_async(self.hist_all, 0, self.hist_bytes, self.stream.cu_stream())
        }?;
        self.set_pos(0)
    }

    /// The token the last step chose.
    pub fn next_token(&self) -> Result<u32> {
        let mut v = [0i32];
        unsafe { result::memcpy_dtoh_async(&mut v, self.b.tok, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(v[0] as u32)
    }

    /// Run one decode step on the token in d_tok.
    pub fn step_next(&self) -> Result<()> {
        self.step()
    }

    pub fn capture(&mut self) -> Result<()> {
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        self.record()?;
        let g = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )?;
        self.graph = g;
        Ok(())
    }

    fn step(&self) -> Result<()> {
        self.loan_out()?;
        self.kv_write(1)?;
        if let Some(lr) = &self.lru {
            lr.dirty.set(true);
        }
        match &self.graph {
            Some(g) => g.launch()?,
            None => self.record()?,
        }
        Ok(())
    }

    fn set_tok(&self, tok: u32) -> Result<()> {
        let v = [tok as i32];
        unsafe { result::memcpy_htod_async(self.b.tok, &v, self.stream.cu_stream()) }?;
        Ok(())
    }

    pub fn pos(&self) -> Result<usize> {
        let mut v = [0i32];
        unsafe { result::memcpy_dtoh_async(&mut v, self.b.pos, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(v[0] as usize)
    }

    /// The softcapped logits of the last step.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.cfg.n_vocab];
        unsafe { result::memcpy_dtoh_async(&mut v, self.b.logits, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(v)
    }

    /// Feed one token; returns the softcapped logits (unpadded vocabulary).
    pub fn forward_logits(&self, tok: u32) -> Result<Vec<f32>> {
        self.set_tok(tok)?;
        self.step()?;
        let mut v = vec![0f32; self.cfg.n_vocab];
        unsafe { result::memcpy_dtoh_async(&mut v, self.b.logits, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        let _ = self.n_vocab_pad;
        Ok(v)
    }

    /// Prefill the prompt token by token, then decode greedily n tokens on the GPU.
    pub fn generate(&self, prompt: &[u32], n: usize) -> Result<(Vec<u32>, f64, f64)> {
        let start = self.pos()?;
        if start + prompt.len() + n > self.max_ctx {
            bail!("context full");
        }
        let t0 = std::time::Instant::now();
        if std::env::var_os("INKWELL_SEQ_PREFILL").is_some() {
            for &t in prompt {
                self.set_tok(t)?;
                self.step()?;
            }
        } else {
            self.prefill(prompt)?;
        }
        self.stream.synchronize()?;
        let t_pp = t0.elapsed().as_secs_f64();
        // the last prompt step left its argmax in d_tok: every further step consumes it
        let t1 = std::time::Instant::now();
        for _ in 1..n {
            self.step()?;
        }
        self.stream.synchronize()?;
        let t_tg = t1.elapsed().as_secs_f64();
        let first = start + prompt.len() - 1;
        let mut v = vec![0i32; n];
        unsafe {
            result::memcpy_dtoh_async(
                &mut v,
                self.b.gen_buf + (4 * first) as u64,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        Ok((v.into_iter().map(|t| t as u32).collect(), t_pp, t_tg))
    }
}

#[allow(dead_code)]
fn _unused(_: Value) {}
