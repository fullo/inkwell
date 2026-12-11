//! Metal backend (macOS, Apple Silicon): the same public interface as the CUDA engine (src/gpu.rs), so that
//! the server, the chat, the console and the tools work unchanged. Chosen at compile time: a Windows or Linux
//! build contains only CUDA, a macOS build only Metal.
//!
//! Status: stage 1 of the port (docs: the plan in the thread "Portare Inkwell su Mac con Metal"): the device,
//! the GGUF file mapped into GPU-visible memory without a copy, the MSL kernels compiled at startup, and a
//! self-test (`inkwell metal-test`). The engine itself (generation, prompt reading) comes in the next stages;
//! until then `Engine::new` returns an error that says so.

pub mod dev;
pub mod selftest;

use crate::gguf::{Gguf, TensorInfo};
use crate::model::Config;
use anyhow::{Result, bail};
pub use crate::shared::{KvMode, PT, PT_MAX, forced_chunk};
use dev::{Buf, Dev, PAGE};

const KERNELS: &str = include_str!("kernels.metal");

/// The MSL source: the kernels with the lookup tables of src/tables.rs inserted after the type names.
pub fn source() -> String {
    fn arr<T: std::fmt::Display>(name: &str, ty: &str, v: &[T]) -> String {
        let body: Vec<String> = v.iter().map(|x| x.to_string()).collect();
        format!("constant {ty} {name}[{}] = {{{}}};\n", v.len(), body.join(","))
    }
    use crate::tables::*;
    let hex = |v: &[u64]| v.iter().map(|x| format!("0x{x:x}ul")).collect::<Vec<_>>();
    let mut t = String::new();
    t += &arr("KSIGNS_IQ2XS", "uchar", &KSIGNS_IQ2XS);
    t += &arr("IQ2XXS_GRID", "ulong", &hex(&IQ2XXS_GRID));
    t += &arr("IQ2XS_GRID", "ulong", &hex(&IQ2XS_GRID));
    t += &arr("IQ2S_GRID", "ulong", &hex(&IQ2S_GRID));
    t += &arr("IQ3XXS_GRID", "uint", &IQ3XXS_GRID);
    t += &arr("KVALUES_IQ4NL", "char", &KVALUES_IQ4NL);
    t += &arr("KVALUES_FP4", "char", &KVALUES_FP4);
    t += &arr("IQ1S_GRID", "ulong", &hex(&IQ1S_GRID));
    KERNELS.replacen("// @TABLES@", &t, 1)
}

/// The MSL kernel name of the GEMV for a weight type.
pub fn gemv_name(t: crate::gguf::GgmlType) -> Option<&'static str> {
    use crate::gguf::GgmlType::*;
    Some(match t {
        F32 => "gemv_f32",
        F16 => "gemv_f16",
        BF16 => "gemv_bf16",
        Q8_0 => "gemv_q8_0",
        Q4_K => "gemv_q4_k",
        Q5_K => "gemv_q5_k",
        Q6_K => "gemv_q6_k",
        IQ2_XXS => "gemv_iq2_xxs",
        IQ2_XS => "gemv_iq2_xs",
        IQ2_S => "gemv_iq2_s",
        IQ3_XXS => "gemv_iq3_xxs",
        IQ4_NL => "gemv_iq4_nl",
        NVFP4 => "gemv_nvfp4",
        Q2_0 => "gemv_q2_0",
        IQ1_S => "gemv_iq1_s",
        IQ4_XS => "gemv_iq4_xs",
        Other(_) => return None,
    })
}

/// KV cache on disk: the file format is shared (crate::kvfile); the engine side comes with the engine.
pub mod kvdisk {
    pub use crate::kvfile::*;
}

/// Nothing to set up: Metal is part of macOS.
pub fn setup_cuda_path() {}

/// Memory the GPU may still use: what macOS recommends for the GPU (recommendedMaxWorkingSetSize, about two
/// thirds to three quarters of the unified memory) minus what this process already allocated on it.
pub fn free_vram() -> Result<usize> {
    let d = objc2_metal::MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow::anyhow!("no Metal device"))?;
    use objc2_metal::MTLDevice;
    Ok((d.recommendedMaxWorkingSetSize() as usize).saturating_sub(d.currentAllocatedSize()))
}

/// Bytes of the weights the GPU reads: with unified memory the whole file is mapped, embeddings included.
pub fn vram_weight_bytes(g: &Gguf) -> usize {
    g.tensors.values().map(|t| t.size).sum()
}

/// The GGUF file seen by the GPU: the memory-mapped file wrapped in one or more buffers without a copy.
/// A buffer can be at most `maxBufferLength` (9.53 GB on an M1 Pro with 16 GB), smaller than the fast and the
/// precise files, so the file is cut into views that overlap by the largest tensor: every tensor lies wholly
/// inside one view, and its GPU address is that view's address plus its offset in the view.
pub struct Weights {
    views: Vec<(usize, usize, Buf, u64)>, // (file offset, length, buffer, GPU address)
}

impl Weights {
    pub fn map(dev: &Dev, g: &'static Gguf) -> Result<Self> {
        let base = g.mmap.as_ptr();
        let file = g.mmap.len().div_ceil(PAGE) * PAGE;
        let max_buf = dev.info().max_buffer / PAGE * PAGE;
        let largest = g.tensors.values().map(|t| t.size).max().unwrap_or(0).div_ceil(PAGE) * PAGE + PAGE;
        if largest * 2 > max_buf {
            bail!("a tensor of {largest} bytes does not fit twice in one Metal buffer ({max_buf})");
        }
        let step = max_buf - largest;
        let mut views = Vec::new();
        let mut start = 0usize;
        loop {
            let len = (file - start).min(max_buf);
            // SAFETY: the mapping is 'static and page-aligned; the last page is mapped whole by the OS
            let (b, addr) = unsafe { dev.wrap(base.add(start), len)? };
            views.push((start, len, b, addr));
            if start + len >= file {
                break;
            }
            start += step;
        }
        Ok(Weights { views })
    }

    /// GPU address of a tensor's data.
    pub fn addr(&self, t: &TensorInfo) -> u64 {
        let (s, _, _, a) = self
            .views
            .iter()
            .find(|v| t.offset >= v.0 && t.offset + t.size <= v.0 + v.1)
            .expect("every tensor lies inside one view");
        a + (t.offset - s) as u64
    }

    pub fn n_views(&self) -> usize {
        self.views.len()
    }
}

/// What one decoded token did (the console's telemetry); filled by the engine once it exists.
pub struct TokenTrace {
    pub ids: Vec<i32>,
    pub w: Vec<f32>,
    pub alt_ids: Vec<u32>,
    pub alt_p: Vec<f32>,
}

/// The engine, same interface as gpu.rs. Not built yet on Metal (stage 2 of the port).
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
}

const NOT_YET: &str = "the Metal engine is not built yet (stage 2 of the Mac port); `inkwell metal-test` checks the device";

macro_rules! not_yet {
    ($($name:ident ( $($arg:ident : $ty:ty),* ) -> $ret:ty;)*) => {
        $(
            #[allow(unused_variables)]
            pub fn $name(&self, $($arg: $ty),*) -> Result<$ret> { bail!(NOT_YET) }
        )*
    };
}

impl Engine {
    pub fn new(_g: &'static Gguf, _cfg: Config, _max_ctx: usize) -> Result<Self> {
        bail!(NOT_YET)
    }

    #[allow(unused_variables)]
    pub fn set_sampling(&mut self, temp: f32, seed: u64) -> Result<()> {
        bail!(NOT_YET)
    }
    pub fn capture(&mut self) -> Result<()> {
        bail!(NOT_YET)
    }
    #[allow(unused_variables)]
    pub fn set_trace(&mut self, on: bool, alts: bool) -> Result<()> {
        bail!(NOT_YET)
    }
    pub fn tracing(&self) -> bool {
        false
    }
    pub fn n_slots(&self) -> usize {
        0
    }
    pub fn visits(&self) -> Vec<(usize, usize, usize, bool)> {
        Vec::new()
    }
    pub fn kv_signature(&self, model_id: &str) -> String {
        format!("{model_id}|metal")
    }
    #[allow(unused_variables)]
    pub fn spec_verify(&self, cur: u32, drafts: &[u32], u01: &mut dyn FnMut() -> f32) -> Result<Vec<u32>> {
        bail!(NOT_YET)
    }

    not_yet! {
        kbench() -> ();
        profile_chunk(toks: &[u32]) -> ();
        profile(tok: u32) -> ();
        read_trace() -> TokenTrace;
        take_prefill_hist() -> Vec<i32>;
        set_sampling_now(temp: f32, seed: u64) -> ();
        set_pos(pos: usize) -> ();
        snapshot(i: usize, restore: bool) -> ();
        reset() -> ();
        next_token() -> u32;
        step_next() -> ();
        pos() -> usize;
        logits() -> Vec<f32>;
        forward_logits(tok: u32) -> Vec<f32>;
        generate(prompt: &[u32], n: usize) -> (Vec<u32>, f64, f64);
        prefill_chunk(toks: &[u32], last: bool) -> ();
        eval_nll(toks: &[u32]) -> (Vec<f32>, Vec<u32>);
        prefill_part(toks: &[u32], last: bool) -> ();
        prefill(toks: &[u32]) -> ();
        capture_ckpt() -> Vec<u8>;
        capture_ckpt_before_last() -> Vec<u8>;
        restore_state(data: &[u8], pos: usize) -> ();
        dump_rows(lmax: usize) -> Vec<u8>;
        load_entry(e: &kvdisk::Entry, ckpt: usize) -> ();
    }
}
