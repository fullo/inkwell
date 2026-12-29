//! Metal backend (macOS, Apple Silicon): the same public interface as the CUDA engine (src/gpu.rs), so that
//! the server, the chat, the console and the tools work unchanged. Chosen at compile time: a Windows or Linux
//! build contains only CUDA, a macOS build only Metal.
//!
//! Status: stage 2 of the port. The device, the GGUF file mapped into GPU-visible memory without a copy, the
//! MSL kernels compiled at startup, a self-test (`inkwell metal-test`), and an engine that decodes one token at
//! a time with the f16 KV cache (engine.rs); `inkwell gpu-check` compares it with the CPU reference.

pub mod dev;
mod engine;
pub mod selftest;

pub use engine::Engine;

use crate::gguf::{Gguf, TensorInfo};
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
        // IQ3_S: only the Qwen4 path has a GEMV for it (metal/qwen4.rs)
        IQ3_S | MXFP4 | Other(_) => return None,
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

    /// GPU address of `size` bytes at `offset` in the file (the Qwen4 path, whose weights come as slices).
    pub fn addr_at(&self, offset: usize, size: usize) -> Option<u64> {
        self.views.iter().find(|v| offset >= v.0 && offset + size <= v.0 + v.1).map(|(s, _, _, a)| a + (offset - s) as u64)
    }

    pub fn n_views(&self) -> usize {
        self.views.len()
    }
}

/// What one decoded token did (the console's telemetry), read after the step while a console polls.
pub struct TokenTrace {
    pub ids: Vec<i32>,
    pub w: Vec<f32>,
    pub alt_ids: Vec<u32>,
    pub alt_p: Vec<f32>,
    /// the expert cache of the CUDA engine: none on Metal
    pub lru_bytes: Option<u64>,
}
