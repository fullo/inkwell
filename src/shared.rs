//! Settings shared by the CUDA and the Metal backend (plain Rust): KV cache storage and prefill chunk sizes.

/// Smallest prefill chunk: the engine picks its chunk (`Engine::pt`) at startup between PT and PT_MAX, the largest
/// that fits next to the weights and the KV cache. The SWA ring buffers hold n_swa + pt positions.
pub const PT: usize = 512;
/// Largest prefill chunk: more tokens per chunk means each expert's weights are expanded for more tokens
/// (about 1.17x faster prompts at 2048 than at 512, for about 1.3 GB more VRAM). InklingEngine reads prompts in
/// 2048-token chunks too (crates/inkling-engine/src/prefill.rs, MIT).
pub const PT_MAX: usize = 2048;

/// Storage of the KV cache of the full-attention layers (INKWELL_KV = f16 | q8 | q4 | mix[:recent]).
#[derive(Clone, Copy, Debug)]
pub enum KvMode {
    F16,
    Q8,
    Q4,
    /// 8-bit for the most recent N positions, 4-bit for the older ones
    Mix(usize),
}

impl KvMode {
    pub fn from_env() -> Self {
        let v = std::env::var("INKWELL_KV").unwrap_or_else(|_| "f16".into());
        match v.as_str() {
            "q8" => KvMode::Q8,
            "q4" => KvMode::Q4,
            "f16" => KvMode::F16,
            m if m.starts_with("mix") => KvMode::Mix(m.strip_prefix("mix:").and_then(|r| r.parse().ok()).unwrap_or(8192)),
            _ => KvMode::F16,
        }
    }
}

/// Whether the CUDA engine lends the buffers of prompt reading to the experts in RAM while tokens are generated
/// (off by default: INKWELL_LOAN=1 turns it on, not with INKWELL_NO_EXPERT_LRU=1). The Metal engine has no experts in
/// RAM.
pub fn loan_enabled() -> bool {
    !cfg!(target_os = "macos")
        && std::env::var("INKWELL_LOAN").is_ok_and(|v| v == "1")
        && std::env::var_os("INKWELL_NO_EXPERT_LRU").is_none()
}

/// The prefill chunk forced with INKWELL_PT (a multiple of 256 between PT and PT_MAX), if any.
pub fn forced_chunk() -> Option<usize> {
    std::env::var("INKWELL_PT").ok().and_then(|v| v.parse::<usize>().ok()).map(|p| p.clamp(PT, PT_MAX) / 256 * 256)
}

