//! The VRAM a context needs next to the weights, and the largest context that keeps every weight in VRAM.
//!
//! One formula for `Engine::new` (which allocates by it) and for `inkwell serve --ctx auto` (which sizes the
//! context by it before any engine is loaded). Plain numbers only, so it is tested without a GPU.
//!
//! What costs speed is the number of tokens in the context, not the size reserved for it: a larger context is free
//! while every weight still fits in VRAM. Past that point the engine first shrinks the prefill chunk
//! (2048, 1024, 512 tokens) and then moves the least used experts to RAM.

use crate::gpu::{KvMode, PT, PT_MAX};
use crate::model::Config;

const GIB: usize = 1 << 30;

/// Contexts sized by `--ctx auto` are multiples of this.
pub const CTX_STEP: usize = 1024;

/// Sizes of the state kept on the GPU next to the weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    /// KV bytes per token of context: every global-attention visit together
    pub per_tok: usize,
    /// mixed KV: bytes per position of the 8-bit ring of the recent tokens, and its length (0 otherwise)
    pub ring_per_tok: usize,
    pub ring: usize,
    /// sliding-window visits, and the window of each
    pub n_swa_slots: usize,
    pub n_swa: usize,
}

impl Plan {
    pub fn new(cfg: &Config, kv: KvMode) -> Self {
        // global-attention visits: two layers outside the loop, two inside it per pass
        let n_full = 2 + 2 * cfg.n_passes;
        let per_visit = match kv {
            KvMode::F16 => 4096,
            KvMode::Q8 => 2176,
            KvMode::Q4 | KvMode::Mix(_) => 1152,
        };
        Plan {
            per_tok: per_visit * n_full,
            ring_per_tok: if matches!(kv, KvMode::Mix(_)) { 2176 * n_full } else { 0 },
            ring: if let KvMode::Mix(r) = kv { r } else { 0 },
            n_swa_slots: cfg.n_phys - 4 + (cfg.n_passes - 1) * (cfg.core_end - cfg.core_start - 2),
            n_swa: cfg.n_swa,
        }
    }

    /// Bytes for a context of `max_ctx` tokens read in chunks of `pt`: (KV alone, KV and buffers).
    /// The prefill buffers grow by about 0.67 MB per token of chunk (measured: +1.28 GB from 512 to 2048, the
    /// sliding-window rings included).
    pub fn reserve(&self, pt: usize, max_ctx: usize) -> (usize, usize) {
        let ring = if self.ring_per_tok > 0 { self.ring.max(pt).min(max_ctx) * self.ring_per_tok } else { 0 };
        let swa_kv = self.n_swa_slots * (self.n_swa + pt) * 4096;
        let bufs = (1400usize << 20) + pt.saturating_sub(PT) * 700_000;
        let kv = self.per_tok * max_ctx + ring + swa_kv;
        (kv, kv + bufs)
    }

    /// The prefill chunk for a context: the largest that keeps every weight in VRAM, else the smallest.
    pub fn chunk(&self, weights: usize, free: usize, max_ctx: usize) -> usize {
        [PT_MAX, 1024, PT].into_iter().find(|&p| weights + self.reserve(p, max_ctx).1 <= free).unwrap_or(PT)
    }

    /// The prefill chunk the engine uses: as `chunk`, but when some experts must go to RAM and the engine lends the
    /// chunk buffers to them while tokens are generated (`lend`), 1,024 tokens: the larger buffers cost generation
    /// nothing then (measured 2026-12-21: precise 32K q8, prompt +15%, generation +1%, short turns not slower;
    /// docs/measurements/2026-12-21_prompt-loan-small).
    pub fn engine_chunk(&self, weights: usize, free: usize, max_ctx: usize, lend: bool) -> usize {
        let p = self.chunk(weights, free, max_ctx);
        if lend && p == PT && !self.fits(weights, free, PT, max_ctx) { 1024 } else { p }
    }

    /// Whether `weights` bytes of weights and a context of `max_ctx` tokens read in chunks of `pt` fit in `free`.
    pub fn fits(&self, weights: usize, free: usize, pt: usize, max_ctx: usize) -> bool {
        weights + self.reserve(pt, max_ctx).1 <= free
    }

    /// The largest context (a multiple of CTX_STEP, at most `cap`) that keeps every weight in VRAM when the
    /// prompt is read in chunks of `pt`. None when not even one step fits.
    pub fn largest_ctx(&self, weights: usize, free: usize, pt: usize, cap: usize) -> Option<usize> {
        // `reserve` never shrinks when the context grows: bisect on the number of steps
        let (mut lo, mut hi) = (0usize, cap / CTX_STEP);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.fits(weights, free, pt, mid * CTX_STEP) { lo = mid } else { hi = mid - 1 }
        }
        (lo > 0).then_some(lo * CTX_STEP)
    }
}

/// A context sized from the free VRAM (`--ctx auto`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoCtx {
    pub ctx: usize,
    /// every weight stays in VRAM with this context
    pub all_in_vram: bool,
    /// the prefill chunk the context was sized for
    pub pt: usize,
}

/// The context `--ctx auto` gives: the largest one that keeps every weight in VRAM with the smallest prefill
/// chunk (or the chunk forced with INKWELL_PT), between `min` and `cap`. When not even `min` fits, `min` is used
/// and the engine moves the least used experts to RAM, as with a context given by hand.
/// `margin` bytes of the free VRAM are left alone: other programs may take some between this estimate and the load.
pub fn auto_ctx(plan: &Plan, weights: usize, free: usize, forced_pt: Option<usize>, min: usize, cap: usize, margin: usize) -> AutoCtx {
    let pt = forced_pt.unwrap_or(PT);
    let free = free.saturating_sub(margin);
    match plan.largest_ctx(weights, free, pt, cap.max(min)) {
        Some(n) if n >= min => AutoCtx { ctx: n, all_in_vram: true, pt },
        _ => AutoCtx { ctx: min, all_in_vram: false, pt },
    }
}

/// For every prefill chunk, the largest context that keeps every weight in VRAM (0: none). For the profile.
pub fn ladder(plan: &Plan, weights: usize, free: usize, cap: usize) -> Vec<(usize, usize)> {
    [PT_MAX, 1024, PT].into_iter().map(|p| (p, plan.largest_ctx(weights, free, p, cap).unwrap_or(0))).collect()
}

pub fn gib(bytes: usize) -> f64 {
    bytes as f64 / GIB as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inkling-2-Mini: 24 physical layers, 12 of them looped 3 times, sliding window 1024.
    fn plan(kv: KvMode) -> Plan {
        let n_full = 8;
        let per_visit = match kv {
            KvMode::F16 => 4096,
            KvMode::Q8 => 2176,
            KvMode::Q4 | KvMode::Mix(_) => 1152,
        };
        Plan {
            per_tok: per_visit * n_full,
            ring_per_tok: if matches!(kv, KvMode::Mix(_)) { 2176 * n_full } else { 0 },
            ring: if let KvMode::Mix(r) = kv { r } else { 0 },
            n_swa_slots: 40,
            n_swa: 1024,
        }
    }

    const FREE: usize = (14.81 * GIB as f64) as usize;

    #[test]
    fn reserve_matches_the_startup_lines_of_v06() {
        // docs/measurements/2026-12-05_v0.6/8-maxctx: "KV+buffers 6.91 GiB" (q8, 327,680) and "7.98 GiB"
        // (q8, 393,216), "4.41 GiB" (q4, 327,680), "4.98 GiB" (q4, 393,216); all with 512-token chunks
        for (kv, ctx, want) in [(KvMode::Q8, 327_680, 6.91), (KvMode::Q8, 393_216, 7.98), (KvMode::Q4, 327_680, 4.41), (KvMode::Q4, 393_216, 4.98)] {
            let got = gib(plan(kv).reserve(PT, ctx).1);
            assert!((got - want).abs() < 0.006, "{kv:?} {ctx}: {got:.3} GiB, the log says {want}");
        }
    }

    #[test]
    fn largest_ctx_is_the_last_one_that_fits() {
        let weights = (10.85 * GIB as f64) as usize;
        for kv in [KvMode::Q8, KvMode::Q4, KvMode::Mix(8192), KvMode::F16] {
            let p = plan(kv);
            for pt in [PT, 1024, PT_MAX] {
                let n = p.largest_ctx(weights, FREE, pt, 1 << 20).unwrap();
                assert!(p.fits(weights, FREE, pt, n), "{kv:?} {pt}: {n} must fit");
                assert!(!p.fits(weights, FREE, pt, n + CTX_STEP), "{kv:?} {pt}: {} must not fit", n + CTX_STEP);
                assert_eq!(n % CTX_STEP, 0);
            }
            // a larger chunk leaves less room for the context
            let l = |pt| p.largest_ctx(weights, FREE, pt, 1 << 20).unwrap();
            assert!(l(PT) > l(1024) && l(1024) > l(PT_MAX));
        }
    }

    #[test]
    fn the_engine_picks_the_chunk_the_context_was_sized_for() {
        let weights = (10.85 * GIB as f64) as usize;
        let p = plan(KvMode::Q8);
        let a = auto_ctx(&p, weights, FREE, None, 32768, 262_144, 0);
        assert!(a.all_in_vram);
        // at the largest context only the smallest chunk fits; one chunk size up, a smaller context
        assert_eq!(p.chunk(weights, FREE, a.ctx), PT);
        let b = auto_ctx(&p, weights, FREE, Some(1024), 32768, 262_144, 0);
        assert!(b.all_in_vram && b.ctx < a.ctx);
        assert_eq!(p.chunk(weights, FREE, b.ctx), 1024);
    }

    #[test]
    fn lent_buffers_pick_1024_only_with_experts_in_ram() {
        let p = plan(KvMode::Q8);
        let small = (10.85 * GIB as f64) as usize;
        let big = (15.8 * GIB as f64) as usize;
        // every weight in VRAM: the chunk of `chunk`, lent or not
        for ctx in [32768, 131072] {
            assert_eq!(p.engine_chunk(small, FREE, ctx, true), p.chunk(small, FREE, ctx));
        }
        // experts in RAM: 1,024 when lent, the smallest otherwise
        assert_eq!(p.engine_chunk(big, FREE, 65536, true), 1024);
        assert_eq!(p.engine_chunk(big, FREE, 65536, false), PT);
    }

    #[test]
    fn auto_respects_cap_min_and_margin() {
        let p = plan(KvMode::Q4);
        let small = 6 * GIB; // ultra-fast sized weights: far more room than the cap
        assert_eq!(auto_ctx(&p, small, FREE, None, 8192, 262_144, 0), AutoCtx { ctx: 262_144, all_in_vram: true, pt: PT });
        // weights larger than the free VRAM (precise mode on 16 GB): the minimum, with experts in RAM
        let big = (15.8 * GIB as f64) as usize;
        assert_eq!(auto_ctx(&plan(KvMode::Q8), big, FREE, None, 65536, 262_144, 0), AutoCtx { ctx: 65536, all_in_vram: false, pt: PT });
        assert_eq!(plan(KvMode::Q8).largest_ctx(big, FREE, PT, 262_144), None);
        // the margin only ever shrinks the context
        let w = (10.85 * GIB as f64) as usize;
        let q8 = plan(KvMode::Q8);
        let (a, b) = (auto_ctx(&q8, w, FREE, None, 32768, 262_144, 0), auto_ctx(&q8, w, FREE, None, 32768, 262_144, 256 << 20));
        assert!(b.ctx < a.ctx && a.ctx - b.ctx <= (256 << 20) / q8.per_tok + CTX_STEP);
    }

    #[test]
    fn mixed_ring_counts_once() {
        // the 8-bit ring holds max(ring, chunk) positions, never more than the context
        let p = plan(KvMode::Mix(8192));
        let base = plan(KvMode::Q4);
        assert_eq!(p.reserve(PT, 65536).0 - base.reserve(PT, 65536).0, 8192 * 2176 * 8);
        assert_eq!(p.reserve(PT, 4096).0 - base.reserve(PT, 4096).0, 4096 * 2176 * 8);
    }

    #[test]
    fn ladder_lists_every_chunk() {
        let l = ladder(&plan(KvMode::Q8), (10.85 * GIB as f64) as usize, FREE, 262_144);
        assert_eq!(l.iter().map(|x| x.0).collect::<Vec<_>>(), vec![PT_MAX, 1024, PT]);
        assert!(l[0].1 < l[1].1 && l[1].1 < l[2].1);
    }

    /// The estimate of issue #63 (README, Mac requirements): the precise model (15.6 GB) on an M5 Pro with 24 GB,
    /// where Metal may use 17.76 GiB, with the 64 MiB margin of `serve --ctx auto` and chunks of 512 tokens.
    #[test]
    fn precise_model_fits_the_m5_pro_24gb() {
        let free = (17.76 * GIB as f64) as usize;
        let w = 15_600_000_000;
        let q8 = auto_ctx(&plan(KvMode::Q8), w, free, None, 4096, 262144, 64 << 20);
        let mix = auto_ctx(&plan(KvMode::Mix(4096)), w, free, None, 4096, 262144, 64 << 20);
        assert!(q8.all_in_vram && mix.all_in_vram);
        assert!((90_000..100_000).contains(&q8.ctx), "q8 {}", q8.ctx);
        assert!((165_000..180_000).contains(&mix.ctx), "mix {}", mix.ctx);
    }
}
