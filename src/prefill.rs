//! Batched prefill: the prompt goes through the network in chunks of up to `PT` tokens.
//! Dense projections are tiled GEMMs with on-the-fly dequantization; the MoE groups the
//! token-expert assignments by expert so that each expert's weights are read once per chunk.

use super::*;

#[derive(Clone, Default)]
pub struct PBufs {
    tok: u64,
    cur: u64,
    pool: u64,
    inbuf: u64,
    ctlout: u64,
    msg: u64,
    ctlg: u64,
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
    off: u64,
    alist: u64,
    gu: u64,
    h: u64,
    dy: u64,
    moe: u64,
    vlogits: u64,
    vdrafts: u64,
    vout: u64,
    sxq: u64,
    sxd: u64,
    sxs: u64,
    /// split-K partials of the small dense GEMMs (SPLITK_BYTES), added in order by splitk_sum
    skp: u64,
    /// int8 activations of a whole chunk for the tensor-core GEMM (quant_q8s): values, scales, sums
    qx: u64,
    qxd: u64,
    qxs: u64,
    cat: u64,
    cg: u64,
    ga: u64,
    fo: u64,
    /// key-split partials of attn_tc_b: (m, l) and unnormalized outputs per split, token and head
    pml: u64,
    pacc: u64,
}

/// Bytes for the split-K partials: a split GEMM has at most 288 tiles of 64 x 64 (gemm_f32b) or 144 of 128 x 64
/// (gemm_impl) over all its splits, i.e. 4.7 MB of f32; a larger need (INKWELL_SPLITK) gets fewer splits.
const SPLITK_BYTES: usize = 6 << 20;

/// The splits of a split-K GEMM over `cols` (multiple of 32) when `want` are asked: none empty (the kernels give each
/// split ceil(blocks / splits) blocks of 32 columns), and the partials of `rows` x `n` outputs fit in SPLITK_BYTES.
fn splitk_splits(want: usize, cols: usize, rows: usize, n: usize) -> usize {
    let kb = (cols / 32).max(1);
    let cap = (SPLITK_BYTES / (4 * rows * n).max(1)).max(1);
    let s = want.clamp(1, kb).min(cap);
    kb.div_ceil(kb.div_ceil(s))
}

/// most key slices of one prefill attention launch (full layers)
pub const ATTN_SPLITS: usize = 9;

impl PBufs {
    pub fn new(stream: &Arc<CudaStream>, c: &Config, pt: usize) -> Result<Self> {
        Self::layout(c, pt, None, &mut |n| Ok(stream.alloc_zeros::<u8>(n.max(4))?.leak().tracked()))
    }

    /// Bytes of the buffers that grow with the chunk (all but the fixed ones), laid out in one block by `in_block`.
    pub fn block_bytes(c: &Config, pt: usize) -> usize {
        let mut top = 0u64;
        let fixed = PBufs::default();
        let _ = Self::layout(c, pt, Some(&fixed), &mut |n| {
            let a = top;
            top += n.max(4).next_multiple_of(256) as u64;
            Ok(a)
        });
        top as usize
    }

    /// The buffers of a chunk of `pt` tokens inside the block at `base` (`block_bytes` long); the fixed ones (the
    /// verification of drafted tokens, the activations of small GEMMs) are those of `fixed`.
    pub fn in_block(c: &Config, pt: usize, base: u64, fixed: &PBufs) -> Result<Self> {
        let mut top = base;
        Self::layout(c, pt, Some(fixed), &mut |n| {
            let a = top;
            top += n.max(4).next_multiple_of(256) as u64;
            Ok(a)
        })
    }

    fn layout(c: &Config, pt: usize, fixed: Option<&PBufs>, alloc: &mut dyn FnMut(usize) -> Result<u64>) -> Result<Self> {
        let d = c.n_embd;
        let kvd = c.n_head_kv * c.head_dim;
        let nh = c.n_head * c.head_dim;
        let k = c.n_expert_used;
        let fp = 4 * pt;
        // the largest GEMM input of a chunk: the expert down projections (k rows per token of n_ff_exp)
        // or the attention output (n_head * head_dim) or the controller input (2 * n_embd)
        let qw = (k * c.n_ff_exp).max(c.n_head * c.head_dim).max(2 * d);
        let mut b = PBufs {
            tok: alloc(fp)?,
            cur: alloc(fp * d)?,
            pool: alloc(fp * POOL * d)?,
            inbuf: alloc(fp * 3 * d)?,
            ctlout: alloc(fp * 3 * d)?,
            msg: alloc(fp * 4 * d)?,
            ctlg: alloc(fp * 4 * 64)?,
            normed: alloc(fp * 3 * d)?,
            q: alloc(fp * nh)?,
            kr: alloc(fp * kvd)?,
            vr: alloc(fp * kvd)?,
            kd: alloc(fp * 64)?,
            vd: alloc(fp * 64)?,
            kbuf: alloc(fp * kvd)?,
            vbuf: alloc(fp * kvd)?,
            r: alloc(fp * c.n_head * c.n_rel)?,
            sinks: alloc(fp * c.n_head)?,
            gate: alloc(fp * nh)?,
            att: alloc(fp * nh)?,
            ao: alloc(fp * d)?,
            ffn_inp: alloc(fp * d)?,
            x: alloc(fp * d)?,
            xn: alloc(fp * d)?,
            rlog: alloc(fp * c.n_expert)?,
            ids: alloc(fp * k)?,
            w: alloc(fp * k)?,
            alist: alloc(fp * k)?,
            gu: alloc(fp * k * 2 * c.n_ff_exp)?,
            h: alloc(fp * k * c.n_ff_exp)?,
            dy: alloc(fp * k * d)?,
            moe: alloc(fp * d)?,
            qx: alloc(pt * qw)?,
            qxd: alloc(4 * pt * qw / 32)?,
            qxs: alloc(4 * pt * qw / 32)?,
            cat: alloc(fp * 2 * d)?,
            cg: alloc(fp * 64)?,
            ga: alloc(fp * d)?,
            fo: alloc(fp * d)?,
            pml: alloc(fp * ATTN_SPLITS * c.n_head * 2)?,
            pacc: alloc(fp * ATTN_SPLITS * nh)?,
            ..PBufs::default()
        };
        match fixed {
            Some(f) => {
                (b.off, b.vlogits, b.vdrafts, b.vout, b.sxq, b.sxd, b.sxs, b.skp) = (f.off, f.vlogits, f.vdrafts, f.vout, f.sxq, f.sxd, f.sxs, f.skp);
            }
            None => {
                b.off = alloc(4 * (2 * c.n_expert + 3))?;
                b.vlogits = alloc(4 * 16 * 201024)?;
                b.vdrafts = alloc(4 * 16)?;
                b.vout = alloc(4 * 4 * 16)?;
                b.sxq = alloc(16 * 8 * 4608)?;
                b.sxd = alloc(4 * 16 * 8 * 144)?;
                b.sxs = alloc(4 * 16 * 8 * 144)?;
                b.skp = alloc(SPLITK_BYTES)?;
            }
        }
        Ok(b)
    }
}

/// Chunks smaller than this read the experts in RAM directly over PCIe (few tokens touch few experts); larger ones
/// copy the cold experts of each layer to VRAM once (see StageRt).
pub(crate) const STAGE_MIN_TOKENS: usize = 64;

impl Engine {
    /// physical layer of the v-th layer visit of a token (prelude, then the loop n_passes times, then the rest)
    fn visit_layer(&self, v: usize) -> Option<usize> {
        let c = &self.cfg;
        let n_core = c.core_end - c.core_start;
        let looped = c.n_passes * n_core;
        if v < c.core_start {
            Some(v)
        } else if v < c.core_start + looped {
            Some(c.core_start + (v - c.core_start) % n_core)
        } else if v < c.core_start + looped + (c.n_phys - c.core_end) {
            Some(c.core_end + (v - c.core_start - looped))
        } else {
            None
        }
    }

    /// Queues on the copy stream the copy of the cold experts of visit v into staging buffer v % 2, once the kernels
    /// of the visit that last used that buffer are done.
    fn stage_issue(&self, st: &StageRt, v: usize) -> Result<()> {
        let Some(il) = self.visit_layer(v) else { return Ok(()) };
        let l = &self.layers[il];
        if l.gate_up.stage_tab[0] == 0 && l.down.stage_tab[0] == 0 {
            return Ok(());
        }
        let k = v % 2;
        let cs = st.copy.cu_stream();
        unsafe { sys::cuStreamWaitEvent(cs, st.free[k], 0) }.result()?;
        if let Some(lr) = &self.lru {
            // expert cache: the experts of the layer in RAM now (lru_restage), one copy per run of adjacent places
            let ops = lr.stage_ops.borrow();
            for (kind, w) in [&l.gate_up, &l.down].into_iter().enumerate() {
                if w.stage_tab[0] == 0 {
                    continue;
                }
                for &(src, off, n) in ops.get(il).map_or(&[][..], |o| &o[kind][..]) {
                    unsafe { sys::cuMemcpyHtoDAsync_v2(w.stage_dst[k] + off, src as *const std::ffi::c_void, n, cs) }.result()?;
                }
            }
            unsafe { sys::cuEventRecord(st.copied[k], cs) }.result()?;
            return Ok(());
        }
        for w in [&l.gate_up, &l.down] {
            if w.stage_tab[0] != 0 && w.cold_bytes > 0 {
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(w.stage_dst[k], w.cold_host as *const std::ffi::c_void, w.cold_bytes, cs)
                }
                .result()?;
            }
        }
        unsafe { sys::cuEventRecord(st.copied[k], cs) }.result()?;
        Ok(())
    }

    /// At the start of a layer visit of a staged chunk: the copy for this visit (first visit only) and for the next.
    /// Returns the staging buffer of this visit when its layer has cold experts.
    fn stage_enter(&self, il: usize) -> Result<Option<usize>> {
        let Some(st) = &self.stage else { return Ok(None) };
        if !st.on.get() {
            return Ok(None);
        }
        let v = st.v.get();
        st.v.set(v + 1);
        if v == 0 {
            self.stage_issue(st, 0)?;
        }
        self.stage_issue(st, v + 1)?;
        debug_assert_eq!(self.visit_layer(v), Some(il));
        let l = &self.layers[il];
        Ok((l.gate_up.stage_tab[0] != 0 || l.down.stage_tab[0] != 0).then_some(v % 2))
    }
    fn pool_b(&self, i: usize, t: usize) -> u64 {
        self.pbuf().pool
            + (i * t * self.cfg.n_embd * 4) as u64
    }

    /// Y[a] = W . X[a / x_div] for a in 0..n (dense) or grouped by expert (alist/off set)
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, w: &GT, x: u64, x_div: usize, y: u64, n: usize, grouped: bool) -> Result<()> {
        // few activation rows (verification, short prompts): multi-token GEMV, each weight row read once
        let tokens = if grouped { n / self.cfg.n_expert_used } else { n };
        if tokens <= 16 && !env_flag("INKWELL_NO_GEMVT") {
            let name = match w.ty {
                GgmlType::F32 => "gemvt_f32",
                GgmlType::BF16 => "gemvt_bf16",
                GgmlType::Q8_0 => "gemvt_q8_0",
                GgmlType::Q4_K => "gemvt_q4_k",
                GgmlType::Q5_K => "gemvt_q5_k",
                GgmlType::Q6_K => "gemvt_q6_k",
                GgmlType::IQ2_XXS => "gemvt_iq2_xxs",
                GgmlType::IQ2_XS => "gemvt_iq2_xs",
                GgmlType::IQ2_S => "gemvt_iq2_s",
                GgmlType::IQ3_XXS => "gemvt_iq3_xxs",
                GgmlType::IQ4_NL => "gemvt_iq4_nl",
                GgmlType::NVFP4 => "gemvt_nvfp4",
                GgmlType::Q2_0 => "gemvt_q2_0",
                GgmlType::IQ1_S => "gemvt_iq1_s",
                GgmlType::IQ4_XS => "gemvt_iq4_xs",
                _ => bail!("no gemvt for {:?}", w.ty),
            };
            let nx = n.div_ceil(x_div);
            let p = self.pbuf();
            let key = (x, nx, w.cols);
            if !matches!(w.ty, GgmlType::F32 | GgmlType::BF16) && self.qcache.get() != key {
                self.qcache.set(key);
                self.launch(
                    "quant_q8s",
                    (1, nx as u32),
                    256,
                    0,
                    &[A::P(x), A::P(p.sxq), A::P(p.sxd), A::P(p.sxs), A::I(w.cols as i32)],
                )?;
            }
            let (gz, alist, off) = if grouped { (n.min(self.cfg.n_expert) as u32, p.alist, p.off) } else { (1, 0, 0) };
            // enough CTAs for the small matrices (router, sinks, controller)
            let rpc = (w.rows / 128).clamp(1, 32);
            let nm = [1usize, 2, 4, 8, 16].into_iter().find(|&m| m >= tokens).unwrap_or(16);
            let name = format!("{name}_{nm}");
            return self.launch3(
                &name,
                (w.rows.div_ceil(rpc) as u32, 1, gz),
                256,
                &[
                    A::P(w.ptr),
                    A::L(w.ms()),
                    A::I(w.row_bytes as i32),
                    A::I(w.rows as i32),
                    A::I(w.cols as i32),
                    A::P(x),
                    A::P(p.sxq),
                    A::P(p.sxd),
                    A::P(p.sxs),
                    A::I(x_div as i32),
                    A::P(y),
                    A::I(n as i32),
                    A::P(alist),
                    A::P(off),
                    A::I(rpc as i32),
                    A::I(self.cfg.n_expert as i32),
                ],
            );
        }
        // int8 tensor cores: activations quantized per 32 values, weights expanded to int8 per 16
        let tc = match w.ty {
            GgmlType::Q8_0 => "gemmq_q8_0",
            GgmlType::Q6_K => "gemmq_q6_k",
            GgmlType::IQ2_XXS => "gemmq_iq2_xxs",
            GgmlType::IQ2_XS => "gemmq_iq2_xs",
            GgmlType::IQ2_S => "gemmq_iq2_s",
            GgmlType::IQ3_XXS => "gemmq_iq3_xxs",
            GgmlType::IQ4_NL => "gemmq_iq4_nl",
            GgmlType::IQ4_XS => "gemmq_iq4_xs",
            GgmlType::NVFP4 => "gemmq_nvfp4",
            GgmlType::Q2_0 => "gemmq_q2_0",
            _ => "",
        };
        if !tc.is_empty() && w.cols % 64 == 0 && !env_flag("INKWELL_GEMM_F32") {
            let p = self.pbuf();
            let nx = n.div_ceil(x_div);
            self.launch("quant_q8s", (1, nx as u32), 256, 0, &[A::P(x), A::P(p.qx), A::P(p.qxd), A::P(p.qxs), A::I(w.cols as i32)])?;
            let (gz, alist, off) = if grouped { (self.cfg.n_expert as u32, p.alist, p.off) } else { (1, 0, 0) };
            let ny = if grouped { n / self.cfg.n_expert_used } else { n };
            // activation rows per CTA: every CTA expands its weight tile once, so wide tiles for the dense
            // matrices (all the chunk's tokens) and narrower ones for the experts (about 32 tokens each)
            // experts on the v0.6 kernel: 64 weight rows x 64 tokens, whole 32-value groups per thread (kernels14.cu)
            let g2 = match w.ty {
                GgmlType::IQ3_XXS => "gemmq2_iq3_xxs",
                GgmlType::IQ2_XXS => "gemmq2_iq2_xxs",
                GgmlType::IQ2_XS => "gemmq2_iq2_xs",
                GgmlType::IQ2_S => "gemmq2_iq2_s",
                GgmlType::NVFP4 => "gemmq2_nvfp4",
                _ => "",
            };
            // dense q8_0 projections on the same kernel: grid of 64x64 tiles over all the chunk's tokens
            if !grouped && w.ty == GgmlType::Q8_0 && w.cols % 128 == 0 && !env_flag("INKWELL_GEMMQ1D") {
                let args = |out: u64| {
                    vec![A::P(w.ptr), A::L(w.ms()), A::I(w.row_bytes as i32), A::I(w.rows as i32), A::I(w.cols as i32),
                         A::P(p.qx), A::P(p.qxd), A::I(x_div as i32), A::P(out), A::I(n as i32), A::P(0), A::P(0),
                         A::I(self.cfg.n_expert as i32)]
                };
                if env_flag("INKWELL_G2CHECK") {
                    let tmp = self.stream.alloc_zeros::<f32>(n * w.rows)?.leak();
                    self.launch3(&format!("{tc}_128"), (w.rows.div_ceil(128) as u32, n.div_ceil(128) as u32, 1), 256, &args(tmp))?;
                    self.launch3("gemmq2_q8_0", (w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32, 1), 128, &args(y))?;
                    let mut a = vec![0f32; n * w.rows];
                    let mut b = vec![0f32; n * w.rows];
                    unsafe { result::memcpy_dtoh_async(&mut a, tmp, self.stream.cu_stream()) }?;
                    unsafe { result::memcpy_dtoh_async(&mut b, y, self.stream.cu_stream()) }?;
                    self.stream.synchronize()?;
                    let nd = a.iter().zip(&b).filter(|(u, v)| u.to_bits() != v.to_bits()).count();
                    eprintln!("g2check dense q8_0 {}x{}: {nd} of {} values differ", w.rows, w.cols, a.len());
                    return Ok(());
                }
                return self.launch3("gemmq2_q8_0", (w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32, 1), 128, &args(y));
            }
            if grouped && !g2.is_empty() && w.cols % 128 == 0 && !env_flag("INKWELL_GEMMQ1") {
                // IQ2_S (the costliest to expand) on 128-token tiles: each expanded weight serves twice the tokens
                let g2bn: usize = std::env::var("INKWELL_G2BN").ok().and_then(|v| v.parse().ok()).unwrap_or(if w.ty == GgmlType::IQ2_S { 128 } else { 64 });
                let g2s = if g2bn == 128 { format!("{g2}_n128") } else { g2.to_string() };
                let g2 = g2s.as_str();
                if env_flag("INKWELL_G2CHECK") {
                    // dev: run the old kernel into a scratch buffer and compare with the new one
                    let tmp = self.stream.alloc_zeros::<f32>(n * w.rows)?.leak();
                    self.launch3(
                        &format!("{tc}_32"),
                        (w.rows.div_ceil(128) as u32, (n.div_ceil(32) + self.cfg.n_expert.min(n)) as u32, 1),
                        256,
                        &[A::P(w.ptr), A::L(w.ms()), A::I(w.row_bytes as i32), A::I(w.rows as i32), A::I(w.cols as i32),
                          A::P(p.qx), A::P(p.qxd), A::I(x_div as i32), A::P(tmp), A::I(n as i32), A::P(alist), A::P(off),
                          A::I(self.cfg.n_expert as i32)],
                    )?;
                    self.launch3(
                        g2,
                        (w.rows.div_ceil(64) as u32, (n.div_ceil(g2bn) + self.cfg.n_expert.min(n)) as u32, 1),
                        128,
                        &[A::P(w.ptr), A::L(w.ms()), A::I(w.row_bytes as i32), A::I(w.rows as i32), A::I(w.cols as i32),
                          A::P(p.qx), A::P(p.qxd), A::I(x_div as i32), A::P(y), A::I(n as i32), A::P(alist), A::P(off),
                          A::I(self.cfg.n_expert as i32)],
                    )?;
                    let mut a = vec![0f32; n * w.rows];
                    let mut b = vec![0f32; n * w.rows];
                    unsafe { result::memcpy_dtoh_async(&mut a, tmp, self.stream.cu_stream()) }?;
                    unsafe { result::memcpy_dtoh_async(&mut b, y, self.stream.cu_stream()) }?;
                    self.stream.synchronize()?;
                    let (mut diff, mut nd) = (0f32, 0usize);
                    for (u, v) in a.iter().zip(&b) {
                        if u.to_bits() != v.to_bits() {
                            nd += 1;
                            diff = diff.max((u - v).abs());
                        }
                    }
                    eprintln!("g2check {g2}: {nd} of {} values differ, max |diff| {diff}", a.len());
                    return Ok(());
                }
                return self.launch3(
                    g2,
                    (w.rows.div_ceil(64) as u32, (n.div_ceil(g2bn) + self.cfg.n_expert.min(n)) as u32, 1),
                    128,
                    &[
                        A::P(w.ptr),
                        A::L(w.ms()),
                        A::I(w.row_bytes as i32),
                        A::I(w.rows as i32),
                        A::I(w.cols as i32),
                        A::P(p.qx),
                        A::P(p.qxd),
                        A::I(x_div as i32),
                        A::P(y),
                        A::I(n as i32),
                        A::P(alist),
                        A::P(off),
                        A::I(self.cfg.n_expert as i32),
                    ],
                );
            }
            let qbn = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let bn: usize = if grouped { qbn("INKWELL_QBN_E", 32) } else { qbn("INKWELL_QBN_D", 128) };
            let bn = [32usize, 64, 128].into_iter().find(|&b| b >= bn.min(ny.next_power_of_two())).unwrap_or(128);
            let tc = format!("{tc}_{bn}");
            // grouped: y walks the tiles of the active experts (at most n/bn + one partial tile per expert)
            let gy = if grouped { (n.div_ceil(bn) + self.cfg.n_expert.min(n)) as u32 } else { ny.div_ceil(bn) as u32 };
            let _ = gz;
            return self.launch3(
                &tc,
                (w.rows.div_ceil(128) as u32, gy, 1),
                256,
                &[
                    A::P(w.ptr),
                    A::L(w.ms()),
                    A::I(w.row_bytes as i32),
                    A::I(w.rows as i32),
                    A::I(w.cols as i32),
                    A::P(p.qx),
                    A::P(p.qxd),
                    A::I(x_div as i32),
                    A::P(y),
                    A::I(n as i32),
                    A::P(alist),
                    A::P(off),
                    A::I(self.cfg.n_expert as i32),
                ],
            );
        }
        // small f32 matrices on 64x64 tiles (kernels14.cu), same sums as gemm_f32
        if !grouped && w.ty == GgmlType::F32 && w.cols % 32 == 0 && w.row_bytes == 4 * w.cols && !env_flag("INKWELL_GEMM_F32A") {
            let ctas = w.rows.div_ceil(64) * n.div_ceil(64);
            let s = if env_flag("INKWELL_NO_SPLITK") { 1 } else { splitk_splits(288 / ctas.max(1), w.cols, w.rows, n) };
            let yk = if s > 1 { self.pbuf().skp } else { y };
            self.launch3(
                "gemm_f32b",
                (w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32, s as u32),
                256,
                &[A::P(w.ptr), A::I(w.rows as i32), A::I(w.cols as i32), A::P(x), A::I(x_div as i32), A::P(yk), A::I(n as i32)],
            )?;
            return self.splitk_sum(s, y, w.rows * n);
        }
        let (name, bn) = match w.ty {
            GgmlType::F32 => ("gemm_f32", 64),
            GgmlType::BF16 => ("gemm_bf16", 64),
            GgmlType::Q8_0 => ("gemm_q8_0", 64),
            GgmlType::Q4_K => ("gemm_q4_k", 64),
            GgmlType::Q5_K => ("gemm_q5_k", 64),
            GgmlType::Q6_K => ("gemm_q6_k", 64),
            GgmlType::IQ2_XXS => ("gemm_iq2_xxs", 32),
            GgmlType::IQ2_XS => ("gemm_iq2_xs", 32),
            GgmlType::IQ2_S => ("gemm_iq2_s", 32),
            GgmlType::IQ3_XXS => ("gemm_iq3_xxs", 32),
            GgmlType::IQ4_NL => ("gemm_iq4_nl", 32),
            GgmlType::NVFP4 => ("gemm_nvfp4", 32),
            GgmlType::Q2_0 => ("gemm_q2_0", 32),
            GgmlType::IQ1_S => ("gemm_iq1_s", 32),
            GgmlType::IQ4_XS => ("gemm_iq4_xs", 64),
            GgmlType::F16 | GgmlType::Other(_) => bail!("no gemm for {:?}", w.ty),
        };
        let (mut gz, alist, off) = if grouped {
            (self.cfg.n_expert as u32, self.pbuf().alist, self.pbuf().off)
        } else {
            (1, 0, 0)
        };
        // small dense matrices (router, loop controller): split the columns so that every SM has work
        let mut yk = y;
        if !grouped && !env_flag("INKWELL_NO_SPLITK") {
            let ctas = w.rows.div_ceil(128) * n.div_ceil(bn);
            let want = std::env::var("INKWELL_SPLITK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(144) / ctas.max(1);
            let s = splitk_splits(want, w.cols, w.rows, n);
            if s > 1 {
                gz = s as u32;
                yk = self.pbuf().skp;
            }
        }
        let ny = if grouped {
            n / self.cfg.n_expert_used
        } else {
            n
        }; // max assignments of one expert: the tokens
        self.launch3(
            name,
            (w.rows.div_ceil(128) as u32, ny.div_ceil(bn) as u32, gz),
            256,
            &[
                A::P(w.ptr),
                A::L(w.ms()),
                A::I(w.row_bytes as i32),
                A::I(w.rows as i32),
                A::I(w.cols as i32),
                A::P(x),
                A::I(x_div as i32),
                A::P(yk),
                A::I(n as i32),
                A::P(alist),
                A::P(off),
            ],
        )?;
        self.splitk_sum(if grouped { 1 } else { gz as usize }, y, w.rows * n)
    }

    /// Add the split-K partials of a GEMM into `y` in the order of the splits (nothing without split).
    fn splitk_sum(&self, s: usize, y: u64, n: usize) -> Result<()> {
        if s <= 1 {
            return Ok(());
        }
        let blocks = n.div_ceil(256).min(1024) as u32;
        self.launch("splitk_sum", (blocks, 1), 256, 0, &[A::P(self.pbuf().skp), A::P(y), A::I(s as i32), A::L(n as i64)])
    }

    #[allow(clippy::too_many_arguments)]
    fn mix_b(
        &self,
        t: usize,
        blocks: &[usize],
        cur: u64,
        queries: u64,
        nq: usize,
        out: u64,
        w: [u64; 3],
        outn: u64,
    ) -> Result<()> {
        if blocks.len() > 5 {
            bail!("too many blocks for mix");
        }
        let mut idx = [0i32; 6];
        for (i, &b) in blocks.iter().enumerate() {
            idx[i] = b as i32;
        }
        let mut args = vec![A::P(self.pbuf().pool)];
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
            A::I(t as i32),
        ]);
        self.launch("mix2_b", (t as u32, 1), 256, 0, &args)
    }

    fn control_b(&self, t: usize, lp: &GLoop, j0: usize, inp: &[u64], outs: &[u64]) -> Result<()> {
        let d = self.cfg.n_embd;
        let td = (t * d * 4) as u64;
        let p = self.pbuf();
        for (i, (&x, &o)) in inp.iter().zip(outs).enumerate() {
            let j = j0 + i;
            let msg = p.msg + j as u64 * td;
            self.launch(
                "ctl_cat_b",
                (t as u32, 1),
                256,
                0,
                &[A::P(x), A::P(msg), A::P(p.cat), A::I(d as i32)],
            )?;
            self.gemm(&lp.down[j], p.cat, 1, p.cg, t, false)?;
            self.gemm(&lp.gain[j], p.cg, 1, p.ga, t, false)?;
            self.gemm(&lp.forget[j], p.cg, 1, p.fo, t, false)?;
            let total = t * d;
            self.launch(
                "ctl_combine_b",
                (total.div_ceil(256) as u32, 1),
                256,
                0,
                &[
                    A::P(x),
                    A::P(msg),
                    A::P(p.ga),
                    A::P(p.fo),
                    A::P(o),
                    A::L(total as i64),
                ],
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_b(
        &self,
        t: usize,
        x: u64,
        w: u64,
        dynamic: Option<u64>,
        hist: u64,
        resid: u64,
        out: u64,
        c: usize,
    ) -> Result<()> {
        let nc = self.cfg.n_conv;
        let div = ((if dynamic.is_some() { 2 } else { 1 } * nc + 1) as f32).sqrt();
        if !self.spec_on.get() && t > 32 && !env_flag("INKWELL_CONV_SERIAL") {
            // parallel in time (kernels14.cu): same outputs, many more blocks for a long chunk
            self.launch(
                "conv_b2",
                (c.div_ceil(128) as u32, t.div_ceil(16) as u32),
                128,
                0,
                &[
                    A::P(x),
                    A::P(w),
                    A::P(dynamic.unwrap_or(0)),
                    A::I(self.cfg.n_head_kv as i32),
                    A::P(hist),
                    A::P(resid),
                    A::P(out),
                    A::I(c as i32),
                    A::F(div),
                    A::I(t as i32),
                ],
            )?;
            return self.launch("conv_b_hist", (c.div_ceil(128) as u32, 1), 128, 0, &[A::P(x), A::P(hist), A::I(c as i32), A::I(t as i32)]);
        }
        self.launch(
            "conv_b",
            (c.div_ceil(128) as u32, 1),
            128,
            0,
            &[
                A::P(x),
                A::P(w),
                A::P(dynamic.unwrap_or(0)),
                A::I(self.cfg.n_head_kv as i32),
                A::P(hist),
                A::P(resid),
                A::P(out),
                A::I(c as i32),
                A::F(div),
                A::I(t as i32),
                A::P(if self.spec_on.get() { self.hseq_all + (hist - self.hist_all) } else { 0 }),
                A::L((self.hist_bytes / 4) as i64),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_b(
        &self,
        t: usize,
        il: usize,
        ip: usize,
        slot: usize,
        blocks: &mut Vec<usize>,
        pool_next: &mut usize,
        msgs: Option<&GLoop>,
    ) -> Result<()> {
        let c = &self.cfg;
        let p = self.pbuf();
        let l = &self.layers[il];
        let stage_k = self.stage_enter(il)?;
        let s = &self.slots[slot];
        let d = c.n_embd;
        let td = (t * d * 4) as u64;
        let normed = [p.normed, p.normed + td, p.normed + 2 * td];
        let norm_w = if l.swa {
            [l.attn_norm, l.attn_norm, l.attn_norm]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };
        let sep;
        match (l.attn_res_query, msgs) {
            (Some(q), None) => {
                let nq = if l.swa { 1 } else { 3 };
                self.mix_b(t, blocks, p.cur, q, nq, p.inbuf, norm_w, p.normed)?;
                sep = !l.swa;
            }
            (Some(q), Some(lp)) => {
                let nq = if l.swa { 1 } else { 3 };
                self.mix_b(t, blocks, p.cur, q, nq, p.inbuf, [0; 3], 0)?;
                let inp: Vec<u64> = if l.swa {
                    vec![p.inbuf; 3]
                } else {
                    vec![p.inbuf, p.inbuf + td, p.inbuf + 2 * td]
                };
                let outs = [p.ctlout, p.ctlout + td, p.ctlout + 2 * td];
                self.control_b(t, lp, 0, &inp, &outs)?;
                for j in 0..3 {
                    self.rmsnorm(outs[j], norm_w[j], normed[j], d, t)?;
                }
                sep = true;
            }
            (None, None) => {
                self.rmsnorm(p.cur, l.attn_norm, normed[0], d, t)?;
                sep = false;
            }
            (None, Some(_)) => bail!("looped layer without attention residual query"),
        }
        let xi = |j: usize| if sep { normed[j] } else { normed[0] };
        self.gemm(&l.wq, xi(0), 1, p.q, t, false)?;
        self.gemm(&l.wk, xi(1), 1, p.kr, t, false)?;
        self.gemm(&l.wv, xi(2), 1, p.vr, t, false)?;
        self.gemm(&l.wrel, xi(0), 1, p.r, t, false)?;
        self.gemm(&l.sink_proj, xi(0), 1, p.sinks, t, false)?;
        self.gemm(&l.wgate, xi(0), 1, p.gate, t, false)?;
        let full = l.k_conv_proj.is_some();
        if let (Some(kp), Some(vp)) = (&l.k_conv_proj, &l.v_conv_proj) {
            self.gemm(kp, xi(1), 1, p.kd, t, false)?;
            self.gemm(vp, xi(2), 1, p.vd, t, false)?;
        }
        let kvd = c.n_head_kv * c.head_dim;
        self.conv_b(
            t,
            p.kr,
            l.k_conv,
            full.then_some(p.kd),
            s.hist_k,
            0,
            p.kbuf,
            kvd,
        )?;
        self.conv_b(
            t,
            p.vr,
            l.v_conv,
            full.then_some(p.vd),
            s.hist_v,
            0,
            p.vbuf,
            kvd,
        )?;
        let warps = t * (2 * c.n_head + 2 * c.n_head_kv);
        self.launch(
            "qkvr_post_b",
            ((warps * 32).div_ceil(256) as u32, 1),
            256,
            0,
            &[
                A::P(p.q),
                A::P(p.kbuf),
                A::P(p.vbuf),
                A::P(p.r),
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
                A::P(self.b.pos),
                A::P(s.kcache),
                A::P(s.vcache),
                A::I(s.cache_len as i32),
                A::I(t as i32),
                A::P(s.kvd),
            ],
        )?;
        let extent = if l.swa { c.n_swa } else { c.rel_extent };
        let flash = !env_flag("INKWELL_ATTN_B_OLD");
        let tc = !env_flag("INKWELL_ATTN_NO_TC");
        if flash && tc {
            // full layers: up to ATTN_SPLITS key slices (8 kv heads x 8 query tiles x 9 = 576 CTAs = 16 waves of
            // 36 SMs); the kernel picks how many it uses from the position, and attn_tc_merge combines them
            let zs = if l.swa { 1 } else { std::env::var("INKWELL_ATTN_SPLITS").ok().and_then(|v| v.parse().ok()).unwrap_or(ATTN_SPLITS).clamp(1, ATTN_SPLITS) };
            self.launch3(
                "attn_tc_b",
                (c.n_head_kv as u32, t.div_ceil(64) as u32, zs as u32),
                384,
                &[
                    A::P(p.q),
                    A::P(p.r),
                    A::P(p.sinks),
                    A::P(p.gate),
                    A::P(s.kcache),
                    A::P(s.vcache),
                    A::P(l.rel_bias),
                    A::P(self.b.pos),
                    A::P(p.att),
                    A::I(c.n_head as i32),
                    A::I(c.n_head_kv as i32),
                    A::I(c.n_rel as i32),
                    A::I(extent as i32),
                    A::I(if l.swa { c.n_swa as i32 } else { 0 }),
                    A::I(s.cache_len as i32),
                    A::F(1.0 / (c.head_dim as f32).sqrt()),
                    A::P(s.kvd),
                    A::I(t as i32),
                    A::P(p.pml),
                    A::P(p.pacc),
                ],
            )?;
            if zs > 1 {
                self.launch(
                    "attn_tc_merge",
                    (t as u32, c.n_head as u32),
                    128,
                    0,
                    &[
                        A::P(p.pml),
                        A::P(p.pacc),
                        A::P(p.sinks),
                        A::P(p.gate),
                        A::P(self.b.pos),
                        A::P(p.att),
                        A::I(c.n_head as i32),
                        A::I(t as i32),
                        A::I(zs as i32),
                    ],
                )?;
            }
        } else if flash {
            self.launch(
                "attn_flash_b",
                (c.n_head_kv as u32, t.div_ceil(16) as u32),
                128,
                FLASH_SMEM as u32,
                &[
                    A::P(p.q),
                    A::P(p.r),
                    A::P(p.sinks),
                    A::P(p.gate),
                    A::P(s.kcache),
                    A::P(s.vcache),
                    A::P(l.rel_bias),
                    A::P(self.b.pos),
                    A::P(p.att),
                    A::I(c.n_head as i32),
                    A::I(c.n_head_kv as i32),
                    A::I(c.n_rel as i32),
                    A::I(extent as i32),
                    A::I(if l.swa { c.n_swa as i32 } else { 0 }),
                    A::I(s.cache_len as i32),
                    A::F(1.0 / (c.head_dim as f32).sqrt()),
                    A::P(s.kvd),
                    A::I(t as i32),
                ],
            )?;
        } else {
        self.launch(
            "attn_b",
            (c.n_head as u32, t as u32),
            256,
            0,
            &[
                A::P(p.q),
                A::P(p.r),
                A::P(p.sinks),
                A::P(p.gate),
                A::P(s.kcache),
                A::P(s.vcache),
                A::P(l.rel_bias),
                A::P(self.b.pos),
                A::P(p.att),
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
        }
        self.gemm(&l.wo, p.att, 1, p.ao, t, false)?;
        self.lora_o(il, p.att, p.ao, t)?;
        if ip % c.block == 0 {
            let slot_p = *pool_next;
            *pool_next += 1;
            self.copy(p.cur, p.pool + slot_p as u64 * td, t * d)?;
            blocks.push(slot_p);
            self.conv_b(
                t,
                p.ao,
                l.attn_post_conv,
                None,
                s.hist_attn,
                0,
                p.ffn_inp,
                d,
            )?;
        } else {
            self.conv_b(
                t,
                p.ao,
                l.attn_post_conv,
                None,
                s.hist_attn,
                p.cur,
                p.ffn_inp,
                d,
            )?;
        }
        match msgs {
            None => self.mix_b(
                t,
                blocks,
                p.ffn_inp,
                l.ffn_res_query,
                1,
                p.x,
                [l.ffn_norm, 0, 0],
                p.xn,
            )?,
            Some(lp) => {
                self.mix_b(t, blocks, p.ffn_inp, l.ffn_res_query, 1, p.x, [0; 3], 0)?;
                self.control_b(t, lp, 3, &[p.x], &[p.ctlout])?;
                self.rmsnorm(p.ctlout, l.ffn_norm, p.xn, d, t)?;
            }
        }
        // MoE
        let k = c.n_expert_used;
        self.gemm(&l.gate_inp, p.xn, 1, p.rlog, t, false)?;
        self.launch(
            "moe_route_b",
            (t as u32, 1),
            32,
            0,
            &[
                A::P(p.rlog),
                A::P(l.exp_probs_b),
                A::P(p.ids),
                A::P(p.w),
                A::I(c.n_expert as i32),
                A::I(k as i32),
                A::F(c.expert_w_scale),
            ],
        )?;
        self.trace_prefill(p.ids, t * k, slot)?;
        self.launch(
            "moe_sort",
            (1, 1),
            1024,
            0,
            &[
                A::P(p.ids),
                A::I((t * k) as i32),
                A::I(c.n_expert as i32),
                A::P(p.off),
                A::P(p.alist),
            ],
        )?;
        // staged chunk: wait for the copy of this layer's cold experts and read them from VRAM
        let (mut gate_up, mut down) = (l.gate_up, l.down);
        if let (Some(kb), Some(st)) = (stage_k, &self.stage) {
            unsafe { sys::cuStreamWaitEvent(self.stream.cu_stream(), st.copied[kb], 0) }.result()?;
            if gate_up.stage_tab[kb] != 0 {
                gate_up.ptr = gate_up.stage_tab[kb];
            }
            if down.stage_tab[kb] != 0 {
                down.ptr = down.stage_tab[kb];
            }
        }
        self.gemm(&gate_up, p.xn, k, p.gu, t * k, true)?;
        self.launch(
            "situ_b",
            (c.n_ff_exp.div_ceil(256) as u32, (t * k) as u32),
            256,
            0,
            &[
                A::P(p.gu),
                A::P(l.gate_up_scale),
                A::P(p.ids),
                A::P(p.h),
                A::I(c.n_ff_exp as i32),
                A::F(c.situ_beta),
                A::F(c.situ_lb),
            ],
        )?;
        self.gemm(&down, p.h, 1, p.dy, t * k, true)?;
        if let (Some(kb), Some(st)) = (stage_k, &self.stage) {
            unsafe { sys::cuEventRecord(st.free[kb], self.stream.cu_stream()) }.result()?;
        }
        self.launch(
            "moe_combine_b",
            (d.div_ceil(256) as u32, t as u32),
            256,
            0,
            &[
                A::P(p.dy),
                A::P(p.w),
                A::P(l.down_scale),
                A::P(p.ids),
                A::I(k as i32),
                A::P(p.moe),
                A::I(d as i32),
                A::I(t as i32),
            ],
        )?;
        self.conv_b(
            t,
            p.moe,
            l.ffn_post_conv,
            None,
            s.hist_ffn,
            p.ffn_inp,
            p.cur,
            d,
        )?;
        Ok(())
    }

    /// Run one chunk of t <= pt tokens at the current position. With `last`, finish with the logits and
    /// the argmax of the last token (d_tok = next token, d_pos += t); otherwise d_pos += t.
    pub fn prefill_chunk(&self, toks: &[u32], last: bool) -> Result<()> {
        self.prefill_chunk_ex(toks, last, None)
    }

    /// `eval` = (logits scratch [64][n_vocab_pad], targets, nll out, argmax out) device pointers, indexed from 0
    /// for this chunk: every position gets its next-token NLL instead of sampling.
    pub fn prefill_chunk_ex(&self, toks: &[u32], last: bool, eval: Option<(u64, u64, u64, u64)>) -> Result<()> {
        let t = toks.len();
        if t == 0 || t > self.pt {
            bail!("bad chunk size {t}");
        }
        self.chunk_bufs(t)?;
        self.kv_write(t)?;
        let c = &self.cfg;
        let p = self.pbuf();
        let d = c.n_embd;
        let td = (t * d * 4) as u64;
        let tv: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        unsafe { result::memcpy_htod_async(p.tok, &tv, self.stream.cu_stream()) }?;
        // small chunks (chat turns, verification of drafted tokens) replay a CUDA graph per (size, last):
        // otherwise launching ~1400 kernels from the CPU costs more than running them
        if t <= 16 && eval.is_none() && !env_flag("INKWELL_NO_PGRAPH") {
            let key = (t, last);
            if !self.pgraphs.borrow().contains_key(&key) {
                self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = self.chunk_body(t, last, None);
                let g = self.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                r?;
                if let Some(g) = g {
                    self.pgraphs.borrow_mut().insert(key, g);
                }
            }
            if let Some(g) = self.pgraphs.borrow().get(&key) {
                g.launch()?;
                return Ok(());
            }
        }
        self.chunk_body(t, last, eval)
    }

    pub fn pb_tok(&self) -> u64 {
        self.pbuf().tok
    }

    pub fn chunk_body_pub(&self, t: usize) -> Result<()> {
        self.chunk_body(t, true, None)
    }

    fn chunk_body(&self, t: usize, last: bool, eval: Option<(u64, u64, u64, u64)>) -> Result<()> {
        if let Some(st) = &self.stage {
            st.on.set(t >= STAGE_MIN_TOKENS);
            st.v.set(0);
            if st.on.get() {
                self.lru_restage()?;
            }
        }
        let c = &self.cfg;
        let p = self.pbuf();
        let d = c.n_embd;
        let td = (t * d * 4) as u64;
        self.launch(
            "embed_b",
            (t as u32, 1),
            (d / 8).next_multiple_of(32) as u32,
            0,
            &[
                A::P(self.tok_embd.ptr),
                A::I(self.tok_embd.row_bytes as i32),
                A::P(p.tok),
                A::P(self.tok_norm),
                A::P(p.cur),
                A::I(d as i32),
                A::F(c.eps),
                A::I(type_code(self.tok_embd.ty)),
            ],
        )?;
        let mut blocks: Vec<usize> = Vec::new();
        let mut pool_next = 0usize;
        for il in 0..c.core_start {
            self.layer_b(t, il, il, il, &mut blocks, &mut pool_next, None)?;
        }
        let prelude = pool_next;
        pool_next += 1;
        self.copy(p.cur, p.pool + prelude as u64 * td, t * d)?;
        let prelude_blocks = blocks.clone();
        let n_core = c.core_end - c.core_start;
        for pass in 0..c.n_passes {
            let mut bank: Option<(Vec<usize>, usize)> = None;
            if pass > 0 {
                let bo = pool_next;
                pool_next += 1;
                self.copy(p.cur, p.pool + bo as u64 * td, t * d)?;
                bank = Some((blocks[prelude_blocks.len() + 1..].to_vec(), bo));
                self.copy(p.pool + prelude as u64 * td, p.cur, t * d)?;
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
                    self.mix_b(
                        t,
                        bk,
                        p.pool + *bo as u64 * td,
                        lp.query,
                        4,
                        p.msg,
                        [0; 3],
                        0,
                    )?;
                    Some(lp)
                } else {
                    None
                };
                self.layer_b(t, ip, ip, slot, &mut blocks, &mut pool_next, msgs)?;
            }
        }
        for il in c.core_end..c.n_phys {
            self.layer_b(t, il, il, il, &mut blocks, &mut pool_next, None)?;
        }
        if pool_next > POOL {
            bail!("pool overflow");
        }
        if self.spec_on.get() {
            // verification: logits of every row, then the acceptance statistics of the drafted tokens
            self.mix_b(t, &blocks, p.cur, self.output_res_query, 1, p.x, [self.output_norm, 0, 0], p.xn)?;
            self.gemm(&self.output, p.xn, 1, p.vlogits, t, false)?;
            self.launch(
                "spec_rows",
                (t as u32, 1),
                256,
                0,
                &[
                    A::P(p.vlogits),
                    A::I(c.n_vocab as i32),
                    A::I(self.output.rows as i32),
                    A::F(c.softcap),
                    A::P(self.b.temp_d),
                    A::P(self.b.rng),
                    A::P(p.vdrafts),
                    A::P(p.vout),
                ],
            )?;
            return self.launch("rng_bump", (1, 1), 1, 0, &[A::P(self.b.rng), A::L(1009)]);
        }
        if let Some((lbuf, tgt, nll, am)) = eval {
            self.mix_b(t, &blocks, p.cur, self.output_res_query, 1, p.x, [self.output_norm, 0, 0], p.xn)?;
            let mut r0 = 0;
            while r0 < t {
                let nb = (t - r0).min(64);
                self.gemm(&self.output, p.xn + (r0 * d * 4) as u64, 1, lbuf, nb, false)?;
                self.launch(
                    "nll_rows",
                    (nb as u32, 1),
                    1024,
                    0,
                    &[
                        A::P(lbuf),
                        A::I(c.n_vocab as i32),
                        A::I(self.output.rows as i32),
                        A::F(c.softcap),
                        A::P(tgt + (4 * r0) as u64),
                        A::P(nll + (4 * r0) as u64),
                        A::P(am + (4 * r0) as u64),
                    ],
                )?;
                r0 += nb;
            }
            self.launch("pos_add", (1, 1), 1, 0, &[A::P(self.b.pos), A::I(t as i32)])?;
        } else if last {
            self.mix_b(
                t,
                &blocks,
                p.cur,
                self.output_res_query,
                1,
                p.x,
                [self.output_norm, 0, 0],
                p.xn,
            )?;
            let xlast = p.xn + ((t - 1) * d * 4) as u64;
            self.mv(&self.output, xlast, self.b.logits)?;
            self.launch(
                "pos_add",
                (1, 1),
                1,
                0,
                &[A::P(self.b.pos), A::I(t as i32 - 1)],
            )?;
            self.sample_kernel()?;
        } else {
            self.launch("pos_add", (1, 1), 1, 0, &[A::P(self.b.pos), A::I(t as i32)])?;
        }
        let _ = self.pool_b(0, 0);
        Ok(())
    }

    /// Speculative step: process `cur` (the token at the current position) and the drafted continuation in one
    /// batched pass, accept the drafts by exact rejection sampling (greedy when the temperature is 0), roll the
    /// recurrent state back to the last accepted token. Returns the accepted drafts followed by the next token,
    /// which is left in d_tok at the new position (as after a decode step).
    pub fn spec_verify(&self, cur: u32, drafts: &[u32], u01: &mut dyn FnMut() -> f32) -> Result<Vec<u32>> {
        let k = drafts.len();
        let t = k + 1;
        if t > 16 {
            bail!("at most 15 drafted tokens");
        }
        self.chunk_bufs(t)?;
        let p = self.pbuf();
        let p0 = self.pos()?;
        let mut toks = vec![cur as i32];
        toks.extend(drafts.iter().map(|&x| x as i32));
        let mut dr: Vec<i32> = drafts.iter().map(|&x| x as i32).collect();
        dr.push(-1);
        unsafe { result::memcpy_htod_async(p.tok, &toks, self.stream.cu_stream()) }?;
        unsafe { result::memcpy_htod_async(p.vdrafts, &dr, self.stream.cu_stream()) }?;
        self.spec_on.set(true);
        let key = (t + 1000, false);
        let res = (|| -> Result<()> {
            if !self.pgraphs.borrow().contains_key(&key) {
                self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let r = self.chunk_body(t, false, None);
                let g = self.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?;
                r?;
                if let Some(g) = g {
                    self.pgraphs.borrow_mut().insert(key, g);
                }
            }
            match self.pgraphs.borrow().get(&key) {
                Some(g) => g.launch()?,
                None => self.chunk_body(t, false, None)?,
            }
            Ok(())
        })();
        self.spec_on.set(false);
        res?;
        let mut out = vec![0f32; 4 * t];
        unsafe { result::memcpy_dtoh_async(&mut out, p.vout, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        let mut acc = Vec::with_capacity(t);
        let mut a = 0;
        let next;
        loop {
            if a == k {
                next = out[4 * a + 2].to_bits();
                break;
            }
            if u01() < out[4 * a] {
                acc.push(drafts[a]);
                a += 1;
            } else {
                next = out[4 * a + 1].to_bits();
                break;
            }
        }
        acc.push(next);
        // recurrent state after token a of the chunk; KV past it is simply overwritten later
        unsafe {
            result::memcpy_dtod_async(self.hist_all, self.hseq_all + (a * self.hist_bytes) as u64, self.hist_bytes, self.stream.cu_stream())
        }?;
        self.set_pos(p0 + a + 1)?;
        let v = [next as i32];
        unsafe { result::memcpy_htod_async(self.b.tok, &v, self.stream.cu_stream()) }?;
        Ok(acc)
    }

    /// Teacher-forced evaluation: NLL of every next token and the argmax at every position.
    pub fn eval_nll(&self, toks: &[u32]) -> Result<(Vec<f32>, Vec<u32>)> {
        let n = toks.len();
        let alloc = |bytes: usize| -> Result<u64> { Ok(self.stream.alloc_zeros::<u8>(bytes.max(4))?.leak().tracked()) };
        let lbuf = alloc(64 * self.output.rows * 4)?;
        let mut targets: Vec<i32> = toks[1..].iter().map(|&x| x as i32).collect();
        targets.push(0);
        let tgt = alloc(4 * n)?;
        let nll = alloc(4 * n)?;
        let am = alloc(4 * n)?;
        unsafe { result::memcpy_htod_async(tgt, &targets, self.stream.cu_stream()) }?;
        let mut i = 0;
        while i < n {
            let e = (i + self.pt).min(n);
            let off = (4 * i) as u64;
            self.prefill_chunk_ex(&toks[i..e], false, Some((lbuf, tgt + off, nll + off, am + off)))?;
            i = e;
        }
        let mut nv = vec![0f32; n];
        let mut av = vec![0i32; n];
        unsafe { result::memcpy_dtoh_async(&mut nv, nll, self.stream.cu_stream()) }?;
        unsafe { result::memcpy_dtoh_async(&mut av, am, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        // scratch is leaked on purpose: evaluation runs once per process
        nv.pop();
        av.pop();
        Ok((nv, av.into_iter().map(|x| x as u32).collect()))
    }

    /// Prefill a part of a prompt; with `last`, the next token ends up in d_tok (as `prefill`).
    pub fn prefill_part(&self, toks: &[u32], last: bool) -> Result<()> {
        let n = toks.len();
        let mut i = 0;
        while i < n {
            let e = (i + self.pt).min(n);
            self.prefill_chunk(&toks[i..e], last && e == n)?;
            i = e;
        }
        Ok(())
    }

    /// Prefill a whole prompt in chunks; the next token ends up in d_tok.
    pub fn prefill(&self, toks: &[u32]) -> Result<()> {
        let n = toks.len();
        let mut i = 0;
        while i < n {
            let e = (i + self.pt).min(n);
            self.prefill_chunk(&toks[i..e], e == n)?;
            i = e;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitk_splits_are_never_empty_and_fit() {
        for cols in (32..=9216).step_by(32) {
            for want in 1..=300 {
                for (rows, n) in [(128, 512), (64, 1024), (2304, 64), (4608, 512)] {
                    let s = splitk_splits(want, cols, rows, n);
                    let kb = cols / 32;
                    assert!(s >= 1 && s <= kb.max(1));
                    // the kernels' split: ceil(kb / s) blocks each, the last one not empty
                    let per = kb.div_ceil(s);
                    assert!((s - 1) * per < kb, "cols {cols} want {want}: split {s} empty");
                    assert!(s == 1 || 4 * rows * n * s <= SPLITK_BYTES);
                }
            }
        }
    }
}
