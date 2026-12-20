//! Batched prompt reading on Metal (stage 4 of the Mac port): a chunk of up to `pt` tokens goes through every
//! layer visit at once, as in prefill.rs of the CUDA engine. The dense projections and the experts are GEMMs on
//! the simdgroup matrix units, with the weights dequantized on the fly; the experts are grouped by expert
//! (moe_sort) so that each expert's weights are read once per chunk. The other kernels are the ones of a single
//! token with a token index (kernels5.cu), so a chunk gives the same results as the same tokens one by one, up
//! to the order of the sums.

use super::*;

/// The activations of a chunk: every buffer holds `pt` rows.
pub(super) struct PBufs {
    tok: u64,
    cur: u64,
    pool: u64,
    inbuf: u64,
    ctlout: u64,
    msg: u64,
    cat: u64,
    cg: u64,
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
    off: u64,
    alist: u64,
    /// GEMM tiles of the grouped matrices (moe_sort): count, then expert | tile << 16
    tiles: u64,
    gu: u64,
    h: u64,
    dy: u64,
    moe: u64,
}

impl PBufs {
    /// Lay the buffers out with `alloc` (bytes -> address); called once to count, once for real.
    pub(super) fn layout(c: &Config, pt: usize, alloc: &mut dyn FnMut(usize) -> Result<u64>) -> Result<Self> {
        let d = c.n_embd;
        let kvd = c.n_head_kv * c.head_dim;
        let nh = c.n_head * c.head_dim;
        let k = c.n_expert_used;
        let mut f = |n: usize| alloc(4 * n * pt);
        Ok(PBufs {
            tok: f(1)?,
            cur: f(d)?,
            pool: f(POOL * d)?,
            inbuf: f(3 * d)?,
            ctlout: f(3 * d)?,
            msg: f(4 * d)?,
            cat: f(2 * d)?,
            cg: f(64)?,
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
            r: f(c.n_head * c.n_rel)?,
            sinks: f(c.n_head)?,
            gate: f(nh)?,
            att: f(nh)?,
            ao: f(d)?,
            ffn_inp: f(d)?,
            x: f(d)?,
            xn: f(d)?,
            rlog: f(c.n_expert)?,
            ids: f(k)?,
            w: f(k)?,
            off: alloc(4 * (2 * c.n_expert + 3))?,
            alist: alloc(4 * k * pt)?,
            tiles: alloc(4 * (k * pt / 32 + c.n_expert + 2))?,
            gu: alloc(4 * k * 2 * c.n_ff_exp * pt)?,
            h: alloc(4 * k * c.n_ff_exp * pt)?,
            dy: alloc(4 * k * d * pt)?,
            moe: alloc(4 * d * pt)?,
        })
    }

    /// Bytes of the layout, with the arena's 256-byte alignment.
    pub(super) fn bytes(c: &Config, pt: usize) -> usize {
        let mut total = 0usize;
        let _ = Self::layout(c, pt, &mut |n| {
            total = total.next_multiple_of(256) + n.max(4);
            Ok(0)
        });
        total + 256
    }
}

/// What `metal_chunk` leaves free in the memory Metal may use, besides the engine and the weights: on a Mac that
/// memory is the system's too, and `serve --ctx auto` (sized for 512-token chunks) keeps the 512 chunk and its memory
/// (M5 Pro 24 GB, UD-IQ3_XXS: context 171,008, 16.61 of 17.76 GiB).
pub(super) const CHUNK_HEADROOM: usize = 1 << 30;

/// The prompt chunk of the Metal engine: INKWELL_METAL_PT (16..=2048) if given, else the largest of 2048, 1024
/// and 512 whose engine memory `fits` (as the CUDA engine picks its chunk, vram.rs `Plan::chunk`), else 512. The
/// experts' GEMMs read and expand the weights of every expert once per tile of 32 tokens of that expert: with 128
/// experts and 8 per token, a chunk of 512 gives an expert 32 tokens on average, one or two tiles often half
/// empty. Measured on an M5 Pro, UD-IQ3_XXS, 4,096 tokens: 512 reads 319 tok/s, 1024 352, 2048 382, same
/// logits (KL against one token at a time 7.36e-5 with each). On an M1 Pro 16 GB, 4000 tokens: 512 read 96.6
/// tok/s, 256 78.7. A context that leaves no room (`serve --ctx auto` takes all of it) keeps 512.
pub(super) fn metal_chunk(fits: impl Fn(usize) -> bool) -> usize {
    if let Some(v) = std::env::var("INKWELL_METAL_PT").ok().and_then(|v| v.parse::<usize>().ok()) {
        return v.clamp(16, crate::shared::PT_MAX) / 16 * 16;
    }
    [crate::shared::PT_MAX, 1024, crate::shared::PT].into_iter().find(|&p| fits(p)).unwrap_or(crate::shared::PT)
}

fn gemm_name(t: GgmlType) -> Option<String> {
    gemv_name(t).map(|n| n.replacen("gemv_", "gemm_", 1))
}

impl Engine {
    fn launch3(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[A], key: &str) -> Result<()> {
        {
            let mut cur = self.batch.borrow_mut();
            if cur.is_none() {
                *cur = Some(self.dev.batch()?);
            }
            self.dev.launch(cur.as_ref().unwrap(), name, grid, block, 0, args)?;
        }
        self.prof_mark(key)
    }

    /// Y[a] = W[mat] . X[a / x_div] for n activation rows; `grouped`: the rows are the expert assignments of
    /// the chunk, grouped by expert by moe_sort (alist, off).
    fn gemm(&self, w: &GT, x: u64, x_div: usize, y: u64, n: usize, grouped: bool) -> Result<()> {
        let p = &self.pb;
        if w.cols % 32 != 0 || std::env::var_os("INKWELL_METAL_NO_GEMM").is_some() {
            // one GEMV per row of activations (each weight row read n times): the arithmetic of the one-token
            // path, for the checks
            if !grouped {
                return self.gemv(w, 0, x, w.cols, y, w.rows, n);
            }
            let mut xs = x;
            if x_div > 1 {
                // the experts' input row of every assignment: dy is free until the down projection writes it
                if x_div * w.cols > self.cfg.n_embd * self.cfg.n_expert_used {
                    bail!("expert input too large for the GEMV fallback");
                }
                self.launch(
                    "rows_repeat",
                    (w.cols.div_ceil(256) as u32, n as u32),
                    256,
                    0,
                    &[A::P(x), A::P(p.dy), A::I(w.cols as i32), A::I(x_div as i32), A::I(n as i32)],
                )?;
                xs = p.dy;
            }
            return self.gemv(w, p.ids, xs, w.cols, y, w.rows, n);
        }
        let mut name = gemm_name(w.ty).with_context(|| format!("no gemm for {:?}", w.ty))?;
        if self.dev.has_tensor() {
            // the same tiles on the Metal 4 matrix units, f32 values as two halves (kernels.metal, gemmt_impl);
            // INKWELL_METAL_TENSOR_HALF=1: plain half operands
            name = name.replacen("gemm_", "gemmt_", 1);
            if std::env::var_os("INKWELL_METAL_TENSOR_HALF").is_some() {
                name += "_half";
            }
        }
        // grouped: at most n/32 full tiles plus one partial tile per expert
        let (alist, off, tiles, gy) = if grouped {
            (p.alist, p.off, p.tiles, n / 32 + self.cfg.n_expert.min(n))
        } else {
            (0, 0, 0, n.div_ceil(32))
        };
        self.launch3(
            &name,
            (w.rows.div_ceil(64) as u32, gy as u32, 1),
            128,
            &[
                A::P(w.ptr),
                A::L(if grouped { w.mat_stride as i64 } else { 0 }),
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
            &format!("{name} {} {}x{}", if grouped { "experts" } else { "dense" }, w.rows, w.cols),
        )
    }

    fn mix_b(&self, t: usize, blocks: &[usize], cur: u64, queries: u64, nq: usize, out: u64) -> Result<()> {
        if blocks.len() > 6 {
            bail!("too many blocks for mix");
        }
        let mut idx = [0i32; 6];
        for (i, &b) in blocks.iter().enumerate() {
            idx[i] = b as i32;
        }
        let mut args = vec![A::P(self.pb.pool)];
        args.extend(idx.iter().map(|&v| A::I(v)));
        args.extend([
            A::I(blocks.len() as i32),
            A::P(cur),
            A::P(queries),
            A::I(nq as i32),
            A::P(out),
            A::I(self.cfg.n_embd as i32),
            A::I(t as i32),
        ]);
        self.launch("mix_b", (t as u32, 1), 512, 0, &args)
    }

    fn control_b(&self, t: usize, x: u64, msg: u64, lp: &GLoop, j: usize, out: u64) -> Result<()> {
        let d = self.cfg.n_embd;
        let p = &self.pb;
        self.launch("ctl_cat_b", (t as u32, 1), 512, 0, &[A::P(x), A::P(msg), A::P(p.cat), A::I(d as i32)])?;
        self.gemm(&lp.down[j], p.cat, 1, p.cg, t, false)?;
        self.gemm(&lp.gain[j], p.cg, 1, p.ga, t, false)?;
        self.gemm(&lp.forget[j], p.cg, 1, p.fo, t, false)?;
        let total = t * d;
        self.launch(
            "ctl_combine",
            (total.div_ceil(256) as u32, 1),
            256,
            0,
            &[A::P(x), A::P(msg), A::P(p.ga), A::P(p.fo), A::P(out), A::I(total as i32)],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_b(&self, t: usize, x: u64, w: u64, dynamic: Option<u64>, hist: u64, resid: u64, out: u64, c: usize) -> Result<()> {
        let nc = self.cfg.n_conv;
        let div = ((if dynamic.is_some() { 2 } else { 1 } * nc + 1) as f32).sqrt();
        self.launch(
            "conv_b",
            (c.div_ceil(64) as u32, 1),
            64,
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
        )
    }

    /// One layer visit for the t tokens of the chunk: the one-token `layer` with every step over t rows.
    #[allow(clippy::too_many_arguments)]
    fn layer_b(&self, t: usize, il: usize, ip: usize, slot: usize, blocks: &mut Vec<usize>, pool_next: &mut usize, msgs: Option<&GLoop>) -> Result<()> {
        let c = &self.cfg;
        let p = &self.pb;
        let l = &self.layers[il];
        let s = &self.slots[slot];
        let d = c.n_embd;
        let td = (t * d * 4) as u64;
        let kvd = c.n_head_kv * c.head_dim;

        let mut inp = [p.cur; 3];
        if let Some(q) = l.attn_res_query {
            let nq = if l.swa { 1 } else { 3 };
            self.mix_b(t, blocks, p.cur, q, nq, p.inbuf)?;
            inp = if l.swa { [p.inbuf; 3] } else { [p.inbuf, p.inbuf + td, p.inbuf + 2 * td] };
        }
        if let Some(lp) = msgs {
            for j in 0..3 {
                let out = p.ctlout + j as u64 * td;
                self.control_b(t, inp[j], p.msg + j as u64 * td, lp, j, out)?;
                inp[j] = out;
            }
        }
        let normed = [p.normed, p.normed + td, p.normed + 2 * td];
        let n_in = if l.swa {
            if msgs.is_some() {
                for j in 0..3 {
                    self.rmsnorm(inp[j], l.attn_norm, normed[j], d, t)?;
                }
                normed
            } else {
                self.rmsnorm(inp[0], l.attn_norm, normed[0], d, t)?;
                [normed[0]; 3]
            }
        } else {
            self.rmsnorm(inp[0], l.q_inp_norm, normed[0], d, t)?;
            self.rmsnorm(inp[1], l.k_inp_norm, normed[1], d, t)?;
            self.rmsnorm(inp[2], l.v_inp_norm, normed[2], d, t)?;
            normed
        };

        self.gemm(&l.wq, n_in[0], 1, p.q, t, false)?;
        self.gemm(&l.wk, n_in[1], 1, p.kr, t, false)?;
        self.gemm(&l.wv, n_in[2], 1, p.vr, t, false)?;
        self.gemm(&l.wrel, n_in[0], 1, p.r, t, false)?;
        self.gemm(&l.sink_proj, n_in[0], 1, p.sinks, t, false)?;
        self.gemm(&l.wgate, n_in[0], 1, p.gate, t, false)?;
        let (mut kdyn, mut vdyn) = (None, None);
        if let (Some(kp), Some(vp)) = (&l.k_conv_proj, &l.v_conv_proj) {
            self.gemm(kp, n_in[1], 1, p.kd, t, false)?;
            self.gemm(vp, n_in[2], 1, p.vd, t, false)?;
            kdyn = Some(p.kd);
            vdyn = Some(p.vd);
        }
        self.conv_b(t, p.kr, l.k_conv, kdyn, s.hist_k, 0, p.kbuf, kvd)?;
        self.conv_b(t, p.vr, l.v_conv, vdyn, s.hist_v, 0, p.vbuf, kvd)?;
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
        // the matrix-unit kernel: G = n_head / n_head_kv query heads per kv head (at most 8), head_dim 128,
        // n_rel <= 16; NB = 8 / G blocks of 8 tokens per threadgroup, one simdgroup per (block, head)
        let g = c.n_head / c.n_head_kv.max(1);
        let mma = c.n_head % c.n_head_kv.max(1) == 0 && (1..=8).contains(&g) && c.head_dim == 128 && c.n_rel <= 16
            && std::env::var_os("INKWELL_METAL_ATTN_OLD").is_none();
        let nb = (8 / g.max(1)).max(1);
        // on Metal 4 matrix units (M5 and later): the same kernel with its products on them, f32 operands (issue #65;
        // on by default since docs/measurements/2026-12-13_v0.8-mac-m5, INKWELL_METAL_ATTN_T=0 runs attn_mma_b)
        let tensor = mma && self.dev.has_tensor() && std::env::var("INKWELL_METAL_ATTN_T").as_deref() != Ok("0");
        let (kname, grid, threads) = if mma {
            (if tensor { "gemmt_attn_b" } else { "attn_mma_b" }, (c.n_head_kv as u32, t.div_ceil(8 * nb) as u32), (32 * g * nb) as u32)
        } else {
            ("attn_b", (c.n_head as u32, t as u32), 256)
        };
        let mut args = vec![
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
        ];
        if mma {
            args.push(A::I(t as i32));
        }
        args.push(A::P(s.kvd));
        // the profile tells the global layers (keys from the whole context) from the sliding-window ones
        let key = format!("{kname} {}", if l.swa { "window" } else { "global" });
        self.launch_k(kname, grid, threads, 0, &args, &key)?;
        self.gemm(&l.wo, p.att, 1, p.ao, t, false)?;
        self.lora_o(il, p.att, p.ao, t)?;
        if ip % c.block == 0 {
            let slot_p = *pool_next;
            *pool_next += 1;
            self.copy(p.cur, p.pool + slot_p as u64 * td, t * d)?;
            blocks.push(slot_p);
            self.conv_b(t, p.ao, l.attn_post_conv, None, s.hist_attn, 0, p.ffn_inp, d)?;
        } else {
            self.conv_b(t, p.ao, l.attn_post_conv, None, s.hist_attn, p.cur, p.ffn_inp, d)?;
        }
        self.mix_b(t, blocks, p.ffn_inp, l.ffn_res_query, 1, p.x)?;
        let mut xp = p.x;
        if let Some(lp) = msgs {
            self.control_b(t, p.x, p.msg + 3 * td, lp, 3, p.ctlout)?;
            xp = p.ctlout;
        }
        self.rmsnorm(xp, l.ffn_norm, p.xn, d, t)?;

        // MoE: route, group the assignments by expert, one GEMM per expert tile
        let k = c.n_expert_used;
        self.gemm(&l.gate_inp, p.xn, 1, p.rlog, t, false)?;
        self.launch(
            "moe_route_b",
            (t as u32, 1),
            32,
            0,
            &[A::P(p.rlog), A::P(l.exp_probs_b), A::P(p.ids), A::P(p.w), A::I(c.n_expert as i32), A::I(k as i32), A::F(c.expert_w_scale)],
        )?;
        if self.trace_on.get() {
            // the console: how many of the chunk's (token, expert) pairs go to each expert of this visit
            let ne = c.n_expert;
            self.launch(
                "route_hist_b",
                (((t * k).div_ceil(256) as u32).clamp(1, 64), 1),
                256,
                0,
                &[A::P(p.ids), A::I((t * k) as i32), A::I(ne as i32), A::P(self.tr.hist_pre + (4 * ne * slot) as u64)],
            )?;
        }
        self.launch(
            "moe_sort",
            (1, 1),
            1024,
            0,
            &[A::P(p.ids), A::I((t * k) as i32), A::I(c.n_expert as i32), A::P(p.off), A::P(p.alist), A::P(p.tiles)],
        )?;
        self.gemm(&l.gate_up, p.xn, k, p.gu, t * k, true)?;
        self.launch(
            "moe_situ",
            (c.n_ff_exp.div_ceil(256) as u32, (t * k) as u32),
            256,
            0,
            &[A::P(p.gu), A::P(l.gate_up_scale), A::P(p.ids), A::P(p.h), A::I(c.n_ff_exp as i32), A::F(c.situ_beta), A::F(c.situ_lb)],
        )?;
        self.gemm(&l.down, p.h, 1, p.dy, t * k, true)?;
        self.launch(
            "moe_combine_b",
            (d.div_ceil(256) as u32, t as u32),
            256,
            0,
            &[A::P(p.dy), A::P(p.w), A::P(l.down_scale), A::P(p.ids), A::I(k as i32), A::P(p.moe), A::I(d as i32), A::I(t as i32)],
        )?;
        self.conv_b(t, p.moe, l.ffn_post_conv, None, s.hist_ffn, p.ffn_inp, p.cur, d)?;
        Ok(())
    }

    /// One chunk of t <= pt tokens at the current position. With `last`: the logits of the last token, the next
    /// token in d_tok and pos += t (the sampling kernel adds the last 1); otherwise pos += t.
    pub(super) fn chunk(&self, toks: &[u32], last: bool) -> Result<()> {
        self.chunk_ex(toks, last, None).map(|_| ())
    }

    /// The chunk, then with `targets` (the next token of every row): the NLL and the argmax of every row from the
    /// softcapped logits (the quality check of the chunked path, as eval_nll does one token at a time).
    pub(super) fn chunk_ex(&self, toks: &[u32], last: bool, targets: Option<&[u32]>) -> Result<Vec<(f32, u32)>> {
        let t = toks.len();
        if t == 0 || t > self.pt {
            bail!("bad chunk size {t}");
        }
        let c = &self.cfg;
        let p = &self.pb;
        let b = &self.b;
        let d = c.n_embd;
        let td = (t * d * 4) as u64;
        if targets.is_some() && self.eval_buf.borrow().is_none() {
            // before the first kernel of the batch: a batch declares to the GPU only the buffers that exist when
            // it starts, so a buffer made later stays invisible to it (its writes are lost) until the next batch
            self.sync()?;
            *self.eval_buf.borrow_mut() = Some(self.dev.alloc(4 * self.output.rows * 32)?);
        }
        let tv: Vec<i32> = toks.iter().map(|&x| x as i32).collect();
        self.write(p.tok, &tv)?;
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
        let pool = |i: usize| p.pool + i as u64 * td;
        let mut blocks: Vec<usize> = Vec::new();
        let mut pool_next = 0usize;
        for il in 0..c.core_start {
            self.layer_b(t, il, il, il, &mut blocks, &mut pool_next, None)?;
        }
        let prelude = pool_next;
        pool_next += 1;
        self.copy(p.cur, pool(prelude), t * d)?;
        let prelude_blocks = blocks.clone();
        let n_core = c.core_end - c.core_start;
        for pass in 0..c.n_passes {
            let mut bank: Option<(Vec<usize>, usize)> = None;
            if pass > 0 {
                let bo = pool_next;
                pool_next += 1;
                self.copy(p.cur, pool(bo), t * d)?;
                bank = Some((blocks[prelude_blocks.len() + 1..].to_vec(), bo));
                self.copy(pool(prelude), p.cur, t * d)?;
                blocks = prelude_blocks.clone();
            }
            for ip in c.core_start..c.core_end {
                let slot = if pass == 0 { ip } else { c.n_phys + (pass - 1) * n_core + (ip - c.core_start) };
                let lp = &self.loops[ip - c.core_start];
                let msgs = if let Some((bk, bo)) = &bank {
                    self.mix_b(t, bk, pool(*bo), lp.query, 4, p.msg)?;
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
        if let Some(tg) = targets {
            let mut out = Vec::with_capacity(t);
            self.mix_b(t, &blocks, p.cur, self.output_res_query, 1, p.x)?;
            self.rmsnorm(p.x, self.output_norm, p.xn, d, t)?;
            let rows = self.output.rows;
            let nb_max = 32usize;
            let (lbuf, laddr) = self.eval_buf.borrow().as_ref().unwrap().clone();
            let cap = c.softcap;
            let nv = c.n_vocab;
            let mut r0 = 0;
            while r0 < t {
                let nb = (t - r0).min(nb_max);
                self.gemm(&self.output, p.xn + (r0 * d * 4) as u64, 1, laddr, nb, false)?;
                self.sync()?;
                use objc2_metal::MTLBuffer;
                let all = unsafe { std::slice::from_raw_parts(lbuf.contents().as_ptr() as *const f32, rows * nb) };
                for i in 0..nb {
                    let lg = &all[i * rows..i * rows + nv];
                    let v: Vec<f32> = lg.iter().map(|&x| if cap > 0.0 { cap * (x / cap).tanh() } else { x }).collect();
                    let (am, m) = v.iter().enumerate().fold((0usize, f32::MIN), |b, (j, &x)| if x > b.1 { (j, x) } else { b });
                    let z: f64 = v.iter().map(|&x| ((x - m) as f64).exp()).sum();
                    let tgt = tg[r0 + i] as usize;
                    out.push(((z.ln() - (v[tgt] - m) as f64) as f32, am as u32));
                }
                r0 += nb;
            }
            self.launch("pos_add", (1, 1), 32, 0, &[A::P(b.pos), A::I(t as i32)])?;
            self.sync()?;
            return Ok(out);
        }
        if last {
            // the output of the last token only: its row of cur is the state the one-token path would have
            let last_row = p.cur + ((t - 1) * d * 4) as u64;
            let last_blocks: Vec<u64> = blocks.iter().map(|&i| pool(i) + ((t - 1) * d * 4) as u64).collect();
            // gather the last rows into the one-token pool, then the one-token output head
            for (i, &src) in last_blocks.iter().enumerate() {
                self.copy(src, self.pool(i), d)?;
            }
            self.copy(last_row, b.cur, d)?;
            let idx: Vec<usize> = (0..blocks.len()).collect();
            self.mix(&idx, b.cur, self.output_res_query, 1, b.x)?;
            self.rmsnorm(b.x, self.output_norm, b.xn, d, 1)?;
            self.mv(&self.output, b.xn, b.logits)?;
            self.launch("pos_add", (1, 1), 32, 0, &[A::P(b.pos), A::I(t as i32 - 1)])?;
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
            )?;
        } else {
            self.launch("pos_add", (1, 1), 32, 0, &[A::P(b.pos), A::I(t as i32)])?;
        }
        self.sync()?;
        Ok(Vec::new())
    }

    /// NLL and argmax of every next token of `toks`, the prompt read in chunks (eval_nll reads it one token at a
    /// time): the perplexity of the chunked path.
    pub fn eval_nll_chunked(&self, toks: &[u32]) -> Result<(Vec<f32>, Vec<u32>)> {
        let n = toks.len().saturating_sub(1);
        let (mut nll, mut arg) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut i = 0;
        while i < n {
            let e = (i + self.pt).min(n);
            for (a, b) in self.chunk_ex(&toks[i..e], false, Some(&toks[i + 1..e + 1]))? {
                nll.push(a);
                arg.push(b);
            }
            i = e;
        }
        Ok((nll, arg))
    }
}
