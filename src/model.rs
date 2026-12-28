//! CPU reference forward pass of Inkling-2-Mini (GGUF arch `inkling2`, legacy looped layout).
//!
//! Written for clarity, not speed: one token at a time, f32 everywhere, weights dequantized on the fly.
//! It mirrors llama.cpp's src/models/inkling2.cpp + inkling2-loop.cpp and is the oracle for the GPU path.

use crate::gguf::{GgmlType, Gguf, TensorInfo, Value};
use crate::quant;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;

/// A (possibly 3D) weight: `rows` outputs of `cols` inputs, `n_mat` stacked matrices (experts).
#[derive(Clone, Copy)]
pub struct W {
    pub ty: GgmlType,
    pub data: &'static [u8],
    pub cols: usize,
    pub rows: usize,
    pub row_bytes: usize,
}

impl W {
    pub fn from_tensor(g: &'static Gguf, t: &TensorInfo) -> Self {
        Self::new(g, t)
    }

    fn new(g: &'static Gguf, t: &TensorInfo) -> Self {
        let cols = t.dims[0] as usize;
        let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
        W {
            ty: t.ty,
            data: g.data(t),
            cols,
            rows,
            row_bytes: quant::row_bytes(t.ty, cols),
        }
    }

    /// y = W[mat] · x
    pub fn matvec_mat(&self, mat: usize, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let base = mat * self.rows * self.row_bytes;
        let cols = self.cols;
        y.par_chunks_mut(64).enumerate().for_each_init(
            || vec![0f32; cols],
            |buf, (ci, ych)| {
                for (k, yv) in ych.iter_mut().enumerate() {
                    let r = ci * 64 + k;
                    let o = base + r * self.row_bytes;
                    quant::dequant(self.ty, &self.data[o..o + self.row_bytes], buf);
                    *yv = dot(buf, x);
                }
            },
        );
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; self.rows];
        self.matvec_mat(0, x, &mut y);
        y
    }

    /// Dequantize the whole tensor (small tensors only).
    pub fn to_f32(&self) -> Vec<f32> {
        let n = self.data.len() / self.row_bytes * self.cols;
        let mut y = vec![0f32; n];
        for (src, dst) in self
            .data
            .chunks_exact(self.row_bytes)
            .zip(y.chunks_exact_mut(self.cols))
        {
            quant::dequant(self.ty, src, dst);
        }
        y
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 accumulators so that the compiler vectorizes (AVX2) and the sum is deterministic
    let mut acc = [0f32; 8];
    let (ca, ra) = a.split_at(a.len() / 8 * 8);
    let (cb, rb) = b.split_at(ca.len());
    for (x, y) in ca.chunks_exact(8).zip(cb.chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter().map(|v| v * s).collect()
}

fn rms_norm_w(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = rms_norm(x, eps);
    y.iter_mut().zip(w).for_each(|(a, b)| *a *= b);
    y
}

/// x*scale, then each row of `row` elements scaled to an L2 norm of at most t.
fn clip_rows(x: &mut [f32], scale: Option<&[f32]>, row: usize, t: f32) {
    if let Some(s) = scale {
        x.iter_mut().zip(s).for_each(|(a, b)| *a *= b);
    }
    for r in x.chunks_exact_mut(row) {
        let n = r.iter().map(|v| v * v).sum::<f32>().sqrt();
        let f = t / n.max(t);
        r.iter_mut().for_each(|v| *v *= f);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct Layer {
    swa: bool,
    attn_norm: Option<Vec<f32>>,
    q_inp_norm: Option<Vec<f32>>,
    k_inp_norm: Option<Vec<f32>>,
    v_inp_norm: Option<Vec<f32>>,
    k_conv_proj: Option<W>,
    v_conv_proj: Option<W>,
    wq: W,
    wk: W,
    wv: W,
    wo: W,
    wgate: W,
    wrel: W,
    sink_proj: W,
    q_clip: Vec<f32>,
    rel_bias: Vec<f32>, // [extent][16]
    rel_clip: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    attn_res_query: Option<Vec<f32>>, // [n_q][n_embd]
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_inp: W,
    exp_probs_b: Vec<f32>,
    gate_up: W,
    gate_up_scale: Option<Vec<f32>>,
    down: W,
    down_scale: Option<Vec<f32>>,
}

pub struct LoopCtl {
    down: [W; 4],
    gain: [W; 4],
    forget: [W; 4],
}

pub struct Config {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub n_swa: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub expert_w_scale: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub softcap: f32,
    pub n_vocab: usize,
    pub block: usize,
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub n_conv: usize,
}

pub struct Model {
    pub cfg: Config,
    tok_embd: W,
    tok_norm: Vec<f32>,
    output: W,
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    loop_res_query: Vec<f32>,
    loop_kv_res_query: Vec<f32>,
    /// new layout: per core layer the 4 message queries [q, k, v, ffn][n_embd]
    msg_query: Vec<Vec<f32>>,
    layers: Vec<Layer>,
    loops: Vec<LoopCtl>,
}

/// Per-slot (layer visit) recurrent state: conv histories and the KV cache.
struct Slot {
    hist_k: Vec<f32>, // [n_conv-1][C]
    hist_v: Vec<f32>,
    hist_attn: Vec<f32>,
    hist_ffn: Vec<f32>,
    k: Vec<f32>, // [pos][n_kv*hd]
    v: Vec<f32>,
}

pub struct State {
    slots: Vec<Slot>,
    pub pos: usize,
}

impl Model {
    pub fn load(g: &'static Gguf) -> Result<Self> {
        // "inkling2" (legacy layout, one block of hparams per layer visit) or "inkling2_loop" (physical layers)
        let arch = g.kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("inkling2").to_string();
        match arch.as_str() {
            "inkling2" | "inkling2_loop" => {}
            "qwen4exp" => bail!(
                "{arch}: Qwen4 has no GPU engine yet; only its CPU reference runs (inkwell qwen4-ref <first part.gguf> <ids> <n_gen>)"
            ),
            "nemochonk" => bail!(
                "{arch}: Mistral 5 Nano has no GPU engine yet; only its CPU reference runs (inkwell mistral5-ref <gguf> <ids> <n_gen>)"
            ),
            _ => bail!("unsupported GGUF architecture {arch:?}: Inkwell runs inkling2 and inkling2_loop"),
        }
        let legacy = arch == "inkling2";
        let pfx = arch.clone();
        let u = |k: &str| g.u(&format!("{pfx}.{k}")).map(|v| v as usize);
        let f = |k: &str| g.f(&format!("{pfx}.{k}")).map(|v| v as f32);
        let w = |n: &str| -> Result<W> { Ok(W::new(g, g.tensor(n)?)) };
        let wo = |n: &str| g.tensors.get(n).map(|t| W::new(g, t));
        let v32 = |n: &str| -> Result<Vec<f32>> { Ok(w(n)?.to_f32()) };
        let v32o = |n: &str| wo(n).map(|w| w.to_f32());
        let first = |k: &str| -> Result<usize> {
            match g.kv.get(&format!("{pfx}.{k}")) {
                Some(Value::Arr(a)) => a[0].as_u64().map(|v| v as usize).context(k.to_string()),
                Some(v) => v.as_u64().map(|v| v as usize).context(k.to_string()),
                None => bail!("missing {k}"),
            }
        };
        let (core_start, core_end, n_passes) = if legacy {
            (u("loop.core_start")?, u("loop.core_end")?, u("num_loops")?)
        } else {
            (u("loop.start")?, u("loop.end")?, u("loop.count")?)
        };
        let n_core = core_end - core_start;
        let n_phys = if legacy { u("block_count")? - (n_passes - 1) * n_core } else { u("block_count")? };
        let pattern: Vec<bool> = match g.kv.get(&format!("{pfx}.attention.sliding_window_pattern")) {
            Some(Value::Arr(a)) => a.iter().map(|v| matches!(v, Value::Bool(true))).collect(),
            _ => bail!("missing swa pattern"),
        };
        // legacy layout: the pattern is per visit; fold the coda back to its physical layers
        let is_swa = |p: usize| {
            if !legacy || p < core_end {
                pattern[p]
            } else {
                pattern[p + (n_passes - 1) * n_core]
            }
        };

        let cfg = Config {
            n_embd: u("embedding_length")?,
            n_head: first("attention.head_count")?,
            n_head_kv: first("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rel: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            n_swa: u("attention.sliding_window")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            log_floor: f("attention.log_scale_floor")?,
            log_alpha: f("attention.log_scale_alpha")?,
            expert_w_scale: f("expert_weights_scale")?,
            situ_beta: f("activation.situ_beta")?,
            situ_lb: f("activation.situ_linear_beta")?,
            softcap: f("final_logit_softcapping")?,
            n_vocab: u("vocab_size_unpadded")?,
            block: u("attn_res.block_size")?,
            n_phys,
            core_start,
            core_end,
            n_passes,
            n_conv: u("shortconv.l_cache")?,
        };

        let mut layers = Vec::with_capacity(n_phys);
        for i in 0..n_phys {
            let p = |s: &str| format!("blk.{i}.{s}");
            let swa = is_swa(i);
            layers.push(Layer {
                swa,
                attn_norm: v32o(&p("attn_norm.weight")),
                q_inp_norm: v32o(&p("attn_q_inp_norm.weight")),
                k_inp_norm: v32o(&p("attn_k_inp_norm.weight")),
                v_inp_norm: v32o(&p("attn_v_inp_norm.weight")),
                k_conv_proj: wo(&p("attn_k_conv_proj.weight")),
                v_conv_proj: wo(&p("attn_v_conv_proj.weight")),
                wq: w(&p("attn_q.weight"))?,
                wk: w(&p("attn_k.weight"))?,
                wv: w(&p("attn_v.weight"))?,
                wo: w(&p("attn_output.weight"))?,
                wgate: w(&p("attn_gate.weight"))?,
                wrel: w(&p("attn_rel.weight"))?,
                sink_proj: w(&p("attn_sink_proj.weight"))?,
                q_clip: v32(&p("attn_q_clip.weight"))?,
                rel_bias: v32(&p("attn_rel_bias.weight"))?,
                rel_clip: v32(&p("attn_rel_clip.weight"))?,
                k_conv: v32(&p("attn_k_conv.weight"))?,
                v_conv: v32(&p("attn_v_conv.weight"))?,
                attn_post_conv: v32(&p("attn_post_conv.weight"))?,
                ffn_post_conv: v32(&p("ffn_post_conv.weight"))?,
                attn_res_query: v32o(&p("attn_res_query.weight")),
                ffn_res_query: v32(&p("ffn_res_query.weight"))?,
                ffn_norm: v32(&p("ffn_norm.weight"))?,
                gate_inp: w(&p("ffn_gate_inp.weight"))?,
                exp_probs_b: v32(&p("exp_probs_b.bias"))?,
                gate_up: w(&p("ffn_gate_up_exps.weight"))?,
                gate_up_scale: v32o(&p("ffn_gate_up_exps.scale")),
                down: w(&p("ffn_down_exps.weight"))?,
                down_scale: v32o(&p("ffn_down_exps.scale")),
            });
        }
        let mut loops = Vec::new();
        for i in core_start..core_end {
            let names: [&str; 4] = if legacy { ["attn", "k", "v", "mlp"] } else { ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"] };
            let get = |kind: &str| -> Result<[W; 4]> {
                Ok([
                    w(&format!("blk.{i}.loop_{}_{kind}.weight", names[0]))?,
                    w(&format!("blk.{i}.loop_{}_{kind}.weight", names[1]))?,
                    w(&format!("blk.{i}.loop_{}_{kind}.weight", names[2]))?,
                    w(&format!("blk.{i}.loop_{}_{kind}.weight", names[3]))?,
                ])
            };
            loops.push(LoopCtl {
                down: get("down")?,
                gain: get("gain")?,
                forget: get("forget")?,
            });
        }
        Ok(Model {
            tok_embd: w("token_embd.weight")?,
            tok_norm: v32("token_embd_norm.weight")?,
            output: w("output.weight")?,
            output_norm: v32("output_norm.weight")?,
            output_res_query: v32("output_res_query.weight")?,
            loop_res_query: if legacy { v32("loop_res_query.weight")? } else { Vec::new() },
            loop_kv_res_query: if legacy { v32("loop_kv_res_query.weight")? } else { Vec::new() },
            msg_query: (core_start..core_end)
                .map(|i| v32o(&format!("blk.{i}.loop_msg_query.weight")).unwrap_or_default())
                .collect(),
            layers,
            loops,
            cfg,
        })
    }

    pub fn n_slots(&self) -> usize {
        self.cfg.n_phys + (self.cfg.n_passes - 1) * (self.cfg.core_end - self.cfg.core_start)
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let kv = c.n_head_kv * c.head_dim;
        let h = c.n_conv - 1;
        let slots = (0..self.n_slots())
            .map(|_| Slot {
                hist_k: vec![0.0; h * kv],
                hist_v: vec![0.0; h * kv],
                hist_attn: vec![0.0; h * c.n_embd],
                hist_ffn: vec![0.0; h * c.n_embd],
                k: Vec::new(),
                v: Vec::new(),
            })
            .collect();
        State { slots, pos: 0 }
    }

    /// Attention over the depth: RMS-normalize blocks and cur, softmax(states·q/sqrt(d)) per query, mix.
    fn mix(&self, blocks: &[Vec<f32>], cur: &[f32], queries: &[f32]) -> Vec<Vec<f32>> {
        let d = self.cfg.n_embd;
        let mut states: Vec<Vec<f32>> = blocks.iter().map(|b| rms_norm(b, 1e-6)).collect();
        states.push(rms_norm(cur, 1e-6));
        let scale = 1.0 / (d as f32).sqrt();
        queries
            .chunks_exact(d)
            .map(|q| {
                let s: Vec<f32> = states.iter().map(|st| dot(st, q) * scale).collect();
                let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = e.iter().sum();
                let mut out = vec![0f32; d];
                for (st, w) in states.iter().zip(&e) {
                    let w = w / z;
                    out.iter_mut().zip(st).for_each(|(o, v)| *o += w * v);
                }
                out
            })
            .collect()
    }

    /// Causal short convolution with residual; updates the history (last n_conv-1 inputs).
    fn convolve(
        &self,
        cur: &[f32],
        w: &[f32],
        dynamic: Option<&[f32]>,
        hist: &mut [f32],
    ) -> Vec<f32> {
        let nc = self.cfg.n_conv;
        let c = cur.len();
        let x = |k: usize, ch: usize| {
            if k == nc - 1 {
                cur[ch]
            } else {
                hist[k * c + ch]
            }
        };
        let mut out = vec![0f32; c];
        for ch in 0..c {
            let mut s = 0.0;
            for k in 0..nc {
                s += x(k, ch) * w[ch * nc + k];
            }
            out[ch] = s;
        }
        if let Some(dy) = dynamic {
            let n_heads = dy.len() / nc;
            let per = c / n_heads;
            for ch in 0..c {
                let h = ch / per;
                for lag in 0..nc {
                    out[ch] += x(nc - 1 - lag, ch) * dy[h * nc + lag];
                }
            }
        }
        let div = (((if dynamic.is_some() { 2 } else { 1 }) * nc + 1) as f32).sqrt();
        let res: Vec<f32> = cur.iter().zip(&out).map(|(a, b)| (a + b) / div).collect();
        // shift the history
        hist.copy_within(c.., 0);
        let last = hist.len() - c;
        hist[last..].copy_from_slice(cur);
        res
    }

    fn control(&self, cur: &[f32], msg: &[f32], ctl: &LoopCtl, j: usize) -> Vec<f32> {
        let mut cat = rms_norm(cur, 1e-6);
        cat.extend(rms_norm(msg, 1e-6));
        let gate = ctl.down[j].matvec(&cat);
        let gain = ctl.gain[j].matvec(&gate);
        let forget = ctl.forget[j].matvec(&gate);
        (0..cur.len())
            .map(|i| cur[i] - forget[i].tanh() * cur[i] + gain[i].tanh() * msg[i])
            .collect()
    }

    fn moe(&self, l: &Layer, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let logits = l.gate_inp.matvec(x);
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let mut idx: Vec<usize> = (0..c.n_expert).collect();
        idx.sort_by(|&a, &b| {
            (probs[b] + l.exp_probs_b[b])
                .partial_cmp(&(probs[a] + l.exp_probs_b[a]))
                .unwrap()
        });
        let sel = &idx[..c.n_expert_used];
        let sum: f32 = sel.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
        let mut out = vec![0f32; c.n_embd];
        let mut gu = vec![0f32; 2 * c.n_ff_exp];
        let mut y = vec![0f32; c.n_embd];
        for &e in sel {
            let we = probs[e] / sum * c.expert_w_scale;
            l.gate_up.matvec_mat(e, x, &mut gu);
            let s_gu = l.gate_up_scale.as_ref().map_or(1.0, |s| s[e]);
            let h: Vec<f32> = (0..c.n_ff_exp)
                .map(|i| {
                    let g = gu[i] * s_gu;
                    let u = gu[i + c.n_ff_exp] * s_gu;
                    let act = c.situ_beta * (g / c.situ_beta).tanh() * sigmoid(g);
                    act * c.situ_lb * (u / c.situ_lb).tanh()
                })
                .collect();
            l.down.matvec_mat(e, &h, &mut y);
            let s_d = l.down_scale.as_ref().map_or(1.0, |s| s[e]);
            out.iter_mut().zip(&y).for_each(|(o, v)| *o += we * s_d * v);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        st: &mut State,
        il: usize,
        ip: usize,
        slot: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<(&[Vec<f32>], &LoopCtl)>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[il];
        let pos = st.pos;
        let hd = c.head_dim;
        let kvd = c.n_head_kv * hd;
        let inp_sa = cur.clone();

        let mut inputs: [Vec<f32>; 3] = [cur.clone(), cur.clone(), cur.clone()];
        if let Some(q) = &l.attn_res_query {
            let mixed = self.mix(blocks, &cur, q);
            if l.swa {
                inputs = [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()];
            } else {
                inputs = [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()];
            }
        }
        if let Some((msgs, ctl)) = messages {
            for j in 0..3 {
                inputs[j] = self.control(&inputs[j], &msgs[j], ctl, j);
            }
        }
        if l.swa {
            let w = l.attn_norm.as_ref().unwrap();
            for inp in inputs.iter_mut() {
                *inp = rms_norm_w(inp, w, c.eps);
            }
        } else {
            inputs[0] = rms_norm_w(&inputs[0], l.q_inp_norm.as_ref().unwrap(), c.eps);
            inputs[1] = rms_norm_w(&inputs[1], l.k_inp_norm.as_ref().unwrap(), c.eps);
            inputs[2] = rms_norm_w(&inputs[2], l.v_inp_norm.as_ref().unwrap(), c.eps);
        }

        let slot_st = &mut st.slots[slot];
        let mut q = l.wq.matvec(&inputs[0]);
        let kdyn = l.k_conv_proj.map(|w| w.matvec(&inputs[1]));
        let mut k = self.convolve(
            &l.wk.matvec(&inputs[1]),
            &l.k_conv,
            kdyn.as_deref(),
            &mut slot_st.hist_k,
        );
        let vdyn = l.v_conv_proj.map(|w| w.matvec(&inputs[2]));
        let v = self.convolve(
            &l.wv.matvec(&inputs[2]),
            &l.v_conv,
            vdyn.as_deref(),
            &mut slot_st.hist_v,
        );
        let mut r = l.wrel.matvec(&inputs[0]);

        clip_rows(&mut q, Some(&l.q_clip), hd, c.qk_clip);
        clip_rows(&mut k, None, hd, c.qk_clip);
        let v: Vec<f32> = v
            .chunks_exact(hd)
            .flat_map(|h| rms_norm(h, c.eps))
            .collect();
        clip_rows(&mut r, Some(&l.rel_clip), c.n_rel, c.rel_clip);
        if !l.swa {
            let tau = 1.0 + c.log_alpha * (((pos + 1) as f32 / c.log_floor).max(1.0)).ln();
            q.iter_mut().for_each(|x| *x *= tau);
            r.iter_mut().for_each(|x| *x *= tau);
        }
        let sinks = l.sink_proj.matvec(&inputs[0]);

        slot_st.k.extend_from_slice(&k);
        slot_st.v.extend_from_slice(&v);
        let n_ctx = pos + 1;
        let first = if l.swa {
            n_ctx.saturating_sub(c.n_swa)
        } else {
            0
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let extent = if l.swa { c.n_swa } else { c.rel_extent };
        let group = c.n_head / c.n_head_kv;
        let mut attn = vec![0f32; c.n_head * hd];
        for h in 0..c.n_head {
            let kh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let rh = &r[h * c.n_rel..(h + 1) * c.n_rel];
            let mut scores = Vec::with_capacity(n_ctx - first);
            for j in first..n_ctx {
                let kj = &slot_st.k[j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                let d = pos - j;
                let bias = if d < extent {
                    dot(&l.rel_bias[d * c.n_rel..(d + 1) * c.n_rel], rh)
                } else {
                    0.0
                };
                scores.push(dot(qh, kj) * scale + bias);
            }
            let sink = sinks[h];
            let m = scores.iter().cloned().fold(sink, f32::max);
            let mut z = (sink - m).exp();
            let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            z += e.iter().sum::<f32>();
            let oh = &mut attn[h * hd..(h + 1) * hd];
            for (jj, w) in e.iter().enumerate() {
                let j = first + jj;
                let vj = &slot_st.v[j * kvd + kh * hd..j * kvd + (kh + 1) * hd];
                let w = w / z;
                oh.iter_mut().zip(vj).for_each(|(o, v)| *o += w * v);
            }
        }
        let gate = l.wgate.matvec(&inputs[0]);
        attn.iter_mut()
            .zip(&gate)
            .for_each(|(a, g)| *a *= sigmoid(*g));
        let mut o = l.wo.matvec(&attn);
        // the CPU reference follows the engines: the LoRA acts when the command turns it on (lora.rs)
        if let Some(lo) = crate::lora::get().filter(|_| crate::lora::default_on()) {
            lo.apply(il, &attn, &mut o);
        }
        let attn_out = self.convolve(&o, &l.attn_post_conv, None, &mut st.slots[slot].hist_attn);

        let cur = if ip % c.block == 0 {
            blocks.push(inp_sa);
            attn_out
        } else {
            inp_sa.iter().zip(&attn_out).map(|(a, b)| a + b).collect()
        };
        let ffn_inp = cur.clone();
        let mut x = self.mix(blocks, &cur, &l.ffn_res_query).pop().unwrap();
        if let Some((msgs, ctl)) = messages {
            x = self.control(&x, &msgs[3], ctl, 3);
        }
        let x = rms_norm_w(&x, &l.ffn_norm, c.eps);
        let moe = self.moe(l, &x);
        let ffn_out = self.convolve(&moe, &l.ffn_post_conv, None, &mut st.slots[slot].hist_ffn);
        ffn_inp.iter().zip(&ffn_out).map(|(a, b)| a + b).collect()
    }

    /// The legacy message queries of core layer i: rows res[2i], kv[2i], kv[2i+1], res[2i+1].
    fn legacy_query(&self, i: usize) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let row = |t: &[f32], r: usize| t[r * d..(r + 1) * d].to_vec();
        if !self.msg_query[i].is_empty() {
            return self.msg_query[i].clone();
        }
        let mut q = row(&self.loop_res_query, 2 * i);
        q.extend(row(&self.loop_kv_res_query, 2 * i));
        q.extend(row(&self.loop_kv_res_query, 2 * i + 1));
        q.extend(row(&self.loop_res_query, 2 * i + 1));
        q
    }

    /// Run one token at position st.pos; returns the logits (unpadded vocabulary).
    pub fn forward(&self, st: &mut State, token: u32) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.n_embd;
        let mut emb = vec![0f32; d];
        let rb = self.tok_embd.row_bytes;
        let o = token as usize * rb;
        quant::dequant(self.tok_embd.ty, &self.tok_embd.data[o..o + rb], &mut emb);
        let mut cur = rms_norm_w(&emb, &self.tok_norm, c.eps);

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for il in 0..c.core_start {
            cur = self.layer(st, il, il, il, cur, &mut blocks, None);
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        let n_core = c.core_end - c.core_start;
        for pass in 0..c.n_passes {
            let mut msg_src: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
            if pass > 0 {
                let bank = blocks[prelude_blocks.len() + 1..].to_vec();
                msg_src = Some((bank, cur.clone()));
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for ip in c.core_start..c.core_end {
                let slot = if pass == 0 {
                    ip
                } else {
                    c.n_phys + (pass - 1) * n_core + (ip - c.core_start)
                };
                cur = match &msg_src {
                    None => self.layer(st, ip, ip, slot, cur, &mut blocks, None),
                    Some((bank, bank_out)) => {
                        let msgs = self.mix(bank, bank_out, &self.legacy_query(ip - c.core_start));
                        let ctl = &self.loops[ip - c.core_start];
                        self.layer(st, ip, ip, slot, cur, &mut blocks, Some((&msgs, ctl)))
                    }
                };
            }
        }
        for il in c.core_end..c.n_phys {
            cur = self.layer(st, il, il, il, cur, &mut blocks, None);
        }
        let x = self
            .mix(&blocks, &cur, &self.output_res_query)
            .pop()
            .unwrap();
        let x = rms_norm_w(&x, &self.output_norm, c.eps);
        let mut logits = self.output.matvec(&x);
        logits.truncate(c.n_vocab);
        if c.softcap > 0.0 {
            logits
                .iter_mut()
                .for_each(|v| *v = c.softcap * (*v / c.softcap).tanh());
        }
        st.pos += 1;
        logits
    }
}
