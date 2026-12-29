//! CPU reference forward pass of Mistral 5 Nano (NemoChonk-Nano-95B-A7B, GGUF arch `nemochonk`).
//!
//! Written for clarity, not speed: one token at a time, f32 everywhere, weights dequantized on the fly. It mirrors
//! llama.cpp's src/models/nemochonk.cpp (b13759) and is the oracle for a future GPU path, as qwen4.rs is for Qwen4.
//!
//! The pieces of this model:
//! - 3 residual streams (hyper-connections without gates): each block reads a fixed weighted sum of the streams,
//!   rms-normed, and writes back `mix · streams + write ⊗ output`, with a learned 3x3 `mix`;
//! - gated DeltaProduct on the recurrent layers: per token 3 Householder updates of a 128x128 state per head
//!   (3 keys and 3 values), the decay on the first update only, the read on the last one;
//! - multi-query attention (16 query heads, 1 KV head of 256, no RoPE, no norms) on 8 layers, with the lightning
//!   indexer: each token attends to its top-k (2048) cells by indexer score; up to k cells this is dense;
//! - MoE layers: 512 experts, top 10 by sigmoid score plus bias, weights normalized and scaled; the experts work in
//!   a latent of 768 (down from the stream, up after an rms norm); a shared expert works on the full width;
//!   activations are relu(16 tanh(x/16))^2; the router and the latent read their own stream sum, taken before
//!   the attention of the same layer;
//! - 4 dense MLP layers (0, 1, 38, 39) and some recurrent layers with no FFN at all.

use crate::gguf::{GgmlType, Gguf, Value};
use crate::model::W;
use crate::qwen4::Files;
use crate::quant;
use anyhow::{Context, Result, bail};

#[cfg(not(target_os = "macos"))]
#[path = "mistral5_gpu.rs"]
pub mod gpu;

#[path = "mistral5_lora.rs"]
pub mod lora;

#[allow(dead_code)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    /// rms norm epsilon, layer norm epsilon (the indexer)
    pub eps: f32,
    pub ln_eps: f32,
    pub hc: usize,
    // attention
    pub n_head: usize,
    pub head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    // DeltaProduct: heads, key size, value size, Householder updates per token, conv width, decay floor
    pub dp_heads: usize,
    pub dp_key: usize,
    pub dp_val: usize,
    pub dp_r: usize,
    pub n_conv: usize,
    pub decay_min: f32,
    // experts
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub latent: usize,
    pub w_scale: f32,
    pub w_norm: bool,
    pub bias_on_logits: bool,
}

/// Activation limit of relu_sqr (hparams.relu_clamp in llama.cpp)
const RELU_CLAMP: f32 = 16.0;

/// The read and write weights of one hyper-connection
struct Hc {
    read: Vec<f32>,
    write: Vec<f32>,
    mix: Vec<f32>, // [i*hc + k]: new stream i takes mix[i][k] of old stream k
    mix_ty: GgmlType,
}

enum Mixer {
    DeltaProduct {
        q: W,
        k: W,
        v: W,
        gate: W,
        out: W,
        conv: Vec<f32>, // [channels][n_conv]
        alpha: W,
        beta: W,
        a: Vec<f32>,
        dt_bias: Vec<f32>,
        norm: Vec<f32>,
    },
    Attention {
        q: W,
        k: W,
        v: W,
        o: W,
        iq_norm: (Vec<f32>, Vec<f32>),
        ik_norm: (Vec<f32>, Vec<f32>),
        iq: W,
        ik: W,
        iproj: W,
    },
}

enum Ffn {
    None,
    Dense {
        up: W,
        down: W,
    },
    Moe {
        moe_read: Vec<f32>,
        pre_norm: Vec<f32>,
        router: W,
        probs_bias: Vec<f32>,
        latent_down: W,
        latent_up: W,
        routed_norm: Vec<f32>,
        up_exps: W,
        down_exps: W,
        up_shexp: W,
        down_shexp: W,
    },
}

struct Layer {
    attn_norm: Vec<f32>,
    hc_attn: Hc,
    mixer: Mixer,
    ffn_norm: Vec<f32>,
    hc_ffn: Option<Hc>,
    ffn: Ffn,
}

pub struct Model {
    pub cfg: Config,
    #[allow(dead_code)]
    files: Vec<&'static Gguf>,
    tok_embd: W,
    layers: Vec<Layer>,
    head_read: Vec<f32>,
    out_norm: Vec<f32>,
    output: W,
    /// the LoRA (mistral5_lora.rs) and whether it is applied
    pub lora: Option<lora::Lora>,
    pub lora_on: bool,
}

enum LState {
    // conv: [n_conv-1][channels]; s: [heads][dp_val][dp_key], s[(h*dv + j)*dk + i] = S[i][j]
    DeltaProduct { conv: Vec<f32>, s: Vec<f32> },
    // k, v: [pos][head_dim]; ik: [pos][idx_dim]
    Attention { k: Vec<f32>, v: Vec<f32>, ik: Vec<f32> },
}

pub struct State {
    layers: Vec<LState>,
    pub pos: usize,
}

fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter().map(|v| v * s).collect()
}

/// ggml_norm (mean 0, variance 1), then times w plus b.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let s = 1.0 / (var + eps).sqrt();
    x.iter().zip(w).zip(b).map(|((v, w), b)| (v - mean) * s * w + b).collect()
}

fn mul(x: &mut [f32], w: &[f32]) {
    x.iter_mut().zip(w).for_each(|(a, b)| *a *= b);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    // as ggml_softplus: log(1 + e^x), linear above 20
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// relu(limit tanh(x/limit))^2 (build_relu_clamp, then ggml_sqr)
fn relu_sqr(x: f32) -> f32 {
    let c = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    c * c
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// INKWELL_QDBG=1: print the first and last three values of a named intermediate, to compare with
/// llama-eval-callback (one token).
fn dbg(name: &str, x: &[f32]) {
    if std::env::var_os("INKWELL_QDBG").is_some() {
        let n = x.len();
        eprintln!("{name:>24} [{:.4} {:.4} {:.4} ... {:.4} {:.4} {:.4}] sum {:.6}", x[0], x[1], x[2], x[n - 3], x[n - 2], x[n - 1], x.iter().sum::<f32>());
    }
}

fn qsim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INKWELL_QSIM").is_some())
}

/// INKWELL_QSIM=1 rounds the activations the way llama.cpp's CPU backend does before a matmul with a weight of type
/// `ty` (q8_0 blocks of 32 for Q8_0 and MXFP4, bf16 for BF16), so the oracle can be compared with llama.cpp without
/// that noise in the way. Off by default.
fn qsim(ty: GgmlType, x: &[f32]) -> Option<Vec<f32>> {
    if !qsim_on() {
        return None;
    }
    let mut y = x.to_vec();
    match ty {
        GgmlType::Q8_0 | GgmlType::MXFP4 => {
            for b in y.chunks_mut(32) {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = quant::f16_to_f32(f32_to_f16(amax / 127.0));
                // below ~1e-36 127/amax overflows and 0 * inf is NaN: such a block is 0 (its scale is 0 in f16 anyway)
                let id = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
                b.iter_mut().for_each(|v| *v = (*v * id).round() * d);
            }
        }
        GgmlType::BF16 => y.iter_mut().for_each(|v| *v = to_bf16(*v)),
        GgmlType::F16 => y.iter_mut().for_each(|v| *v = quant::f16_to_f32(f32_to_f16(*v))),
        _ => return None,
    }
    Some(y)
}

/// round to nearest even, as ggml's fp32 -> bf16
fn to_bf16(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

fn f32_to_f16(v: f32) -> u16 {
    // round to nearest even, normal range only (scales here are well inside it)
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (b & 0x7f_ffff) | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut h = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rest > half || (rest == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mant = b & 0x7f_ffff;
    let mut h = ((exp as u32) << 10) | (mant >> 13);
    let rest = mant & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

trait Mv {
    fn mv(&self, x: &[f32]) -> Vec<f32>;
    fn mvm(&self, mat: usize, x: &[f32], y: &mut [f32]);
}

impl Mv for W {
    fn mv(&self, x: &[f32]) -> Vec<f32> {
        match qsim(self.ty, x) {
            Some(q) => self.matvec(&q),
            None => self.matvec(x),
        }
    }
    fn mvm(&self, mat: usize, x: &[f32], y: &mut [f32]) {
        match qsim(self.ty, x) {
            Some(q) => self.matvec_mat(mat, &q, y),
            None => self.matvec_mat(mat, x, y),
        }
    }
}

fn find(f: &Files, name: &str) -> Option<W> {
    f.parts.iter().find_map(|g| g.tensors.get(name).map(|t| W::from_tensor(g, t)))
}

fn w(f: &Files, name: &str) -> Result<W> {
    find(f, name).with_context(|| format!("missing tensor {name}"))
}

fn v32(f: &Files, name: &str) -> Result<Vec<f32>> {
    Ok(w(f, name)?.to_f32())
}

impl Model {
    pub fn load(f: &Files) -> Result<Self> {
        let g = f.meta();
        let arch = g.kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "nemochonk" {
            bail!("not a nemochonk model: {arch}");
        }
        let key = |k: &str| format!("nemochonk.{k}");
        let u = |k: &str| g.u(&key(k)).map(|v| v as usize);
        let fl = |k: &str| g.f(&key(k)).map(|v| v as f32);
        let arr = |k: &str| -> Result<Vec<u64>> {
            match g.kv.get(&key(k)) {
                Some(Value::Arr(a)) => a.iter().map(|v| v.as_u64().context(k.to_string())).collect(),
                Some(v) => Ok(vec![v.as_u64().context(k.to_string())?]),
                None => bail!("missing nemochonk.{k}"),
            }
        };
        let n_layer = u("block_count")?;
        let per_layer = |k: &str| -> Result<Vec<u64>> {
            let a = arr(k)?;
            Ok(if a.len() == 1 { vec![a[0]; n_layer] } else { a })
        };
        let head_kv = per_layer("attention.head_count_kv")?;
        let ff = per_layer("feed_forward_length")?;
        let ff_exp = per_layer("expert_feed_forward_length")?;
        let tok_embd = w(f, "token_embd.weight")?;
        let bias = g.kv.get(&key("router_bias_space")).and_then(|v| v.as_str()).unwrap_or("");
        if bias != "score" && bias != "logit" {
            bail!("unsupported nemochonk.router_bias_space {bias:?}");
        }
        let gating = u("expert_gating_func")?;
        if gating != 2 {
            bail!("nemochonk: expert gating {gating}, only sigmoid (2) is written here");
        }
        let dp_heads = u("ssm.group_count")?;
        let inner = u("ssm.inner_size")?;
        let cfg = Config {
            n_embd: u("embedding_length")?,
            n_layer,
            n_vocab: tok_embd.rows,
            eps: fl("attention.layer_norm_rms_epsilon")?,
            ln_eps: fl("attention.layer_norm_epsilon")?,
            hc: u("hyper_connection.count")?,
            n_head: u("attention.head_count")?,
            head_dim: u("attention.key_length")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            // INKWELL_NANO_TOPK=N: a smaller budget, to check the selection on a short text (llama.cpp:
            // --override-kv nemochonk.attention.indexer.top_k=int:N)
            idx_topk: match std::env::var("INKWELL_NANO_TOPK").ok().and_then(|v| v.parse().ok()) {
                Some(n) => n,
                None => u("attention.indexer.top_k")?,
            },
            dp_heads,
            dp_key: u("ssm.state_size")?,
            dp_val: inner / dp_heads,
            dp_r: 3,
            n_conv: u("ssm.conv_kernel")?,
            decay_min: fl("ssm.decay_min").unwrap_or(0.0),
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            latent: u("moe_latent_size")?,
            w_scale: fl("expert_weights_scale")?,
            w_norm: matches!(g.kv.get(&key("expert_weights_norm")), Some(Value::Bool(true))),
            bias_on_logits: bias == "logit",
        };
        if cfg.hc != 3 || cfg.dp_val * dp_heads != inner || cfg.dp_val > cfg.dp_key {
            bail!("unsupported nemochonk configuration");
        }
        let hc = |p: &str| -> Result<Hc> {
            let mix = w(f, &format!("{p}_mix.weight"))?;
            Ok(Hc {
                read: v32(f, &format!("{p}_read.weight"))?,
                write: v32(f, &format!("{p}_write.weight"))?,
                mix_ty: mix.ty,
                mix: mix.to_f32(),
            })
        };
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let mixer = if head_kv[i] == 0 {
                Mixer::DeltaProduct {
                    q: w(f, &p("attn_q.weight"))?,
                    k: w(f, &p("attn_k.weight"))?,
                    v: w(f, &p("attn_v.weight"))?,
                    gate: w(f, &p("attn_gate.weight"))?,
                    out: w(f, &p("attn_output.weight"))?,
                    conv: v32(f, &p("ssm_conv1d.weight"))?,
                    alpha: w(f, &p("ssm_alpha.weight"))?,
                    beta: w(f, &p("ssm_beta.weight"))?,
                    a: v32(f, &p("ssm_a.weight"))?,
                    dt_bias: v32(f, &p("ssm_dt.bias"))?,
                    norm: v32(f, &p("ssm_norm.weight"))?,
                }
            } else {
                if head_kv[i] != 1 {
                    bail!("blk.{i}: {} KV heads, the code here is for one", head_kv[i]);
                }
                Mixer::Attention {
                    q: w(f, &p("attn_q.weight"))?,
                    k: w(f, &p("attn_k.weight"))?,
                    v: w(f, &p("attn_v.weight"))?,
                    o: w(f, &p("attn_output.weight"))?,
                    iq_norm: (v32(f, &p("indexer.q_norm.weight"))?, v32(f, &p("indexer.q_norm.bias"))?),
                    ik_norm: (v32(f, &p("indexer.k_norm.weight"))?, v32(f, &p("indexer.k_norm.bias"))?),
                    iq: w(f, &p("indexer.attn_q_b.weight"))?,
                    ik: w(f, &p("indexer.attn_k.weight"))?,
                    iproj: w(f, &p("indexer.proj.weight"))?,
                }
            };
            let ffn = if ff_exp[i] > 0 {
                Ffn::Moe {
                    moe_read: v32(f, &p("hc_moe_read.weight"))?,
                    pre_norm: v32(f, &p("ffn_pre_exp_norm.weight"))?,
                    router: w(f, &p("ffn_gate_inp.weight"))?,
                    probs_bias: v32(f, &p("exp_probs_b.bias"))?,
                    latent_down: w(f, &p("ffn_latent_down.weight"))?,
                    latent_up: w(f, &p("ffn_latent_up.weight"))?,
                    routed_norm: v32(f, &p("ffn_routed_norm.weight"))?,
                    up_exps: w(f, &p("ffn_up_exps.weight"))?,
                    down_exps: w(f, &p("ffn_down_exps.weight"))?,
                    up_shexp: w(f, &p("ffn_up_shexp.weight"))?,
                    down_shexp: w(f, &p("ffn_down_shexp.weight"))?,
                }
            } else if ff[i] > 0 {
                Ffn::Dense { up: w(f, &p("ffn_up.weight"))?, down: w(f, &p("ffn_down.weight"))? }
            } else {
                Ffn::None
            };
            let has_ffn = !matches!(ffn, Ffn::None);
            layers.push(Layer {
                attn_norm: v32(f, &p("attn_norm.weight"))?,
                hc_attn: hc(&p("hc_attn"))?,
                mixer,
                ffn_norm: if has_ffn { v32(f, &p("ffn_norm.weight"))? } else { Vec::new() },
                hc_ffn: if has_ffn { Some(hc(&p("hc_ffn"))?) } else { None },
                ffn,
            });
        }
        Ok(Self {
            files: f.parts.clone(),
            tok_embd,
            layers,
            head_read: v32(f, "hc_head_read.weight")?,
            out_norm: v32(f, "output_norm.weight")?,
            output: w(f, "output.weight")?,
            cfg,
            lora: None,
            lora_on: false,
        })
    }

    /// Load a LoRA (see mistral5_lora.rs) and turn it on.
    pub fn set_lora(&mut self, path: &std::path::Path) -> Result<()> {
        let n_in = self
            .layers
            .iter()
            .map(|l| {
                let o = match &l.mixer {
                    Mixer::DeltaProduct { out, .. } => out.cols,
                    Mixer::Attention { o, .. } => o.cols,
                };
                match &l.ffn {
                    Ffn::Moe { latent_up, down_shexp, .. } => [o, latent_up.cols, down_shexp.cols],
                    _ => [o, 0, 0],
                }
            })
            .collect();
        let l = lora::Lora::load(path, &lora::Shape { n_embd: self.cfg.n_embd, n_in })?;
        eprintln!("LoRA {} (rank {}, id {}): {} blocks", l.path, l.rank, l.id, l.layers.iter().filter(|x| x.o.is_some() || x.lu.is_some() || x.sh.is_some()).count());
        self.lora = Some(l);
        self.lora_on = true;
        Ok(())
    }

    /// The layout check of the LoRA: an edit that projects a subspace out of a weight (W' = W - s B Bt W, as the
    /// OpenUncensored adapters) has lora_A = Bt W up to a factor, so with A in the GGUF's column order the rows of A
    /// and of lora_Bt W (the GGUF weight, dequantized) point the same way. Per target: block, name, the lowest
    /// |cosine| over the r rows, and the ratio |A| / |Bt W| of the first row.
    pub fn lora_layout(&self) -> Vec<(usize, &'static str, f32, f32)> {
        let Some(lo) = self.lora.as_ref() else { return Vec::new() };
        let r = lo.rank;
        let mut out = Vec::new();
        for (il, (l, ll)) in self.layers.iter().zip(&lo.layers).enumerate() {
            let w_o = match &l.mixer {
                Mixer::DeltaProduct { out, .. } => out,
                Mixer::Attention { o, .. } => o,
            };
            let (w_lu, w_sh) = match &l.ffn {
                Ffn::Moe { latent_up, down_shexp, .. } => (Some(latent_up), Some(down_shexp)),
                _ => (None, None),
            };
            for (name, w, p) in [("attn_output", Some(w_o), &ll.o), ("ffn_latent_up", w_lu, &ll.lu), ("ffn_down_shexp", w_sh, &ll.sh)] {
                let (Some(w), Some((a, b))) = (w, p) else { continue };
                let n_in = w.cols;
                let mut btw = vec![0f32; r * n_in];
                let mut row = vec![0f32; n_in];
                for i in 0..w.rows {
                    let o = i * w.row_bytes;
                    quant::dequant(w.ty, &w.data[o..o + w.row_bytes], &mut row);
                    for k in 0..r {
                        let bk = b[i * r + k];
                        btw[k * n_in..(k + 1) * n_in].iter_mut().zip(&row).for_each(|(p, v)| *p += bk * v);
                    }
                }
                let mut worst = f32::INFINITY;
                let mut ratio = 0.0;
                for k in 0..r {
                    let (ak, pk) = (&a[k * n_in..(k + 1) * n_in], &btw[k * n_in..(k + 1) * n_in]);
                    let na = dot(ak, ak).sqrt();
                    let np = dot(pk, pk).sqrt();
                    worst = worst.min((dot(ak, pk) / (na * np).max(1e-30)).abs());
                    if k == 0 {
                        ratio = na / np.max(1e-30);
                    }
                }
                out.push((il, name, worst, ratio));
            }
        }
        out
    }

    /// The adapter of block il, when it is on: (A, B) of the mixer output, the latent up, the shared expert down.
    fn lora_at(&self, il: usize, k: usize, x: &[f32], y: &mut [f32]) {
        if !self.lora_on {
            return;
        }
        let Some(l) = self.lora.as_ref() else { return };
        let ll = &l.layers[il];
        let p = match k {
            0 => &ll.o,
            1 => &ll.lu,
            _ => &ll.sh,
        };
        if let Some((a, b)) = p {
            lora::apply(a, b, l.rank, x, y);
        }
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let channels = c.dp_heads * (c.dp_key + c.dp_r * (c.dp_key + c.dp_val));
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::DeltaProduct { .. } => LState::DeltaProduct {
                    conv: vec![0.0; (c.n_conv - 1) * channels],
                    s: vec![0.0; c.dp_heads * c.dp_val * c.dp_key],
                },
                Mixer::Attention { .. } => LState::Attention { k: Vec::new(), v: Vec::new(), ik: Vec::new() },
            })
            .collect();
        State { layers, pos: 0 }
    }

    /// The input of a block: rms_norm(sum_s read[s] stream_s) * norm.
    fn read(&self, res: &[f32], read: &[f32], norm: &[f32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut x = vec![0f32; d];
        for (s, &wr) in read.iter().enumerate() {
            x.iter_mut().zip(&res[s * d..(s + 1) * d]).for_each(|(a, r)| *a += wr * r);
        }
        let mut x = rms_norm(&x, self.cfg.eps);
        mul(&mut x, norm);
        x
    }

    /// The streams after a block: new_i = sum_k mix[i][k] old_k + write[i] * out.
    fn write(&self, res: &mut [f32], m: &Hc, out: &[f32]) {
        let (d, hc) = (self.cfg.n_embd, self.cfg.hc);
        // llama.cpp's CPU matmul with a BF16 mix rounds the streams to bf16 first
        let old = match qsim(m.mix_ty, res) {
            Some(q) => q,
            None => res.to_vec(),
        };
        for i in 0..hc {
            for e in 0..d {
                let mut acc = 0f32;
                for k in 0..hc {
                    acc += m.mix[i * hc + k] * old[k * d + e];
                }
                res[i * d + e] = acc + m.write[i] * out[e];
            }
        }
    }

    fn delta_product(&self, l: &Mixer, ls: &mut LState, x: &[f32], il: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (Mixer::DeltaProduct { q, k, v, gate, out, conv, alpha, beta, a, dt_bias, norm }, LState::DeltaProduct { conv: hist, s }) = (l, ls)
        else {
            unreachable!()
        };
        let (h, dk, dv, r) = (c.dp_heads, c.dp_key, c.dp_val, c.dp_r);
        // [q | k_0 k_1 k_2 | v_0 v_1 v_2], each k_j and v_j over all heads
        let mut qkv = q.mv(x);
        qkv.extend(k.mv(x));
        qkv.extend(v.mv(x));
        let channels = qkv.len();
        debug_assert_eq!(channels, h * (dk + r * (dk + dv)));
        let kc = c.n_conv;
        let mut mixed = vec![0f32; channels];
        for ch in 0..channels {
            let mut acc = conv[ch * kc + kc - 1] * qkv[ch];
            for kk in 0..kc - 1 {
                acc += conv[ch * kc + kk] * hist[kk * channels + ch];
            }
            mixed[ch] = silu(acc);
        }
        hist.drain(..channels);
        hist.extend_from_slice(&qkv);
        dbg(&format!("dp_conv-{il}"), &mixed);
        // l2 norm as build_gdn_l2_norm(x, 1e-6): rms_norm(x, eps/n) / sqrt(n)
        let l2 = |x: &mut [f32]| {
            let n = x.len() as f32;
            let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n;
            let sc = 1.0 / (ss + 1e-6 / n).sqrt() / n.sqrt();
            x.iter_mut().for_each(|v| *v *= sc);
        };
        let (qs, rest) = mixed.split_at_mut(h * dk);
        let (ks, vs) = rest.split_at_mut(r * h * dk);
        qs.chunks_mut(dk).for_each(l2);
        ks.chunks_mut(dk).for_each(l2);
        let b: Vec<f32> = beta.mv(x).into_iter().map(sigmoid).collect(); // [step][head]
        let al = alpha.mv(x);
        let scale = 1.0 / (dk as f32).sqrt();
        let mut o = vec![0f32; h * dv];
        for hd in 0..h {
            let mut g = softplus(al[hd] + dt_bias[hd]) * a[hd];
            if c.decay_min < 0.0 {
                g = g.clamp(c.decay_min, 0.0);
            }
            let sm = &mut s[hd * dv * dk..(hd + 1) * dv * dk];
            for step in 0..r {
                if step == 0 {
                    let decay = g.exp();
                    sm.iter_mut().for_each(|e| *e *= decay);
                }
                let kh = &ks[(step * h + hd) * dk..(step * h + hd + 1) * dk];
                let vh = &vs[(step * h + hd) * dv..(step * h + hd + 1) * dv];
                let bt = b[step * h + hd];
                // rows j: the value components (the padding rows of llama.cpp's square state stay 0)
                for j in 0..dv {
                    let row = &mut sm[j * dk..(j + 1) * dk];
                    let delta = (vh[j] - dot(row, kh)) * bt;
                    row.iter_mut().zip(kh).for_each(|(e, kv)| *e += kv * delta);
                }
            }
            let qh = &qs[hd * dk..(hd + 1) * dk];
            for j in 0..dv {
                o[hd * dv + j] = dot(&sm[j * dk..(j + 1) * dk], qh) * scale;
            }
        }
        dbg(&format!("dp_out-{il}"), &o);
        // times silu(gate), then rms norm per head and the norm weight
        let gt = gate.mv(x);
        o.iter_mut().zip(&gt).for_each(|(v, g)| *v *= silu(*g));
        let mut y: Vec<f32> = o.chunks(dv).flat_map(|v| rms_norm(v, c.eps)).collect();
        mul(&mut y, norm);
        let mut r = out.mv(&y);
        self.lora_at(il, 0, &y, &mut r);
        r
    }

    fn attention(&self, l: &Mixer, ls: &mut LState, x: &[f32], pos: usize, il: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (Mixer::Attention { q, k, v, o, iq_norm, ik_norm, iq, ik, iproj }, LState::Attention { k: kc, v: vc, ik: ikc }) = (l, ls) else {
            unreachable!()
        };
        let hd = c.head_dim;
        let mut qs = q.mv(x);
        let mut kk = k.mv(x);
        let mut vv = v.mv(x);
        // llama.cpp keeps the KV cache in f16 and its CPU flash attention reads Q as f16
        if let Some(r) = qsim(GgmlType::F16, &kk) {
            kk = r;
            vv = qsim(GgmlType::F16, &vv).unwrap();
            qs = qsim(GgmlType::F16, &qs).unwrap();
        }
        // INKWELL_N5_REF_KV=q8|q4: the KV quantization of the GPU engine (kernels_mistral5.cu N5KV), to check it
        if let Some(bits) = ref_kv_bits() {
            crate::qwen4::kv_sim(&mut kk, bits);
            crate::qwen4::kv_sim(&mut vv, bits);
        }
        kc.extend_from_slice(&kk);
        vc.extend_from_slice(&vv);
        // the indexer key of this token (kept in the KV cache's type)
        let ikey = layer_norm(&ik.mv(x), &ik_norm.0, &ik_norm.1, c.ln_eps);
        ikc.extend_from_slice(&qsim(GgmlType::F16, &ikey).unwrap_or(ikey));
        let n = pos + 1;
        let cells: Vec<usize> = if n <= c.idx_topk || std::env::var_os("INKWELL_NANO_DENSE").is_some() {
            (0..n).collect()
        } else {
            let (id, ih) = (c.idx_dim, c.idx_heads);
            let qv = iq.mv(&layer_norm(x, &iq_norm.0, &iq_norm.1, c.ln_eps));
            let wsc = 1.0 / ((id * ih) as f32).sqrt();
            let wts: Vec<f32> = iproj.mv(x).into_iter().map(|v| v * wsc).collect();
            let score: Vec<f32> = (0..n)
                .map(|t| {
                    let kt = &ikc[t * id..(t + 1) * id];
                    (0..ih).map(|h| dot(&qv[h * id..(h + 1) * id], kt).max(0.0) * wts[h]).sum()
                })
                .collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
            let mut picked = order[..c.idx_topk].to_vec();
            picked.sort_unstable();
            picked
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; c.n_head * hd];
        for h in 0..c.n_head {
            let qh = &qs[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = cells.iter().map(|&t| dot(qh, &kc[t * hd..(t + 1) * hd]) * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (j, &t) in cells.iter().enumerate() {
                let wt = e[j] / z;
                oh.iter_mut().zip(&vc[t * hd..(t + 1) * hd]).for_each(|(a, b)| *a += wt * b);
            }
        }
        dbg(&format!("attn_heads-{il}"), &out);
        let mut r = o.mv(&out);
        self.lora_at(il, 0, &out, &mut r);
        r
    }

    fn moe(&self, l: &Ffn, x: &[f32], routed: &[f32], il: usize) -> Vec<f32> {
        let c = &self.cfg;
        let Ffn::Moe { router, probs_bias, latent_down, latent_up, routed_norm, up_exps, down_exps, up_shexp, down_shexp, .. } = l else {
            unreachable!()
        };
        let logits = router.mv(routed);
        let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        let sel: Vec<f32> = (0..c.n_expert).map(|e| if c.bias_on_logits { logits[e] } else { probs[e] } + probs_bias[e]).collect();
        let mut idx: Vec<usize> = (0..c.n_expert).collect();
        idx.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap().then(a.cmp(&b)));
        let top = &idx[..c.n_expert_used];
        let mut wts: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
        if c.w_norm {
            let sum = wts.iter().sum::<f32>().max(6.103515625e-5);
            wts.iter_mut().for_each(|v| *v /= sum);
        }
        if c.w_scale != 0.0 && c.w_scale != 1.0 {
            wts.iter_mut().for_each(|v| *v *= c.w_scale);
        }
        if std::env::var_os("INKWELL_QDBG").is_some() {
            eprintln!("moe-{il} top {top:?} w {wts:?}");
        }
        let lat = latent_down.mv(routed);
        let ff = up_exps.rows;
        let mut acc = vec![0f32; c.latent];
        let mut ubuf = vec![0f32; ff];
        let mut dbuf = vec![0f32; c.latent];
        for (&ex, &wt) in top.iter().zip(&wts) {
            up_exps.mvm(ex, &lat, &mut ubuf);
            let hbuf: Vec<f32> = ubuf.iter().map(|&u| relu_sqr(u)).collect();
            down_exps.mvm(ex, &hbuf, &mut dbuf);
            acc.iter_mut().zip(&dbuf).for_each(|(a, d)| *a += wt * d);
        }
        dbg(&format!("ffn_moe_out-{il}"), &acc);
        let mut lat = rms_norm(&acc, c.eps);
        mul(&mut lat, routed_norm);
        let mut up = latent_up.mv(&lat);
        self.lora_at(il, 1, &lat, &mut up);
        let hs: Vec<f32> = up_shexp.mv(x).into_iter().map(relu_sqr).collect();
        let mut sh = down_shexp.mv(&hs);
        self.lora_at(il, 2, &hs, &mut sh);
        dbg(&format!("ffn_shexp-{il}"), &sh);
        sh.iter().zip(&up).map(|(a, b)| a + b).collect()
    }

    /// One token in, the logits of the next one out.
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.n_embd;
        if token as usize >= c.n_vocab {
            bail!("token {token} out of the vocabulary ({})", c.n_vocab);
        }
        let mut emb = vec![0f32; d];
        let t = &self.tok_embd;
        let o = token as usize * t.row_bytes;
        quant::dequant(t.ty, &t.data[o..o + t.row_bytes], &mut emb);
        let mut res: Vec<f32> = (0..c.hc).flat_map(|_| emb.iter().copied()).collect();
        let pos = st.pos;
        for (i, l) in self.layers.iter().enumerate() {
            let x = self.read(&res, &l.hc_attn.read, &l.attn_norm);
            dbg(&format!("attn_norm-{i}"), &x);
            // the experts' input is read from the streams as they are before this layer's attention
            let routed = match &l.ffn {
                Ffn::Moe { moe_read, pre_norm, .. } => Some(self.read(&res, moe_read, pre_norm)),
                _ => None,
            };
            let y = match l.mixer {
                Mixer::DeltaProduct { .. } => self.delta_product(&l.mixer, &mut st.layers[i], &x, i),
                Mixer::Attention { .. } => self.attention(&l.mixer, &mut st.layers[i], &x, pos, i),
            };
            dbg(&format!("mixer_out-{i}"), &y);
            self.write(&mut res, &l.hc_attn, &y);
            if let Some(hc) = &l.hc_ffn {
                let x = self.read(&res, &hc.read, &l.ffn_norm);
                dbg(&format!("ffn_inp-{i}"), &x);
                let y = match &l.ffn {
                    Ffn::Moe { .. } => self.moe(&l.ffn, &x, routed.as_deref().unwrap(), i),
                    Ffn::Dense { up, down } => {
                        let h: Vec<f32> = up.mv(&x).into_iter().map(relu_sqr).collect();
                        down.mv(&h)
                    }
                    Ffn::None => unreachable!(),
                };
                dbg(&format!("ffn_out-{i}"), &y);
                self.write(&mut res, hc, &y);
            }
            for s in 0..c.hc {
                dbg(&format!("l_out-{i}_s{s}"), &res[s * d..(s + 1) * d]);
            }
        }
        let x = self.read(&res, &self.head_read, &self.out_norm);
        dbg("result_norm", &x);
        st.pos += 1;
        Ok(self.output.mv(&x))
    }
}

fn ref_kv_bits() -> Option<u32> {
    static B: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *B.get_or_init(|| match std::env::var("INKWELL_N5_REF_KV").as_deref() {
        Ok("q8") => Some(8),
        Ok("q4") => Some(4),
        _ => None,
    })
}
