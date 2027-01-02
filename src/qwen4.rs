//! CPU reference forward pass of Qwen4-35B-A3B (GGUF arch `qwen4exp`).
//!
//! Written for clarity, not speed: one token at a time, f32 everywhere, weights dequantized on the fly. It mirrors
//! llama.cpp's src/models/qwen4exp.cpp and is the oracle for a future GPU path, as model.rs is for Inkling.
//!
//! The pieces Inkling does not have:
//! - hyper-connections: the residual is `hc` parallel streams; each block reads a gated mean of them and writes
//!   its output back into every stream with its own weight (build_hc_mix / build_hc_combine);
//! - gated delta net (linear attention with a fixed 128x128 state per value head) on 3 layers out of 4;
//! - QSA on the full-attention layers: the indexer picks 2048 cells in blocks of 4 plus the tail. Up to that many
//!   tokens every cell is picked, so this reference computes dense causal attention and refuses longer contexts;
//! - the PLE n-gram hash table on one layer (16 rows of 128 per token from a 160M-row table, read from disk);
//! - partial interleaved M-RoPE (64 of 256 dims; for text every section has the same position, so it is NEOX).

use crate::gguf::{GgmlType, Gguf, Value};
use crate::model::W;
use crate::quant;
use anyhow::{Context, Result, bail};
use std::path::Path;

#[cfg(not(target_os = "macos"))]
#[path = "qwen4_gpu.rs"]
pub mod gpu;
#[cfg(target_os = "macos")]
#[path = "metal/qwen4.rs"]
pub mod gpu;
#[path = "qwen4_lora.rs"]
pub mod lora;

/// The weights of one model split over several GGUF files (`-00001-of-0000N.gguf`).
pub struct Files {
    pub parts: Vec<&'static Gguf>,
}

impl Files {
    /// Opens the first part and every sibling it names in `split.count`.
    pub fn open(first: &Path) -> Result<Self> {
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(first)?));
        let n = g.kv.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let mut parts = vec![g];
        if n > 1 {
            let name = first.file_name().and_then(|s| s.to_str()).context("file name")?;
            let tag = format!("-00001-of-{n:05}.gguf");
            let stem = name.strip_suffix(&tag).with_context(|| format!("{name}: a split model must end in {tag}"))?;
            for i in 2..=n {
                let p = first.with_file_name(format!("{stem}-{i:05}-of-{n:05}.gguf"));
                parts.push(Box::leak(Box::new(Gguf::open(&p)?)));
            }
        }
        Ok(Self { parts })
    }

    pub fn meta(&self) -> &'static Gguf {
        self.parts[0]
    }

    /// Bytes of every part.
    pub fn bytes(&self) -> usize {
        self.parts.iter().map(|g| g.mmap.len()).sum()
    }

    fn find(&self, name: &str) -> Option<W> {
        self.parts.iter().find_map(|g| g.tensors.get(name).map(|t| W::from_tensor(g, t)))
    }

    fn w(&self, name: &str) -> Result<W> {
        self.find(name).with_context(|| format!("missing tensor {name}"))
    }

    fn v32(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.w(name)?.to_f32())
    }
}

pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub hc: usize,
    // full attention
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    /// QSA: tokens kept by the top blocks (indexer top_k), block size, indexer heads and head size
    pub qsa_budget: usize,
    pub qsa_block: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    // gated delta net
    pub k_heads: usize,
    pub v_heads: usize,
    pub d_state: usize,
    pub n_conv: usize,
    // experts
    pub n_expert: usize,
    pub n_expert_used: usize,
    // PLE
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_head_dim: usize,
    pub ple_kernel: usize,
    pub ple_eos: u32,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

struct Hc {
    norm: Vec<f32>,
    down_inject: W,
    up: W,
}

struct Ple {
    key: W,
    value: W,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [hc*n_embd][kernel]
}

enum Mixer {
    Linear {
        qkv_gate: W,
        beta_alpha: W,
        a: Vec<f32>,
        dt_bias: Vec<f32>,
        conv: Vec<f32>, // [channels][n_conv]
        norm: Vec<f32>,
        out: W,
    },
    Full {
        q: W, // [q | gate] per head
        k: W,
        v: W,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        o: W,
        // the QSA indexer: one pooled key per block of qsa_block tokens, scored by idx_heads query heads
        iq: W,
        ik: W,
        iq_norm: Vec<f32>,
        ik_norm: Vec<f32>,
    },
}

struct Layer {
    hc_attn: Hc,
    hc_ffn: Hc,
    ple: Option<Ple>,
    mixer: Mixer,
    router: W,
    gate_exps: W,
    up_exps: W,
    down_exps: W,
    shexp_gate_inp: Vec<f32>,
    gate_shexp: W,
    up_shexp: W,
    down_shexp: W,
}

pub struct Model {
    pub cfg: Config,
    /// the GGUF parts the weights are slices of (the GPU paths map them)
    #[allow(dead_code)]
    files: Vec<&'static Gguf>,
    tok_embd: W,
    ple_table: Option<W>,
    layers: Vec<Layer>,
    head_norm: Vec<f32>,
    head_down: W,
    head_up: W,
    output: W,
    /// the adapter (INKWELL_Q4_LORA) and whether it acts
    pub lora: Option<lora::Lora>,
    pub lora_on: bool,
}

/// Per-layer recurrent state.
enum LState {
    Linear { conv: Vec<f32>, s: Vec<f32> }, // conv: [n_conv-1][channels]; s: [v_heads][d][d], s[j*d+i] = S[i][j]
    // k, v: [pos][n_head_kv*head_dim]; kraw: [pos][idx_dim] raw indexer keys; pooled: [block][idx_dim]
    Full { k: Vec<f32>, v: Vec<f32>, kraw: Vec<f32>, pooled: Vec<f32> },     // [pos][n_head_kv*head_dim]
}

pub struct State {
    layers: Vec<LState>,
    ple_hist: Vec<Vec<f32>>, // the last (kernel-1)*ngram normalized PLE inputs, oldest first
    toks: Vec<u32>,
    pub pos: usize,
}

fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter().map(|v| v * s).collect()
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

/// INKWELL_QDBG=1: print the first and last three values of a named intermediate, to compare with
/// llama-eval-callback (last token of the prompt).
fn dbg(name: &str, x: &[f32]) {
    if std::env::var_os("INKWELL_QDBG").is_some() {
        let n = x.len();
        eprintln!("{name:>24} [{:.4} {:.4} {:.4} ... {:.4} {:.4} {:.4}] sum {:.6}", x[0], x[1], x[2], x[n - 3], x[n - 2], x[n - 1], x.iter().sum::<f32>());
    }
}

/// INKWELL_QSIM=1 rounds the activations the way llama.cpp's CPU backend does before a quantized
/// matmul (q8_0 blocks of 32 for Q8_0/IQ4_NL weights, q8_K blocks of 256 for K-quants and IQ4_XS),
/// so the oracle can be compared with llama.cpp without that noise in the way. Off by default.
fn ref_kv_bits() -> Option<u32> {
    static B: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *B.get_or_init(|| match std::env::var("INKWELL_Q4_REF_KV").as_deref() {
        Ok("q8") => Some(8),
        Ok("q4") => Some(4),
        _ => None,
    })
}

/// Round a K or V row as the GPU's quantized KV stores it: groups of 32, scale amax/127 (8 bits) or amax/7 (4 bits,
/// -7..7), kept in f16.
pub(crate) fn kv_sim(x: &mut [f32], bits: u32) {
    let qmax = if bits == 8 { 127.0 } else { 7.0 };
    for b in x.chunks_mut(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let sc = amax / qmax;
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        let d = quant::f16_to_f32(f32_to_f16(sc));
        b.iter_mut().for_each(|v| *v = (*v * inv).round_ties_even().clamp(-qmax, qmax) * d);
    }
}

fn qsim(ty: GgmlType, x: &[f32]) -> Option<Vec<f32>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("INKWELL_QSIM").is_some()) {
        return None;
    }
    let mut y = x.to_vec();
    match ty {
        GgmlType::Q8_0 | GgmlType::IQ4_NL => {
            for b in y.chunks_mut(32) {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = quant::f16_to_f32(f32_to_f16(amax / 127.0));
                let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                b.iter_mut().for_each(|v| *v = (*v * id).round() * d);
            }
        }
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => {
            for b in y.chunks_mut(256) {
                let mut max = 0f32;
                for &v in b.iter() {
                    if v.abs() > max.abs() {
                        max = v;
                    }
                }
                if max == 0.0 {
                    b.iter_mut().for_each(|v| *v = 0.0);
                    continue;
                }
                let iscale = -127.0 / max;
                let d = 1.0 / iscale;
                b.iter_mut().for_each(|v| *v = ((*v * iscale).round().min(127.0)) * d);
            }
        }
        GgmlType::BF16 => y.iter_mut().for_each(|v| {
            // round to nearest even, as ggml's fp32 -> bf16
            let b = v.to_bits();
            *v = f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16);
        }),
        GgmlType::F16 => y.iter_mut().for_each(|v| *v = quant::f16_to_f32(f32_to_f16(*v))),
        _ => return None,
    }
    Some(y)
}

fn f32_to_f16(v: f32) -> u16 {
    // round to nearest even, normal range only (scales here are well inside it)
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        // subnormal half: value = m * 2^-24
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

/// INKWELL_Q4_ROUTER_AT=P (diagnostic): at position P print, for each layer, the router's top experts (the used ones
/// plus one) with their logits, and the gap between the last used and the first unused logit. The GPU engine calls
/// it too (with INKWELL_NO_GRAPH=1), so that the two lines can be compared layer by layer.
pub(crate) fn router_at(who: &str, il: usize, pos: usize, logits: &[f32], k: usize) {
    static AT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let at = *AT.get_or_init(|| std::env::var("INKWELL_Q4_ROUTER_AT").ok().and_then(|s| s.parse().ok()));
    if at != Some(pos) {
        return;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    let top: Vec<String> = idx[..k + 1].iter().map(|&i| format!("{i}:{:.6}", logits[i])).collect();
    eprintln!("router {who} pos {pos} layer {il} gap {:.6} top {}", logits[idx[k - 1]] - logits[idx[k]], top.join(" "));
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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// rms norm over each block of `n`, then times w (same length as x).
fn grouped_norm(x: &[f32], n: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut y: Vec<f32> = x.chunks_exact(n).flat_map(|c| rms_norm(c, eps)).collect();
    mul(&mut y, w);
    y
}

/// L2 normalization as build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n).
fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n;
    let s = 1.0 / (ss + eps / n).sqrt() / n.sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

impl Model {
    pub fn load(f: &Files) -> Result<Self> {
        let g = f.meta();
        let arch = g.kv.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "qwen4exp" {
            bail!("not a qwen4exp model: {arch}");
        }
        let u = |k: &str| g.u(&format!("qwen4exp.{k}")).map(|v| v as usize);
        let arr = |k: &str| -> Result<Vec<u64>> {
            match g.kv.get(&format!("qwen4exp.{k}")) {
                Some(Value::Arr(a)) => a.iter().map(|v| v.as_u64().context(k.to_string())).collect(),
                _ => bail!("missing qwen4exp.{k}"),
            }
        };
        let bools = |k: &str| -> Result<Vec<bool>> {
            match g.kv.get(&format!("qwen4exp.{k}")) {
                Some(Value::Arr(a)) => Ok(a.iter().map(|v| matches!(v, Value::Bool(true))).collect()),
                _ => bail!("missing qwen4exp.{k}"),
            }
        };
        let n_layer = u("block_count")? - u("nextn_predict_layers").unwrap_or(0);
        let recurrent = bools("attention.recurrent_layers")?;
        let ple_layers = arr("ple.layers")?;
        let tok_embd = f.w("token_embd.weight")?;
        let n_kv_heads = match g.kv.get("qwen4exp.attention.head_count_kv") {
            Some(Value::Arr(a)) => a[0].as_u64().context("head_count_kv")? as usize,
            Some(v) => v.as_u64().context("head_count_kv")? as usize,
            None => bail!("missing head_count_kv"),
        };
        let cfg = Config {
            n_embd: u("embedding_length")?,
            n_layer,
            n_vocab: tok_embd.rows,
            eps: g.f("qwen4exp.attention.layer_norm_rms_epsilon")? as f32,
            hc: u("hyper_connection.count")?,
            n_head: u("attention.head_count")?,
            n_head_kv: n_kv_heads,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: g.f("qwen4exp.rope.freq_base")? as f32,
            // INKWELL_QSA_TOPK=N: a smaller budget, to check the selection on a short text (CPU and GPU alike)
            qsa_budget: match std::env::var("INKWELL_QSA_TOPK").ok().and_then(|v| v.parse().ok()) {
                Some(n) => n,
                None => u("attention.indexer.top_k")?,
            },
            qsa_block: {
                // one block size for every QSA layer (0 marks the linear layers)
                let r: Vec<u64> = arr("attention.compress_ratios")?.into_iter().filter(|&v| v > 0).collect();
                match r.first() {
                    Some(&b) if r.iter().all(|&v| v == b) => b as usize,
                    _ => bail!("qwen4exp.attention.compress_ratios: expected one block size, got {r:?}"),
                }
            },
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            k_heads: u("ssm.group_count")?,
            v_heads: u("ssm.time_step_rank")?,
            d_state: u("ssm.state_size")?,
            n_conv: u("ssm.conv_kernel")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            ple_ngram: u("ple.ngram_size")?,
            ple_per_gram: u("ple.heads_per_ngram")?,
            ple_head_dim: u("embedding_length_per_layer_input")?,
            ple_kernel: u("ple.conv_kernel")?,
            ple_eos: u("ple.eos_token_id")? as u32,
            ple_mult: arr("ple.layer_multipliers")?,
            ple_offsets: arr("ple.head_offsets")?,
            ple_vocab: arr("ple.head_vocab_sizes")?,
        };
        let hc = |p: &str| -> Result<Hc> {
            Ok(Hc {
                norm: f.v32(&format!("{p}_norm.weight"))?,
                down_inject: f.w(&format!("{p}_down_inject.weight")).or_else(|_| f.w(&format!("{p}_down.weight")))?,
                up: f.w(&format!("{p}_up.weight"))?,
            })
        };
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let ple = if ple_layers.contains(&(i as u64)) {
                Some(Ple {
                    key: f.w(&p("ple_key.weight"))?,
                    value: f.w(&p("ple_value.weight"))?,
                    norm_key: f.v32(&p("ple_norm_key.weight"))?,
                    norm_query: f.v32(&p("ple_norm_query.weight"))?,
                    norm_conv: f.v32(&p("ple_norm_conv.weight"))?,
                    conv: f.v32(&p("ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let mixer = if recurrent[i] {
                Mixer::Linear {
                    qkv_gate: f.w(&p("attn_qkv_gate.weight"))?,
                    beta_alpha: f.w(&p("ssm_beta_alpha.weight"))?,
                    a: f.v32(&p("ssm_a"))?,
                    dt_bias: f.v32(&p("ssm_dt.bias"))?,
                    conv: f.v32(&p("ssm_conv1d.weight"))?,
                    norm: f.v32(&p("ssm_norm.weight"))?,
                    out: f.w(&p("ssm_out.weight"))?,
                }
            } else {
                Mixer::Full {
                    q: f.w(&p("attn_q.weight"))?,
                    k: f.w(&p("attn_k.weight"))?,
                    v: f.w(&p("attn_v.weight"))?,
                    q_norm: f.v32(&p("attn_q_norm.weight"))?,
                    k_norm: f.v32(&p("attn_k_norm.weight"))?,
                    o: f.w(&p("attn_output.weight"))?,
                    iq: f.w(&p("indexer.q_proj.weight"))?,
                    ik: f.w(&p("indexer.k_proj.weight"))?,
                    iq_norm: f.v32(&p("indexer.q_norm.weight"))?,
                    ik_norm: f.v32(&p("indexer.k_norm.weight"))?,
                }
            };
            layers.push(Layer {
                hc_attn: hc(&p("hc_attn"))?,
                hc_ffn: hc(&p("hc_ffn"))?,
                ple,
                mixer,
                router: f.w(&p("ffn_gate_inp.weight"))?,
                gate_exps: f.w(&p("ffn_gate_exps.weight"))?,
                up_exps: f.w(&p("ffn_up_exps.weight"))?,
                down_exps: f.w(&p("ffn_down_exps.weight"))?,
                shexp_gate_inp: f.v32(&p("ffn_gate_inp_shexp.weight"))?,
                gate_shexp: f.w(&p("ffn_gate_shexp.weight"))?,
                up_shexp: f.w(&p("ffn_up_shexp.weight"))?,
                down_shexp: f.w(&p("ffn_down_shexp.weight"))?,
            });
        }
        Ok(Self {
            files: f.parts.clone(),
            ple_table: f.find("per_layer_token_embd.weight"),
            layers,
            head_norm: f.v32("output_hc_norm.weight")?,
            head_down: f.w("output_hc_down.weight")?,
            head_up: f.w("output_hc_up.weight")?,
            output: f.w("output.weight")?,
            tok_embd,
            cfg,
            lora: None,
            lora_on: false,
        })
    }

    /// Load a LoRA (see qwen4_lora.rs) and turn it on.
    pub fn set_lora(&mut self, path: &Path) -> Result<()> {
        let c = &self.cfg;
        let sh = lora::Shape {
            n_embd: c.n_embd,
            n_expert: c.n_expert,
            ff: self.layers[0].gate_exps.rows,
            mix_in: c.v_heads * c.d_state,
            k_heads: c.k_heads,
            v_per_k: c.v_heads / c.k_heads,
            head_v: c.d_state,
        };
        if c.n_head * c.head_dim != sh.mix_in {
            bail!("LoRA: attention output input {} differs from the linear one {}", c.n_head * c.head_dim, sh.mix_in);
        }
        let recurrent: Vec<bool> = self.layers.iter().map(|l| matches!(l.mixer, Mixer::Linear { .. })).collect();
        let l = lora::Lora::load(path, &sh, &recurrent)?;
        eprintln!("LoRA {}: rank {}, layers {}, id {}", l.path, l.rank, l.layers.keys().map(|k| k.to_string()).collect::<Vec<_>>().join(","), l.id);
        self.lora = Some(l);
        self.lora_on = true;
        Ok(())
    }

    fn lora_layer(&self, il: usize) -> Option<(&lora::LayerLora, usize)> {
        if !self.lora_on {
            return None;
        }
        let l = self.lora.as_ref()?;
        l.layers.get(&il).map(|x| (x, l.rank))
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let channels = 2 * c.k_heads * c.d_state + c.v_heads * c.d_state;
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Linear { .. } => LState::Linear {
                    conv: vec![0.0; (c.n_conv - 1) * channels],
                    s: vec![0.0; c.v_heads * c.d_state * c.d_state],
                },
                Mixer::Full { .. } => LState::Full { k: Vec::new(), v: Vec::new(), kraw: Vec::new(), pooled: Vec::new() },
            })
            .collect();
        let hist = (c.ple_kernel - 1) * c.ple_ngram;
        State { layers, ple_hist: vec![vec![0.0; c.hc * c.n_embd]; hist], toks: Vec::new(), pos: 0 }
    }

    /// hc_mix: the gated mean of the streams that feeds a block, and the per-stream weights of its output.
    fn hc_mix(&self, res: &[f32], m: &Hc, inject: bool) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let xn = grouped_norm(res, d, &m.norm, c.eps);
        let mut lo = m.down_inject.mv(&xn);
        lo.iter_mut().for_each(|v| *v /= hc as f32);
        let n_lo = if inject { lo.len() - hc } else { lo.len() };
        let w = lo[n_lo..].to_vec();
        let lo: Vec<f32> = lo[..n_lo].iter().map(|&v| silu(v)).collect();
        let gate = m.up.mv(&lo);
        dbg("hcmix_xn", &xn);
        dbg("hcmix_gate", &gate);
        dbg("hcmix_lo", &lo);
        let mut mixed = vec![0f32; d];
        for s in 0..hc {
            for i in 0..d {
                mixed[i] += xn[s * d + i] * sigmoid(gate[s * d + i]);
            }
        }
        mixed.iter_mut().for_each(|v| *v /= hc as f32);
        (mixed, w)
    }

    fn hc_combine(&self, res: &mut [f32], out: &[f32], inject: &[f32]) {
        let d = self.cfg.n_embd;
        for (s, &w) in inject.iter().enumerate() {
            let w = 2.0 * sigmoid(w);
            res[s * d..(s + 1) * d].iter_mut().zip(out).for_each(|(r, o)| *r += o * w);
        }
    }

    /// NEOX rotation of the first n_rot dims of a head (pairs i, i + n_rot/2).
    fn rope(&self, x: &mut [f32], pos: usize) {
        let c = &self.cfg;
        let half = c.n_rot / 2;
        for i in 0..half {
            let theta = pos as f32 * c.rope_base.powf(-2.0 * i as f32 / c.n_rot as f32);
            let (s, co) = theta.sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * co - b * s;
            x[i + half] = a * s + b * co;
        }
    }

    /// The PLE input of `token` after the tokens `prev`: for each n-gram size and hash head, one row of the n-gram
    /// table (ple_per_gram * (ple_ngram - 1) rows of ple_head_dim, concatenated).
    fn ple_emb(&self, prev: &[u32], token: u32) -> Vec<f32> {
        let c = &self.cfg;
        let table = self.ple_table.as_ref().expect("PLE layer without per_layer_token_embd");
        // the n-gram context: the token, then its predecessors; an EOS or a missing token cuts the rest
        let mut ctx = vec![token as u64];
        let mut cut = false;
        for s in 1..c.ple_ngram {
            let t = if cut { None } else { prev.len().checked_sub(s).map(|i| prev[i]) };
            cut = cut || t.is_none() || t == Some(c.ple_eos);
            ctx.push(if cut { c.ple_eos as u64 } else { t.unwrap() as u64 });
        }
        let n_heads = c.ple_per_gram * (c.ple_ngram - 1);
        let mut emb = vec![0f32; n_heads * c.ple_head_dim];
        for n in 2..=c.ple_ngram {
            let mut mixed = ctx[0].wrapping_mul(c.ple_mult[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(c.ple_mult[j]);
            }
            for g in 0..c.ple_per_gram {
                let h = (n - 2) * c.ple_per_gram + g;
                let row = (mixed % c.ple_vocab[h] + c.ple_offsets[h]) as usize;
                let o = row * table.row_bytes;
                quant::dequant(table.ty, &table.data[o..o + table.row_bytes], &mut emb[h * c.ple_head_dim..(h + 1) * c.ple_head_dim]);
            }
        }
        emb
    }

    fn ple(&self, st: &mut State, p: &Ple, res: &mut [f32], token: u32) {
        let c = &self.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        let emb = self.ple_emb(&st.toks, token);
        dbg("ple_embd-0", &emb);
        let key = grouped_norm(&p.key.mv(&emb), d, &p.norm_key, c.eps);
        let value = p.value.mv(&emb);
        let query = grouped_norm(res, d, &p.norm_query, c.eps);
        let mut gated = vec![0f32; hc * d];
        for s in 0..hc {
            let sc = dot(&key[s * d..(s + 1) * d], &query[s * d..(s + 1) * d]) / (d as f32).sqrt();
            let g = sigmoid(sc.signum() * sc.abs().max(1e-6).sqrt());
            dbg(&format!("ple_gate_s{s}"), &[g, sc, 0.0]);
            for i in 0..d {
                gated[s * d + i] = value[i] * g;
            }
        }
        for s in 0..hc { dbg(&format!("ple_gated_s{s}"), &gated[s * d..(s + 1) * d]); }
        let normalized = grouped_norm(&gated, d, &p.norm_conv, c.eps);
        // depthwise causal conv dilated by the n-gram size: out[c] = sum_k w[c][k] * x[t - (K-1-k)*dil][c]
        let k = c.ple_kernel;
        let dil = c.ple_ngram;
        let mut cdbg = Vec::new();
        for (ch, r) in res.iter_mut().enumerate() {
            let mut acc = p.conv[ch * k + k - 1] * normalized[ch];
            for kk in 0..k - 1 {
                let back = (k - 1 - kk) * dil; // 1..=hist
                let h = &st.ple_hist[st.ple_hist.len() - back];
                acc += p.conv[ch * k + kk] * h[ch];
            }
            *r += gated[ch] + silu(acc);
            cdbg.push(silu(acc));
        }
        for s in 0..hc { dbg(&format!("ple_conv_out_s{s}"), &cdbg[s * d..(s + 1) * d]); }
        for s in 0..hc { dbg(&format!("ple_res_s{s}"), &res[s * d..(s + 1) * d]); }
        st.ple_hist.remove(0);
        st.ple_hist.push(normalized);
    }

    fn linear_attn(&self, l: &Mixer, ls: &mut LState, x: &[f32], il: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (Mixer::Linear { qkv_gate, beta_alpha, a, dt_bias, conv, norm, out }, LState::Linear { conv: hist, s }) = (l, ls) else {
            unreachable!()
        };
        let ds = c.d_state;
        let nk = c.k_heads * ds;
        let channels = 2 * nk + c.v_heads * ds;
        let qkvz = qkv_gate.mv(x);
        let (qkv, z) = qkvz.split_at(channels);
        let ba = beta_alpha.mv(x);
        // causal conv of width n_conv over [history | this token], then silu
        let kc = c.n_conv;
        let mut mixed = vec![0f32; channels];
        for ch in 0..channels {
            let mut acc = conv[ch * kc + kc - 1] * qkv[ch];
            for kk in 0..kc - 1 {
                acc += conv[ch * kc + kk] * hist[kk * channels + ch];
            }
            mixed[ch] = silu(acc);
        }
        dbg(&format!("conv_output_silu-{il}"), &mixed);
        dbg(&format!("beta_alpha-{il}"), &ba);
        hist.drain(..channels);
        hist.extend_from_slice(qkv);
        let (q, rest) = mixed.split_at_mut(nk);
        let (k, v) = rest.split_at_mut(nk);
        for h in 0..c.k_heads {
            l2_norm(&mut q[h * ds..(h + 1) * ds], c.eps);
            l2_norm(&mut k[h * ds..(h + 1) * ds], c.eps);
        }
        let scale = 1.0 / (ds as f32).sqrt();
        let mut o = vec![0f32; c.v_heads * ds];
        for hv in 0..c.v_heads {
            let hk = hv % c.k_heads;
            let qh = &q[hk * ds..(hk + 1) * ds];
            let kh = &k[hk * ds..(hk + 1) * ds];
            let vh = &v[hv * ds..(hv + 1) * ds];
            let beta = sigmoid(ba[hv]);
            let g = softplus(ba[c.v_heads + hv] + dt_bias[hv]) * a[hv];
            let decay = g.exp();
            let sm = &mut s[hv * ds * ds..(hv + 1) * ds * ds];
            sm.iter_mut().for_each(|e| *e *= decay);
            // m[j*ds + i] = S[i][j]
            let mut delta = vec![0f32; ds];
            for j in 0..ds {
                delta[j] = (vh[j] - dot(&sm[j * ds..(j + 1) * ds], kh)) * beta;
            }
            for j in 0..ds {
                for i in 0..ds {
                    sm[j * ds + i] += kh[i] * delta[j];
                }
            }
            for j in 0..ds {
                o[hv * ds + j] = dot(&sm[j * ds..(j + 1) * ds], qh) * scale;
            }
        }
        dbg(&format!("delta_out-{il}"), &o);
        // gated norm per value head: rms_norm(o) * w * sigmoid(z)
        for hv in 0..c.v_heads {
            let r = rms_norm(&o[hv * ds..(hv + 1) * ds], c.eps);
            for j in 0..ds {
                o[hv * ds + j] = r[j] * norm[j] * sigmoid(z[hv * ds + j]);
            }
        }
        dbg(&format!("final_output-{il}"), &o);
        let mut y = out.mv(&o);
        if let Some((lora::LayerLora { mix: Some((a, b)), .. }, r)) = self.lora_layer(il) {
            lora::apply(a, b, r, &o, &mut y);
        }
        y
    }

    fn full_attn(&self, l: &Mixer, ls: &mut LState, x: &[f32], pos: usize, il: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (Mixer::Full { q, k, v, q_norm, k_norm, o, iq, ik, iq_norm, ik_norm }, LState::Full { k: kc, v: vc, kraw, pooled }) = (l, ls) else {
            unreachable!()
        };
        let hd = c.head_dim;
        let qg = q.mv(x);
        let mut kk = k.mv(x);
        let vv = v.mv(x);
        dbg("Qcur_full", &qg);
        dbg("Vcur", &vv);
        let mut qs = vec![0f32; c.n_head * hd];
        let mut gate = vec![0f32; c.n_head * hd];
        for h in 0..c.n_head {
            let mut qh = rms_norm(&qg[h * 2 * hd..h * 2 * hd + hd], c.eps);
            mul(&mut qh, q_norm);
            self.rope(&mut qh, pos);
            qs[h * hd..(h + 1) * hd].copy_from_slice(&qh);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        for h in 0..c.n_head_kv {
            let mut kh = rms_norm(&kk[h * hd..(h + 1) * hd], c.eps);
            mul(&mut kh, k_norm);
            self.rope(&mut kh, pos);
            kk[h * hd..(h + 1) * hd].copy_from_slice(&kh);
        }
        // llama.cpp keeps the KV cache in f16 and its CPU flash attention reads Q as f16
        let mut vv = vv;
        if let Some(r) = qsim(GgmlType::F16, &kk) {
            kk = r;
            vv = qsim(GgmlType::F16, &vv).unwrap();
            qs = qsim(GgmlType::F16, &qs).unwrap();
        }
        // INKWELL_Q4_REF_KV=q8|q4: the KV quantization of the GPU engine (kernels_qwen4.cu Q4KV), to check it
        if let Some(bits) = ref_kv_bits() {
            kv_sim(&mut kk, bits);
            kv_sim(&mut vv, bits);
        }
        kc.extend_from_slice(&kk);
        vc.extend_from_slice(&vv);
        let cells = self.qsa_cells(x, pos, iq, ik, iq_norm, ik_norm, kraw, pooled);
        let kvd = c.n_head_kv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let group = c.n_head / c.n_head_kv;
        let mut out = vec![0f32; c.n_head * hd];
        for h in 0..c.n_head {
            let kh = h / group;
            let qh = &qs[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = cells.iter().map(|&t| dot(qh, &kc[t * kvd + kh * hd..t * kvd + (kh + 1) * hd]) * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (j, &t) in cells.iter().enumerate() {
                let w = e[j] / z;
                let vt = &vc[t * kvd + kh * hd..t * kvd + (kh + 1) * hd];
                oh.iter_mut().zip(vt).for_each(|(a, b)| *a += w * b);
            }
            for i in 0..hd {
                oh[i] *= sigmoid(gate[h * hd + i]);
            }
        }
        dbg("attn_gated", &out);
        let mut y = o.mv(&out);
        if let Some((lora::LayerLora { mix: Some((a, b)), .. }, r)) = self.lora_layer(il) {
            lora::apply(a, b, r, &out, &mut y);
        }
        y
    }

    /// The cells a QSA layer attends to at `pos`, in ascending order: the members of the top-scoring
    /// complete blocks (at most qsa_budget/qsa_block of them) plus the incomplete block the token is in.
    /// A block is visible from its last member on. With fewer visible blocks than the budget every block
    /// is kept, so up to qsa_budget tokens this is dense causal attention.
    #[allow(clippy::too_many_arguments)]
    fn qsa_cells(
        &self,
        x: &[f32],
        pos: usize,
        iq: &W,
        ik: &W,
        iq_norm: &[f32],
        ik_norm: &[f32],
        kraw: &mut Vec<f32>,
        pooled: &mut Vec<f32>,
    ) -> Vec<usize> {
        let c = &self.cfg;
        let (bs, id) = (c.qsa_block, c.idx_dim);
        kraw.extend_from_slice(&ik.mv(x));
        if (pos + 1) % bs == 0 {
            // pooled key: mean of the block's raw keys, rms-normed, rotated to the block's first member
            let b0 = pos + 1 - bs;
            let mut m = vec![0f32; id];
            for t in b0..=pos {
                m.iter_mut().zip(&kraw[t * id..(t + 1) * id]).for_each(|(a, v)| *a += v);
            }
            m.iter_mut().for_each(|v| *v /= bs as f32);
            let mut m = rms_norm(&m, c.eps);
            mul(&mut m, ik_norm);
            self.rope(&mut m, b0);
            pooled.extend_from_slice(&m);
        }
        let n_blocks = pooled.len() / id;
        let tail = n_blocks * bs..pos + 1;
        let keep = c.qsa_budget / bs;
        // INKWELL_QSA_DENSE=1: attend to every cell, to measure what the selection changes
        if n_blocks <= keep || std::env::var_os("INKWELL_QSA_DENSE").is_some() {
            return (0..=pos).collect();
        }
        let qv = iq.mv(x);
        let mut qh: Vec<Vec<f32>> = Vec::with_capacity(c.idx_heads);
        for h in 0..c.idx_heads {
            let mut v = rms_norm(&qv[h * id..(h + 1) * id], c.eps);
            mul(&mut v, iq_norm);
            self.rope(&mut v, pos);
            qh.push(v);
        }
        let w = 1.0 / (id as f32).sqrt();
        let score: Vec<f32> = (0..n_blocks)
            .map(|b| {
                let kb = &pooled[b * id..(b + 1) * id];
                qh.iter().map(|q| w * dot(q, kb).max(0.0)).sum()
            })
            .collect();
        let mut order: Vec<usize> = (0..n_blocks).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut picked = order[..keep].to_vec();
        picked.sort_unstable();
        picked.iter().flat_map(|&b| b * bs..(b + 1) * bs).chain(tail).collect()
    }

    fn moe(&self, l: &Layer, x: &[f32], il: usize, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let d = c.n_embd;
        let logits = l.router.mv(x);
        router_at("cpu", il, pos, &logits, c.n_expert_used);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
        let z: f32 = e.iter().sum();
        let probs: Vec<f32> = e.iter().map(|v| v / z).collect();
        let mut idx: Vec<usize> = (0..c.n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
        let top = &idx[..c.n_expert_used];
        let sum: f32 = top.iter().map(|&i| probs[i]).sum::<f32>().max(6.103515625e-5);
        let ff = l.gate_exps.rows;
        let mut out = vec![0f32; d];
        let mut gbuf = vec![0f32; ff];
        let mut ubuf = vec![0f32; ff];
        let mut dbuf = vec![0f32; d];
        // LoRA on the down projections: t = sum_e w_e A_e h_e + g A_sh h_sh, then out += B t
        let lo = self.lora_layer(il).and_then(|(x, r)| x.ffn.as_ref().map(|f| (f, r)));
        let mut lt = vec![0f32; lo.map_or(0, |x| x.1)];
        for &ex in top {
            l.gate_exps.mvm(ex, x, &mut gbuf);
            l.up_exps.mvm(ex, x, &mut ubuf);
            let h: Vec<f32> = gbuf.iter().zip(&ubuf).map(|(g, u)| silu(*g) * u).collect();
            l.down_exps.mvm(ex, &h, &mut dbuf);
            let w = probs[ex] / sum;
            out.iter_mut().zip(&dbuf).for_each(|(o, v)| *o += w * v);
            if let Some(((_, a_ex, _), r)) = lo {
                for k in 0..r {
                    let row = &a_ex[(ex * r + k) * ff..(ex * r + k + 1) * ff];
                    lt[k] += w * dot(row, &h);
                }
            }
        }
        dbg(&format!("ffn_moe_out-{il}"), &out);
        dbg(&format!("ffn_moe_topk-{il}"), &top.iter().map(|&i| i as f32).collect::<Vec<_>>());
        if std::env::var_os("INKWELL_QDBG").is_some() { eprintln!("moe-{il} top {:?} w {:?}", top, top.iter().map(|&i| probs[i] / sum).collect::<Vec<_>>()); }
        let g = l.gate_shexp.mv(x);
        let u = l.up_shexp.mv(x);
        let h: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        dbg(&format!("ffn_gate-{il}"), &g);
        dbg(&format!("ffn_up-{il}"), &u);
        dbg(&format!("ffn_swiglu-{il}"), &h);
        let sh = l.down_shexp.mv(&h);
        let sg = sigmoid(dot(&l.shexp_gate_inp, x));
        dbg(&format!("ffn_shexp-{il}"), &sh);
        dbg(&format!("shared_expert_gate-{il}"), &[sg, sg, sg]);
        out.iter_mut().zip(&sh).for_each(|(o, v)| *o += sg * v);
        if let Some(((a_sh, _, b), r)) = lo {
            for k in 0..r {
                lt[k] += sg * dot(&a_sh[k * h.len()..(k + 1) * h.len()], &h);
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o += (0..r).map(|k| b[i * r + k] * lt[k]).sum::<f32>();
            }
        }
        out
    }

    /// One token in, the logits of the next one out.
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.n_embd;
        let mut emb = vec![0f32; d];
        let t = &self.tok_embd;
        let o = token as usize * t.row_bytes;
        quant::dequant(t.ty, &t.data[o..o + t.row_bytes], &mut emb);
        let mut res: Vec<f32> = (0..c.hc).flat_map(|_| emb.iter().copied()).collect();
        let pos = st.pos;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.ple(st, p, &mut res, token);
            }
            let (x, w) = self.hc_mix(&res, &l.hc_attn, true);
            dbg(&format!("hc_mixed-{i}"), &x);
            let y = match l.mixer {
                Mixer::Linear { .. } => self.linear_attn(&l.mixer, &mut st.layers[i], &x, i),
                Mixer::Full { .. } => self.full_attn(&l.mixer, &mut st.layers[i], &x, pos, i),
            };
            dbg(&format!("attn_out-{i}"), &y);
            self.hc_combine(&mut res, &y, &w);
            dbg(&format!("hc_combine-{i}"), &res);
            for s in 0..c.hc { dbg(&format!("hc_combine-{i}_s{s}"), &res[s * d..(s + 1) * d]); }
            dbg(&format!("inject-{i}"), &w);
            let (x, w) = self.hc_mix(&res, &l.hc_ffn, true);
            dbg(&format!("hc_mixed_ffn-{i}"), &x);
            let y = self.moe(l, &x, i, pos);
            dbg(&format!("ffn_out-{i}"), &y);
            self.hc_combine(&mut res, &y, &w);
            dbg(&format!("l_last-{i}"), &res);
            for s in 0..c.hc { dbg(&format!("l_last-{i}_s{s}"), &res[s * d..(s + 1) * d]); }
        }
        let (x, _) = self.hc_mix(&res, &Hc { norm: self.head_norm.clone(), down_inject: self.head_down, up: self.head_up }, false);
        st.toks.push(token);
        st.pos += 1;
        Ok(self.output.mv(&x))
    }
}
