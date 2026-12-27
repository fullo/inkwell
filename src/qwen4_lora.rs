//! LoRA for Qwen4 (OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA and adapters of the same form), applied at run time
//! as in lora.rs: W stays as it is in the GGUF and the engine adds s B (A x) after W x.
//!
//! Targets, per layer (Hugging Face names under `model.language_model.layers.N.`):
//! - `linear_attn.out_proj` (GGUF `ssm_out`) and `self_attn.o_proj` (GGUF `attn_output`): the mixer output;
//! - `mlp.shared_expert.down_proj` (GGUF `ffn_down_shexp`);
//! - `mlp.experts` (PEFT `target_parameters` on the fused routed-expert down projections, GGUF `ffn_down_exps`):
//!   lora_A [E*r, ff] expert-major (rows e*r .. e*r+r), lora_B [n_embd, r*E] rank-major (column k*E + e), as PEFT's
//!   ParamWrapper reshapes them.
//!
//! Two facts of the GGUF layout:
//! - llama.cpp's converter reorders the value heads of the gated delta net from grouped (by key head) to tiled, so
//!   the input columns of `ssm_out` are permuted; lora_A of `linear_attn.out_proj` gets the same permutation here;
//! - inside a layer the expert down projections are applied per expert and summed with the router weights, and the
//!   shared expert with sigmoid(gate). When every expert and the shared expert have the same B (true for the
//!   OpenUncensored adapter: it removes one rank-2 subspace from every residual writer), the FFN delta is
//!   B (sum_e w_e A_e h_e + g A_sh h_sh): r dot products per expert and one B for the layer. Adapters whose experts
//!   have different B are refused.

use anyhow::{Context, Result, anyhow, bail};
use std::collections::BTreeMap;
use std::path::Path;

/// One layer's adapter. A matrices are [r][n_in]; B matrices [n_out][r] with the scale multiplied in.
pub struct LayerLora {
    /// the mixer output projection (ssm_out or attn_output): A in GGUF column order
    pub mix: Option<(Vec<f32>, Vec<f32>)>,
    /// the FFN: shared expert A [r][ff], routed experts A [E][r][ff], and the B both use
    pub ffn: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

pub struct Lora {
    pub rank: usize,
    pub layers: BTreeMap<usize, LayerLora>,
    /// first 16 hex digits of the SHA-256 of the adapter file
    pub id: String,
    pub path: String,
}

/// The shapes the adapter must fit (from the model's config).
pub struct Shape {
    pub n_embd: usize,
    pub n_expert: usize,
    pub ff: usize,
    pub mix_in: usize,
    /// gated delta net: key heads, value heads per key head, value head size (for the column permutation)
    pub k_heads: usize,
    pub v_per_k: usize,
    pub head_v: usize,
}

fn to_f32(dtype: &str, b: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F16" => b.chunks_exact(2).map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        d => bail!("LoRA tensor type {d} not supported (F32, BF16, F16)"),
    })
}

impl Lora {
    pub fn load(path: &Path, sh: &Shape, recurrent: &[bool]) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading LoRA {}", path.display()))?;
        if bytes.len() < 8 {
            bail!("LoRA {}: not a safetensors file", path.display());
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if n > bytes.len() - 8 || n > 16 << 20 {
            bail!("LoRA {}: bad safetensors header", path.display());
        }
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).context("LoRA header")?;
        let data = &bytes[8 + n..];
        let (scale, rank_cfg) = match std::fs::read(path.with_file_name("adapter_config.json")) {
            Ok(c) => {
                let c: serde_json::Value = serde_json::from_slice(&c).context("adapter_config.json")?;
                let r = c["r"].as_f64().unwrap_or(1.0);
                let alpha = c["lora_alpha"].as_f64().unwrap_or(r);
                if c["use_rslora"].as_bool() == Some(true) || c["use_dora"].as_bool() == Some(true) {
                    bail!("LoRA: rsLoRA and DoRA are not supported");
                }
                ((alpha / r) as f32, Some(r as usize))
            }
            Err(_) => (1.0, None),
        };
        // (layer, target) -> (A shape, A, B shape, B)
        type Pair = (Option<(Vec<usize>, Vec<f32>)>, Option<(Vec<usize>, Vec<f32>)>);
        let mut t: BTreeMap<(usize, String), Pair> = BTreeMap::new();
        let obj = header.as_object().ok_or_else(|| anyhow!("LoRA header is not an object"))?;
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let (target, is_a) = if let Some(x) = name.strip_suffix(".lora_A.weight") {
                (x, true)
            } else if let Some(x) = name.strip_suffix(".lora_B.weight") {
                (x, false)
            } else {
                bail!("LoRA tensor {name}: not a lora_A / lora_B weight");
            };
            let rest = target.split(".layers.").nth(1).ok_or_else(|| anyhow!("LoRA target {target}: no layer"))?;
            let (num, what) = rest.split_once('.').ok_or_else(|| anyhow!("LoRA target {target}"))?;
            let layer: usize = num.parse().map_err(|_| anyhow!("LoRA target {target}: no layer number"))?;
            let what = match what {
                "linear_attn.out_proj" | "self_attn.o_proj" | "mlp.shared_expert.down_proj" | "mlp.experts" => what.to_string(),
                w => bail!("LoRA target {w} (layer {layer}): not supported for Qwen4 (supported: linear_attn.out_proj, self_attn.o_proj, mlp.shared_expert.down_proj, mlp.experts)"),
            };
            let shape: Vec<usize> =
                v["shape"].as_array().ok_or_else(|| anyhow!("{name}: no shape"))?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: no data_offsets"))?;
            let (lo, hi) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            if shape.len() != 2 || lo > hi || hi > data.len() {
                bail!("{name}: bad shape or offsets");
            }
            let vals = to_f32(v["dtype"].as_str().unwrap_or(""), &data[lo..hi])?;
            if vals.len() != shape[0] * shape[1] {
                bail!("{name}: {} values for shape {:?}", vals.len(), shape);
            }
            let e = t.entry((layer, what)).or_default();
            let slot = if is_a { &mut e.0 } else { &mut e.1 };
            if slot.replace((shape, vals)).is_some() {
                bail!("LoRA: {name} twice");
            }
        }
        if t.is_empty() {
            bail!("LoRA {}: no tensors", path.display());
        }
        // the rank: from the config, else from the first plain target
        let rank = match rank_cfg {
            Some(r) => r,
            None => t.iter().find(|(k, _)| k.1 != "mlp.experts").and_then(|(_, p)| p.0.as_ref()).map(|a| a.0[0]).context("LoRA: rank unknown")?,
        };
        if rank == 0 || rank > 16 {
            bail!("LoRA rank {rank}: supported 1-16");
        }
        let r = rank;
        let mut mix: BTreeMap<usize, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
        let mut shexp: BTreeMap<usize, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
        let mut exps: BTreeMap<usize, (Vec<f32>, Vec<f32>)> = BTreeMap::new();
        for ((layer, what), (a, b)) in t {
            let ((sa, va), (sb, mut vb)) = match (a, b) {
                (Some(a), Some(b)) => (a, b),
                _ => bail!("LoRA layer {layer} {what}: needs both lora_A and lora_B"),
            };
            if layer >= recurrent.len() {
                bail!("LoRA layer {layer}: the model has {}", recurrent.len());
            }
            vb.iter_mut().for_each(|x| *x *= scale);
            match what.as_str() {
                "linear_attn.out_proj" | "self_attn.o_proj" => {
                    let lin = what == "linear_attn.out_proj";
                    if lin != recurrent[layer] {
                        bail!("LoRA layer {layer}: {what}, but the layer is {}", if recurrent[layer] { "linear" } else { "full attention" });
                    }
                    if sa != [r, sh.mix_in] || sb != [sh.n_embd, r] {
                        bail!("LoRA layer {layer} {what}: shapes {sa:?} / {sb:?}, expected [{r}, {}] / [{}, {r}]", sh.mix_in, sh.n_embd);
                    }
                    let va = if lin {
                        // grouped -> tiled value heads, as convert_hf_to_gguf's _reorder_v_heads on lora_A columns:
                        // new column j = old column idx[j], idx = arange.reshape(k, vpk, hv).permute(1, 0, 2)
                        let (k, vpk, hv) = (sh.k_heads, sh.v_per_k, sh.head_v);
                        let n = k * vpk * hv;
                        let mut out = vec![0f32; r * n];
                        for row in 0..r {
                            let mut j = 0;
                            for q in 0..vpk {
                                for kk in 0..k {
                                    for d in 0..hv {
                                        out[row * n + j] = va[row * n + (kk * vpk + q) * hv + d];
                                        j += 1;
                                    }
                                }
                            }
                        }
                        out
                    } else {
                        va
                    };
                    mix.insert(layer, (va, vb));
                }
                "mlp.shared_expert.down_proj" => {
                    if sa != [r, sh.ff] || sb != [sh.n_embd, r] {
                        bail!("LoRA layer {layer} {what}: shapes {sa:?} / {sb:?}");
                    }
                    shexp.insert(layer, (va, vb));
                }
                _ => {
                    // experts: A [E*r][ff] expert-major (already [E][r][ff]); B [n_embd][r*E] rank-major
                    let e = sh.n_expert;
                    if sa != [e * r, sh.ff] || sb != [sh.n_embd, r * e] {
                        bail!("LoRA layer {layer} mlp.experts: shapes {sa:?} / {sb:?}, expected [{}, {}] / [{}, {}]", e * r, sh.ff, sh.n_embd, r * e);
                    }
                    let mut b1 = vec![0f32; sh.n_embd * r];
                    for i in 0..sh.n_embd {
                        for k in 0..r {
                            let v0 = vb[i * r * e + k * e];
                            for x in 0..e {
                                if vb[i * r * e + k * e + x] != v0 {
                                    bail!("LoRA layer {layer}: the experts have different B matrices (not supported)");
                                }
                            }
                            b1[i * r + k] = v0;
                        }
                    }
                    exps.insert(layer, (va, b1));
                }
            }
        }
        let mut layers = BTreeMap::new();
        let keys: std::collections::BTreeSet<usize> = mix.keys().chain(shexp.keys()).chain(exps.keys()).copied().collect();
        for l in keys {
            let ffn = match (shexp.remove(&l), exps.remove(&l)) {
                (Some((a_sh, b_sh)), Some((a_ex, b_ex))) => {
                    if b_sh != b_ex {
                        bail!("LoRA layer {l}: shared expert and experts have different B matrices (not supported)");
                    }
                    Some((a_sh, a_ex, b_sh))
                }
                (None, None) => None,
                _ => bail!("LoRA layer {l}: the shared expert and the experts must be adapted together"),
            };
            layers.insert(l, LayerLora { mix: mix.remove(&l), ffn });
        }
        use sha2::Digest;
        let h = sha2::Sha256::digest(&bytes);
        let id: String = h.iter().take(8).map(|x| format!("{x:02x}")).collect();
        Ok(Lora { rank, layers, id, path: path.display().to_string() })
    }
}

/// y += B (A x), A [r][n_in], B [n_out][r]
pub fn apply(a: &[f32], b: &[f32], r: usize, x: &[f32], y: &mut [f32]) {
    let n_in = x.len();
    let t: Vec<f32> = (0..r).map(|k| a[k * n_in..(k + 1) * n_in].iter().zip(x).map(|(p, q)| p * q).sum()).collect();
    for (i, yv) in y.iter_mut().enumerate() {
        *yv += (0..r).map(|k| b[i * r + k] * t[k]).sum::<f32>();
    }
}
