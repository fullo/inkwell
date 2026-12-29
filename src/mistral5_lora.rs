//! LoRA for Mistral 5 Nano (OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-LoRA and adapters of the same form),
//! applied at run time as for Qwen4 (qwen4_lora.rs): W stays as it is in the GGUF and the engine adds s B (A x)
//! after W x.
//!
//! Targets, per block (vLLM's names under `language_model.model.layers.N.`, N the GGUF block `blk.N`):
//! - `self_attn.o_proj`: the mixer output, GGUF `attn_output` of both the DeltaProduct and the attention layers;
//! - `mlp.routed_expert_up_proj`: the latent up projection after the routed experts, GGUF `ffn_latent_up`;
//! - `mlp.shared_experts.w2`: the shared expert's down projection, GGUF `ffn_down_shexp`.
//!
//! A is [r][n_in], B [n_out][r] (PEFT's lora_A.weight / lora_B.weight), every value converted to f32 and the scale
//! lora_alpha / r multiplied into B. The column order of A is the one of the input of the GGUF tensor: whether the
//! converter reorders the DeltaProduct heads (as it does for Qwen4's gated delta net) is checked on the adapter
//! itself (docs/measurements/2026-12-29_nano-lora).

use anyhow::{Context, Result, anyhow, bail};
use std::path::Path;

/// One block's adapter: the mixer output, the latent up projection, the shared expert's down projection.
#[derive(Default)]
pub struct LayerLora {
    pub o: Option<(Vec<f32>, Vec<f32>)>,
    pub lu: Option<(Vec<f32>, Vec<f32>)>,
    pub sh: Option<(Vec<f32>, Vec<f32>)>,
}

pub struct Lora {
    pub rank: usize,
    /// one per block of the model
    pub layers: Vec<LayerLora>,
    /// first 16 hex digits of the SHA-256 of the adapter file
    pub id: String,
    pub path: String,
}

/// The input width of each target in a block, 0 where the block has no such tensor.
pub struct Shape {
    pub n_embd: usize,
    /// per block: attn_output, ffn_latent_up, ffn_down_shexp
    pub n_in: Vec<[usize; 3]>,
}

fn to_f32(dtype: &str, b: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F16" => b.chunks_exact(2).map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        d => bail!("LoRA tensor type {d} not supported (F32, BF16, F16)"),
    })
}

const TARGETS: [&str; 3] = ["self_attn.o_proj", "mlp.routed_expert_up_proj", "mlp.shared_experts.w2"];
const GGUF: [&str; 3] = ["attn_output", "ffn_latent_up", "ffn_down_shexp"];

impl Lora {
    pub fn load(path: &Path, sh: &Shape) -> Result<Self> {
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
        let n_layer = sh.n_in.len();
        // (layer, target) -> (A, B) with their shapes
        type M = (Vec<usize>, Vec<f32>);
        let mut t: Vec<[(Option<M>, Option<M>); 3]> = (0..n_layer).map(|_| Default::default()).collect();
        let obj = header.as_object().ok_or_else(|| anyhow!("LoRA header is not an object"))?;
        let mut count = 0;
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
            let rest = target.rsplit(".layers.").next().filter(|_| target.contains(".layers.")).ok_or_else(|| anyhow!("LoRA target {target}: no layer"))?;
            let (num, what) = rest.split_once('.').ok_or_else(|| anyhow!("LoRA target {target}"))?;
            let layer: usize = num.parse().map_err(|_| anyhow!("LoRA target {target}: no layer number"))?;
            let k = TARGETS
                .iter()
                .position(|x| *x == what)
                .ok_or_else(|| anyhow!("LoRA target {what} (layer {layer}): not supported for Mistral 5 Nano (supported: {})", TARGETS.join(", ")))?;
            if layer >= n_layer {
                bail!("LoRA layer {layer}: the model has {n_layer}");
            }
            let shape: Vec<usize> = v["shape"].as_array().ok_or_else(|| anyhow!("{name}: no shape"))?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: no data_offsets"))?;
            let (lo, hi) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            if shape.len() != 2 || lo > hi || hi > data.len() {
                bail!("{name}: bad shape or offsets");
            }
            let vals = to_f32(v["dtype"].as_str().unwrap_or(""), &data[lo..hi])?;
            if vals.len() != shape[0] * shape[1] {
                bail!("{name}: {} values for shape {:?}", vals.len(), shape);
            }
            let slot = if is_a { &mut t[layer][k].0 } else { &mut t[layer][k].1 };
            if slot.replace((shape, vals)).is_some() {
                bail!("LoRA: {name} twice");
            }
            count += 1;
        }
        if count == 0 {
            bail!("LoRA {}: no tensors", path.display());
        }
        let rank = match rank_cfg {
            Some(r) => r,
            None => t.iter().flatten().find_map(|p| p.0.as_ref().map(|a| a.0[0])).context("LoRA: rank unknown")?,
        };
        if rank == 0 || rank > 16 {
            bail!("LoRA rank {rank}: supported 1-16");
        }
        let r = rank;
        let mut layers: Vec<LayerLora> = (0..n_layer).map(|_| LayerLora::default()).collect();
        for (l, row) in t.into_iter().enumerate() {
            for (k, (a, b)) in row.into_iter().enumerate() {
                let ((sa, va), (sb, mut vb)) = match (a, b) {
                    (Some(a), Some(b)) => (a, b),
                    (None, None) => continue,
                    _ => bail!("LoRA layer {l} {}: needs both lora_A and lora_B", TARGETS[k]),
                };
                let n_in = sh.n_in[l][k];
                if n_in == 0 {
                    bail!("LoRA layer {l} {}: blk.{l} has no {}", TARGETS[k], GGUF[k]);
                }
                if sa != [r, n_in] || sb != [sh.n_embd, r] {
                    bail!("LoRA layer {l} {}: shapes {sa:?} / {sb:?}, expected [{r}, {n_in}] / [{}, {r}]", TARGETS[k], sh.n_embd);
                }
                vb.iter_mut().for_each(|x| *x *= scale);
                let slot = match k {
                    0 => &mut layers[l].o,
                    1 => &mut layers[l].lu,
                    _ => &mut layers[l].sh,
                };
                *slot = Some((va, vb));
            }
        }
        use sha2::Digest;
        let h = sha2::Sha256::digest(&bytes);
        let id: String = h.iter().take(8).map(|x| format!("{x:02x}")).collect();
        Ok(Lora { rank, layers, id, path: path.display().to_string() })
    }
}

/// y += B (A x), A [r][n_in], B [n_out][r]
pub fn apply(a: &[f32], b: &[f32], r: usize, x: &[f32], y: &mut [f32]) {
    crate::qwen4::lora::apply(a, b, r, x, y)
}
