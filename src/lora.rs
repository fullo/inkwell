//! Low-rank adapters (LoRA) on the attention output projection, applied at run time.
//!
//! A LoRA changes a weight matrix W into W + s * B A, where A is r x in and B is out x r with a small rank r
//! (2 for the OpenUncensored adapter of Inkling-2-Mini). Merging it into W would need W in full precision and a
//! second copy of the file; here W stays as it is in the GGUF (any quantization) and the engine adds
//! s * B (A x) to the output of the projection, after W x. With r = 2 that is 2 dot products over the input and
//! 2 multiply-adds per output, next to nothing beside W x.
//!
//! The adapter is loaded once at startup (`--lora FILE`) and lives in VRAM (a few KB per layer). Whether it acts
//! is a number in device memory, read by the kernel: a request turns it on or off without a new CUDA graph and
//! without reloading the weights (see server.rs: model names that contain "uncensored").
//!
//! Supported files: PEFT `adapter_model.safetensors` whose targets are the attention output projections
//! (`...layers.N.attn.wo_ud`), F32, BF16 or F16. The scale s = lora_alpha / r is read from the
//! `adapter_config.json` next to the file; without it s = 1.

use anyhow::{Context, Result, anyhow, bail};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

/// One layer's adapter: A [r][n_in], B [n_out][r] with the scale already multiplied into B.
pub struct LayerLora {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct Lora {
    pub rank: usize,
    pub n_in: usize,
    pub n_out: usize,
    /// physical layer -> adapter
    pub layers: BTreeMap<usize, LayerLora>,
    /// first 16 hex digits of the SHA-256 of the adapter file: part of the disk-cache signature while it is on
    pub id: String,
    pub path: String,
}

static GLOBAL: OnceLock<Option<Lora>> = OnceLock::new();
static DEFAULT_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a new engine starts with the adapter on: yes for chat, gen, ppl and the other one-model commands;
/// no for serve, where each request chooses by its model name.
pub fn default_on() -> bool {
    DEFAULT_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Load the adapter given on the command line, once, before any engine is built (every engine the server builds
/// takes it from here).
pub fn init(path: Option<&str>, on: bool) -> Result<()> {
    DEFAULT_ON.store(on && path.is_some(), std::sync::atomic::Ordering::Relaxed);
    let l = match path {
        Some(p) => Some(Lora::load(Path::new(p))?),
        None => None,
    };
    if let Some(l) = &l {
        eprintln!(
            "LoRA {}: rank {}, {} layers ({}), id {}",
            l.path,
            l.rank,
            l.layers.len(),
            l.layers.keys().map(|k| k.to_string()).collect::<Vec<_>>().join(","),
            l.id
        );
    }
    GLOBAL.set(l).map_err(|_| anyhow!("LoRA already initialized"))
}

pub fn get() -> Option<&'static Lora> {
    GLOBAL.get().and_then(|l| l.as_ref())
}

/// A request asks for the adapter when its model name says so.
pub fn wanted_by_name(model: &str) -> bool {
    model.to_lowercase().contains("uncensored")
}

fn to_f32(dtype: &str, b: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        "F16" => b
            .chunks_exact(2)
            .map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        d => bail!("LoRA tensor type {d} not supported (F32, BF16, F16)"),
    })
}

impl Lora {
    pub fn load(path: &Path) -> Result<Self> {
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
        let scale = match std::fs::read(path.with_file_name("adapter_config.json")) {
            Ok(c) => {
                let c: serde_json::Value = serde_json::from_slice(&c).context("adapter_config.json")?;
                let r = c["r"].as_f64().unwrap_or(1.0);
                let alpha = c["lora_alpha"].as_f64().unwrap_or(r);
                if c["use_rslora"].as_bool() == Some(true) || c["use_dora"].as_bool() == Some(true) {
                    bail!("LoRA: rsLoRA and DoRA are not supported");
                }
                (alpha / r) as f32
            }
            Err(_) => 1.0,
        };
        // name -> (A or B, layer)
        let mut a: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let mut b: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        let obj = header.as_object().ok_or_else(|| anyhow!("LoRA header is not an object"))?;
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let (target, which) = if let Some(t) = name.strip_suffix(".lora_A.weight") {
                (t, 'A')
            } else if let Some(t) = name.strip_suffix(".lora_B.weight") {
                (t, 'B')
            } else {
                bail!("LoRA tensor {name}: not a lora_A / lora_B weight");
            };
            let Some(t) = target.strip_suffix(".attn.wo_ud") else {
                bail!("LoRA target {target}: only the attention output projection (attn.wo_ud) is supported");
            };
            let layer: usize = t
                .rsplit('.')
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| anyhow!("LoRA target {target}: no layer number"))?;
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| anyhow!("{name}: no shape"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let off = v["data_offsets"].as_array().ok_or_else(|| anyhow!("{name}: no data_offsets"))?;
            let (lo, hi) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            if shape.len() != 2 || lo > hi || hi > data.len() {
                bail!("{name}: bad shape or offsets");
            }
            let vals = to_f32(v["dtype"].as_str().unwrap_or(""), &data[lo..hi])?;
            if vals.len() != shape[0] * shape[1] {
                bail!("{name}: {} values for shape {:?}", vals.len(), shape);
            }
            let m = if which == 'A' { &mut a } else { &mut b };
            if m.insert(layer, (shape, vals)).is_some() {
                bail!("LoRA: layer {layer} has two {which} matrices");
            }
        }
        if a.is_empty() || a.keys().ne(b.keys()) {
            bail!("LoRA {}: every layer needs both lora_A and lora_B", path.display());
        }
        let (rank, n_in) = {
            let s = &a.values().next().unwrap().0;
            (s[0], s[1])
        };
        let n_out = b.values().next().unwrap().0[0];
        if rank == 0 || rank > 16 {
            bail!("LoRA rank {rank}: supported 1-16");
        }
        let mut layers = BTreeMap::new();
        for (l, (sa, va)) in a {
            let (sb, mut vb) = b.remove(&l).unwrap();
            if sa != [rank, n_in] || sb != [n_out, rank] {
                bail!("LoRA layer {l}: shapes {sa:?} / {sb:?}, expected [{rank}, {n_in}] / [{n_out}, {rank}]");
            }
            vb.iter_mut().for_each(|x| *x *= scale);
            layers.insert(l, LayerLora { a: va, b: vb });
        }
        use sha2::Digest;
        let h = sha2::Sha256::digest(&bytes);
        let id: String = h.iter().take(8).map(|x| format!("{x:02x}")).collect();
        Ok(Lora { rank, n_in, n_out, layers, id, path: path.display().to_string() })
    }

    /// Check the adapter against the model: input = heads x head size, output = embedding size, layers exist.
    pub fn check(&self, n_in: usize, n_out: usize, n_layers: usize) -> Result<()> {
        if self.n_in != n_in || self.n_out != n_out {
            bail!(
                "LoRA {} is for a projection {}->{}, the model has {}->{}",
                self.path, self.n_in, self.n_out, n_in, n_out
            );
        }
        if let Some(&l) = self.layers.keys().next_back() {
            if l >= n_layers {
                bail!("LoRA {}: layer {l}, the model has {n_layers}", self.path);
            }
        }
        Ok(())
    }

    /// Reference: y += B (A x) for one vector (used by the tests and by the CPU model).
    pub fn apply(&self, layer: usize, x: &[f32], y: &mut [f32]) {
        let Some(l) = self.layers.get(&layer) else { return };
        let mut u = [0f32; 16];
        for j in 0..self.rank {
            u[j] = l.a[j * self.n_in..(j + 1) * self.n_in].iter().zip(x).map(|(a, b)| a * b).sum();
        }
        for (o, yo) in y.iter_mut().enumerate() {
            *yo += (0..self.rank).map(|j| l.b[o * self.rank + j] * u[j]).sum::<f32>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_adapter(dir: &Path, alpha: f32) -> std::path::PathBuf {
        // rank 2, in 3, out 4, layers 4 and 7, F32 A and BF16 B
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        let mut put = |name: &str, dtype: &str, shape: [usize; 2], vals: &[f32]| {
            let lo = data.len();
            for &v in vals {
                if dtype == "F32" {
                    data.extend_from_slice(&v.to_le_bytes());
                } else {
                    data.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [lo, data.len()]}),
            );
        };
        for l in [4, 7] {
            let p = format!("base_model.model.model.llm.layers.{l}.attn.wo_ud");
            put(&format!("{p}.lora_A.weight"), "F32", [2, 3], &[1.0, 0.0, 2.0, 0.0, 1.0, -1.0]);
            put(&format!("{p}.lora_B.weight"), "BF16", [4, 2], &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 2.0]);
        }
        let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(&h);
        f.extend_from_slice(&data);
        let p = dir.join("adapter_model.safetensors");
        std::fs::write(&p, f).unwrap();
        std::fs::write(dir.join("adapter_config.json"), format!("{{\"r\": 2, \"lora_alpha\": {alpha}}}")).unwrap();
        p
    }

    #[test]
    fn load_and_apply() {
        let dir = std::env::temp_dir().join(format!("inkwell-lora-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = write_adapter(&dir, 4.0); // scale 2
        let l = Lora::load(&p).unwrap();
        assert_eq!((l.rank, l.n_in, l.n_out), (2, 3, 4));
        assert_eq!(l.layers.keys().copied().collect::<Vec<_>>(), vec![4, 7]);
        l.check(3, 4, 24).unwrap();
        assert!(l.check(3, 5, 24).is_err());
        assert!(l.check(3, 4, 6).is_err());
        // x = (1, 2, 3): u = (1 + 6, 2 - 3) = (7, -1); B u = (7, -1, 3, -9); times 2
        let mut y = vec![1.0; 4];
        l.apply(4, &[1.0, 2.0, 3.0], &mut y);
        assert_eq!(y, vec![15.0, -1.0, 7.0, -17.0]);
        let mut y = vec![0.0; 4];
        l.apply(5, &[1.0, 2.0, 3.0], &mut y);
        assert_eq!(y, vec![0.0; 4]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn names() {
        assert!(wanted_by_name("inkling-2-mini-uncensored"));
        assert!(wanted_by_name("inkling-2-mini-fast-Uncensored"));
        assert!(!wanted_by_name("inkling-2-mini-precise"));
    }
}
