mod gguf;
mod model;
mod quant;
mod tables;

use anyhow::Result;
use std::collections::BTreeMap;
use std::path::PathBuf;

const DEFAULT_MODEL: &str =
    r"F:\Claude\Unsloth\hub\blobs\64\642af3bb8bc95d634f3170b443be43db39e55efbc775bad4f3705b7b93aaa59e";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = PathBuf::from(args.get(2).map(String::as_str).unwrap_or(DEFAULT_MODEL));
    match args.get(1).map(String::as_str) {
        Some("inspect") | None => inspect(&path),
        Some("dequant") => {
            // dequant <model> <tensor> <row> <out.f32>: write one dequantized row as raw f32
            let g = gguf::Gguf::open(&path)?;
            let t = g.tensor(&args[3])?;
            let row: usize = args[4].parse()?;
            let ne0 = t.dims[0] as usize;
            let rb = quant::row_bytes(t.ty, ne0);
            let data = g.data(t);
            let mut y = vec![0f32; ne0];
            quant::dequant(t.ty, &data[row * rb..(row + 1) * rb], &mut y);
            let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&args[5], bytes)?;
            Ok(())
        }
        Some("ref") => {
            // ref <model> <comma-separated token ids> <n_gen>: CPU reference, greedy decoding
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let m = model::Model::load(g)?;
            let toks: Vec<u32> = args[3].split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let mut st = m.new_state();
            let mut logits = Vec::new();
            let t0 = std::time::Instant::now();
            for &t in &toks {
                logits = m.forward(&mut st, t);
            }
            eprintln!("prefill {} tok in {:.2?}", toks.len(), t0.elapsed());
            let mut out = Vec::new();
            for step in 0..n_gen {
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
                let mx = logits[idx[0]];
                let z: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
                let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.4}", (logits[i] - mx).exp() / z)).collect();
                println!("step {step}: {}", top.join(" "));
                let next = idx[0] as u32;
                out.push(next);
                if step + 1 < n_gen {
                    let t1 = std::time::Instant::now();
                    logits = m.forward(&mut st, next);
                    eprintln!("  decode {:.2?}", t1.elapsed());
                }
            }
            println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        Some(c) => anyhow::bail!("unknown command {c}"),
    }
}

fn inspect(path: &PathBuf) -> Result<()> {
    let g = gguf::Gguf::open(path)?;
    println!("GGUF v{} | {} kv | {} tensors | data @ {}", g.version, g.kv.len(), g.tensors.len(), g.data_offset);
    println!("arch: {:?}", g.kv.get("general.architecture"));
    let mut by_type: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total = 0usize;
    for t in g.tensors.values() {
        let e = by_type.entry(format!("{:?}", t.ty)).or_default();
        e.0 += 1;
        e.1 += t.size;
        total += t.size;
    }
    for (ty, (n, b)) in &by_type {
        println!("{ty:>10}: {n:4} tensors, {:8.1} MiB", *b as f64 / 1048576.0);
    }
    println!("total tensor bytes: {:.2} GiB (file {:.2} GiB)", total as f64 / (1u64 << 30) as f64, g.mmap.len() as f64 / (1u64 << 30) as f64);
    let nv = g.tensor("blk.0.ffn_down_exps.weight")?;
    println!(
        "NVFP4 probe: {} dims {:?} -> {} bytes = {:.4} bytes/elem",
        nv.name, nv.dims, nv.size, nv.size as f64 / nv.n_elements() as f64
    );
    Ok(())
}
