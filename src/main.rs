mod gguf;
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
