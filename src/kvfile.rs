//! File format of the KV cache on disk (see gpu::kvdisk): writing, indexing and evicting the files.
//! Plain Rust, shared by the CUDA and the Metal backend.

use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub(crate) const MAGIC: &[u8; 8] = b"INKV0001";

pub struct Ckpt {
    pub pos: usize,
    pub data: Vec<u8>,
}

/// One file of the cache, as indexed at startup (tokens kept in memory for prefix matching).
pub struct Entry {
    pub path: PathBuf,
    pub tokens: Vec<u32>,
    pub lmax: usize,
    pub ckpts: Vec<(usize, u64, usize)>, // (position, offset, length)
    pub rows_off: u64,
}

/// Write a cache file (called on a worker thread with the host copies).
pub fn write_file(path: &Path, sig: &str, tokens: &[u32], lmax: usize, rows: &[u8], ckpts: &[Ckpt]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
    // header: magic, json length, json, token count, tokens; then rows, then checkpoints
    let toks_bytes = 4 * tokens.len();
    let mut ck = Vec::new();
    let head_probe = json!({"sig": sig, "lmax": lmax, "ckpts": ckpts.iter().map(|c| json!([c.pos, 0u64, c.data.len()])).collect::<Vec<_>>(), "rows_off": 0u64});
    // the JSON length must be known before the offsets: reserve room by padding
    let pad = serde_json::to_vec(&head_probe)?.len() + 64 + 24 * ckpts.len();
    let base = 8 + 4 + pad + 4 + toks_bytes;
    let rows_off = base as u64;
    let mut off = rows_off + rows.len() as u64;
    for c in ckpts {
        ck.push(json!([c.pos, off, c.data.len()]));
        off += c.data.len() as u64;
    }
    let head = json!({"sig": sig, "lmax": lmax, "ckpts": ck, "rows_off": rows_off});
    let mut hb = serde_json::to_vec(&head)?;
    if hb.len() > pad {
        bail!("kv cache header overflow");
    }
    hb.resize(pad, b' ');
    f.write_all(MAGIC)?;
    f.write_all(&(pad as u32).to_le_bytes())?;
    f.write_all(&hb)?;
    f.write_all(&(tokens.len() as u32).to_le_bytes())?;
    for t in tokens {
        f.write_all(&t.to_le_bytes())?;
    }
    f.write_all(rows)?;
    for c in ckpts {
        f.write_all(&c.data)?;
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn read_entry(path: &Path, sig: &str) -> Result<Option<Entry>> {
    let mut f = std::fs::File::open(path)?;
    let mut m = [0u8; 8];
    f.read_exact(&mut m)?;
    if &m != MAGIC {
        return Ok(None);
    }
    let mut l4 = [0u8; 4];
    f.read_exact(&mut l4)?;
    let mut hb = vec![0u8; u32::from_le_bytes(l4) as usize];
    f.read_exact(&mut hb)?;
    let head: Value = serde_json::from_slice(hb.trim_ascii_end())?;
    if head.get("sig").and_then(Value::as_str) != Some(sig) {
        return Ok(None);
    }
    f.read_exact(&mut l4)?;
    let n = u32::from_le_bytes(l4) as usize;
    let mut tb = vec![0u8; 4 * n];
    f.read_exact(&mut tb)?;
    let tokens = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let ckpts = head["ckpts"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| (c[0].as_u64().unwrap_or(0) as usize, c[1].as_u64().unwrap_or(0), c[2].as_u64().unwrap_or(0) as usize))
                .collect()
        })
        .unwrap_or_default();
    Ok(Some(Entry {
        path: path.to_path_buf(),
        tokens,
        lmax: head["lmax"].as_u64().unwrap_or(0) as usize,
        ckpts,
        rows_off: head["rows_off"].as_u64().unwrap_or(0),
    }))
}

/// All the usable files of a directory.
pub fn scan(dir: &Path, sig: &str) -> Vec<Entry> {
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) == Some("inkv") {
                if let Ok(Some(en)) = read_entry(&p, sig) {
                    v.push(en);
                }
            }
        }
    }
    v
}

/// Remove the least recently used files until the directory holds at most `max_bytes`.
pub fn evict(dir: &Path, max_bytes: u64) {
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("inkv"))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.accessed().or_else(|_| m.modified()).ok()?, m.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, len, p) in files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= len;
        }
    }
}
