//! KV cache on disk: the state after a long prompt is saved, and a later prompt that starts with the same tokens
//! reloads it in a few seconds instead of prefilling again (books, documentation, codebases sent at every
//! session start).
//!
//! A file holds the tokens, the position-indexed KV rows [0, lmax) of the full-attention layers (shared by every
//! checkpoint) and one or more checkpoints: the state that is not indexed by position (the sliding-window rings,
//! the 8-bit recent ring of the mixed KV, the convolution states) captured at a position.

use super::*;
use serde_json::{Value, json};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"INKV0001";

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

impl Engine {
    /// Identifies the layout of the saved state: files only load into an engine with the same one.
    pub fn kv_signature(&self, model_id: &str) -> String {
        let rows: Vec<String> = self.slots.iter().map(|s| s.rows.iter().map(|r| r.1.to_string()).collect::<Vec<_>>().join(".")).collect();
        let blobs: usize = self.slots.iter().flat_map(|s| s.blobs.iter().map(|b| b.1)).sum();
        format!("{model_id}|{}|{}|{}", rows.join(","), blobs, self.hist_bytes)
    }

    fn row_bytes_total(&self) -> usize {
        self.slots.iter().flat_map(|s| s.rows.iter().map(|r| r.1)).sum()
    }

    /// The non-positional state at the current position.
    pub fn capture_ckpt(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for s in &self.slots {
            for &(ptr, n) in &s.blobs {
                let start = out.len();
                out.resize(start + n, 0u8);
                unsafe { result::memcpy_dtoh_async(&mut out[start..], ptr, self.stream.cu_stream()) }?;
            }
        }
        let start = out.len();
        out.resize(start + self.hist_bytes, 0u8);
        unsafe { result::memcpy_dtoh_async(&mut out[start..], self.hist_all, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// After a prefill with sampling the position already counts the sampled token: the state is still the one
    /// after the prompt (the rings and convolutions only change when the next token is processed).
    pub fn capture_ckpt_before_last(&self) -> Result<Vec<u8>> {
        self.capture_ckpt()
    }

    /// Restore a checkpoint taken at `pos` while the KV rows before it are still on the GPU.
    pub fn restore_state(&self, data: &[u8], pos: usize) -> Result<()> {
        self.restore_ckpt(data)?;
        self.set_pos(pos)
    }

    fn restore_ckpt(&self, data: &[u8]) -> Result<()> {
        let mut o = 0;
        for s in &self.slots {
            for &(ptr, n) in &s.blobs {
                unsafe { result::memcpy_htod_async(ptr, &data[o..o + n], self.stream.cu_stream()) }?;
                o += n;
            }
        }
        unsafe { result::memcpy_htod_async(self.hist_all, &data[o..o + self.hist_bytes], self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Copy the KV rows [0, lmax) of every positional stream to host memory, stream after stream.
    pub fn dump_rows(&self, lmax: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.row_bytes_total() * lmax);
        for s in &self.slots {
            for &(ptr, rb) in &s.rows {
                let start = out.len();
                out.resize(start + rb * lmax, 0u8);
                unsafe { result::memcpy_dtoh_async(&mut out[start..], ptr, self.stream.cu_stream()) }?;
            }
        }
        self.stream.synchronize()?;
        Ok(out)
    }

    /// Load the first `l` rows of every stream and the checkpoint at `l`; the engine is then at position `l`.
    pub fn load_entry(&self, e: &Entry, ckpt: usize) -> Result<()> {
        let (pos, off, len) = e.ckpts[ckpt];
        let mut f = std::fs::File::open(&e.path)?;
        let mut buf = vec![0u8; 64 << 20];
        let mut stream_off = e.rows_off;
        for s in &self.slots {
            for &(ptr, rb) in &s.rows {
                let total = rb * pos;
                f.seek(SeekFrom::Start(stream_off))?;
                let mut done = 0;
                while done < total {
                    let n = (total - done).min(buf.len());
                    f.read_exact(&mut buf[..n])?;
                    unsafe { result::memcpy_htod_async(ptr + done as u64, &buf[..n], self.stream.cu_stream()) }?;
                    self.stream.synchronize()?;
                    done += n;
                }
                stream_off += (rb * e.lmax) as u64;
            }
        }
        let mut data = vec![0u8; len];
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut data)?;
        self.restore_ckpt(&data)?;
        self.set_pos(pos)?;
        Ok(())
    }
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
