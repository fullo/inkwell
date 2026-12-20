//! KV cache on disk: the state after a long prompt is saved, and a later prompt that starts with the same tokens
//! reloads it in a few seconds instead of prefilling again (books, documentation, codebases sent at every
//! session start).
//!
//! A file holds the tokens, the position-indexed KV rows [0, lmax) of the full-attention layers (shared by every
//! checkpoint) and one or more checkpoints: the state that is not indexed by position (the sliding-window rings,
//! the 8-bit recent ring of the mixed KV, the convolution states) captured at a position.


use super::*;
pub use crate::kvfile::*;
use std::io::{Read, Seek, SeekFrom};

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

    /// Bytes of one position of every position-indexed stream, in the order of `dump_rows`.
    pub fn row_streams(&self) -> Vec<usize> {
        self.slots.iter().flat_map(|s| s.rows.iter().map(|r| r.1)).collect()
    }

    /// Load the first `l` rows of every stream and the checkpoint at `l`; the engine is then at position `l`.
    /// The file is checked against this engine first, and its checksums while it is read: on an error the state
    /// of the engine is undefined (the caller resets it).
    pub fn load_entry(&self, e: &Entry, ckpt: usize) -> Result<()> {
        let blobs: usize = self.slots.iter().flat_map(|s| s.blobs.iter().map(|b| b.1)).sum();
        e.check(ckpt, &self.row_streams(), blobs + self.hist_bytes, self.max_ctx)?;
        let (pos, off, len) = e.ckpts[ckpt];
        // the rows [0, pos) are written below: no elastic expert place may stay there
        self.kv_reach(pos)?;
        let mut chk = e.row_check(ckpt);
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
                    if let Some(c) = &mut chk {
                        c.feed(&buf[..n])?;
                    }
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
        if let Some(c) = chk {
            c.finish(&data)?;
        }
        self.restore_ckpt(&data)?;
        self.set_pos(pos)?;
        Ok(())
    }
}
