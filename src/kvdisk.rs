//! KV cache on disk: the state after a long prompt is saved, and a later prompt that starts with the same tokens
//! reloads it in a few seconds instead of prefilling again (books, documentation, codebases sent at every
//! session start).
//!
//! A file holds the tokens, the position-indexed KV rows [0, lmax) of the full-attention layers (shared by every
//! checkpoint) and one or more checkpoints: the state that is not indexed by position (the sliding-window rings,
//! the 8-bit recent ring of the mixed KV, the convolution states) captured at a position. Of each sliding-window
//! ring only the last window of positions is kept, so the size of a checkpoint does not depend on the prompt chunk.


use super::*;
pub use crate::kvfile::*;
use std::io::{Read, Seek, SeekFrom};

impl Engine {
    /// Identifies the layout of the saved state: files only load into an engine with the same one. The size of the
    /// checkpoints counts the sliding-window rings as `ring_keep` positions, not their length in VRAM (which grows
    /// with the prompt chunk), so a file loads whatever chunk the engine reads prompts with.
    pub fn kv_signature(&self, model_id: &str) -> String {
        let rows: Vec<String> = self.slots.iter().map(|s| s.rows.iter().map(|r| r.1.to_string()).collect::<Vec<_>>().join(".")).collect();
        format!("{model_id}|{}|{}|{}|r{}", rows.join(","), self.ckpt_bytes() - self.hist_bytes, self.hist_bytes, self.ring_keep())
    }

    fn row_bytes_total(&self) -> usize {
        self.slots.iter().flat_map(|s| s.rows.iter().map(|r| r.1)).sum()
    }

    /// Positions of each sliding-window ring a checkpoint keeps: the window, the most a later token reads.
    fn ring_keep(&self) -> usize {
        self.cfg.n_swa
    }

    /// Bytes of one checkpoint.
    pub fn ckpt_bytes(&self) -> usize {
        let keep = self.ring_keep();
        let blobs: usize = self.slots.iter().flat_map(|s| s.blobs.iter().map(|b| b.1)).sum();
        let rings: usize = self.slots.iter().flat_map(|s| s.rings.iter().map(|r| r.1 * keep)).sum();
        blobs + rings + self.hist_bytes
    }

    /// The ring rows of positions [fed - keep, fed) as runs of consecutive rows: (row in the ring, offset in the
    /// checkpoint's ring section, rows). Positions below 0 are left out (their bytes in the checkpoint are zero).
    fn ring_runs(fed: usize, keep: usize, cache_len: usize) -> Vec<(usize, usize, usize)> {
        let first = fed.saturating_sub(keep);
        let mut out = Vec::new();
        let mut p = first;
        while p < fed {
            let row = p % cache_len;
            let n = (fed - p).min(cache_len - row);
            out.push((row, keep - (fed - p), n));
            p += n;
        }
        out
    }

    /// The non-positional state after `fed` tokens: the 8-bit ring of the mixed KV and the convolution states
    /// whole, and the last positions of each sliding-window ring.
    pub fn capture_ckpt(&self, fed: usize) -> Result<Vec<u8>> {
        let keep = self.ring_keep();
        let mut out = Vec::with_capacity(self.ckpt_bytes());
        let cs = self.stream.cu_stream();
        for s in &self.slots {
            for &(ptr, n) in &s.blobs {
                let start = out.len();
                out.resize(start + n, 0u8);
                unsafe { result::memcpy_dtoh_async(&mut out[start..], ptr, cs) }?;
            }
            for &(ptr, rb) in &s.rings {
                let start = out.len();
                out.resize(start + rb * keep, 0u8);
                for (row, at, n) in Self::ring_runs(fed, keep, s.cache_len) {
                    let dst = &mut out[start + at * rb..start + (at + n) * rb];
                    unsafe { result::memcpy_dtoh_async(dst, ptr + (row * rb) as u64, cs) }?;
                }
            }
        }
        let start = out.len();
        out.resize(start + self.hist_bytes, 0u8);
        unsafe { result::memcpy_dtoh_async(&mut out[start..], self.hist_all, cs) }?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// After a prefill with sampling the position already counts the sampled token: the state is still the one
    /// after the prompt (the rings and convolutions only change when the next token is processed).
    pub fn capture_ckpt_before_last(&self, fed: usize) -> Result<Vec<u8>> {
        self.capture_ckpt(fed)
    }

    /// Restore a checkpoint taken at `pos` while the KV rows before it are still on the GPU.
    pub fn restore_state(&self, data: &[u8], pos: usize) -> Result<()> {
        self.restore_ckpt(data, pos)?;
        self.set_pos(pos)
    }

    /// Write back a checkpoint taken after `pos` tokens. The rest of each sliding-window ring is cleared: no later
    /// token reads it, and cleared rows cannot hold bytes that read as NaN.
    fn restore_ckpt(&self, data: &[u8], pos: usize) -> Result<()> {
        if data.len() != self.ckpt_bytes() {
            bail!("checkpoint of {} bytes, this engine expects {}", data.len(), self.ckpt_bytes());
        }
        let keep = self.ring_keep();
        let cs = self.stream.cu_stream();
        let mut o = 0;
        for s in &self.slots {
            for &(ptr, n) in &s.blobs {
                unsafe { result::memcpy_htod_async(ptr, &data[o..o + n], cs) }?;
                o += n;
            }
            for &(ptr, rb) in &s.rings {
                unsafe { result::memset_d8_async(ptr, 0, rb * s.cache_len, cs) }?;
                for (row, at, n) in Self::ring_runs(pos, keep, s.cache_len) {
                    let src = &data[o + at * rb..o + (at + n) * rb];
                    unsafe { result::memcpy_htod_async(ptr + (row * rb) as u64, src, cs) }?;
                }
                o += rb * keep;
            }
        }
        unsafe { result::memcpy_htod_async(self.hist_all, &data[o..o + self.hist_bytes], cs) }?;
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
        e.check(ckpt, &self.row_streams(), self.ckpt_bytes(), self.max_ctx)?;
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
        self.restore_ckpt(&data, pos)?;
        self.set_pos(pos)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Engine;

    /// Every position of [fed - keep, fed) once, at its ring row and at its place in the checkpoint.
    fn check(fed: usize, keep: usize, cache_len: usize) {
        let mut seen = vec![false; keep];
        for (row, at, n) in Engine::ring_runs(fed, keep, cache_len) {
            assert!(row + n <= cache_len, "run past the end of the ring");
            for i in 0..n {
                let p = fed - keep + at + i; // never below 0: runs start at max(fed - keep, 0)
                assert_eq!((row + i), p % cache_len);
                assert!(!seen[at + i]);
                seen[at + i] = true;
            }
        }
        let first = keep.saturating_sub(fed);
        assert!(seen[..first].iter().all(|s| !s), "positions below 0 are not copied");
        assert!(seen[first..].iter().all(|&s| s), "every kept position is copied");
    }

    #[test]
    fn ring_runs_cover_the_window() {
        for &cl in &[1536usize, 2048, 9216] {
            for &fed in &[0usize, 1, 100, 1023, 1024, 1025, 1535, 1536, 1537, 3000, 9216, 9217, 100_000] {
                check(fed, 1024, cl);
            }
        }
    }
}
