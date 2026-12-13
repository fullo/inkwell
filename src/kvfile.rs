//! File format of the KV cache on disk (see gpu::kvdisk): writing, indexing and evicting the files.
//! Plain Rust, shared by the CUDA and the Metal backend.
//!
//! Layout: magic, header length (u32), JSON header padded with spaces, token count (u32), tokens (u32 each), then
//! the position-indexed rows (stream after stream, `lmax` rows each), then the checkpoints.
//!
//! A file can be damaged (a crash while writing, a bad disk) or replaced by someone else: every length and offset
//! of the header is checked against the file at startup ([`read_entry`]) and against the engine before a load
//! ([`Entry::check`]). Files written since INKV0002 also carry checksums (XXH64) of the tokens, of every checkpoint
//! and of the rows each checkpoint needs, verified while the rows are read ([`RowCheck`]): a file that fails is
//! deleted and the prompt is read again instead.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Written by v0.7.4 and earlier: no checksums (loaded after the checks of the layout).
pub(crate) const MAGIC_V1: &[u8; 8] = b"INKV0001";
/// With checksums.
pub(crate) const MAGIC: &[u8; 8] = b"INKV0002";
/// Far more than any real header (about 100 bytes per checkpoint and stream).
const MAX_HEADER: usize = 16 << 20;
const SEED: u64 = 0x494E_4B56; // "INKV"

pub struct Ckpt {
    pub pos: usize,
    pub data: Vec<u8>,
    /// asked for by a client (cache_control), not taken automatically: a newer file of the same session carries it
    pub client: bool,
}

/// One file of the cache, as indexed at startup (tokens kept in memory for prefix matching).
pub struct Entry {
    pub path: PathBuf,
    pub tokens: Vec<u32>,
    pub lmax: usize,
    pub ckpts: Vec<(usize, u64, usize)>, // (position, offset, length)
    /// per checkpoint: asked for by a client (files written before this flag: none)
    pub client: Vec<bool>,
    pub rows_off: u64,
    /// bytes of one position summed over the streams (the rows section is `row_bytes * lmax`)
    pub row_bytes: usize,
    /// INKV0002: bytes of one position of each stream, and the checksums
    pub sums: Option<Sums>,
}

pub struct Sums {
    pub streams: Vec<usize>,
    /// per checkpoint (same order as `Entry::ckpts`)
    pub ckpt: Vec<u64>,
    /// per checkpoint, per stream: the rows [previous checkpoint position, this position) of that stream, where the
    /// checkpoints are taken in increasing position
    pub rows: Vec<Vec<u64>>,
}

/// Write a cache file. `streams`: bytes of one position of each stream, in the order of `rows`.
pub fn write_file(path: &Path, sig: &str, tokens: &[u32], lmax: usize, streams: &[usize], rows: &[u8], ckpts: &[Ckpt]) -> Result<()> {
    let row_bytes: usize = streams.iter().sum();
    if rows.len() != row_bytes * lmax {
        bail!("kv cache: {} bytes of rows, expected {} streams x {lmax} positions = {}", rows.len(), streams.len(), row_bytes * lmax);
    }
    if lmax > tokens.len() || ckpts.iter().any(|c| c.pos > lmax) {
        bail!("kv cache: checkpoint outside the {lmax} saved positions");
    }
    // checksums of the rows: one per segment between checkpoint positions, per stream, so a load of checkpoint i
    // verifies exactly the rows [0, pos_i) it reads and every byte is hashed once
    let mut order: Vec<usize> = (0..ckpts.len()).collect();
    order.sort_by_key(|&i| ckpts[i].pos);
    let mut seg = vec![Vec::new(); ckpts.len()];
    let mut prev = 0;
    for &i in &order {
        let p = ckpts[i].pos;
        let mut so = 0;
        seg[i] = streams
            .iter()
            .map(|&rb| {
                let h = xxh64(&rows[so + rb * prev..so + rb * p]);
                so += rb * lmax;
                h
            })
            .collect();
        prev = p;
    }
    let mut toks_le = Vec::with_capacity(4 * tokens.len());
    for t in tokens {
        toks_le.extend_from_slice(&t.to_le_bytes());
    }
    let header = |rows_off: u64, offs: &[u64]| {
        json!({
            "sig": sig,
            "lmax": lmax,
            "rows_off": rows_off,
            "streams": streams,
            "tokens_xxh64": xxh64(&toks_le),
            "ckpts": ckpts.iter().zip(offs).map(|(c, o)| json!([c.pos, o, c.data.len(), xxh64(&c.data), c.client as u8])).collect::<Vec<_>>(),
            "rows_xxh64": seg,
        })
    };
    // the JSON length must be known before the offsets: measure it with the largest offsets, then pad
    let probe = serde_json::to_vec(&header(u64::MAX, &vec![u64::MAX; ckpts.len()]))?.len();
    let pad = probe + 64;
    let rows_off = (8 + 4 + pad + 4 + toks_le.len()) as u64;
    let mut offs = Vec::new();
    let mut off = rows_off + rows.len() as u64;
    for c in ckpts {
        offs.push(off);
        off += c.data.len() as u64;
    }
    let mut hb = serde_json::to_vec(&header(rows_off, &offs))?;
    if hb.len() > pad {
        bail!("kv cache header overflow");
    }
    hb.resize(pad, b' ');

    let tmp = path.with_extension("tmp");
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
    f.write_all(MAGIC)?;
    f.write_all(&(pad as u32).to_le_bytes())?;
    f.write_all(&hb)?;
    f.write_all(&(tokens.len() as u32).to_le_bytes())?;
    f.write_all(&toks_le)?;
    f.write_all(rows)?;
    for c in ckpts {
        f.write_all(&c.data)?;
    }
    // on disk before the rename, so a crash leaves either the old state or the whole new file
    let f = f.into_inner().map_err(|e| e.into_error())?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        // the rename itself is durable once the directory is synced
        let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
    }
    Ok(())
}

fn u(head: &Value, k: &str) -> Result<u64> {
    head.get(k).and_then(Value::as_u64).with_context(|| format!("kv cache header: missing {k}"))
}

/// Index a file: `Ok(None)` when it belongs to another engine layout or is not a cache file, an error when it is
/// damaged. Nothing here allocates more than the file holds.
pub fn read_entry(path: &Path, sig: &str) -> Result<Option<Entry>> {
    let mut f = std::fs::File::open(path)?;
    let flen = f.metadata()?.len();
    let mut m = [0u8; 8];
    f.read_exact(&mut m)?;
    let v2 = match &m {
        x if x == MAGIC => true,
        x if x == MAGIC_V1 => false,
        _ => return Ok(None),
    };
    let mut l4 = [0u8; 4];
    f.read_exact(&mut l4)?;
    let pad = u32::from_le_bytes(l4) as usize;
    if pad > MAX_HEADER || (12 + pad) as u64 > flen {
        bail!("kv cache header of {pad} bytes in a file of {flen}");
    }
    let mut hb = vec![0u8; pad];
    f.read_exact(&mut hb)?;
    let head: Value = serde_json::from_slice(hb.trim_ascii_end())?;
    if head.get("sig").and_then(Value::as_str) != Some(sig) {
        return Ok(None);
    }
    f.read_exact(&mut l4)?;
    let n = u32::from_le_bytes(l4) as usize;
    let after_toks = (12 + pad + 4) as u64 + 4 * n as u64;
    if after_toks > flen {
        bail!("kv cache: {n} tokens do not fit in a file of {flen} bytes");
    }
    let mut tb = vec![0u8; 4 * n];
    f.read_exact(&mut tb)?;
    let tokens: Vec<u32> = tb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    let lmax = usize::try_from(u(&head, "lmax")?)?;
    let rows_off = u(&head, "rows_off")?;
    if lmax == 0 || lmax > n {
        bail!("kv cache: {lmax} saved positions for {n} tokens");
    }
    if rows_off != after_toks {
        bail!("kv cache: rows at {rows_off}, the tokens end at {after_toks}");
    }
    let arr = head.get("ckpts").and_then(Value::as_array).context("kv cache header: missing ckpts")?;
    if arr.is_empty() {
        bail!("kv cache: no checkpoint");
    }
    let mut ckpts = Vec::new();
    let mut client = Vec::new();
    let mut ck_sums = Vec::new();
    for c in arr {
        let g = |i: usize| c.get(i).and_then(Value::as_u64).context("kv cache header: bad checkpoint");
        let (pos, off, len) = (usize::try_from(g(0)?)?, g(1)?, usize::try_from(g(2)?)?);
        if pos > lmax {
            bail!("kv cache: checkpoint at {pos}, outside the {lmax} saved positions");
        }
        ckpts.push((pos, off, len));
        client.push(c.get(4).and_then(Value::as_u64) == Some(1));
        if v2 {
            ck_sums.push(g(3)?);
        }
    }
    // the checkpoints follow the rows one after the other and end the file
    let rows_len = ckpts[0].1.checked_sub(rows_off).context("kv cache: checkpoint before the rows")?;
    if rows_len % lmax as u64 != 0 {
        bail!("kv cache: {rows_len} bytes of rows are not {lmax} whole positions");
    }
    let mut end = ckpts[0].1;
    for &(_, off, len) in &ckpts {
        if off != end {
            bail!("kv cache: checkpoint at byte {off}, expected {end}");
        }
        end = off.checked_add(len as u64).context("kv cache: checkpoint length overflows")?;
    }
    if end != flen {
        bail!("kv cache: the checkpoints end at {end}, the file has {flen} bytes");
    }
    let row_bytes = usize::try_from(rows_len / lmax as u64)?;
    let sums = if v2 {
        let streams: Vec<usize> = head
            .get("streams")
            .and_then(Value::as_array)
            .context("kv cache header: missing streams")?
            .iter()
            .map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()).context("kv cache header: bad stream"))
            .collect::<Result<_>>()?;
        if streams.iter().try_fold(0usize, |a, &b| a.checked_add(b)) != Some(row_bytes) {
            bail!("kv cache: streams of {streams:?} bytes, the rows hold {row_bytes} per position");
        }
        let rows: Vec<Vec<u64>> = head
            .get("rows_xxh64")
            .and_then(Value::as_array)
            .context("kv cache header: missing rows_xxh64")?
            .iter()
            .map(|s| s.as_array().map(|a| a.iter().filter_map(Value::as_u64).collect::<Vec<_>>()).unwrap_or_default())
            .collect();
        if rows.len() != ckpts.len() || rows.iter().any(|s| s.len() != streams.len()) {
            bail!("kv cache: checksums of the rows do not match the checkpoints and streams");
        }
        if xxh64(&tb) != u(&head, "tokens_xxh64")? {
            bail!("kv cache: checksum of the tokens does not match");
        }
        Some(Sums { streams, ckpt: ck_sums, rows })
    } else {
        None
    };
    Ok(Some(Entry { path: path.to_path_buf(), tokens, lmax, ckpts, client, rows_off, row_bytes, sums }))
}

impl Entry {
    /// The bytes of checkpoint `ckpt`, verified against its checksum when the file has one.
    pub fn read_ckpt(&self, ckpt: usize) -> Result<Vec<u8>> {
        use std::io::{Seek, SeekFrom};
        let &(_, off, len) = self.ckpts.get(ckpt).context("kv cache: no such checkpoint")?;
        let mut f = std::fs::File::open(&self.path)?;
        f.seek(SeekFrom::Start(off))?;
        let mut data = vec![0u8; len];
        f.read_exact(&mut data)?;
        if let Some(s) = &self.sums
            && xxh64(&data) != s.ckpt[ckpt]
        {
            bail!("kv cache: checksum of checkpoint {ckpt} does not match");
        }
        Ok(data)
    }

    /// Before loading checkpoint `ckpt` into an engine with these position-indexed streams, this checkpoint size
    /// and this context: the file must have been written by the same layout (the signature already says so; this
    /// also stops a file that lies about it).
    pub fn check(&self, ckpt: usize, streams: &[usize], ckpt_len: usize, max_ctx: usize) -> Result<()> {
        let &(pos, _, len) = self.ckpts.get(ckpt).context("kv cache: no such checkpoint")?;
        if pos > max_ctx {
            bail!("saved prompt of {pos} tokens is longer than the context ({max_ctx})");
        }
        if streams.iter().sum::<usize>() != self.row_bytes {
            bail!("kv cache: {} bytes per position in the file, this engine has {}", self.row_bytes, streams.iter().sum::<usize>());
        }
        if let Some(s) = &self.sums
            && s.streams != streams
        {
            bail!("kv cache: streams {:?} in the file, this engine has {streams:?}", s.streams);
        }
        if len != ckpt_len {
            bail!("checkpoint of {len} bytes, this engine expects {ckpt_len}");
        }
        Ok(())
    }

    /// The checker of the rows a load of checkpoint `ckpt` reads (stream after stream, rows [0, pos) of each):
    /// `None` for files without checksums.
    pub fn row_check(&self, ckpt: usize) -> Option<RowCheck> {
        let s = self.sums.as_ref()?;
        let pos = self.ckpts[ckpt].0;
        // the checkpoints at or before pos, in increasing position: their segments cover [0, pos)
        let mut below: Vec<usize> = (0..self.ckpts.len()).filter(|&i| self.ckpts[i].0 <= pos).collect();
        below.sort_by_key(|&i| self.ckpts[i].0);
        let mut parts = Vec::new();
        for (si, &rb) in s.streams.iter().enumerate() {
            let mut prev = 0;
            for &i in &below {
                let p = self.ckpts[i].0;
                parts.push((rb * (p - prev), s.rows[i][si]));
                prev = p;
            }
        }
        Some(RowCheck { parts, at: 0, h: Xxh64::new(SEED_ROWS), left: None, ckpt_sum: s.ckpt[ckpt] })
    }
}

/// Seed of the row checksums: the same as [`xxh64`], kept apart so the two are not confused.
const SEED_ROWS: u64 = SEED;

/// Verifies the rows of a load as they are read, in pieces of any size.
pub struct RowCheck {
    /// (bytes, expected checksum) of every segment, in reading order
    parts: Vec<(usize, u64)>,
    at: usize,
    h: Xxh64,
    left: Option<usize>,
    ckpt_sum: u64,
}

impl RowCheck {
    pub fn feed(&mut self, mut b: &[u8]) -> Result<()> {
        while !b.is_empty() {
            let Some(&(n, want)) = self.parts.get(self.at) else { bail!("kv cache: more rows read than checked") };
            let left = self.left.get_or_insert(n);
            let k = (*left).min(b.len());
            self.h.update(&b[..k]);
            *left -= k;
            b = &b[k..];
            if *left == 0 {
                let got = std::mem::replace(&mut self.h, Xxh64::new(SEED_ROWS)).digest();
                if got != want {
                    bail!("kv cache: checksum of the rows does not match (segment {})", self.at);
                }
                self.at += 1;
                self.left = None;
            }
        }
        Ok(())
    }
    /// Empty segments (two checkpoints at the same position) need no bytes.
    fn skip_empty(&mut self) -> Result<()> {
        while let Some(&(0, want)) = self.parts.get(self.at) {
            if Xxh64::new(SEED_ROWS).digest() != want {
                bail!("kv cache: checksum of the rows does not match (segment {})", self.at);
            }
            self.at += 1;
        }
        Ok(())
    }
    /// After the rows: every segment seen, and the checkpoint data matches.
    pub fn finish(mut self, ckpt: &[u8]) -> Result<()> {
        self.skip_empty()?;
        if self.at != self.parts.len() {
            bail!("kv cache: {} of {} row segments read", self.at, self.parts.len());
        }
        if xxh64(ckpt) != self.ckpt_sum {
            bail!("kv cache: checksum of the checkpoint does not match");
        }
        Ok(())
    }
}

/// All the usable files of a directory. A damaged file is deleted (it would fail again at every start).
pub fn scan(dir: &Path, sig: &str) -> Vec<Entry> {
    let mut v = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) == Some("inkv") {
                match read_entry(&p, sig) {
                    Ok(Some(en)) => v.push(en),
                    Ok(None) => {}
                    Err(err) => {
                        eprintln!("disk KV cache: {} is damaged ({err:#}), deleted", p.display());
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
        }
    }
    v
}

/// A `.tmp` file older than this was left by a write that never ended (a crash, a power cut, a killed server).
const STALE_TMP: std::time::Duration = std::time::Duration::from_secs(600);

/// Remove the least recently used files until the directory holds at most `max_bytes`, and the `.tmp` files that
/// writes interrupted long ago left behind (they were never counted nor deleted before).
pub fn evict(dir: &Path, max_bytes: u64) {
    let now = std::time::SystemTime::now();
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        let Ok(m) = e.metadata() else { continue };
        match p.extension().and_then(|x| x.to_str()) {
            Some("inkv") => {
                if let Ok(t) = m.accessed().or_else(|_| m.modified()) {
                    files.push((t, m.len(), p));
                }
            }
            Some("tmp") => {
                if m.modified().ok().and_then(|t| now.duration_since(t).ok()).is_some_and(|age| age > STALE_TMP) {
                    let _ = std::fs::remove_file(&p);
                }
            }
            _ => {}
        }
    }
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

/// XXH64 of a whole buffer.
pub fn xxh64(b: &[u8]) -> u64 {
    let mut h = Xxh64::new(SEED);
    h.update(b);
    h.digest()
}

const P1: u64 = 0x9E37_79B1_85EB_CA87;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const P3: u64 = 0x1656_67B1_9E37_79F9;
const P4: u64 = 0x85EB_CA77_C2B2_AE63;
const P5: u64 = 0x27D4_EB2F_1656_67C5;

/// XXH64 (Yann Collet's xxHash, 64-bit), streaming: not cryptographic, it finds damage, not a forged file whose
/// author also rewrote the checksums; at about 10 GB/s it costs a fraction of the disk read.
pub struct Xxh64 {
    v: [u64; 4],
    buf: [u8; 32],
    nbuf: usize,
    total: u64,
    seed: u64,
}

#[inline(always)]
fn round(acc: u64, x: u64) -> u64 {
    acc.wrapping_add(x.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1)
}

#[inline(always)]
fn rd64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

impl Xxh64 {
    pub fn new(seed: u64) -> Self {
        Self {
            v: [seed.wrapping_add(P1).wrapping_add(P2), seed.wrapping_add(P2), seed, seed.wrapping_sub(P1)],
            buf: [0; 32],
            nbuf: 0,
            total: 0,
            seed,
        }
    }

    pub fn update(&mut self, mut b: &[u8]) {
        self.total += b.len() as u64;
        if self.nbuf > 0 {
            let k = (32 - self.nbuf).min(b.len());
            self.buf[self.nbuf..self.nbuf + k].copy_from_slice(&b[..k]);
            self.nbuf += k;
            b = &b[k..];
            if self.nbuf < 32 {
                return;
            }
            let s = self.buf;
            self.stripe(&s);
            self.nbuf = 0;
        }
        let mut chunks = b.chunks_exact(32);
        for c in &mut chunks {
            self.stripe(c);
        }
        let r = chunks.remainder();
        self.buf[..r.len()].copy_from_slice(r);
        self.nbuf = r.len();
    }

    #[inline(always)]
    fn stripe(&mut self, c: &[u8]) {
        self.v[0] = round(self.v[0], rd64(&c[0..]));
        self.v[1] = round(self.v[1], rd64(&c[8..]));
        self.v[2] = round(self.v[2], rd64(&c[16..]));
        self.v[3] = round(self.v[3], rd64(&c[24..]));
    }

    pub fn digest(&self) -> u64 {
        let mut h = if self.total >= 32 {
            let [a, b, c, d] = self.v;
            let mut h = a.rotate_left(1).wrapping_add(b.rotate_left(7)).wrapping_add(c.rotate_left(12)).wrapping_add(d.rotate_left(18));
            for x in self.v {
                h = (h ^ round(0, x)).wrapping_mul(P1).wrapping_add(P4);
            }
            h
        } else {
            self.seed.wrapping_add(P5)
        };
        h = h.wrapping_add(self.total);
        let mut t = &self.buf[..self.nbuf];
        while t.len() >= 8 {
            h = (h ^ round(0, rd64(t))).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
            t = &t[8..];
        }
        if t.len() >= 4 {
            h = (h ^ (u32::from_le_bytes(t[..4].try_into().unwrap()) as u64).wrapping_mul(P1)).rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
            t = &t[4..];
        }
        for &x in t {
            h = (h ^ (x as u64).wrapping_mul(P5)).rotate_left(11).wrapping_mul(P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(P2);
        h ^= h >> 29;
        h = h.wrapping_mul(P3);
        h ^ (h >> 32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xxh(b: &[u8], seed: u64) -> u64 {
        let mut h = Xxh64::new(seed);
        h.update(b);
        h.digest()
    }

    #[test]
    fn xxh64_reference_values() {
        // values of the reference implementation (xxhsum -H64, python xxhash)
        assert_eq!(xxh(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh(b"abc", 0), 0x44BC_2CF5_AD77_0999);
        assert_eq!(xxh(b"Nobody inspects the spammish repetition", 0), 0xFBCE_A83C_8A37_8BF1);
        // the same in pieces of every size
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        let whole = xxh(&data, 5);
        for step in [1, 3, 7, 31, 32, 33, 100] {
            let mut h = Xxh64::new(5);
            for c in data.chunks(step) {
                h.update(c);
            }
            assert_eq!(h.digest(), whole, "pieces of {step}");
        }
    }

    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn tmpdir(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("inkwell-kvtest-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    const STREAMS: [usize; 3] = [8, 4, 12];
    const LMAX: usize = 10;

    /// A file of 10 positions, 3 streams and checkpoints at 4 and 9 (written out of order).
    fn sample(dir: &Path) -> PathBuf {
        let rb: usize = STREAMS.iter().sum();
        let rows: Vec<u8> = (0..rb * LMAX).map(|i| (i * 13 % 251) as u8).collect();
        let ckpts = [Ckpt { pos: 9, data: vec![9; 40], client: false }, Ckpt { pos: 4, data: vec![4; 40], client: true }];
        let toks: Vec<u32> = (100..110).collect();
        let p = dir.join("a.inkv");
        write_file(&p, "sig", &toks, LMAX, &STREAMS, &rows, &ckpts).unwrap();
        p
    }

    /// Reads the rows of checkpoint `ci` as a backend does (stream after stream, [0, pos) of each), in pieces of 5.
    fn load(e: &Entry, ci: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        use std::io::{Seek, SeekFrom};
        e.check(ci, &STREAMS, 40, 64)?;
        let (pos, off, len) = e.ckpts[ci];
        let mut chk = e.row_check(ci);
        let mut f = std::fs::File::open(&e.path)?;
        let mut so = e.rows_off;
        let mut rows = Vec::new();
        for rb in STREAMS {
            f.seek(SeekFrom::Start(so))?;
            let mut b = vec![0u8; rb * pos];
            f.read_exact(&mut b)?;
            if let Some(c) = &mut chk {
                for piece in b.chunks(5) {
                    c.feed(piece)?;
                }
            }
            rows.extend_from_slice(&b);
            so += (rb * e.lmax) as u64;
        }
        let mut data = vec![0u8; len];
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(&mut data)?;
        if let Some(c) = chk {
            c.finish(&data)?;
        }
        Ok((rows, data))
    }

    #[test]
    fn write_read_load() {
        let d = tmpdir("ok");
        let p = sample(&d.0);
        let e = read_entry(&p, "sig").unwrap().unwrap();
        assert_eq!((e.lmax, e.row_bytes, e.tokens[0]), (LMAX, 24, 100));
        assert!(read_entry(&p, "other").unwrap().is_none());
        for ci in 0..2 {
            let (rows, data) = load(&e, ci).unwrap();
            let pos = e.ckpts[ci].0;
            assert_eq!(data, vec![pos as u8; 40]);
            assert_eq!(rows.len(), 24 * pos);
        }
        // the engine side
        assert!(e.check(0, &[8, 4, 12], 41, 64).is_err());
        assert!(e.check(0, &[12, 4, 8], 40, 64).is_err());
        assert!(e.check(0, &STREAMS, 40, 5).is_err()); // checkpoint 0 is at 9
        assert!(!p.with_extension("tmp").exists());
    }

    #[test]
    fn client_checkpoints_are_flagged_and_readable() {
        let d = tmpdir("client");
        let e = read_entry(&sample(&d.0), "sig").unwrap().unwrap();
        let at4 = e.ckpts.iter().position(|c| c.0 == 4).unwrap();
        let at9 = e.ckpts.iter().position(|c| c.0 == 9).unwrap();
        assert!(e.client[at4] && !e.client[at9]);
        assert_eq!(e.read_ckpt(at4).unwrap(), vec![4u8; 40]);
        assert_eq!(e.read_ckpt(at9).unwrap(), vec![9u8; 40]);
    }

    #[test]
    fn every_flipped_byte_is_caught() {
        let d = tmpdir("flip");
        let p = sample(&d.0);
        let good = std::fs::read(&p).unwrap();
        let e0 = read_entry(&p, "sig").unwrap().unwrap();
        let hdr_end = 12 + u32::from_le_bytes(good[8..12].try_into().unwrap()) as usize;
        let rows_end = e0.ckpts.iter().map(|c| c.1).min().unwrap() as usize;
        for i in 0..good.len() {
            // spaces of the JSON padding and the rows past the last checkpoint position are never read
            if i >= 12 && i < hdr_end && good[i] == b' ' {
                continue;
            }
            if i >= e0.rows_off as usize && i < rows_end {
                let within = i - e0.rows_off as usize;
                let (mut so, mut unread) = (0, false);
                for rb in STREAMS {
                    if within >= so && within < so + rb * LMAX {
                        unread = (within - so) / rb >= 9;
                    }
                    so += rb * LMAX;
                }
                if unread {
                    continue;
                }
            }
            let mut b = good.clone();
            b[i] ^= 0x41;
            std::fs::write(&p, &b).unwrap();
            let r = read_entry(&p, "sig");
            let caught = match r {
                Err(_) | Ok(None) => true,
                Ok(Some(e)) => (0..e.ckpts.len()).any(|ci| load(&e, ci).is_err()),
            };
            assert!(caught, "byte {i} changed and nothing noticed");
        }
    }

    #[test]
    fn truncated_and_lying_headers() {
        let d = tmpdir("trunc");
        let p = sample(&d.0);
        let good = std::fs::read(&p).unwrap();
        for n in [0, 7, 11, 13, 200, good.len() - 1] {
            std::fs::write(&p, &good[..n]).unwrap();
            assert!(!matches!(read_entry(&p, "sig"), Ok(Some(_))), "accepted a file cut at {n}");
        }
        // a header length of 4 GB in a small file
        let mut b = good.clone();
        b[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&p, &b).unwrap();
        assert!(read_entry(&p, "sig").is_err());
        // scan deletes a damaged file and keeps a good one
        std::fs::write(&p, &good[..good.len() - 3]).unwrap();
        let q = sample(&d.0).with_file_name("b.inkv");
        std::fs::write(&q, &good).unwrap();
        std::fs::write(&p, &good[..good.len() - 3]).unwrap();
        let v = scan(&d.0, "sig");
        assert_eq!(v.len(), 1);
        assert!(!p.exists() && q.exists());
    }

    #[test]
    fn version_1_files_still_load() {
        // the v0.7.4 layout, written by hand: no streams, no checksums
        let d = tmpdir("v1");
        let rows = vec![7u8; 24 * LMAX];
        let ck = vec![3u8; 40];
        let toks: Vec<u32> = (0..LMAX as u32).collect();
        let mut hb = Vec::new();
        let pad = 200;
        let rows_off = 8 + 4 + pad + 4 + 4 * LMAX;
        let head = json!({"sig": "sig", "lmax": LMAX, "ckpts": [[6, rows_off + rows.len(), 40]], "rows_off": rows_off});
        hb.extend_from_slice(&serde_json::to_vec(&head).unwrap());
        hb.resize(pad, b' ');
        let mut b = MAGIC_V1.to_vec();
        b.extend_from_slice(&(pad as u32).to_le_bytes());
        b.extend_from_slice(&hb);
        b.extend_from_slice(&(LMAX as u32).to_le_bytes());
        toks.iter().for_each(|t| b.extend_from_slice(&t.to_le_bytes()));
        b.extend_from_slice(&rows);
        b.extend_from_slice(&ck);
        let p = d.0.join("v1.inkv");
        std::fs::write(&p, &b).unwrap();
        let e = read_entry(&p, "sig").unwrap().unwrap();
        assert!(e.sums.is_none() && e.row_check(0).is_none());
        let (r, data) = load(&e, 0).unwrap();
        assert_eq!((r.len(), data), (24 * 6, ck));
    }

    /// Speed of the checksum: `cargo test --release -- --ignored xxh64_speed --nocapture`.
    #[test]
    #[ignore]
    fn xxh64_speed() {
        let b = vec![0x5Au8; 1 << 30];
        let t = std::time::Instant::now();
        let mut s = 0;
        for _ in 0..3 {
            s ^= xxh64(&b);
        }
        let dt = t.elapsed().as_secs_f64();
        println!("xxh64: {:.1} GB/s ({s:x})", 3.0 * b.len() as f64 / dt / 1e9);
    }

    #[test]
    fn stale_tmp_files_are_removed() {
        let d = std::env::temp_dir().join(format!("inkwell-kv-tmp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let old = d.join("x.tmp");
        let f = std::fs::File::create(&old).unwrap();
        f.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(3600)).unwrap();
        drop(f);
        let fresh = d.join("y.tmp");
        std::fs::write(&fresh, b"being written").unwrap();
        evict(&d, u64::MAX);
        assert!(!old.exists() && fresh.exists(), "an old .tmp is removed, one being written is kept");
        let _ = std::fs::remove_dir_all(&d);
    }

}
