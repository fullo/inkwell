//! Read-only GGUF v3 parser backed by a memory map.
//! The model file is opened read-only and never modified.

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ4_NL,
    NVFP4,
    Q2_0,
    IQ1_S,
    IQ4_XS,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            30 => Self::BF16,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            22 => Self::IQ2_S,
            18 => Self::IQ3_XXS,
            20 => Self::IQ4_NL,
            // ggml type 40: NVFP4 in recent llama.cpp (block of 64 e2m1 values with
            // fp8 e4m3 sub-block scales). Layout to be confirmed against the reference.
            40 => Self::NVFP4,
            // Unsloth's llama.cpp: 64 values in 18 bytes, f16 scale + 2-bit codes {-1, 0, 1, 2}
            42 => Self::Q2_0,
            19 => Self::IQ1_S,
            23 => Self::IQ4_XS,
            o => Self::Other(o),
        }
    }

    /// (elements per block, bytes per block)
    pub fn block(&self) -> Option<(usize, usize)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::IQ2_XXS => (256, 66),
            Self::IQ2_XS => (256, 74),
            Self::IQ2_S => (256, 82),
            Self::IQ3_XXS => (256, 98),
            Self::IQ4_NL => (32, 18),
            Self::NVFP4 => (64, 36),
            Self::Q2_0 => (64, 18),
            Self::IQ1_S => (256, 50),
            Self::IQ4_XS => (256, 136),
            Self::Other(_) => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F(v) => Some(*v),
            Value::U(v) => Some(*v as f64),
            Value::I(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub raw_type: u32,
    /// absolute byte offset in the file
    pub offset: usize,
    /// size in bytes (derived from the next tensor's offset for unknown types)
    pub size: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

pub struct Gguf {
    pub mmap: Mmap,
    pub version: u32,
    pub kv: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub data_offset: usize,
}

/// Limits on what a header may declare. They are far above the largest real file (Inkling-2-Mini: 780 tensors, a
/// vocabulary of about 200,000 strings) and keep a hostile header from asking for huge allocations or deep recursion.
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KV: u64 = 1 << 20;
const MAX_ARRAY: u64 = 1 << 26;
/// An array of arrays of arrays is the deepest shape accepted.
const MAX_NESTING: u32 = 3;
/// ggml tensors have at most 4 dimensions (GGML_MAX_DIMS).
const MAX_DIMS: u32 = 4;
const MAX_ALIGN: u64 = 1 << 20;

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn left(&self) -> usize {
        self.b.len() - self.p
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        // `n` comes from the file: compare with what is left, never compute `p + n` first (it could overflow)
        if n > self.left() {
            bail!("unexpected end of GGUF header at byte {} (wants {n} more bytes, {} left)", self.p, self.left());
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    /// A count read from the file, refused when larger than `max` or than the elements of at least `min_size`
    /// bytes that the rest of the header could hold.
    fn count(&mut self, what: &str, max: u64, min_size: usize) -> Result<usize> {
        let n = self.u64()?;
        if n > max || n > (self.left() / min_size.max(1)) as u64 {
            bail!("GGUF header declares {n} {what}: more than the file can hold (limit {max})");
        }
        Ok(n as usize)
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > self.left() as u64 {
            bail!("GGUF string of {n} bytes at byte {}: past the end of the file", self.p);
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
    fn value(&mut self, t: u32, depth: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U(self.u8()? as u64),
            1 => Value::I(self.u8()? as i8 as i64),
            2 => Value::U(self.u16()? as u64),
            3 => Value::I(self.u16()? as i16 as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_bits(self.u32()?) as f64),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.str()?),
            9 => {
                if depth >= MAX_NESTING {
                    bail!("GGUF arrays nested more than {MAX_NESTING} deep");
                }
                let at = self.u32()?;
                let n = self.count("array elements", MAX_ARRAY, value_min_size(at)?)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(at, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_bits(self.u64()?)),
            _ => bail!("unknown GGUF value type {t}"),
        })
    }
}

/// The fewest bytes a value of type `t` takes in the file (a string or an array holds at least its length).
fn value_min_size(t: u32) -> Result<usize> {
    Ok(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 | 10..=12 => 8,
        9 => 12,
        _ => bail!("unknown GGUF value type {t}"),
    })
}

/// What the header says, checked against the file: every tensor lies inside the data section, is aligned, does not
/// overlap another one, and has the size its dimensions and type give.
pub struct Header {
    pub version: u32,
    pub kv: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub data_offset: usize,
}

/// Parse and validate a GGUF file held in memory. Any malformed or hostile input gives an error, never a panic.
pub fn parse(b: &[u8]) -> Result<Header> {
    let mut c = Cursor { b, p: 0 };
    if c.take(4)? != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = c.u32()?;
    // version 1 used 32-bit counts; a big-endian file shows a byte-swapped version
    if !(2..=3).contains(&version) {
        bail!("GGUF version {version} is not supported (only 2 and 3)");
    }
    let n_tensors = c.count("tensors", MAX_TENSORS, 8 + 4 + 4 + 8)?;
    let n_kv = c.count("metadata keys", MAX_KV, 8 + 4 + 1)?;
    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let k = c.str()?;
        let t = c.u32()?;
        let v = c.value(t, 0)?;
        if kv.insert(k.clone(), v).is_some() {
            bail!("GGUF metadata key {k:?} appears twice");
        }
    }
    let mut order = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = c.str()?;
        let nd = c.u32()?;
        if nd == 0 || nd > MAX_DIMS {
            bail!("tensor {name:?}: {nd} dimensions (1 to {MAX_DIMS} allowed)");
        }
        let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
        let raw_type = c.u32()?;
        let off = c.u64()?;
        order.push((name, dims, raw_type, off));
    }
    let align = match kv.get("general.alignment") {
        None => 32,
        Some(v) => v.as_u64().context("general.alignment is not an unsigned integer")?,
    };
    if align == 0 || !align.is_power_of_two() || align > MAX_ALIGN {
        bail!("general.alignment {align} must be a power of two between 1 and {MAX_ALIGN}");
    }
    let align = align as usize;
    let data_offset = c.p.div_ceil(align).checked_mul(align).context("data offset overflows")?;
    if data_offset > b.len() {
        bail!("GGUF data section starts at {data_offset}, past the end of the file ({} bytes)", b.len());
    }
    let total_data = (b.len() - data_offset) as u64;

    // sizes: known types from the block layout, unknown ones from the offset of the next tensor
    let mut by_off: Vec<u64> = order.iter().map(|o| o.3).collect();
    by_off.sort_unstable();
    let mut tensors = BTreeMap::new();
    let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(order.len());
    for (name, dims, raw_type, off) in order {
        let ty = GgmlType::from_u32(raw_type);
        let n = dims
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .filter(|&n| n <= i64::MAX as u64)
            .with_context(|| format!("tensor {name:?}: element count of {dims:?} overflows"))?;
        if off % align as u64 != 0 {
            bail!("tensor {name:?}: offset {off} is not a multiple of the alignment {align}");
        }
        if off > total_data {
            bail!("tensor {name:?}: offset {off} is past the end of the data ({total_data} bytes)");
        }
        let size = match ty.block() {
            Some((be, bb)) => {
                if dims[0] % be as u64 != 0 {
                    bail!("tensor {name:?}: row of {} elements is not a whole number of {be}-element blocks", dims[0]);
                }
                (n / be as u64).checked_mul(bb as u64).with_context(|| format!("tensor {name:?}: size overflows"))?
            }
            None => {
                let i = by_off.partition_point(|&o| o <= off);
                by_off.get(i).copied().unwrap_or(total_data) - off
            }
        };
        let end = off.checked_add(size).filter(|&e| e <= total_data).with_context(|| {
            format!("tensor {name:?}: {size} bytes at offset {off} go past the end of the data ({total_data} bytes)")
        })?;
        spans.push((off, end, name.clone()));
        let info = TensorInfo {
            name: name.clone(),
            dims,
            ty,
            raw_type,
            // both fit: off + size <= total_data and data_offset + total_data == file length
            offset: data_offset + off as usize,
            size: size as usize,
        };
        if tensors.insert(name.clone(), info).is_some() {
            bail!("tensor {name:?} appears twice");
        }
    }
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            bail!("tensors {:?} and {:?} overlap", w[0].2, w[1].2);
        }
    }
    Ok(Header { version, kv, tensors, data_offset })
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the file is opened read-only and we never write through the map.
        let mmap = unsafe { Mmap::map(&file)? };
        let h = parse(&mmap).with_context(|| format!("invalid GGUF file {}", path.display()))?;
        Ok(Self { mmap, version: h.version, kv: h.kv, tensors: h.tensors, data_offset: h.data_offset })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.mmap[t.offset..t.offset + t.size]
    }

    pub fn u(&self, key: &str) -> Result<u64> {
        self.kv
            .get(key)
            .and_then(|v| v.as_u64())
            .with_context(|| format!("missing kv {key}"))
    }
    pub fn f(&self, key: &str) -> Result<f64> {
        self.kv
            .get(key)
            .and_then(|v| v.as_f64())
            .with_context(|| format!("missing kv {key}"))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Builds small GGUF files by hand, valid or broken on purpose.
    pub(crate) struct Builder {
        pub version: u32,
        pub kv: Vec<(String, u32, Vec<u8>)>,
        pub tensors: Vec<(String, Vec<u64>, u32, u64)>,
        pub n_tensors: Option<u64>,
        pub n_kv: Option<u64>,
        pub data: Vec<u8>,
        pub align: usize,
    }

    fn s(v: &str) -> Vec<u8> {
        let mut b = (v.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(v.as_bytes());
        b
    }

    impl Builder {
        /// Two tensors: an f32 [8] and a Q8_0 [32, 2] (2 blocks of 34 bytes), aligned to 32.
        pub(crate) fn valid() -> Self {
            let mut arr = 8u32.to_le_bytes().to_vec(); // array of strings
            arr.extend_from_slice(&3u64.to_le_bytes());
            for t in ["a", "bb", "ccc"] {
                arr.extend(s(t));
            }
            Builder {
                version: 3,
                kv: vec![
                    ("general.name".into(), 8, s("tiny")),
                    ("general.alignment".into(), 4, 32u32.to_le_bytes().to_vec()),
                    ("tokenizer.ggml.tokens".into(), 9, arr),
                ],
                tensors: vec![("a".into(), vec![8], 0, 0), ("b".into(), vec![32, 2], 8, 32)],
                n_tensors: None,
                n_kv: None,
                data: (0..32 + 68).map(|i| i as u8).collect(),
                align: 32,
            }
        }
        pub(crate) fn bytes(&self) -> Vec<u8> {
            let mut b = b"GGUF".to_vec();
            b.extend_from_slice(&self.version.to_le_bytes());
            b.extend_from_slice(&self.n_tensors.unwrap_or(self.tensors.len() as u64).to_le_bytes());
            b.extend_from_slice(&self.n_kv.unwrap_or(self.kv.len() as u64).to_le_bytes());
            for (k, t, v) in &self.kv {
                b.extend(s(k));
                b.extend_from_slice(&t.to_le_bytes());
                b.extend_from_slice(v);
            }
            for (name, dims, ty, off) in &self.tensors {
                b.extend(s(name));
                b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    b.extend_from_slice(&d.to_le_bytes());
                }
                b.extend_from_slice(&ty.to_le_bytes());
                b.extend_from_slice(&off.to_le_bytes());
            }
            b.resize(b.len().div_ceil(self.align) * self.align, 0);
            b.extend_from_slice(&self.data);
            b
        }
    }

    fn err(b: &[u8]) -> String {
        match parse(b) {
            Ok(_) => panic!("a broken file was accepted"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn a_valid_file_is_read() {
        let b = Builder::valid().bytes();
        let h = parse(&b).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(h.kv["general.name"].as_str(), Some("tiny"));
        assert_eq!(h.kv["tokenizer.ggml.tokens"].as_arr().unwrap().len(), 3);
        let a = &h.tensors["a"];
        assert_eq!((a.ty, a.size, a.offset), (GgmlType::F32, 32, h.data_offset));
        let q = &h.tensors["b"];
        assert_eq!((q.ty, q.size, q.offset), (GgmlType::Q8_0, 68, h.data_offset + 32));
        assert_eq!(q.offset + q.size, b.len());
    }

    #[test]
    fn wrong_versions_are_refused() {
        for v in [0, 1, 4, 0x0300_0000] {
            let mut f = Builder::valid();
            f.version = v;
            assert!(err(&f.bytes()).contains("version"), "version {v}");
        }
    }

    #[test]
    fn huge_counts_do_not_allocate() {
        // a count of 2^63 tensors or keys, or an array of 2^60 elements, must fail before any allocation
        let mut f = Builder::valid();
        f.n_tensors = Some(1 << 63);
        assert!(err(&f.bytes()).contains("tensors"));
        let mut f = Builder::valid();
        f.n_kv = Some(u64::MAX);
        assert!(err(&f.bytes()).contains("metadata keys"));
        let mut f = Builder::valid();
        let mut arr = 4u32.to_le_bytes().to_vec();
        arr.extend_from_slice(&(1u64 << 60).to_le_bytes());
        f.kv[2].2 = arr;
        assert!(err(&f.bytes()).contains("array elements"));
    }

    #[test]
    fn huge_string_lengths_do_not_overflow() {
        let mut f = Builder::valid();
        let mut v = u64::MAX.to_le_bytes().to_vec();
        v.extend_from_slice(b"x");
        f.kv[0].2 = v;
        assert!(err(&f.bytes()).contains("past the end"));
    }

    #[test]
    fn deep_nesting_is_refused() {
        let mut f = Builder::valid();
        // array of array of array of array of u8
        let mut v = Vec::new();
        for _ in 0..4 {
            v.extend_from_slice(&9u32.to_le_bytes());
            v.extend_from_slice(&1u64.to_le_bytes());
        }
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        v.push(7);
        f.kv[2].2 = v;
        assert!(err(&f.bytes()).contains("nested"));
    }

    #[test]
    fn bad_alignment_is_refused() {
        for a in [0u32, 3, 48, 1 << 30] {
            let mut f = Builder::valid();
            f.kv[1].2 = a.to_le_bytes().to_vec();
            assert!(err(&f.bytes()).contains("alignment"), "alignment {a}");
        }
        let mut f = Builder::valid();
        f.kv[1] = ("general.alignment".into(), 8, s("32"));
        assert!(err(&f.bytes()).contains("alignment"));
    }

    #[test]
    fn tensors_outside_the_file_are_refused() {
        let mut f = Builder::valid();
        f.tensors[1].3 = 1 << 40;
        assert!(err(&f.bytes()).contains("past the end"));
        let mut f = Builder::valid();
        f.tensors[1].1 = vec![32, 3]; // 3 blocks: 34 bytes too many
        assert!(err(&f.bytes()).contains("past the end"));
        let mut f = Builder::valid();
        f.tensors[1].1 = vec![1 << 32, 1 << 32, 1 << 32];
        assert!(err(&f.bytes()).contains("overflows"));
        let mut f = Builder::valid();
        f.tensors[1].3 = u64::MAX - 31; // aligned, and offset + size would wrap
        assert!(err(&f.bytes()).contains("past the end"));
    }

    #[test]
    fn misaligned_overlapping_or_repeated_tensors_are_refused() {
        let mut f = Builder::valid();
        f.tensors[1].3 = 16;
        assert!(err(&f.bytes()).contains("not a multiple"));
        let mut f = Builder::valid();
        f.tensors[0].1 = vec![16]; // 64 bytes: runs into "b" at 32
        f.data.extend_from_slice(&[0; 32]);
        assert!(err(&f.bytes()).contains("overlap"));
        let mut f = Builder::valid();
        f.tensors[1].0 = "a".into();
        assert!(err(&f.bytes()).contains("twice"));
        let mut f = Builder::valid();
        f.tensors[1].1 = vec![16, 4]; // a row of 16 is not a whole Q8_0 block
        assert!(err(&f.bytes()).contains("whole number"));
        let mut f = Builder::valid();
        f.tensors[0].1 = vec![1, 1, 1, 1, 8];
        assert!(err(&f.bytes()).contains("dimensions"));
    }

    #[test]
    fn every_truncation_is_an_error() {
        let b = Builder::valid().bytes();
        for n in 0..b.len() {
            assert!(parse(&b[..n]).is_err(), "file cut at {n} bytes was accepted");
        }
    }

    /// Random damage of a valid file: thousands of files with flipped bits, overwritten words and cut ends. Each
    /// must give a result or an error, never a panic (a panic fails the test). A deterministic generator keeps the
    /// run repeatable; the coverage-guided fuzzer is in fuzz/ (cargo fuzz run gguf).
    #[test]
    fn random_damage_never_panics() {
        let base = Builder::valid().bytes();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let specials = [0u64, 1, 0x7fff_ffff, 0xffff_ffff, 1 << 32, 1 << 63, u64::MAX, u64::MAX - 7];
        for _ in 0..20_000 {
            let mut b = base.clone();
            for _ in 0..1 + rnd() % 4 {
                let at = (rnd() as usize) % b.len();
                match rnd() % 3 {
                    0 => b[at] ^= 1 << (rnd() % 8),
                    1 => {
                        let v = specials[(rnd() as usize) % specials.len()].to_le_bytes();
                        let n = v.len().min(b.len() - at);
                        b[at..at + n].copy_from_slice(&v[..n]);
                    }
                    _ => b.truncate(at.max(1)),
                }
            }
            if let Ok(h) = parse(&b) {
                for t in h.tensors.values() {
                    assert!(t.offset + t.size <= b.len());
                }
            }
        }
    }

    /// A real model file passes the checks (set INKWELL_TEST_GGUF to its path; skipped otherwise).
    #[test]
    fn real_file_if_given() {
        let Ok(p) = std::env::var("INKWELL_TEST_GGUF") else { return };
        for p in p.split(';') {
            let g = Gguf::open(Path::new(p)).unwrap();
            eprintln!("{p}: {} tensors, {} keys, data at {}", g.tensors.len(), g.kv.len(), g.data_offset);
        }
    }
}
