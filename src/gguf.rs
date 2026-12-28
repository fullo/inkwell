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
    IQ3_S,
    IQ4_NL,
    NVFP4,
    Q2_0,
    IQ1_S,
    IQ4_XS,
    MXFP4,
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
            21 => Self::IQ3_S,
            20 => Self::IQ4_NL,
            // ggml type 40: NVFP4 in recent llama.cpp (block of 64 e2m1 values with
            // fp8 e4m3 sub-block scales). Layout to be confirmed against the reference.
            40 => Self::NVFP4,
            // Unsloth's llama.cpp: 64 values in 18 bytes, f16 scale + 2-bit codes {-1, 0, 1, 2}
            42 => Self::Q2_0,
            19 => Self::IQ1_S,
            23 => Self::IQ4_XS,
            // 32 e2m1 values sharing one E8M0 (power of two) scale: 1 + 16 bytes
            39 => Self::MXFP4,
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
            Self::IQ3_S => (256, 110),
            Self::IQ4_NL => (32, 18),
            Self::NVFP4 => (64, 36),
            Self::Q2_0 => (64, 18),
            Self::IQ1_S => (256, 50),
            Self::IQ4_XS => (256, 136),
            Self::MXFP4 => (32, 17),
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

/// Limits of what a GGUF header may ask for. The file can be damaged or written by someone hostile (a tampered
/// download): every count, length and offset read from it is checked before it sizes an allocation or a slice.
/// Nesting of arrays: the tokenizer arrays are one level deep, so 8 is generous.
const MAX_DEPTH: usize = 8;
/// GGML_MAX_DIMS
const MAX_DIMS: usize = 4;

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn left(&self) -> usize {
        self.b.len() - self.p
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.left() {
            bail!("unexpected end of GGUF header at {} (wanted {n} bytes, {} left)", self.p, self.left());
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
    /// A count or length read from the file, as usize.
    fn len(&mut self, what: &str) -> Result<usize> {
        let v = self.u64()?;
        usize::try_from(v).map_err(|_| anyhow::anyhow!("GGUF {what} {v} does not fit in memory"))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.len("string length")?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32, depth: usize) -> Result<Value> {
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
                if depth >= MAX_DEPTH {
                    bail!("GGUF arrays nested deeper than {MAX_DEPTH}");
                }
                let at = self.u32()?;
                let n = self.len("array length")?;
                // every element takes at least min_size bytes of the header: a count larger than what is left is
                // false, and is refused before it sizes anything
                let min = min_size(at)?;
                if n > self.left() / min {
                    bail!("GGUF array of {n} elements of type {at}: only {} bytes left in the file", self.left());
                }
                let mut v = Vec::with_capacity(n.min(1 << 16));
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

/// The fewest bytes a value of GGUF type t takes in the file.
fn min_size(t: u32) -> Result<usize> {
    Ok(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 => 8,      // the length
        9 => 12,     // element type + length
        10..=12 => 8,
        _ => bail!("unknown GGUF value type {t}"),
    })
}

/// What the header says, checked against the bytes of the file.
pub struct Header {
    version: u32,
    kv: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
    data_offset: usize,
}

/// Parses and validates a GGUF header: an error, never a panic or an allocation sized by a false count, whatever the
/// bytes. On success every tensor lies inside `b`, at an aligned offset, without overlapping another one.
pub fn parse(b: &[u8]) -> Result<Header> {
    let mut c = Cursor { b, p: 0 };
    if c.take(4)? != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = c.u32()?;
    // v1 had 32-bit counts and lengths; v2 and v3 have the same header (v3 adds big-endian files, refused below by the
    // counts that do not fit)
    if !(2..=3).contains(&version) {
        bail!("GGUF version {version} not supported (2 or 3)");
    }
    let n_tensors = c.len("tensor count")?;
    let n_kv = c.len("key count")?;
    // a key is at least its length (8), its type (4) and one byte; a tensor its name length (8), dims count (4), type (4)
    // and offset (8)
    if n_kv > c.left() / 13 {
        bail!("GGUF header claims {n_kv} keys, more than the file can hold");
    }
    if n_tensors > c.left() / 24 {
        bail!("GGUF header claims {n_tensors} tensors, more than the file can hold");
    }
    let mut kv = BTreeMap::new();
    for _ in 0..n_kv {
        let k = c.str()?;
        let t = c.u32()?;
        let v = c.value(t, 0)?;
        if kv.insert(k.clone(), v).is_some() {
            bail!("GGUF key {k} appears twice");
        }
    }
    let mut order = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = c.str()?;
        let nd = c.u32()? as usize;
        if nd == 0 || nd > MAX_DIMS {
            bail!("tensor {name}: {nd} dimensions (1 to {MAX_DIMS})");
        }
        let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
        let raw_type = c.u32()?;
        let off = c.len("tensor offset")?;
        order.push((name, dims, raw_type, off));
    }
    let align = match kv.get("general.alignment") {
        None => 32,
        Some(v) => match v.as_u64() {
            Some(a) if a.is_power_of_two() && a <= 1 << 20 => a as usize,
            _ => bail!("GGUF general.alignment {v:?}: must be a power of two up to 1 MiB"),
        },
    };
    let data_offset = c.p.div_ceil(align) * align;
    if data_offset > b.len() {
        bail!("GGUF data section starts at {data_offset}, past the end of the file ({} bytes)", b.len());
    }
    let total_data = b.len() - data_offset;

    // offsets relative to the data section: aligned, inside it
    for (name, _, _, off) in &order {
        if off % align != 0 {
            bail!("tensor {name}: offset {off} not aligned to {align}");
        }
        if *off > total_data {
            bail!("tensor {name}: offset {off} past the end of the data ({total_data} bytes)");
        }
    }
    // sizes: known types from the block layout, unknown ones up to the next tensor
    let mut by_off: Vec<usize> = order.iter().map(|o| o.3).collect();
    by_off.sort_unstable();
    let mut tensors = BTreeMap::new();
    for (name, dims, raw_type, off) in order {
        let ty = GgmlType::from_u32(raw_type);
        let n = dims
            .iter()
            .try_fold(1u64, |a, &d| if d == 0 { None } else { a.checked_mul(d) })
            .with_context(|| format!("tensor {name}: dimensions {dims:?} are zero or overflow"))?;
        let size = match ty.block() {
            Some((be, bb)) => {
                if dims[0] % be as u64 != 0 {
                    bail!("tensor {name}: row of {} values is not a whole number of {ty:?} blocks ({be})", dims[0]);
                }
                usize::try_from(n / be as u64)
                    .ok()
                    .and_then(|blocks| blocks.checked_mul(bb))
                    .with_context(|| format!("tensor {name}: size overflows"))?
            }
            None => {
                let i = by_off.partition_point(|&o| o <= off);
                by_off.get(i).copied().unwrap_or(total_data) - off
            }
        };
        if size > total_data - off {
            bail!("tensor {name}: {size} bytes at offset {off} go past the end of the file ({total_data} bytes of data)");
        }
        let info = TensorInfo { name: name.clone(), dims, ty, raw_type, offset: data_offset + off, size };
        if tensors.insert(name.clone(), info).is_some() {
            bail!("tensor {name} appears twice");
        }
    }
    // no two tensors share bytes
    let mut spans: Vec<(usize, usize, &str)> = tensors.values().map(|t| (t.offset, t.size, t.name.as_str())).collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        let ((a, sa, na), (bo, _, nb)) = (w[0], w[1]);
        if a + sa > bo {
            bail!("tensors {na} and {nb} overlap");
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
mod tests {
    use super::*;

    /// A small GGUF v3 file: one string key, one array key, two F32 tensors of 4 and 8 values.
    fn sample() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes()); // tensors
        b.extend_from_slice(&2u64.to_le_bytes()); // keys
        let s = |b: &mut Vec<u8>, x: &str| {
            b.extend_from_slice(&(x.len() as u64).to_le_bytes());
            b.extend_from_slice(x.as_bytes());
        };
        s(&mut b, "general.name");
        b.extend_from_slice(&8u32.to_le_bytes());
        s(&mut b, "test");
        s(&mut b, "tokenizer.ggml.scores");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&1.5f32.to_bits().to_le_bytes());
        b.extend_from_slice(&2.5f32.to_bits().to_le_bytes());
        for (name, d0, off) in [("a", 4u64, 0u64), ("b", 8, 32)] {
            s(&mut b, name);
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&d0.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&off.to_le_bytes());
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        b.extend(0..64u8);
        b
    }

    /// The byte position of the first occurrence of `pat` in `b`.
    fn at(b: &[u8], pat: &[u8]) -> usize {
        b.windows(pat.len()).position(|w| w == pat).unwrap()
    }

    fn err(b: &[u8]) -> String {
        match parse(b) {
            Ok(_) => panic!("accepted a broken file"),
            Err(e) => format!("{e:#}"),
        }
    }

    #[test]
    fn sample_parses() {
        let b = sample();
        let h = parse(&b).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(h.kv["general.name"].as_str(), Some("test"));
        assert_eq!(h.kv["tokenizer.ggml.scores"].as_arr().unwrap().len(), 2);
        let t = &h.tensors["b"];
        assert_eq!((t.offset - h.data_offset, t.size), (32, 32));
        assert_eq!(&b[t.offset..t.offset + 4], &[32, 33, 34, 35]);
    }

    #[test]
    fn every_truncation_is_an_error() {
        let b = sample();
        let data_offset = parse(&b).unwrap().data_offset;
        for n in 0..b.len() {
            let r = parse(&b[..n]);
            // cut inside the data: the header still parses, the last tensor does not fit
            assert!(r.is_err(), "accepted the file cut at {n} (data at {data_offset})");
        }
    }

    #[test]
    fn huge_counts_are_refused_before_allocating() {
        let mut b = sample();
        b[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(err(&b).contains("tensors"));
        let mut b = sample();
        b[16..24].copy_from_slice(&(1u64 << 60).to_le_bytes());
        assert!(err(&b).contains("keys"));
        // array length
        let mut b = sample();
        let p = at(&b, b"tokenizer.ggml.scores") + 21 + 8;
        b[p..p + 8].copy_from_slice(&(u64::MAX / 2).to_le_bytes());
        assert!(err(&b).contains("array"));
        // string length that would overflow p + n
        let mut b = sample();
        b[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(err(&b).contains("end of GGUF header") || err(&b).contains("does not fit"));
    }

    #[test]
    fn nesting_is_limited() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'k');
        b.extend_from_slice(&9u32.to_le_bytes());
        for _ in 0..100 {
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
        }
        b.extend_from_slice(&[0; 64]);
        assert!(err(&b).contains("nested"));
    }

    #[test]
    fn bad_version_alignment_offsets() {
        let mut b = sample();
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(err(&b).contains("version"));
        let mut b = sample();
        b[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert!(err(&b).contains("version"));
        // offset of tensor "b": misaligned, overlapping "a", past the end
        let base = sample();
        let pos = at(&base, &[b'b', 1, 0, 0, 0]) + 1 + 4 + 8 + 4;
        let mut b = base.clone();
        b[pos..pos + 8].copy_from_slice(&8u64.to_le_bytes());
        assert!(err(&b).contains("not aligned"));
        let mut b = base.clone();
        b[pos..pos + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(err(&b).contains("overlap"));
        let mut b = base.clone();
        b[pos..pos + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert!(err(&b).contains("past the end"));
        // dims: zero, too many, product overflow
        let dpos = pos - 4 - 8;
        let mut b = base.clone();
        b[dpos..dpos + 8].copy_from_slice(&0u64.to_le_bytes());
        assert!(err(&b).contains("zero or overflow"));
        let mut b = base.clone();
        b[dpos - 4..dpos].copy_from_slice(&5u32.to_le_bytes());
        assert!(err(&b).contains("dimensions"));
        let mut b = base.clone();
        b[dpos..dpos + 8].copy_from_slice(&(1u64 << 62).to_le_bytes());
        assert!(err(&b).contains("past the end") || err(&b).contains("overflow"));
        // a Q8_0 row of 8 values is not a whole block of 32
        let mut b = base;
        b[pos - 4..pos].copy_from_slice(&8u32.to_le_bytes());
        assert!(err(&b).contains("whole number"));
    }

    #[test]
    fn alignment_key_is_checked() {
        for a in [0u32, 3, 48, 1 << 30] {
            let mut h = Vec::new();
            h.extend_from_slice(b"GGUF");
            h.extend_from_slice(&3u32.to_le_bytes());
            h.extend_from_slice(&0u64.to_le_bytes());
            h.extend_from_slice(&1u64.to_le_bytes());
            h.extend_from_slice(&17u64.to_le_bytes());
            h.extend_from_slice(b"general.alignment");
            h.extend_from_slice(&4u32.to_le_bytes());
            h.extend_from_slice(&a.to_le_bytes());
            h.extend_from_slice(&[0; 64]);
            assert!(err(&h).contains("alignment"), "accepted alignment {a}");
        }
    }

    #[test]
    fn duplicate_keys_and_tensors() {
        let base = sample();
        let mut b = base.clone();
        // rename tensor "b" to "a"
        let pos = at(&base, &[b'b', 1, 0, 0, 0]);
        b[pos] = b'a';
        assert!(err(&b).contains("twice"));
    }

    /// Deterministic fuzzing: thousands of random byte changes of the sample, none may panic.
    #[test]
    fn random_damage_never_panics() {
        let base = sample();
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..20_000 {
            let mut b = base.clone();
            for _ in 0..1 + rnd() % 4 {
                let i = rnd() as usize % b.len();
                b[i] = match rnd() % 4 {
                    0 => 0,
                    1 => 0xff,
                    _ => rnd() as u8,
                };
            }
            let cut = if rnd() % 8 == 0 { rnd() as usize % b.len() } else { b.len() };
            if let Ok(h) = parse(&b[..cut]) {
                for t in h.tensors.values() {
                    assert!(t.offset + t.size <= cut);
                }
            }
        }
    }
}
