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

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("unexpected end of GGUF header at {}", self.p);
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
    fn str(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Value> {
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
                let at = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(at)?);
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

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the file is opened read-only and we never write through the map.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut c = Cursor { b: &mmap, p: 0 };
        if c.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = c.u32()?;
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;
        let mut kv = BTreeMap::new();
        for _ in 0..n_kv {
            let k = c.str()?;
            let t = c.u32()?;
            kv.insert(k, c.value(t)?);
        }
        let mut order = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.str()?;
            let nd = c.u32()? as usize;
            let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
            let raw_type = c.u32()?;
            let off = c.u64()? as usize;
            order.push((name, dims, raw_type, off));
        }
        let align = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let data_offset = c.p.div_ceil(align) * align;

        // compute sizes: known types from block layout, unknown from offset deltas
        let mut by_off: Vec<usize> = order.iter().map(|o| o.3).collect();
        by_off.sort_unstable();
        let total_data = mmap.len() - data_offset;
        let mut tensors = BTreeMap::new();
        for (name, dims, raw_type, off) in order {
            let ty = GgmlType::from_u32(raw_type);
            let n: u64 = dims.iter().product();
            let size = match ty.block() {
                Some((be, bb)) => (n as usize / be) * bb,
                None => {
                    let i = by_off.partition_point(|&o| o <= off);
                    let next = by_off.get(i).copied().unwrap_or(total_data);
                    next - off
                }
            };
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ty,
                    raw_type,
                    offset: data_offset + off,
                    size,
                },
            );
        }
        Ok(Self {
            mmap,
            version,
            kv,
            tensors,
            data_offset,
        })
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
