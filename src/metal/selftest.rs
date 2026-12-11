//! `inkwell metal-test [--model FILE]`: checks the Metal backend piece by piece against the CPU, before the
//! engine exists. Each check prints what it compared and the largest difference; any failure stops with an error.
//!  1. the device and its memory limits;
//!  2. the MSL kernels compile (with IEEE rounding, as the CPU reference);
//!  3. a table of GPU addresses stored in GPU memory is followed by a kernel (the expert tables need it);
//!  4. rmsnorm against the CPU, on random rows;
//!  5. with a model: the GGUF file mapped without a copy (every tensor reachable at its address), and rmsnorm
//!     with a norm weight read from it.

use super::dev::{A, Dev};
use super::{Weights, gemv_name, source};
use crate::gguf::{GgmlType, Gguf};
use anyhow::{Result, bail};

/// Small deterministic generator (xorshift), so that a failing run can be repeated exactly.
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn write_f32(buf: &super::dev::Buf, v: &[f32]) {
    use objc2_metal::MTLBuffer;
    let p = buf.contents().as_ptr() as *mut f32;
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
}

fn read_f32(buf: &super::dev::Buf, n: usize) -> Vec<f32> {
    use objc2_metal::MTLBuffer;
    let p = buf.contents().as_ptr() as *const f32;
    unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
}

fn rms_cpu(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ss + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * s * w.map_or(1.0, |w| w[i])).collect()
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / y.abs().max(1e-3)).fold(0.0, f32::max)
}

fn check_rms(dev: &Dev, w: Option<(u64, Vec<f32>)>, n: usize, rows: usize, label: &str) -> Result<()> {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let x: Vec<f32> = (0..n * rows).map(|_| r.f() * 3.0).collect();
    let (xb, xa) = dev.alloc(4 * n * rows)?;
    let (yb, ya) = dev.alloc(4 * n * rows)?;
    write_f32(&xb, &x);
    let eps = 1e-6f32;
    let wa = w.as_ref().map_or(0, |w| w.0);
    dev.run("rmsnorm", (rows as u32, 1, 1), 256, 0, &[A::P(xa), A::P(wa), A::P(ya), A::I(n as i32), A::F(eps)])?;
    let y = read_f32(&yb, n * rows);
    let mut worst = 0.0f32;
    for k in 0..rows {
        let c = rms_cpu(&x[k * n..(k + 1) * n], w.as_ref().map(|w| &w.1[..]), eps);
        worst = worst.max(max_rel(&y[k * n..(k + 1) * n], &c));
    }
    println!("  rmsnorm {label}: {rows} rows of {n}, largest relative difference from the CPU {worst:.2e}");
    if !(worst < 1e-4) {
        bail!("rmsnorm {label} differs from the CPU");
    }
    Ok(())
}

pub fn run(g: Option<&'static Gguf>) -> Result<()> {
    let t0 = std::time::Instant::now();
    let dev = Dev::new(&source(), false)?;
    let i = dev.info();
    let gb = |b: f64| b / 1e9;
    println!("1. device: {}", i.name);
    println!("   unified memory: {}, Metal 3: {}", i.unified, i.metal3);
    println!("   memory the GPU may use (recommendedMaxWorkingSetSize): {:.2} GB", gb(i.working_set as f64));
    println!("   largest single buffer (maxBufferLength): {:.2} GB", gb(i.max_buffer as f64));
    println!("2. MSL kernels compiled in {:.0} ms (math mode: safe)", t0.elapsed().as_secs_f64() * 1e3);

    // 3. a table of addresses in GPU memory, as the expert tables of the engine
    let n = 1000usize;
    let parts: Vec<_> = (0..3).map(|k| -> Result<_> {
        let (b, a) = dev.alloc(4 * n)?;
        write_f32(&b, &(0..n).map(|j| (k * n + j) as f32).collect::<Vec<_>>());
        Ok((b, a))
    }).collect::<Result<_>>()?;
    let (tb, ta) = dev.alloc(8 * 3)?;
    {
        use objc2_metal::MTLBuffer;
        let p = tb.contents().as_ptr() as *mut u64;
        // reversed on purpose: entry e points to part 2 - e
        for e in 0..3 {
            unsafe { *p.add(e) = parts[2 - e].1 };
        }
    }
    let (ob, oa) = dev.alloc(4 * n * 3)?;
    dev.run("selftest_gather", (3, 1, 1), 128, 0, &[A::P(ta), A::P(oa), A::I(n as i32)])?;
    let out = read_f32(&ob, 3 * n);
    let ok = (0..3).all(|e| (0..n).all(|j| out[e * n + j] == ((2 - e) * n + j) as f32));
    println!("3. table of GPU addresses followed by a kernel: {}", if ok { "ok" } else { "WRONG" });
    if !ok {
        bail!("the kernel did not follow the GPU addresses stored in GPU memory");
    }

    // 4. rmsnorm on random rows, without weight
    println!("4. kernels against the CPU");
    check_rms(&dev, None, 2304, 8, "without weight")?;

    // 5. the model file, mapped without a copy
    if let Some(g) = g {
        let t1 = std::time::Instant::now();
        let w = Weights::map(&dev, g)?;
        println!(
            "5. model file {:.2} GB mapped in {} view(s) without a copy, in {:.0} ms",
            gb(g.mmap.len() as f64),
            w.n_views(),
            t1.elapsed().as_secs_f64() * 1e3
        );
        let t = g.tensor("output_norm.weight")?;
        if t.ty != GgmlType::F32 {
            bail!("output_norm.weight is {:?}, expected F32", t.ty);
        }
        let wv: Vec<f32> = g.data(t).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        check_rms(&dev, Some((w.addr(t), wv.clone())), wv.len(), 8, "with output_norm.weight read from the file")?;
        // every tensor's first and last bytes, read by a kernel through its address, equal the file's
        let (cb, ca) = dev.alloc(512)?;
        let mut checked = 0;
        for t in g.tensors.values() {
            let m = t.size.min(256);
            for off in [0, t.size - m] {
                dev.run("selftest_copy", (1, 1, 1), 256, 0, &[A::P(w.addr(t) + off as u64), A::P(ca), A::I(m as i32)])?;
                use objc2_metal::MTLBuffer;
                let got = unsafe { std::slice::from_raw_parts(cb.contents().as_ptr() as *const u8, m) };
                if got != &g.data(t)[off..off + m] {
                    bail!("tensor {}: bytes read by the GPU differ from the file", t.name);
                }
            }
            checked += 1;
        }
        println!("   {checked} tensors: first and last 256 bytes read by the GPU equal the file");
        gemv_checks(&dev, g, &w)?;
    } else {
        println!("5. no model given (--model FILE): file mapping not checked");
    }
    let i = dev.info();
    println!("memory allocated on the GPU by this test: {:.2} GB", gb(i.allocated as f64));
    println!("all checks passed in {:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// 6. GEMV of every weight type in the file: for one tensor per type, the first rows (of the first matrix, for
/// expert tensors) times a random vector, against the CPU dequantization of quant.rs.
fn gemv_checks(dev: &Dev, g: &'static Gguf, w: &Weights) -> Result<()> {
    use std::collections::BTreeMap;
    let mut by_type: BTreeMap<String, &crate::gguf::TensorInfo> = BTreeMap::new();
    for t in g.tensors.values() {
        if t.dims.len() >= 2 && gemv_name(t.ty).is_some() && t.dims[0] % 256 == 0 {
            by_type.entry(format!("{:?}", t.ty)).or_insert(t);
        }
    }
    println!("6. GEMV against the CPU dequantization (quant.rs), one tensor per type");
    for (ty, t) in by_type {
        let cols = t.dims[0] as usize;
        let rows = (t.dims[1] as usize).min(256);
        let rb = crate::quant::row_bytes(t.ty, cols);
        let mut r = Rng(0x2545f4914f6cdd1d);
        let x: Vec<f32> = (0..cols).map(|_| r.f()).collect();
        let (xb, xa) = dev.alloc(4 * cols)?;
        let (yb, ya) = dev.alloc(4 * rows)?;
        write_f32(&xb, &x);
        let rpc = 8;
        dev.run(
            gemv_name(t.ty).unwrap(),
            (rows.div_ceil(rpc) as u32, 1, 1),
            256,
            (cols * 4) as u32,
            &[A::P(w.addr(t)), A::L(0), A::I(rb as i32), A::P(0), A::P(xa), A::I(cols as i32), A::P(ya), A::I(rows as i32), A::I(rows as i32), A::I(cols as i32), A::I(rpc as i32)],
        )?;
        let y = read_f32(&yb, rows);
        let data = g.data(t);
        let mut row = vec![0f32; cols];
        let (mut worst, mut scale) = (0f32, 0f32);
        for k in 0..rows {
            crate::quant::dequant(t.ty, &data[k * rb..(k + 1) * rb], &mut row);
            let c: f64 = row.iter().zip(&x).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            worst = worst.max((y[k] - c as f32).abs());
            scale = scale.max((c as f32).abs());
        }
        let rel = worst / scale.max(1e-6);
        println!("   {ty:>8} {:<34} {rows} rows x {cols}: largest difference {worst:.2e} ({rel:.2e} of the largest output)", t.name);
        if !(rel < 1e-4) {
            bail!("GEMV {ty} differs from the CPU");
        }
    }
    Ok(())
}
