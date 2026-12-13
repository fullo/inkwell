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

/// `inkwell metal-test --compile-only`: the MSL source compiled and a pipeline built for every kernel, on any
/// Metal device (the CI runners' virtual GPU has no Metal 3, so the engine and the other checks cannot run there).
pub fn compile_only() -> Result<()> {
    let t0 = std::time::Instant::now();
    let (name, n, failed, tensor) = Dev::compile_check(&source())?;
    println!("device: {name}");
    println!("MSL (language 3.1) compiled: {n} kernels, {} pipelines built, in {:.0} ms", n - failed.len(), t0.elapsed().as_secs_f64() * 1e3);
    for (k, e) in &failed {
        println!("   pipeline {k}: {e}");
    }
    match &tensor {
        None => println!("tensor kernels (language 4.0, INKWELL_TENSOR) compiled"),
        Some(e) => println!("tensor kernels (language 4.0) not compiled on this system: {}", e.lines().next().unwrap_or("")),
    }
    if !failed.is_empty() {
        bail!("{} of {n} pipelines could not be built", failed.len());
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
        gemm_checks(&dev, g, &w)?;
    } else {
        println!("5. no model given (--model FILE): file mapping not checked");
    }
    kv_checks(&dev)?;
    attn_t_checks(&dev)?;
    trace_checks(&dev)?;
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
        if t.dims.len() >= 2 && gemv_name(t.ty).is_some() && t.dims[0] % 32 == 0 {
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
        let rpc = 24; // several rows per simdgroup and a part-filled last threadgroup, as in the engine
        dev.run(
            gemv_name(t.ty).unwrap(),
            (rows.div_ceil(rpc) as u32, 1, 1),
            256,
            (cols * 4) as u32,
            &[A::P(w.addr(t)), A::L(0), A::I(rb as i32), A::P(0), A::P(xa), A::I(cols as i32), A::P(ya), A::I(rows as i32), A::I(rows as i32), A::I(cols as i32), A::I(rpc as i32)],
        )?;
        let y1 = read_f32(&yb, rows);
        // the variants with 2 and 4 rows per simdgroup at once (INKWELL_METAL_GEMV_R): every row sums in the same
        // order, so the same bits as the one-row GEMV
        for suffix in ["_r2", "_r4"] {
            dev.run(
                &format!("{}{suffix}", gemv_name(t.ty).unwrap()),
                (rows.div_ceil(rpc) as u32, 1, 1),
                256,
                (cols * 4) as u32,
                &[A::P(w.addr(t)), A::L(0), A::I(rb as i32), A::P(0), A::P(xa), A::I(cols as i32), A::P(ya), A::I(rows as i32), A::I(rows as i32), A::I(cols as i32), A::I(rpc as i32)],
            )?;
            let yr = read_f32(&yb, rows);
            if yr.iter().zip(&y1).any(|(a, b)| a.to_bits() != b.to_bits()) {
                bail!("gemv{suffix} {ty} differs from the one-row GEMV");
            }
        }
        // the variant for short or narrow matrices (gemvs_*), with the engine's threads per row
        let tpr = (cols / 8).next_power_of_two().clamp(1, 256);
        dev.run(
            &gemv_name(t.ty).unwrap().replacen("gemv_", "gemvs_", 1),
            (rows.div_ceil(256 / tpr) as u32, 1, 1),
            256,
            0,
            &[A::P(w.addr(t)), A::L(0), A::I(rb as i32), A::P(0), A::P(xa), A::I(cols as i32), A::P(ya), A::I(rows as i32), A::I(rows as i32), A::I(cols as i32), A::I(tpr as i32)],
        )?;
        let y2 = read_f32(&yb, rows);
        let data = g.data(t);
        let mut row = vec![0f32; cols];
        for (label, y) in [("gemv", &y1), ("gemvs", &y2)] {
            let (mut worst, mut scale) = (0f32, 0f32);
            for k in 0..rows {
                crate::quant::dequant(t.ty, &data[k * rb..(k + 1) * rb], &mut row);
                let c: f64 = row.iter().zip(&x).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                worst = worst.max((y[k] - c as f32).abs());
                scale = scale.max((c as f32).abs());
            }
            let rel = worst / scale.max(1e-6);
            println!("   {label:>5} {ty:>8} {:<34} {rows} rows x {cols}: largest difference {worst:.2e} ({rel:.2e} of the largest output)", t.name);
            if !(rel < 1e-4) {
                bail!("{label} {ty} differs from the CPU");
            }
        }
    }
    Ok(())
}

/// f32 rounded to the nearest half (ties to even), as the GPU converts it: 10 mantissa bits for normal values,
/// steps of 2^-24 below 2^-14 (subnormal halves). The test values stay far below the half range.
fn round_half(v: f32) -> f32 {
    let a = v.abs();
    if a < 2f32.powi(-14) {
        return (v * 2f32.powi(24)).round_ties_even() / 2f32.powi(24);
    }
    let e = ((a.to_bits() >> 23) & 255) as i32 - 127;
    let q = 2f32.powi(e - 10);
    (v / q).round_ties_even() * q
}

/// 7. GEMM of every weight type (the prompt kernels): 40 activation rows (one whole tile of 32 and a partial
/// one) times the first rows of one tensor per type, against the CPU dequantization.
pub fn gemm_checks(dev: &Dev, g: &'static Gguf, w: &Weights) -> Result<()> {
    use std::collections::BTreeMap;
    let mut by_type: BTreeMap<String, &crate::gguf::TensorInfo> = BTreeMap::new();
    for t in g.tensors.values() {
        if t.dims.len() >= 2 && gemv_name(t.ty).is_some() && t.dims[0] % 32 == 0 {
            by_type.entry(format!("{:?}", t.ty)).or_insert(t);
        }
    }
    println!("7. GEMM (prompt reading) against the CPU dequantization, one tensor per type, 40 activation rows");
    let n = 40usize;
    let mut failed: Vec<String> = Vec::new();
    for (ty, t) in by_type {
        let cols = t.dims[0] as usize;
        let rows = (t.dims[1] as usize).min(200);
        let rb = crate::quant::row_bytes(t.ty, cols);
        let mut r = Rng(0x9e3779b97f4a7c15);
        let x: Vec<f32> = (0..n * cols).map(|_| r.f()).collect();
        let (xb, xa) = dev.alloc(4 * n * cols)?;
        let (yb, ya) = dev.alloc(4 * n * rows)?;
        write_f32(&xb, &x);
        // gemm_ (f32), then on the Metal 4 matrix units gemmt_ (half operands, f32 sums), whose reference rounds
        // both operands to half first
        let kinds: &[&str] = if dev.has_tensor() { &["gemm_", "gemmt_", "gemmt_half_"] } else { &["gemm_"] };
        for &kind in kinds {
            let half = kind == "gemmt_half_";
            let name = if half { gemv_name(t.ty).unwrap().replacen("gemv_", "gemmt_", 1) + "_half" } else { gemv_name(t.ty).unwrap().replacen("gemv_", kind, 1) };
            dev.run(
                &name,
                (rows.div_ceil(64) as u32, n.div_ceil(32) as u32, 1),
                128,
                0,
                &[A::P(w.addr(t)), A::L(0), A::I(rb as i32), A::I(rows as i32), A::I(cols as i32), A::P(xa), A::I(1), A::P(ya), A::I(n as i32), A::P(0), A::P(0), A::P(0)],
            )?;
            let y = read_f32(&yb, n * rows);
            let data = g.data(t);
            let mut row = vec![0f32; cols];
            let xr: Vec<f32> = if half { x.iter().map(|&v| round_half(v)).collect() } else { x.clone() };
            let (mut worst, mut scale) = (0f32, 0f32);
            for k in 0..rows {
                crate::quant::dequant(t.ty, &data[k * rb..(k + 1) * rb], &mut row);
                if half {
                    row.iter_mut().for_each(|v| *v = round_half(*v));
                }
                for a in 0..n {
                    let c: f64 = row.iter().zip(&xr[a * cols..(a + 1) * cols]).map(|(p, q)| (*p as f64) * (*q as f64)).sum();
                    worst = worst.max((y[a * rows + k] - c as f32).abs());
                    scale = scale.max((c as f32).abs());
                }
            }
            let rel = worst / scale.max(1e-6);
            let ok = rel < 1e-4;
            println!(
                "   {:>6} {ty:>8} {:<34} {n} x {rows} rows x {cols}: largest difference {worst:.2e} ({rel:.2e} of the largest output){}",
                kind.trim_end_matches('_'),
                t.name,
                if ok { "" } else { "  <-- WRONG" }
            );
            if !ok {
                failed.push(format!("{kind}{ty}"));
            }
        }
    }
    if !failed.is_empty() {
        bail!("GEMM differs from the CPU for {}", failed.join(", "));
    }
    Ok(())
}

/// `inkwell metal-prefill --model FILE [--tokens N]`: the prompt read in chunks against the same prompt read one
/// token at a time (the path checked against the CPU by gpu-check). Compares the logits after the prompt and 16
/// greedy tokens after it, and times both.
pub fn prefill_check(g: &'static Gguf, n: usize) -> Result<()> {
    let tok = crate::tokenizer::Tokenizer::load(g)?;
    let text = "Inkwell reads a whole book or code base with a local model on a 16 GB graphics card. \
                The weights stay in memory in four bits, the experts used least go to system memory, and the \
                cache of the attention is compressed. ";
    let mut ids = Vec::new();
    while ids.len() < n {
        ids.extend(tok.encode(text));
    }
    ids.truncate(n);
    let cfg = crate::model::Model::load(g)?.cfg;
    let mut e = super::Engine::new(g, cfg, n + 64)?;
    e.set_sampling(0.0, 42)?;
    let n_gen = 16usize;
    let run = |e: &super::Engine, by_token: bool| -> Result<(Vec<f32>, Vec<u32>, f64)> {
        e.reset()?;
        let t0 = std::time::Instant::now();
        if by_token {
            e.prefill_one_by_one(&ids)?;
        } else {
            e.prefill(&ids)?;
        }
        let _ = e.pos()?;
        let dt = t0.elapsed().as_secs_f64();
        let logits = e.logits()?;
        let mut out = vec![e.next_token()?];
        for _ in 1..n_gen {
            e.step_next()?;
            out.push(e.next_token()?);
        }
        Ok((logits, out, dt))
    };
    println!("prompt of {n} tokens, chunk {} tokens", e.pt);
    if std::env::var_os("INKWELL_METAL_CHUNKED_ONLY").is_some() {
        // only the chunked path, for long prompts (the one-token path would take minutes): its time and, with
        // INKWELL_METAL_PROFILE=1, the GPU time of every kernel
        let (_, sb, tb) = run(&e, false)?;
        println!("  in chunks:           {:.2} s ({:.1} tok/s)", tb, n as f64 / tb);
        println!("    chunks:     {:?}", sb);
        if std::env::var_os("INKWELL_METAL_PROFILE").is_some() {
            e.reset()?;
            e.prof_start()?;
            let t0 = std::time::Instant::now();
            e.prefill(&ids)?;
            let wall = t0.elapsed().as_secs_f64();
            let v = e.prof_take();
            let total: f64 = v.iter().map(|x| x.2).sum();
            println!("profile of the chunked prompt ({n} tokens): GPU {total:.2} s in {} kernels, wall {wall:.2} s", v.iter().map(|x| x.1).sum::<usize>());
            for (k, cnt, t) in v.iter().take(30) {
                println!("  {:>6.1}%  {t:>7.3} s  {cnt:>6}x  {k}", 100.0 * t / total);
            }
        }
        return Ok(());
    }
    let (la, sa, ta) = run(&e, true)?;
    println!("  one token at a time: {:.2} s ({:.1} tok/s)", ta, n as f64 / ta);
    let (lb, sb, tb) = run(&e, false)?;
    println!("  in chunks:           {:.2} s ({:.1} tok/s), {:.1}x", tb, n as f64 / tb, ta / tb);
    let am = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let dmax = la.iter().zip(&lb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let nan = lb.iter().filter(|v| !v.is_finite()).count();
    // softmax of both (the sampling kernel has already softcapped the logits in place) for KL and p_top
    let sm = |l: &[f32]| -> Vec<f64> {
        let v: Vec<f64> = l.iter().map(|&x| x as f64).collect();
        let m = v.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = v.iter().map(|x| (x - m).exp()).sum();
        v.iter().map(|x| (x - m).exp() / z).collect()
    };
    let (pa, pb) = (sm(&la), sm(&lb));
    let kl: f64 = pa.iter().zip(&pb).filter(|(p, _)| **p > 0.0).map(|(p, q)| p * (p / q.max(1e-30)).ln()).sum();
    let ta = am(&la);
    let mut sorted = pa.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    println!("  KL(one by one || chunks) {kl:.2e}, p_top {:.4} / {:.4}, margin top1-top2 {:.4}", pa[ta], pb[ta], sorted[0] - sorted[1]);
    println!("  logits after the prompt: max|dlogit| {dmax:.4}, argmax {} / {}, non-finite in chunks: {nan}", am(&la), am(&lb));
    let same = sa.iter().zip(&sb).take_while(|(a, b)| a == b).count();
    println!("  {n_gen} greedy tokens: {same} identical from the start");
    println!("    one by one: {:?}", sa);
    println!("    chunks:     {:?}", sb);
    println!("    text: {:?}", tok.decode(&sb));
    let failed = nan > 0 || am(&la) != am(&lb) || !(kl <= 1e-3);
    if std::env::var_os("INKWELL_METAL_PROFILE").is_some() {
        // the same prompt in chunks again, every kernel timed on the GPU
        e.reset()?;
        e.prof_start()?;
        let t0 = std::time::Instant::now();
        e.prefill(&ids)?;
        let wall = t0.elapsed().as_secs_f64();
        let v = e.prof_take();
        let total: f64 = v.iter().map(|x| x.2).sum();
        println!("profile of the chunked prompt ({n} tokens): GPU {total:.2} s in {} kernels, wall {wall:.2} s", v.iter().map(|x| x.1).sum::<usize>());
        for (k, cnt, t) in v.iter().take(30) {
            println!("  {:>6.1}%  {t:>7.3} s  {cnt:>6}x  {k}", 100.0 * t / total);
        }
    }
    if failed {
        bail!("chunked prompt reading differs from the one-token path");
    }
    Ok(())
}

/// `inkwell metal-ppl --model F --file TEXT [--tokens N]`: perplexity of the first N tokens of a text with the
/// prompt read one token at a time and in chunks; mean |dNLL| and how often the top token agrees.
pub fn ppl_check(g: &'static Gguf, file: &str, n: usize) -> Result<()> {
    let tok = crate::tokenizer::Tokenizer::load(g)?;
    let text = std::fs::read_to_string(file)?;
    let mut ids = tok.encode(&text);
    ids.truncate(n);
    let n = ids.len();
    let cfg = crate::model::Model::load(g)?.cfg;
    let e = super::Engine::new(g, cfg, n + 64)?;
    let ppl = |v: &[f32]| (v.iter().map(|&x| x as f64).sum::<f64>() / v.len().max(1) as f64).exp();
    println!("{file}: {n} tokens, chunk {}", e.pt);
    e.reset()?;
    let t0 = std::time::Instant::now();
    let (nb, ab) = e.eval_nll_chunked(&ids)?;
    println!("  in chunks:           ppl {:.4}  ({:.1} s)", ppl(&nb), t0.elapsed().as_secs_f64());
    if std::env::var_os("INKWELL_METAL_PPL_CHUNKS_ONLY").is_some() {
        return Ok(());
    }
    e.reset()?;
    let t0 = std::time::Instant::now();
    let (na, aa) = e.eval_nll(&ids)?;
    println!("  one token at a time: ppl {:.4}  ({:.1} s)", ppl(&na), t0.elapsed().as_secs_f64());
    let d: f64 = na.iter().zip(&nb).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / na.len().max(1) as f64;
    let same = aa.iter().zip(&ab).filter(|(a, b)| a == b).count();
    println!("  mean |dNLL| {d:.2e}, top token the same at {same} of {} positions ({:.2}%)", aa.len(), 100.0 * same as f64 / aa.len().max(1) as f64);
    // where the two paths differ: by position inside the chunk (groups of 32 rows) and by chunk
    let pt = e.pt;
    let stat = |idx: &mut dyn Iterator<Item = usize>| {
        let (mut s, mut sa, mut c, mut dif) = (0f64, 0f64, 0usize, 0usize);
        for i in idx {
            let x = (nb[i] - na[i]) as f64;
            s += x;
            sa += x.abs();
            c += 1;
            if aa[i] != ab[i] {
                dif += 1;
            }
        }
        format!("n {c:5}  mean dNLL {:+.3e}  mean |dNLL| {:.3e}  top differs {dif}", s / c.max(1) as f64, sa / c.max(1) as f64)
    };
    println!("  by row inside the chunk (dNLL = chunks - one token):");
    for g in 0..pt.div_ceil(32) {
        let lo = g * 32;
        println!("    rows {lo:4}..{:4}: {}", lo + 31, stat(&mut (0..na.len()).filter(|&i| (i % pt) / 32 == g)));
    }
    println!("    last row of a chunk: {}", stat(&mut (0..na.len()).filter(|&i| i % pt == pt - 1)));
    println!("  by chunk:");
    for ch in 0..na.len().div_ceil(pt) {
        println!("    chunk {ch:3}: {}", stat(&mut (ch * pt..((ch + 1) * pt).min(na.len()))));
    }
    if let Ok(f) = std::env::var("INKWELL_METAL_PPL_DUMP") {
        let mut o = String::new();
        for i in 0..na.len() {
            o += &format!("{i}\t{}\t{}\t{}\t{}\n", na[i], nb[i], aa[i], ab[i]);
        }
        std::fs::write(f, o)?;
    }
    Ok(())
}

/// `inkwell metal-gen --model F [--tokens N]`: generation speed after a short prompt (greedy, N tokens), and with
/// INKWELL_METAL_PROFILE=1 the GPU time of every kernel over 32 more tokens.
pub fn gen_check(g: &'static Gguf, n: usize) -> Result<()> {
    let tok = crate::tokenizer::Tokenizer::load(g)?;
    let ids = tok.encode("Write a long, detailed explanation of how a mixture-of-experts language model works, step by step.");
    let cfg = crate::model::Model::load(g)?.cfg;
    let mut e = super::Engine::new(g, cfg, ids.len() + n + 128)?;
    e.set_sampling(0.0, 42)?;
    e.reset()?;
    e.prefill(&ids)?;
    let _ = e.next_token()?;
    let mut times = Vec::with_capacity(n);
    let t0 = std::time::Instant::now();
    for _ in 0..n {
        let t = std::time::Instant::now();
        e.step_next()?;
        let _ = e.next_token()?;
        times.push(t.elapsed().as_secs_f64());
    }
    let dt = t0.elapsed().as_secs_f64();
    times.sort_by(|a, b| a.total_cmp(b));
    println!(
        "generation: {n} tokens after a prompt of {} in {dt:.2} s = {:.2} tok/s (per token: median {:.1} ms, fastest {:.1}, slowest {:.1})",
        ids.len(),
        n as f64 / dt,
        1e3 * times[n / 2],
        1e3 * times[0],
        1e3 * times[n - 1]
    );
    if std::env::var_os("INKWELL_METAL_PROFILE").is_some() {
        let m = 32;
        e.prof_start()?;
        let t0 = std::time::Instant::now();
        for _ in 0..m {
            e.step_next()?;
            let _ = e.next_token()?;
        }
        let wall = t0.elapsed().as_secs_f64();
        let v = e.prof_take();
        let total: f64 = v.iter().map(|x| x.2).sum();
        let launches: usize = v.iter().map(|x| x.1).sum();
        println!("profile of {m} tokens: GPU {:.2} ms a token in {} kernels a token, wall {:.2} ms a token (every kernel waited for)", 1e3 * total / m as f64, launches / m, 1e3 * wall / m as f64);
        for (k, cnt, t) in v.iter().take(30) {
            println!("  {:>6.1}%  {:>7.3} ms/token  {:>5}x/token  {k}", 100.0 * t / total, 1e3 * t / m as f64, cnt / m);
        }
    }
    Ok(())
}

/// f32 to f16 bits, rounding to nearest even (the GPU's `half(f)`).
fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xff) as i32;
    let m = x & 0x7f_ffff;
    if e == 0xff {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7c00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e16 as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1;
    }
    sign | r as u16
}

/// One 32-value group of a KV row as kvq.cu stores it and reads it back: `qmax` 127 (8-bit) or 7 (4-bit).
fn kv_group_cpu(v: &[f32], qmax: f32) -> Vec<f32> {
    let am = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let s = am / qmax;
    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
    let sh = crate::quant::f16_to_f32(f32_to_f16(s));
    // through an integer, as the kernels: a value that rounds to 0 is +0
    v.iter().map(|x| ((x * inv).round_ties_even().clamp(-qmax, qmax) as i32) as f32 * sh).collect()
}

/// Check 8, the quantized KV of the full-attention layers: random K and V rows stored by kv_store and read by
/// kv_load4 (the code of qkvr_post, attn_decode, attn_b and attn_mma_b), against the same quantization on the
/// CPU: an 8-bit row for q8, a 4-bit row for q4, and for mix the 8-bit ring of the latest positions with the
/// older ones from the 4-bit store. The GPU and the CPU round the same way, so every value must match exactly.
fn kv_checks(dev: &Dev) -> Result<()> {
    println!("8. quantized KV cache against the CPU (stored by kv_store, read by kv_load4)");
    let (nkv, npos) = (8usize, 72usize);
    let mut r = Rng(0x51_7cc1_b727_220a);
    // rows of mixed magnitude: a few large values per group, as the keys after the clip
    let src: Vec<f32> = (0..2 * npos * nkv * 128).map(|i| r.f() * if i % 37 == 0 { 4.0 } else { 0.7 }).collect();
    for (label, r8, c4, step) in [("q8", npos, 0, npos), ("q4", 0, npos, npos), ("mix (ring of 16)", 16, npos, 16)] {
        let alloc = |n: usize| -> Result<(Option<super::dev::Buf>, u64)> {
            if n == 0 {
                return Ok((None, 0));
            }
            let (b, a) = dev.alloc(n)?;
            Ok((Some(b), a))
        };
        let mut keep = Vec::new();
        let mut addr = Vec::new();
        for n in [r8 * nkv * 128, r8 * nkv * 128, r8 * nkv * 8, r8 * nkv * 8, c4 * nkv * 64, c4 * nkv * 64, c4 * nkv * 8, c4 * nkv * 8] {
            let (b, a) = alloc(n)?;
            keep.push(b);
            addr.push(a);
        }
        let (db, da) = dev.alloc(128)?;
        {
            use objc2_metal::MTLBuffer;
            let mut bytes: Vec<u8> = addr.iter().flat_map(|a| a.to_le_bytes()).collect();
            for v in [r8 as i32, c4 as i32, nkv as i32, 0] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), db.contents().as_ptr() as *mut u8, bytes.len()) };
        }
        let (sb, sa) = dev.alloc(4 * src.len())?;
        let (ob, oa) = dev.alloc(4 * src.len())?;
        write_f32(&sb, &src);
        // positions in order, `step` at a time (the ring of mix is overwritten as by the engine)
        let warps = |n: usize| (2 * n * nkv * 32).div_ceil(256) as u32;
        let mut p0 = 0;
        while p0 < npos {
            let n = step.min(npos - p0);
            dev.run(
                "selftest_kv_store",
                (warps(n), 1, 1),
                256,
                0,
                &[A::P(da), A::P(sa), A::P(oa), A::I(p0 as i32), A::I(n as i32), A::I(nkv as i32), A::I(0), A::I(npos as i32)],
            )?;
            p0 += n;
        }
        let last = npos - 1;
        dev.run(
            "selftest_kv_load",
            (warps(npos), 1, 1),
            256,
            0,
            &[A::P(da), A::P(sa), A::P(oa), A::I(0), A::I(npos as i32), A::I(nkv as i32), A::I(last as i32), A::I(npos as i32)],
        )?;
        let out = read_f32(&ob, src.len());
        let (mut wrong, mut worst_err, mut scale) = (0usize, 0f32, 0f32);
        for isv in 0..2 {
            for pos in 0..npos {
                let eight = r8 > 0 && last - pos < r8;
                for h in 0..nkv {
                    let o = ((isv * npos + pos) * nkv + h) * 128;
                    for gidx in 0..4 {
                        let v = &src[o + 32 * gidx..o + 32 * gidx + 32];
                        let c = kv_group_cpu(v, if eight { 127.0 } else { 7.0 });
                        for k in 0..32 {
                            let gpu = out[o + 32 * gidx + k];
                            if gpu.to_bits() != c[k].to_bits() {
                                wrong += 1;
                            }
                            worst_err = worst_err.max((gpu - v[k]).abs());
                            scale = scale.max(v[k].abs());
                        }
                    }
                }
            }
        }
        println!(
            "   {label:<17} {npos} positions x {nkv} heads x 128, K and V: {} values differ from the CPU; largest quantization error {:.3} of the largest value",
            wrong,
            worst_err / scale
        );
        if wrong > 0 {
            bail!("quantized KV {label} differs from the CPU");
        }
        drop(keep);
    }
    Ok(())
}

/// Check 9 (Metal 4 matrix units only): the prompt attention with its products on the matrix units (gemmt_attn_b,
/// the default on M5 and later) against attn_mma_b on the same random inputs, global and sliding-window. Both sum in
/// f32 in a different order, so the outputs agree to f32 rounding, not bit for bit.
fn attn_t_checks(dev: &Dev) -> Result<()> {
    if !dev.has_tensor() {
        println!("9. attention on the matrix units: no Metal 4 matrix units on this GPU, not checked");
        return Ok(());
    }
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (nkv, hd, nrel, t) = (2usize, 128usize, 16usize, 301usize);
    for (g, window) in [(8usize, 0usize), (8, 128), (4, 0)] {
        let nh = nkv * g;
        let extent = 64usize;
        let mut buf = |n: usize, s: f32| -> Result<(super::dev::Buf, u64)> {
            let v: Vec<f32> = (0..n).map(|_| r.f() * s).collect();
            let (b, a) = dev.alloc(4 * n)?;
            write_f32(&b, &v);
            Ok((b, a))
        };
        let (_q, q) = buf(t * nh * hd, 1.0)?;
        let (_rr, rr) = buf(t * nh * nrel, 0.5)?;
        let (_sk, sk) = buf(t * nh, 1.0)?;
        let (_gt, gt) = buf(t * nh * hd, 2.0)?;
        let (_rb, rb) = buf(extent * nrel, 0.5)?;
        let kv: Vec<u16> = (0..2 * t * nkv * hd).map(|_| f32_to_f16(r.f() * 3.0)).collect();
        let (kb, ka) = dev.alloc(2 * t * nkv * hd)?;
        let (vb, va) = dev.alloc(2 * t * nkv * hd)?;
        {
            use objc2_metal::MTLBuffer;
            let n = t * nkv * hd;
            unsafe {
                std::ptr::copy_nonoverlapping(kv.as_ptr(), kb.contents().as_ptr() as *mut u16, n);
                std::ptr::copy_nonoverlapping(kv[n..].as_ptr(), vb.contents().as_ptr() as *mut u16, n);
            }
        }
        let (_pos, pos) = dev.alloc(16)?;
        let mut outs = Vec::new();
        for kname in ["attn_mma_b", "gemmt_attn_b"] {
            let (ob, oa) = dev.alloc(4 * t * nh * hd)?;
            let nb = (8 / g).max(1);
            dev.run(
                kname,
                (nkv as u32, t.div_ceil(8 * nb) as u32, 1),
                (32 * g * nb) as u32,
                0,
                &[
                    A::P(q),
                    A::P(rr),
                    A::P(sk),
                    A::P(gt),
                    A::P(ka),
                    A::P(va),
                    A::P(rb),
                    A::P(pos),
                    A::P(oa),
                    A::I(nh as i32),
                    A::I(nkv as i32),
                    A::I(hd as i32),
                    A::I(nrel as i32),
                    A::I(extent as i32),
                    A::I(window as i32),
                    A::I(t as i32),
                    A::F(1.0 / (hd as f32).sqrt()),
                    A::I(t as i32),
                    A::P(0),
                ],
            )?;
            outs.push(read_f32(&ob, t * nh * hd));
        }
        let scale = outs[0].iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = outs[0].iter().zip(&outs[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let nan = outs[1].iter().filter(|v| !v.is_finite()).count();
        println!(
            "9. attention on the matrix units, {t} tokens, {nh} heads on {nkv}, window {window}: largest difference {:.2e} of the largest value",
            worst / scale
        );
        if nan > 0 || worst > 1e-4 * scale {
            bail!("gemmt_attn_b differs from attn_mma_b (window {window}, {g} heads per kv head)");
        }
    }
    Ok(())
}

/// The console's telemetry kernels against the CPU: the 5 most likely tokens of random softcapped logits and
/// their probabilities, the expert counts of a prompt chunk, the copy of one visit's experts.
fn trace_checks(dev: &Dev) -> Result<()> {
    let mut r = Rng(0x2545f4914f6cdd1d);
    let (n, cap) = (201_024usize, 30.0f32);
    let lg: Vec<f32> = (0..n).map(|_| r.f() * 40.0).collect();
    let (lb, la) = dev.alloc(4 * n)?;
    write_f32(&lb, &lg);
    let (ob, oa) = dev.alloc(4 * 10)?;
    dev.run("top_alts", (1, 1, 1), 1024, 0, &[A::P(la), A::I(n as i32), A::F(cap), A::P(oa)])?;
    let out = read_f32(&ob, 10);
    let capped: Vec<f64> = lg.iter().map(|&v| (cap as f64) * ((v / cap) as f64).tanh()).collect();
    let mx = capped.iter().cloned().fold(f64::MIN, f64::max);
    let z: f64 = capped.iter().map(|v| (v - mx).exp()).sum();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| capped[b].partial_cmp(&capped[a]).unwrap().then(a.cmp(&b)));
    let ids: Vec<usize> = out[..5].iter().map(|x| x.to_bits() as usize).collect();
    let p_err = (0..5).map(|j| ((out[5 + j] as f64) - (capped[order[j]] - mx).exp() / z).abs()).fold(0.0, f64::max);
    println!("   top_alts ({n} logits, softcap {cap}): ids {}, largest probability difference {p_err:.1e}",
        if ids == order[..5] { "equal" } else { "DIFFERENT" });
    if ids != order[..5] || p_err > 1e-5 {
        bail!("top_alts differs from the CPU: {ids:?} vs {:?}", &order[..5]);
    }

    let (na, ne) = (2048 * 8usize, 128usize);
    let ids: Vec<i32> = (0..na).map(|_| ((r.f() + 1.0) * 0.5 * ne as f32) as i32 % ne as i32).collect();
    let (ib, ia) = dev.alloc(4 * na)?;
    {
        use objc2_metal::MTLBuffer;
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), ib.contents().as_ptr() as *mut i32, na) };
    }
    let (hb, ha) = dev.alloc(4 * 2 * ne)?;
    write_f32(&hb, &vec![0.0; 2 * ne]);
    // the counts of the second visit (slot 1): the first must stay zero
    dev.run("route_hist_b", ((na.div_ceil(256) as u32).min(64), 1, 1), 256, 0, &[A::P(ia), A::I(na as i32), A::I(ne as i32), A::P(ha + 4 * ne as u64)])?;
    let got: Vec<i32> = read_f32(&hb, 2 * ne).iter().map(|x| x.to_bits() as i32).collect();
    let mut want = vec![0i32; 2 * ne];
    for &e in &ids {
        want[ne + e as usize] += 1;
    }
    println!("   route_hist_b ({na} assignments, {ne} experts): {}", if got == want { "equal" } else { "DIFFERENT" });
    if got != want {
        bail!("route_hist_b differs from the CPU");
    }

    let (wb, wa) = dev.alloc(4 * 8)?;
    write_f32(&wb, &(0..8).map(|j| j as f32 * 0.25).collect::<Vec<_>>());
    let (tib, tia) = dev.alloc(4 * 3 * 8)?;
    let (twb, twa) = dev.alloc(4 * 3 * 8)?;
    write_f32(&tib, &vec![0.0; 24]);
    write_f32(&twb, &vec![0.0; 24]);
    dev.run("route_trace", (1, 1, 1), 32, 0, &[A::P(ia), A::P(wa), A::P(tia), A::P(twa), A::I(2), A::I(8)])?;
    let ti: Vec<i32> = read_f32(&tib, 24).iter().map(|x| x.to_bits() as i32).collect();
    let tw = read_f32(&twb, 24);
    let ok = ti[..16].iter().all(|&v| v == 0) && ti[16..] == ids[..8] && (0..8).all(|j| tw[16 + j] == j as f32 * 0.25);
    println!("   route_trace (visit 2 of 3): {}", if ok { "equal" } else { "DIFFERENT" });
    if !ok {
        bail!("route_trace wrote the wrong place or values");
    }
    Ok(())
}
