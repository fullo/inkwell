//! The Metal device: one queue, the kernels compiled at startup from MSL source (no Xcode needed, as NVRTC
//! needs no CUDA toolkit), buffers addressed by 64-bit GPU addresses like the CUDA backend's device pointers.
//!
//! Every buffer lives in unified memory (storage mode shared): the CPU writes and reads it through `contents`,
//! the kernels through `gpuAddress` + offset passed in their argument block (Metal 3 GPU addresses). The kernels
//! reach the buffers only through those addresses, so every buffer is declared to each encoder with useResource.

use anyhow::{Context, Result, anyhow, bail};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Apple Silicon page size: buffers made from existing memory must start and end on a page.
pub const PAGE: usize = 16384;

/// One kernel argument, as in the CUDA backend: a GPU address, an int, a long or a float.
#[derive(Clone, Copy, Debug)]
pub enum A {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

/// Pack the arguments with the C layout rules (each at its own alignment), as the MSL struct reads them.
pub fn pack(args: &[A]) -> Vec<u8> {
    let mut v: Vec<u8> = Vec::with_capacity(8 * args.len() + 16);
    let mut put = |b: &[u8], align: usize| {
        while v.len() % align != 0 {
            v.push(0);
        }
        v.extend_from_slice(b);
    };
    for a in args {
        match *a {
            A::P(x) => put(&x.to_le_bytes(), 8),
            A::I(x) => put(&x.to_le_bytes(), 4),
            A::L(x) => put(&x.to_le_bytes(), 8),
            A::F(x) => put(&x.to_le_bytes(), 4),
        }
    }
    while v.len() % 16 != 0 || v.is_empty() {
        v.push(0);
    }
    v
}

pub struct Dev {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// the same source compiled again with language 4.0 and INKWELL_TENSOR: the `gemmt_` kernels on the matrix
    /// units of Metal 4 (M5 and later); None elsewhere or with INKWELL_METAL_NO_TENSOR=1
    lib_t: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    pipes: RefCell<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    /// every buffer the kernels may reach through an address
    bufs: RefCell<Vec<Buf>>,
    /// orders the batches sent without waiting: each one signals the next value, each new batch waits for the
    /// last value signalled (the buffers are untracked, so Metal itself does not order the batches' memory)
    event: Retained<ProtocolObject<dyn MTLEvent>>,
    event_n: std::cell::Cell<u64>,
    /// with the timestamp profile on: every kernel in an encoder of its own, its start and end sampled by the GPU
    stamps: RefCell<Option<Stamps>>,
}

/// GPU timestamps of the kernels launched since `stamps_start` (issue #61). Apple GPUs sample counters only at
/// stage boundaries (start and end of an encoder), not between dispatches: each kernel gets its own encoder of the
/// same command buffer, so the kernels run one after the other without the cost of a command buffer each.
struct Stamps {
    set: Retained<ProtocolObject<dyn MTLCounterSet>>,
    /// sample buffers, SAMPLES samples each (2 per kernel); the last one is being filled
    bufs: Vec<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    /// kernels launched so far
    n: usize,
    /// (CPU ns, GPU ticks) at the start, to convert the GPU ticks
    t0: (u64, u64),
    /// orders the encoders: the buffers are untracked, so without it the GPU could overlap two encoders
    fence: Retained<ProtocolObject<dyn MTLFence>>,
}

/// Samples of one counter sample buffer (MTLCounterResultTimestamp is 8 bytes; 32 KB per buffer is the documented
/// limit on Apple GPUs).
const SAMPLES: usize = 4096;

/// What the device offers, read once at startup (printed by `inkwell metal-test`).
pub struct Info {
    pub name: String,
    pub working_set: u64,
    pub max_buffer: usize,
    pub allocated: usize,
    pub unified: bool,
    pub metal3: bool,
}

impl Dev {
    /// Open the default GPU and compile `src` (MSL). `fast_math` false keeps IEEE rounding, as the CPU
    /// reference and the CUDA kernels (compiled without fast math) have.
    pub fn new(src: &str, fast_math: bool) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        if !device.supportsFamily(MTLGPUFamily::Metal3) {
            bail!("this GPU does not support Metal 3 (GPU addresses in buffers)");
        }
        let queue = device.newCommandQueue().ok_or_else(|| anyhow!("no Metal command queue"))?;
        let compile = |src: &str, v: MTLLanguageVersion| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(v);
            opts.setMathMode(if fast_math { MTLMathMode::Fast } else { MTLMathMode::Safe });
            device.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
        };
        // the tensor kernels: on the chips with matrix units in every GPU core (M5, M6, A19, A20), as llama.cpp
        // enables its tensor kernels (ggml-metal-device.m); INKWELL_METAL_TENSOR=1 tries on any Metal 4 GPU.
        // Compiled on a second thread while the main library compiles, so the start takes about as long as before.
        let name = device.name().to_string();
        let want_t = std::env::var_os("INKWELL_METAL_NO_TENSOR").is_none()
            && device.supportsFamily(MTLGPUFamily::Metal4)
            && (std::env::var_os("INKWELL_METAL_TENSOR").is_some() || ["M5", "M6", "A19", "A20"].iter().any(|m| name.contains(m)));
        let (lib, lib_t) = std::thread::scope(|sc| {
            let t = want_t.then(|| {
                sc.spawn(|| compile(&format!("#define INKWELL_TENSOR 1\n{src}"), MTLLanguageVersion::Version4_0).map_err(|e| e.localizedDescription().to_string()))
            });
            let lib = compile(src, MTLLanguageVersion::Version3_1);
            let lib_t = t.and_then(|h| match h.join().unwrap_or_else(|_| Err("panic".into())) {
                Ok(l) => Some(l),
                Err(e) => {
                    eprintln!("Metal: tensor kernels not available ({e}), prompt GEMMs on the simdgroup units");
                    None
                }
            });
            (lib, lib_t)
        });
        let lib = lib.map_err(|e| anyhow!("MSL compile error:\n{}", e.localizedDescription()))?;
        let event = device.newEvent().ok_or_else(|| anyhow!("no Metal event"))?;
        Ok(Dev {
            device,
            queue,
            lib,
            lib_t,
            pipes: RefCell::new(HashMap::new()),
            bufs: RefCell::new(Vec::new()),
            event,
            event_n: std::cell::Cell::new(0),
            stamps: RefCell::new(None),
        })
    }

    /// `metal-test --compile-only`: compile `src` on any Metal device, even one without Metal 3 (the virtual GPU of
    /// the CI runners), and build a pipeline for every kernel. Returns (kernels, pipelines that failed with their
    /// error, the tensor library: Some(error) if it did not compile, None if compiled or not tried).
    pub fn compile_check(src: &str) -> Result<(String, usize, Vec<(String, String)>, Option<String>)> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| anyhow!("no Metal device"))?;
        let compile = |src: &str, v: MTLLanguageVersion| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(v);
            opts.setMathMode(MTLMathMode::Safe);
            device.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
        };
        let lib = compile(src, MTLLanguageVersion::Version3_1).map_err(|e| anyhow!("MSL compile error:\n{}", e.localizedDescription()))?;
        let names = lib.functionNames();
        let mut failed = Vec::new();
        for i in 0..names.count() {
            let n = names.objectAtIndex(i).to_string();
            let r = lib
                .newFunctionWithName(&NSString::from_str(&n))
                .ok_or_else(|| "no function".to_string())
                .and_then(|f| device.newComputePipelineStateWithFunction_error(&f).map_err(|e| e.localizedDescription().to_string()));
            if let Err(e) = r {
                failed.push((n, e));
            }
        }
        let tensor = compile(&format!("#define INKWELL_TENSOR 1\n{src}"), MTLLanguageVersion::Version4_0)
            .err()
            .map(|e| e.localizedDescription().to_string());
        Ok((device.name().to_string(), names.count(), failed, tensor))
    }

    /// The `gemmt_` kernels (Metal 4 matrix units) are compiled.
    pub fn has_tensor(&self) -> bool {
        self.lib_t.is_some()
    }

    pub fn info(&self) -> Info {
        let d = &self.device;
        Info {
            name: d.name().to_string(),
            working_set: d.recommendedMaxWorkingSetSize(),
            max_buffer: d.maxBufferLength(),
            allocated: d.currentAllocatedSize(),
            unified: d.hasUnifiedMemory(),
            metal3: d.supportsFamily(MTLGPUFamily::Metal3),
        }
    }

    /// The compute pipeline of kernel `name`, built at its first use.
    fn pipe(&self, name: &str) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        if let Some(p) = self.pipes.borrow().get(name) {
            return Ok(p.clone());
        }
        let lib = match &self.lib_t {
            Some(l) if name.starts_with("gemmt_") => l,
            _ => &self.lib,
        };
        let f = lib.newFunctionWithName(&NSString::from_str(name)).with_context(|| format!("no kernel {name}"))?;
        let p = self
            .device
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| anyhow!("pipeline {name}: {}", e.localizedDescription()))?;
        self.pipes.borrow_mut().insert(name.to_string(), p.clone());
        Ok(p)
    }

    /// A new zeroed buffer in unified memory; returns its GPU address. A batch already started does not see it
    /// (each batch declares the buffers that exist when it starts): allocate between batches.
    pub fn alloc(&self, bytes: usize) -> Result<(Buf, u64)> {
        let b = self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked)
            .with_context(|| format!("Metal: cannot allocate {bytes} bytes"))?;
        let addr = b.gpuAddress();
        self.bufs.borrow_mut().push(b.clone());
        Ok((b, addr))
    }

    /// Wrap existing memory (page-aligned, e.g. the memory-mapped GGUF file) without copying it.
    ///
    /// # Safety
    /// `ptr..ptr+bytes` must stay mapped as long as the device lives; `ptr` and `bytes` must be multiples of PAGE.
    pub unsafe fn wrap(&self, ptr: *const u8, bytes: usize) -> Result<(Buf, u64)> {
        if ptr as usize % PAGE != 0 || bytes % PAGE != 0 {
            bail!("Metal: memory to wrap must be page-aligned ({ptr:p}, {bytes})");
        }
        let p = NonNull::new(ptr as *mut c_void).context("null pointer")?;
        let b = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                p,
                bytes,
                MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
                None,
            )
        }
        .with_context(|| format!("Metal: cannot wrap {bytes} bytes"))?;
        let addr = b.gpuAddress();
        self.bufs.borrow_mut().push(b.clone());
        Ok((b, addr))
    }

    /// Start a batch of kernels: they run in order, each one seeing the writes of the previous ones.
    pub fn batch(&self) -> Result<Batch> {
        let cb = self.queue.commandBuffer().context("no command buffer")?;
        if self.event_n.get() > 0 {
            cb.encodeWaitForEvent_value(&self.event, self.event_n.get());
        }
        // concurrent encoder: kernels may overlap unless a barrier separates them; `launch` puts a barrier before
        // every kernel except those the caller marks as independent of the previous one (INKWELL_METAL_SERIAL=1:
        // the serial encoder, every kernel after the previous one)
        let concurrent = std::env::var_os("INKWELL_METAL_SERIAL").is_none();
        let enc = if concurrent {
            cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            cb.computeCommandEncoder()
        }
        .context("no compute encoder")?;
        self.use_all(&enc);
        Ok(Batch { cb, enc: RefCell::new(enc), n: std::cell::Cell::new(0), concurrent })
    }

    /// Declare every buffer to an encoder (the kernels reach them through addresses).
    fn use_all(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        for b in self.bufs.borrow().iter() {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**b);
            enc.useResource_usage(r, MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
    }

    /// The timestamp profile can run: the GPU samples counters at encoder boundaries and has a timestamp set.
    pub fn can_stamp(&self) -> bool {
        self.device.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) && self.timestamp_set().is_some()
    }

    fn timestamp_set(&self) -> Option<Retained<ProtocolObject<dyn MTLCounterSet>>> {
        let sets = self.device.counterSets()?;
        (0..sets.count()).map(|i| sets.objectAtIndex(i)).find(|s| s.name().to_string() == unsafe { MTLCommonCounterSetTimestamp }.to_string())
    }

    fn cpu_gpu_now(&self) -> (u64, u64) {
        let (mut c, mut g) = (0u64, 0u64);
        unsafe { self.device.sampleTimestamps_gpuTimestamp(NonNull::from(&mut c), NonNull::from(&mut g)) };
        (c, g)
    }

    /// Start timing every kernel launched from now on with GPU timestamps (no batch may be open).
    pub fn stamps_start(&self) -> Result<()> {
        let set = self.timestamp_set().context("Metal: no timestamp counter set")?;
        let fence = self.device.newFence().context("Metal: no fence")?;
        *self.stamps.borrow_mut() = Some(Stamps { set, bufs: Vec::new(), n: 0, t0: self.cpu_gpu_now(), fence });
        Ok(())
    }

    pub fn stamping(&self) -> bool {
        self.stamps.borrow().is_some()
    }

    /// Stop, after every batch has completed: the GPU time of each kernel launched since `stamps_start`, in seconds,
    /// in launch order (None for a kernel whose samples the GPU did not write).
    pub fn stamps_take(&self) -> Result<Vec<Option<f64>>> {
        let Some(st) = self.stamps.borrow_mut().take() else { return Ok(Vec::new()) };
        let t1 = self.cpu_gpu_now();
        // ns per GPU tick (Apple documents the CPU timestamp in nanoseconds; on Apple GPUs the ratio is about 1)
        let dg = t1.1.saturating_sub(st.t0.1);
        let scale = if dg > 0 { t1.0.saturating_sub(st.t0.0) as f64 / dg as f64 } else { 1.0 };
        let mut ticks = Vec::with_capacity(2 * st.n);
        for (i, b) in st.bufs.iter().enumerate() {
            let used = (2 * st.n - i * SAMPLES).min(SAMPLES);
            let data = unsafe { b.resolveCounterRange(objc2_foundation::NSRange { location: 0, length: used }) }
                .context("Metal: counter samples not resolved")?;
            let bytes = unsafe { data.as_bytes_unchecked() };
            ticks.extend(bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())));
        }
        Ok(ticks
            .chunks_exact(2)
            .map(|p| {
                let (a, b) = (p[0], p[1]);
                // MTLCounterErrorValue (u64::MAX) or 0: not sampled
                (a != 0 && b != u64::MAX && a != u64::MAX && b >= a).then(|| (b - a) as f64 * scale * 1e-9)
            })
            .collect())
    }

    /// With the timestamp profile on: close the encoder of the previous kernel and open one whose start and end are
    /// sampled, for the kernel about to be encoded.
    fn stamp_encoder(&self, b: &Batch) -> Result<()> {
        let mut st = self.stamps.borrow_mut();
        let Some(st) = st.as_mut() else { return Ok(()) };
        let k = 2 * st.n;
        if k / SAMPLES >= st.bufs.len() {
            let d = MTLCounterSampleBufferDescriptor::new();
            d.setCounterSet(Some(&st.set));
            d.setStorageMode(MTLStorageMode::Shared);
            unsafe { d.setSampleCount(SAMPLES) };
            let sb = self
                .device
                .newCounterSampleBufferWithDescriptor_error(&d)
                .map_err(|e| anyhow!("Metal: counter sample buffer: {}", e.localizedDescription()))?;
            st.bufs.push(sb);
        }
        let pass = MTLComputePassDescriptor::new();
        pass.setDispatchType(MTLDispatchType::Serial);
        let att = unsafe { pass.sampleBufferAttachments().objectAtIndexedSubscript(0) };
        att.setSampleBuffer(Some(&st.bufs[k / SAMPLES]));
        unsafe {
            att.setStartOfEncoderSampleIndex(k % SAMPLES);
            att.setEndOfEncoderSampleIndex(k % SAMPLES + 1);
        }
        st.n += 1;
        {
            let prev = b.enc.borrow();
            prev.updateFence(&st.fence);
            prev.endEncoding();
        }
        let enc = b.cb.computeCommandEncoderWithDescriptor(&pass).context("no compute encoder")?;
        enc.waitForFence(&st.fence);
        self.use_all(&enc);
        *b.enc.borrow_mut() = enc;
        Ok(())
    }

    /// Queue kernel `name` on a grid of `grid` threadgroups of `block` threads, with `smem` bytes of dynamic
    /// threadgroup memory (bound at index 0) and the arguments packed in one block (buffer index 0).
    pub fn launch(&self, b: &Batch, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        self.launch_after(b, name, grid, block, smem, args, true)
    }

    /// `launch`; `after_previous` false: the kernel does not read what the kernels since the last barrier write,
    /// nor write what they read or write, so it may run alongside them.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_after(&self, b: &Batch, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A], after_previous: bool) -> Result<()> {
        let p = self.pipe(name)?;
        self.stamp_encoder(b)?;
        let enc = b.enc.borrow();
        if b.concurrent && after_previous && b.n.get() > 0 && !self.stamping() {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        if block as usize > p.maxTotalThreadsPerThreadgroup() {
            bail!("kernel {name}: {block} threads per threadgroup, at most {}", p.maxTotalThreadsPerThreadgroup());
        }
        enc.setComputePipelineState(&p);
        let bytes = pack(args);
        unsafe {
            enc.setBytes_length_atIndex(NonNull::new(bytes.as_ptr() as *mut c_void).unwrap(), bytes.len(), 0);
            if smem > 0 {
                enc.setThreadgroupMemoryLength_atIndex((smem as usize).div_ceil(16) * 16, 0);
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: grid.0 as usize, height: grid.1 as usize, depth: grid.2 as usize },
            MTLSize { width: block as usize, height: 1, depth: 1 },
        );
        b.n.set(b.n.get() + 1);
        Ok(())
    }

    /// Send a batch to the GPU without waiting for it. The next batch starts after it (event), so waiting for a
    /// later batch waits for this one too.
    pub fn commit(&self, b: Batch) -> Pending {
        b.enc.borrow().endEncoding();
        let n = self.event_n.get() + 1;
        b.cb.encodeSignalEvent_value(&self.event, n);
        self.event_n.set(n);
        b.cb.commit();
        Pending { cb: b.cb }
    }

    /// One kernel, run to completion (tests and one-off work).
    pub fn run(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let b = self.batch()?;
        self.launch(&b, name, grid, block, smem, args)?;
        b.wait()
    }
}

/// A command buffer being filled with kernels (the Metal counterpart of the work queued on a CUDA stream).
pub struct Batch {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// replaced for every kernel while the timestamp profile is on
    enc: RefCell<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// kernels queued so far
    pub n: std::cell::Cell<usize>,
    concurrent: bool,
}

impl Batch {
    /// Send the batch to the GPU and wait for it.
    /// Send, wait, and return the GPU time of the batch (profiling).
    pub fn wait_timed(self) -> Result<f64> {
        self.enc.borrow().endEncoding();
        self.cb.commit();
        self.cb.waitUntilCompleted();
        if let Some(e) = self.cb.error() {
            bail!("Metal command buffer failed: {}", e.localizedDescription());
        }
        Ok(self.cb.GPUEndTime() - self.cb.GPUStartTime())
    }

    pub fn wait(self) -> Result<()> {
        self.enc.borrow().endEncoding();
        self.cb.commit();
        self.cb.waitUntilCompleted();
        if let Some(e) = self.cb.error() {
            bail!("Metal command buffer failed: {}", e.localizedDescription());
        }
        Ok(())
    }
}

/// A batch sent to the GPU and not waited for.
pub struct Pending {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl Pending {
    pub fn wait(self) -> Result<()> {
        self.cb.waitUntilCompleted();
        if let Some(e) = self.cb.error() {
            bail!("Metal command buffer failed: {}", e.localizedDescription());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct AddArgs { device float* p; int n; };
kernel void add1(constant AddArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < a.n) a.p[i] += 1.0f;
}
"#;

    /// The timestamp profile: every kernel timed, across several sample buffers and batches, and the kernels still
    /// run one after the other (each one adds 1 to what the previous one wrote).
    #[test]
    fn stamps_time_every_kernel_in_order() {
        // a GPU without Metal 3 (the virtual GPU of the CI runners) or without counters: nothing to test
        let Ok(dev) = Dev::new(SRC, false) else { return };
        if !dev.can_stamp() {
            return;
        }
        let n = 4096;
        let (buf, addr) = dev.alloc(4 * n).unwrap();
        let k = 2500; // more than one sample buffer (2048 kernels each)
        dev.stamps_start().unwrap();
        for half in 0..2 {
            let b = dev.batch().unwrap();
            for _ in 0..k / 2 {
                dev.launch(&b, "add1", ((n / 256) as u32, 1, 1), 256, 0, &[A::P(addr), A::I(n as i32)]).unwrap();
            }
            if half == 0 {
                dev.commit(b).wait().unwrap();
            } else {
                b.wait().unwrap();
            }
        }
        let t = dev.stamps_take().unwrap();
        assert_eq!(t.len(), k);
        let timed = t.iter().flatten().count();
        assert!(timed > k * 9 / 10, "only {timed} of {k} kernels timed");
        let total: f64 = t.iter().flatten().sum();
        assert!(total > 0.0 && total < 5.0, "total {total} s");
        let v = unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const f32, n) };
        assert!(v.iter().all(|&x| x == k as f32), "kernels overlapped: {} {}", v[0], v[n - 1]);
        eprintln!("{timed} of {k} kernels timed, {:.3} ms in all", total * 1e3);
        assert!(!dev.stamping());
    }
}
