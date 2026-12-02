//! wgpu execution: one `Device` per adapter, cached pipelines, storage buffers.
//!
//! Binding layout (see gpusync-codegen): input arrays, output, then `gs_params`
//! (scalars and `n`, one 32-bit word each). The grid is 2-D to go beyond 65,535 groups.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gpusync_runtime::{BackendError, DeviceInfo};

pub const WORKGROUP_SIZE: u32 = 256;

pub struct WgDevice {
    pub info: DeviceInfo,
    pub(crate) adapter_idx: usize,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    max_groups_per_dim: u32,
    kernels: Mutex<HashMap<String, Arc<WgKernel>>>,
    staging_pool: Mutex<HashMap<(usize, bool), Vec<Staging>>>,
    pool: Arc<BufPool>,
    /// Grouping of several dispatches into a single CommandEncoder (`gs.batch()`).
    batch: Mutex<BatchState>,
    /// Automatic batching: launches and copies are recorded into the batch encoder even outside
    /// `gs.batch()`, and submitted every `MAX_PASSES` passes or before anything that waits for them (read,
    /// upload, sync, present). Off by default (`GPUSYNC_AUTOBATCH=1`): measured slower on Apple M5 Pro, since
    /// buffers freed inside a batch wait for its submission before the pool reuses them.
    auto_batch: bool,
    /// Key in `OPEN` (e.g. `vulkan:1`).
    key: String,
    /// Why the driver lost the device (Windows TDR, crash…), if lost.
    lost: Arc<Mutex<Option<String>>>,
    /// Last uncaptured wgpu error (validation / OOM outside an explicit scope).
    uncaptured: Arc<Mutex<Option<String>>>,
    /// Batches rejected by wgpu at submission: reading or reusing what they were meant to write is an
    /// error (never a silently wrong result, goal O2).
    failed: Mutex<HashMap<u64, String>>,
    any_failed: AtomicBool,
    /// Recording of a graph (`gs.compile`), between `begin_capture` and `end_capture`.
    capture: Mutex<Option<Capture>>,
    /// Native Metal kernels (MSL compiled by Metal as is, `PASSTHROUGH_SHADERS`).
    pub msl: bool,
    /// Metal pipelines of the concurrent graph replay, by kernel code.
    #[cfg(target_vendor = "apple")]
    native_pipes: Mutex<crate::native::PipelineCache>,
}

/// Is `code` a Metal Shading Language module (native kernel) rather than WGSL?
pub fn is_msl(code: &str) -> bool {
    code.trim_start().starts_with("#include <metal_stdlib>")
}

/// Operation of a captured graph, replayed as is by `WgDevice::replay`.
enum Op {
    Dispatch {
        pipeline: wgpu::ComputePipeline,
        bind: wgpu::BindGroup,
        groups: (u32, u32),
        /// Bound buffers in binding order and whether the kernel writes each (dependency analysis).
        bufs: Vec<(wgpu::Buffer, bool)>,
        #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
        // read by the Metal replay only
        kernel: KernelRef,
    },
    Copy {
        src: wgpu::Buffer,
        src_off: u64,
        dst: wgpu::Buffer,
        dst_off: u64,
        len: u64,
    },
}

/// A compiled kernel of the device's cache (never removed while the device lives).
#[derive(Clone, Copy)]
struct KernelRef(#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))] *const WgKernel);
unsafe impl Send for KernelRef {}
unsafe impl Sync for KernelRef {}

/// What `begin_capture` records while the work still runs normally.
#[derive(Default)]
struct Capture {
    ops: Vec<Op>,
    /// Parameter buffers of the launches and host data written during the capture (constants).
    keep: Vec<WgBuffer>,
    /// Every buffer an operation reads or writes.
    used: HashSet<wgpu::Buffer>,
    /// Host reads during the capture: their values may have steered the Python code, which the
    /// replay does not run again.
    host_reads: usize,
    /// Device copies of the zero-copy buffers read by the capture (see `snapshot`).
    snapshots: HashMap<wgpu::Buffer, wgpu::Buffer>,
}

/// Commands captured once and replayed in a single submission (`gs.compile`). The buffers they use
/// never go back to the shared pool while the graph lives: those freed during the capture belong to the
/// graph, the others are pinned (dropped instead of reused when their array is released).
pub struct WgGraph {
    ops: Vec<Op>,
    /// Concurrent Metal replay, built on the first replay (None: unavailable, serial wgpu replay).
    #[cfg(target_vendor = "apple")]
    native: OnceLock<Option<crate::native::NativePlan>>,
    keep: Vec<WgBuffer>,
    owned: Vec<wgpu::Buffer>,
    pinned: Vec<wgpu::Buffer>,
    pool: Arc<BufPool>,
    pub host_reads: usize,
}

/// Dependency levels of the dispatches between copies (read after write, write after read or write on the same
/// buffer): dispatches of one level are independent. Returns (level of each op, number of levels).
#[allow(clippy::mutable_key_type)]
fn dependency_levels(ops: &[Op]) -> (Vec<usize>, usize) {
    let mut level = vec![0usize; ops.len()];
    let mut last_w: HashMap<&wgpu::Buffer, usize> = HashMap::new();
    let mut last_r: HashMap<&wgpu::Buffer, usize> = HashMap::new();
    let mut base = 0usize; // copies are full barriers
    let mut top = 0usize;
    for (i, op) in ops.iter().enumerate() {
        match op {
            Op::Copy { .. } => {
                base = top + 1;
                level[i] = base;
                top = base;
                base += 1;
                last_w.clear();
                last_r.clear();
            }
            Op::Dispatch { bufs, .. } => {
                let mut l = base;
                for (b, w) in bufs {
                    if let Some(&x) = last_w.get(b) {
                        l = l.max(x + 1);
                    }
                    if *w {
                        if let Some(&x) = last_r.get(b) {
                            l = l.max(x + 1);
                        }
                    }
                }
                level[i] = l;
                top = top.max(l);
                for (b, w) in bufs {
                    if *w {
                        last_w.insert(b, l);
                        last_r.insert(b, l);
                    } else {
                        let e = last_r.entry(b).or_insert(l);
                        *e = (*e).max(l);
                    }
                }
            }
        }
    }
    (level, if ops.is_empty() { 0 } else { top + 1 })
}

impl WgGraph {
    /// Number of dependency levels of the dispatches (a lower bound of the barriers a concurrent replay needs).
    pub fn levels(&self) -> usize {
        dependency_levels(&self.ops).1
    }

    pub fn dispatches(&self) -> usize {
        self.ops
            .iter()
            .filter(|o| matches!(o, Op::Dispatch { .. }))
            .count()
    }

    pub fn copies(&self) -> usize {
        self.ops.len() - self.dispatches()
    }

    /// Device memory owned by the graph (buffers freed during the capture, constants, parameters).
    pub fn owned_bytes(&self) -> u64 {
        self.owned.iter().map(|b| b.size()).sum::<u64>()
            + self.keep.iter().map(|b| b.buf.size()).sum::<u64>()
    }
}

impl Drop for WgGraph {
    fn drop(&mut self) {
        self.pool.unpin(&self.pinned);
        for buf in self.owned.drain(..) {
            self.pool.give(buf);
        }
    }
}

/// Command batch of the device, shared by every thread. Its lock covers submission:
/// as soon as a thread gets it, every withdrawn batch is already queued, in order.
#[derive(Default)]
struct BatchState {
    depth: usize,
    /// Number of the current batch (from 1), changed at each new encoder.
    id: u64,
    encoder: Option<wgpu::CommandEncoder>,
    keep: Vec<WgBuffer>,
    /// Passes recorded in the current encoder: submitted every `MAX_PASSES` (Metal loses the device beyond
    /// 2,048 compute passes in one command buffer).
    passes: usize,
}

/// Passes per submitted command buffer (explicit `gs.batch()` and automatic batching alike).
const MAX_PASSES: usize = 256;

impl BatchState {
    fn open(&mut self, device: &wgpu::Device) -> &mut wgpu::CommandEncoder {
        if self.encoder.is_none() {
            self.id += 1;
        }
        self.encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()))
    }
}

pub struct WgKernel {
    pipeline: wgpu::ComputePipeline,
    /// Source (WGSL or MSL): the concurrent replay compiles its own Metal pipeline from it.
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    code: String,
    layout: wgpu::BindGroupLayout,
    n_inputs: usize,
    n_outputs: usize,
    has_fparams: bool,
    /// Inputs written by the kernel (explicit-mode gs.Out).
    writable: Vec<bool>,
    /// Threads per group (`@workgroup_size` of the module).
    workgroup: u32,
}

/// Launch ready to record: bindings, grid, and parameter buffers to keep alive until
/// submission.
struct Call {
    bind: wgpu::BindGroup,
    groups: (u32, u32),
    keep: Vec<WgBuffer>,
}

impl Call {
    fn record(&self, enc: &mut wgpu::CommandEncoder, k: &WgKernel) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&k.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
    }
}

pub struct WgBuffer {
    pub(crate) buf: wgpu::Buffer,
    pub bytes: usize,
    /// Pool to return the buffer to (allocated by `alloc`); `None` for wrapped host memory.
    pool: Option<Arc<BufPool>>,
    /// Last batch that uses this buffer, and last batch that writes it (0: none).
    used_lot: AtomicU64,
    written_lot: AtomicU64,
}

impl WgBuffer {
    fn new(buf: wgpu::Buffer, bytes: usize, pool: Option<Arc<BufPool>>) -> Self {
        WgBuffer {
            buf,
            bytes,
            pool,
            used_lot: AtomicU64::new(0),
            written_lot: AtomicU64::new(0),
        }
    }
}

impl Drop for WgBuffer {
    fn drop(&mut self) {
        if let Some(p) = &self.pool {
            p.give(self.buf.clone());
        }
    }
}

/// Released buffers, reused by later calls: a fresh buffer is zero-filled by wgpu
/// on first use (expensive on unified memory). wgpu's single queue orders
/// submissions and tracks usage: a returned buffer can be reused right away. Size rounded up
/// to a power of two up to 64 MiB, exact beyond; 8 GiB in all (a training step of a few hundred MB per
/// layer cycles through several GiB: beyond the cap, buffers are destroyed and later recreated, zero-filled).
#[derive(Default)]
struct BufPool {
    free: Mutex<(HashMap<u64, Vec<wgpu::Buffer>>, u64)>,
    /// During a batch (`true`), returned buffers wait for submission: recorded
    /// commands may still use them.
    deferred: Mutex<(bool, Vec<wgpu::Buffer>)>,
    /// During a capture: buffers returned meanwhile (they will belong to the graph); reused by the later
    /// passes of the capture, like `take_deferred`.
    capturing: AtomicBool,
    captured: Mutex<Vec<wgpu::Buffer>>,
    /// Buffers used by live graphs (reference count): released instead of reused.
    pinned: Mutex<HashMap<wgpu::Buffer, usize>>,
    n_pinned: AtomicUsize,
}

const POOL_POW2_MAX: u64 = 64 << 20;
const POOL_MAX_TOTAL: u64 = 8 << 30;
const STAGING_MAX_PER_KEY: usize = 6;
const FAST_UPLOAD_MAX: usize = 4 << 20;

fn capacity(bytes: usize) -> u64 {
    let b = aligned(bytes);
    if b <= POOL_POW2_MAX {
        b.next_power_of_two()
    } else {
        b
    }
}

impl BufPool {
    fn push_free(&self, buf: wgpu::Buffer) {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let size = buf.size();
        if g.1 + size <= POOL_MAX_TOTAL {
            g.0.entry(size).or_default().push(buf);
            g.1 += size;
        }
    }

    fn give(&self, buf: wgpu::Buffer) {
        if self.n_pinned.load(Ordering::Acquire) > 0
            && self
                .pinned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&buf)
        {
            return; // a graph still uses it: wgpu frees it with the graph's last reference
        }
        if self.capturing.load(Ordering::Acquire) {
            let mut c = self.captured.lock().unwrap_or_else(|e| e.into_inner());
            if self.capturing.load(Ordering::Acquire) {
                c.push(buf);
                return;
            }
        }
        {
            let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            if d.0 {
                d.1.push(buf);
                return;
            }
        }
        self.push_free(buf);
    }

    /// Puts pending buffers back into the pool, then keeps (`on`) or stops deferring the next ones.
    /// To be called under the batch lock, once its commands are submitted.
    fn drain_deferred(&self, on: bool) {
        let items = {
            let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            d.0 = on;
            std::mem::take(&mut d.1)
        };
        for buf in items {
            self.push_free(buf);
        }
    }

    fn take(&self, size: u64) -> Option<wgpu::Buffer> {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let b = g.0.get_mut(&size)?.pop()?;
        g.1 -= size;
        Some(b)
    }

    /// A buffer returned during the current batch, to be used as the **output of a later pass of the
    /// same batch**: passes run in recording order and wgpu orders their accesses, so the earlier passes
    /// that read it are done before it is written. Never for `queue.write_buffer` destinations, which run
    /// before the batch's passes (`storage_init` uses `alloc_fresh`; uploads go through `write_at`, which
    /// submits the batch first when the buffer belongs to it).
    /// A buffer returned during the capture, for the output of a later pass (same reasoning as
    /// `take_deferred`: the replay runs the passes in the same order).
    fn take_captured(&self, size: u64) -> Option<wgpu::Buffer> {
        if !self.capturing.load(Ordering::Acquire) || !*CAPTURE_REUSE {
            return None;
        }
        let mut c = self.captured.lock().unwrap_or_else(|e| e.into_inner());
        let pos = c.iter().rposition(|b| b.size() == size)?;
        Some(c.swap_remove(pos))
    }

    fn start_capture(&self) {
        self.captured
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.capturing.store(true, Ordering::Release);
    }

    /// Ends the capture and returns the buffers released during it.
    fn stop_capture(&self) -> Vec<wgpu::Buffer> {
        let mut c = self.captured.lock().unwrap_or_else(|e| e.into_inner());
        self.capturing.store(false, Ordering::Release);
        std::mem::take(&mut *c)
    }

    fn pin(&self, bufs: &[wgpu::Buffer]) {
        let mut p = self.pinned.lock().unwrap_or_else(|e| e.into_inner());
        for b in bufs {
            *p.entry(b.clone()).or_default() += 1;
        }
        self.n_pinned.store(p.len(), Ordering::Release);
    }

    fn unpin(&self, bufs: &[wgpu::Buffer]) {
        let mut p = self.pinned.lock().unwrap_or_else(|e| e.into_inner());
        for b in bufs {
            if let Some(n) = p.get_mut(b) {
                *n -= 1;
                if *n == 0 {
                    p.remove(b);
                }
            }
        }
        self.n_pinned.store(p.len(), Ordering::Release);
    }

    fn take_deferred(&self, size: u64) -> Option<wgpu::Buffer> {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if !d.0 {
            return None;
        }
        let pos = d.1.iter().rposition(|b| b.size() == size)?;
        Some(d.1.swap_remove(pos))
    }
}

/// Buffers freed during a capture are reused by its later launches (`GPUSYNC_CAPTURE_REUSE=0`: never, more memory
/// but fewer dependencies between launches for the concurrent replay).
static CAPTURE_REUSE: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| !std::env::var("GPUSYNC_CAPTURE_REUSE").is_ok_and(|v| v == "0"));

static OPEN: OnceLock<Mutex<HashMap<String, Arc<WgDevice>>>> = OnceLock::new();

fn err(what: &str, e: impl std::fmt::Display) -> BackendError {
    BackendError(format!("wgpu: {what} ({e})"))
}

/// Size aligned to 4 bytes (a wgpu copy constraint), never zero.
fn aligned(bytes: usize) -> u64 {
    (bytes.max(4) as u64).div_ceil(4) * 4
}

/// Transfer chunk for `bytes` bytes: at most `chunk`, a multiple of 4 bytes, at least 4.
fn chunk_bytes(chunk: usize, bytes: usize) -> usize {
    (chunk.min(bytes) / 4 * 4).max(4)
}

impl WgDevice {
    /// Clear error if the driver lost the device (it is then forgotten and will be reopened
    /// on the next `open`), or if an uncaptured wgpu error happened.
    fn check(&self) -> Result<(), BackendError> {
        let lost = self.lost.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(reason) = lost {
            if let Some(open) = OPEN.get() {
                let mut open = open.lock().unwrap_or_else(|e| e.into_inner());
                if open
                    .get(&self.key)
                    .is_some_and(|d| std::ptr::eq(&**d, self))
                {
                    open.remove(&self.key);
                }
            }
            return Err(BackendError(format!(
                "wgpu: the driver lost the device {} ({reason}). On Windows, a computation longer \
                 than ~2 s on a GPU is interrupted (TDR): reduce the size of the call or choose a faster \
                 GPU. The device will be reopened on the next call.",
                self.info.name
            )));
        }
        if let Some(msg) = self
            .uncaptured
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(BackendError(format!(
                "wgpu: error on {} ({msg})",
                self.info.name
            )));
        }
        Ok(())
    }

    /// Storage buffer initialized from the pool (no GPU allocation once warm). Written by
    /// `queue.write_buffer`, hence never a buffer returned during the current batch (`alloc_fresh`).
    fn storage_init(&self, contents: &[u8]) -> Result<WgBuffer, BackendError> {
        let buf = self.alloc_fresh(contents.len())?;
        if contents.len().is_multiple_of(4) {
            if !contents.is_empty() {
                self.queue.write_buffer(&buf.buf, 0, contents);
            }
        } else {
            let mut data = contents.to_vec();
            data.resize(aligned(contents.len()) as usize, 0);
            self.queue.write_buffer(&buf.buf, 0, &data);
        }
        Ok(buf)
    }

    fn lock_batch(&self) -> std::sync::MutexGuard<'_, BatchState> {
        self.batch.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `f` under wgpu error scopes (per thread, without waiting for the GPU): a validation
    /// or memory error becomes the error of this operation.
    fn guarded<T>(&self, what: &str, f: impl FnOnce() -> T) -> Result<T, BackendError> {
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = f();
        let errors = [
            pollster::block_on(validation.pop()),
            pollster::block_on(oom.pop()),
        ];
        if let Some(e) = errors.into_iter().flatten().next() {
            self.check()?;
            return Err(BackendError(format!(
                "wgpu: {what} on {} ({e})",
                self.info.name
            )));
        }
        Ok(r)
    }

    /// Error if `buf` was to be written by a rejected batch.
    pub(crate) fn check_buf(&self, buf: &WgBuffer) -> Result<(), BackendError> {
        if !self.any_failed.load(Ordering::Acquire) {
            return Ok(());
        }
        let lot = buf.written_lot.load(Ordering::Acquire);
        match self
            .failed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&lot)
        {
            Some(m) => Err(BackendError(format!("result not computed: {m}"))),
            None => Ok(()),
        }
    }

    /// Submits the current batch, under its lock: no other thread can record, read or
    /// take back a buffer between removing the encoder and queuing it.
    fn submit_lot(&self, b: &mut BatchState, keep_deferring: bool) -> Result<(), BackendError> {
        let mut r = Ok(());
        if let Some(enc) = b.encoder.take() {
            r = self.guarded("command batch rejected", || {
                self.queue.submit([enc.finish()]);
            });
            if let Err(e) = &r {
                self.failed
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(b.id, e.0.clone());
                self.any_failed.store(true, Ordering::Release);
            }
        }
        b.keep.clear();
        b.passes = 0;
        self.pool.drain_deferred(keep_deferring);
        r
    }

    /// Opens the encoder that records a pass: the explicit batch, or the automatic one (then buffers given
    /// back to the pool wait for the submission, as in a batch). Returns false if neither applies.
    fn recording(&self, b: &mut BatchState) -> bool {
        if b.depth == 0 && !self.auto_batch {
            return false;
        }
        if b.depth == 0 && b.encoder.is_none() {
            self.pool.drain_deferred(true);
        }
        true
    }

    /// After a recorded pass: submits the encoder every `MAX_PASSES` passes (staying in the batch).
    fn count_pass(&self, b: &mut BatchState) -> Result<(), BackendError> {
        b.passes += 1;
        if b.passes >= MAX_PASSES {
            let deferring = b.depth > 0;
            self.submit_lot(b, deferring)?;
        }
        Ok(())
    }

    /// Opens a command batch: the following `launch` and `copy` share a single `CommandEncoder`.
    pub fn begin_batch(&self) {
        let mut b = self.lock_batch();
        if b.depth == 0 {
            self.pool.drain_deferred(true); // no pending command: defer from here
        }
        b.depth += 1;
    }

    /// Submits the current `CommandEncoder` immediately (if a batch is active), without leaving the batch.
    pub fn flush_batch(&self) -> Result<(), BackendError> {
        let mut b = self.lock_batch();
        let deferring = b.depth > 0;
        self.submit_lot(&mut b, deferring)
    }

    /// Closes the current command batch and submits the `CommandEncoder` when the depth drops back to 0.
    pub fn end_batch(&self) -> Result<(), BackendError> {
        {
            let mut b = self.lock_batch();
            b.depth = b.depth.saturating_sub(1);
            if b.depth > 0 {
                return Ok(());
            }
            self.submit_lot(&mut b, false)?;
        }
        self.check()
    }

    /// Device copy of a zero-copy (host memory) buffer, taken once at capture time: the graph reads it
    /// instead of host memory, which may be freed or changed after the capture (closure arrays are
    /// frozen anyway). Recorded in the capture's batch, not among the replayed operations.
    fn snapshot(
        &self,
        b: &mut BatchState,
        c: &mut Capture,
        buf: &WgBuffer,
    ) -> Result<wgpu::Buffer, BackendError> {
        if let Some(s) = c.snapshots.get(&buf.buf) {
            return Ok(s.clone());
        }
        let size = capacity(buf.bytes);
        let snap = self.guarded("allocation rejected", || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpusync-graph-snapshot"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })?;
        b.open(&self.device)
            .copy_buffer_to_buffer(&buf.buf, 0, &snap, 0, aligned(buf.bytes));
        c.snapshots.insert(buf.buf.clone(), snap.clone());
        Ok(snap)
    }

    /// Bind group of a captured launch with its zero-copy buffers replaced by snapshots.
    fn graph_bind(
        &self,
        b: &mut BatchState,
        c: &mut Capture,
        k: &WgKernel,
        inputs: &[&WgBuffer],
        outs: &[&WgBuffer],
        call: &Call,
    ) -> Result<wgpu::BindGroup, BackendError> {
        let mut bufs: Vec<wgpu::Buffer> = Vec::with_capacity(inputs.len() + outs.len() + 2);
        for (i, buf) in inputs.iter().chain(outs).enumerate() {
            if buf.pool.is_some() {
                bufs.push(buf.buf.clone());
                continue;
            }
            if i >= inputs.len() || k.writable[i] {
                return Err(BackendError(
                    "wgpu: a captured kernel writes host memory in place (zero-copy array): copy it to \
                     the device first"
                        .into(),
                ));
            }
            bufs.push(self.snapshot(b, c, buf)?);
        }
        bufs.extend(call.keep.iter().map(|w| w.buf.clone()));
        self.guarded("binding rejected", || {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &k.layout,
                entries: &bufs
                    .iter()
                    .enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            })
        })
    }

    /// Native plan of a graph for the concurrent replay: dispatches by dependency level, with their Metal
    /// pipelines and buffers. None (serial wgpu replay) off Metal, with `GPUSYNC_NATIVE_REPLAY=0`, or if a pipeline
    /// or a buffer cannot be obtained natively.
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::mutable_key_type)]
    fn native_plan(&self, g: &WgGraph) -> Option<crate::native::NativePlan> {
        use crate::native::{NDispatch, Segment, compile_pipeline, raw_buffer};
        if self.info.backend != "metal"
            || std::env::var("GPUSYNC_NATIVE_REPLAY").is_ok_and(|v| v == "0")
        {
            return None;
        }
        let hal_dev = unsafe { self.device.as_hal::<wgpu::hal::api::Metal>() }?;
        let raw_dev = hal_dev.raw_device();
        let (level, _) = dependency_levels(&g.ops);
        let mut raws: HashMap<&wgpu::Buffer, crate::native::RawBuf> = HashMap::new();
        let mut pipes = self.native_pipes.lock().unwrap_or_else(|e| e.into_inner());
        let mut segments: Vec<Segment> = Vec::new();
        let mut cur: Vec<Vec<NDispatch>> = Vec::new();
        let mut first = 0usize;
        for (i, op) in g.ops.iter().enumerate() {
            match op {
                Op::Copy {
                    src,
                    src_off,
                    dst,
                    dst_off,
                    len,
                } => {
                    if !cur.is_empty() {
                        segments.push(Segment::Levels(std::mem::take(&mut cur)));
                    }
                    segments.push(Segment::Copy {
                        src: src.clone(),
                        src_off: *src_off,
                        dst: dst.clone(),
                        dst_off: *dst_off,
                        len: *len,
                    });
                    first = level[i] + 1;
                }
                Op::Dispatch {
                    groups,
                    bufs,
                    kernel,
                    ..
                } => {
                    let k = unsafe { &*kernel.0 };
                    let pipe = match pipes.0.get(&k.code) {
                        Some(p) => p.clone(),
                        None => {
                            let writable: Vec<bool> = bufs.iter().map(|(_, w)| *w).collect();
                            let p = compile_pipeline(raw_dev, &k.code, &writable).ok()?;
                            pipes.0.insert(k.code.clone(), p.clone());
                            p
                        }
                    };
                    let mut rb = Vec::with_capacity(bufs.len());
                    let mut sizes = Vec::with_capacity(bufs.len());
                    for (b, _) in bufs {
                        let r = match raws.get(b) {
                            Some(r) => r.clone(),
                            None => {
                                let r = raw_buffer(b)?;
                                raws.insert(b, r.clone());
                                r
                            }
                        };
                        rb.push(r);
                        sizes.push(b.size().min(u32::MAX as u64) as u32);
                    }
                    let l = level[i] - first;
                    if cur.len() <= l {
                        cur.resize_with(l + 1, Vec::new);
                    }
                    cur[l].push(NDispatch {
                        pipe,
                        bufs: rb,
                        sizes,
                        groups: *groups,
                        threads: k.workgroup,
                    });
                }
            }
        }
        if !cur.is_empty() {
            segments.push(Segment::Levels(cur));
        }
        Some(crate::native::NativePlan { segments })
    }

    /// The Metal compiler's message for an MSL source it rejects (wgpu only says that the module failed).
    fn msl_diagnostic(&self, code: &str) -> Option<String> {
        #[cfg(target_vendor = "apple")]
        {
            use objc2_metal::MTLDevice;
            let hal_dev = unsafe { self.device.as_hal::<wgpu::hal::api::Metal>() }?;
            let src = objc2_foundation::NSString::from_str(code);
            match hal_dev
                .raw_device()
                .newLibraryWithSource_options_error(&src, None)
            {
                Ok(_) => None,
                Err(e) => Some(e.localizedDescription().to_string()),
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = code;
            None
        }
    }

    fn lock_capture(&self) -> std::sync::MutexGuard<'_, Option<Capture>> {
        self.capture.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn note_host_read(&self) {
        if self.pool.capturing.load(Ordering::Acquire) {
            if let Some(c) = self.lock_capture().as_mut() {
                c.host_reads += 1;
            }
        }
    }

    /// Starts recording a graph (`gs.compile`): the following launches and copies run as usual, and are
    /// also recorded for `replay`. Host writes become constants of the graph; host memory is not wrapped.
    /// One capture at a time per device, from a single thread.
    pub fn begin_capture(&self) -> Result<(), BackendError> {
        self.check()?;
        let mut b = self.lock_batch();
        let mut cap = self.lock_capture();
        if cap.is_some() {
            return Err(BackendError(
                "wgpu: a capture is already running on this device".into(),
            ));
        }
        // Commands recorded before do not belong to the graph: submitted now.
        let deferring = b.depth > 0;
        let _ = self.submit_lot(&mut b, deferring);
        if b.depth == 0 {
            self.pool.drain_deferred(true);
        }
        b.depth += 1; // the capture records into a batch
        *cap = Some(Capture::default());
        self.pool.start_capture();
        Ok(())
    }

    /// Ends the capture (submitting its work) and returns the graph.
    #[allow(clippy::mutable_key_type)] // wgpu buffers hash and compare by identity
    pub fn end_capture(&self) -> Result<WgGraph, BackendError> {
        let cap = self
            .lock_capture()
            .take()
            .ok_or_else(|| BackendError("wgpu: no capture running".into()))?;
        let freed = self.pool.stop_capture();
        let freed_set: HashSet<&wgpu::Buffer> = freed.iter().collect();
        let pinned: Vec<wgpu::Buffer> = cap
            .used
            .iter()
            .filter(|b| !freed_set.contains(b))
            .cloned()
            .collect();
        self.pool.pin(&pinned);
        let mut owned = freed;
        owned.extend(cap.snapshots.into_values());
        let graph = WgGraph {
            #[cfg(target_vendor = "apple")]
            native: OnceLock::new(),
            ops: cap.ops,
            keep: cap.keep,
            owned,
            pinned,
            pool: self.pool.clone(),
            host_reads: cap.host_reads,
        };
        self.end_batch()?; // the graph is dropped (buffers given back) on error
        Ok(graph)
    }

    /// Runs `g` again: first the copies `(src, dst, bytes)` (new inputs into the captured arrays), then the
    /// recorded operations in order, in a single submission (consecutive launches share one compute pass).
    pub fn replay(
        &self,
        g: &WgGraph,
        copies: &[(&WgBuffer, &WgBuffer, usize)],
    ) -> Result<(), BackendError> {
        self.check()?;
        if !Arc::ptr_eq(&g.pool, &self.pool) {
            return Err(BackendError(
                "wgpu: graph captured on another device".into(),
            ));
        }
        let mut b = self.lock_batch();
        if self.lock_capture().is_some() {
            return Err(BackendError(
                "wgpu: replaying a graph during a capture".into(),
            ));
        }
        // Work recorded before (gs.batch, automatic batching) runs first: it may produce the inputs.
        if b.encoder.is_some() {
            let deferring = b.depth > 0;
            let _ = self.submit_lot(&mut b, deferring);
        }
        for (src, dst, bytes) in copies {
            self.check_buf(src)?;
            if *bytes > src.bytes || *bytes > dst.bytes {
                return Err(BackendError(format!(
                    "wgpu: replay copy of {bytes} bytes between buffers of {} and {} bytes",
                    src.bytes, dst.bytes
                )));
            }
        }
        #[cfg(target_vendor = "apple")]
        if let Some(plan) = g.native.get_or_init(|| self.native_plan(g)) {
            let r = self.guarded("graph replay rejected", || {
                let pre = |enc: &mut wgpu::CommandEncoder| {
                    for (src, dst, bytes) in copies {
                        if *bytes > 0 {
                            enc.copy_buffer_to_buffer(&src.buf, 0, &dst.buf, 0, aligned(*bytes));
                        }
                    }
                };
                crate::native::encode(&self.device, pre, plan).map(|cmds| {
                    self.queue.submit(cmds);
                })
            })?;
            r.map_err(|e| BackendError(format!("wgpu: concurrent graph replay ({e})")))?;
            drop(b);
            return self.check();
        }
        self.guarded("graph replay rejected", || {
            let mut cmds = Vec::new();
            let mut enc = self.device.create_command_encoder(&Default::default());
            for (src, dst, bytes) in copies {
                if *bytes > 0 {
                    enc.copy_buffer_to_buffer(&src.buf, 0, &dst.buf, 0, aligned(*bytes));
                }
            }
            let mut passes = 0;
            let mut i = 0;
            while i < g.ops.len() {
                match &g.ops[i] {
                    Op::Copy {
                        src,
                        src_off,
                        dst,
                        dst_off,
                        len,
                    } => {
                        enc.copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *len);
                        i += 1;
                    }
                    Op::Dispatch { .. } => {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        let mut current: Option<&wgpu::ComputePipeline> = None;
                        while let Some(Op::Dispatch {
                            pipeline,
                            bind,
                            groups,
                            ..
                        }) = g.ops.get(i)
                        {
                            if current != Some(pipeline) {
                                pass.set_pipeline(pipeline);
                                current = Some(pipeline);
                            }
                            pass.set_bind_group(0, bind, &[]);
                            pass.dispatch_workgroups(groups.0, groups.1, 1);
                            i += 1;
                        }
                        drop(pass);
                        passes += 1;
                        if passes >= MAX_PASSES {
                            cmds.push(enc.finish());
                            enc = self.device.create_command_encoder(&Default::default());
                            passes = 0;
                        }
                    }
                }
            }
            cmds.push(enc.finish());
            self.queue.submit(cmds);
        })?;
        drop(b);
        self.check()
    }

    /// Opens (once per process) the device `<api>:<index>` (e.g. `metal:0`, `vulkan:1`).
    pub fn open(api: &str, index: usize) -> Result<Arc<WgDevice>, BackendError> {
        let key = format!("{api}:{index}");
        let mut open = OPEN
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(d) = open.get(&key) {
            return Ok(d.clone());
        }
        let st = crate::state()?;
        let (adapter_idx, info) = st
            .devices
            .iter()
            .find(|(_, d)| d.backend == api && d.index == index)
            .ok_or_else(|| BackendError(format!("device {key} not found")))?;
        let adapter = &st.adapters[*adapter_idx];
        let limits = adapter.limits();
        let msl = api == "metal"
            && adapter
                .features()
                .contains(wgpu::Features::PASSTHROUGH_SHADERS);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gpusync"),
            // f64 in WGSL (Vulkan): native wgpu extension, requested only when available.
            required_features: {
                let mut f = wgpu::Features::empty();
                if info.f64 {
                    f |= wgpu::Features::SHADER_F64;
                }
                if info.int64 {
                    f |= wgpu::Features::SHADER_INT64;
                }
                if info.f16 {
                    f |= wgpu::Features::SHADER_F16;
                }
                if info.matrix_units {
                    f |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
                }
                if msl {
                    f |= wgpu::Features::PASSTHROUGH_SHADERS;
                }
                f
            },
            // Only the built-in kernels with cooperative matrices use the experimental feature.
            experimental_features: if info.matrix_units {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| err("opening the device", e))?;
        // By default wgpu panics on an uncaptured error: capture it to report it in Python.
        let uncaptured: Arc<Mutex<Option<String>>> = Arc::default();
        let uflag = uncaptured.clone();
        device.on_uncaptured_error(Arc::new(move |e| {
            let mut g = uflag.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                *g = Some(e.to_string());
            }
        }));
        let lost: Arc<Mutex<Option<String>>> = Arc::default();
        let flag = lost.clone();
        device.set_device_lost_callback(move |reason, msg| {
            *flag.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("{reason:?}: {msg}"));
        });
        let d = Arc::new(WgDevice {
            info: info.clone(),
            adapter_idx: *adapter_idx,
            device,
            queue,
            max_groups_per_dim: limits.max_compute_workgroups_per_dimension.max(1),
            kernels: Mutex::new(HashMap::new()),
            staging_pool: Mutex::new(HashMap::new()),
            pool: Arc::default(),
            batch: Mutex::default(),
            auto_batch: std::env::var("GPUSYNC_AUTOBATCH").is_ok_and(|v| v == "1"),
            key: key.clone(),
            lost,
            uncaptured,
            failed: Mutex::default(),
            any_failed: AtomicBool::new(false),
            capture: Mutex::default(),
            msl,
            #[cfg(target_vendor = "apple")]
            native_pipes: Mutex::default(),
        });
        open.insert(key, d.clone());
        Ok(d)
    }

    /// Compiles (with a cache) a WGSL module whose entry point is `main`. `writable`: inputs
    /// bound read-write (explicit-mode gs.Out outputs).
    pub fn compile(
        &self,
        code: &str,
        n_inputs: usize,
        n_outputs: usize,
        has_fparams: bool,
        writable: &[bool],
        group: Option<u32>,
    ) -> Result<Arc<WgKernel>, BackendError> {
        let mut cache = self.kernels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = cache.get(code) {
            return Ok(k.clone());
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // Explicit layout: a declared but unused binding stays valid.
        let mut entries: Vec<_> = (0..n_inputs as u32)
            .map(|b| storage(b, !writable.get(b as usize).copied().unwrap_or(false)))
            .collect();
        let first_param = (n_inputs + n_outputs) as u32;
        entries.extend((n_inputs as u32..first_param).map(|b| storage(b, false)));
        entries.push(storage(first_param, true));
        if has_fparams {
            entries.push(storage(first_param + 1, true));
        }
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let msl = is_msl(code);
        if msl && !self.msl {
            return Err(BackendError(format!(
                "native Metal kernel (MSL) on {}, which does not accept MSL",
                self.info.name
            )));
        }
        let module = if msl {
            // Compiled by Metal as is: buffers at [[buffer(i)]] in binding order (inputs, outputs,
            // gs_params, f64 parameters), entry point `gs_main` (`main` is reserved in MSL), threadgroups of
            // `group` threads.
            let entry = [wgpu::PassthroughShaderEntryPoint {
                name: "gs_main".into(),
                workgroup_size: (group.unwrap_or(WORKGROUP_SIZE), 1, 1),
            }];
            unsafe {
                self.device.create_shader_module_passthrough(
                    wgpu::ShaderModuleDescriptorPassthrough {
                        label: Some("gpusync-msl"),
                        entry_points: entry[..].into(),
                        msl: Some(code.into()),
                        ..Default::default()
                    },
                )
            }
        } else {
            self.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("gpusync"),
                    source: wgpu::ShaderSource::Wgsl(code.into()),
                })
        };
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gpusync"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(if msl { "gs_main" } else { "main" }),
                compilation_options: Default::default(),
                cache: None,
            });
        let scoped = pollster::block_on(scope.pop()).map(|e| e.to_string());
        // A rejected passthrough module is reported outside the error scope (uncaptured): taken back here, so
        // that it fails this compilation and not a later, unrelated call.
        let module_err = if msl {
            let mut u = self.uncaptured.lock().unwrap_or_else(|e| e.into_inner());
            if u.as_deref()
                .is_some_and(|m| m.contains("create_shader_module_passthrough"))
            {
                u.take()
            } else {
                None
            }
        } else {
            None
        };
        if let Some(e) = module_err.or(scoped) {
            let e = if msl {
                self.msl_diagnostic(code).unwrap_or(e)
            } else {
                e
            };
            return Err(BackendError(format!(
                "{} compilation failed on {}:\n{e}",
                if msl { "MSL" } else { "WGSL" },
                self.info.name
            )));
        }
        let k = Arc::new(WgKernel {
            pipeline,
            code: code.to_string(),
            layout,
            n_inputs,
            n_outputs,
            has_fparams,
            writable: writable.to_vec(),
            workgroup: group.unwrap_or(WORKGROUP_SIZE),
        });
        cache.insert(code.to_string(), k.clone());
        Ok(k)
    }

    /// Buffer for a kernel output or a transfer. During a batch, a buffer returned in this batch can be
    /// reused (see `BufPool::take_deferred`); it is then marked as used by the batch, so that a later
    /// upload into it submits the batch first. Not to be called under the batch lock.
    pub fn alloc(&self, bytes: usize) -> Result<WgBuffer, BackendError> {
        self.check()?;
        let size = capacity(bytes);
        // During a capture, buffers freed by the capture come first: the graph's memory stays compact.
        if let Some(buf) = self.pool.take_captured(size) {
            let w = WgBuffer::new(buf, bytes, Some(self.pool.clone()));
            let b = self.lock_batch();
            w.used_lot.store(b.id, Ordering::Release);
            w.written_lot.store(b.id, Ordering::Release);
            return Ok(w);
        }
        if let Some(buf) = self.pool.take(size) {
            return Ok(WgBuffer::new(buf, bytes, Some(self.pool.clone())));
        }
        if let Some(buf) = self.pool.take_deferred(size) {
            let w = WgBuffer::new(buf, bytes, Some(self.pool.clone()));
            let b = self.lock_batch();
            w.used_lot.store(b.id, Ordering::Release);
            w.written_lot.store(b.id, Ordering::Release);
            return Ok(w);
        }
        self.alloc_fresh(bytes)
    }

    /// Buffer from the free pool or newly created (never one returned during the current batch).
    fn alloc_fresh(&self, bytes: usize) -> Result<WgBuffer, BackendError> {
        self.check()?;
        let size = capacity(bytes);
        let buf = match self.pool.take(size) {
            Some(buf) => buf,
            None => self.guarded("allocation rejected", || {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })?,
        };
        Ok(WgBuffer::new(buf, bytes, Some(self.pool.clone())))
    }

    /// Host → device copy (the data is copied immediately by wgpu).
    pub fn write(&self, buf: &WgBuffer, data: &[u8]) -> Result<(), BackendError> {
        self.write_at(buf, 0, data)
    }

    /// `queue.write_buffer` runs before any command submitted afterwards: if the current batch already
    /// uses `dst`, it is submitted first (otherwise its computations would read the new data).
    fn write_at(&self, dst: &WgBuffer, off: usize, data: &[u8]) -> Result<(), BackendError> {
        if self.pool.capturing.load(Ordering::Acquire) {
            // Captured as a constant: the data goes into a buffer of the graph, copied into `dst` at its
            // place among the operations (a replay rewrites it in order, even if `dst` is reused).
            let c = self.storage_init(data)?;
            self.copy(&c, 0, dst, off, data.len())?;
            if let Some(cap) = self.lock_capture().as_mut() {
                cap.keep.push(c);
            }
            return Ok(());
        }
        {
            let mut b = self.lock_batch();
            if b.encoder.is_some() && dst.used_lot.load(Ordering::Acquire) == b.id {
                let deferring = b.depth > 0;
                let _ = self.submit_lot(&mut b, deferring); // the failure stays attached to its results
            }
        }
        self.guarded("upload rejected", || {
            if data.len().is_multiple_of(4) {
                self.queue.write_buffer(&dst.buf, off as u64, data);
            } else {
                let mut padded = data.to_vec();
                padded.resize(data.len().div_ceil(4) * 4, 0);
                self.queue.write_buffer(&dst.buf, off as u64, &padded);
            }
        })
    }

    /// Queues the kernel over `n` elements (or records it in the active `gs.batch()`).
    pub fn launch(
        &self,
        k: &WgKernel,
        inputs: &[&WgBuffer],
        outs: &[&WgBuffer],
        params: &[u32],
        fparams: &[f64],
        n: usize,
    ) -> Result<(), BackendError> {
        self.check()?;
        if inputs.len() != k.n_inputs || outs.len() != k.n_outputs {
            return Err(BackendError("inconsistent number of input arrays".into()));
        }
        for b in inputs.iter().chain(outs) {
            self.check_buf(b)?;
        }
        // `gs.batch()` open, or automatic batching: encode into the batch (under its lock).
        {
            let mut b = self.lock_batch();
            if self.recording(&mut b) {
                let call = self.prepare(k, inputs, outs, params, fparams, n)?;
                call.record(b.open(&self.device), k);
                let id = b.id;
                for buf in inputs.iter().chain(outs) {
                    buf.used_lot.store(id, Ordering::Release);
                }
                let written = inputs
                    .iter()
                    .zip(&k.writable)
                    .filter_map(|(b, w)| w.then_some(b));
                for buf in written.chain(outs) {
                    buf.written_lot.store(id, Ordering::Release);
                }
                let mut cap = self.lock_capture();
                match cap.as_mut() {
                    Some(c) => {
                        let bind = if inputs.iter().chain(outs).any(|b| b.pool.is_none()) {
                            self.graph_bind(&mut b, c, k, inputs, outs, &call)?
                        } else {
                            call.bind.clone()
                        };
                        let mut bufs: Vec<(wgpu::Buffer, bool)> =
                            Vec::with_capacity(inputs.len() + outs.len() + 2);
                        for (i, buf) in inputs.iter().enumerate() {
                            let src = if buf.pool.is_none() {
                                c.snapshots
                                    .get(&buf.buf)
                                    .cloned()
                                    .unwrap_or_else(|| buf.buf.clone())
                            } else {
                                buf.buf.clone()
                            };
                            bufs.push((src, k.writable.get(i).copied().unwrap_or(false)));
                        }
                        bufs.extend(outs.iter().map(|b| (b.buf.clone(), true)));
                        bufs.extend(call.keep.iter().map(|w| (w.buf.clone(), false)));
                        c.ops.push(Op::Dispatch {
                            pipeline: k.pipeline.clone(),
                            bind,
                            groups: call.groups,
                            bufs,
                            kernel: KernelRef(k as *const WgKernel),
                        });
                        for buf in inputs.iter().chain(outs) {
                            if buf.pool.is_some() {
                                c.used.insert(buf.buf.clone());
                            }
                        }
                        c.keep.extend(call.keep);
                    }
                    None => b.keep.extend(call.keep),
                }
                drop(cap);
                return self.count_pass(&mut b);
            }
        }
        // Any validation or memory error becomes a Python error (never a silently wrong
        // result, goal O2). Outside a batch, the bindings and the submission share one pair of error
        // scopes (each pop waits on the device: two pairs per launch cost several µs).
        let (entries, groups, keep) = self.prepare_entries(k, inputs, outs, params, fparams, n)?;
        self.guarded("launch rejected", || {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &k.layout,
                entries: &entries
                    .iter()
                    .map(|(i, b)| wgpu::BindGroupEntry {
                        binding: *i,
                        resource: b.as_entire_binding(),
                    })
                    .collect::<Vec<_>>(),
            });
            let call = Call { bind, groups, keep };
            let mut enc = self.device.create_command_encoder(&Default::default());
            call.record(&mut enc, k);
            self.queue.submit([enc.finish()]);
        })?;
        Ok(())
    }

    /// Bindings (binding index, buffer), grid and parameter buffers of a launch, without creating the bind
    /// group (created by the caller, under its own error scope).
    #[allow(clippy::type_complexity)]
    fn prepare_entries<'b>(
        &self,
        k: &WgKernel,
        inputs: &[&'b WgBuffer],
        outs: &[&'b WgBuffer],
        params: &[u32],
        fparams: &[f64],
        n: usize,
    ) -> Result<(Vec<(u32, wgpu::Buffer)>, (u32, u32), Vec<WgBuffer>), BackendError> {
        let params_buf = self.storage_init(bytemuck_u32(params))?;
        let fparams_buf = if k.has_fparams {
            Some(self.storage_init(unsafe {
                std::slice::from_raw_parts(fparams.as_ptr().cast(), std::mem::size_of_val(fparams))
            })?)
        } else {
            None
        };
        let mut entries: Vec<(u32, wgpu::Buffer)> =
            Vec::with_capacity(inputs.len() + outs.len() + 2);
        for (i, b) in inputs.iter().chain(outs).enumerate() {
            entries.push((i as u32, b.buf.clone()));
        }
        let first_param = (inputs.len() + outs.len()) as u32;
        entries.push((first_param, params_buf.buf.clone()));
        if let Some(b) = &fparams_buf {
            entries.push((first_param + 1, b.buf.clone()));
        }
        let groups = (n as u64).div_ceil(k.workgroup as u64);
        let gx = groups.min(self.max_groups_per_dim as u64) as u32;
        let gy = groups.div_ceil(gx.max(1) as u64);
        if gy > self.max_groups_per_dim as u64 {
            return Err(BackendError(format!(
                "{n} elements: too many for a single grid on {}",
                self.info.name
            )));
        }
        Ok((
            entries,
            (gx, gy as u32),
            std::iter::once(params_buf).chain(fparams_buf).collect(),
        ))
    }

    /// Prepares the launch of `k` over `n` elements (parameters, bindings), without recording anything: an
    /// error here does not affect the current batch.
    fn prepare(
        &self,
        k: &WgKernel,
        inputs: &[&WgBuffer],
        outs: &[&WgBuffer],
        params: &[u32],
        fparams: &[f64],
        n: usize,
    ) -> Result<Call, BackendError> {
        let params_buf = self.storage_init(bytemuck_u32(params))?;
        let fparams_buf = if k.has_fparams {
            Some(self.storage_init(unsafe {
                std::slice::from_raw_parts(fparams.as_ptr().cast(), std::mem::size_of_val(fparams))
            })?)
        } else {
            None
        };
        let mut entries: Vec<wgpu::BindGroupEntry> =
            Vec::with_capacity(inputs.len() + outs.len() + 2);
        for (i, b) in inputs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.buf.as_entire_binding(),
            });
        }
        for (o, b) in outs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: (inputs.len() + o) as u32,
                resource: b.buf.as_entire_binding(),
            });
        }
        let first_param = (inputs.len() + outs.len()) as u32;
        entries.push(wgpu::BindGroupEntry {
            binding: first_param,
            resource: params_buf.buf.as_entire_binding(),
        });
        if let Some(b) = &fparams_buf {
            entries.push(wgpu::BindGroupEntry {
                binding: first_param + 1,
                resource: b.buf.as_entire_binding(),
            });
        }
        let groups = (n as u64).div_ceil(k.workgroup as u64);
        let gx = groups.min(self.max_groups_per_dim as u64) as u32;
        let gy = groups.div_ceil(gx.max(1) as u64);
        if gy > self.max_groups_per_dim as u64 {
            return Err(BackendError(format!(
                "{n} elements: too many for a single grid on {}",
                self.info.name
            )));
        }
        let bind = self.guarded("binding rejected", || {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &k.layout,
                entries: &entries,
            })
        })?;
        Ok(Call {
            bind,
            groups: (gx, gy as u32),
            keep: std::iter::once(params_buf).chain(fparams_buf).collect(),
        })
    }

    /// Device → device copy, queued (offsets and size multiples of 4).
    pub fn copy(
        &self,
        src: &WgBuffer,
        src_off: usize,
        dst: &WgBuffer,
        dst_off: usize,
        bytes: usize,
    ) -> Result<(), BackendError> {
        self.check()?;
        if bytes == 0 {
            return Ok(());
        }
        self.check_buf(src)?;
        self.check_buf(dst)?;
        let copy_len = aligned(bytes);
        let record = |enc: &mut wgpu::CommandEncoder| {
            enc.copy_buffer_to_buffer(&src.buf, src_off as u64, &dst.buf, dst_off as u64, copy_len);
        };
        {
            let mut b = self.lock_batch();
            if self.recording(&mut b) {
                record(b.open(&self.device));
                if let Some(c) = self.lock_capture().as_mut() {
                    if dst.pool.is_none() {
                        return Err(BackendError(
                            "wgpu: a captured copy writes host memory in place (zero-copy array)"
                                .into(),
                        ));
                    }
                    let src_buf = if src.pool.is_none() {
                        self.snapshot(&mut b, c, src)?
                    } else {
                        c.used.insert(src.buf.clone());
                        src.buf.clone()
                    };
                    c.used.insert(dst.buf.clone());
                    c.ops.push(Op::Copy {
                        src: src_buf,
                        src_off: src_off as u64,
                        dst: dst.buf.clone(),
                        dst_off: dst_off as u64,
                        len: copy_len,
                    });
                }
                let id = b.id;
                src.used_lot.store(id, Ordering::Release);
                dst.used_lot.store(id, Ordering::Release);
                dst.written_lot.store(id, Ordering::Release);
                return self.count_pass(&mut b);
            }
        }
        self.guarded("copy rejected", || {
            let mut enc = self.device.create_command_encoder(&Default::default());
            record(&mut enc);
            self.queue.submit([enc.finish()]);
        })
    }

    /// Blocking device → host copy (waits for submitted work).
    pub fn read(&self, buf: &WgBuffer, out: &mut [u8]) -> Result<(), BackendError> {
        self.check()?;
        self.note_host_read();
        let _ = self.flush_batch(); // a rejected batch only affects its own results
        self.check_buf(buf)?;
        let size = aligned(buf.bytes);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&buf.buf, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let result: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> = Arc::default();
        let r = result.clone();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            *r.lock().unwrap() = Some(res)
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| err("waiting for the GPU", e))?;
        match result.lock().unwrap().take() {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(err("reading the result", e)),
            None => return Err(BackendError("wgpu: read not finished".into())),
        }
        {
            let view = staging
                .get_mapped_range(..)
                .map_err(|e| err("accessing the result", e))?;
            out.copy_from_slice(&view[..out.len()]);
        }
        staging.unmap();
        self.check()
    }

    /// Metal buffer that uses host memory directly (zero-copy, `newBufferWithBytesNoCopy`).
    ///
    /// Returns `Ok(None)` when that is not possible (an API other than Metal, address not aligned on a
    /// 16 KiB page, memory refused by Metal): the caller then goes through transfers.
    ///
    /// # Safety
    /// `ptr..ptr + bytes` rounded up to the next page must stay valid while the buffer exists.
    pub unsafe fn wrap_host(
        &self,
        ptr: *mut u8,
        bytes: usize,
    ) -> Result<Option<WgBuffer>, BackendError> {
        #[cfg(target_vendor = "apple")]
        {
            use objc2_metal::{MTLDevice, MTLResourceOptions};
            const PAGE: usize = 16384;
            // During a capture, host memory is never wrapped: the caller uploads it (a constant of the graph).
            if self.pool.capturing.load(Ordering::Acquire) {
                return Ok(None);
            }
            if self.info.backend != "metal" || !(ptr as usize).is_multiple_of(PAGE) || bytes == 0 {
                return Ok(None);
            }
            let len = bytes.div_ceil(PAGE) * PAGE; // the last whole page stays within the same mapped page
            let Some(hal_dev) = (unsafe { self.device.as_hal::<wgpu::hal::api::Metal>() }) else {
                return Ok(None);
            };
            let Some(raw) = (unsafe {
                hal_dev
                    .raw_device()
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        std::ptr::NonNull::new_unchecked(ptr.cast()),
                        len,
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
            }) else {
                return Ok(None);
            };
            let hal_buf = unsafe { wgpu::hal::metal::Device::buffer_from_raw(raw, len as u64) };
            let buf = unsafe {
                self.device.create_buffer_from_hal::<wgpu::hal::api::Metal>(
                    hal_buf,
                    &wgpu::BufferDescriptor {
                        label: Some("gpusync-nocopy"),
                        size: len as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                )
            };
            Ok(Some(WgBuffer::new(buf, bytes, None)))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (ptr, bytes);
            Ok(None)
        }
    }

    // ───────────────────── chunked transfers (ARCHITECTURE.md §9) ─────────────────────

    fn staging(&self, bytes: usize, upload: bool) -> Staging {
        if let Some(st) = self
            .staging_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&(bytes, upload))
            .and_then(Vec::pop)
        {
            return st;
        }
        let usage = if upload {
            wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC
        } else {
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST
        };
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpusync-staging"),
            size: aligned(bytes),
            usage,
            mapped_at_creation: upload, // an upload buffer is born ready to be filled
        });
        Staging {
            buf,
            bytes,
            mapped: Arc::new(AtomicBool::new(upload)),
            submission: None,
        }
    }

    fn recycle(&self, st: Staging, upload: bool) {
        let mut pool = self.staging_pool.lock().unwrap_or_else(|e| e.into_inner());
        let slot = pool.entry((st.bytes, upload)).or_default();
        if slot.len() < STAGING_MAX_PER_KEY {
            slot.push(st);
        }
    }

    /// Waits until `st` is mapped (its last copy done), without waiting for later submissions.
    fn wait_mapped(&self, st: &Staging) -> Result<(), BackendError> {
        if st.mapped.load(Ordering::Acquire) {
            return Ok(());
        }
        let ty = match &st.submission {
            Some(idx) => wgpu::PollType::Wait {
                submission_index: Some(idx.clone()),
                timeout: None,
            },
            None => wgpu::PollType::wait_indefinitely(),
        };
        self.device
            .poll(ty)
            .map_err(|e| err("attente d'un transfert", e))?;
        while !st.mapped.load(Ordering::Acquire) {
            self.device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| err("attente d'un transfert", e))?;
            std::thread::yield_now();
        }
        Ok(())
    }

    fn remap(&self, st: &mut Staging, mode: wgpu::MapMode, idx: &wgpu::SubmissionIndex) {
        st.mapped.store(false, Ordering::Release);
        st.submission = Some(idx.clone());
        let flag = st.mapped.clone();
        st.buf.map_async(mode, .., move |r| {
            if r.is_ok() {
                flag.store(true, Ordering::Release);
            }
        });
    }

    /// Sends `bytes` bytes from the host to `dst` (starting at `dst_off`) in chunks of `chunk` bytes,
    /// through a ring of 3 buffers: the extra host memory stays bounded to 3 chunks.
    ///
    /// # Safety
    /// `src` must point to `bytes` readable bytes.
    pub unsafe fn upload(
        &self,
        dst: &WgBuffer,
        dst_off: usize,
        src: *const u8,
        bytes: usize,
        chunk: usize,
    ) -> Result<(), BackendError> {
        self.check()?;
        if bytes == 0 {
            return Ok(());
        }
        // Fast path for small and medium transfers (≤ 4 MiB): `queue.write_buffer` avoids
        // creating 3 staging buffers, a CommandEncoder and a dedicated queue.submit. Always taken during a
        // capture (the data becomes a constant of the graph).
        if (bytes <= FAST_UPLOAD_MAX && bytes <= chunk.max(FAST_UPLOAD_MAX))
            || self.pool.capturing.load(Ordering::Acquire)
        {
            let data = unsafe { std::slice::from_raw_parts(src, bytes) };
            return self.write_at(dst, dst_off, data);
        }
        let _ = self.flush_batch(); // a rejected batch only affects its own results
        // Chunks of a multiple of 4 bytes (wgpu copy alignment); only the last one may end
        // mid-word (16-bit elements): it is copied rounded up, into the padding of `dst`.
        let chunk = chunk_bytes(chunk, bytes);
        let mut ring: Vec<Staging> = (0..3).map(|_| self.staging(chunk, true)).collect();
        let mut off = 0;
        let mut i = 0;
        while off < bytes {
            let len = chunk.min(bytes - off);
            let st = &mut ring[i % 3];
            self.wait_mapped(st)?;
            {
                let mut view = st
                    .buf
                    .get_mapped_range_mut(..aligned(len))
                    .map_err(|e| err("writing a buffer", e))?;
                view.slice(..len)
                    .copy_from_slice(unsafe { std::slice::from_raw_parts(src.add(off), len) });
            }
            st.buf.unmap();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&st.buf, 0, &dst.buf, (dst_off + off) as u64, aligned(len));
            let idx = self.queue.submit([enc.finish()]);
            self.remap(st, wgpu::MapMode::Write, &idx);
            off += len;
            i += 1;
        }
        for st in ring {
            self.recycle(st, true);
        }
        self.check()
    }

    /// Copies `bytes` bytes of `src` (starting at `src_off`) back to the host, in chunks (ring of 3).
    ///
    /// # Safety
    /// `dst` must point to `bytes` writable bytes.
    pub unsafe fn download(
        &self,
        src: &WgBuffer,
        src_off: usize,
        dst: *mut u8,
        bytes: usize,
        chunk: usize,
    ) -> Result<(), BackendError> {
        self.check()?;
        self.note_host_read();
        let _ = self.flush_batch(); // a rejected batch only affects its own results
        self.check_buf(src)?;
        if bytes == 0 {
            return Ok(());
        }
        let chunk = chunk_bytes(chunk, bytes);
        let mut ring: Vec<Staging> = (0..3).map(|_| self.staging(chunk, false)).collect();
        let mut pending: std::collections::VecDeque<(usize, usize, usize)> = Default::default(); // (slot, off, len)
        let mut off = 0;
        let mut i = 0;
        loop {
            // Finishes the oldest chunk when the ring is full (or at the end).
            if pending.len() == 3 || (off >= bytes && !pending.is_empty()) {
                let (slot, o, len) = pending.pop_front().unwrap();
                let st = &ring[slot];
                self.wait_mapped(st)?;
                {
                    let view = st
                        .buf
                        .get_mapped_range(..aligned(len))
                        .map_err(|e| err("reading a buffer", e))?;
                    unsafe { std::ptr::copy_nonoverlapping(view.as_ptr(), dst.add(o), len) };
                }
                st.buf.unmap();
                continue;
            }
            if off >= bytes {
                break;
            }
            let len = chunk.min(bytes - off);
            let slot = i % 3;
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(
                &src.buf,
                (src_off + off) as u64,
                &ring[slot].buf,
                0,
                len.div_ceil(4) as u64 * 4,
            );
            let idx = self.queue.submit([enc.finish()]);
            self.remap(&mut ring[slot], wgpu::MapMode::Read, &idx);
            pending.push_back((slot, off, len));
            off += len;
            i += 1;
        }
        for st in ring {
            self.recycle(st, false);
        }
        self.check()
    }

    /// Runs `k` in Flux mode: chunk by chunk, uploading chunk k+1 and reading back chunk k−1 during the
    /// computation of chunk k; each chunk of each output is written straight to its destination
    /// (`outs`: (host address, bytes per element)).
    ///
    /// # Safety
    /// The host pointers (`Host` inputs, destinations) must cover `n` elements.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flux(
        &self,
        k: &WgKernel,
        inputs: &[FluxIn],
        outs: &[(*mut u8, usize)],
        scalars: &[u32],
        fparams: &[f64],
        n: usize,
        chunk_elems: usize,
    ) -> Result<(), BackendError> {
        self.check()?;
        self.note_host_read(); // streamed through the host: not replayable
        let _ = self.flush_batch(); // a rejected batch only affects its own results
        for i in inputs {
            if let FluxIn::Dev { buf, .. } = i {
                self.check_buf(buf)?;
            }
        }
        const SLOTS: usize = 3;
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r =
            unsafe { self.flux_inner(k, inputs, outs, scalars, fparams, n, chunk_elems, SLOTS) };
        let errors = [
            pollster::block_on(validation.pop()),
            pollster::block_on(oom.pop()),
        ];
        r?;
        if let Some(e) = errors.into_iter().flatten().next() {
            return Err(BackendError(format!(
                "wgpu: chunked processing rejected on {} ({e})",
                self.info.name
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn flux_inner(
        &self,
        k: &WgKernel,
        inputs: &[FluxIn],
        outs: &[(*mut u8, usize)],
        scalars: &[u32],
        fparams: &[f64],
        n: usize,
        chunk_elems: usize,
        slots: usize,
    ) -> Result<(), BackendError> {
        struct Slot {
            ins: Vec<WgBuffer>,
            ups: Vec<Option<Staging>>,
            outs: Vec<WgBuffer>,
            backs: Vec<Staging>,
            busy: Option<(usize, usize)>, // (first element, number of elements)
        }
        // A multiple of 4 elements: every chunk starts on a 4-byte boundary, whatever the element
        // size (16-bit elements included); only the last chunk may end mid-word.
        let chunk_elems = if chunk_elems >= 4 {
            chunk_elems / 4 * 4
        } else {
            4
        }
        .min(n);
        let mut ring: Vec<Slot> = Vec::with_capacity(slots);
        for _ in 0..slots.min(n.div_ceil(chunk_elems)) {
            let mut ins = Vec::new();
            let mut ups = Vec::new();
            for i in inputs {
                let bytes = chunk_elems * i.elem();
                ins.push(self.alloc(bytes)?);
                ups.push(matches!(i, FluxIn::Host { .. }).then(|| self.staging(bytes, true)));
            }
            let mut obufs = Vec::new();
            let mut backs = Vec::new();
            for (_, elem) in outs {
                obufs.push(self.alloc(chunk_elems * elem)?);
                backs.push(self.staging(chunk_elems * elem, false));
            }
            ring.push(Slot {
                ins,
                ups,
                outs: obufs,
                backs,
                busy: None,
            });
        }
        let finish = |dev: &WgDevice, s: &mut Slot| -> Result<(), BackendError> {
            if let Some((start, len)) = s.busy.take() {
                for (back, (dst, elem)) in s.backs.iter().zip(outs) {
                    dev.wait_mapped(back)?;
                    let bytes = len * elem;
                    {
                        let view = back
                            .buf
                            .get_mapped_range(..aligned(bytes))
                            .map_err(|e| err("reading a buffer", e))?;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                view.as_ptr(),
                                dst.add(start * elem),
                                bytes,
                            )
                        };
                    }
                    back.buf.unmap();
                }
            }
            Ok(())
        };
        let mut start = 0;
        let mut i = 0;
        while start < n {
            let len = chunk_elems.min(n - start);
            let slot = i % ring.len();
            finish(self, &mut ring[slot])?;
            let s = &mut ring[slot];
            let mut enc = self.device.create_command_encoder(&Default::default());
            for (a, input) in inputs.iter().enumerate() {
                let bytes = len * input.elem();
                match input {
                    FluxIn::Host { ptr, elem } => {
                        let st = s.ups[a].as_mut().unwrap();
                        self.wait_mapped(st)?;
                        {
                            let mut view = st
                                .buf
                                .get_mapped_range_mut(..aligned(bytes))
                                .map_err(|e| err("writing a buffer", e))?;
                            view.slice(..bytes).copy_from_slice(unsafe {
                                std::slice::from_raw_parts(ptr.add(start * elem), bytes)
                            });
                        }
                        st.buf.unmap();
                        enc.copy_buffer_to_buffer(&st.buf, 0, &s.ins[a].buf, 0, aligned(bytes));
                    }
                    FluxIn::Dev { buf, elem } => {
                        enc.copy_buffer_to_buffer(
                            &buf.buf,
                            (start * elem) as u64,
                            &s.ins[a].buf,
                            0,
                            aligned(bytes),
                        );
                    }
                }
            }
            let mut params = scalars.to_vec();
            params.push(len as u32);
            let ins: Vec<&WgBuffer> = s.ins.iter().collect();
            let obufs: Vec<&WgBuffer> = s.outs.iter().collect();
            let call = self.prepare(k, &ins, &obufs, &params, fparams, len)?;
            call.record(&mut enc, k);
            for ((ob, back), (_, elem)) in s.outs.iter().zip(&s.backs).zip(outs) {
                enc.copy_buffer_to_buffer(
                    &ob.buf,
                    0,
                    &back.buf,
                    0,
                    (len * elem).div_ceil(4) as u64 * 4,
                );
            }
            let idx = self.queue.submit([enc.finish()]);
            drop(call);
            for st in s.ups.iter_mut().flatten() {
                self.remap(st, wgpu::MapMode::Write, &idx);
            }
            for back in s.backs.iter_mut() {
                self.remap(back, wgpu::MapMode::Read, &idx);
            }
            s.busy = Some((start, len));
            start += len;
            i += 1;
        }
        // Finishes the chunks still in flight, in order.
        let used = ring.len();
        for j in 0..used {
            let slot = (i + j) % used;
            finish(self, &mut ring[slot])?;
        }
        for s in ring {
            for st in s.ups.into_iter().flatten() {
                self.recycle(st, true);
            }
            for back in s.backs {
                self.recycle(back, false);
            }
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<(), BackendError> {
        self.check()?;
        self.flush_batch()?;
        let r = self.device.poll(wgpu::PollType::wait_indefinitely());
        self.check()?;
        r.map_err(|e| err("waiting for the GPU", e))?;
        Ok(())
    }
}

/// Transfer buffer (mappable), with its mapping state.
struct Staging {
    buf: wgpu::Buffer,
    bytes: usize,
    mapped: Arc<AtomicBool>,
    submission: Option<wgpu::SubmissionIndex>,
}

/// Input of a chunked computation.
pub enum FluxIn<'a> {
    /// Array in host memory (`elem` bytes per element).
    Host { ptr: *const u8, elem: usize },
    /// Buffer already on the device (result of a previous kernel).
    Dev { buf: &'a WgBuffer, elem: usize },
}

impl FluxIn<'_> {
    fn elem(&self) -> usize {
        match self {
            FluxIn::Host { elem, .. } | FluxIn::Dev { elem, .. } => *elem,
        }
    }
}

fn bytemuck_u32(words: &[u32]) -> &[u8] {
    // u32 → bytes (native order), without an extra dependency.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpusync_runtime::Backend;

    const ADD1: &str = "
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> y: array<u32>;
@group(0) @binding(2) var<storage, read> p: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < p[0]) { y[g.x] = x[g.x] + 1u; }
}";

    /// Device, kernel y = x + 1 already launched once (None: no wgpu GPU on this machine).
    fn warm() -> Option<(Arc<WgDevice>, Arc<WgKernel>)> {
        let info = crate::WgpuBackend.devices().ok()?.into_iter().next()?;
        let d = WgDevice::open(info.backend, info.index).unwrap();
        let k = d.compile(ADD1, 1, 1, false, &[false], None).unwrap();
        let (a, b) = (filled(&d, 1), d.alloc(64).unwrap());
        d.launch(&k, &[&a], &[&b], &[16], &[], 16).unwrap();
        assert_eq!(values(&d, &b).unwrap(), [2; 16]);
        Some((d, k))
    }

    fn filled(d: &WgDevice, v: u32) -> WgBuffer {
        let b = d.alloc(64).unwrap();
        d.write(&b, bytemuck_u32(&[v; 16])).unwrap();
        b
    }

    /// Input buffer destroyed: any submission that uses it is rejected by wgpu.
    fn destroyed(d: &WgDevice) -> WgBuffer {
        let buf = d.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut b = filled(d, 0);
        b.pool = None;
        b.buf = buf;
        b
    }

    fn values(d: &WgDevice, b: &WgBuffer) -> Result<Vec<u32>, BackendError> {
        let mut out = vec![0u8; 64];
        unsafe { d.download(b, 0, out.as_mut_ptr(), 64, 64)? };
        Ok(out
            .chunks(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// These tests share the device (and its batch): one at a time.
    static ONE: Mutex<()> = Mutex::new(());

    #[test]
    fn refused_launch_is_reported_at_once() {
        let _g = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some((d, k)) = warm() else { return };
        let (bad, out) = (destroyed(&d), d.alloc(64).unwrap());
        bad.buf.destroy();
        assert!(d.launch(&k, &[&bad], &[&out], &[16], &[], 16).is_err());
        // The device stays usable, with no leftover error.
        let (a, b) = (filled(&d, 4), d.alloc(64).unwrap());
        d.launch(&k, &[&a], &[&b], &[16], &[], 16).unwrap();
        assert_eq!(values(&d, &b).unwrap(), [5; 16]);
    }

    #[test]
    fn refused_batch_poisons_its_results_only() {
        let _g = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some((d, k)) = warm() else { return };
        let (bad, out, next) = (destroyed(&d), d.alloc(64).unwrap(), d.alloc(64).unwrap());
        let other = filled(&d, 7);
        d.begin_batch();
        d.launch(&k, &[&bad], &[&out], &[16], &[], 16).unwrap();
        bad.buf.destroy();
        assert!(d.end_batch().is_err());
        assert_eq!(values(&d, &other).unwrap(), [7; 16]);
        for _ in 0..2 {
            assert!(
                values(&d, &out).is_err(),
                "result never computed, read without error"
            );
            assert!(d.launch(&k, &[&out], &[&next], &[16], &[], 16).is_err());
        }
        let (a, b) = (filled(&d, 4), d.alloc(64).unwrap());
        d.launch(&k, &[&a], &[&b], &[16], &[], 16).unwrap();
        assert_eq!(values(&d, &b).unwrap(), [5; 16]);
    }

    #[test]
    fn write_waits_for_the_pending_batch() {
        let _g = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some((d, k)) = warm() else { return };
        let (a, b, c) = (filled(&d, 10), d.alloc(64).unwrap(), d.alloc(64).unwrap());
        d.begin_batch();
        d.launch(&k, &[&a], &[&b], &[16], &[], 16).unwrap();
        let twenty = [20u32; 16];
        unsafe {
            d.upload(&a, 0, twenty.as_ptr().cast(), 64, 1 << 20)
                .unwrap()
        };
        d.launch(&k, &[&a], &[&c], &[16], &[], 16).unwrap();
        d.end_batch().unwrap();
        assert_eq!(values(&d, &b).unwrap(), [11; 16]);
        assert_eq!(values(&d, &c).unwrap(), [21; 16]);
    }
}
