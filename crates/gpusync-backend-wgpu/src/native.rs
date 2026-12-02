//! Concurrent replay of a captured graph on Metal (`gs.compile`).
//!
//! wgpu encodes every launch of a compute pass serially: each waits for the previous one, and a GPU running many
//! small kernels stays mostly idle. A captured graph knows, for each launch, which buffers it reads and writes:
//! its launches are sorted into dependency levels (launches of one level are independent), and replayed in a
//! Metal compute encoder in concurrent dispatch mode, with a memory barrier between levels only.
//!
//! The commands are encoded natively in wgpu's own command buffer (`CommandEncoder::as_hal_mut`), so they stay
//! ordered with the rest of the queue. Pipelines are compiled here from the kernels' code (native MSL as is, WGSL
//! translated by naga with wgpu's options and binding layout: binding i → `[[buffer(i)]]`, sizes of the runtime
//! arrays → `[[buffer(n)]]`), since wgpu does not expose its Metal pipelines.

use std::collections::HashMap;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLDispatchType,
    MTLLanguageVersion, MTLLibrary, MTLSize,
};

pub(crate) type RawBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type RawPipe = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// A compiled pipeline and the sizes of its threadgroup memory arguments (`[[threadgroup(i)]]` of the naga
/// translations: workgroup variables; none for native MSL, whose arrays are declared in the function).
#[derive(Clone)]
pub(crate) struct Pipe {
    pub raw: RawPipe,
    pub wg_sizes: Vec<u32>,
}

/// The Metal buffer behind a wgpu buffer. wgpu-hal's Metal buffer is `{ raw: Retained<MTLBuffer>, size: u64 }`
/// without a public accessor: of its two words, the one that is not the size is the object, checked through its
/// length before use. `None` if the layout does not match (another wgpu version): the replay then stays serial.
pub(crate) fn raw_buffer(buf: &wgpu::Buffer) -> Option<RawBuf> {
    if std::mem::size_of::<wgpu::hal::metal::Buffer>() != 16 {
        return None;
    }
    let hal = unsafe { buf.as_hal::<wgpu::hal::api::Metal>() }?;
    let hb: &wgpu::hal::metal::Buffer = &hal;
    let words = hb as *const wgpu::hal::metal::Buffer as *const usize;
    let (w0, w1) = unsafe { (*words, *words.add(1)) };
    let size = buf.size() as usize;
    let ptr = match (w0 == size, w1 == size) {
        (true, false) => w1,
        (false, true) => w0,
        _ => return None,
    };
    if ptr == 0 || ptr % 8 != 0 {
        return None;
    }
    let r = unsafe { Retained::retain(ptr as *mut ProtocolObject<dyn MTLBuffer>) }?;
    (r.length() >= size).then_some(r)
}

fn compile_options() -> Retained<MTLCompileOptions> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    options.setPreserveInvariance(true); // as wgpu
    options
}

/// Metal pipeline of a gpusync kernel. `writable[i]`: binding i is written (mutable in the MSL translation).
pub(crate) fn compile_pipeline(
    dev: &ProtocolObject<dyn MTLDevice>,
    code: &str,
    writable: &[bool],
) -> Result<Pipe, String> {
    let (source, entry, wg_sizes) = if crate::exec::is_msl(code) {
        (code.to_string(), "gs_main".to_string(), Vec::new())
    } else {
        translate_wgsl(code, writable)?
    };
    let library = dev
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&compile_options()))
        .map_err(|e| format!("Metal: {}", e.localizedDescription()))?;
    let function = library
        .newFunctionWithName(&NSString::from_str(&entry))
        .ok_or_else(|| format!("Metal: no function {entry}"))?;
    let raw = dev
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|e| format!("Metal: {}", e.localizedDescription()))?;
    Ok(Pipe { raw, wg_sizes })
}

/// WGSL → MSL with naga, as wgpu-hal does (bounds checks, zero-initialized workgroup memory…).
fn translate_wgsl(code: &str, writable: &[bool]) -> Result<(String, String, Vec<u32>), String> {
    use naga::back::msl;
    let module = naga::front::wgsl::parse_str(code).map_err(|e| format!("naga: {e}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("naga: {e:?}"))?;
    let mut resources = msl::BindingMap::default();
    for (i, w) in writable.iter().enumerate() {
        resources.insert(
            naga::ResourceBinding {
                group: 0,
                binding: i as u32,
            },
            msl::BindTarget {
                buffer: Some(i as u8),
                mutable: *w,
                ..Default::default()
            },
        );
    }
    let checks = naga::proc::BoundsCheckPolicy::Restrict;
    let options = msl::Options {
        lang_version: (4, 0),
        fake_missing_bindings: false,
        per_entry_point_map: msl::EntryPointResourceMap::from([(
            "main".to_string(),
            msl::EntryPointResources {
                resources,
                immediates_buffer: None,
                sizes_buffer: Some(writable.len() as u8),
            },
        )]),
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: checks,
            buffer: checks,
            image_load: checks,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        ..Default::default()
    };
    let pipeline = msl::PipelineOptions {
        entry_point: Some((naga::ShaderStage::Compute, "main".to_string())),
        ..Default::default()
    };
    let (source, tinfo) = msl::write_string(&module, &info, &options, &pipeline)
        .map_err(|e| format!("naga: {e:?}"))?;
    let entry = tinfo
        .entry_point_names
        .first()
        .and_then(|r| r.as_ref().ok())
        .cloned()
        .ok_or_else(|| "naga: no entry point".to_string())?;
    // Threadgroup memory: the workgroup variables the entry point uses, in declaration order (as wgpu-hal).
    let ep_info = info.get_entry_point(0);
    let wg_sizes = module
        .global_variables
        .iter()
        .filter(|(h, v)| v.space == naga::AddressSpace::WorkGroup && !ep_info[*h].is_empty())
        .map(|(_, v)| {
            module.types[v.ty]
                .inner
                .size(module.to_ctx())
                .next_multiple_of(16)
        })
        .collect();
    Ok((source, entry, wg_sizes))
}

/// A launch ready to encode natively.
pub(crate) struct NDispatch {
    pub pipe: Pipe,
    pub bufs: Vec<RawBuf>,
    /// Sizes of the bound buffers (u32, bytes), the `[[buffer(n)]]` of the WGSL translations.
    pub sizes: Vec<u32>,
    pub groups: (u32, u32),
    pub threads: u32,
}

pub(crate) enum Segment {
    /// Dispatches by dependency level: a barrier between levels.
    Levels(Vec<Vec<NDispatch>>),
    /// A copy (wgpu command), a full barrier.
    Copy {
        src: wgpu::Buffer,
        src_off: u64,
        dst: wgpu::Buffer,
        dst_off: u64,
        len: u64,
    },
}

pub(crate) struct NativePlan {
    pub segments: Vec<Segment>,
}

// The Metal objects are used from one thread at a time, under the device's batch lock.
unsafe impl Send for NativePlan {}
unsafe impl Sync for NativePlan {}

/// Pipelines compiled once per kernel code.
#[derive(Default)]
pub(crate) struct PipelineCache(pub HashMap<String, Pipe>);
unsafe impl Send for PipelineCache {}
unsafe impl Sync for PipelineCache {}

/// Command buffers of a replay, in order: the input copies (`pre`), then one buffer per segment. wgpu does not
/// allow its own commands and native ones in the same encoder: copies and native compute encoders each get theirs.
pub(crate) fn encode(
    device: &wgpu::Device,
    pre: impl FnOnce(&mut wgpu::CommandEncoder),
    plan: &NativePlan,
) -> Result<Vec<wgpu::CommandBuffer>, String> {
    let mut out = Vec::with_capacity(plan.segments.len() + 1);
    let mut enc = device.create_command_encoder(&Default::default());
    pre(&mut enc);
    let mut copies = Some(enc);
    for seg in &plan.segments {
        match seg {
            Segment::Copy {
                src,
                src_off,
                dst,
                dst_off,
                len,
            } => {
                copies
                    .get_or_insert_with(|| device.create_command_encoder(&Default::default()))
                    .copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *len);
            }
            Segment::Levels(levels) => {
                if let Some(e) = copies.take() {
                    out.push(e.finish());
                }
                let mut enc = device.create_command_encoder(&Default::default());
                let ok = unsafe {
                    enc.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|hal| {
                        let Some(hal) = hal else { return false };
                        let Some(cmd) = hal.raw_command_buffer() else {
                            return false;
                        };
                        let Some(ce) =
                            cmd.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
                        else {
                            return false;
                        };
                        for (li, level) in levels.iter().enumerate() {
                            if li > 0 {
                                ce.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                            }
                            for d in level {
                                ce.setComputePipelineState(&d.pipe.raw);
                                for (i, n) in d.pipe.wg_sizes.iter().enumerate() {
                                    ce.setThreadgroupMemoryLength_atIndex(*n as usize, i);
                                }
                                for (i, b) in d.bufs.iter().enumerate() {
                                    ce.setBuffer_offset_atIndex(Some(b), 0, i);
                                }
                                ce.setBytes_length_atIndex(
                                    std::ptr::NonNull::new_unchecked(d.sizes.as_ptr() as *mut _),
                                    d.sizes.len() * 4,
                                    d.bufs.len(),
                                );
                                ce.dispatchThreadgroups_threadsPerThreadgroup(
                                    MTLSize {
                                        width: d.groups.0 as usize,
                                        height: d.groups.1 as usize,
                                        depth: 1,
                                    },
                                    MTLSize {
                                        width: d.threads as usize,
                                        height: 1,
                                        depth: 1,
                                    },
                                );
                            }
                        }
                        ce.endEncoding();
                        true
                    })
                };
                if !ok {
                    return Err("native encoding unavailable".into());
                }
                out.push(enc.finish());
            }
        }
    }
    if let Some(e) = copies.take() {
        out.push(e.finish());
    }
    Ok(out)
}
