//! wgpu backend: Metal (macOS), Vulkan and DX12 (Windows, Linux).
//!
//! The same GPU often shows up through several APIs (Vulkan and DX12 on Windows): only
//! one entry per physical GPU is kept, in order of preference Metal > Vulkan > DX12.
//! Software adapters (CPU) are ignored: the CPU goes through OpenCL (POCL) or the interpreter.
//!
//! f64: available with Vulkan when the adapter has `SHADER_F64` (a naga extension), but **without
//! transcendental functions** (measured on the RTX 4080 SUPER: exp computed at f32 precision, log crashing
//! the driver): `f64_math` is always `false` here.

mod exec;
mod window;

#[cfg(target_vendor = "apple")]
mod native;
pub use exec::{FluxIn, WgBuffer, WgDevice, WgGraph, WgKernel, is_msl};
pub use window::{WgWindow, WindowEvent};

use std::sync::OnceLock;

use gpusync_runtime::{Backend, BackendError, DeviceInfo, DeviceKind};

pub struct WgpuBackend;

/// Instance and adapters, created once: the index of `DeviceInfo` names a stable adapter.
pub(crate) struct State {
    pub instance: wgpu::Instance,
    pub adapters: Vec<wgpu::Adapter>,
    /// (index in `adapters`, description), in exposed order.
    pub devices: Vec<(usize, DeviceInfo)>,
}

static STATE: OnceLock<Result<State, String>> = OnceLock::new();

pub(crate) fn state() -> Result<&'static State, BackendError> {
    STATE
        .get_or_init(|| {
            let backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12;
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let adapters = pollster::block_on(instance.enumerate_adapters(backends));
            if adapters.is_empty() {
                return Err("no Metal, Vulkan or DX12 adapter".into());
            }
            let candidates = adapters
                .iter()
                .enumerate()
                .filter_map(|(i, a)| candidate(i, a))
                .collect();
            Ok(State {
                instance,
                devices: select(candidates),
                adapters,
            })
        })
        .as_ref()
        .map_err(|e| BackendError(e.clone()))
}

impl Backend for WgpuBackend {
    fn name(&self) -> &'static str {
        "wgpu"
    }

    fn devices(&self) -> Result<Vec<DeviceInfo>, BackendError> {
        Ok(state()?.devices.iter().map(|(_, d)| d.clone()).collect())
    }
}

/// What wgpu tells us about an adapter (kept apart from wgpu to test the sorting without a GPU).
#[derive(Debug, Clone)]
struct Candidate {
    adapter: usize,
    api: &'static str,
    name: String,
    vendor_id: u32,
    device_id: u32,
    kind: DeviceKind,
    driver: String,
    f64: bool,
    int64: bool,
    f16: bool,
    matrix_units: bool,
    max_buffer_bytes: u64,
    max_group: u32,
    shared_bytes: u64,
}

fn candidate(i: usize, a: &wgpu::Adapter) -> Option<Candidate> {
    let info = a.get_info();
    let api = match info.backend {
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Dx12 => "dx12",
        _ => return None,
    };
    let driver = [info.driver.trim(), info.driver_info.trim()]
        .iter()
        .filter(|s| !s.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    Some(Candidate {
        adapter: i,
        api,
        name: info.name.trim().to_string(),
        vendor_id: info.vendor,
        device_id: info.device,
        kind: match info.device_type {
            wgpu::DeviceType::DiscreteGpu => DeviceKind::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu => DeviceKind::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu => DeviceKind::VirtualGpu,
            wgpu::DeviceType::Cpu => DeviceKind::Cpu,
            wgpu::DeviceType::Other => DeviceKind::Other,
        },
        driver,
        f64: info.backend == wgpu::Backend::Vulkan
            && a.features().contains(wgpu::Features::SHADER_F64),
        // 64-bit integers in WGSL: native extension (Vulkan, DX12, Metal with MSL 2.3+).
        int64: a.features().contains(wgpu::Features::SHADER_INT64),
        // Native f16 in WGSL (`enable f16;`): requested when the adapter has it, emulated otherwise
        // (`GPUSYNC_SHADER_F16=0` forces the emulation, for tests).
        f16: a.features().contains(wgpu::Features::SHADER_F16)
            && std::env::var("GPUSYNC_SHADER_F16").map_or(true, |v| v != "0"),
        // Matrix units (simdgroup matrices on Metal), experimental in wgpu: `GPUSYNC_MATRIX_UNITS=0` turns
        // them off.
        // Metal only: the built-in kernels assume 32-thread simdgroups.
        matrix_units: info.backend == wgpu::Backend::Metal
            && a.features()
                .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
            && std::env::var("GPUSYNC_MATRIX_UNITS").map_or(true, |v| v != "0"),
        max_buffer_bytes: a
            .limits()
            .max_buffer_size
            .min(a.limits().max_storage_buffer_binding_size),
        max_group: a
            .limits()
            .max_compute_invocations_per_workgroup
            .min(a.limits().max_compute_workgroup_size_x)
            .min(1024),
        shared_bytes: a.limits().max_compute_workgroup_storage_size as u64,
    })
}

fn api_rank(api: &str) -> u8 {
    match api {
        "metal" => 0,
        "vulkan" => 1,
        _ => 2,
    }
}

/// Keeps one adapter per physical GPU (preferred API), ignores the CPU, numbers per API.
fn select(mut candidates: Vec<Candidate>) -> Vec<(usize, DeviceInfo)> {
    candidates.retain(|c| c.kind != DeviceKind::Cpu);
    // Stable order: preferred API, then discrete GPUs before integrated ones, then name.
    candidates.sort_by(|a, b| {
        (api_rank(a.api), a.kind.rank(), &a.name).cmp(&(api_rank(b.api), b.kind.rank(), &b.name))
    });
    let mut seen: Vec<(u32, u32, String)> = Vec::new();
    let mut out: Vec<(usize, DeviceInfo)> = Vec::new();
    for c in candidates {
        let key = (c.vendor_id, c.device_id, c.name.to_lowercase());
        // Some drivers report null identifiers: the name then decides.
        let duplicate = seen
            .iter()
            .any(|k| (k.0 == key.0 && k.1 == key.1 && key.1 != 0) || k.2 == key.2);
        if duplicate {
            continue;
        }
        seen.push(key);
        let index = out.iter().filter(|(_, d)| d.backend == c.api).count();
        // Metal reports neither vendor nor driver: only Apple provides Metal.
        let vendor = match (vendor_name(c.vendor_id), c.api) {
            ("", "metal") => "Apple",
            (v, _) => v,
        };
        let version = if c.driver.is_empty() {
            c.api.to_string()
        } else {
            c.driver
        };
        out.push((
            c.adapter,
            DeviceInfo {
                name: c.name,
                backend: c.api,
                index,
                kind: c.kind,
                vendor: vendor.to_string(),
                version,
                f64: c.f64,
                f64_math: false,
                int64: c.int64,
                f16: c.f16,
                matrix_units: c.matrix_units,
                unified_memory: c.kind == DeviceKind::IntegratedGpu,
                memory_bytes: None,
                max_buffer_bytes: Some(c.max_buffer_bytes),
                max_group: c.max_group,
                shared_bytes: c.shared_bytes,
            },
        ));
    }
    out
}

fn vendor_name(id: u32) -> &'static str {
    match id {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x5143 => "Qualcomm",
        0x13B5 => "ARM",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(
        adapter: usize,
        api: &'static str,
        name: &str,
        dev: u32,
        kind: DeviceKind,
    ) -> Candidate {
        Candidate {
            adapter,
            api,
            name: name.into(),
            vendor_id: 0x10DE,
            device_id: dev,
            kind,
            driver: String::new(),
            f64: api == "vulkan",
            int64: true,
            f16: true,
            matrix_units: false,
            max_buffer_bytes: 1 << 30,
            max_group: 256,
            shared_bytes: 16 << 10,
        }
    }

    #[test]
    fn gpu_seen_by_vulkan_and_dx12_listed_once_as_vulkan() {
        let devs = select(vec![
            cand(0, "dx12", "RTX", 1, DeviceKind::DiscreteGpu),
            cand(1, "vulkan", "RTX", 1, DeviceKind::DiscreteGpu),
            cand(2, "dx12", "Intel UHD", 2, DeviceKind::IntegratedGpu),
            cand(3, "vulkan", "Intel UHD", 2, DeviceKind::IntegratedGpu),
            cand(
                4,
                "dx12",
                "Microsoft Basic Render Driver",
                3,
                DeviceKind::Cpu,
            ),
        ]);
        let ids: Vec<_> = devs
            .iter()
            .map(|(a, d)| (*a, d.id(), d.name.as_str()))
            .collect();
        assert_eq!(
            ids,
            vec![
                (1, "vulkan:0".into(), "RTX"),
                (3, "vulkan:1".into(), "Intel UHD")
            ]
        );
        assert!(devs[1].1.unified_memory && !devs[0].1.unified_memory);
        assert!(
            devs[0].1.f64 && !devs[0].1.f64_math,
            "f64 Vulkan without transcendental functions"
        );
    }

    #[test]
    fn discovery_never_crashes() {
        let _ = WgpuBackend.devices();
    }
}
