//! Portable baseline `wgpu` WGSL pose evaluation and linear-blend skinning backend.

#![forbid(unsafe_code)]

use std::fmt;

use bytemuck::{Pod, Zeroable};
use sub_animpack_core::Mat4;
use wgpu::util::DeviceExt;

pub const POSE_EVAL_LBS_WGSL: &str = include_str!("shaders/pose_eval_lbs.wgsl");

pub const SHADER_MODULES: &[(&str, &str)] = &[("pose_eval_lbs.wgsl", POSE_EVAL_LBS_WGSL)];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgpuError {
    NoAdapter,
    DeviceRequest(String),
    InvalidInput(&'static str),
    ReadbackFailed(&'static str),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => f.write_str("no compatible wgpu adapter found"),
            Self::DeviceRequest(e) => write!(f, "wgpu device request failed: {e}"),
            Self::InvalidInput(m) => f.write_str(m),
            Self::ReadbackFailed(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for WgpuError {}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkinVertexIn {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkinVertexOut {
    pub pos: [f32; 4],
    pub normal: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkinParams {
    counts: [u32; 4],
}

pub struct GpuSkinner {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuSkinner {
    pub async fn new_async() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(WgpuError::NoAdapter)?;
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sub-animpack-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| WgpuError::DeviceRequest(e.to_string()))?;
        Ok(Self { device, queue })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async())
    }

    pub fn skin_batch(
        &self,
        palettes: &[Mat4],
        joint_count: u32,
        instance_count: u32,
        verts: &[SkinVertexIn],
    ) -> Result<Vec<SkinVertexOut>, WgpuError> {
        let expected_p = (joint_count as usize)
            .checked_mul(instance_count as usize)
            .ok_or(WgpuError::InvalidInput("palette overflow"))?;
        if joint_count == 0
            || instance_count == 0
            || verts.is_empty()
            || palettes.len() != expected_p
        {
            return Err(WgpuError::InvalidInput(
                "invalid skinning buffer dimensions",
            ));
        }
        let flat_mats: Vec<[f32; 16]> = palettes
            .iter()
            .map(|m| {
                let mut o = [0.0f32; 16];
                for c in 0..4 {
                    for r in 0..4 {
                        o[c * 4 + r] = m.cols[c][r];
                    }
                }
                o
            })
            .collect();
        let out_count = verts.len() * instance_count as usize;
        let out_bytes = (out_count * std::mem::size_of::<SkinVertexOut>()) as u64;

        let params = SkinParams {
            counts: [verts.len() as u32, joint_count, instance_count, 0],
        };
        let pbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skin-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skin-mats"),
                contents: bytemuck::cast_slice(&flat_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let vbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skin-verts"),
                contents: bytemuck::cast_slice(verts),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let obuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skin-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skin-stage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pose_eval_lbs"),
                source: wgpu::ShaderSource::Wgsl(POSE_EVAL_LBS_WGSL.into()),
            });
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("skin-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: obuf.as_entire_binding(),
                },
            ],
        });
        let pl = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("skin-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("skin-pipe"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("skin-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("skin-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((out_count as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&obuf, 0, &sbuf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = sbuf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| WgpuError::ReadbackFailed("channel dropped"))?
            .map_err(|_| WgpuError::ReadbackFailed("map_async failed"))?;
        let data = slice.get_mapped_range();
        let out = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        sbuf.unmap();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_wgsl_shaders_validate_under_empty_capabilities() {
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        for &(name, src) in SHADER_MODULES {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                panic!("WGSL parse failed for {name}: {}", e.emit_to_string(src))
            });
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e:?}"));
        }
    }
}
