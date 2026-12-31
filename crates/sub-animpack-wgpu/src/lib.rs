//! Portable baseline `wgpu` WGSL palette-based linear-blend skinning backend.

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
    pipeline: wgpu::ComputePipeline,
}

fn dimensions(
    limits: &wgpu::Limits,
    palettes: usize,
    joints: u32,
    instances: u32,
    vertices: usize,
) -> Result<(u32, u64), WgpuError> {
    let invalid = WgpuError::InvalidInput("invalid skinning dimensions or device limits");
    if joints == 0
        || instances == 0
        || vertices == 0
        || joints.checked_mul(instances).map(|p| p as usize) != Some(palettes)
    {
        return Err(invalid);
    }
    let count = u32::try_from(vertices)
        .ok()
        .and_then(|v| v.checked_mul(instances))
        .ok_or_else(|| invalid.clone())?;
    let groups = count.div_ceil(64);
    let bytes = u64::from(count) * size_of::<SkinVertexOut>() as u64;
    let limit = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size.into())
        .min(isize::MAX as u64);
    if groups > limits.max_compute_workgroups_per_dimension
        || bytes > limit
        || palettes as u64 * 64 > limit
        || vertices as u64 * size_of::<SkinVertexIn>() as u64 > limit
    {
        return Err(invalid);
    }
    Ok((groups, bytes))
}
fn validate_vertices(verts: &[SkinVertexIn], joints: u32) -> Result<(), WgpuError> {
    if verts.iter().any(|v| v.joints.iter().any(|&j| j >= joints)) {
        return Err(WgpuError::InvalidInput("joint outside instance palette"));
    }
    Ok(())
}

impl GpuSkinner {
    pub async fn new_async() -> Result<Self, WgpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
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
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pose_eval_lbs"),
            source: wgpu::ShaderSource::Wgsl(POSE_EVAL_LBS_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("skin-pipe"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn skin_batch(
        &self,
        palettes: &[Mat4],
        joint_count: u32,
        instance_count: u32,
        verts: &[SkinVertexIn],
    ) -> Result<Vec<SkinVertexOut>, WgpuError> {
        pollster::block_on(self.skin_batch_async(palettes, joint_count, instance_count, verts))
    }

    pub async fn skin_batch_async(
        &self,
        palettes: &[Mat4],
        joint_count: u32,
        instance_count: u32,
        verts: &[SkinVertexIn],
    ) -> Result<Vec<SkinVertexOut>, WgpuError> {
        let (groups, out_bytes) = dimensions(
            &self.device.limits(),
            palettes.len(),
            joint_count,
            instance_count,
            verts.len(),
        )?;
        validate_vertices(verts, joint_count)?;
        let flat_mats: Vec<_> = palettes.iter().map(|m| m.cols).collect();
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
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin-bg"),
            layout: &self.pipeline.get_bind_group_layout(0),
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
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        enc.copy_buffer_to_buffer(&obuf, 0, &sbuf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = sbuf.slice(..);
        use std::{
            sync::{Arc, Mutex},
            task::{Poll, Waker},
        };
        // WebGPU delivers map callbacks via the event loop. Register the
        // waiter under the same lock as completion to avoid lost wakeups.
        let state = Arc::new(Mutex::new((None, None::<Waker>)));
        let callback = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let wake = {
                let mut guard = callback.lock().unwrap();
                guard.0 = Some(res);
                guard.1.take()
            };
            if let Some(w) = wake {
                w.wake();
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        std::future::poll_fn(|cx| {
            let mut guard = state.lock().unwrap();
            if let Some(res) = guard.0.take() {
                Poll::Ready(res)
            } else {
                guard.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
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
    fn rejects_product_overflow_dispatch_and_binding_excess() {
        let mut limits = wgpu::Limits::default();
        assert!(dimensions(&limits, 2, 1, 2, u32::MAX as usize).is_err());
        assert!(dimensions(&limits, 0, u32::MAX, 2, 1).is_err());
        limits.max_compute_workgroups_per_dimension = 1;
        assert_eq!(dimensions(&limits, 2, 1, 2, 32).unwrap(), (1, 2048));
        assert!(dimensions(&limits, 2, 1, 2, 33).is_err());
        limits.max_storage_buffer_binding_size = 1024;
        assert!(dimensions(&limits, 2, 1, 2, 32).is_err());
    }
    #[test]
    fn rejects_neighboring_instance_indices_even_for_zero_weights() {
        let mut v = SkinVertexIn::zeroed();
        v.joints[3] = 3;
        assert!(validate_vertices(&[v], 3).is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a compute adapter"]
    fn repeated_skinning_separates_instances() {
        let gpu = GpuSkinner::new().unwrap();
        let mut shifted = Mat4::IDENTITY;
        shifted.cols[3] = [3., -4., 5., 1.];
        let verts =
            [[2., 0., 0., 1.], [0., -3., 0., 1.], [0., 0., 4., 1.]].map(|pos| SkinVertexIn {
                pos,
                normal: [0., 0., 1., 0.],
                weights: [1., 0., 0., 0.],
                joints: [0; 4],
            });
        for _ in 0..2 {
            let result = gpu
                .skin_batch(&[Mat4::IDENTITY, shifted], 1, 2, &verts)
                .unwrap();
            assert_eq!(result.len(), 6);
            for (i, v) in verts.iter().enumerate() {
                assert_eq!(result[i].pos, v.pos);
                assert_eq!(
                    result[i + 3].pos,
                    [v.pos[0] + 3., v.pos[1] - 4., v.pos[2] + 5., 1.]
                );
                assert_eq!(result[i + 3].normal, v.normal);
            }
        }
    }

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
