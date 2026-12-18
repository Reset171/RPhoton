//! Direct GPU differential probe runner: executes an upstream Photon GLSL compute shader
//! (compiled via `glslc` -> SPIR-V) and an RPhoton WGSL compute shader on the exact same
//! `wgpu::Device`, feeds identical input buffers, reads back `Vec<[f32; 4]>`, and compares
//! component-wise float32 / ULP error.

use std::path::Path;
use std::process::Command;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Vec4f {
    pub v: [f32; 4],
}

impl Vec4f {
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { v: [x, y, z, w] }
    }
}

#[derive(Debug, Clone)]
pub struct DiffStats {
    pub count: usize,
    pub max_abs_err: f32,
    pub mean_abs_err: f64,
    pub max_ulp: u32,
    pub worst_index: usize,
    pub worst_glsl: [f32; 4],
    pub worst_wgsl: [f32; 4],
    pub non_finite_count: usize,
}

pub struct GpuParityRunner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
}

impl GpuParityRunner {
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::init_async())
    }

    async fn init_async() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("Failed to request GPU adapter: {e}"))?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rphoton-parity-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("Failed to create GPU device: {e}"))?;
        Ok(Self {
            device,
            queue,
            adapter_name,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Compile a GLSL 450/460 compute shader source via `glslc` to SPIR-V bytes.
    pub fn compile_glsl_to_spv(
        glsl_source: &str,
        include_dirs: &[&Path],
    ) -> Result<Vec<u8>, String> {
        let tmp = std::env::temp_dir().join(format!(
            "rphoton_parity_{}_{}.comp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let spv = tmp.with_extension("spv");
        std::fs::write(&tmp, glsl_source).map_err(|e| format!("write temp glsl: {e}"))?;

        let mut cmd = Command::new("glslc");
        cmd.arg("-fshader-stage=compute")
            .arg("--target-env=vulkan1.2");
        for inc in include_dirs {
            cmd.arg("-I").arg(inc);
        }
        cmd.arg(&tmp).arg("-o").arg(&spv);
        let out = cmd
            .output()
            .map_err(|e| format!("failed to run glslc: {e}"))?;
        let _ = std::fs::remove_file(&tmp);
        if !out.status.success() {
            let _ = std::fs::remove_file(&spv);
            return Err(format!(
                "glslc failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let bytes = std::fs::read(&spv).map_err(|e| format!("read spv: {e}"))?;
        let _ = std::fs::remove_file(&spv);
        Ok(bytes)
    }

    /// Run a compute shader (GLSL-compiled SPIR-V or WGSL) over `inputs` and read back `Vec<Vec4f>`.
    /// Expected bindings in `@group(0)`:
    /// - `@binding(0)`: `storage, read` `array<vec4<f32>>` (inputs)
    /// - `@binding(1)`: `storage, read_write` `array<vec4<f32>>` (outputs)
    pub fn run_wgsl(&self, wgsl_source: &str, inputs: &[Vec4f]) -> Result<Vec<Vec4f>, String> {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wgsl-probe"),
                source: wgpu::ShaderSource::Wgsl(wgsl_source.into()),
            });
        self.dispatch_module(&module, "main", inputs)
    }

    pub fn run_glsl(
        &self,
        glsl_source: &str,
        include_dirs: &[&Path],
        inputs: &[Vec4f],
    ) -> Result<Vec<Vec4f>, String> {
        let spv_bytes = Self::compile_glsl_to_spv(glsl_source, include_dirs)?;
        let spv_words = wgpu::util::make_spirv(&spv_bytes);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("glsl-probe"),
                source: spv_words,
            });
        self.dispatch_module(&module, "main", inputs)
    }

    fn dispatch_module(
        &self,
        module: &wgpu::ShaderModule,
        entry_point: &str,
        inputs: &[Vec4f],
    ) -> Result<Vec<Vec4f>, String> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let byte_len = std::mem::size_of_val(inputs) as u64;
        let in_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("probe-in"),
                contents: bytemuck::cast_slice(inputs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe-out"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("probe-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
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
            label: Some("probe-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("probe-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("probe-pipeline"),
                layout: Some(&layout),
                module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("probe-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("probe-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let groups = (inputs.len() as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| format!("map_async channel: {e}"))?
            .map_err(|e| format!("map_async error: {e}"))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range: {e}"))?;
        let out: Vec<Vec4f> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        read_buf.unmap();
        Ok(out)
    }
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    if !a.is_finite() || !b.is_finite() {
        return u32::MAX;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            (0x8000_0000u32 as i64) - (bits as u32 as i64)
        } else {
            bits as i64
        }
    };
    to_ordered(a).abs_diff(to_ordered(b)).min(u32::MAX as u64) as u32
}

/// Compare two GPU output vectors component-wise and summarize float32 & ULP deviations.
pub fn compare_outputs(glsl: &[Vec4f], wgsl: &[Vec4f]) -> DiffStats {
    assert_eq!(glsl.len(), wgsl.len(), "output length mismatch");
    let mut max_abs_err = 0.0f32;
    let mut sum_abs_err = 0.0f64;
    let mut max_ulp = 0u32;
    let mut worst_index = 0usize;
    let mut worst_glsl = [0.0f32; 4];
    let mut worst_wgsl = [0.0f32; 4];
    let mut non_finite_count = 0usize;

    for (idx, (g, w)) in glsl.iter().zip(wgsl.iter()).enumerate() {
        for c in 0..4 {
            let gv = g.v[c];
            let wv = w.v[c];
            if !gv.is_finite() || !wv.is_finite() {
                non_finite_count += 1;
                continue;
            }
            let err = (gv - wv).abs();
            sum_abs_err += err as f64;
            let ulp = ulp_distance(gv, wv);
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            if err > max_abs_err {
                max_abs_err = err;
                worst_index = idx;
                worst_glsl = g.v;
                worst_wgsl = w.v;
            }
        }
    }
    let denom = (glsl.len() * 4).max(1) as f64;
    DiffStats {
        count: glsl.len(),
        max_abs_err,
        mean_abs_err: sum_abs_err / denom,
        max_ulp,
        worst_index,
        worst_glsl,
        worst_wgsl,
        non_finite_count,
    }
}

#[cfg(test)]
mod probes_shared;
#[cfg(test)]
mod probes_sky;
#[cfg(test)]
mod probes_clouds;
#[cfg(test)]
mod probes_lighting;
#[cfg(test)]
mod probes_fog_water;
#[cfg(test)]
mod probes_post;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_glsl_vs_wgsl_color_space_and_f16_unpack() {
        let runner = GpuParityRunner::new().expect("Vulkan GPU device required");
        let n = 4096usize;
        let mut inputs = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f32) / (n as f32);
            inputs.push(Vec4f::new(
                (t * 17.3).sin().abs() * 2.0,
                (t * 31.7 + 1.0).cos().abs() * 1.5,
                (t * 53.1 + 2.0).sin().abs() * 0.9,
                t,
            ));
        }

        // Photon's Rec.709 -> Rec.2020 matrix (column-major in GLSL vs row/col convention check!)
        let glsl = r#"
            #version 450
            layout(local_size_x = 64) in;
            layout(set = 0, binding = 0) readonly buffer InBuf { vec4 data[]; } in_buf;
            layout(set = 0, binding = 1) buffer OutBuf { vec4 data[]; } out_buf;
            const mat3 rec709_to_rec2020 = mat3(
                0.62740390, 0.32928304, 0.04331307,
                0.06909729, 0.91954040, 0.01136232,
                0.01639144, 0.08801331, 0.89559525
            );
            void main() {
                uint i = gl_GlobalInvocationID.x;
                if (i >= in_buf.data.length()) return;
                vec4 x = in_buf.data[i];
                // Photon multiplies `vec3 * rec709_to_rec2020` (row-vector * mat3)!
                vec3 c2020 = x.rgb * rec709_to_rec2020;
                uint packed = packHalf2x16(c2020.rg);
                vec2 unpacked = unpackHalf2x16(packed);
                out_buf.data[i] = vec4(unpacked, c2020.b, x.a);
            }
        "#;

        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> in_buf: array<vec4<f32>>;
            @group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
            const REC709_TO_REC2020: mat3x3<f32> = mat3x3<f32>(
                vec3<f32>(0.62740390, 0.32928304, 0.04331307),
                vec3<f32>(0.06909729, 0.91954040, 0.01136232),
                vec3<f32>(0.01639144, 0.08801331, 0.89559525)
            );
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                if i >= arrayLength(&in_buf) { return; }
                let x = in_buf[i];
                let c2020 = x.rgb * REC709_TO_REC2020;
                let packed = pack2x16float(c2020.rg);
                let unpacked = unpack2x16float(packed);
                out_buf[i] = vec4<f32>(unpacked, c2020.b, x.a);
            }
        "#;

        let g_out = runner.run_glsl(glsl, &[], &inputs).expect("GLSL probe");
        let w_out = runner.run_wgsl(wgsl, &inputs).expect("WGSL probe");
        let stats = compare_outputs(&g_out, &w_out);
        eprintln!(
            "Adapter: {} | samples={} | max_abs_err={:.3e} | max_ulp={}",
            runner.adapter_name(),
            stats.count,
            stats.max_abs_err,
            stats.max_ulp
        );
        assert_eq!(stats.non_finite_count, 0);
        assert!(
            stats.max_abs_err <= 1e-5,
            "GLSL vs WGSL drift too high: {stats:?}"
        );
    }
}
