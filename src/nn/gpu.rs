//! Native wgpu 30.0 Vulkan/DX12 High-Performance FP32 64x64 (4x4 Register-Tiled) SGEMM Engine.

use bytemuck::{Pod, Zeroable};
use std::sync::{mpsc, Mutex};

pub const SGEMM_64X64_WGSL: &str = r#"
struct Params {
    m: u32,
    k: u32,
    n: u32,
    flags: u32, // bit 0 = trans_a, bit 1 = trans_b, bit 2 = add_to_c
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
const SA_STRIDE: u32 = 17u; // +1 bank-conflict padding
const SB_STRIDE: u32 = 65u; // +1 bank-conflict padding

var<workgroup> tile_a: array<f32, 1088>; // 64 * 17
var<workgroup> tile_b: array<f32, 1040>; // 16 * 65

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    let row_base = wg.y * BM;
    let col_base = wg.x * BN;

    let m = params.m;
    let k = params.k;
    let n = params.n;
    let trans_a = (params.flags & 1u) != 0u;
    let trans_b = (params.flags & 2u) != 0u;
    let add_to_c = (params.flags & 4u) != 0u;

    var c00: f32 = 0.0; var c01: f32 = 0.0; var c02: f32 = 0.0; var c03: f32 = 0.0;
    var c10: f32 = 0.0; var c11: f32 = 0.0; var c12: f32 = 0.0; var c13: f32 = 0.0;
    var c20: f32 = 0.0; var c21: f32 = 0.0; var c22: f32 = 0.0; var c23: f32 = 0.0;
    var c30: f32 = 0.0; var c31: f32 = 0.0; var c32: f32 = 0.0; var c33: f32 = 0.0;

    let num_tiles = (k + BK - 1u) / BK;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * BK;

        // Coalesced load of tile_a [64 x 16] (4 elements per thread)
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let idx = tid + i * 256u;
            let ar = idx >> 4u;
            let ac = idx & 15u;
            let gr = row_base + ar;
            let gk = k_base + ac;
            var val: f32 = 0.0;
            if (gr < m && gk < k) {
                if (trans_a) {
                    val = a[gk * m + gr];
                } else {
                    val = a[gr * k + gk];
                }
            }
            tile_a[ar * SA_STRIDE + ac] = val;
        }

        // Coalesced load of tile_b [16 x 64] (4 elements per thread)
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let idx = tid + i * 256u;
            let br = idx >> 6u;
            let bc = idx & 63u;
            let gk = k_base + br;
            let gc = col_base + bc;
            var val: f32 = 0.0;
            if (gk < k && gc < n) {
                if (trans_b) {
                    val = b[gc * k + gk];
                } else {
                    val = b[gk * n + gc];
                }
            }
            tile_b[br * SB_STRIDE + bc] = val;
        }

        workgroupBarrier();

        let r0 = (ty + 0u) * SA_STRIDE;
        let r1 = (ty + 16u) * SA_STRIDE;
        let r2 = (ty + 32u) * SA_STRIDE;
        let r3 = (ty + 48u) * SA_STRIDE;

        for (var kk: u32 = 0u; kk < BK; kk = kk + 1u) {
            let a0 = tile_a[r0 + kk];
            let a1 = tile_a[r1 + kk];
            let a2 = tile_a[r2 + kk];
            let a3 = tile_a[r3 + kk];

            let b_off = kk * SB_STRIDE + tx;
            let b0 = tile_b[b_off + 0u];
            let b1 = tile_b[b_off + 16u];
            let b2 = tile_b[b_off + 32u];
            let b3 = tile_b[b_off + 48u];

            c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01); c02 = fma(a0, b2, c02); c03 = fma(a0, b3, c03);
            c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11); c12 = fma(a1, b2, c12); c13 = fma(a1, b3, c13);
            c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21); c22 = fma(a2, b2, c22); c23 = fma(a2, b3, c23);
            c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31); c32 = fma(a3, b2, c32); c33 = fma(a3, b3, c33);
        }

        workgroupBarrier();
    }

    let gr0 = row_base + ty;
    let gr1 = gr0 + 16u;
    let gr2 = gr0 + 32u;
    let gr3 = gr0 + 48u;

    let gc0 = col_base + tx;
    let gc1 = gc0 + 16u;
    let gc2 = gc0 + 32u;
    let gc3 = gc0 + 48u;

    if (add_to_c) {
        if (gr0 < m) {
            let base = gr0 * n;
            if (gc0 < n) { c[base + gc0] = c[base + gc0] + c00; }
            if (gc1 < n) { c[base + gc1] = c[base + gc1] + c01; }
            if (gc2 < n) { c[base + gc2] = c[base + gc2] + c02; }
            if (gc3 < n) { c[base + gc3] = c[base + gc3] + c03; }
        }
        if (gr1 < m) {
            let base = gr1 * n;
            if (gc0 < n) { c[base + gc0] = c[base + gc0] + c10; }
            if (gc1 < n) { c[base + gc1] = c[base + gc1] + c11; }
            if (gc2 < n) { c[base + gc2] = c[base + gc2] + c12; }
            if (gc3 < n) { c[base + gc3] = c[base + gc3] + c13; }
        }
        if (gr2 < m) {
            let base = gr2 * n;
            if (gc0 < n) { c[base + gc0] = c[base + gc0] + c20; }
            if (gc1 < n) { c[base + gc1] = c[base + gc1] + c21; }
            if (gc2 < n) { c[base + gc2] = c[base + gc2] + c22; }
            if (gc3 < n) { c[base + gc3] = c[base + gc3] + c23; }
        }
        if (gr3 < m) {
            let base = gr3 * n;
            if (gc0 < n) { c[base + gc0] = c[base + gc0] + c30; }
            if (gc1 < n) { c[base + gc1] = c[base + gc1] + c31; }
            if (gc2 < n) { c[base + gc2] = c[base + gc2] + c32; }
            if (gc3 < n) { c[base + gc3] = c[base + gc3] + c33; }
        }
    } else {
        if (gr0 < m) {
            let base = gr0 * n;
            if (gc0 < n) { c[base + gc0] = c00; }
            if (gc1 < n) { c[base + gc1] = c01; }
            if (gc2 < n) { c[base + gc2] = c02; }
            if (gc3 < n) { c[base + gc3] = c03; }
        }
        if (gr1 < m) {
            let base = gr1 * n;
            if (gc0 < n) { c[base + gc0] = c10; }
            if (gc1 < n) { c[base + gc1] = c11; }
            if (gc2 < n) { c[base + gc2] = c12; }
            if (gc3 < n) { c[base + gc3] = c13; }
        }
        if (gr2 < m) {
            let base = gr2 * n;
            if (gc0 < n) { c[base + gc0] = c20; }
            if (gc1 < n) { c[base + gc1] = c21; }
            if (gc2 < n) { c[base + gc2] = c22; }
            if (gc3 < n) { c[base + gc3] = c23; }
        }
        if (gr3 < m) {
            let base = gr3 * n;
            if (gc0 < n) { c[base + gc0] = c30; }
            if (gc1 < n) { c[base + gc1] = c31; }
            if (gc2 < n) { c[base + gc2] = c32; }
            if (gc3 < n) { c[base + gc3] = c33; }
        }
    }
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GemmParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub flags: u32,
}

struct GpuScratch {
    buf_a: wgpu::Buffer,
    cap_a: u64,
    buf_b: wgpu::Buffer,
    cap_b: u64,
    buf_c: wgpu::Buffer,
    staging_c: wgpu::Buffer,
    cap_c: u64,
    params_buf: wgpu::Buffer,
}

pub struct GpuEngine {
    pub adapter_name: String,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub sgemm_pipeline: wgpu::ComputePipeline,
    pub sgemm_bgl: wgpu::BindGroupLayout,
    scratch: Mutex<GpuScratch>,
}

impl GpuEngine {
    pub fn try_new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("neuromod_gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .ok()?;

        let sgemm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sgemm_dyn_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(16),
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

        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sgemm_pl_layout"),
            bind_group_layouts: &[Some(&sgemm_bgl)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sgemm_tiled_64x64"),
            source: wgpu::ShaderSource::Wgsl(SGEMM_64X64_WGSL.into()),
        });

        let sgemm_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sgemm_64x64_pipeline"),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let init_bytes = 64 * 1024u64;
        let scratch = GpuScratch {
            buf_a: Self::make_storage_buf(&device, init_bytes, "a"),
            cap_a: init_bytes,
            buf_b: Self::make_storage_buf(&device, init_bytes, "b"),
            cap_b: init_bytes,
            buf_c: Self::make_output_buf(&device, init_bytes),
            staging_c: Self::make_staging_buf(&device, init_bytes),
            cap_c: init_bytes,
            params_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gemm_params"),
                size: 256,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        Some(Self {
            adapter_name,
            device,
            queue,
            sgemm_pipeline,
            sgemm_bgl,
            scratch: Mutex::new(scratch),
        })
    }

    fn make_storage_buf(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn make_output_buf(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c_out"),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn make_staging_buf(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c_staging"),
            size: size.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Benchmark pure VRAM-resident 64x64 SGEMM throughput (zero PCIe copies during iterations).
    pub fn bench_vram_tflops(&self, m: usize, k: usize, n: usize, iters: usize) -> Result<f64, String> {
        let a = vec![0.01f32; m * k];
        let b = vec![0.02f32; k * n];
        let buf_a = Self::make_storage_buf(&self.device, (a.len() * 4) as u64, "bench_a");
        let buf_b = Self::make_storage_buf(&self.device, (b.len() * 4) as u64, "bench_b");
        let buf_c = Self::make_output_buf(&self.device, (m * n * 4) as u64);
        let pbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_p"),
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = GemmParams { m: m as u32, k: k as u32, n: n as u32, flags: 0 };
        self.queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&a));
        self.queue.write_buffer(&buf_b, 0, bytemuck::cast_slice(&b));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_bg"),
            layout: &self.sgemm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &pbuf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(16),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buf_c.as_entire_binding() },
            ],
        });

        let gx = (n as u32 + 63) / 64;
        let gy = (m as u32 + 63) / 64;

        // Warmup
        {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.sgemm_pipeline);
                pass.set_bind_group(0, &bg, &[0]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            self.queue.submit(Some(enc.finish()));
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }

        let t0 = std::time::Instant::now();
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.sgemm_pipeline);
            pass.set_bind_group(0, &bg, &[0]);
            for _ in 0..iters {
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
        self.queue.submit(Some(enc.finish()));
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        let secs = t0.elapsed().as_secs_f64();
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64) * (iters as f64);
        Ok(flops / secs / 1e9)
    }

    /// Execute FP32 SGEMM on GPU: C[m, n] = op(A) @ op(B) (added into `c` if `add_to_c`).
    pub fn sgemm(
        &self,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add_to_c: bool,
    ) -> Result<(), String> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let bytes_a = (a.len() * 4) as u64;
        let bytes_b = (b.len() * 4) as u64;
        let bytes_c = (m * n * 4) as u64;

        let mut sc = self.scratch.lock().map_err(|_| "GPU scratch lock poisoned")?;
        if bytes_a > sc.cap_a {
            let new_cap = bytes_a.next_power_of_two();
            sc.buf_a = Self::make_storage_buf(&self.device, new_cap, "a");
            sc.cap_a = new_cap;
        }
        if bytes_b > sc.cap_b {
            let new_cap = bytes_b.next_power_of_two();
            sc.buf_b = Self::make_storage_buf(&self.device, new_cap, "b");
            sc.cap_b = new_cap;
        }
        if bytes_c > sc.cap_c {
            let new_cap = bytes_c.next_power_of_two();
            sc.buf_c = Self::make_output_buf(&self.device, new_cap);
            sc.staging_c = Self::make_staging_buf(&self.device, new_cap);
            sc.cap_c = new_cap;
        }

        let flags = (if trans_a { 1u32 } else { 0u32 }) | (if trans_b { 2u32 } else { 0u32 });
        let params = GemmParams { m: m as u32, k: k as u32, n: n as u32, flags };
        self.queue.write_buffer(&sc.params_buf, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&sc.buf_a, 0, bytemuck::cast_slice(a));
        self.queue.write_buffer(&sc.buf_b, 0, bytemuck::cast_slice(b));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sgemm_bg"),
            layout: &self.sgemm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &sc.params_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(16),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: sc.buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sc.buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sc.buf_c.as_entire_binding() },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sgemm_enc") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sgemm_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sgemm_pipeline);
            pass.set_bind_group(0, &bind_group, &[0]);
            let gx = (n as u32 + 63) / 64;
            let gy = (m as u32 + 63) / 64;
            pass.dispatch_workgroups(gx, gy, 1);
        }
        encoder.copy_buffer_to_buffer(&sc.buf_c, 0, &sc.staging_c, 0, bytes_c);
        self.queue.submit(Some(encoder.finish()));

        let slice = sc.staging_c.slice(..bytes_c);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().map_err(|_| "GPU map channel closed".to_string())?.map_err(|e| format!("GPU map failed: {e:?}"))?;

        {
            let view = slice.get_mapped_range().map_err(|e| format!("GPU get_mapped_range failed: {e:?}"))?;
            let gpu_floats: &[f32] = bytemuck::cast_slice(&view);
            if add_to_c {
                for (dst, &src) in c.iter_mut().zip(gpu_floats.iter()) {
                    *dst += src;
                }
            } else {
                c[..m * n].copy_from_slice(&gpu_floats[..m * n]);
            }
        }
        sc.staging_c.unmap();
        Ok(())
    }
}