//! 100% GPU-Resident Pure-Rust Vulkan Trainer for DualWeightLM (zero PCIe weight transfers per step).

use crate::model::{DualWeightConfig, DualWeightLM};
use crate::nn::gemm::gpu_engine;
use crate::nn::gpu::{GemmParams, GpuEngine};
use crate::nn::gpu_kernels::*;
use crate::nn::ops::RopeCache;
use bytemuck::Pod;
use std::num::NonZeroU64;
use std::sync::mpsc;

const UNIFORM_STRIDE: u64 = 256;
const MAX_UNIFORM_SLOTS: usize = 8192;

struct UniformRing {
    buf: wgpu::Buffer,
    cpu: Vec<u8>,
    slot: usize,
}

impl UniformRing {
    fn new(device: &wgpu::Device) -> Self {
        let total = (MAX_UNIFORM_SLOTS as u64) * UNIFORM_STRIDE;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trainer_uniform_ring"),
            size: total,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buf, cpu: Vec::with_capacity(256 * 1024), slot: 0 }
    }

    fn reset(&mut self) {
        self.cpu.clear();
        self.slot = 0;
    }

    fn push<T: Pod>(&mut self, val: &T) -> u32 {
        assert!(self.slot < MAX_UNIFORM_SLOTS, "UniformRing overflow (> {MAX_UNIFORM_SLOTS} dispatches)");
        let offset = (self.slot as u32) * (UNIFORM_STRIDE as u32);
        let bytes = bytemuck::bytes_of(val);
        self.cpu.extend_from_slice(bytes);
        let pad = (UNIFORM_STRIDE as usize) - bytes.len();
        self.cpu.resize(self.cpu.len() + pad, 0);
        self.slot += 1;
        offset
    }

    fn upload(&self, queue: &wgpu::Queue) {
        if !self.cpu.is_empty() {
            queue.write_buffer(&self.buf, 0, &self.cpu);
        }
    }
}

struct ParamGpu {
    w: wgpu::Buffer,
    g: wgpu::Buffer,
    m: wgpu::Buffer,
    v: wgpu::Buffer,
    len: usize,
    apply_decay: bool,
}

impl ParamGpu {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: &[f32], apply_decay: bool, label: &str) -> Self {
        let bytes = ((init.len() * 4) as u64).max(16);
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |sfx: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{label}_{sfx}")),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let w = mk("w");
        let g = mk("g");
        let m = mk("m");
        let v = mk("v");
        queue.write_buffer(&w, 0, bytemuck::cast_slice(init));
        let zeros = vec![0u8; init.len() * 4];
        queue.write_buffer(&g, 0, &zeros);
        queue.write_buffer(&m, 0, &zeros);
        queue.write_buffer(&v, 0, &zeros);
        Self { w, g, m, v, len: init.len(), apply_decay }
    }
}

struct FastWeightGpu {
    norm: ParamGpu,
    w_slow: ParamGpu,
    k_norm: wgpu::Buffer,
    inv_rms: wgpu::Buffer,
    x_out: wgpu::Buffer,
}

struct ExpertGpu {
    norm: ParamGpu,
    w_gate: ParamGpu,
    w_up: ParamGpu,
    w_down: ParamGpu,
    gate: ParamGpu,
    h_norm: wgpu::Buffer,
    inv_rms: wgpu::Buffer,
    gate_pre: wgpu::Buffer,
    up: wgpu::Buffer,
    hidden: wgpu::Buffer,
    ffn_out: wgpu::Buffer,
    x_out: wgpu::Buffer,
}

struct LayerGpu {
    norm1: ParamGpu,
    q_proj: ParamGpu,
    k_proj: ParamGpu,
    v_proj: ParamGpu,
    o_proj: ParamGpu,
    norm2: ParamGpu,
    w_gate: ParamGpu,
    w_up: ParamGpu,
    w_down: ParamGpu,
    fast_weight: Option<FastWeightGpu>,
    expert: Option<ExpertGpu>,
    // Forward caches
    h1: wgpu::Buffer,
    inv_rms1: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_probs: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    x_after_attn: wgpu::Buffer,
    h2: wgpu::Buffer,
    inv_rms2: wgpu::Buffer,
    gate_pre: wgpu::Buffer,
    up: wgpu::Buffer,
    ffn_hidden: wgpu::Buffer,
    x_after_ffn: wgpu::Buffer,
}

struct Pipe {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

fn make_pipe(device: &wgpu::Device, label: &str, wgsl: &str, ro_flags: &[bool]) -> Pipe {
    let mut entries = Vec::with_capacity(1 + ro_flags.len());
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(std::mem::size_of::<OpParams>() as u64),
        },
        count: None,
    });
    for (idx, &ro) in ro_flags.iter().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: (idx + 1) as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: ro },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(&format!("{label}_bgl")),
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}_pl")),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    Pipe { pipeline, bgl }
}

fn make_buf(device: &wgpu::Device, elems: usize, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: ((elems * 4) as u64).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub struct GpuTrainer {
    gpu: &'static GpuEngine,
    pub config: DualWeightConfig,
    pub batch_size: usize,
    pub seq_len: usize,
    pub step_count: u64,
    ring: UniformRing,
    // Pipelines
    p_embed_fwd: Pipe,
    p_embed_bwd: Pipe,
    p_rmsnorm_fwd: Pipe,
    p_rmsnorm_bwd: Pipe,
    p_rope: Pipe,
    p_gqa_fwd: Pipe,
    p_gqa_bwd_dq: Pipe,
    p_gqa_bwd_dkdv: Pipe,
    p_swiglu_fwd: Pipe,
    p_swiglu_bwd: Pipe,
    p_vec_add: Pipe,
    p_exp_fwd: Pipe,
    p_exp_bwd: Pipe,
    p_ce: Pipe,
    p_scale_valid: Pipe,
    p_norm_sq: Pipe,
    p_adamw: Pipe,
    // Static buffers
    rope_cos_sin: wgpu::Buffer,
    rope_sin_off: u32,
    ids_buf: wgpu::Buffer,
    targets_buf: wgpu::Buffer,
    loss_acc_buf: wgpu::Buffer,
    loss_staging: wgpu::Buffer,
    norm_sq_buf: wgpu::Buffer,
    // Model params
    tok_emb: ParamGpu,
    layers: Vec<LayerGpu>,
    final_norm: ParamGpu,
    // Forward / backward shared activations
    x0: wgpu::Buffer,
    final_h: wgpu::Buffer,
    final_inv_rms: wgpu::Buffer,
    logits: wgpu::Buffer,
    dlogits: wgpu::Buffer,
    dx_a: wgpu::Buffer,
    dx_b: wgpu::Buffer,
    dh: wgpu::Buffer,
    tmp_d: wgpu::Buffer,
    dq: wgpu::Buffer,
    dk: wgpu::Buffer,
    dv: wgpu::Buffer,
    dscores: wgpu::Buffer,
    dhidden: wgpu::Buffer,
    dgate: wgpu::Buffer,
    dup: wgpu::Buffer,
}
impl GpuTrainer {
    pub fn new(model: &DualWeightLM, batch_size: usize, seq_len: usize) -> Result<Self, String> {
        let gpu = gpu_engine().ok_or_else(|| "No Vulkan/wgpu GPU adapter available".to_string())?;
        let dev = &gpu.device;
        let q = &gpu.queue;
        let cfg = model.config.clone();
        if seq_len > 512 {
            return Err(format!("GpuTrainer supports seq_len <= 512, got {seq_len}"));
        }
        let rows = batch_size * seq_len;
        let d = cfg.d_model;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let d_ff = cfg.d_ff;
        let d_exp = cfg.d_expert;

        let p_embed_fwd = make_pipe(dev, "embed_fwd", &embed_fwd_wgsl(), &[true, true, false]);
        let p_embed_bwd = make_pipe(dev, "embed_bwd", &embed_bwd_wgsl(), &[true, true, false]);
        let p_rmsnorm_fwd = make_pipe(dev, "rmsnorm_fwd", &rmsnorm_fwd_wgsl(), &[true, true, false, false]);
        let p_rmsnorm_bwd = make_pipe(dev, "rmsnorm_bwd", &rmsnorm_bwd_wgsl(), &[true, true, true, true, false, false]);
        let p_rope = make_pipe(dev, "rope", &rope_wgsl(), &[true, false]);
        let p_gqa_fwd = make_pipe(dev, "gqa_fwd", &gqa_attn_fwd_wgsl(), &[true, true, true, false, false]);
        let p_gqa_bwd_dq = make_pipe(dev, "gqa_bwd_dq", &gqa_attn_bwd_dq_wgsl(), &[true, true, true, true, false, false]);
        let p_gqa_bwd_dkdv = make_pipe(dev, "gqa_bwd_dkdv", &gqa_attn_bwd_dkdv_wgsl(), &[true, true, true, true, false, false]);
        let p_swiglu_fwd = make_pipe(dev, "swiglu_fwd", &swiglu_fwd_wgsl(), &[true, true, false]);
        let p_swiglu_bwd = make_pipe(dev, "swiglu_bwd", &swiglu_bwd_wgsl(), &[true, true, true, false, false]);
        let p_vec_add = make_pipe(dev, "vec_add", &vec_add_wgsl(), &[true, true, false]);
        let p_exp_fwd = make_pipe(dev, "exp_fwd", &expert_gate_fwd_wgsl(), &[true, true, true, false]);
        let p_exp_bwd = make_pipe(dev, "exp_bwd", &expert_gate_bwd_wgsl(), &[true, true, true, false, false, false]);
        let p_ce = make_pipe(dev, "ce_fwd_bwd", &ce_fwd_bwd_wgsl(), &[true, true, false, false]);
        let p_scale_valid = make_pipe(dev, "scale_valid", &scale_by_valid_wgsl(), &[true, false]);
        let p_norm_sq = make_pipe(dev, "grad_norm_sq", &grad_norm_sq_wgsl(), &[true, false]);
        let p_adamw = make_pipe(dev, "adamw_step", &adamw_step_wgsl(), &[true, false, false, false, false]);

        let rope = RopeCache::new(seq_len.max(cfg.max_seq_len), cfg.head_dim, cfg.rope_theta);
        let rope_sin_off = rope.cos.len() as u32;
        let mut cos_sin = Vec::with_capacity(rope.cos.len() * 2);
        cos_sin.extend_from_slice(&rope.cos);
        cos_sin.extend_from_slice(&rope.sin);
        let rope_cos_sin = make_buf(dev, cos_sin.len(), "rope_cos_sin");
        q.write_buffer(&rope_cos_sin, 0, bytemuck::cast_slice(&cos_sin));

        let tok_emb = ParamGpu::new(dev, q, &model.tok_emb, true, "tok_emb");
        let final_norm = ParamGpu::new(dev, q, &model.final_norm.weight, false, "final_norm");

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for (idx, l) in model.layers.iter().enumerate() {
            let fast_weight = l.fast_weight.as_ref().map(|fw| FastWeightGpu {
                norm: ParamGpu::new(dev, q, &fw.norm.weight, false, &format!("l{idx}_fw_norm")),
                w_slow: ParamGpu::new(dev, q, &fw.w_slow, true, &format!("l{idx}_fw_wslow")),
                k_norm: make_buf(dev, rows * d, &format!("l{idx}_fw_k")),
                inv_rms: make_buf(dev, rows, &format!("l{idx}_fw_ir")),
                x_out: make_buf(dev, rows * d, &format!("l{idx}_fw_out")),
            });
            let expert = l.expert_slot.as_ref().map(|ex| ExpertGpu {
                norm: ParamGpu::new(dev, q, &ex.norm.weight, false, &format!("l{idx}_ex_norm")),
                w_gate: ParamGpu::new(dev, q, &ex.ffn.w_gate, true, &format!("l{idx}_ex_wg")),
                w_up: ParamGpu::new(dev, q, &ex.ffn.w_up, true, &format!("l{idx}_ex_wu")),
                w_down: ParamGpu::new(dev, q, &ex.ffn.w_down, true, &format!("l{idx}_ex_wd")),
                gate: ParamGpu::new(dev, q, &ex.gate, false, &format!("l{idx}_ex_gate")),
                h_norm: make_buf(dev, rows * d, &format!("l{idx}_ex_h")),
                inv_rms: make_buf(dev, rows, &format!("l{idx}_ex_ir")),
                gate_pre: make_buf(dev, rows * d_exp, &format!("l{idx}_ex_gp")),
                up: make_buf(dev, rows * d_exp, &format!("l{idx}_ex_up")),
                hidden: make_buf(dev, rows * d_exp, &format!("l{idx}_ex_hid")),
                ffn_out: make_buf(dev, rows * d, &format!("l{idx}_ex_ffnout")),
                x_out: make_buf(dev, rows * d, &format!("l{idx}_ex_out")),
            });
            layers.push(LayerGpu {
                norm1: ParamGpu::new(dev, q, &l.norm1.weight, false, &format!("l{idx}_n1")),
                q_proj: ParamGpu::new(dev, q, &l.attn.q_proj, true, &format!("l{idx}_wq")),
                k_proj: ParamGpu::new(dev, q, &l.attn.k_proj, true, &format!("l{idx}_wk")),
                v_proj: ParamGpu::new(dev, q, &l.attn.v_proj, true, &format!("l{idx}_wv")),
                o_proj: ParamGpu::new(dev, q, &l.attn.o_proj, true, &format!("l{idx}_wo")),
                norm2: ParamGpu::new(dev, q, &l.norm2.weight, false, &format!("l{idx}_n2")),
                w_gate: ParamGpu::new(dev, q, &l.ffn.w_gate, true, &format!("l{idx}_wg")),
                w_up: ParamGpu::new(dev, q, &l.ffn.w_up, true, &format!("l{idx}_wu")),
                w_down: ParamGpu::new(dev, q, &l.ffn.w_down, true, &format!("l{idx}_wd")),
                fast_weight,
                expert,
                h1: make_buf(dev, rows * d, &format!("l{idx}_h1")),
                inv_rms1: make_buf(dev, rows, &format!("l{idx}_ir1")),
                q: make_buf(dev, rows * d, &format!("l{idx}_q")),
                k: make_buf(dev, rows * kv_dim, &format!("l{idx}_k")),
                v: make_buf(dev, rows * kv_dim, &format!("l{idx}_v")),
                attn_probs: make_buf(dev, batch_size * cfg.n_q_heads * seq_len * seq_len, &format!("l{idx}_pr")),
                attn_out: make_buf(dev, rows * d, &format!("l{idx}_ao")),
                x_after_attn: make_buf(dev, rows * d, &format!("l{idx}_xaa")),
                h2: make_buf(dev, rows * d, &format!("l{idx}_h2")),
                inv_rms2: make_buf(dev, rows, &format!("l{idx}_ir2")),
                gate_pre: make_buf(dev, rows * d_ff, &format!("l{idx}_gp")),
                up: make_buf(dev, rows * d_ff, &format!("l{idx}_up")),
                ffn_hidden: make_buf(dev, rows * d_ff, &format!("l{idx}_hid")),
                x_after_ffn: make_buf(dev, rows * d, &format!("l{idx}_xaf")),
            });
        }

        let loss_staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loss_staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let max_ff = d_ff.max(d_exp);

        Ok(Self {
            gpu,
            config: cfg.clone(),
            batch_size,
            seq_len,
            step_count: 0,
            ring: UniformRing::new(dev),
            p_embed_fwd, p_embed_bwd, p_rmsnorm_fwd, p_rmsnorm_bwd, p_rope,
            p_gqa_fwd, p_gqa_bwd_dq, p_gqa_bwd_dkdv, p_swiglu_fwd, p_swiglu_bwd,
            p_vec_add, p_exp_fwd, p_exp_bwd, p_ce, p_scale_valid, p_norm_sq, p_adamw,
            rope_cos_sin,
            rope_sin_off,
            ids_buf: make_buf(dev, rows, "ids"),
            targets_buf: make_buf(dev, rows, "targets"),
            loss_acc_buf: make_buf(dev, 4, "loss_acc"),
            loss_staging,
            norm_sq_buf: make_buf(dev, 4, "norm_sq"),
            tok_emb,
            layers,
            final_norm,
            x0: make_buf(dev, rows * d, "x0"),
            final_h: make_buf(dev, rows * d, "final_h"),
            final_inv_rms: make_buf(dev, rows, "final_ir"),
            logits: make_buf(dev, rows * cfg.vocab_size, "logits"),
            dlogits: make_buf(dev, rows * cfg.vocab_size, "dlogits"),
            dx_a: make_buf(dev, rows * d, "dx_a"),
            dx_b: make_buf(dev, rows * d, "dx_b"),
            dh: make_buf(dev, rows * d, "dh"),
            tmp_d: make_buf(dev, rows * d, "tmp_d"),
            dq: make_buf(dev, rows * d, "dq"),
            dk: make_buf(dev, rows * kv_dim, "dk"),
            dv: make_buf(dev, rows * kv_dim, "dv"),
            dscores: make_buf(dev, batch_size * cfg.n_q_heads * seq_len * seq_len, "dscores"),
            dhidden: make_buf(dev, rows * max_ff, "dhidden"),
            dgate: make_buf(dev, rows * max_ff, "dgate"),
            dup: make_buf(dev, rows * max_ff, "dup"),
        })
    }

    fn dispatch_pipe<'a>(
        device: &wgpu::Device,
        ring: &mut UniformRing,
        pass: &mut wgpu::ComputePass<'a>,
        pipe: &'a Pipe,
        params: &OpParams,
        bufs: &[&wgpu::Buffer],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        let off = ring.push(params);
        let mut entries = Vec::with_capacity(1 + bufs.len());
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &ring.buf,
                offset: 0,
                size: NonZeroU64::new(std::mem::size_of::<OpParams>() as u64),
            }),
        });
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: (i + 1) as u32,
                resource: b.as_entire_binding(),
            });
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.bgl,
            entries: &entries,
        });
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &bg, &[off]);
        pass.dispatch_workgroups(gx, gy, gz);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm<'a>(
        gpu: &'a GpuEngine,
        ring: &mut UniformRing,
        pass: &mut wgpu::ComputePass<'a>,
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        add_to_c: bool,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        c: &wgpu::Buffer,
    ) {
        let flags = (if trans_a { 1u32 } else { 0u32 })
            | (if trans_b { 2u32 } else { 0u32 })
            | (if add_to_c { 4u32 } else { 0u32 });
        let gp = GemmParams { m: m as u32, k: k as u32, n: n as u32, flags };
        let off = ring.push(&gp);
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &gpu.sgemm_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ring.buf,
                        offset: 0,
                        size: NonZeroU64::new(std::mem::size_of::<GemmParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
            ],
        });
        pass.set_pipeline(&gpu.sgemm_pipeline);
        pass.set_bind_group(0, &bg, &[off]);
        pass.dispatch_workgroups((n as u32 + 63) / 64, (m as u32 + 63) / 64, 1);
    }

    fn layer_out_slice(layers: &[LayerGpu], idx: usize) -> &wgpu::Buffer {
        let l = &layers[idx];
        if let Some(ex) = &l.expert {
            &ex.x_out
        } else {
            &l.x_after_ffn
        }
    }

    fn collect_params<'a>(tok_emb: &'a ParamGpu, layers: &'a [LayerGpu], final_norm: &'a ParamGpu) -> Vec<&'a ParamGpu> {
        let mut v: Vec<&'a ParamGpu> = vec![tok_emb];
        for l in layers {
            v.extend([&l.norm1, &l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj]);
            if let Some(fw) = &l.fast_weight {
                v.extend([&fw.norm, &fw.w_slow]);
            }
            v.extend([&l.norm2, &l.w_gate, &l.w_up, &l.w_down]);
            if let Some(ex) = &l.expert {
                v.extend([&ex.norm, &ex.w_gate, &ex.w_up, &ex.w_down, &ex.gate]);
            }
        }
        v.push(final_norm);
        v
    }

    fn all_params(&self) -> Vec<&ParamGpu> {
        Self::collect_params(&self.tok_emb, &self.layers, &self.final_norm)
    }
    fn execute_step_internal(
        &mut self,
        input_ids: &[u32],
        targets: &[i32],
        do_backward: bool,
        adamw_cfg: Option<(f32, f32, f32)>, // (lr, weight_decay, max_grad_norm)
    ) -> Result<f32, String> {
        let rows = self.batch_size * self.seq_len;
        if input_ids.len() != rows || targets.len() != rows {
            return Err(format!(
                "Batch size mismatch: expected {rows} tokens ({}x{}), got ids={} targets={}",
                self.batch_size, self.seq_len, input_ids.len(), targets.len()
            ));
        }

        let dev = &self.gpu.device;
        let queue = &self.gpu.queue;
        let d = self.config.d_model;
        let kv_dim = self.config.n_kv_heads * self.config.head_dim;
        let d_ff = self.config.d_ff;
        let d_exp = self.config.d_expert;
        let vocab = self.config.vocab_size;
        let scale = (self.config.head_dim as f32).sqrt().recip();
        let eps = self.config.norm_eps;
        let b_sz = self.batch_size as u32;
        let t_len = self.seq_len as u32;
        let n_q = self.config.n_q_heads as u32;
        let n_kv = self.config.n_kv_heads as u32;
        let hd = self.config.head_dim as u32;

        queue.write_buffer(&self.ids_buf, 0, bytemuck::cast_slice(input_ids));
        queue.write_buffer(&self.targets_buf, 0, bytemuck::cast_slice(targets));

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("train_step_enc") });
        enc.clear_buffer(&self.loss_acc_buf, 0, None);
        if do_backward {
            enc.clear_buffer(&self.norm_sq_buf, 0, None);
            enc.clear_buffer(&self.dx_a, 0, None);
            enc.clear_buffer(&self.dx_b, 0, None);
            for p in self.all_params() {
                enc.clear_buffer(&p.g, 0, None);
            }
        }

        self.ring.reset();
        let ring = &mut self.ring;
        let g256 = |n: usize| -> u32 { ((n as u32) + 255) / 256 };

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dualweight_gpu_pass"),
                timestamp_writes: None,
            });

            // 1. Embedding forward
            Self::dispatch_pipe(
                dev, ring, &mut pass, &self.p_embed_fwd,
                &OpParams { u0: rows as u32, u1: d as u32, u2: vocab as u32, ..Default::default() },
                &[&self.ids_buf, &self.tok_emb.w, &self.x0],
                g256(rows * d), 1, 1,
            );

            // 2. Layers forward
            for idx in 0..self.layers.len() {
                let x_in = if idx == 0 { &self.x0 } else { Self::layer_out_slice(&self.layers, idx - 1) };
                let l = &self.layers[idx];

                // norm1
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_rmsnorm_fwd,
                    &OpParams { u0: rows as u32, u1: d as u32, f0: eps, ..Default::default() },
                    &[x_in, &l.norm1.w, &l.h1, &l.inv_rms1],
                    rows as u32, 1, 1,
                );
                // Q, K, V projections
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d, false, true, false, &l.h1, &l.q_proj.w, &l.q);
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, kv_dim, false, true, false, &l.h1, &l.k_proj.w, &l.k);
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, kv_dim, false, true, false, &l.h1, &l.v_proj.w, &l.v);
                // RoPE fwd on Q, K
                let q_rope_n = (self.batch_size * self.seq_len * self.config.n_q_heads * (self.config.head_dim / 2)) as usize;
                let k_rope_n = (self.batch_size * self.seq_len * self.config.n_kv_heads * (self.config.head_dim / 2)) as usize;
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_rope,
                    &OpParams { u0: b_sz, u1: t_len, u2: n_q, u3: hd, u4: 0, u5: self.rope_sin_off, ..Default::default() },
                    &[&self.rope_cos_sin, &l.q],
                    g256(q_rope_n), 1, 1,
                );
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_rope,
                    &OpParams { u0: b_sz, u1: t_len, u2: n_kv, u3: hd, u4: 0, u5: self.rope_sin_off, ..Default::default() },
                    &[&self.rope_cos_sin, &l.k],
                    g256(k_rope_n), 1, 1,
                );
                // GQA Causal Attention
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_gqa_fwd,
                    &OpParams { u0: b_sz, u1: t_len, u2: n_q, u3: n_kv, u4: hd, f0: scale, ..Default::default() },
                    &[&l.q, &l.k, &l.v, &l.attn_probs, &l.attn_out],
                    t_len, n_q, b_sz,
                );
                // O projection + residual
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d, false, true, false, &l.attn_out, &l.o_proj.w, &self.tmp_d);
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_vec_add,
                    &OpParams { u0: (rows * d) as u32, u1: 0, ..Default::default() },
                    &[x_in, &self.tmp_d, &l.x_after_attn],
                    g256(rows * d), 1, 1,
                );

                // Optional FastWeight W_slow (Layers 1..5, W_fast = 0 during pretraining/SFT)
                let x_after_fw = if let Some(fw) = &l.fast_weight {
                    Self::dispatch_pipe(
                        dev, ring, &mut pass, &self.p_rmsnorm_fwd,
                        &OpParams { u0: rows as u32, u1: d as u32, f0: eps, ..Default::default() },
                        &[&l.x_after_attn, &fw.norm.w, &fw.k_norm, &fw.inv_rms],
                        rows as u32, 1, 1,
                    );
                    Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d, false, true, false, &fw.k_norm, &fw.w_slow.w, &self.tmp_d);
                    Self::dispatch_pipe(
                        dev, ring, &mut pass, &self.p_vec_add,
                        &OpParams { u0: (rows * d) as u32, u1: 0, ..Default::default() },
                        &[&l.x_after_attn, &self.tmp_d, &fw.x_out],
                        g256(rows * d), 1, 1,
                    );
                    &fw.x_out
                } else {
                    &l.x_after_attn
                };

                // norm2 + SwiGLU FFN + residual
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_rmsnorm_fwd,
                    &OpParams { u0: rows as u32, u1: d as u32, f0: eps, ..Default::default() },
                    &[x_after_fw, &l.norm2.w, &l.h2, &l.inv_rms2],
                    rows as u32, 1, 1,
                );
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d_ff, false, true, false, &l.h2, &l.w_gate.w, &l.gate_pre);
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d_ff, false, true, false, &l.h2, &l.w_up.w, &l.up);
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_swiglu_fwd,
                    &OpParams { u0: (rows * d_ff) as u32, ..Default::default() },
                    &[&l.gate_pre, &l.up, &l.ffn_hidden],
                    g256(rows * d_ff), 1, 1,
                );
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d_ff, d, false, true, false, &l.ffn_hidden, &l.w_down.w, &self.tmp_d);
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_vec_add,
                    &OpParams { u0: (rows * d) as u32, u1: 0, ..Default::default() },
                    &[x_after_fw, &self.tmp_d, &l.x_after_ffn],
                    g256(rows * d), 1, 1,
                );

                // Optional SparseExpertSlot (Layers 1..5)
                if let Some(ex) = &l.expert {
                    Self::dispatch_pipe(
                        dev, ring, &mut pass, &self.p_rmsnorm_fwd,
                        &OpParams { u0: rows as u32, u1: d as u32, f0: eps, ..Default::default() },
                        &[&l.x_after_ffn, &ex.norm.w, &ex.h_norm, &ex.inv_rms],
                        rows as u32, 1, 1,
                    );
                    Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d_exp, false, true, false, &ex.h_norm, &ex.w_gate.w, &ex.gate_pre);
                    Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d_exp, false, true, false, &ex.h_norm, &ex.w_up.w, &ex.up);
                    Self::dispatch_pipe(
                        dev, ring, &mut pass, &self.p_swiglu_fwd,
                        &OpParams { u0: (rows * d_exp) as u32, ..Default::default() },
                        &[&ex.gate_pre, &ex.up, &ex.hidden],
                        g256(rows * d_exp), 1, 1,
                    );
                    Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d_exp, d, false, true, false, &ex.hidden, &ex.w_down.w, &ex.ffn_out);
                    Self::dispatch_pipe(
                        dev, ring, &mut pass, &self.p_exp_fwd,
                        &OpParams { u0: (rows * d) as u32, ..Default::default() },
                        &[&l.x_after_ffn, &ex.ffn_out, &ex.gate.w, &ex.x_out],
                        g256(rows * d), 1, 1,
                    );
                }
            }

            // 3. Final RMSNorm + weight-tied LM head + Cross-Entropy loss & dlogits
            let x_last = Self::layer_out_slice(&self.layers, self.layers.len() - 1);
            Self::dispatch_pipe(
                dev, ring, &mut pass, &self.p_rmsnorm_fwd,
                &OpParams { u0: rows as u32, u1: d as u32, f0: eps, ..Default::default() },
                &[x_last, &self.final_norm.w, &self.final_h, &self.final_inv_rms],
                rows as u32, 1, 1,
            );
            Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, vocab, false, true, false, &self.final_h, &self.tok_emb.w, &self.logits);
            Self::dispatch_pipe(
                dev, ring, &mut pass, &self.p_ce,
                &OpParams { u0: rows as u32, u1: vocab as u32, ..Default::default() },
                &[&self.logits, &self.targets_buf, &self.dlogits, &self.loss_acc_buf],
                rows as u32, 1, 1,
            );

            if do_backward {
                // Scale dlogits by 1 / valid_count
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_scale_valid,
                    &OpParams { u0: (rows * vocab) as u32, ..Default::default() },
                    &[&self.loss_acc_buf, &self.dlogits],
                    g256(rows * vocab).min(32768), 1, 1,
                );

                // LM head backward: dfinal_h = dlogits @ tok_emb, d_tok_emb += dlogits^T @ final_h
                Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, vocab, d, false, false, false, &self.dlogits, &self.tok_emb.w, &self.dh);
                Self::dispatch_gemm(self.gpu, ring, &mut pass, vocab, rows, d, true, false, true, &self.dlogits, &self.final_h, &self.tok_emb.g);

                // Final RMSNorm backward -> accumulates into cleared dx_a
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_rmsnorm_bwd,
                    &OpParams { u0: rows as u32, u1: d as u32, ..Default::default() },
                    &[x_last, &self.final_norm.w, &self.final_inv_rms, &self.dh, &self.dx_a, &self.final_norm.g],
                    rows as u32, 1, 1,
                );

                let mut dx_is_a = true;
                let q_rope_n = self.batch_size * self.seq_len * self.config.n_q_heads * (self.config.head_dim / 2);
                let k_rope_n = self.batch_size * self.seq_len * self.config.n_kv_heads * (self.config.head_dim / 2);

                // Reverse through all layers
                for idx in (0..self.layers.len()).rev() {
                    let x_in = if idx == 0 { &self.x0 } else { Self::layer_out_slice(&self.layers, idx - 1) };
                    let l = &self.layers[idx];

                    // Expert backward
                    if let Some(ex) = &l.expert {
                        let (dx_cur, dx_nxt) = if dx_is_a { (&self.dx_a, &self.dx_b) } else { (&self.dx_b, &self.dx_a) };
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_exp_bwd,
                            &OpParams { u0: (rows * d) as u32, ..Default::default() },
                            &[dx_cur, &ex.ffn_out, &ex.gate.w, dx_nxt, &self.tmp_d, &ex.gate.g],
                            g256(rows * d), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d_exp, false, false, false, &self.tmp_d, &ex.w_down.w, &self.dhidden);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d, rows, d_exp, true, false, true, &self.tmp_d, &ex.hidden, &ex.w_down.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_swiglu_bwd,
                            &OpParams { u0: (rows * d_exp) as u32, ..Default::default() },
                            &[&ex.gate_pre, &ex.up, &self.dhidden, &self.dgate, &self.dup],
                            g256(rows * d_exp), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d_exp, d, false, false, false, &self.dgate, &ex.w_gate.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d_exp, rows, d, true, false, true, &self.dgate, &ex.h_norm, &ex.w_gate.g);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d_exp, d, false, false, true, &self.dup, &ex.w_up.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d_exp, rows, d, true, false, true, &self.dup, &ex.h_norm, &ex.w_up.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_rmsnorm_bwd,
                            &OpParams { u0: rows as u32, u1: d as u32, ..Default::default() },
                            &[&l.x_after_ffn, &ex.norm.w, &ex.inv_rms, &self.dh, dx_nxt, &ex.norm.g],
                            rows as u32, 1, 1,
                        );
                        dx_is_a = !dx_is_a;
                    }

                    // Main SwiGLU FFN backward
                    let x_after_fw = if let Some(fw) = &l.fast_weight { &fw.x_out } else { &l.x_after_attn };
                    {
                        let (dx_cur, dx_nxt) = if dx_is_a { (&self.dx_a, &self.dx_b) } else { (&self.dx_b, &self.dx_a) };
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_vec_add,
                            &OpParams { u0: (rows * d) as u32, u1: 2, ..Default::default() },
                            &[dx_cur, dx_cur, dx_nxt],
                            g256(rows * d), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d_ff, false, false, false, dx_cur, &l.w_down.w, &self.dhidden);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d, rows, d_ff, true, false, true, dx_cur, &l.ffn_hidden, &l.w_down.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_swiglu_bwd,
                            &OpParams { u0: (rows * d_ff) as u32, ..Default::default() },
                            &[&l.gate_pre, &l.up, &self.dhidden, &self.dgate, &self.dup],
                            g256(rows * d_ff), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d_ff, d, false, false, false, &self.dgate, &l.w_gate.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d_ff, rows, d, true, false, true, &self.dgate, &l.h2, &l.w_gate.g);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d_ff, d, false, false, true, &self.dup, &l.w_up.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d_ff, rows, d, true, false, true, &self.dup, &l.h2, &l.w_up.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_rmsnorm_bwd,
                            &OpParams { u0: rows as u32, u1: d as u32, ..Default::default() },
                            &[x_after_fw, &l.norm2.w, &l.inv_rms2, &self.dh, dx_nxt, &l.norm2.g],
                            rows as u32, 1, 1,
                        );
                        dx_is_a = !dx_is_a;
                    }

                    // Optional FastWeight W_slow backward
                    if let Some(fw) = &l.fast_weight {
                        let (dx_cur, dx_nxt) = if dx_is_a { (&self.dx_a, &self.dx_b) } else { (&self.dx_b, &self.dx_a) };
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_vec_add,
                            &OpParams { u0: (rows * d) as u32, u1: 2, ..Default::default() },
                            &[dx_cur, dx_cur, dx_nxt],
                            g256(rows * d), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d, false, false, false, dx_cur, &fw.w_slow.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d, rows, d, true, false, true, dx_cur, &fw.k_norm, &fw.w_slow.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_rmsnorm_bwd,
                            &OpParams { u0: rows as u32, u1: d as u32, ..Default::default() },
                            &[&l.x_after_attn, &fw.norm.w, &fw.inv_rms, &self.dh, dx_nxt, &fw.norm.g],
                            rows as u32, 1, 1,
                        );
                        dx_is_a = !dx_is_a;
                    }

                    // GQA Attention backward
                    {
                        let (dx_cur, dx_nxt) = if dx_is_a { (&self.dx_a, &self.dx_b) } else { (&self.dx_b, &self.dx_a) };
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_vec_add,
                            &OpParams { u0: (rows * d) as u32, u1: 2, ..Default::default() },
                            &[dx_cur, dx_cur, dx_nxt],
                            g256(rows * d), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d, false, false, false, dx_cur, &l.o_proj.w, &self.tmp_d);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d, rows, d, true, false, true, dx_cur, &l.attn_out, &l.o_proj.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_gqa_bwd_dq,
                            &OpParams { u0: b_sz, u1: t_len, u2: n_q, u3: n_kv, u4: hd, f0: scale, ..Default::default() },
                            &[&l.k, &l.v, &l.attn_probs, &self.tmp_d, &self.dq, &self.dscores],
                            t_len, n_q, b_sz,
                        );
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_gqa_bwd_dkdv,
                            &OpParams { u0: b_sz, u1: t_len, u2: n_q, u3: n_kv, u4: hd, ..Default::default() },
                            &[&l.q, &self.tmp_d, &l.attn_probs, &self.dscores, &self.dk, &self.dv],
                            t_len, n_kv, b_sz,
                        );
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_rope,
                            &OpParams { u0: b_sz, u1: t_len, u2: n_q, u3: hd, u4: 1, u5: self.rope_sin_off, ..Default::default() },
                            &[&self.rope_cos_sin, &self.dq],
                            g256(q_rope_n), 1, 1,
                        );
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_rope,
                            &OpParams { u0: b_sz, u1: t_len, u2: n_kv, u3: hd, u4: 1, u5: self.rope_sin_off, ..Default::default() },
                            &[&self.rope_cos_sin, &self.dk],
                            g256(k_rope_n), 1, 1,
                        );
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, d, d, false, false, false, &self.dq, &l.q_proj.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, d, rows, d, true, false, true, &self.dq, &l.h1, &l.q_proj.g);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, kv_dim, d, false, false, true, &self.dk, &l.k_proj.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, kv_dim, rows, d, true, false, true, &self.dk, &l.h1, &l.k_proj.g);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, rows, kv_dim, d, false, false, true, &self.dv, &l.v_proj.w, &self.dh);
                        Self::dispatch_gemm(self.gpu, ring, &mut pass, kv_dim, rows, d, true, false, true, &self.dv, &l.h1, &l.v_proj.g);
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_rmsnorm_bwd,
                            &OpParams { u0: rows as u32, u1: d as u32, ..Default::default() },
                            &[x_in, &l.norm1.w, &l.inv_rms1, &self.dh, dx_nxt, &l.norm1.g],
                            rows as u32, 1, 1,
                        );
                        dx_is_a = !dx_is_a;
                    }
                }

                // Embedding backward
                let dx_final = if dx_is_a { &self.dx_a } else { &self.dx_b };
                Self::dispatch_pipe(
                    dev, ring, &mut pass, &self.p_embed_bwd,
                    &OpParams { u0: rows as u32, u1: d as u32, u2: vocab as u32, ..Default::default() },
                    &[&self.ids_buf, dx_final, &self.tok_emb.g],
                    g256(rows * d), 1, 1,
                );

                // Global gradient norm + fused AdamW update in VRAM
                if let Some((lr, weight_decay, max_grad_norm)) = adamw_cfg {
                    let next_step = self.step_count + 1;
                    let beta1 = 0.9f32;
                    let beta2 = 0.95f32;
                    let inv_bc1 = 1.0 / (1.0 - beta1.powi(next_step as i32));
                    let inv_bc2 = 1.0 / (1.0 - beta2.powi(next_step as i32));
                    let params = Self::collect_params(&self.tok_emb, &self.layers, &self.final_norm);
                    for p in &params {
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_norm_sq,
                            &OpParams { u0: p.len as u32, ..Default::default() },
                            &[&p.g, &self.norm_sq_buf],
                            g256(p.len), 1, 1,
                        );
                    }
                    for p in &params {
                        Self::dispatch_pipe(
                            dev, ring, &mut pass, &self.p_adamw,
                            &OpParams {
                                u0: p.len as u32,
                                u1: if p.apply_decay { 1 } else { 0 },
                                f0: lr,
                                f1: beta1,
                                f2: beta2,
                                f3: weight_decay,
                                f4: inv_bc1,
                                f5: inv_bc2,
                                f6: max_grad_norm,
                                f7: 1e-8,
                                ..Default::default()
                            },
                            &[&self.norm_sq_buf, &p.w, &p.g, &p.m, &p.v],
                            g256(p.len), 1, 1,
                        );
                    }
                }
            }
        }

        if adamw_cfg.is_some() {
            self.step_count += 1;
        }
        enc.copy_buffer_to_buffer(&self.loss_acc_buf, 0, &self.loss_staging, 0, 8);
        self.ring.upload(queue);
        queue.submit(Some(enc.finish()));

        let slice = self.loss_staging.slice(..8);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().map_err(|_| "GPU loss map closed".to_string())?.map_err(|e| format!("{e:?}"))?;
        let (loss_sum, valid_cnt) = {
            let view = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;
            let raw: &[u32] = bytemuck::cast_slice(&view);
            (f32::from_bits(raw[0]), raw[1])
        };
        self.loss_staging.unmap();
        Ok(if valid_cnt > 0 { loss_sum / (valid_cnt as f32) } else { 0.0 })
    }

    pub fn train_step(
        &mut self,
        input_ids: &[u32],
        targets: &[i32],
        lr: f32,
        weight_decay: f32,
        max_grad_norm: f32,
    ) -> Result<f32, String> {
        self.execute_step_internal(input_ids, targets, true, Some((lr, weight_decay, max_grad_norm)))
    }

    pub fn eval_loss(&mut self, input_ids: &[u32], targets: &[i32]) -> Result<f32, String> {
        self.execute_step_internal(input_ids, targets, false, None)
    }

    pub fn compute_grads_only(&mut self, input_ids: &[u32], targets: &[i32]) -> Result<f32, String> {
        self.execute_step_internal(input_ids, targets, true, None)
    }

    fn read_buf_f32(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>, String> {
        let bytes = (len * 4) as u64;
        let st = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sync_staging"),
            size: bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &st, 0, bytes);
        self.gpu.queue.submit(Some(enc.finish()));
        let slice = st.slice(..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().map_err(|_| "GPU sync map closed".to_string())?.map_err(|e| format!("{e:?}"))?;
        let out = {
            let view = slice.get_mapped_range().map_err(|e| format!("{e:?}"))?;
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        st.unmap();
        Ok(out)
    }

    pub fn sync_to_model(&self, model: &mut DualWeightLM) -> Result<(), String> {
        model.tok_emb = self.read_buf_f32(&self.tok_emb.w, self.tok_emb.len)?;
        model.final_norm.weight = self.read_buf_f32(&self.final_norm.w, self.final_norm.len)?;
        for (lg, lm) in self.layers.iter().zip(model.layers.iter_mut()) {
            lm.norm1.weight = self.read_buf_f32(&lg.norm1.w, lg.norm1.len)?;
            lm.attn.q_proj = self.read_buf_f32(&lg.q_proj.w, lg.q_proj.len)?;
            lm.attn.k_proj = self.read_buf_f32(&lg.k_proj.w, lg.k_proj.len)?;
            lm.attn.v_proj = self.read_buf_f32(&lg.v_proj.w, lg.v_proj.len)?;
            lm.attn.o_proj = self.read_buf_f32(&lg.o_proj.w, lg.o_proj.len)?;
            lm.norm2.weight = self.read_buf_f32(&lg.norm2.w, lg.norm2.len)?;
            lm.ffn.w_gate = self.read_buf_f32(&lg.w_gate.w, lg.w_gate.len)?;
            lm.ffn.w_up = self.read_buf_f32(&lg.w_up.w, lg.w_up.len)?;
            lm.ffn.w_down = self.read_buf_f32(&lg.w_down.w, lg.w_down.len)?;
            if let (Some(fwg), Some(fwm)) = (&lg.fast_weight, lm.fast_weight.as_mut()) {
                fwm.norm.weight = self.read_buf_f32(&fwg.norm.w, fwg.norm.len)?;
                fwm.w_slow = self.read_buf_f32(&fwg.w_slow.w, fwg.w_slow.len)?;
            }
            if let (Some(exg), Some(exm)) = (&lg.expert, lm.expert_slot.as_mut()) {
                exm.norm.weight = self.read_buf_f32(&exg.norm.w, exg.norm.len)?;
                exm.ffn.w_gate = self.read_buf_f32(&exg.w_gate.w, exg.w_gate.len)?;
                exm.ffn.w_up = self.read_buf_f32(&exg.w_up.w, exg.w_up.len)?;
                exm.ffn.w_down = self.read_buf_f32(&exg.w_down.w, exg.w_down.len)?;
                exm.gate = self.read_buf_f32(&exg.gate.w, exg.gate.len)?;
            }
        }
        Ok(())
    }

    pub fn download_all_grads_for_test(&self) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::new();
        for p in self.all_params() {
            out.push(self.read_buf_f32(&p.g, p.len)?);
        }
        Ok(out)
    }

    pub fn reset_optimizer_state(&mut self) {
        self.step_count = 0;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for p in self.all_params() {
            enc.clear_buffer(&p.m, 0, None);
            enc.clear_buffer(&p.v, 0, None);
        }
        self.gpu.queue.submit(Some(enc.finish()));
        let _ = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }
}