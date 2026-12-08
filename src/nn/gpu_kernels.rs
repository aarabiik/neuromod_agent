//! WGSL Compute Kernels for 100% GPU-Resident DualWeightLM Training on Vulkan (wgpu 30.0).

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Default)]
pub struct OpParams {
    pub u0: u32,
    pub u1: u32,
    pub u2: u32,
    pub u3: u32,
    pub u4: u32,
    pub u5: u32,
    pub f0: f32,
    pub f1: f32,
    pub f2: f32,
    pub f3: f32,
    pub f4: f32,
    pub f5: f32,
    pub f6: f32,
    pub f7: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const OP_PARAMS_HEADER: &str = r#"
struct OpParams {
    u0: u32, u1: u32, u2: u32, u3: u32, u4: u32, u5: u32,
    f0: f32, f1: f32, f2: f32, f3: f32, f4: f32, f5: f32, f6: f32, f7: f32,
    _pad0: u32, _pad1: u32,
}
@group(0) @binding(0) var<uniform> p: OpParams;
"#;

pub fn embed_fwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> tok_emb: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.u0 * p.u1;
    let idx = gid.x;
    if (idx >= total) { return; }
    let row = idx / p.u1;
    let col = idx % p.u1;
    let tid = min(ids[row], p.u2 - 1u);
    out[idx] = tok_emb[tid * p.u1 + col];
}
"#)
}

pub fn embed_bwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> dx: array<f32>;
@group(0) @binding(3) var<storage, read_write> d_emb: array<atomic<u32>>;

fn atomic_add_f32(idx: u32, val: f32) {
    if (val == 0.0) { return; }
    var old_u = atomicLoad(&d_emb[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&d_emb[idx], old_u, new_u);
        if (res.exchanged) { break; }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.u0 * p.u1;
    let idx = gid.x;
    if (idx >= total) { return; }
    let row = idx / p.u1;
    let col = idx % p.u1;
    let tid = min(ids[row], p.u2 - 1u);
    atomic_add_f32(tid * p.u1 + col, dx[idx]);
}
"#)
}

pub fn rmsnorm_fwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read_write> inv_rms: array<f32>;

var<workgroup> sh: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= p.u0) { return; }
    let dim = p.u1;
    let tid = lid.x;
    let base = row * dim;

    var ss: f32 = 0.0;
    for (var d = tid; d < dim; d = d + 128u) {
        let v = x[base + d];
        ss = ss + v * v;
    }
    sh[tid] = ss;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh[tid] = sh[tid] + sh[tid + s]; }
        workgroupBarrier();
    }
    let r = inverseSqrt(sh[0] / f32(dim) + p.f0);
    if (tid == 0u) { inv_rms[row] = r; }
    for (var d = tid; d < dim; d = d + 128u) {
        out[base + d] = x[base + d] * r * w[d];
    }
}
"#)
}

pub fn rmsnorm_bwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> inv_rms: array<f32>;
@group(0) @binding(4) var<storage, read> dout: array<f32>;
@group(0) @binding(5) var<storage, read_write> dx: array<f32>;
@group(0) @binding(6) var<storage, read_write> dw: array<atomic<u32>>;

var<workgroup> sh: array<f32, 128>;

fn atomic_add_f32(idx: u32, val: f32) {
    if (val == 0.0) { return; }
    var old_u = atomicLoad(&dw[idx]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&dw[idx], old_u, new_u);
        if (res.exchanged) { break; }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= p.u0) { return; }
    let dim = p.u1;
    let tid = lid.x;
    let base = row * dim;
    let r = inv_rms[row];

    var dot: f32 = 0.0;
    for (var d = tid; d < dim; d = d + 128u) {
        let g = dout[base + d];
        let xv = x[base + d];
        dot = dot + g * w[d] * xv * r;
    }
    sh[tid] = dot;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh[tid] = sh[tid] + sh[tid + s]; }
        workgroupBarrier();
    }
    let mean_dot = sh[0] / f32(dim);
    for (var d = tid; d < dim; d = d + 128u) {
        let g = dout[base + d];
        let xv = x[base + d];
        let xhat = xv * r;
        dx[base + d] = dx[base + d] + r * (g * w[d] - xhat * mean_dot);
        atomic_add_f32(d, g * xhat);
    }
}
"#)
}

pub fn rope_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> cos_sin: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch = p.u0;
    let seq_len = p.u1;
    let n_heads = p.u2;
    let head_dim = p.u3;
    let is_bwd = p.u4 != 0u;
    let half = head_dim >> 1u;
    let total = batch * seq_len * n_heads * half;
    let idx = gid.x;
    if (idx >= total) { return; }

    let i = idx % half;
    let tmp1 = idx / half;
    let h = tmp1 % n_heads;
    let tmp2 = tmp1 / n_heads;
    let t = tmp2 % seq_len;
    let b = tmp2 / seq_len;

    let sin_off = p.u5;
    let c = cos_sin[t * head_dim + i];
    let s = cos_sin[sin_off + t * head_dim + i];

    let base = ((b * seq_len + t) * n_heads + h) * head_dim;
    let x1 = x[base + i];
    let x2 = x[base + half + i];
    if (is_bwd) {
        x[base + i] = x1 * c + x2 * s;
        x[base + half + i] = -x1 * s + x2 * c;
    } else {
        x[base + i] = x1 * c - x2 * s;
        x[base + half + i] = x2 * c + x1 * s;
    }
}
"#)
}

pub fn gqa_attn_fwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> probs: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> sh_scores: array<f32, 512>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let q_pos = wg.x;
    let h_q = wg.y;
    let b = wg.z;
    let seq_len = p.u1;
    let n_q_heads = p.u2;
    let n_kv_heads = p.u3;
    let head_dim = p.u4;
    let scale = p.f0;
    let tid = lid.x;

    let n_rep = n_q_heads / n_kv_heads;
    let h_kv = h_q / n_rep;

    let q_base = ((b * seq_len + q_pos) * n_q_heads + h_q) * head_dim;
    let kv_batch_base = b * seq_len * n_kv_heads * head_dim;
    let kv_t_stride = n_kv_heads * head_dim;
    let kv_h_off = h_kv * head_dim;

    // 1. Compute causal attention scores for t = 0..=q_pos
    for (var t = 0u; t <= q_pos; t = t + 1u) {
        let k_base = kv_batch_base + t * kv_t_stride + kv_h_off;
        var dot: f32 = 0.0;
        for (var d = tid; d < head_dim; d = d + 64u) {
            dot = fma(q[q_base + d], k[k_base + d], dot);
        }
        sh_red[tid] = dot;
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; }
            workgroupBarrier();
        }
        if (tid == 0u) {
            sh_scores[t] = sh_red[0] * scale;
        }
        workgroupBarrier();
    }

    // 2. Softmax over 0..=q_pos
    var local_max: f32 = -1.0e30;
    for (var t = tid; t <= q_pos; t = t + 64u) {
        local_max = max(local_max, sh_scores[t]);
    }
    sh_red[tid] = local_max;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh_red[tid] = max(sh_red[tid], sh_red[tid + s]); }
        workgroupBarrier();
    }
    let mval = sh_red[0];

    var local_sum: f32 = 0.0;
    for (var t = tid; t <= q_pos; t = t + 64u) {
        let e = exp(sh_scores[t] - mval);
        sh_scores[t] = e;
        local_sum = local_sum + e;
    }
    sh_red[tid] = local_sum;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / max(sh_red[0], 1.0e-12);

    let prob_row = ((b * n_q_heads + h_q) * seq_len + q_pos) * seq_len;
    for (var t = tid; t < seq_len; t = t + 64u) {
        if (t <= q_pos) {
            let pr = sh_scores[t] * inv_sum;
            sh_scores[t] = pr;
            probs[prob_row + t] = pr;
        } else {
            probs[prob_row + t] = 0.0;
        }
    }
    workgroupBarrier();

    // 3. Weighted sum of V
    for (var d = tid; d < head_dim; d = d + 64u) {
        var acc: f32 = 0.0;
        for (var t = 0u; t <= q_pos; t = t + 1u) {
            let v_idx = kv_batch_base + t * kv_t_stride + kv_h_off + d;
            acc = fma(sh_scores[t], v[v_idx], acc);
        }
        out[q_base + d] = acc;
    }
}
"#)
}

pub fn gqa_attn_bwd_dq_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> probs: array<f32>;
@group(0) @binding(4) var<storage, read> dout: array<f32>;
@group(0) @binding(5) var<storage, read_write> dq: array<f32>;
@group(0) @binding(6) var<storage, read_write> dscores: array<f32>;

var<workgroup> sh_dp: array<f32, 512>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let q_pos = wg.x;
    let h_q = wg.y;
    let b = wg.z;
    let seq_len = p.u1;
    let n_q_heads = p.u2;
    let n_kv_heads = p.u3;
    let head_dim = p.u4;
    let scale = p.f0;
    let tid = lid.x;

    let n_rep = n_q_heads / n_kv_heads;
    let h_kv = h_q / n_rep;

    let q_base = ((b * seq_len + q_pos) * n_q_heads + h_q) * head_dim;
    let kv_batch_base = b * seq_len * n_kv_heads * head_dim;
    let kv_t_stride = n_kv_heads * head_dim;
    let kv_h_off = h_kv * head_dim;
    let prob_row = ((b * n_q_heads + h_q) * seq_len + q_pos) * seq_len;

    // 1. dp[t] = dot(dout[q_pos], v[t])
    for (var t = 0u; t <= q_pos; t = t + 1u) {
        let v_base = kv_batch_base + t * kv_t_stride + kv_h_off;
        var dot: f32 = 0.0;
        for (var d = tid; d < head_dim; d = d + 64u) {
            dot = fma(dout[q_base + d], v[v_base + d], dot);
        }
        sh_red[tid] = dot;
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; }
            workgroupBarrier();
        }
        if (tid == 0u) { sh_dp[t] = sh_red[0]; }
        workgroupBarrier();
    }

    // 2. dot_p = sum_{t<=q_pos} probs[t] * dp[t]
    var local_dot_p: f32 = 0.0;
    for (var t = tid; t <= q_pos; t = t + 64u) {
        local_dot_p = fma(probs[prob_row + t], sh_dp[t], local_dot_p);
    }
    sh_red[tid] = local_dot_p;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; }
        workgroupBarrier();
    }
    let dot_p = sh_red[0];

    // 3. dscores[t] = probs[t] * (dp[t] - dot_p) * scale
    for (var t = tid; t < seq_len; t = t + 64u) {
        if (t <= q_pos) {
            let ds = probs[prob_row + t] * (sh_dp[t] - dot_p) * scale;
            sh_dp[t] = ds;
            dscores[prob_row + t] = ds;
        } else {
            dscores[prob_row + t] = 0.0;
        }
    }
    workgroupBarrier();

    // 4. dq[d] = sum_{t<=q_pos} dscores[t] * k[t, d]
    for (var d = tid; d < head_dim; d = d + 64u) {
        var acc: f32 = 0.0;
        for (var t = 0u; t <= q_pos; t = t + 1u) {
            let k_idx = kv_batch_base + t * kv_t_stride + kv_h_off + d;
            acc = fma(sh_dp[t], k[k_idx], acc);
        }
        dq[q_base + d] = acc;
    }
}
"#)
}

pub fn gqa_attn_bwd_dkdv_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> dout: array<f32>;
@group(0) @binding(3) var<storage, read> probs: array<f32>;
@group(0) @binding(4) var<storage, read> dscores: array<f32>;
@group(0) @binding(5) var<storage, read_write> dk: array<f32>;
@group(0) @binding(6) var<storage, read_write> dv: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let kv_pos = wg.x;
    let h_kv = wg.y;
    let b = wg.z;
    let seq_len = p.u1;
    let n_q_heads = p.u2;
    let n_kv_heads = p.u3;
    let head_dim = p.u4;
    let tid = lid.x;

    let n_rep = n_q_heads / n_kv_heads;
    let kv_base = ((b * seq_len + kv_pos) * n_kv_heads + h_kv) * head_dim;

    for (var d = tid; d < head_dim; d = d + 64u) {
        var acc_k: f32 = 0.0;
        var acc_v: f32 = 0.0;
        for (var rep = 0u; rep < n_rep; rep = rep + 1u) {
            let h_q = h_kv * n_rep + rep;
            let prob_head_base = (b * n_q_heads + h_q) * seq_len * seq_len;
            for (var qp = kv_pos; qp < seq_len; qp = qp + 1u) {
                let p_idx = prob_head_base + qp * seq_len + kv_pos;
                let q_idx = ((b * seq_len + qp) * n_q_heads + h_q) * head_dim + d;
                acc_k = fma(dscores[p_idx], q[q_idx], acc_k);
                acc_v = fma(probs[p_idx], dout[q_idx], acc_v);
            }
        }
        dk[kv_base + d] = acc_k;
        dv[kv_base + d] = acc_v;
    }
}
"#)
}

pub fn swiglu_fwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> gate_pre: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> hidden: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.u0) { return; }
    let g = gate_pre[i];
    let sig = 1.0 / (1.0 + exp(-clamp(g, -60.0, 60.0)));
    hidden[i] = g * sig * up[i];
}
"#)
}

pub fn swiglu_bwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> gate_pre: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read> dhidden: array<f32>;
@group(0) @binding(4) var<storage, read_write> dgate: array<f32>;
@group(0) @binding(5) var<storage, read_write> dup: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.u0) { return; }
    let g = gate_pre[i];
    let sig = 1.0 / (1.0 + exp(-clamp(g, -60.0, 60.0)));
    let silu = g * sig;
    let dsilu = sig * (1.0 + g * (1.0 - sig));
    let dh = dhidden[i];
    dup[i] = dh * silu;
    dgate[i] = dh * up[i] * dsilu;
}
"#)
}

pub fn vec_add_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.u0) { return; }
    if (p.u1 == 0u) {
        out[i] = a[i] + b[i];
    } else if (p.u1 == 1u) {
        out[i] = out[i] + a[i];
    } else {
        out[i] = a[i];
    }
}
"#)
}

pub fn expert_gate_fwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ffn_out: array<f32>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.u0) { return; }
    let g = tanh(gate[0]);
    out[i] = x[i] + g * ffn_out[i];
}
"#)
}

pub fn expert_gate_bwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> dout: array<f32>;
@group(0) @binding(2) var<storage, read> ffn_out: array<f32>;
@group(0) @binding(3) var<storage, read> gate: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
@group(0) @binding(5) var<storage, read_write> dffn_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> dgate: array<atomic<u32>>;

var<workgroup> sh: array<f32, 256>;

fn atomic_add_f32(val: f32) {
    if (val == 0.0) { return; }
    var old_u = atomicLoad(&dgate[0]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&dgate[0], old_u, new_u);
        if (res.exchanged) { break; }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = gid.x;
    let tid = lid.x;
    let g = tanh(gate[0]);
    let dg_deriv = 1.0 - g * g;
    var contrib: f32 = 0.0;
    if (i < p.u0) {
        let d = dout[i];
        dx[i] = d;
        dffn_out[i] = d * g;
        contrib = d * ffn_out[i] * dg_deriv;
    }
    sh[tid] = contrib;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh[tid] = sh[tid] + sh[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) { atomic_add_f32(sh[0]); }
}
"#)
}

pub fn ce_fwd_bwd_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<i32>;
@group(0) @binding(3) var<storage, read_write> dlogits: array<f32>;
@group(0) @binding(4) var<storage, read_write> loss_acc: array<atomic<u32>>;

var<workgroup> sh: array<f32, 256>;

fn atomic_add_loss(val: f32) {
    var old_u = atomicLoad(&loss_acc[0]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&loss_acc[0], old_u, new_u);
        if (res.exchanged) { break; }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    if (row >= p.u0) { return; }
    let vocab = p.u1;
    let tid = lid.x;
    let base = row * vocab;
    let tgt = targets[row];

    if (tgt < 0 || u32(tgt) >= vocab) {
        for (var v = tid; v < vocab; v = v + 256u) {
            dlogits[base + v] = 0.0;
        }
        return;
    }
    let tgt_u = u32(tgt);

    var lmax: f32 = -1.0e30;
    for (var v = tid; v < vocab; v = v + 256u) {
        lmax = max(lmax, logits[base + v]);
    }
    sh[tid] = lmax;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh[tid] = max(sh[tid], sh[tid + s]); }
        workgroupBarrier();
    }
    let mval = sh[0];

    var lsum: f32 = 0.0;
    for (var v = tid; v < vocab; v = v + 256u) {
        lsum = lsum + exp(logits[base + v] - mval);
    }
    sh[tid] = lsum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh[tid] = sh[tid] + sh[tid + s]; }
        workgroupBarrier();
    }
    let sum_exp = max(sh[0], 1.0e-12);
    let log_z = mval + log(sum_exp);
    let inv_sum = 1.0 / sum_exp;

    if (tid == 0u) {
        let loss = log_z - logits[base + tgt_u];
        atomic_add_loss(loss);
        atomicAdd(&loss_acc[1], 1u);
    }

    for (var v = tid; v < vocab; v = v + 256u) {
        var prob = exp(logits[base + v] - mval) * inv_sum;
        if (v == tgt_u) { prob = prob - 1.0; }
        dlogits[base + v] = prob;
    }
}
"#)
}

pub fn scale_by_valid_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> loss_acc: array<u32>;
@group(0) @binding(2) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let cnt = max(1u, loss_acc[1]);
    let inv_cnt = 1.0 / f32(cnt);
    let stride = nwg.x * 256u;
    for (var i = gid.x; i < p.u0; i = i + stride) {
        data[i] = data[i] * inv_cnt;
    }
}
"#)
}

pub fn grad_norm_sq_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> norm_sq: array<atomic<u32>>;

var<workgroup> sh: array<f32, 256>;

fn atomic_add_f32(val: f32) {
    if (val == 0.0) { return; }
    var old_u = atomicLoad(&norm_sq[0]);
    loop {
        let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
        let res = atomicCompareExchangeWeak(&norm_sq[0], old_u, new_u);
        if (res.exchanged) { break; }
        old_u = res.old_value;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = gid.x;
    let tid = lid.x;
    var v: f32 = 0.0;
    if (i < p.u0) {
        let g = grad[i];
        v = g * g;
    }
    sh[tid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh[tid] = sh[tid] + sh[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) { atomic_add_f32(sh[0]); }
}
"#)
}

pub fn adamw_step_wgsl() -> String {
    format!("{OP_PARAMS_HEADER}{}", r#"
@group(0) @binding(1) var<storage, read> norm_sq: array<f32>;
@group(0) @binding(2) var<storage, read_write> param: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad: array<f32>;
@group(0) @binding(4) var<storage, read_write> m_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_buf: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.u0) { return; }
    let apply_decay = p.u1 != 0u;
    let lr = p.f0;
    let beta1 = p.f1;
    let beta2 = p.f2;
    let wd = p.f3;
    let inv_bc1 = p.f4;
    let inv_bc2 = p.f5;
    let max_norm = p.f6;
    let eps = p.f7;

    let gnorm = sqrt(max(0.0, norm_sq[0]));
    var clip: f32 = 1.0;
    if (gnorm > max_norm && max_norm > 0.0) {
        clip = max_norm / (gnorm + 1.0e-6);
    }

    let g = grad[i] * clip;
    var w = param[i];
    if (apply_decay) {
        w = w * (1.0 - lr * wd);
    }
    let m_new = beta1 * m_buf[i] + (1.0 - beta1) * g;
    let v_new = beta2 * v_buf[i] + (1.0 - beta2) * g * g;
    m_buf[i] = m_new;
    v_buf[i] = v_new;
    let m_hat = m_new * inv_bc1;
    let v_hat = v_new * inv_bc2;
    param[i] = w - lr * m_hat / (sqrt(v_hat) + eps);
}
"#)
}