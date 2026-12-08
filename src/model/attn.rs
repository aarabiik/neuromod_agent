//! Attention & FFN blocks: RMSNorm, GroupedQueryAttention (RoPE + KV-cache), SwiGLU, NaN-safe MemoryBridge.

use crate::nn::{
    linear_bwd, linear_fwd, rmsnorm_bwd, rmsnorm_fwd, rope_apply_inplace, rope_bwd_inplace,
    RopeCache,
};
use crate::nn::ops::{silu, silu_deriv};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub fn rand_normal<R: Rng>(rng: &mut R, len: usize, std: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1: f32 = rng.gen::<f32>().max(1e-7);
        let u2: f32 = rng.gen::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt() * std;
        let theta = std::f32::consts::TAU * u2;
        out.push(mag * theta.cos());
        if out.len() < len {
            out.push(mag * theta.sin());
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RMSNorm {
    pub weight: Vec<f32>,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { weight: vec![1.0; dim], eps }
    }
    pub fn forward(&self, x: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>) {
        rmsnorm_fwd(x, &self.weight, rows, self.weight.len(), self.eps)
    }
}

#[derive(Debug, Clone, Default)]
pub struct KvCacheLayer {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
}

impl KvCacheLayer {
    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupedQueryAttention {
    pub d_model: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
}

pub struct GqaCache {
    pub x_in: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_probs: Vec<f32>,
    pub attn_out: Vec<f32>,
}

pub struct GqaGrads {
    pub dq_proj: Vec<f32>,
    pub dk_proj: Vec<f32>,
    pub dv_proj: Vec<f32>,
    pub do_proj: Vec<f32>,
}

impl GqaGrads {
    pub fn zeros(gqa: &GroupedQueryAttention) -> Self {
        Self {
            dq_proj: vec![0.0; gqa.q_proj.len()],
            dk_proj: vec![0.0; gqa.k_proj.len()],
            dv_proj: vec![0.0; gqa.v_proj.len()],
            do_proj: vec![0.0; gqa.o_proj.len()],
        }
    }
    pub fn zero_out(&mut self) {
        self.dq_proj.fill(0.0);
        self.dk_proj.fill(0.0);
        self.dv_proj.fill(0.0);
        self.do_proj.fill(0.0);
    }
}

impl GroupedQueryAttention {
    pub fn new<R: Rng>(
        rng: &mut R,
        d_model: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        resid_std: f32,
    ) -> Self {
        let kv_dim = n_kv_heads * head_dim;
        Self {
            d_model,
            n_q_heads,
            n_kv_heads,
            head_dim,
            q_proj: rand_normal(rng, d_model * d_model, 0.02),
            k_proj: rand_normal(rng, kv_dim * d_model, 0.02),
            v_proj: rand_normal(rng, kv_dim * d_model, 0.02),
            o_proj: rand_normal(rng, d_model * d_model, resid_std),
        }
    }

    pub fn forward_infer(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        rope: &RopeCache,
        attention_mask: Option<&[bool]>,
        kv_cache: Option<&mut KvCacheLayer>,
    ) -> Vec<f32> {
        let rows = batch * seq_len;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let n_rep = self.n_q_heads / self.n_kv_heads;
        let scale = (self.head_dim as f32).sqrt().recip();

        let mut q = linear_fwd(x, &self.q_proj, rows, self.d_model, self.d_model);
        let mut k = linear_fwd(x, &self.k_proj, rows, self.d_model, kv_dim);
        let v = linear_fwd(x, &self.v_proj, rows, self.d_model, kv_dim);

        let pos_offset = kv_cache.as_ref().map(|c| c.len).unwrap_or(0);
        rope_apply_inplace(&mut q, batch, seq_len, self.n_q_heads, self.head_dim, pos_offset, rope);
        rope_apply_inplace(&mut k, batch, seq_len, self.n_kv_heads, self.head_dim, pos_offset, rope);

        let (k_full, v_full, total_len) = if let Some(cache) = kv_cache {
            debug_assert_eq!(batch, 1);
            cache.k.extend_from_slice(&k);
            cache.v.extend_from_slice(&v);
            cache.len += seq_len;
            (cache.k.as_slice(), cache.v.as_slice(), cache.len)
        } else {
            (k.as_slice(), v.as_slice(), seq_len)
        };

        let mut attn_out = vec![0.0f32; rows * self.d_model];
        let mut scores = vec![0.0f32; total_len];

        for b in 0..batch {
            for t in 0..seq_len {
                let max_k = (pos_offset + t + 1).min(total_len);
                for h in 0..self.n_q_heads {
                    let kvh = h / n_rep;
                    let q_off = (b * seq_len + t) * self.d_model + h * self.head_dim;
                    let q_vec = &q[q_off..q_off + self.head_dim];

                    let mut max_s = f32::NEG_INFINITY;
                    let mut any_valid = false;
                    for s in 0..max_k {
                        if attention_mask.map(|m| m[b * total_len + s]).unwrap_or(true) {
                            any_valid = true;
                            let k_off = (b * total_len + s) * kv_dim + kvh * self.head_dim;
                            let k_vec = &k_full[k_off..k_off + self.head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..self.head_dim {
                                dot += q_vec[d] * k_vec[d];
                            }
                            let sc = dot * scale;
                            scores[s] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        } else {
                            scores[s] = f32::NEG_INFINITY;
                        }
                    }
                    if !any_valid {
                        scores[0] = 0.0;
                        max_s = 0.0;
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..max_k {
                        if scores[s].is_finite() {
                            let e = (scores[s] - max_s).exp();
                            scores[s] = e;
                            sum_e += e;
                        } else {
                            scores[s] = 0.0;
                        }
                    }
                    let inv = sum_e.max(1e-30).recip();
                    let o_vec = &mut attn_out[q_off..q_off + self.head_dim];
                    for s in 0..max_k {
                        let p = scores[s] * inv;
                        if p == 0.0 {
                            continue;
                        }
                        let v_off = (b * total_len + s) * kv_dim + kvh * self.head_dim;
                        let v_vec = &v_full[v_off..v_off + self.head_dim];
                        for d in 0..self.head_dim {
                            o_vec[d] += p * v_vec[d];
                        }
                    }
                }
            }
        }
        linear_fwd(&attn_out, &self.o_proj, rows, self.d_model, self.d_model)
    }

    pub fn forward_train(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        rope: &RopeCache,
        attention_mask: Option<&[bool]>,
    ) -> (Vec<f32>, GqaCache) {
        let rows = batch * seq_len;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let n_rep = self.n_q_heads / self.n_kv_heads;
        let scale = (self.head_dim as f32).sqrt().recip();

        let mut q = linear_fwd(x, &self.q_proj, rows, self.d_model, self.d_model);
        let mut k = linear_fwd(x, &self.k_proj, rows, self.d_model, kv_dim);
        let v = linear_fwd(x, &self.v_proj, rows, self.d_model, kv_dim);

        rope_apply_inplace(&mut q, batch, seq_len, self.n_q_heads, self.head_dim, 0, rope);
        rope_apply_inplace(&mut k, batch, seq_len, self.n_kv_heads, self.head_dim, 0, rope);

        let mut attn_probs = vec![0.0f32; batch * self.n_q_heads * seq_len * seq_len];
        let mut attn_out = vec![0.0f32; rows * self.d_model];

        for b in 0..batch {
            for h in 0..self.n_q_heads {
                let kvh = h / n_rep;
                let p_base = (b * self.n_q_heads + h) * seq_len * seq_len;
                for t in 0..seq_len {
                    let q_off = (b * seq_len + t) * self.d_model + h * self.head_dim;
                    let q_vec = &q[q_off..q_off + self.head_dim];
                    let p_row = &mut attn_probs[p_base + t * seq_len..p_base + (t + 1) * seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    let mut any_valid = false;
                    for s in 0..=t {
                        if attention_mask.map(|m| m[b * seq_len + s]).unwrap_or(true) {
                            any_valid = true;
                            let k_off = (b * seq_len + s) * kv_dim + kvh * self.head_dim;
                            let k_vec = &k[k_off..k_off + self.head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..self.head_dim {
                                dot += q_vec[d] * k_vec[d];
                            }
                            let sc = dot * scale;
                            p_row[s] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        } else {
                            p_row[s] = f32::NEG_INFINITY;
                        }
                    }
                    if !any_valid {
                        p_row[0] = 0.0;
                        max_s = 0.0;
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..=t {
                        if p_row[s].is_finite() {
                            let e = (p_row[s] - max_s).exp();
                            p_row[s] = e;
                            sum_e += e;
                        } else {
                            p_row[s] = 0.0;
                        }
                    }
                    let inv = sum_e.max(1e-30).recip();
                    let o_vec = &mut attn_out[q_off..q_off + self.head_dim];
                    for s in 0..=t {
                        let p = p_row[s] * inv;
                        p_row[s] = p;
                        if p == 0.0 {
                            continue;
                        }
                        let v_off = (b * seq_len + s) * kv_dim + kvh * self.head_dim;
                        let v_vec = &v[v_off..v_off + self.head_dim];
                        for d in 0..self.head_dim {
                            o_vec[d] += p * v_vec[d];
                        }
                    }
                }
            }
        }
        let out = linear_fwd(&attn_out, &self.o_proj, rows, self.d_model, self.d_model);
        (
            out,
            GqaCache {
                x_in: x.to_vec(),
                q,
                k,
                v,
                attn_probs,
                attn_out,
            },
        )
    }

    pub fn backward(
        &self,
        dout: &[f32],
        cache: &GqaCache,
        batch: usize,
        seq_len: usize,
        rope: &RopeCache,
        dx: &mut [f32],
        grads: &mut GqaGrads,
    ) {
        let rows = batch * seq_len;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let n_rep = self.n_q_heads / self.n_kv_heads;
        let scale = (self.head_dim as f32).sqrt().recip();

        let mut dattn_out = vec![0.0f32; rows * self.d_model];
        linear_bwd(&cache.attn_out, &self.o_proj, dout, &mut dattn_out, &mut grads.do_proj, rows, self.d_model, self.d_model);

        let mut dq = vec![0.0f32; rows * self.d_model];
        let mut dk = vec![0.0f32; rows * kv_dim];
        let mut dv = vec![0.0f32; rows * kv_dim];
        let mut dp = vec![0.0f32; seq_len];

        for b in 0..batch {
            for h in 0..self.n_q_heads {
                let kvh = h / n_rep;
                let p_base = (b * self.n_q_heads + h) * seq_len * seq_len;
                for t in 0..seq_len {
                    let o_off = (b * seq_len + t) * self.d_model + h * self.head_dim;
                    let do_vec = &dattn_out[o_off..o_off + self.head_dim];
                    let p_row = &cache.attn_probs[p_base + t * seq_len..p_base + (t + 1) * seq_len];
                    let mut dot_p_dp = 0.0f32;
                    for s in 0..=t {
                        let p = p_row[s];
                        let v_off = (b * seq_len + s) * kv_dim + kvh * self.head_dim;
                        let v_vec = &cache.v[v_off..v_off + self.head_dim];
                        let mut d_ps = 0.0f32;
                        for d in 0..self.head_dim {
                            d_ps += do_vec[d] * v_vec[d];
                            dv[v_off + d] += p * do_vec[d];
                        }
                        dp[s] = d_ps;
                        dot_p_dp += p * d_ps;
                    }
                    let q_vec = &cache.q[o_off..o_off + self.head_dim];
                    for s in 0..=t {
                        let p = p_row[s];
                        if p == 0.0 {
                            continue;
                        }
                        let ds = p * (dp[s] - dot_p_dp) * scale;
                        let k_off = (b * seq_len + s) * kv_dim + kvh * self.head_dim;
                        let k_vec = &cache.k[k_off..k_off + self.head_dim];
                        for d in 0..self.head_dim {
                            dq[o_off + d] += ds * k_vec[d];
                            dk[k_off + d] += ds * q_vec[d];
                        }
                    }
                }
            }
        }
        rope_bwd_inplace(&mut dq, batch, seq_len, self.n_q_heads, self.head_dim, 0, rope);
        rope_bwd_inplace(&mut dk, batch, seq_len, self.n_kv_heads, self.head_dim, 0, rope);

        linear_bwd(&cache.x_in, &self.q_proj, &dq, dx, &mut grads.dq_proj, rows, self.d_model, self.d_model);
        linear_bwd(&cache.x_in, &self.k_proj, &dk, dx, &mut grads.dk_proj, rows, self.d_model, kv_dim);
        linear_bwd(&cache.x_in, &self.v_proj, &dv, dx, &mut grads.dv_proj, rows, self.d_model, kv_dim);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwiGLU {
    pub d_model: usize,
    pub d_ff: usize,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

pub struct SwiGLUCache {
    pub x_in: Vec<f32>,
    pub gate_pre: Vec<f32>,
    pub up: Vec<f32>,
    pub hidden: Vec<f32>,
}

pub struct SwiGLUGrads {
    pub dw_gate: Vec<f32>,
    pub dw_up: Vec<f32>,
    pub dw_down: Vec<f32>,
}

impl SwiGLUGrads {
    pub fn zeros(ffn: &SwiGLU) -> Self {
        Self {
            dw_gate: vec![0.0; ffn.w_gate.len()],
            dw_up: vec![0.0; ffn.w_up.len()],
            dw_down: vec![0.0; ffn.w_down.len()],
        }
    }
    pub fn zero_out(&mut self) {
        self.dw_gate.fill(0.0);
        self.dw_up.fill(0.0);
        self.dw_down.fill(0.0);
    }
}

impl SwiGLU {
    pub fn new<R: Rng>(rng: &mut R, d_model: usize, d_ff: usize, resid_std: f32) -> Self {
        Self {
            d_model,
            d_ff,
            w_gate: rand_normal(rng, d_ff * d_model, 0.02),
            w_up: rand_normal(rng, d_ff * d_model, 0.02),
            w_down: rand_normal(rng, d_model * d_ff, resid_std),
        }
    }

    pub fn forward_infer(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut g = linear_fwd(x, &self.w_gate, rows, self.d_model, self.d_ff);
        let u = linear_fwd(x, &self.w_up, rows, self.d_model, self.d_ff);
        for i in 0..g.len() {
            g[i] = silu(g[i]) * u[i];
        }
        linear_fwd(&g, &self.w_down, rows, self.d_ff, self.d_model)
    }

    pub fn forward_train(&self, x: &[f32], rows: usize) -> (Vec<f32>, SwiGLUCache) {
        let gate_pre = linear_fwd(x, &self.w_gate, rows, self.d_model, self.d_ff);
        let up = linear_fwd(x, &self.w_up, rows, self.d_model, self.d_ff);
        let mut hidden = vec![0.0f32; gate_pre.len()];
        for i in 0..hidden.len() {
            hidden[i] = silu(gate_pre[i]) * up[i];
        }
        let out = linear_fwd(&hidden, &self.w_down, rows, self.d_ff, self.d_model);
        (out, SwiGLUCache { x_in: x.to_vec(), gate_pre, up, hidden })
    }

    pub fn backward(&self, dout: &[f32], cache: &SwiGLUCache, rows: usize, dx: &mut [f32], grads: &mut SwiGLUGrads) {
        let mut dhidden = vec![0.0f32; rows * self.d_ff];
        linear_bwd(&cache.hidden, &self.w_down, dout, &mut dhidden, &mut grads.dw_down, rows, self.d_ff, self.d_model);
        let mut dgate = vec![0.0f32; rows * self.d_ff];
        let mut dup = vec![0.0f32; rows * self.d_ff];
        for i in 0..dhidden.len() {
            let dh = dhidden[i];
            let gp = cache.gate_pre[i];
            dup[i] = dh * silu(gp);
            dgate[i] = dh * cache.up[i] * silu_deriv(gp);
        }
        linear_bwd(&cache.x_in, &self.w_gate, &dgate, dx, &mut grads.dw_gate, rows, self.d_model, self.d_ff);
        linear_bwd(&cache.x_in, &self.w_up, &dup, dx, &mut grads.dw_up, rows, self.d_model, self.d_ff);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBridge {
    pub d_model: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_norm: RMSNorm,
    pub kv_norm: RMSNorm,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub gate: Vec<f32>,
}

pub struct MemoryBridgeCache {
    pub active: bool,
    pub m: usize,
    pub x_in: Vec<f32>,
    pub q_normed: Vec<f32>,
    pub q_inv_rms: Vec<f32>,
    pub mem_in: Vec<f32>,
    pub kv_normed: Vec<f32>,
    pub kv_inv_rms: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub probs: Vec<f32>,
    pub ctx: Vec<f32>,
    pub o_out: Vec<f32>,
    pub has_mem: Vec<bool>,
}

pub struct MemoryBridgeGrads {
    pub dq_norm: Vec<f32>,
    pub dkv_norm: Vec<f32>,
    pub dq_proj: Vec<f32>,
    pub dk_proj: Vec<f32>,
    pub dv_proj: Vec<f32>,
    pub do_proj: Vec<f32>,
    pub dgate: Vec<f32>,
}

impl MemoryBridgeGrads {
    pub fn zeros(mb: &MemoryBridge) -> Self {
        Self {
            dq_norm: vec![0.0; mb.q_norm.weight.len()],
            dkv_norm: vec![0.0; mb.kv_norm.weight.len()],
            dq_proj: vec![0.0; mb.q_proj.len()],
            dk_proj: vec![0.0; mb.k_proj.len()],
            dv_proj: vec![0.0; mb.v_proj.len()],
            do_proj: vec![0.0; mb.o_proj.len()],
            dgate: vec![0.0; 1],
        }
    }
    pub fn zero_out(&mut self) {
        self.dq_norm.fill(0.0);
        self.dkv_norm.fill(0.0);
        self.dq_proj.fill(0.0);
        self.dk_proj.fill(0.0);
        self.dv_proj.fill(0.0);
        self.do_proj.fill(0.0);
        self.dgate.fill(0.0);
    }
}

impl MemoryBridge {
    pub fn new<R: Rng>(
        rng: &mut R,
        d_model: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        norm_eps: f32,
        resid_std: f32,
    ) -> Self {
        let kv_dim = n_kv_heads * head_dim;
        Self {
            d_model,
            n_q_heads,
            n_kv_heads,
            head_dim,
            q_norm: RMSNorm::new(d_model, norm_eps),
            kv_norm: RMSNorm::new(d_model, norm_eps),
            q_proj: rand_normal(rng, d_model * d_model, 0.02),
            k_proj: rand_normal(rng, kv_dim * d_model, 0.02),
            v_proj: rand_normal(rng, kv_dim * d_model, 0.02),
            o_proj: rand_normal(rng, d_model * d_model, resid_std),
            gate: vec![0.0],
        }
    }

    pub fn forward_train(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        memory_kv: Option<(&[f32], usize)>,
        memory_mask: Option<&[bool]>,
    ) -> (Vec<f32>, MemoryBridgeCache) {
        let empty = MemoryBridgeCache {
            active: false, m: 0, x_in: Vec::new(), q_normed: Vec::new(), q_inv_rms: Vec::new(),
            mem_in: Vec::new(), kv_normed: Vec::new(), kv_inv_rms: Vec::new(),
            q: Vec::new(), k: Vec::new(), v: Vec::new(), probs: Vec::new(),
            ctx: Vec::new(), o_out: Vec::new(), has_mem: Vec::new(),
        };
        let Some((raw_mem, m)) = memory_kv else { return (x.to_vec(), empty); };
        if m == 0 || raw_mem.is_empty() { return (x.to_vec(), empty); }

        let mut mem_in = vec![0.0f32; batch * m * self.d_model];
        if raw_mem.len() == m * self.d_model {
            for b in 0..batch {
                mem_in[b * m * self.d_model..(b + 1) * m * self.d_model].copy_from_slice(raw_mem);
            }
        } else {
            mem_in.copy_from_slice(&raw_mem[..batch * m * self.d_model]);
        }

        let mut mask = vec![true; batch * m];
        if let Some(rm) = memory_mask {
            if rm.len() == m {
                for b in 0..batch { mask[b * m..(b + 1) * m].copy_from_slice(rm); }
            } else {
                mask.copy_from_slice(&rm[..batch * m]);
            }
        }

        // Hard Invariant #9: dummy valid slot for rows with all-False memory mask -> zero NaNs
        let mut has_mem = vec![false; batch];
        let mut any_has_mem = false;
        for b in 0..batch {
            if (0..m).any(|s| mask[b * m + s]) {
                has_mem[b] = true;
                any_has_mem = true;
            } else {
                mask[b * m] = true;
            }
        }
        if !any_has_mem { return (x.to_vec(), empty); }

        let rows = batch * seq_len;
        let mem_rows = batch * m;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let n_rep = self.n_q_heads / self.n_kv_heads;
        let scale = (self.head_dim as f32).sqrt().recip();

        let (q_normed, q_inv_rms) = self.q_norm.forward(x, rows);
        let (kv_normed, kv_inv_rms) = self.kv_norm.forward(&mem_in, mem_rows);
        let q = linear_fwd(&q_normed, &self.q_proj, rows, self.d_model, self.d_model);
        let k = linear_fwd(&kv_normed, &self.k_proj, mem_rows, self.d_model, kv_dim);
        let v = linear_fwd(&kv_normed, &self.v_proj, mem_rows, self.d_model, kv_dim);

        let mut probs = vec![0.0f32; batch * self.n_q_heads * seq_len * m];
        let mut ctx = vec![0.0f32; rows * self.d_model];

        for b in 0..batch {
            for h in 0..self.n_q_heads {
                let kvh = h / n_rep;
                let p_base = (b * self.n_q_heads + h) * seq_len * m;
                for t in 0..seq_len {
                    let q_off = (b * seq_len + t) * self.d_model + h * self.head_dim;
                    let q_vec = &q[q_off..q_off + self.head_dim];
                    let p_row = &mut probs[p_base + t * m..p_base + (t + 1) * m];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..m {
                        if mask[b * m + s] {
                            let k_off = (b * m + s) * kv_dim + kvh * self.head_dim;
                            let k_vec = &k[k_off..k_off + self.head_dim];
                            let mut dot = 0.0f32;
                            for d in 0..self.head_dim { dot += q_vec[d] * k_vec[d]; }
                            let sc = dot * scale;
                            p_row[s] = sc;
                            if sc > max_s { max_s = sc; }
                        } else {
                            p_row[s] = f32::NEG_INFINITY;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in 0..m {
                        if p_row[s].is_finite() {
                            let e = (p_row[s] - max_s).exp();
                            p_row[s] = e;
                            sum_e += e;
                        } else {
                            p_row[s] = 0.0;
                        }
                    }
                    let inv = sum_e.max(1e-30).recip();
                    let o_vec = &mut ctx[q_off..q_off + self.head_dim];
                    for s in 0..m {
                        let p = p_row[s] * inv;
                        p_row[s] = p;
                        if p == 0.0 { continue; }
                        let v_off = (b * m + s) * kv_dim + kvh * self.head_dim;
                        let v_vec = &v[v_off..v_off + self.head_dim];
                        for d in 0..self.head_dim { o_vec[d] += p * v_vec[d]; }
                    }
                }
            }
        }

        let mut o_out = linear_fwd(&ctx, &self.o_proj, rows, self.d_model, self.d_model);
        let g = self.gate[0].tanh();
        let mut out = x.to_vec();
        for b in 0..batch {
            let mult = if has_mem[b] { 1.0f32 } else { 0.0f32 };
            for t in 0..seq_len {
                let off = (b * seq_len + t) * self.d_model;
                for d in 0..self.d_model {
                    o_out[off + d] *= mult;
                    out[off + d] += g * o_out[off + d];
                }
            }
        }
        (out, MemoryBridgeCache {
            active: true, m, x_in: x.to_vec(), q_normed, q_inv_rms, mem_in, kv_normed, kv_inv_rms,
            q, k, v, probs, ctx, o_out, has_mem,
        })
    }

    pub fn forward_infer(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        memory_kv: Option<(&[f32], usize)>,
        memory_mask: Option<&[bool]>,
    ) -> Vec<f32> {
        self.forward_train(x, batch, seq_len, memory_kv, memory_mask).0
    }

    pub fn backward(
        &self,
        dout: &[f32],
        cache: &MemoryBridgeCache,
        batch: usize,
        seq_len: usize,
        dx: &mut [f32],
        grads: &mut MemoryBridgeGrads,
    ) {
        for i in 0..dout.len() { dx[i] += dout[i]; }
        if !cache.active { return; }

        let rows = batch * seq_len;
        let m = cache.m;
        let mem_rows = batch * m;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let n_rep = self.n_q_heads / self.n_kv_heads;
        let scale = (self.head_dim as f32).sqrt().recip();

        let g = self.gate[0].tanh();
        let dg_deriv = 1.0 - g * g;
        let mut do_out = vec![0.0f32; rows * self.d_model];
        let mut dgate_acc = 0.0f32;
        for b in 0..batch {
            let mult = if cache.has_mem[b] { g } else { 0.0 };
            for t in 0..seq_len {
                let off = (b * seq_len + t) * self.d_model;
                for d in 0..self.d_model {
                    let dy = dout[off + d];
                    dgate_acc += dy * cache.o_out[off + d] * dg_deriv;
                    do_out[off + d] = dy * mult;
                }
            }
        }
        grads.dgate[0] += dgate_acc;

        let mut dctx = vec![0.0f32; rows * self.d_model];
        linear_bwd(&cache.ctx, &self.o_proj, &do_out, &mut dctx, &mut grads.do_proj, rows, self.d_model, self.d_model);

        let mut dq = vec![0.0f32; rows * self.d_model];
        let mut dk = vec![0.0f32; mem_rows * kv_dim];
        let mut dv = vec![0.0f32; mem_rows * kv_dim];
        let mut dp = vec![0.0f32; m];

        for b in 0..batch {
            if !cache.has_mem[b] { continue; }
            for h in 0..self.n_q_heads {
                let kvh = h / n_rep;
                let p_base = (b * self.n_q_heads + h) * seq_len * m;
                for t in 0..seq_len {
                    let o_off = (b * seq_len + t) * self.d_model + h * self.head_dim;
                    let do_vec = &dctx[o_off..o_off + self.head_dim];
                    let p_row = &cache.probs[p_base + t * m..p_base + (t + 1) * m];
                    let mut dot_p_dp = 0.0f32;
                    for s in 0..m {
                        let p = p_row[s];
                        let v_off = (b * m + s) * kv_dim + kvh * self.head_dim;
                        let v_vec = &cache.v[v_off..v_off + self.head_dim];
                        let mut d_ps = 0.0f32;
                        for d in 0..self.head_dim {
                            d_ps += do_vec[d] * v_vec[d];
                            dv[v_off + d] += p * do_vec[d];
                        }
                        dp[s] = d_ps;
                        dot_p_dp += p * d_ps;
                    }
                    let q_vec = &cache.q[o_off..o_off + self.head_dim];
                    for s in 0..m {
                        let p = p_row[s];
                        if p == 0.0 { continue; }
                        let ds = p * (dp[s] - dot_p_dp) * scale;
                        let k_off = (b * m + s) * kv_dim + kvh * self.head_dim;
                        let k_vec = &cache.k[k_off..k_off + self.head_dim];
                        for d in 0..self.head_dim {
                            dq[o_off + d] += ds * k_vec[d];
                            dk[k_off + d] += ds * q_vec[d];
                        }
                    }
                }
            }
        }

        let mut dq_normed = vec![0.0f32; rows * self.d_model];
        linear_bwd(&cache.q_normed, &self.q_proj, &dq, &mut dq_normed, &mut grads.dq_proj, rows, self.d_model, self.d_model);
        rmsnorm_bwd(&cache.x_in, &self.q_norm.weight, &cache.q_inv_rms, &dq_normed, dx, &mut grads.dq_norm, rows, self.d_model);

        let mut dkv_normed = vec![0.0f32; mem_rows * self.d_model];
        linear_bwd(&cache.kv_normed, &self.k_proj, &dk, &mut dkv_normed, &mut grads.dk_proj, mem_rows, self.d_model, kv_dim);
        linear_bwd(&cache.kv_normed, &self.v_proj, &dv, &mut dkv_normed, &mut grads.dv_proj, mem_rows, self.d_model, kv_dim);
        let mut dummy_dmem = vec![0.0f32; mem_rows * self.d_model];
        rmsnorm_bwd(&cache.mem_in, &self.kv_norm.weight, &cache.kv_inv_rms, &dkv_normed, &mut dummy_dmem, &mut grads.dkv_norm, mem_rows, self.d_model);
    }
}