//! Plastic & Modulatory blocks: FiLM6D, FastWeightPlasticProjection (Oja |r|), SparseExpertSlot (zero-alloc swap).

use crate::model::attn::{rand_normal, RMSNorm, SwiGLU, SwiGLUCache, SwiGLUGrads};
use crate::nn::{linear_bwd, linear_fwd, linear_fwd_add, matmul_nn, matmul_tn, rmsnorm_bwd, sgemm};
use crate::nn::ops::{silu, silu_deriv};
use rand::Rng;
use serde::{Deserialize, Serialize};

// =========================================================================
// FiLM6D: 6D Endocrine Modulation
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FiLM6D {
    pub d_model: usize,
    pub emotion_dim: usize,
    pub hidden_dim: usize,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

pub struct FiLM6DCache {
    pub active: bool,
    pub h_in: Vec<f32>,
    pub emo_b: Vec<f32>,
    pub z1: Vec<f32>,
    pub a1: Vec<f32>,
    pub raw: Vec<f32>,
    pub gamma: Vec<f32>,
}

pub struct FiLM6DGrads {
    pub dfc1_w: Vec<f32>,
    pub dfc1_b: Vec<f32>,
    pub dfc2_w: Vec<f32>,
    pub dfc2_b: Vec<f32>,
}

impl FiLM6DGrads {
    pub fn zeros(f: &FiLM6D) -> Self {
        Self {
            dfc1_w: vec![0.0; f.fc1_w.len()],
            dfc1_b: vec![0.0; f.fc1_b.len()],
            dfc2_w: vec![0.0; f.fc2_w.len()],
            dfc2_b: vec![0.0; f.fc2_b.len()],
        }
    }
    pub fn zero_out(&mut self) {
        self.dfc1_w.fill(0.0);
        self.dfc1_b.fill(0.0);
        self.dfc2_w.fill(0.0);
        self.dfc2_b.fill(0.0);
    }
}

impl FiLM6D {
    pub fn new<R: Rng>(rng: &mut R, d_model: usize, emotion_dim: usize, hidden_dim: usize) -> Self {
        Self {
            d_model,
            emotion_dim,
            hidden_dim,
            fc1_w: rand_normal(rng, hidden_dim * emotion_dim, 0.02),
            fc1_b: vec![0.0; hidden_dim],
            fc2_w: rand_normal(rng, 2 * d_model * hidden_dim, 0.02),
            fc2_b: vec![0.0; 2 * d_model],
        }
    }

    fn expand_emotion(&self, emotion: &[f32], batch: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * self.emotion_dim];
        if emotion.len() == self.emotion_dim {
            for b in 0..batch {
                out[b * self.emotion_dim..(b + 1) * self.emotion_dim].copy_from_slice(emotion);
            }
        } else {
            out.copy_from_slice(&emotion[..batch * self.emotion_dim]);
        }
        out
    }

    pub fn forward_infer(&self, h: &[f32], batch: usize, seq_len: usize, emotion: Option<&[f32]>) -> Vec<f32> {
        let Some(emo) = emotion else { return h.to_vec(); };
        let emo_b = self.expand_emotion(emo, batch);
        let mut a1 = linear_fwd(&emo_b, &self.fc1_w, batch, self.emotion_dim, self.hidden_dim);
        for b in 0..batch {
            for j in 0..self.hidden_dim {
                let idx = b * self.hidden_dim + j;
                a1[idx] = silu(a1[idx] + self.fc1_b[j]);
            }
        }
        let mut raw = linear_fwd(&a1, &self.fc2_w, batch, self.hidden_dim, 2 * self.d_model);
        for b in 0..batch {
            for j in 0..2 * self.d_model {
                raw[b * 2 * self.d_model + j] += self.fc2_b[j];
            }
        }
        let mut out = vec![0.0f32; h.len()];
        for b in 0..batch {
            let r_off = b * 2 * self.d_model;
            for t in 0..seq_len {
                let h_off = (b * seq_len + t) * self.d_model;
                for d in 0..self.d_model {
                    let gamma = 1.0 + 0.5 * raw[r_off + d].tanh();
                    let beta = 0.5 * raw[r_off + self.d_model + d].tanh();
                    out[h_off + d] = h[h_off + d] * gamma + beta;
                }
            }
        }
        out
    }

    pub fn forward_train(
        &self,
        h: &[f32],
        batch: usize,
        seq_len: usize,
        emotion: Option<&[f32]>,
    ) -> (Vec<f32>, FiLM6DCache) {
        let Some(emo) = emotion else {
            return (
                h.to_vec(),
                FiLM6DCache {
                    active: false, h_in: Vec::new(), emo_b: Vec::new(), z1: Vec::new(),
                    a1: Vec::new(), raw: Vec::new(), gamma: Vec::new(),
                },
            );
        };
        let emo_b = self.expand_emotion(emo, batch);
        let mut z1 = linear_fwd(&emo_b, &self.fc1_w, batch, self.emotion_dim, self.hidden_dim);
        let mut a1 = vec![0.0f32; z1.len()];
        for b in 0..batch {
            for j in 0..self.hidden_dim {
                let idx = b * self.hidden_dim + j;
                z1[idx] += self.fc1_b[j];
                a1[idx] = silu(z1[idx]);
            }
        }
        let mut raw = linear_fwd(&a1, &self.fc2_w, batch, self.hidden_dim, 2 * self.d_model);
        for b in 0..batch {
            for j in 0..2 * self.d_model {
                raw[b * 2 * self.d_model + j] += self.fc2_b[j];
            }
        }
        let mut gamma = vec![0.0f32; batch * self.d_model];
        let mut out = vec![0.0f32; h.len()];
        for b in 0..batch {
            let r_off = b * 2 * self.d_model;
            for d in 0..self.d_model {
                let g = 1.0 + 0.5 * raw[r_off + d].tanh();
                let bt = 0.5 * raw[r_off + self.d_model + d].tanh();
                gamma[b * self.d_model + d] = g;
                for t in 0..seq_len {
                    let h_off = (b * seq_len + t) * self.d_model + d;
                    out[h_off] = h[h_off] * g + bt;
                }
            }
        }
        (out, FiLM6DCache { active: true, h_in: h.to_vec(), emo_b, z1, a1, raw, gamma })
    }

    pub fn backward(
        &self,
        dout: &[f32],
        cache: &FiLM6DCache,
        batch: usize,
        seq_len: usize,
        dh_in: &mut [f32],
        grads: &mut FiLM6DGrads,
    ) {
        if !cache.active {
            for i in 0..dout.len() { dh_in[i] += dout[i]; }
            return;
        }
        let mut draw = vec![0.0f32; batch * 2 * self.d_model];
        for b in 0..batch {
            let r_off = b * 2 * self.d_model;
            for d in 0..self.d_model {
                let g = cache.gamma[b * self.d_model + d];
                let tg = cache.raw[r_off + d].tanh();
                let tb = cache.raw[r_off + self.d_model + d].tanh();
                let mut d_g = 0.0f32;
                let mut d_b = 0.0f32;
                for t in 0..seq_len {
                    let h_off = (b * seq_len + t) * self.d_model + d;
                    let dy = dout[h_off];
                    dh_in[h_off] += dy * g;
                    d_g += dy * cache.h_in[h_off];
                    d_b += dy;
                }
                let drg = d_g * 0.5 * (1.0 - tg * tg);
                let drb = d_b * 0.5 * (1.0 - tb * tb);
                draw[r_off + d] = drg;
                draw[r_off + self.d_model + d] = drb;
                grads.dfc2_b[d] += drg;
                grads.dfc2_b[self.d_model + d] += drb;
            }
        }
        let mut da1 = vec![0.0f32; batch * self.hidden_dim];
        linear_bwd(&cache.a1, &self.fc2_w, &draw, &mut da1, &mut grads.dfc2_w, batch, self.hidden_dim, 2 * self.d_model);
        let mut dz1 = vec![0.0f32; batch * self.hidden_dim];
        for b in 0..batch {
            for j in 0..self.hidden_dim {
                let idx = b * self.hidden_dim + j;
                let g = da1[idx] * silu_deriv(cache.z1[idx]);
                dz1[idx] = g;
                grads.dfc1_b[j] += g;
            }
        }
        let mut dummy_demo = vec![0.0f32; batch * self.emotion_dim];
        linear_bwd(&cache.emo_b, &self.fc1_w, &dz1, &mut dummy_demo, &mut grads.dfc1_w, batch, self.emotion_dim, self.hidden_dim);
    }
}

// =========================================================================
// FastWeightPlasticProjection: Stabilized Oja Rule (Invariant #2)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastWeightPlasticProjection {
    pub d_model: usize,
    pub lr: f32,
    pub decay: f32,
    pub oja_alpha: f32,
    pub max_norm: f32,
    pub max_trace_tokens: usize,

    pub norm: RMSNorm,
    pub w_slow: Vec<f32>,
    /// Operational fast-weight buffer (NEVER in AdamW / trainable parameters!).
    pub w_fast: Vec<f32>,

    #[serde(skip)]
    trace_k: Vec<f32>,
    #[serde(skip)]
    trace_y: Vec<f32>,
    #[serde(skip)]
    trace_rows: usize,
}

pub struct FastWeightCache {
    pub x_in: Vec<f32>,
    pub k: Vec<f32>,
    pub inv_rms: Vec<f32>,
    pub use_fast_weights: bool,
}

pub struct FastWeightGrads {
    pub dnorm: Vec<f32>,
    pub dw_slow: Vec<f32>,
}

impl FastWeightGrads {
    pub fn zeros(fw: &FastWeightPlasticProjection) -> Self {
        Self {
            dnorm: vec![0.0; fw.norm.weight.len()],
            dw_slow: vec![0.0; fw.w_slow.len()],
        }
    }
    pub fn zero_out(&mut self) {
        self.dnorm.fill(0.0);
        self.dw_slow.fill(0.0);
    }
}

impl FastWeightPlasticProjection {
    #[allow(clippy::too_many_arguments)]
    pub fn new<R: Rng>(
        rng: &mut R,
        d_model: usize,
        norm_eps: f32,
        resid_std: f32,
        lr: f32,
        decay: f32,
        oja_alpha: f32,
        max_norm: f32,
        max_trace_tokens: usize,
    ) -> Self {
        Self {
            d_model,
            lr,
            decay,
            oja_alpha,
            max_norm,
            max_trace_tokens,
            norm: RMSNorm::new(d_model, norm_eps),
            w_slow: rand_normal(rng, d_model * d_model, resid_std),
            w_fast: vec![0.0; d_model * d_model],
            trace_k: Vec::new(),
            trace_y: Vec::new(),
            trace_rows: 0,
        }
    }

    pub fn forward_infer(
        &mut self,
        x: &[f32],
        rows: usize,
        use_fast_weights: bool,
        record_hebbian: bool,
    ) -> Vec<f32> {
        let (k, _) = self.norm.forward(x, rows);
        let mut y = linear_fwd(&k, &self.w_slow, rows, self.d_model, self.d_model);
        if use_fast_weights {
            linear_fwd_add(&k, &self.w_fast, &mut y, rows, self.d_model, self.d_model);
        }
        if record_hebbian && rows > 0 {
            let take = rows.min(self.max_trace_tokens);
            let skip = (rows - take) * self.d_model;
            self.trace_k.extend_from_slice(&k[skip..]);
            self.trace_y.extend_from_slice(&y[skip..]);
            self.trace_rows += take;
            if self.trace_rows > self.max_trace_tokens {
                let drop_rows = self.trace_rows - self.max_trace_tokens;
                let drop_elems = drop_rows * self.d_model;
                self.trace_k.drain(..drop_elems);
                self.trace_y.drain(..drop_elems);
                self.trace_rows = self.max_trace_tokens;
            }
        }
        for i in 0..y.len() {
            y[i] += x[i];
        }
        y
    }

    pub fn forward_train(&self, x: &[f32], rows: usize, use_fast_weights: bool) -> (Vec<f32>, FastWeightCache) {
        let (k, inv_rms) = self.norm.forward(x, rows);
        let mut y = linear_fwd(&k, &self.w_slow, rows, self.d_model, self.d_model);
        if use_fast_weights {
            linear_fwd_add(&k, &self.w_fast, &mut y, rows, self.d_model, self.d_model);
        }
        for i in 0..y.len() {
            y[i] += x[i];
        }
        (y, FastWeightCache { x_in: x.to_vec(), k, inv_rms, use_fast_weights })
    }

    pub fn backward(
        &self,
        dout: &[f32],
        cache: &FastWeightCache,
        rows: usize,
        dx: &mut [f32],
        grads: &mut FastWeightGrads,
    ) {
        for i in 0..dout.len() { dx[i] += dout[i]; }
        let mut dk = vec![0.0f32; rows * self.d_model];
        linear_bwd(&cache.k, &self.w_slow, dout, &mut dk, &mut grads.dw_slow, rows, self.d_model, self.d_model);
        if cache.use_fast_weights {
            sgemm(rows, self.d_model, self.d_model, false, false, dout, &self.w_fast, &mut dk, true);
        }
        rmsnorm_bwd(&cache.x_in, &self.norm.weight, &cache.inv_rms, &dk, dx, &mut grads.dnorm, rows, self.d_model);
    }

    pub fn clear_trace(&mut self) {
        self.trace_k.clear();
        self.trace_y.clear();
        self.trace_rows = 0;
    }

    pub fn w_fast_norm(&self) -> f32 {
        self.w_fast.iter().map(|&v| v * v).sum::<f32>().sqrt()
    }

    /// Stabilized Oja update: damping strictly multiplied by |r| (never signed r).
    pub fn apply_hebbian_update(&mut self, reward: f32, lr_override: Option<f32>) -> f32 {
        if self.trace_rows == 0 {
            return self.w_fast_norm();
        }
        let r = reward.clamp(-1.0, 1.0);
        let lr = lr_override.unwrap_or(self.lr);
        let n = self.trace_rows;
        let d = self.d_model;
        let inv_n = 1.0f32 / (n as f32);

        let mut k_hat = self.trace_k.clone();
        let mut v_hat = self.trace_y.clone();
        for row in 0..n {
            let off = row * d;
            let kn = k_hat[off..off + d].iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
            let vn = v_hat[off..off + d].iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
            for j in 0..d {
                k_hat[off + j] /= kn;
                v_hat[off + j] /= vn;
            }
        }

        let hebb = matmul_tn(&v_hat, &k_hat, d, n, d);
        let vv = matmul_tn(&v_hat, &v_hat, d, n, d);
        let oja_stab = matmul_nn(&vv, &self.w_fast, d, d, d);

        let r_abs = r.abs();
        let mut norm_sq = 0.0f64;
        for i in 0..self.w_fast.len() {
            let w_new = self.decay * self.w_fast[i]
                + lr * (r * (hebb[i] * inv_n) - self.oja_alpha * r_abs * (oja_stab[i] * inv_n));
            self.w_fast[i] = w_new;
            norm_sq += (w_new as f64) * (w_new as f64);
        }

        let norm = norm_sq.sqrt() as f32;
        if !norm.is_finite() {
            self.w_fast.fill(0.0);
        } else if norm > self.max_norm {
            let scale = self.max_norm / (norm + 1e-8);
            for v in &mut self.w_fast { *v *= scale; }
        }
        self.clear_trace();
        self.w_fast_norm()
    }

    pub fn reset_fast_weights(&mut self, keep_ratio: f32) {
        for v in &mut self.w_fast { *v *= keep_ratio; }
        self.clear_trace();
    }
}

// =========================================================================
// SparseExpertSlot: Zero-Reallocation In-Place Swap (Invariant #3)
// =========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertSlotState {
    pub norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub gate: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseExpertSlot {
    pub d_model: usize,
    pub d_expert: usize,
    pub norm: RMSNorm,
    pub ffn: SwiGLU,
    pub gate: Vec<f32>,
}

pub struct ExpertSlotCache {
    pub x_in: Vec<f32>,
    pub h_norm: Vec<f32>,
    pub inv_rms: Vec<f32>,
    pub ffn_cache: SwiGLUCache,
    pub ffn_out: Vec<f32>,
}

pub struct ExpertSlotGrads {
    pub dnorm: Vec<f32>,
    pub ffn: SwiGLUGrads,
    pub dgate: Vec<f32>,
}

impl ExpertSlotGrads {
    pub fn zeros(slot: &SparseExpertSlot) -> Self {
        Self {
            dnorm: vec![0.0; slot.norm.weight.len()],
            ffn: SwiGLUGrads::zeros(&slot.ffn),
            dgate: vec![0.0; 1],
        }
    }
    pub fn zero_out(&mut self) {
        self.dnorm.fill(0.0);
        self.ffn.zero_out();
        self.dgate.fill(0.0);
    }
}

impl SparseExpertSlot {
    pub fn new<R: Rng>(rng: &mut R, d_model: usize, d_expert: usize, norm_eps: f32, resid_std: f32) -> Self {
        Self {
            d_model,
            d_expert,
            norm: RMSNorm::new(d_model, norm_eps),
            ffn: SwiGLU::new(rng, d_model, d_expert, resid_std),
            gate: vec![0.1],
        }
    }

    pub fn forward_infer(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (h, _) = self.norm.forward(x, rows);
        let mut out = self.ffn.forward_infer(&h, rows);
        let g = self.gate[0].tanh();
        for i in 0..out.len() { out[i] = x[i] + g * out[i]; }
        out
    }

    pub fn forward_train(&self, x: &[f32], rows: usize) -> (Vec<f32>, ExpertSlotCache) {
        let (h_norm, inv_rms) = self.norm.forward(x, rows);
        let (ffn_out, ffn_cache) = self.ffn.forward_train(&h_norm, rows);
        let g = self.gate[0].tanh();
        let mut out = vec![0.0f32; x.len()];
        for i in 0..out.len() { out[i] = x[i] + g * ffn_out[i]; }
        (out, ExpertSlotCache { x_in: x.to_vec(), h_norm, inv_rms, ffn_cache, ffn_out })
    }

    pub fn backward(
        &self,
        dout: &[f32],
        cache: &ExpertSlotCache,
        rows: usize,
        dx: &mut [f32],
        grads: &mut ExpertSlotGrads,
    ) {
        let g = self.gate[0].tanh();
        let dg_deriv = 1.0 - g * g;
        let mut dffn_out = vec![0.0f32; dout.len()];
        let mut dgate_acc = 0.0f32;
        for i in 0..dout.len() {
            dx[i] += dout[i];
            dgate_acc += dout[i] * cache.ffn_out[i] * dg_deriv;
            dffn_out[i] = dout[i] * g;
        }
        grads.dgate[0] += dgate_acc;
        let mut dh_norm = vec![0.0f32; dout.len()];
        self.ffn.backward(&dffn_out, &cache.ffn_cache, rows, &mut dh_norm, &mut grads.ffn);
        rmsnorm_bwd(&cache.x_in, &self.norm.weight, &cache.inv_rms, &dh_norm, dx, &mut grads.dnorm, rows, self.d_model);
    }

    pub fn parameter_ptrs(&self) -> [usize; 5] {
        [
            self.norm.weight.as_ptr() as usize,
            self.ffn.w_gate.as_ptr() as usize,
            self.ffn.w_up.as_ptr() as usize,
            self.ffn.w_down.as_ptr() as usize,
            self.gate.as_ptr() as usize,
        ]
    }

    pub fn export_weights(&self) -> ExpertSlotState {
        ExpertSlotState {
            norm: self.norm.weight.clone(),
            w_gate: self.ffn.w_gate.clone(),
            w_up: self.ffn.w_up.clone(),
            w_down: self.ffn.w_down.clone(),
            gate: self.gate.clone(),
        }
    }

    pub fn swap_weights_inplace(&mut self, src: &ExpertSlotState) -> Result<(), String> {
        let before = self.parameter_ptrs();
        if src.norm.len() != self.norm.weight.len()
            || src.w_gate.len() != self.ffn.w_gate.len()
            || src.w_up.len() != self.ffn.w_up.len()
            || src.w_down.len() != self.ffn.w_down.len()
            || src.gate.len() != self.gate.len()
        {
            return Err("Expert slot tensor length mismatch during in-place swap".to_string());
        }
        self.norm.weight.copy_from_slice(&src.norm);
        self.ffn.w_gate.copy_from_slice(&src.w_gate);
        self.ffn.w_up.copy_from_slice(&src.w_up);
        self.ffn.w_down.copy_from_slice(&src.w_down);
        self.gate.copy_from_slice(&src.gate);
        let after = self.parameter_ptrs();
        if before != after {
            return Err(format!(
                "Hard Invariant #3 violated: data_ptr changed! before={before:?}, after={after:?}"
            ));
        }
        Ok(())
    }
}