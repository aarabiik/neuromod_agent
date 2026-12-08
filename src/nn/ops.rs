//! Vectorized forward + exact reverse-mode backward primitives, losses, grad clip, and AdamW.

use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct RopeCache {
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub theta: f32,
    pub cos: Vec<f32>, // [max_seq_len * head_dim]
    pub sin: Vec<f32>, // [max_seq_len * head_dim]
}

impl RopeCache {
    pub fn new(max_seq_len: usize, head_dim: usize, theta: f32) -> Self {
        assert!(head_dim % 2 == 0, "head_dim must be even for RoPE");
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let mut cos = vec![0.0f32; max_seq_len * head_dim];
        let mut sin = vec![0.0f32; max_seq_len * head_dim];
        for t in 0..max_seq_len {
            let base = t * head_dim;
            for i in 0..half {
                let angle = (t as f32) * inv_freq[i];
                let c = angle.cos();
                let s = angle.sin();
                cos[base + i] = c;
                cos[base + half + i] = c;
                sin[base + i] = s;
                sin[base + half + i] = s;
            }
        }
        Self {
            head_dim,
            max_seq_len,
            theta,
            cos,
            sin,
        }
    }

    pub fn ensure_len(&mut self, needed: usize) {
        if needed > self.max_seq_len {
            *self = Self::new(needed.next_power_of_two(), self.head_dim, self.theta);
        }
    }
}

/// Apply RoPE in-place to tensor shaped `[batch, seq_len, n_heads, head_dim]`.
pub fn rope_apply_inplace(
    x: &mut [f32],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    cache: &RopeCache,
) {
    let half = head_dim / 2;
    let stride_t = n_heads * head_dim;
    let stride_b = seq_len * stride_t;
    for b in 0..batch {
        for t in 0..seq_len {
            let pos = (pos_offset + t).min(cache.max_seq_len - 1);
            let c_row = &cache.cos[pos * head_dim..(pos + 1) * head_dim];
            let s_row = &cache.sin[pos * head_dim..(pos + 1) * head_dim];
            for h in 0..n_heads {
                let off = b * stride_b + t * stride_t + h * head_dim;
                for i in 0..half {
                    let x1 = x[off + i];
                    let x2 = x[off + half + i];
                    let c = c_row[i];
                    let s = s_row[i];
                    x[off + i] = x1 * c - x2 * s;
                    x[off + half + i] = x2 * c + x1 * s;
                }
            }
        }
    }
}

/// Exact RoPE inverse rotation for backward pass (transpose of 2D rotation matrix).
pub fn rope_bwd_inplace(
    dx: &mut [f32],
    batch: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    cache: &RopeCache,
) {
    let half = head_dim / 2;
    let stride_t = n_heads * head_dim;
    let stride_b = seq_len * stride_t;
    for b in 0..batch {
        for t in 0..seq_len {
            let pos = (pos_offset + t).min(cache.max_seq_len - 1);
            let c_row = &cache.cos[pos * head_dim..(pos + 1) * head_dim];
            let s_row = &cache.sin[pos * head_dim..(pos + 1) * head_dim];
            for h in 0..n_heads {
                let off = b * stride_b + t * stride_t + h * head_dim;
                for i in 0..half {
                    let g1 = dx[off + i];
                    let g2 = dx[off + half + i];
                    let c = c_row[i];
                    let s = s_row[i];
                    dx[off + i] = g1 * c + g2 * s;
                    dx[off + half + i] = -g1 * s + g2 * c;
                }
            }
        }
    }
}

/// RMSNorm forward: returns `(out [rows * dim], inv_rms [rows])`.
pub fn rmsnorm_fwd(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; rows * dim];
    let mut inv_rms = vec![0.0f32; rows];
    let inv_d = 1.0f32 / (dim as f32);

    let op = |((x_row, o_row), ir): ((&[f32], &mut [f32]), &mut f32)| {
        let mut ss = 0.0f32;
        for &v in x_row {
            ss += v * v;
        }
        let r = (ss * inv_d + eps).sqrt().recip();
        *ir = r;
        for j in 0..dim {
            o_row[j] = x_row[j] * r * weight[j];
        }
    };

    if rows >= 32 {
        x.par_chunks(dim)
            .zip(out.par_chunks_mut(dim))
            .zip(inv_rms.par_iter_mut())
            .for_each(op);
    } else {
        x.chunks(dim)
            .zip(out.chunks_mut(dim))
            .zip(inv_rms.iter_mut())
            .for_each(op);
    }
    (out, inv_rms)
}

/// Exact RMSNorm backward accumulating into `dx` and `dweight`.
pub fn rmsnorm_bwd(
    x: &[f32],
    weight: &[f32],
    inv_rms: &[f32],
    dout: &[f32],
    dx: &mut [f32],
    dweight: &mut [f32],
    rows: usize,
    dim: usize,
) {
    let inv_d = 1.0f32 / (dim as f32);
    for r in 0..rows {
        let off = r * dim;
        let ir = inv_rms[r];
        let ir3 = ir * ir * ir;
        let mut dot_gw_x = 0.0f32;
        for j in 0..dim {
            let g = dout[off + j];
            let xv = x[off + j];
            dweight[j] += g * xv * ir;
            dot_gw_x += g * weight[j] * xv;
        }
        let coeff = dot_gw_x * inv_d * ir3;
        for j in 0..dim {
            dx[off + j] += dout[off + j] * weight[j] * ir - x[off + j] * coeff;
        }
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_deriv(x: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-x).exp());
    sig * (1.0 + x * (1.0 - sig))
}

/// Shift-1 Causal Cross-Entropy forward + backward with per-sample normalized weighting.
/// Returns `(scalar_loss, dlogits [batch * seq_len * vocab])`.
pub fn causal_cross_entropy_fwd_bwd(
    logits: &[f32],
    input_ids: &[usize],
    batch: usize,
    seq_len: usize,
    vocab: usize,
    pad_id: usize,
    sample_weights: Option<&[f32]>,
) -> (f32, Vec<f32>) {
    let mut dlogits = vec![0.0f32; batch * seq_len * vocab];
    if batch == 0 || seq_len < 2 {
        return (0.0, dlogits);
    }

    let mut norm_w = vec![1.0f32; batch];
    if let Some(w) = sample_weights {
        if w.len() == batch {
            let mut mean = 0.0f32;
            for i in 0..batch {
                norm_w[i] = w[i].max(1e-4);
                mean += norm_w[i];
            }
            mean = (mean / (batch as f32)).max(1e-6);
            for v in &mut norm_w {
                *v /= mean;
            }
        }
    }

    let inv_b = 1.0f32 / (batch as f32);
    let t_m1 = seq_len - 1;

    // Parallel per-sample loss + exact softmax-minus-one gradient
    let sample_losses: Vec<f32> = dlogits
        .par_chunks_mut(seq_len * vocab)
        .enumerate()
        .map(|(b, dl_b)| {
            let ids_b = &input_ids[b * seq_len..(b + 1) * seq_len];
            let valid_count = (0..t_m1).filter(|&t| ids_b[t + 1] != pad_id).count();
            if valid_count == 0 {
                return 0.0f32;
            }
            let scale = norm_w[b] * inv_b / (valid_count as f32);
            let mut loss_b = 0.0f32;

            for t in 0..t_m1 {
                let target = ids_b[t + 1];
                if target == pad_id || target >= vocab {
                    continue;
                }
                let l_off = (b * seq_len + t) * vocab;
                let row = &logits[l_off..l_off + vocab];
                let drow = &mut dl_b[t * vocab..(t + 1) * vocab];

                let mut max_v = f32::NEG_INFINITY;
                for &v in row {
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut sum_exp = 0.0f32;
                for v in 0..vocab {
                    let e = (row[v] - max_v).exp();
                    drow[v] = e;
                    sum_exp += e;
                }
                let inv_sum = sum_exp.max(1e-30).recip();
                let log_z = max_v + sum_exp.max(1e-30).ln();
                loss_b += log_z - row[target];

                for v in 0..vocab {
                    let p = drow[v] * inv_sum;
                    drow[v] = if v == target { (p - 1.0) * scale } else { p * scale };
                }
            }
            (loss_b / (valid_count as f32)) * norm_w[b]
        })
        .collect();

    let total_loss = sample_losses.iter().sum::<f32>() * inv_b;
    (total_loss, dlogits)
}

/// Masked MSE loss (and gradient scaled by `weight`) over non-padded token positions.
pub fn masked_mse_fwd_bwd(
    pred: &[f32],
    target: &[f32],
    valid_tokens: &[bool],
    dim: usize,
    weight: f32,
    dpred: &mut [f32],
) -> f32 {
    let n_valid_toks = valid_tokens.iter().filter(|&&v| v).count();
    if n_valid_toks == 0 {
        return 0.0;
    }
    let count = (n_valid_toks * dim) as f32;
    let inv_count = 1.0 / count;
    let grad_scale = 2.0 * inv_count * weight;
    let mut sum_sq = 0.0f32;
    for (tok_idx, &is_valid) in valid_tokens.iter().enumerate() {
        if !is_valid {
            continue;
        }
        let off = tok_idx * dim;
        for j in 0..dim {
            let diff = pred[off + j] - target[off + j];
            sum_sq += diff * diff;
            dpred[off + j] += diff * grad_scale;
        }
    }
    sum_sq * inv_count
}

pub fn global_l2_norm(slices: &[&[f32]]) -> f32 {
    let sq: f64 = slices
        .par_iter()
        .map(|s| s.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>())
        .sum();
    (sq.sqrt()) as f32
}

pub fn clip_grad_norm(slices: &mut [&mut [f32]], max_norm: f32) -> f32 {
    let sq: f64 = slices
        .par_iter()
        .map(|s| s.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>())
        .sum();
    let norm = sq.sqrt() as f32;
    if norm > max_norm && norm.is_finite() {
        let scale = max_norm / (norm + 1e-8);
        slices.par_iter_mut().for_each(|s| {
            for v in s.iter_mut() {
                *v *= scale;
            }
        });
    } else if !norm.is_finite() {
        slices.par_iter_mut().for_each(|s| s.fill(0.0));
    }
    norm
}

/// Decoupled AdamW optimizer strictly over trainable W_slow parameters (never W_fast).
#[derive(Debug, Clone)]
pub struct AdamWOptimizer {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step: u64,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamWOptimizer {
    pub fn new(param_lens: &[usize], lr: f32, weight_decay: f32) -> Self {
        let m = param_lens.iter().map(|&l| vec![0.0f32; l]).collect();
        let v = param_lens.iter().map(|&l| vec![0.0f32; l]).collect();
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            step: 0,
            m,
            v,
        }
    }

    pub fn step_params(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]], apply_decay: &[bool]) {
        self.step += 1;
        let t = self.step as f32;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        let lr = self.lr;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;
        let wd = self.weight_decay;

        params
            .par_iter_mut()
            .zip(grads.par_iter())
            .zip(self.m.par_iter_mut())
            .zip(self.v.par_iter_mut())
            .zip(apply_decay.par_iter())
            .for_each(|((((p, g), m), v), &do_decay)| {
                let decay_factor = if do_decay { 1.0 - lr * wd } else { 1.0 };
                for i in 0..p.len() {
                    let gi = g[i];
                    if !gi.is_finite() {
                        continue;
                    }
                    let mi = b1 * m[i] + (1.0 - b1) * gi;
                    let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
                    m[i] = mi;
                    v[i] = vi;
                    let m_hat = mi / bc1;
                    let v_hat = vi / bc2;
                    p[i] = p[i] * decay_factor - lr * m_hat / (v_hat.sqrt() + eps);
                }
            });
    }
}