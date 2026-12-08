//! Diagonal Fisher Information Matrix (EWC) protecting W_slow against catastrophic forgetting.

use crate::model::dual_weight_lm::{DualWeightLM, ModelGrads};
use crate::nn::causal_cross_entropy_fwd_bwd;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EWCState {
    pub ema_decay: f32,
    pub max_fisher_value: f32,
    pub fisher: Vec<Vec<f32>>,
    pub prev_params: Vec<Vec<f32>>,
    pub updates_count: u64,
}

impl Default for EWCState {
    fn default() -> Self {
        Self::new(0.8, 1e4)
    }
}

impl EWCState {
    pub fn new(ema_decay: f32, max_fisher_value: f32) -> Self {
        Self {
            ema_decay,
            max_fisher_value,
            fisher: Vec::new(),
            prev_params: Vec::new(),
            updates_count: 0,
        }
    }

    pub fn is_initialized(&self) -> bool {
        !self.fisher.is_empty() && self.fisher.len() == self.prev_params.len()
    }

    /// Estimate empirical diagonal Fisher via EMA of squared gradients on anchor/verified batches.
    pub fn update_from_batches(
        &mut self,
        model: &DualWeightLM,
        batches: &[(Vec<usize>, usize, usize)], // (input_ids, batch, seq_len)
        pad_token_id: usize,
    ) -> usize {
        let lens = model.param_lens();
        let mut accum: Vec<Vec<f32>> = lens.iter().map(|&l| vec![0.0f32; l]).collect();
        let mut grads = ModelGrads::zeros(model);
        let mut n_batches = 0usize;

        for (ids, b, t) in batches {
            if *b == 0 || *t < 2 || ids.len() != (*b * *t) {
                continue;
            }
            let attn: Vec<bool> = ids.iter().map(|&x| x != pad_token_id).collect();
            grads.zero_out();
            let (logits, _, tape) = model.forward_train(ids, *b, *t, None, None, None, Some(&attn), false);
            let (loss, dlogits) = causal_cross_entropy_fwd_bwd(
                &logits, ids, *b, *t, model.config.vocab_size, pad_token_id, None,
            );
            if !loss.is_finite() {
                continue;
            }
            model.backward(&dlogits, None, &tape, &mut grads);

            let g_slices = grads.grad_slices();
            let max_f = self.max_fisher_value;
            accum.par_iter_mut().zip(g_slices.par_iter()).for_each(|(acc, gs)| {
                for i in 0..acc.len() {
                    let g2 = (gs[i] * gs[i]).min(max_f);
                    if g2.is_finite() {
                        acc[i] += g2;
                    }
                }
            });
            n_batches += 1;
        }

        if n_batches == 0 {
            return 0;
        }
        let inv_n = 1.0f32 / (n_batches as f32);
        let decay = self.ema_decay;
        let params = model.param_slices();

        if self.updates_count > 0 && self.fisher.len() == accum.len() {
            for (f_old, acc) in self.fisher.iter_mut().zip(accum.iter()) {
                for i in 0..f_old.len() {
                    f_old[i] = decay * f_old[i] + (1.0 - decay) * (acc[i] * inv_n);
                }
            }
        } else {
            self.fisher = accum
                .into_iter()
                .map(|mut a| {
                    for v in &mut a {
                        *v *= inv_n;
                    }
                    a
                })
                .collect();
        }
        self.prev_params = params.iter().map(|s| s.to_vec()).collect();
        self.updates_count += 1;
        n_batches
    }

    /// Compute exact EWC penalty `0.5 * sum(F_j * (W_j - W_prev)^2)` and add `lambda * F_j * (W_j - W_prev)` to `grads`.
    pub fn penalty_and_add_grad(&self, model: &DualWeightLM, lambda_ewc: f32, grads: &mut ModelGrads) -> f32 {
        if !self.is_initialized() || lambda_ewc == 0.0 {
            return 0.0;
        }
        let params = model.param_slices();
        let mut g_slices = grads.grad_slices_mut();
        if params.len() != self.fisher.len() || g_slices.len() != self.fisher.len() {
            return 0.0;
        }

        let sum_sq: f64 = params
            .par_iter()
            .zip(self.fisher.par_iter())
            .zip(self.prev_params.par_iter())
            .zip(g_slices.par_iter_mut())
            .map(|(((p, f), prev), g)| {
                let mut acc = 0.0f64;
                for i in 0..p.len() {
                    let diff = p[i] - prev[i];
                    let fi = f[i];
                    acc += (fi as f64) * (diff as f64) * (diff as f64);
                    g[i] += lambda_ewc * fi * diff;
                }
                acc
            })
            .sum();

        (0.5 * sum_sq) as f32
    }
}