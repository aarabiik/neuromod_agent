//! Composite SLEEP consolidation loss & exact gradient computation.

use crate::model::dual_weight_lm::{DualWeightLM, ModelGrads};
use crate::nn::{causal_cross_entropy_fwd_bwd, masked_mse_fwd_bwd};
use crate::training::ewc::EWCState;

#[derive(Debug, Clone)]
pub struct SleepBatchTensors {
    pub input_ids: Vec<usize>,
    pub batch: usize,
    pub seq_len: usize,
    pub attention_mask: Vec<bool>,
    pub emotion: Option<Vec<f32>>,
    pub sample_weights: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy)]
pub struct SleepLossBreakdown {
    pub total: f32,
    pub l_new: f32,
    pub l_distill: f32,
    pub l_anchor: f32,
    pub l_ewc: f32,
}

/// Exact composite SLEEP loss:
///   L_sleep = L_new(weighted CE on verified episodes)
///           + mu * MSE(h_slow, stop_grad(h_slow+fast))
///           + beta * CE(anchor_batch)
///           + lambda_ewc * 0.5 * sum(F_j * (W_j - W_prev)^2)
#[allow(clippy::too_many_arguments)]
pub fn compute_sleep_step_loss_and_grad(
    model: &DualWeightLM,
    new_batch: &SleepBatchTensors,
    anchor_batch: Option<&SleepBatchTensors>,
    ewc: Option<&EWCState>,
    mu: f32,
    beta: f32,
    lambda_ewc: f32,
    pad_token_id: usize,
    grads: &mut ModelGrads,
) -> SleepLossBreakdown {
    let vocab = model.config.vocab_size;
    let d_model = model.config.d_model;

    // 1) Teacher pass (W_slow + W_fast) under stop_grad
    let (_, h_teacher, _) = model.forward_train(
        &new_batch.input_ids, new_batch.batch, new_batch.seq_len,
        new_batch.emotion.as_deref(), None, None, Some(&new_batch.attention_mask), true,
    );

    // 2) Student pass (W_slow only)
    let (logits_slow, h_slow, tape_new) = model.forward_train(
        &new_batch.input_ids, new_batch.batch, new_batch.seq_len,
        new_batch.emotion.as_deref(), None, None, Some(&new_batch.attention_mask), false,
    );

    let (l_new, dlogits_new) = causal_cross_entropy_fwd_bwd(
        &logits_slow, &new_batch.input_ids, new_batch.batch, new_batch.seq_len,
        vocab, pad_token_id, new_batch.sample_weights.as_deref(),
    );

    let valid_tokens: Vec<bool> = new_batch.input_ids.iter().map(|&id| id != pad_token_id).collect();
    let mut dh_distill = vec![0.0f32; h_slow.len()];
    let l_distill = masked_mse_fwd_bwd(&h_slow, &h_teacher, &valid_tokens, d_model, mu, &mut dh_distill);

    model.backward(&dlogits_new, Some(&dh_distill), &tape_new, grads);

    // 3) Anchor retention loss
    let l_anchor = if let Some(anc) = anchor_batch {
        if anc.batch > 0 && anc.seq_len >= 2 {
            let (anc_logits, _, tape_anc) = model.forward_train(
                &anc.input_ids, anc.batch, anc.seq_len, None, None, None, Some(&anc.attention_mask), false,
            );
            let (la, mut dlogits_anc) = causal_cross_entropy_fwd_bwd(
                &anc_logits, &anc.input_ids, anc.batch, anc.seq_len, vocab, pad_token_id, None,
            );
            for v in &mut dlogits_anc { *v *= beta; }
            model.backward(&dlogits_anc, None, &tape_anc, grads);
            la
        } else { 0.0 }
    } else { 0.0 };

    // 4) EWC quadratic stability penalty + gradient
    let l_ewc = if let Some(ewc_state) = ewc {
        ewc_state.penalty_and_add_grad(model, lambda_ewc, grads)
    } else { 0.0 };

    let total = l_new + mu * l_distill + beta * l_anchor + lambda_ewc * l_ewc;
    SleepLossBreakdown { total, l_new, l_distill, l_anchor, l_ewc }
}