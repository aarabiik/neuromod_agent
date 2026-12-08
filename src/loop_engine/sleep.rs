//! Phase 2 SLEEP: Atomic Dual-Checkpoint, W_fast->W_slow consolidation, EWC, Rust sleep pruning.

use crate::memory::affective_memory::{AffectiveMemory, Episode};
use crate::memory::brain_bridge::BrainBridge;
use crate::memory::endocrine::EndocrineCore;
use crate::model::dual_weight_lm::{DualWeightLM, ModelGrads};
use crate::model::sleep_loss::{compute_sleep_step_loss_and_grad, SleepBatchTensors};
use crate::model::tokenizer_fsm::AgentTokenizer;
use crate::nn::{clip_grad_norm, AdamWOptimizer};
use crate::training::dual_checkpoint::DualCheckpointManager;
use crate::training::ewc::EWCState;
use crate::training::ontogenesis::collate_texts;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
pub struct SleepConfig {
    pub batch_size: usize,
    pub anchor_ratio: f32,
    pub k_steps: usize,
    pub grad_accum_steps: usize,
    pub max_seq_len: usize,
    pub base_lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub mu_distill: f32,
    pub beta_anchor: f32,
    pub lambda_ewc: f32,
    pub rust_decay: f32,
    pub rust_prune_threshold: f32,
}

impl Default for SleepConfig {
    fn default() -> Self {
        Self {
            batch_size: 4, anchor_ratio: 0.30, k_steps: 10, grad_accum_steps: 1,
            max_seq_len: 192, base_lr: 5e-4, min_lr: 1e-5, weight_decay: 0.01,
            grad_clip_norm: 1.0, mu_distill: 0.5, beta_anchor: 0.5, lambda_ewc: 1.0,
            rust_decay: 0.9, rust_prune_threshold: 0.05,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SleepReport {
    pub checkpoint_id: String,
    pub batch_episode_ids: Vec<u64>,
    pub anchor_ids: Vec<u64>,
    pub steps_executed: usize,
    pub mean_loss: f32,
    pub last_l_new: f32,
    pub last_l_distill: f32,
    pub last_l_anchor: f32,
    pub last_l_ewc: f32,
    pub rust_kept: usize,
    pub rust_pruned: usize,
    pub skipped_grad: bool,
    pub sleep_lr_used: f32,
}

pub fn episodes_to_sleep_batch(
    episodes: &[Episode], tokenizer: &AgentTokenizer, max_seq_len: usize, weights: Option<&[f32]>,
) -> SleepBatchTensors {
    let texts: Vec<String> = episodes.iter().map(|e| e.full_training_text()).collect();
    let (input_ids, batch, seq_len) = collate_texts(&texts, tokenizer, max_seq_len);
    let attention_mask: Vec<bool> = input_ids.iter().map(|&x| x != tokenizer.pad_id).collect();
    let mut emo = Vec::with_capacity(batch * 6);
    for ep in episodes { emo.extend_from_slice(&ep.emotion); }
    SleepBatchTensors {
        input_ids, batch, seq_len, attention_mask,
        emotion: Some(emo), sample_weights: weights.map(|w| w.to_vec()),
    }
}

pub struct SleepConsolidator;

impl SleepConsolidator {
    #[allow(clippy::too_many_arguments)]
    pub fn consolidate(
        cfg: &SleepConfig, sleep_lr: f32, seed: u64,
        model: &mut DualWeightLM, tokenizer: &AgentTokenizer, endocrine: &mut EndocrineCore,
        memory: &mut AffectiveMemory, brain: &Arc<Mutex<BrainBridge>>,
        ewc: &EWCState, checkpoints: &mut DualCheckpointManager,
    ) -> Result<SleepReport, String> {
        model.clear_hebbian_traces();

        let ckpt = {
            let b = brain.lock().map_err(|_| "Brain lock poisoned")?;
            let mut meta = BTreeMap::new();
            meta.insert("phase".into(), "pre_sleep".into());
            meta.insert("sleep_lr".into(), format!("{sleep_lr:.6}"));
            checkpoints.save(model, endocrine, &b, ewc, None, meta)?
        };

        let sample_count = (cfg.batch_size * 2).max(4);
        let batch = memory.sample_sleep_batch(sample_count, cfg.anchor_ratio, seed);
        let new_ids: Vec<u64> = batch.new_episodes.iter().map(|e| e.id).collect();
        let anchor_ids: Vec<u64> = batch.anchors.iter().map(|e| e.id).collect();

        if batch.new_episodes.is_empty() {
            let (rust_kept, rust_pruned) = {
                let mut b = brain.lock().map_err(|_| "Brain lock poisoned")?;
                b.sleep_consolidate(cfg.rust_decay, cfg.rust_prune_threshold)
            };
            memory.apply_decay(None);
            endocrine.reset_fatigue(0.0);
            return Ok(SleepReport {
                checkpoint_id: ckpt.checkpoint_id, batch_episode_ids: Vec::new(), anchor_ids,
                steps_executed: 0, mean_loss: 0.0, last_l_new: 0.0, last_l_distill: 0.0,
                last_l_anchor: 0.0, last_l_ewc: 0.0, rust_kept, rust_pruned,
                skipped_grad: true, sleep_lr_used: sleep_lr,
            });
        }

        let param_lens = model.param_lens();
        let decay_flags = model.apply_decay_flags();
        let mut opt = AdamWOptimizer::new(&param_lens, sleep_lr, cfg.weight_decay);
        let mut grads = ModelGrads::zeros(model);
        let accum = cfg.grad_accum_steps.max(1);
        let inv_accum = 1.0f32 / (accum as f32);

        let mut losses = Vec::with_capacity(cfg.k_steps);
        let (mut last_l_new, mut last_l_distill, mut last_l_anchor, mut last_l_ewc) = (0.0, 0.0, 0.0, 0.0);

        grads.zero_out();
        for step in 0..cfg.k_steps {
            let n_new = batch.new_episodes.len();
            let b_new = cfg.batch_size.min(n_new);
            let start_i = (step * b_new) % n_new;
            let sub_new: Vec<Episode> = (0..b_new).map(|j| batch.new_episodes[(start_i + j) % n_new].clone()).collect();
            let sub_w: Vec<f32> = (0..b_new).map(|j| batch.new_weights[(start_i + j) % n_new]).collect();
            let new_t = episodes_to_sleep_batch(&sub_new, tokenizer, cfg.max_seq_len, Some(&sub_w));

            let anc_t = if !batch.anchors.is_empty() {
                let n_anc = batch.anchors.len();
                let b_anc = (cfg.batch_size / 2).max(1).min(n_anc);
                let a_start = (step * b_anc) % n_anc;
                let sub_anc: Vec<Episode> = (0..b_anc).map(|j| batch.anchors[(a_start + j) % n_anc].clone()).collect();
                Some(episodes_to_sleep_batch(&sub_anc, tokenizer, cfg.max_seq_len, None))
            } else { None };

            let mut step_grads = ModelGrads::zeros(model);
            let brk = compute_sleep_step_loss_and_grad(
                model, &new_t, anc_t.as_ref(), Some(ewc),
                cfg.mu_distill, cfg.beta_anchor, cfg.lambda_ewc, tokenizer.pad_id, &mut step_grads,
            );
            if !brk.total.is_finite() {
                return Err(format!("Non-finite SLEEP loss at step {step}"));
            }
            {
                let mut acc_mut = grads.grad_slices_mut();
                let sg_ref = step_grads.grad_slices();
                for (a, s) in acc_mut.iter_mut().zip(sg_ref.iter()) {
                    for i in 0..a.len() { a[i] += s[i] * inv_accum; }
                }
            }
            if ((step + 1) % accum == 0) || (step + 1 == cfg.k_steps) {
                { let mut g_mut = grads.grad_slices_mut(); clip_grad_norm(&mut g_mut, cfg.grad_clip_norm); }
                { let mut p_mut = model.param_slices_mut(); let g_ref = grads.grad_slices(); opt.step_params(&mut p_mut, &g_ref, &decay_flags); }
                grads.zero_out();
            }
            losses.push(brk.total);
            last_l_new = brk.l_new; last_l_distill = brk.l_distill;
            last_l_anchor = brk.l_anchor; last_l_ewc = brk.l_ewc;
        }

        let (rust_kept, rust_pruned) = {
            let mut b = brain.lock().map_err(|_| "Brain lock poisoned")?;
            b.sleep_consolidate(cfg.rust_decay, cfg.rust_prune_threshold)
        };

        let mean_loss = losses.iter().sum::<f32>() / (losses.len().max(1) as f32);
        Ok(SleepReport {
            checkpoint_id: ckpt.checkpoint_id, batch_episode_ids: new_ids, anchor_ids,
            steps_executed: losses.len(), mean_loss, last_l_new, last_l_distill,
            last_l_anchor, last_l_ewc, rust_kept, rust_pruned, skipped_grad: false, sleep_lr_used: sleep_lr,
        })
    }
}