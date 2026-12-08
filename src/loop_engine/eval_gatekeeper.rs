//! Phase 3 EVAL Gatekeeper: hidden benchmarks outside sandbox, S_total scoring, atomic COMMIT/ROLLBACK + Poison Marking.

use crate::loop_engine::appraisal::AppraisalEngine;
use crate::loop_engine::sleep::{episodes_to_sleep_batch, SleepReport};
use crate::memory::affective_memory::AffectiveMemory;
use crate::memory::brain_bridge::BrainBridge;
use crate::memory::endocrine::EndocrineCore;
use crate::model::dual_weight_lm::{DualWeightLM, GenerateOptions};
use crate::model::tokenizer_fsm::{
    extract_tool_call_json, AgentTokenizer, ToolCallFSMProcessor, TOOL_CALL_TOKEN,
};
use crate::nn::causal_cross_entropy_fwd_bwd;
use crate::sandbox::registry::ToolRegistry;
use crate::training::dual_checkpoint::DualCheckpointManager;
use crate::training::ewc::EWCState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMetrics {
    pub s_total: f32,
    pub s_regression: f32,
    pub s_exec: f32,
    pub s_kb_frontier: f32,
    pub mean_nll: f32,
    pub fsm_valid_rate: f32,
    pub exec_pass_count: usize,
    pub exec_total_count: usize,
    pub kb_recall_rate: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatekeeperDecision {
    pub committed: bool,
    pub reason: String,
    pub metrics_new: EvalMetrics,
    pub s_total_old: f32,
    pub poisoned_ids: Vec<u64>,
    pub new_sleep_lr: f32,
}

pub struct EvalGatekeeper {
    pub benchmarks_dir: PathBuf,
    pub s_regression_min: f32,
    pub tolerance: f32,
    pub base_sleep_lr: f32,
    pub min_sleep_lr: f32,
    regression_json: Value,
    code_json: Value,
}

impl EvalGatekeeper {
    pub fn new(
        benchmarks_dir: impl AsRef<Path>, s_regression_min: f32, tolerance: f32,
        base_sleep_lr: f32, min_sleep_lr: f32,
    ) -> Result<Self, String> {
        let dir = benchmarks_dir.as_ref().to_path_buf();
        let reg_s = fs::read_to_string(dir.join("regression.json"))
            .map_err(|e| format!("Missing regression.json in {}: {e}", dir.display()))?;
        let code_s = fs::read_to_string(dir.join("code_tasks.json"))
            .map_err(|e| format!("Missing code_tasks.json in {}: {e}", dir.display()))?;
        Ok(Self {
            benchmarks_dir: dir, s_regression_min, tolerance, base_sleep_lr, min_sleep_lr,
            regression_json: serde_json::from_str(&reg_s).map_err(|e| e.to_string())?,
            code_json: serde_json::from_str(&code_s).map_err(|e| e.to_string())?,
        })
    }

    fn eval_regression(&self, model: &mut DualWeightLM, tokenizer: &AgentTokenizer, registry: &ToolRegistry) -> (f32, f32, f32) {
        let mut nlls = Vec::new();
        if let Some(probes) = self.regression_json.get("language_probes").and_then(|v| v.as_array()) {
            for p in probes {
                if let Some(text) = p.as_str() {
                    let mut ids = tokenizer.encode(text);
                    ids.truncate(model.config.max_seq_len);
                    if ids.len() < 2 { continue; }
                    let (logits, _) = model.forward_infer(&ids, 1, ids.len(), None, None, None, None, None, false, false);
                    let (loss, _) = causal_cross_entropy_fwd_bwd(&logits, &ids, 1, ids.len(), model.config.vocab_size, tokenizer.pad_id, None);
                    if loss.is_finite() { nlls.push(loss); }
                }
            }
        }
        let mean_nll = if nlls.is_empty() { 10.0 } else { nlls.iter().sum::<f32>() / (nlls.len() as f32) };
        let lang_score = (-(mean_nll - 1.0).max(0.0) / 12.0).exp();

        let schemas = registry.fsm_schemas();
        let mut valid_calls = 0usize;
        let mut total_prompts = 0usize;
        if let Some(prompts) = self.regression_json.get("tool_format_prompts").and_then(|v| v.as_array()) {
            for item in prompts {
                let Some(prompt) = item.get("prompt").and_then(|v| v.as_str()) else { continue };
                total_prompts += 1;
                let mut pids = tokenizer.encode(prompt);
                let keep = model.config.max_seq_len.saturating_sub(48).max(8);
                if pids.len() > keep { pids = pids[pids.len() - keep..].to_vec(); }
                let budget = 48usize;
                let fsm = ToolCallFSMProcessor::new(tokenizer, schemas.clone(), 16, true, Some(budget));
                let opts = GenerateOptions {
                    max_new_tokens: budget, temperature: 0.0, greedy: true,
                    eos_token_id: Some(tokenizer.tool_end_id), use_fast_weights: false, record_hebbian: false,
                    ..Default::default()
                };
                let gen = model.generate(&pids, &opts, None, None, None, Some(|g: &[usize], l: &mut [f32]| fsm.mask_logits(g, l)));
                let new_ids = &gen[pids.len().min(gen.len())..];
                let decoded = format!("{TOOL_CALL_TOKEN}{}", tokenizer.decode(new_ids, false));
                if let Some(parsed) = extract_tool_call_json(&decoded) {
                    if registry.validate_call(&parsed).is_ok() { valid_calls += 1; }
                }
            }
        }
        let fsm_rate = if total_prompts == 0 { 1.0 } else { (valid_calls as f32) / (total_prompts as f32) };
        ((0.50 * lang_score + 0.50 * fsm_rate).clamp(0.0, 1.0), mean_nll, fsm_rate)
    }

    fn eval_code_exec(&self, registry: &ToolRegistry) -> (f32, usize, usize) {
        let Some(tasks) = self.code_json.get("tasks").and_then(|v| v.as_array()) else { return (1.0, 0, 0); };
        if tasks.is_empty() { return (1.0, 0, 0); }
        let mut passed = 0usize;
        for t in tasks {
            let sol = t.get("reference_solution").and_then(|v| v.as_str()).unwrap_or("");
            let tests = t.get("test_code").and_then(|v| v.as_str()).unwrap_or("");
            let code = format!("{sol}\n{tests}\n");
            let res = registry.dispatch(&json!({"tool": "CodeExec", "args": {"code": code}}));
            if res.ok && res.metadata.exit_code == Some(0) { passed += 1; }
        }
        ((passed as f32) / (tasks.len() as f32), passed, tasks.len())
    }

    fn eval_kb_frontier(&self, brain: &Arc<Mutex<BrainBridge>>, recent_facts: &[(String, String)]) -> f32 {
        let defaults = [
            ("гравитация масса".to_string(), "гравитация".to_string()),
            ("фотосинтез свет".to_string(), "фотосинтез".to_string()),
            ("алгоритм правила".to_string(), "алгоритм".to_string()),
        ];
        let queries: &[(String, String)] = if recent_facts.is_empty() { &defaults } else { recent_facts };
        let Ok(b) = brain.lock() else { return 0.0 };
        let mut recalled = 0usize;
        for (q, kw) in queries {
            let hits = b.query(q, 3);
            let kw_lc = kw.to_lowercase();
            if hits.iter().any(|h| h.text.to_lowercase().contains(&kw_lc)) { recalled += 1; }
        }
        (recalled as f32) / (queries.len().max(1) as f32)
    }

    pub fn evaluate(
        &self, model: &mut DualWeightLM, tokenizer: &AgentTokenizer,
        brain: &Arc<Mutex<BrainBridge>>, registry: &ToolRegistry,
        recent_facts: &[(String, String)], eval_override: Option<&dyn Fn() -> EvalMetrics>,
    ) -> EvalMetrics {
        if let Some(ov) = eval_override { return ov(); }
        let (s_reg, mean_nll, fsm_rate) = self.eval_regression(model, tokenizer, registry);
        let (s_exec, exec_pass, exec_total) = self.eval_code_exec(registry);
        let s_kb = self.eval_kb_frontier(brain, recent_facts);
        let s_total = 0.40 * s_reg + 0.35 * s_exec + 0.25 * s_kb;
        EvalMetrics {
            s_total, s_regression: s_reg, s_exec, s_kb_frontier: s_kb,
            mean_nll, fsm_valid_rate: fsm_rate, exec_pass_count: exec_pass,
            exec_total_count: exec_total, kb_recall_rate: s_kb,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_gate(
        &self, sleep_report: &SleepReport, s_total_old: f32, current_sleep_lr: f32,
        recent_facts: &[(String, String)], eval_override: Option<&dyn Fn() -> EvalMetrics>,
        model: &mut DualWeightLM, tokenizer: &AgentTokenizer, endocrine: &mut EndocrineCore,
        memory: &mut AffectiveMemory, brain: &Arc<Mutex<BrainBridge>>, registry: &ToolRegistry,
        ewc: &mut EWCState, checkpoints: &DualCheckpointManager, appraisal: &AppraisalEngine,
    ) -> Result<GatekeeperDecision, String> {
        let metrics_new = self.evaluate(model, tokenizer, brain, registry, recent_facts, eval_override);
        let commit = metrics_new.s_total >= (s_total_old - self.tolerance)
            && metrics_new.s_regression >= self.s_regression_min;

        if commit {
            let mut ewc_eps = Vec::new();
            for &eid in sleep_report.anchor_ids.iter().chain(sleep_report.batch_episode_ids.iter()) {
                if let Some(ep) = memory.get_episode(eid) { ewc_eps.push(ep.clone()); }
                if ewc_eps.len() >= 4 { break; }
            }
            if !ewc_eps.is_empty() {
                let b = episodes_to_sleep_batch(&ewc_eps, tokenizer, 160, None);
                ewc.update_from_batches(model, &[(b.input_ids, b.batch, b.seq_len)], tokenizer.pad_id);
            }
            model.reset_fast_weights(0.05);
            endocrine.reset_fatigue(0.0);
            memory.apply_decay(None);

            let delta = metrics_new.s_total - s_total_old;
            let stim = appraisal.appraise_eval_outcome(true, delta);
            endocrine.step(stim, (0.3 + delta).clamp(0.2, 1.0), 0);
            endocrine.reset_fatigue(0.0);

            let next_lr = (current_sleep_lr * 1.25).min(self.base_sleep_lr);
            return Ok(GatekeeperDecision {
                committed: true,
                reason: format!("COMMIT: S_total {:.4} >= {:.4} and S_reg {:.4} >= {:.4}",
                    metrics_new.s_total, s_total_old - self.tolerance, metrics_new.s_regression, self.s_regression_min),
                metrics_new, s_total_old, poisoned_ids: Vec::new(), new_sleep_lr: next_lr,
            });
        }

        {
            let mut b = brain.lock().map_err(|_| "Brain lock poisoned")?;
            checkpoints.restore(&sleep_report.checkpoint_id, model, endocrine, &mut b, ewc)?;
        }
        let poisoned_ids = memory.mark_rollback_penalty(&sleep_report.batch_episode_ids);
        let next_lr = (current_sleep_lr * 0.5).max(self.min_sleep_lr);

        endocrine.reset_fatigue(0.4);
        let stim = appraisal.appraise_eval_outcome(false, metrics_new.s_total - s_total_old);
        endocrine.step(stim, -0.3, 0);
        if endocrine.fatigue >= endocrine.fatigue_max {
            endocrine.fatigue = endocrine.fatigue_max * 0.5;
        }
        Ok(GatekeeperDecision {
            committed: false,
            reason: format!("ROLLBACK: S_total={:.4} (min {:.4}), S_reg={:.4} (min {:.4}); poisoned={poisoned_ids:?}",
                metrics_new.s_total, s_total_old - self.tolerance, metrics_new.s_regression, self.s_regression_min),
            metrics_new, s_total_old, poisoned_ids, new_sleep_lr: next_lr,
        })
    }
}