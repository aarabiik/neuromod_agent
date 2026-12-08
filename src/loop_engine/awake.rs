//! Phase 1 AWAKE: ReAct loop with FSM tool decoding, adaptive sampling, and online W_fast + RustBrain plasticity.

use crate::loop_engine::appraisal::AppraisalEngine;
use crate::memory::affective_memory::AffectiveMemory;
use crate::memory::brain_bridge::BrainBridge;
use crate::memory::endocrine::EndocrineCore;
use crate::model::dual_weight_lm::{DualWeightLM, GenerateOptions};
use crate::model::expert_bank::ExpertBank;
use crate::model::tokenizer_fsm::{
    extract_tool_call_json, AgentTokenizer, ToolCallFSMProcessor, ASSISTANT_TOKEN, BOS_TOKEN,
    EOS_TOKEN, OBS_END_TOKEN, OBS_TOKEN, SYS_TOKEN, THOUGHT_TOKEN, TOOL_CALL_TOKEN, TOOL_END_TOKEN,
    USER_TOKEN,
};
use crate::sandbox::registry::ToolRegistry;
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const AUTONOMOUS_TOPICS: &[&str] = &[
    "Проверь через CodeExec сумму квадратов чисел от 1 до 5 на Rust.",
    "Найди в базе знаний факты про гравитацию и проверь вычисления.",
    "Проверь через CodeExec, что факториал 5 равен 120.",
    "Изучи в базе знаний устройство спайковой нейросети и правила Ойи.",
    "Запиши краткую заметку о цикле в workspace/journal.txt через FileWrite.",
];

pub type ActionPlanner<'a> = &'a mut dyn FnMut(usize, &str, &[AwakeStepTrace]) -> Option<Value>;

#[derive(Debug, Clone)]
pub struct AwakeStepTrace {
    pub step_idx: usize,
    pub tool_call: Value,
    pub tool_ok: bool,
    pub observation: String,
    pub reward: f32,
    pub verified_oracle: bool,
}

#[derive(Debug, Clone)]
pub struct AwakeEpisodeResult {
    pub episode_id: u64,
    pub task: String,
    pub output_text: String,
    pub tool_trace: String,
    pub steps_taken: usize,
    pub total_reward: f32,
    pub verified: bool,
    pub should_sleep: bool,
    pub loop_broken: bool,
    pub active_expert: String,
    pub knowledge_gaps: Vec<String>,
    pub step_traces: Vec<AwakeStepTrace>,
}

fn extract_concepts(text: &str, limit: usize) -> Vec<String> {
    let re = Regex::new(r"[A-Za-zА-Яа-яЁё0-9_]{3,}").unwrap();
    let lc = text.to_lowercase().replace('ё', "е");
    let mut out = Vec::new();
    for m in re.find_iter(&lc) {
        let s = m.as_str().to_string();
        if !out.contains(&s) {
            out.push(s);
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

pub struct AwakeRunner {
    pub max_steps: usize,
    pub max_repeat_errors: usize,
    pub memory_slots: usize,
    known_gaps: Vec<String>,
    auto_counter: usize,
    step_seed: u64,
}

impl Default for AwakeRunner {
    fn default() -> Self {
        Self::new(8, 2, 4)
    }
}

impl AwakeRunner {
    pub fn new(max_steps: usize, max_repeat_errors: usize, memory_slots: usize) -> Self {
        Self {
            max_steps: max_steps.max(1),
            max_repeat_errors: max_repeat_errors.max(1),
            memory_slots: memory_slots.max(1),
            known_gaps: Vec::new(),
            auto_counter: 0,
            step_seed: 100,
        }
    }

    pub fn generate_autonomous_goal(&mut self) -> String {
        if !self.known_gaps.is_empty() {
            let gap = self.known_gaps.remove(0);
            return format!(
                "Исследуй пробел в знаниях '{gap}': проверь KBQuery и при необходимости подтверди кодом в CodeExec."
            );
        }
        let topic = AUTONOMOUS_TOPICS[self.auto_counter % AUTONOMOUS_TOPICS.len()];
        self.auto_counter += 1;
        topic.to_string()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_episode(
        &mut self,
        task: Option<&str>,
        explicit_expert: Option<&str>,
        mut planner: Option<ActionPlanner<'_>>,
        external_verified: bool,
        model: &mut DualWeightLM,
        tokenizer: &AgentTokenizer,
        endocrine: &mut EndocrineCore,
        memory: &mut AffectiveMemory,
        brain: &Arc<Mutex<BrainBridge>>,
        registry: &ToolRegistry,
        appraisal: &AppraisalEngine,
        mut expert_bank: Option<&mut ExpertBank>,
    ) -> Result<AwakeEpisodeResult, String> {
        let goal = match task.map(|s| s.trim()).filter(|s| !s.is_empty()) {
            Some(t) => t.to_string(),
            None => self.generate_autonomous_goal(),
        };

        // 1) KB retrieval -> MemoryBridge KV tensors
        let (hits, mem_kv, mem_mask, goal_emb) = {
            let b = brain.lock().map_err(|_| "Brain lock poisoned")?;
            let hits = b.query(&goal, self.memory_slots);
            let (kv, mask) = b.hits_to_memory_kv(&hits, self.memory_slots);
            let emb = b.embed_text(&goal);
            (hits, kv, mask, emb)
        };

        let init_stim = appraisal.appraise_text(&goal, Some(&hits), 0.35);
        endocrine.step(init_stim, 0.0, tokenizer.encode(&goal).len());

        // 2) Swap SSD expert strictly ONCE before generation (Invariant #3)
        let active_expert = if let Some(bank) = expert_bank.as_deref_mut() {
            bank.swap_for_task(model, &goal, explicit_expert)?
        } else {
            model.active_expert_name.clone()
        };

        // 3) ReAct loop with hard max_steps & loop-breaker
        let mut context = format!("{BOS_TOKEN}{SYS_TOKEN}Ты автономный агент neuromod_agent.{USER_TOKEN}{goal}");
        let mut trace_segments: Vec<String> = Vec::new();
        let mut step_traces: Vec<AwakeStepTrace> = Vec::new();
        let mut knowledge_gaps: Vec<String> = Vec::new();
        let mut error_sig_counts: HashMap<String, usize> = HashMap::new();

        let mut total_reward = 0.0f32;
        let mut verified_by_oracle = external_verified;
        let mut loop_broken = false;
        let mut final_output = String::new();

        let tool_schemas = registry.fsm_schemas();
        model.clear_hebbian_traces();

        for step_idx in 0..self.max_steps {
            let sampling = endocrine.get_sampling_params();
            let emo = endocrine.state;
            self.step_seed += 1;

            let (tool_call, n_gen_tokens) = if let Some(plan_fn) = planner.as_deref_mut() {
                match plan_fn(step_idx, &goal, &step_traces) {
                    None => {
                        let prompt = format!("{context}{ASSISTANT_TOKEN}");
                        let pids = tokenizer.encode(&prompt);
                        let opts = GenerateOptions {
                            max_new_tokens: sampling.max_new_tokens.min(24),
                            temperature: sampling.temperature,
                            top_p: sampling.top_p,
                            use_fast_weights: true,
                            record_hebbian: true,
                            seed: self.step_seed,
                            ..Default::default()
                        };
                        let gen = model.generate::<fn(&[usize], &mut [f32])>(
                            &pids, &opts, Some(&emo), Some((&mem_kv, self.memory_slots)), Some(&mem_mask), None,
                        );
                        let new_part = &gen[pids.len().min(gen.len())..];
                        final_output = tokenizer.decode(new_part, true).trim().to_string();
                        break;
                    }
                    Some(planned) => {
                        let call_json = serde_json::to_string(&planned).unwrap_or_default();
                        let step_txt = format!("{THOUGHT_TOKEN}Шаг {}. {TOOL_CALL_TOKEN}{call_json}{TOOL_END_TOKEN}", step_idx + 1);
                        let mut ids = tokenizer.encode(&format!("{context}{step_txt}"));
                        if ids.len() > model.config.max_seq_len {
                            ids = ids[ids.len() - model.config.max_seq_len..].to_vec();
                        }
                        let _ = model.forward_infer(
                            &ids, 1, ids.len(), Some(&emo),
                            Some((&mem_kv, self.memory_slots)), Some(&mem_mask),
                            None, None, true, true,
                        );
                        (planned, tokenizer.encode(&step_txt).len().max(8))
                    }
                }
            } else {
                let use_tool_prompt = step_idx == 0;
                let step_prefix = if use_tool_prompt {
                    format!("{context}{THOUGHT_TOKEN}Анализирую задачу.{TOOL_CALL_TOKEN}")
                } else {
                    format!("{context}{THOUGHT_TOKEN}")
                };
                let mut pids = tokenizer.encode(&step_prefix);
                let keep_max = model.config.max_seq_len.saturating_sub(64).max(16);
                if pids.len() > keep_max {
                    pids = pids[pids.len() - keep_max..].to_vec();
                }
                let budget = sampling.max_new_tokens.min(64);
                let fsm = ToolCallFSMProcessor::new(
                    tokenizer, tool_schemas.clone(), 20, use_tool_prompt, Some(budget),
                );
                let opts = GenerateOptions {
                    max_new_tokens: budget,
                    temperature: sampling.temperature,
                    top_p: sampling.top_p,
                    eos_token_id: Some(if use_tool_prompt { tokenizer.tool_end_id } else { tokenizer.eos_id }),
                    use_fast_weights: true,
                    record_hebbian: true,
                    greedy: false,
                    seed: self.step_seed,
                    ..Default::default()
                };
                let gen = model.generate(
                    &pids, &opts, Some(&emo), Some((&mem_kv, self.memory_slots)), Some(&mem_mask),
                    Some(|g: &[usize], l: &mut [f32]| fsm.mask_logits(g, l)),
                );
                let new_ids = &gen[pids.len().min(gen.len())..];
                let decoded = tokenizer.decode(new_ids, false);
                let combined = if use_tool_prompt {
                    format!("{TOOL_CALL_TOKEN}{decoded}")
                } else {
                    decoded
                };
                match extract_tool_call_json(&combined) {
                    Some(tc) => (tc, new_ids.len()),
                    None => {
                        final_output = tokenizer.decode(new_ids, true).trim().to_string();
                        endocrine.step([0.0; 6], 0.0, new_ids.len());
                        break;
                    }
                }
            };

            // Execute through isolated Sandbox Registry
            let result = registry.dispatch(&tool_call);
            let call_json = serde_json::to_string(&tool_call).unwrap_or_default();
            let tname = tool_call.get("tool").and_then(|v| v.as_str()).unwrap_or("");

            let mut rep_err = 0usize;
            if !result.ok {
                let sig = format!("{tname}:{call_json}");
                let entry = error_sig_counts.entry(sig).or_insert(0);
                *entry += 1;
                rep_err = entry.saturating_sub(1);
            }

            let stim = appraisal.appraise_tool_result(tname, &result, rep_err);
            endocrine.step(stim, result.reward_signal, n_gen_tokens);

            // Immediate runtime plasticity: Oja on W_fast + 3-factor Hebbian on RustBrain
            model.apply_hebbian_update(result.reward_signal, None);
            let obs_snip: String = result.data.chars().take(120).collect();
            let concepts = extract_concepts(&format!("{goal} {call_json} {obs_snip}"), 8);
            if concepts.len() >= 2 {
                if let Ok(mut b) = brain.lock() {
                    b.reinforce(&concepts, result.reward_signal, 0.2);
                }
            }

            total_reward += result.reward_signal;
            // Hard Invariant #4: verified=true ONLY on external oracle (never untrusted web)
            let step_verified = result.ok && result.metadata.verified_oracle && !result.metadata.untrusted;
            if step_verified {
                verified_by_oracle = true;
            }
            if result.metadata.knowledge_gap {
                let gap_q: String = tool_call
                    .get("args")
                    .and_then(|a| a.get("query"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(&goal)
                    .chars()
                    .take(80)
                    .collect();
                knowledge_gaps.push(gap_q.clone());
                if !self.known_gaps.contains(&gap_q) {
                    self.known_gaps.push(gap_q);
                }
            }

            let obs_short: String = result.data.chars().take(400).collect();
            let seg = format!("{TOOL_CALL_TOKEN}{call_json}{TOOL_END_TOKEN}{OBS_TOKEN}{obs_short}{OBS_END_TOKEN}");
            trace_segments.push(seg.clone());
            context.push_str(&seg);

            step_traces.push(AwakeStepTrace {
                step_idx,
                tool_call: tool_call.clone(),
                tool_ok: result.ok,
                observation: obs_short.clone(),
                reward: result.reward_signal,
                verified_oracle: step_verified,
            });

            if rep_err >= self.max_repeat_errors {
                loop_broken = true;
                endocrine.step([-0.4, 0.5, -0.4, 0.0, 0.8, -0.2], -0.5, 128);
                break;
            }
            if planner.is_none() && step_verified {
                let short_out: String = obs_short.chars().take(200).collect();
                final_output = format!("Выполнено ({tname}): {short_out}");
                break;
            }
        }

        if final_output.is_empty() {
            if let Some(last) = step_traces.last() {
                let short_out: String = last.observation.chars().take(200).collect();
                final_output = format!("Итог после {} шагов: {short_out}", step_traces.len());
            } else {
                final_output = "Завершено.".to_string();
            }
        }

        let tool_trace_str = trace_segments.concat();
        let episode_id = memory.add_episode(
            format!("{BOS_TOKEN}{USER_TOKEN}{goal}"),
            tool_trace_str.clone(),
            format!("{ASSISTANT_TOKEN}{final_output}{EOS_TOKEN}"),
            total_reward.clamp(-1.0, 1.0),
            endocrine.state,
            verified_by_oracle,
            false,
            1.0,
            Some(goal_emb),
        );

        Ok(AwakeEpisodeResult {
            episode_id,
            task: goal,
            output_text: final_output,
            tool_trace: tool_trace_str,
            steps_taken: step_traces.len(),
            total_reward,
            verified: verified_by_oracle,
            should_sleep: endocrine.should_sleep(),
            loop_broken,
            active_expert,
            knowledge_gaps,
            step_traces,
        })
    }
}