//! Master autonomous lifecycle FSM: AWAKE -> SLEEP -> EVAL -> (COMMIT | ROLLBACK) + JSONL telemetry.

use crate::loop_engine::appraisal::AppraisalEngine;
use crate::loop_engine::awake::{ActionPlanner, AwakeEpisodeResult, AwakeRunner};
use crate::loop_engine::eval_gatekeeper::{EvalGatekeeper, EvalMetrics, GatekeeperDecision};
use crate::loop_engine::sleep::{SleepConfig, SleepConsolidator, SleepReport};
use crate::memory::affective_memory::{AffectiveMemory, MemoryStats};
use crate::memory::brain_bridge::BrainBridge;
use crate::memory::endocrine::EndocrineCore;
use crate::memory::somatic::SomaticAffectCore;
use crate::model::dual_weight_lm::DualWeightLM;
use crate::model::expert_bank::ExpertBank;
use crate::model::tokenizer_fsm::AgentTokenizer;
use crate::sandbox::registry::ToolRegistry;
use crate::training::dual_checkpoint::DualCheckpointManager;
use crate::training::ewc::EWCState;
use crate::training::ontogenesis::{run_ontogenesis, OntogenesisConfig, OntogenesisReport};
use serde_json::json;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct CycleLog {
    pub cycle_idx: usize,
    pub timestamp: f64,
    pub awake_episodes: usize,
    pub sleep_report: SleepReport,
    pub decision: GatekeeperDecision,
    pub memory_stats: MemoryStats,
    pub rust_stats: (usize, usize),
    pub endocrine_fatigue_after: f32,
}

pub struct AgentOrchestrator {
    pub model: DualWeightLM,
    pub tokenizer: AgentTokenizer,
    pub endocrine: EndocrineCore,
    pub somatic: SomaticAffectCore,
    pub py_inventor: crate::loop_engine::code_inventor::PythonInventor,
    pub memory: AffectiveMemory,
    pub brain: Arc<Mutex<BrainBridge>>,
    pub registry: ToolRegistry,
    pub expert_bank: Option<ExpertBank>,
    pub ewc: EWCState,
    pub checkpoints: DualCheckpointManager,
    pub appraisal: AppraisalEngine,
    pub awake: AwakeRunner,
    pub sleep_config: SleepConfig,
    pub gatekeeper: EvalGatekeeper,
    pub metrics_log_path: Option<PathBuf>,

    pub state: String,
    pub current_sleep_lr: f32,
    pub baseline_metrics: Option<EvalMetrics>,
    pub cycle_history: Vec<CycleLog>,
    recent_facts: Vec<(String, String)>,
}

impl AgentOrchestrator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: DualWeightLM, tokenizer: AgentTokenizer, endocrine: EndocrineCore,
        memory: AffectiveMemory, brain: Arc<Mutex<BrainBridge>>, registry: ToolRegistry,
        benchmarks_dir: impl AsRef<Path>, checkpoint_dir: impl AsRef<Path>,
        expert_bank: Option<ExpertBank>, sleep_config: SleepConfig,
        metrics_log_path: Option<PathBuf>, max_awake_steps: usize, s_regression_min: f32,
    ) -> Result<Self, String> {
        let checkpoints = DualCheckpointManager::new(checkpoint_dir, 3)?;
        let gatekeeper = EvalGatekeeper::new(
            benchmarks_dir, s_regression_min, 0.01, sleep_config.base_lr, sleep_config.min_lr,
        )?;
        if let Some(p) = &metrics_log_path {
            if let Some(par) = p.parent() { fs::create_dir_all(par).map_err(|e| e.to_string())?; }
        }
        let lr = sleep_config.base_lr;
        Ok(Self {
            model, tokenizer, endocrine, somatic: SomaticAffectCore::default(), py_inventor: crate::loop_engine::code_inventor::PythonInventor::default(), memory, brain, registry, expert_bank,
            ewc: EWCState::default(), checkpoints, appraisal: AppraisalEngine::new(),
            awake: AwakeRunner::new(max_awake_steps, 2, 4), sleep_config, gatekeeper,
            metrics_log_path, state: "AWAKE".into(), current_sleep_lr: lr,
            baseline_metrics: None, cycle_history: Vec::new(), recent_facts: Vec::new(),
        })
    }

    pub fn record_frontier_fact(&mut self, query: impl Into<String>, expected_kw: impl Into<String>) {
        self.recent_facts.push((query.into(), expected_kw.into()));
        if self.recent_facts.len() > 12 {
            let drain = self.recent_facts.len() - 12;
            self.recent_facts.drain(..drain);
        }
    }

    pub fn bootstrap_ontogenesis(&mut self, cfg: &OntogenesisConfig, extra_texts: &[String]) -> Result<OntogenesisReport, String> {
        let report = {
            let mut b = self.brain.lock().map_err(|_| "Brain lock poisoned")?;
            run_ontogenesis(
                &mut self.model, &self.tokenizer, Some(&mut self.memory), Some(&mut b),
                Some(&mut self.ewc), cfg, extra_texts,
            )?
        };
        if let Some(bank) = self.expert_bank.as_mut() {
            bank.ensure_default_experts(&self.model)?;
        }
        let base = self.gatekeeper.evaluate(
            &mut self.model, &self.tokenizer, &self.brain, &self.registry, &self.recent_facts, None,
        );
        self.baseline_metrics = Some(base);
        Ok(report)
    }

    pub fn run_awake_step(
        &mut self, task: Option<&str>, explicit_expert: Option<&str>,
        planner: Option<ActionPlanner<'_>>, external_verified: bool,
    ) -> Result<AwakeEpisodeResult, String> {
        self.somatic.apply_sleep_recovery();
        self.state = "AWAKE".into();
        self.awake.run_episode(
            task, explicit_expert, planner, external_verified,
            &mut self.model, &self.tokenizer, &mut self.endocrine, &mut self.memory,
            &self.brain, &self.registry, &self.appraisal, self.expert_bank.as_mut(),
        )
    }

    pub fn run_sleep_eval_cycle(
        &mut self, seed: u64, awake_episodes_count: usize,
        eval_override: Option<&dyn Fn() -> EvalMetrics>,
    ) -> Result<CycleLog, String> {
        if self.baseline_metrics.is_none() {
            self.baseline_metrics = Some(self.gatekeeper.evaluate(
                &mut self.model, &self.tokenizer, &self.brain, &self.registry, &self.recent_facts, None,
            ));
        }
        let s_total_old = self.baseline_metrics.as_ref().unwrap().s_total;

        self.state = "SLEEP".into();
        let sleep_report = SleepConsolidator::consolidate(
            &self.sleep_config, self.current_sleep_lr, seed,
            &mut self.model, &self.tokenizer, &mut self.endocrine, &mut self.memory,
            &self.brain, &self.ewc, &mut self.checkpoints,
        )?;

        self.state = "EVAL".into();
        let decision = if sleep_report.skipped_grad {
            let m = self.gatekeeper.evaluate(
                &mut self.model, &self.tokenizer, &self.brain, &self.registry, &self.recent_facts, eval_override,
            );
            GatekeeperDecision {
                committed: true,
                reason: "SKIPPED_GRAD: no verified new episodes; ran Rust consolidation & decay".into(),
                metrics_new: m, s_total_old, poisoned_ids: Vec::new(), new_sleep_lr: self.current_sleep_lr,
            }
        } else {
            let dec = self.gatekeeper.evaluate_and_gate(
                &sleep_report, s_total_old, self.current_sleep_lr, &self.recent_facts, eval_override,
                &mut self.model, &self.tokenizer, &mut self.endocrine, &mut self.memory,
                &self.brain, &self.registry, &mut self.ewc, &self.checkpoints, &self.appraisal,
            )?;
            self.current_sleep_lr = dec.new_sleep_lr;
            if dec.committed { self.baseline_metrics = Some(dec.metrics_new.clone()); }
            dec
        };

        self.somatic.apply_sleep_recovery();
        self.state = "AWAKE".into();
        let rust_stats = self.brain.lock().map(|b| b.stats()).unwrap_or((0, 0));
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let cycle = CycleLog {
            cycle_idx: self.cycle_history.len() + 1, timestamp: ts, awake_episodes: awake_episodes_count,
            sleep_report, decision, memory_stats: self.memory.count_stats(), rust_stats,
            endocrine_fatigue_after: self.endocrine.fatigue,
        };
        self.append_log(&cycle);
        self.cycle_history.push(cycle.clone());
        Ok(cycle)
    }

    pub fn run_autonomous(&mut self, max_cycles: usize, max_awake_per_cycle: usize) -> Result<Vec<CycleLog>, String> {
        let mut logs = Vec::with_capacity(max_cycles);
        for c in 0..max_cycles {
            let mut ep_count = 0usize;
            while ep_count < max_awake_per_cycle {
                let res = self.run_awake_step(None, None, None, false)?;
                ep_count += 1;
                if res.should_sleep { break; }
            }
            let log = self.run_sleep_eval_cycle(42 + c as u64, ep_count, None)?;
            logs.push(log);
        }
        Ok(logs)
    }

    /// Conversational turn powered directly by our own DualWeightLM + SomaticAffectCore + RustBrain.
    pub fn run_chat_turn(
        &mut self,
        user_msg: &str,
        history: &[(String, String)],
        turn_seed: u64,
    ) -> Result<(String, bool, bool), String> {
        self.run_chat_turn_streaming(user_msg, history, turn_seed, |_| {})
    }

    /// Streaming embodied conversational turn with real somatic neurochemistry, cognitive fog, and motor freeze.
    pub fn run_chat_turn_streaming<CB>(
        &mut self,
        user_msg: &str,
        history: &[(String, String)],
        turn_seed: u64,
        mut on_text_chunk: CB,
    ) -> Result<(String, bool, bool), String>
    where
        CB: FnMut(&str),
    {
        let trimmed = user_msg.trim();
        let lc = trimmed.to_lowercase();

        // Instant episodic learning when user explicitly says "запомни..."
        if lc.starts_with("запомни:") || lc.starts_with("запомни,") || lc.starts_with("запомни ") {
            let fact = trimmed
                .trim_start_matches(|c: char| c.is_alphabetic())
                .trim_start_matches(&[':', ',', ' '][..])
                .trim();
            if !fact.is_empty() {
                if let Ok(mut b) = self.brain.lock() {
                    let id = format!("user_mem_{}", turn_seed);
                    b.ingest(&id, fact);
                }
            }
        }

        // 1. Embodied somatic event appraisal (updates neurochemistry, fog, freeze, tears, attachments!)
        let _event = self.somatic.process_input(trimmed);
        let somatic_tag = self.somatic.interoception_tag();
        let acute_emotion = self.somatic.grief_load > 0.35
            || self.somatic.shock_load > 0.35
            || self.somatic.fear_load > 0.38
            || self.somatic.anger_load > 0.38
            || self.somatic.symptoms.cognitive_fog > 0.45
            || somatic_tag.is_some();

        // Sync 6D EndocrineCore with live somatic neurochemistry
        self.endocrine.state = self.somatic.to_emotion_6d();

        // 2. Retrieve relevant clean memory from RustBrain (suppressed during acute emotional storms/grief)
        let mem_snippet = if acute_emotion {
            None
        } else {
            let b = self.brain.lock().map_err(|_| "Brain lock poisoned")?;
            crate::training::pick_memory_for_query(&b, trimmed)
        };
        let used_memory = mem_snippet.is_some();

        // 3. Build prompt strictly inside trained RoPE window (<= 192 total tokens)
        let max_ctx_budget = self.model.config.max_seq_len.min(if self.model.config.d_model >= 384 { 256 } else { 192 });
        let max_gen = if self.model.config.d_model >= 384 { 155usize } else { 96usize };
        let max_prompt = max_ctx_budget.saturating_sub(max_gen);
        let is_followup = !used_memory && !acute_emotion && !history.is_empty() && (
            lc.starts_with("а ") || lc.starts_with("и ") || lc.starts_with("но ")
            || lc.contains("тоже ") || lc.contains("подробнее") || lc.contains("пример")
            || lc.contains("проще") || lc.contains("еще") || lc.contains("ещё")
            || lc.contains("думаешь") || lc.contains("почему") || lc.contains("зачем")
            || lc.contains("согласен") || lc.contains("реально") || lc.chars().count() <= 32
        );
        let base_hist: &[(String, String)] = if is_followup {
            &history[history.len() - 1..]
        } else {
            &[]
        };
        let mut prompt = crate::training::corpus::format_somatic_chat_prompt(
            somatic_tag.as_deref(),
            mem_snippet.as_deref(),
            base_hist,
            trimmed,
        );
        let mut pids = self.tokenizer.encode(&prompt);
        if pids.len() > max_prompt {
            prompt = crate::training::corpus::format_somatic_chat_prompt(
                somatic_tag.as_deref(),
                mem_snippet.as_deref(),
                &[],
                trimmed,
            );
            pids = self.tokenizer.encode(&prompt);
        }

        // 4. Generate strictly from our own DualWeightLM neural network with real somatic fog & live streaming
        self.model.clear_hebbian_traces();
        let samp = self.endocrine.get_sampling_params();
        let base_temp = if somatic_tag.is_some() { 0.18 } else { (samp.temperature * 0.42).clamp(0.20, 0.34) };
        let opts = crate::model::GenerateOptions {
            max_new_tokens: max_gen,
            temperature: base_temp,
            top_p: 0.84,
            top_k: 20,
            repetition_penalty: 1.12,
            somatic_fog: self.somatic.symptoms.cognitive_fog,
            eos_token_id: Some(self.tokenizer.eos_id),
            use_fast_weights: false,
            record_hebbian: true,
            greedy: false,
            seed: turn_seed,
        };

        let tok_ref = &self.tokenizer;
        let eos_id = tok_ref.eos_id;
        let n_sp = crate::model::tokenizer_fsm::SPECIAL_TOKENS.len();
        let mut raw_bytes: Vec<u8> = Vec::new();
        let mut emitted_bytes = 0usize;

        let gen = self.model.generate_streaming::<fn(&[usize], &mut [f32]), _>(
            &pids,
            &opts,
            None,
            None,
            None,
            None,
            |tid| {
                if tid == eos_id || tid < n_sp {
                    return;
                }
                if let Some(piece) = tok_ref.vocab.get(tid) {
                    raw_bytes.extend_from_slice(piece);
                    let mut valid_end = raw_bytes.len();
                    while valid_end > emitted_bytes {
                        if std::str::from_utf8(&raw_bytes[emitted_bytes..valid_end]).is_ok() {
                            break;
                        }
                        valid_end -= 1;
                    }
                    if valid_end > emitted_bytes {
                        if let Ok(chunk) = std::str::from_utf8(&raw_bytes[emitted_bytes..valid_end]) {
                            on_text_chunk(chunk);
                            emitted_bytes = valid_end;
                        }
                    }
                }
            },
        );
        let new_ids = &gen[pids.len().min(gen.len())..];
        let reply = self.tokenizer.decode(new_ids, true).trim().to_string();

        self.endocrine.step([0.02, 0.0, 0.0, 0.0, 0.0, 0.0], 0.05, new_ids.len());
        let should_sleep = self.endocrine.should_sleep();
        Ok((reply, used_memory, should_sleep))
    }

    /// Emotion-driven creative invention: collides distant concepts from RustBrain,
    /// generates K=4 drafts, filters via Anti-Copy Novelty x Coherence Critic, triggers Eureka!
    pub fn run_invention(
        &mut self,
        user_prompt: &str,
        turn_seed: u64,
    ) -> Result<crate::loop_engine::imagination::InventionResult, String> {
        let res = crate::loop_engine::imagination::ImaginationEngine::invent(
            user_prompt,
            &mut self.model,
            &self.tokenizer,
            &mut self.somatic,
            &self.brain,
            turn_seed,
            4,
        )?;
        self.endocrine.state = self.somatic.to_emotion_6d();
        Ok(res)
    }

    /// True zero-memorization Python program invention from input->output examples, verified in real Python 3.12.
    pub fn run_python_invention(
        &mut self,
        raw_spec: &str,
        turn_seed: u64,
    ) -> Result<crate::loop_engine::code_inventor::CodeInventionReport, String> {
        let spec = crate::loop_engine::code_inventor::parse_io_spec(raw_spec)?;
        let rep = self.py_inventor.invent(&spec, &mut self.somatic, &self.brain, 90, turn_seed);
        self.endocrine.state = self.somatic.to_emotion_6d();
        if rep.solved && rep.verified_by_python {
            // Feed verified zero-memorization invention into AffectiveMemory so /sleep writes it into DualWeightLM W_slow!
            let emb = self.brain.lock().map(|b| b.embed_text(&rep.python_code)).unwrap_or_default();
            let _ = self.memory.add_episode(
                raw_spec,
                format!("python_verify_ok(evals={}, gens={})", rep.candidates_evaluated, rep.generations),
                &rep.python_code,
                1.0,
                self.endocrine.state,
                true,
                false,
                1.0,
                Some(emb),
            );
        }
        Ok(rep)
    }

    /// Neural Python generation with real Python 3.12 verification + self-repair feedback loop!
    /// DualWeightLM writes Python code -> real `python -I -S` executes it -> stderr triggers retry,
    /// success triggers Eureka dopamine and writes verified code into AffectiveMemory & RustBrain.
    pub fn generate_verified_python(
        &mut self,
        task: &str,
        max_attempts: usize,
        turn_seed: u64,
    ) -> Result<(String, Option<String>, crate::training::python_corpus::PythonVerifyResult, usize), String> {
        use crate::training::corpus::format_chat_prompt;
        use crate::training::python_corpus::{extract_python_code, verify_python_code};

        let mut last_reply = String::new();
        let mut last_code: Option<String> = None;
        let mut last_vr = crate::training::python_corpus::PythonVerifyResult {
            ok: false,
            stdout: String::new(),
            stderr: "No code generated".into(),
            elapsed_ms: 0.0,
            python_found: false,
        };
        let mut error_feedback: Option<String> = None;
        let attempts = max_attempts.clamp(1, 3);

        for attempt in 0..attempts {
            let mem = self.brain.lock().ok().and_then(|b| crate::training::pick_memory_for_query(&b, task));
            let full_task = match &error_feedback {
                Some(err) => format!("{task}\nИсправь ошибку Python: {err}"),
                None => task.to_string(),
            };
            let prompt = format_chat_prompt(mem.as_deref(), &[], &full_task);
            let mut pids = self.tokenizer.encode(&prompt);
            let max_prompt = self.model.config.max_seq_len.saturating_sub(96).max(32);
            if pids.len() > max_prompt {
                pids.drain(..pids.len() - max_prompt);
            }
            let opts = crate::model::GenerateOptions {
                max_new_tokens: 190,
                temperature: if attempt == 0 { 0.15 } else { 0.35 + 0.15 * attempt as f32 },
                top_p: 0.9,
                top_k: 24,
                repetition_penalty: 1.06,
                eos_token_id: Some(self.tokenizer.eos_id),
                use_fast_weights: false,
                record_hebbian: false,
                greedy: attempt == 0,
                seed: turn_seed + (attempt as u64) * 97,
                ..Default::default()
            };
            let gen = self.model.generate::<fn(&[usize], &mut [f32])>(&pids, &opts, None, None, None, None);
            let reply = self.tokenizer.decode(&gen[pids.len().min(gen.len())..], true).trim().to_string();
            last_reply = reply.clone();

            if let Some(code) = extract_python_code(&reply) {
                let vr = verify_python_code(&code, None, 2500);
                last_code = Some(code.clone());
                let ok = vr.ok;
                let err_line = vr.stderr.lines().last().unwrap_or("").to_string();
                last_vr = vr;
                if ok {
                    let _ = self.somatic.apply_eureka(0.65);
                    self.endocrine.state = self.somatic.to_emotion_6d();
                    if let Ok(mut b) = self.brain.lock() {
                        b.ingest(&format!("py_verified_{turn_seed}"), &format!("{task} — {code}"));
                    }
                    let emb = self.brain.lock().map(|b| b.embed_text(&code)).unwrap_or_default();
                    let _ = self.memory.add_episode(
                        task,
                        format!("neural_python_ok(attempt={})", attempt + 1),
                        &code,
                        1.0,
                        self.endocrine.state,
                        true,
                        false,
                        1.0,
                        Some(emb),
                    );
                    return Ok((last_reply, last_code, last_vr, attempt + 1));
                }
                error_feedback = Some(if err_line.is_empty() { "runtime error".into() } else { err_line });
            } else {
                error_feedback = Some("выведи рабочий блок кода ```python ... ```".into());
            }
        }
        Ok((last_reply, last_code, last_vr, attempts))
    }
    fn append_log(&self, c: &CycleLog) {
        let Some(p) = &self.metrics_log_path else { return };
        let rec = json!({
            "cycle_idx": c.cycle_idx, "timestamp": c.timestamp, "awake_episodes": c.awake_episodes,
            "committed": c.decision.committed, "reason": c.decision.reason,
            "s_total_old": c.decision.s_total_old, "metrics_new": c.decision.metrics_new,
            "poisoned_ids": c.decision.poisoned_ids, "sleep_lr_after": c.decision.new_sleep_lr,
            "sleep_mean_loss": c.sleep_report.mean_loss, "sleep_steps": c.sleep_report.steps_executed,
            "rust_stats": [c.rust_stats.0, c.rust_stats.1], "memory_stats": c.memory_stats,
            "fatigue_after": c.endocrine_fatigue_after,
        });
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "{}", rec);
        }
    }
}