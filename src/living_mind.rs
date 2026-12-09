//! Continuous Human Brain Loop (`LivingMind` over `HumanBrainCore`):
//! - ZERO wall-clock thought timers (`if idle >= 55s` is GONE forever!).
//! - Runs a continuous 10 Hz (`dt = 0.1s`) closed-loop simulation of:
//!   `SpikingCortex` (LIF + STDP) <-> `Thalamus/GlobalWorkspace` (3..7 slots) <-> `Hippocampus` <-> `Hypothalamus` (`SomaticAffectCore`).
//! - Broca's area (`Qwen4` via raw `/completion`, ZERO user question!) wakes via `Condvar` ONLY when
//!   cortical spikes physically cross the Thalamic Global Ignition threshold — and feeds its continuation
//!   BACK as spikes + STDP into `SpikingCortex`!

use crate::brain_arch::{GlobalIgnitionEvent, HumanBrainCore};
use crate::memory::{BrainBridge, SomaticAffectCore};
use crate::qwen_bridge::{LivedTurnOutcome, QwenBridge};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTurnRecord {
    pub ts: u64,
    pub user: String,
    pub assistant: String,
    pub inner_thought: String,
    pub emotion: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InnerThoughtRecord {
    pub ts: u64,
    pub source: String, // "диалог" | "вспышка"
    pub thought: String,
    pub emotion: String,
    pub heart_rate: f32,
    pub entropy: f32,
    pub surprisal: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivedEpisode {
    pub ts: u64,
    pub summary: String,
    pub emotion: String,
    pub intensity: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedLivingState {
    pub somatic: SomaticAffectCore,
    #[serde(default)]
    pub brain_core: HumanBrainCore,
    #[serde(default)]
    pub chat_log: Vec<ChatTurnRecord>,
    #[serde(default)]
    pub episodes: Vec<LivedEpisode>,
    #[serde(default)]
    pub inner_stream: Vec<InnerThoughtRecord>,
}

impl Default for PersistedLivingState {
    fn default() -> Self {
        Self {
            somatic: SomaticAffectCore::new_tabula_rasa(),
            brain_core: HumanBrainCore::default(),
            chat_log: Vec::new(),
            episodes: Vec::new(),
            inner_stream: Vec::new(),
        }
    }
}

pub struct LivingMind {
    pub state_path: PathBuf,
    pub state: Mutex<PersistedLivingState>,
    pub brain: Arc<Mutex<BrainBridge>>,
    pub qwen: Option<Arc<QwenBridge>>,
    pub llm_gate: Mutex<()>,
    pub user_waiting: AtomicBool,
    pub shutdown: AtomicBool,
    ignition_signal: (Mutex<Option<GlobalIgnitionEvent>>, Condvar),
    pub engine_name: String,
}

impl LivingMind {
    /// Load persisted lived state + cortical STDP synapses from `<state_dir>/living_state.json`,
    /// or start completely tabula rasa (ZERO fake pre-seeded pets!).
    pub fn open(
        state_dir: &Path,
        brain: Arc<Mutex<BrainBridge>>,
        qwen: Option<Arc<QwenBridge>>,
        engine_name: &str,
    ) -> Arc<Self> {
        let state_path = state_dir.join("living_state.json");
        let mut persisted = std::fs::read_to_string(&state_path)
            .ok()
            .and_then(|s| serde_json::from_str::<PersistedLivingState>(&s).ok())
            .unwrap_or_default();

        if let Ok(mut b) = brain.lock() {
            for (i, ep) in persisted.episodes.iter().enumerate() {
                b.ingest(&format!("lived_ep_{i}"), &ep.summary);
            }
            for (i, th) in persisted.inner_stream.iter().rev().take(12).enumerate() {
                if !th.thought.trim().is_empty() {
                    b.ingest(&format!("lived_thought_boot_{i}"), &th.thought);
                }
            }
        }
        if persisted.brain_core.assemblies.is_empty() {
            if let Ok(b) = brain.lock() {
                let seeded = persisted.brain_core.bootstrap_from_rust_brain(&b, 48);
                if seeded > 0 {
                    println!(
                        "[HumanBrainCore] Bootstrapped basal DMN from RustBrain: {seeded} assemblies, {} cortical synapses.",
                        persisted.brain_core.synapse_count()
                    );
                }
            }
        }
        persisted.somatic.recompute_symptoms();

        Arc::new(Self {
            state_path,
            state: Mutex::new(persisted),
            brain,
            qwen,
            llm_gate: Mutex::new(()),
            user_waiting: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            ignition_signal: (Mutex::new(None), Condvar::new()),
            engine_name: engine_name.to_string(),
        })
    }

    pub fn save_state(&self) {
        if let Ok(st) = self.state.lock() {
            if let Ok(json_str) = serde_json::to_string_pretty(&*st) {
                if let Some(parent) = self.state_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let tmp = self.state_path.with_extension("json.tmp");
                if std::fs::write(&tmp, json_str).is_ok() {
                    let _ = std::fs::rename(&tmp, &self.state_path);
                }
            }
        }
    }

    pub fn touch_user_activity(&self) {
        // Sensory arrival wakes attention cleanly without any wall-clock timers
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.ignition_signal.1.notify_all();
        self.save_state();
        if let Some(q) = &self.qwen {
            q.shutdown();
        }
    }

    /// Snapshot live vitals JSON for `/api/status` and 1 Hz `/api/vitals-stream`.
    pub fn vitals_json(&self) -> Value {
        let (kb_docs, kb_synapses) = self.brain.lock().map(|b| b.stats()).unwrap_or((0, 0));
        let st = self.state.lock().unwrap();
        let s = &st.somatic;
        let bc = &st.brain_core;
        let ws_labels: Vec<&str> = bc.workspace.iter().take(4).map(|w| w.label.as_str()).collect();
        json!({
            "engine": self.engine_name,
            "kb_docs": kb_docs,
            "kb_synapses": kb_synapses,
            "uptime_secs": s.uptime_secs.round(),
            "episodes": st.episodes.len(),
            "somatic": {
                "emotion": s.dominant.as_ru(),
                "heart_rate": s.symptoms.heart_rate_bpm,
                "breath_phase": s.breath_phase,
                "fog": s.symptoms.cognitive_fog,
                "freeze": s.symptoms.motor_freeze,
                "tears": s.symptoms.tears_release,
                "cortisol": s.chem.cortisol,
                "dopamine": s.chem.dopamine,
                "noradrenaline": s.chem.noradrenaline,
                "oxytocin": s.chem.oxytocin,
                "entropy": s.last_neural_entropy,
                "surprisal": s.last_neural_surprisal,
                "thought": s.current_thought,
                "thought_source": s.current_thought_source,
            },
            "brain": {
                "assemblies": bc.assemblies.len(),
                "cortical_synapses": bc.synapse_count(),
                "firing_hz": bc.last_firing_rate_hz,
                "total_spikes": bc.total_spikes,
                "total_ignitions": bc.total_ignitions,
                "stdp_updates": bc.total_stdp_updates,
                "workspace": ws_labels,
                "workspace_energy": bc.ignition_accumulator,
                "ignition_threshold": bc.ignition_threshold,
                "prediction_error": bc.last_prediction_error,
            }
        })
    }

    /// Detailed anatomical brain state for `GET /api/brain`.
    pub fn brain_telemetry_json(&self) -> Value {
        let st = self.state.lock().unwrap();
        let bc = &st.brain_core;
        let top_assemblies: Vec<Value> = {
            let mut list: Vec<_> = bc.assemblies.values().collect();
            list.sort_by(|a, b| b.v.partial_cmp(&a.v).unwrap_or(std::cmp::Ordering::Equal));
            list.into_iter()
                .take(12)
                .map(|a| {
                    json!({
                        "id": a.id,
                        "label": a.label,
                        "v": a.v,
                        "adaptation": a.adaptation,
                        "salience": a.salience,
                        "valence": a.emotional_charge,
                        "ruptured": a.ruptured,
                        "spikes": a.spike_count,
                    })
                })
                .collect()
        };
        json!({
            "tick_count": bc.tick_count,
            "assemblies_count": bc.assemblies.len(),
            "cortical_synapses": bc.synapse_count(),
            "firing_hz": bc.last_firing_rate_hz,
            "total_spikes": bc.total_spikes,
            "total_ignitions": bc.total_ignitions,
            "total_stdp_updates": bc.total_stdp_updates,
            "ignition_accumulator": bc.ignition_accumulator,
            "ignition_threshold": bc.ignition_threshold,
            "prediction_error": bc.last_prediction_error,
            "workspace": bc.workspace,
            "top_depolarized": top_assemblies,
        })
    }

    pub fn history_json(&self) -> Value {
        let st = self.state.lock().unwrap();
        json!({
            "chat_log": st.chat_log,
            "inner_stream": st.inner_stream,
            "episodes_count": st.episodes.len(),
        })
    }

    pub fn recent_pairs(&self, max_pairs: usize) -> Vec<(String, String)> {
        let st = self.state.lock().unwrap();
        let start = st.chat_log.len().saturating_sub(max_pairs);
        st.chat_log[start..]
            .iter()
            .map(|r| (r.user.clone(), r.assistant.clone()))
            .collect()
    }

    pub fn clear_active_chat(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.chat_log.clear();
        }
        self.save_state();
    }

    /// Encode sensory user input into `HumanBrainCore` (`Hippocampus` + `SpikingCortex`) BEFORE Broca speaks!
    pub fn sense_user_input(&self, user_msg: &str) {
        let pred_err = {
            let brain_guard = self.brain.lock().unwrap();
            let mut st = self.state.lock().unwrap();
            let (pe, _) = st.brain_core.receive_sensory_input(user_msg, &brain_guard, 0.0, 0.0);
            // Hippocampal prediction error gently nudges alertness (LC noradrenaline) immediately
            if pe > 0.45 {
                st.somatic.chem.noradrenaline = (st.somatic.chem.noradrenaline + 0.08 * (pe - 0.45)).min(0.95);
                st.somatic.recompute_symptoms();
            }
            pe
        };
        let _ = pred_err;
    }

    /// Commit a real lived dialogue turn into Hypothalamus, SpikingCortex (STDP + valence/rupture),
    /// persistent episodes, and `RustBrain`.
    pub fn commit_lived_turn(&self, user_msg: &str, out: &LivedTurnOutcome, is_creative: bool) {
        let now = now_epoch_secs();
        let thought = if !out.inner_thought.is_empty() {
            out.inner_thought.clone()
        } else {
            out.reply.chars().take(140).collect()
        };

        let valence = (out.readout.warmth_joy + 0.6 * out.readout.curiosity_drive)
            - (out.readout.loss_pain + 0.7 * out.readout.alarm_threat + 0.6 * out.readout.friction_anger);
        let rupture = out.readout.loss_pain;

        let ep_summary = format!(
            "Собеседник сказал: «{}». Внутренний отклик: «{}».",
            user_msg.chars().take(180).collect::<String>(),
            thought.chars().take(180).collect::<String>()
        );

        let ep_idx = {
            let brain_guard = self.brain.lock().unwrap();
            let mut st = self.state.lock().unwrap();

            st.somatic.apply_lived_experience(
                &out.readout,
                &out.dynamics,
                &thought,
                "диалог",
                out.recalled_memory.as_deref(),
            );
            if is_creative {
                let _ = st.somatic.apply_eureka(0.55);
            }

            // Wire lived experience & affective charge directly into SpikingCortex assemblies & STDP synapses!
            let dopa = st.somatic.chem.dopamine;
            let _ = st.brain_core.receive_sensory_input(user_msg, &brain_guard, valence, rupture);
            st.brain_core.reinject_thought_feedback(&thought, valence, rupture, dopa);
            // Reset workspace ignition accumulator right after an active conversation turn
            st.brain_core.ignition_accumulator *= 0.25;

            let emo_ru = st.somatic.dominant.as_ru().to_string();
            let hr = st.somatic.symptoms.heart_rate_bpm;
            let intensity = (out.readout.loss_pain
                + out.readout.warmth_joy
                + out.readout.curiosity_drive
                + out.readout.alarm_threat
                + out.readout.surprisal_drive)
                .clamp(0.0, 1.0);

            st.chat_log.push(ChatTurnRecord {
                ts: now,
                user: user_msg.to_string(),
                assistant: out.reply.clone(),
                inner_thought: thought.clone(),
                emotion: emo_ru.clone(),
            });
            if st.chat_log.len() > 60 {
                let drain = st.chat_log.len() - 60;
                st.chat_log.drain(..drain);
            }

            st.inner_stream.push(InnerThoughtRecord {
                ts: now,
                source: "диалог".to_string(),
                thought: thought.clone(),
                emotion: emo_ru.clone(),
                heart_rate: hr,
                entropy: out.dynamics.mean_entropy,
                surprisal: out.dynamics.mean_surprisal,
            });
            if st.inner_stream.len() > 40 {
                let drain = st.inner_stream.len() - 40;
                st.inner_stream.drain(..drain);
            }

            st.episodes.push(LivedEpisode {
                ts: now,
                summary: ep_summary.clone(),
                emotion: emo_ru,
                intensity,
            });
            if st.episodes.len() > 200 {
                let drain = st.episodes.len() - 200;
                st.episodes.drain(..drain);
            }
            st.episodes.len()
        };

        if let Ok(mut b) = self.brain.lock() {
            b.ingest(&format!("lived_ep_{ep_idx}_{now}"), &ep_summary);
        }
        self.save_state();
    }

    /// Spawn the continuous closed-loop human brain threads:
    /// 1) `human-brain-10hz`: 10 Hz (`100 ms`) LIF SpikingCortex + STDP + Thalamus + 10 Hz Hypothalamic Body ODEs (0% GPU).
    /// 2) `broca-ignition-worker`: Sleeps passively on `Condvar` — wakes ONLY when `Thalamus` fires a real
    ///    `GlobalIgnitionEvent`, verbalizes via raw `/completion` (NO user prompt!), and closes the loop back into SpikingCortex!
    pub fn spawn_living_loops(self: &Arc<Self>) -> Vec<JoinHandle<()>> {
        let mut handles = Vec::new();

        // Thread 1: Continuous 10 Hz Real-Time Spiking Brain + Autonomic Body Loop (ZERO wall-clock thought timers!)
        let m1 = Arc::clone(self);
        handles.push(thread::spawn(move || {
            while !m1.shutdown.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(100));
                if m1.shutdown.load(Ordering::Relaxed) {
                    break;
                }
                let maybe_ignition = {
                    let Ok(mut st) = m1.state.lock() else { continue };
                    st.somatic.tick_realtime(0.1);
                    let som_snap = st.somatic.clone();
                    let rep = st.brain_core.step_neural_tick(0.1, &som_snap);

                    // Bottom-up neural firing feedback: spiking emotionally charged/ruptured assemblies
                    // physically sustain cortisol/dopamine in real time WITHOUT calling Broca!
                    if rep.spikes_fired > 0 {
                        let mean_val: f32 = st
                            .brain_core
                            .workspace
                            .iter()
                            .take(3)
                            .map(|w| w.emotional_charge)
                            .sum::<f32>()
                            / (st.brain_core.workspace.len().min(3).max(1) as f32);
                        if mean_val < -0.25 {
                            st.somatic.chem.cortisol = (st.somatic.chem.cortisol + 0.014 * (-mean_val)).min(0.99);
                            st.somatic.chem.noradrenaline = (st.somatic.chem.noradrenaline + 0.012 * (-mean_val)).min(0.98);
                            st.somatic.recompute_symptoms();
                        } else if mean_val > 0.25 {
                            st.somatic.chem.dopamine = (st.somatic.chem.dopamine + 0.010 * mean_val).min(0.98);
                            st.somatic.recompute_symptoms();
                        }
                    }
                    rep.ignition
                };

                if let Some(ign) = maybe_ignition {
                    if m1.qwen.is_some() && !m1.user_waiting.load(Ordering::Relaxed) {
                        let (lock, cvar) = &m1.ignition_signal;
                        if let Ok(mut slot) = lock.lock() {
                            *slot = Some(ign);
                            cvar.notify_one();
                        }
                    }
                }
            }
        }));

        // Thread 2: Event-Driven Broca Verbalization Worker (wakes ONLY on real Thalamic GlobalIgnition!)
        if self.qwen.is_some() {
            let m2 = Arc::clone(self);
            handles.push(thread::spawn(move || {
                let (lock, cvar) = &m2.ignition_signal;
                loop {
                    let ignition = {
                        let mut guard = lock.lock().unwrap();
                        while guard.is_none() && !m2.shutdown.load(Ordering::Relaxed) {
                            guard = cvar.wait(guard).unwrap();
                        }
                        if m2.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        guard.take()
                    };
                    let Some(ign) = ignition else { continue };
                    if m2.shutdown.load(Ordering::Relaxed) || m2.user_waiting.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Ok(_llm_guard) = m2.llm_gate.try_lock() else {
                        continue;
                    };
                    if m2.shutdown.load(Ordering::Relaxed) || m2.user_waiting.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Some(qb) = &m2.qwen else { continue };
                    let som_snap = m2.state.lock().unwrap().somatic.clone();

                    if let Ok((thought, dynamics, readout)) = qb.verbalize_global_ignition(&ign, &som_snap) {
                        if !thought.is_empty() && !m2.shutdown.load(Ordering::Relaxed) {
                            let ts = now_epoch_secs();
                            let valence = (readout.warmth_joy + 0.5 * readout.curiosity_drive)
                                - (readout.loss_pain + 0.6 * readout.alarm_threat);
                            let (emo, hr) = {
                                let mut st = m2.state.lock().unwrap();
                                st.somatic.apply_lived_experience(&readout, &dynamics, &thought, "вспышка", None);
                                let dopa = st.somatic.chem.dopamine;
                                // Closed thalamocortical loop: feed Broca's continuation back as spikes + STDP!
                                st.brain_core.reinject_thought_feedback(&thought, valence, readout.loss_pain, dopa);
                                let emo = st.somatic.dominant.as_ru().to_string();
                                let hr = st.somatic.symptoms.heart_rate_bpm;
                                st.inner_stream.push(InnerThoughtRecord {
                                    ts,
                                    source: "вспышка".to_string(),
                                    thought: thought.clone(),
                                    emotion: emo.clone(),
                                    heart_rate: hr,
                                    entropy: dynamics.mean_entropy,
                                    surprisal: dynamics.mean_surprisal,
                                });
                                if st.inner_stream.len() > 40 {
                                    let drain = st.inner_stream.len() - 40;
                                    st.inner_stream.drain(..drain);
                                }
                                (emo, hr)
                            };
                            if let Ok(mut b) = m2.brain.lock() {
                                b.ingest(&format!("lived_thought_{ts}"), &thought);
                            }
                            m2.save_state();
                            println!(
                                "[Thalamus Ignition • {:?} | E={:.2}>={:.2} | {emo}, {:.0} уд/м] {thought}",
                                ign.ignited_labels, ign.workspace_energy, ign.threshold_crossed, hr
                            );
                        }
                    }
                }
            }));
        }

        handles
    }
}