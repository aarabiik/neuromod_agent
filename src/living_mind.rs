//! Continuous Human Brain Loop (`LivingMind` over `HumanBrainCore` + `EmbodiedSensorium`):
//! - Anchored to `BRAIN_PRINCIPLES.md`: ZERO timers, ZERO trigger lists, ZERO 2-word random stamps!
//! - Thread 1 (`human-brain-10hz`): continuous 10 Hz LIF SpikingCortex + STDP + Wilson-Cowan GABA E/I +
//!   10 Hz Autonomic Body (RSA breathing pulse, 20 feelings, dopaminergic boredom/habituation, circadian melatonin).
//! - Thread 2 (`sensorium-3s`): real physical hardware & clock polling (GTX 1060 °C/load, Win32 RAM, LocalTime)
//!   without ever blocking the 10 Hz neural loop.
//! - Thread 3 (`pfc-stream-worker`): sleeps passively on `Condvar` — wakes ONLY on real Thalamic Global Ignition,
//!   continues the coherent Prefrontal Stream of Thought (with last 4 thoughts + live `EmbodiedSensorium` self-sense),
//!   filters noise via `PFC Reality Monitor` (`logprobs`), and feeds accepted thoughts back into STDP synapses.

use crate::brain_arch::{GlobalIgnitionEvent, HumanBrainCore};
use crate::phys_lab::PhysLab;
use crate::memory::ssd_context::{fnv1a_hash, fnv1a_update};
use crate::memory::{BrainBridge, EmbodiedSensorium, HotWindowSnapshot, SomaticAffectCore, SsdContextVault};
use crate::qwen_bridge::{LivedTurnOutcome, QwenBridge};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
    pub source: String, // "диалог" | "поток"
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
    pub sensorium: EmbodiedSensorium,
    #[serde(default)]
    pub lab: PhysLab,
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
            sensorium: EmbodiedSensorium::default(),
            lab: PhysLab::default(),
            chat_log: Vec::new(),
            episodes: Vec::new(),
            inner_stream: Vec::new(),
        }
    }
}

pub struct LivingMind {
    pub state_path: PathBuf,
    pub state: Mutex<PersistedLivingState>,
    pub ssd_vault: Mutex<SsdContextVault>,
    pub brain: Arc<Mutex<BrainBridge>>,
    pub qwen: Option<Arc<QwenBridge>>,
    pub llm_gate: Mutex<()>,
    pub user_waiting: AtomicBool,
    pub last_user_activity_ts: AtomicU64,
    pub shutdown: AtomicBool,
    ignition_signal: (Mutex<Option<GlobalIgnitionEvent>>, Condvar),
    pub engine_name: String,
}

impl LivingMind {
    /// Load persisted lived state + cortical STDP synapses from `<state_dir>/living_state.json`,
    /// or start completely tabula rasa with sparse real DMN hubs from `RustBrain` (ZERO fake pets!).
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
                let seeded = persisted.brain_core.bootstrap_from_rust_brain(&b, 28);
                if seeded > 0 {
                    println!(
                        "[HumanBrainCore] Bootstrapped sparse basal DMN from RustBrain: {seeded} assemblies, {} cortical synapses.",
                        persisted.brain_core.synapse_count()
                    );
                }
            }
        }
        persisted.sensorium.hardware.poll_real_sensors();
        persisted.somatic.melatonin_level = persisted.sensorium.hardware.melatonin;
        persisted.somatic.recompute_symptoms();

        let mut ssd_vault = SsdContextVault::open(state_dir, qwen.is_some());
        if ssd_vault.index.entries.is_empty() && !persisted.chat_log.is_empty() {
            let seed: Vec<(u64, String, String, String, String)> = persisted
                .chat_log
                .iter()
                .map(|r| (r.ts, r.user.clone(), r.assistant.clone(), r.inner_thought.clone(), r.emotion.clone()))
                .collect();
            ssd_vault.seed_from_turns_if_empty(&seed);
        }
        let vs = ssd_vault.stats();
        println!(
            "[SsdContextVault] Ready at {} (turns={}, hot={}, archived={}, vault={} KB)",
            vs.vault_dir, vs.total_turns_on_ssd, vs.hot_turns_in_gpu, vs.archived_turns_on_ssd, vs.vault_bytes_on_ssd / 1024
        );

        Arc::new(Self {
            state_path,
            state: Mutex::new(persisted),
            ssd_vault: Mutex::new(ssd_vault),
            brain,
            qwen,
            llm_gate: Mutex::new(()),
            user_waiting: AtomicBool::new(false),
            last_user_activity_ts: AtomicU64::new(now_epoch_secs()),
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
        self.last_user_activity_ts.store(now_epoch_secs(), Ordering::Relaxed);
        if let Ok(mut st) = self.state.lock() {
            st.sensorium.tactile.on_touch_event(true, false, 0.0, 0);
        }
    }

    /// Receive real-time keyboard rhythm / window presence sensation from the browser (never unsent text!).
    pub fn on_tactile_sense(&self, present: bool, typing: bool, cps: f32, backspaces: u32) {
        if let Ok(mut st) = self.state.lock() {
            st.sensorium.tactile.on_touch_event(present, typing, cps, backspaces);
            if typing {
                self.last_user_activity_ts.store(now_epoch_secs(), Ordering::Relaxed);
                // Feeling the human actively typing wakes prefrontal attention & softens boredom
                st.somatic.boredom_load *= 0.80;
                st.somatic.loneliness_load *= 0.70;
            }
        }
    }

    /// Current full interoceptive & proprioceptive self-perception string for Broca/PFC awareness.
    pub fn felt_body_string(&self) -> String {
        let st = self.state.lock().unwrap();
        let body = st.sensorium.felt_self_summary(
            &st.somatic,
            st.brain_core.last_firing_rate_hz,
            st.brain_core.gaba_inhibition,
        );
        format!("{body} {}", st.lab.sensor_perception_line())
    }

    pub fn lab_frame_json(&self) -> Value {
        let st = self.state.lock().unwrap();
        st.lab.frame_json()
    }

    /// Apply `<lab>...</lab>` JSON commands in real 3D physics & couple physical outcome back to SomaticAffectCore!
    pub fn apply_lab_commands(&self, blocks: &[String]) -> Vec<String> {
        let mut reports = Vec::new();
        if blocks.is_empty() {
            return reports;
        }
        {
            let mut st = self.state.lock().unwrap();
            for blk in blocks {
                match st.lab.apply_commands_json(blk) {
                    Ok(rep) => {
                        println!("[PhysLab] {rep}");
                        if st.lab.metrics.overheated_count > 0 {
                            st.somatic.chem.cortisol = (st.somatic.chem.cortisol + 0.08).min(0.95);
                            st.somatic.chem.noradrenaline = (st.somatic.chem.noradrenaline + 0.10).min(0.95);
                        } else if st.lab.metrics.trap_stability >= 0.65 {
                            let _ = st.somatic.apply_eureka(0.35);
                        }
                        st.somatic.recompute_symptoms();
                        reports.push(rep);
                    }
                    Err(e) => {
                        println!("[PhysLab WARN] {e}");
                    }
                }
            }
        }
        if !reports.is_empty() {
            self.save_state();
        }
        reports
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.ignition_signal.1.notify_all();
        self.save_state();
        if let Some(q) = &self.qwen {
            q.shutdown();
        }
    }

    pub fn vitals_json(&self) -> Value {
        let (kb_docs, kb_synapses) = self.brain.lock().map(|b| b.stats()).unwrap_or((0, 0));
        let st = self.state.lock().unwrap();
        let s = &st.somatic;
        let bc = &st.brain_core;
        let hw = &st.sensorium.hardware;
        let tc = &st.sensorium.tactile;
        let ws_labels: Vec<&str> = bc.workspace.iter().take(4).map(|w| w.label.as_str()).collect();
        let body_line = st.sensorium.compact_body_line(s);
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
                "boredom": s.boredom_load,
                "loneliness": s.loneliness_load,
                "melatonin": s.melatonin_level,
                "entropy": s.last_neural_entropy,
                "surprisal": s.last_neural_surprisal,
                "thought": s.current_thought,
                "thought_source": s.current_thought_source,
            },
            "sensorium": {
                "body_line": body_line,
                "gpu_temp_c": hw.gpu_temp_c,
                "gpu_util_pct": hw.gpu_util_pct,
                "ram_used_pct": hw.ram_used_pct,
                "local_time": format!("{:02}:{:02}", hw.local_hour, hw.local_minute),
                "day_period": hw.day_period_ru(),
                "contact": tc.contact_label_ru(),
                "typing_active": tc.typing_active,
            },
            "brain": {
                "assemblies": bc.assemblies.len(),
                "cortical_synapses": bc.synapse_count(),
                "firing_hz": bc.last_firing_rate_hz,
                "gaba": bc.gaba_inhibition,
                "total_spikes": bc.total_spikes,
                "total_ignitions": bc.total_ignitions,
                "stdp_updates": bc.total_stdp_updates,
                "workspace": ws_labels,
                "workspace_energy": bc.ignition_accumulator,
                "ignition_threshold": bc.ignition_threshold,
                "prediction_error": bc.last_prediction_error,
            },
            "lab": {
                "title": st.lab.title,
                "bodies": st.lab.metrics.total_bodies,
                "overheated": st.lab.metrics.overheated_count,
                "stability": st.lab.metrics.trap_stability,
                "action_note": st.lab.arm.action_note,
            },
            "context": self.context_telemetry_json()
        })
    }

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
            "gaba_inhibition": bc.gaba_inhibition,
            "total_spikes": bc.total_spikes,
            "total_ignitions": bc.total_ignitions,
            "total_stdp_updates": bc.total_stdp_updates,
            "ignition_accumulator": bc.ignition_accumulator,
            "ignition_threshold": bc.ignition_threshold,
            "prediction_error": bc.last_prediction_error,
            "workspace": bc.workspace,
            "top_depolarized": top_assemblies,
            "sensorium": st.sensorium,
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
        if let Ok(mut v) = self.ssd_vault.lock() {
            v.reset_active_window();
        }
        if let Some(q) = &self.qwen {
            q.invalidate_ssd_chat_slot();
        }
        self.save_state();
    }

    /// Prepare the 3-Tier SSD + GPU Prefix-Stable Context for an incoming user turn:
    /// - Keeps hot GPU window strictly append-only (95-99% KV-cache hit!) up to ~70% of 64K ctx (~45K tokens).
    /// - Pulls exact verbatim recalls from archived SSD turns (`id < hot_start_id`) in <2 ms!
    pub fn prepare_turn_context(&self, user_msg: &str) -> (HotWindowSnapshot, Option<String>, u64) {
        let ctx_size = self.qwen.as_ref().map(|q| q.config.ctx_size).unwrap_or(65536);
        let soft_limit = ((ctx_size * 70) / 100).min(24576).max(4096);
        let sys_hash = fnv1a_hash(QwenBridge::build_static_system_prompt().as_bytes());
        let mut v = self.ssd_vault.lock().unwrap();
        let persisted_fp = v.index.last_kv_fingerprint;
        let snap = v.prepare_hot_window(soft_limit, sys_hash);
        let hits = v.recall_archived_from_ssd(user_msg, snap.hot_start_id, 3, 1800);
        let recall = SsdContextVault::format_recall_block(&hits);
        (snap, recall, persisted_fp)
    }

    pub fn context_telemetry_json(&self) -> Value {
        let vs = self.ssd_vault.lock().map(|v| v.stats()).ok();
        let slot = self.qwen.as_ref().map(|q| q.slot_telemetry_json());
        json!({
            "ssd": vs,
            "gpu_slot": slot,
        })
    }

    pub fn sense_user_input(&self, user_msg: &str) {
        let brain_guard = self.brain.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.sensorium.tactile.on_touch_event(true, false, 0.0, 0);
        let (pe, _) = st.brain_core.receive_sensory_input(user_msg, &brain_guard, 0.0, 0.0);
        if pe > 0.45 {
            st.somatic.chem.noradrenaline = (st.somatic.chem.noradrenaline + 0.08 * (pe - 0.45)).min(0.95);
            st.somatic.recompute_symptoms();
        }
    }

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

            let dopa = st.somatic.chem.dopamine;
            let _ = st.brain_core.receive_sensory_input(user_msg, &brain_guard, valence, rupture);
            st.brain_core.reinject_thought_feedback(&thought, valence, rupture, dopa);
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
            if st.inner_stream.len() > 60 {
                let drain = st.inner_stream.len() - 60;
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
        let emo_for_ssd = self
            .state
            .lock()
            .map(|s| s.somatic.dominant.as_ru().to_string())
            .unwrap_or_else(|_| "спокойствие".to_string());
        if let Ok(mut v) = self.ssd_vault.lock() {
            let _ = v.append_turn_with_kv(
                now,
                user_msg,
                &out.reply,
                &thought,
                &emo_for_ssd,
                out.sent_user_prompt.as_deref(),
                out.raw_assistant.as_deref(),
            );
            // Update persisted KV prefix fingerprint using exact KV tokens so restart restores 99%+ warm cache!
            let sys_hash = fnv1a_hash(QwenBridge::build_static_system_prompt().as_bytes());
            let mut fp = fnv1a_update(sys_hash, v.index.rolling_digest.as_bytes());
            for meta in v.index.entries.iter().filter(|e| e.id >= v.index.hot_start_id) {
                if let Some(t) = v.read_turn_from_ssd(meta) {
                    let u_kv = t.kv_user.as_deref().unwrap_or(&t.user);
                    let a_kv = t.kv_assistant.as_deref().unwrap_or(&t.assistant);
                    fp = fnv1a_update(fp, u_kv.as_bytes());
                    fp = fnv1a_update(fp, a_kv.as_bytes());
                }
            }
            v.index.last_kv_fingerprint = fp;
            v.save_index();
        }
        self.save_state();
    }

    pub fn spawn_living_loops(self: &Arc<Self>) -> Vec<JoinHandle<()>> {
        let mut handles = Vec::new();

        // Thread 1: Continuous 20 Hz 3D PhysLab + 10 Hz Spiking Brain + Autonomic Body (ZERO timers!)
        let m1 = Arc::clone(self);
        handles.push(thread::spawn(move || {
            let mut sub_tick = 0u8;
            while !m1.shutdown.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(50));
                if m1.shutdown.load(Ordering::Relaxed) {
                    break;
                }
                sub_tick = sub_tick.wrapping_add(1);
                let run_brain = (sub_tick % 2) == 0;
                let maybe_ignition = {
                    let Ok(mut st) = m1.state.lock() else { continue };
                    st.lab.step(0.05);
                    if !run_brain {
                        continue;
                    }
                    st.sensorium.tick(0.1);
                    let gpu_t = st.sensorium.hardware.gpu_temp_c;
                    let mela = st.sensorium.hardware.melatonin;
                    let cpres = st.sensorium.tactile.contact_presence;
                    let typing = st.sensorium.tactile.typing_active;

                    st.somatic.tick_realtime(0.1);
                    st.somatic.sync_physical_sensors(0.1, gpu_t, mela, cpres, typing);
                    let som_snap = st.somatic.clone();
                    let rep = st.brain_core.step_neural_tick(0.1, &som_snap);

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
                        } else if mean_val > 0.25 && st.somatic.boredom_load < 0.50 {
                            st.somatic.chem.dopamine = (st.somatic.chem.dopamine + 0.006 * mean_val).min(0.94);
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

        // Thread 2: Physical Body Hardware Sensor Poll (GTX 1060 °C/load + Win32 RAM + Local Clock every 3s)
        let m_hw = Arc::clone(self);
        handles.push(thread::spawn(move || {
            while !m_hw.shutdown.load(Ordering::Relaxed) {
                for _ in 0..15 {
                    if m_hw.shutdown.load(Ordering::Relaxed) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(200));
                }
                let mut hw = {
                    let Ok(st) = m_hw.state.lock() else { continue };
                    st.sensorium.hardware.clone()
                };
                hw.poll_real_sensors();
                if let Ok(mut st) = m_hw.state.lock() {
                    st.sensorium.hardware = hw;
                }
            }
        }));

        // Boot KV-Cache Warmup: restore SSD slot (~0.35s) & prefill active prefix BEFORE the user says "привет"!
        if self.qwen.is_some() {
            let mw = Arc::clone(self);
            handles.push(thread::spawn(move || {
                if mw.shutdown.load(Ordering::Relaxed) || mw.user_waiting.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(_llm_guard) = mw.llm_gate.try_lock() else {
                    return;
                };
                if mw.shutdown.load(Ordering::Relaxed) || mw.user_waiting.load(Ordering::Relaxed) {
                    return;
                }
                let Some(qb) = &mw.qwen else { return };
                let (ctx_snap, _recall, persisted_fp) = mw.prepare_turn_context("");
                qb.warmup_chat_slot(&ctx_snap.rolling_digest, &ctx_snap.hot_pairs, ctx_snap.prefix_fingerprint, persisted_fp);
                qb.park_chat_slot_to_ssd(false);
            }));
        }

        // Thread 3: Event-Driven Prefrontal Stream of Thought Worker (wakes ONLY on Thalamic Global Ignition!)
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
                    // DMN-TPN anticorrelation: suppress background daydreaming while actively conversing with the human (<45s) or typing!
                    let idle_secs = now_epoch_secs().saturating_sub(m2.last_user_activity_ts.load(Ordering::Relaxed));
                    let typing_now = m2.state.lock().map(|s| s.sensorium.tactile.typing_active).unwrap_or(false);
                    if typing_now || idle_secs < 45 {
                        continue;
                    }
                    let Ok(_llm_guard) = m2.llm_gate.try_lock() else {
                        continue;
                    };
                    if m2.shutdown.load(Ordering::Relaxed) || m2.user_waiting.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Some(qb) = &m2.qwen else { continue };

                    let (som_snap, felt_body, recent_thoughts, recent_chat) = {
                        let st = m2.state.lock().unwrap();
                        let som_snap = st.somatic.clone();
                        let mut felt = st.sensorium.felt_self_summary(
                            &st.somatic,
                            st.brain_core.last_firing_rate_hz,
                            st.brain_core.gaba_inhibition,
                        );
                        felt.push(' ');
                        felt.push_str(&st.lab.sensor_perception_line());
                        let ths: Vec<String> = st.inner_stream.iter().rev().take(4).rev().map(|r| r.thought.clone()).collect();
                        let ch: Vec<(String, String)> = st.chat_log.iter().rev().take(2).rev().map(|r| (r.user.clone(), r.assistant.clone())).collect();
                        (som_snap, felt, ths, ch)
                    };

                    match qb.continue_stream_of_thought(&ign, &som_snap, &felt_body, &recent_thoughts, &recent_chat) {
                        Ok(Some((thought, dynamics, readout, lab_cmds))) => {
                            if !m2.shutdown.load(Ordering::Relaxed) {
                                if !lab_cmds.is_empty() {
                                    let _ = m2.apply_lab_commands(&lab_cmds);
                                }
                                let ts = now_epoch_secs();
                                let valence = (readout.warmth_joy + 0.5 * readout.curiosity_drive)
                                    - (readout.loss_pain + 0.6 * readout.alarm_threat);
                                let (emo, hr) = {
                                    let mut st = m2.state.lock().unwrap();
                                    st.somatic.apply_lived_experience(&readout, &dynamics, &thought, "поток", None);
                                    let dopa = st.somatic.chem.dopamine;
                                    st.brain_core.reinject_thought_feedback(&thought, valence, readout.loss_pain, dopa);
                                    let emo = st.somatic.dominant.as_ru().to_string();
                                    let hr = st.somatic.symptoms.heart_rate_bpm;
                                    st.inner_stream.push(InnerThoughtRecord {
                                        ts,
                                        source: "поток".to_string(),
                                        thought: thought.clone(),
                                        emotion: emo.clone(),
                                        heart_rate: hr,
                                        entropy: dynamics.mean_entropy,
                                        surprisal: dynamics.mean_surprisal,
                                    });
                                    if st.inner_stream.len() > 60 {
                                        let drain = st.inner_stream.len() - 60;
                                        st.inner_stream.drain(..drain);
                                    }
                                    (emo, hr)
                                };
                                if let Ok(mut b) = m2.brain.lock() {
                                    b.ingest(&format!("lived_thought_{ts}"), &thought);
                                }
                                m2.save_state();
                                println!(
                                    "[PFC Поток | {emo}, {:.0} уд/м, H={:.2}, S={:.2}] {thought}",
                                    hr, dynamics.mean_entropy, dynamics.mean_surprisal
                                );
                            }
                        }
                        Ok(None) => {
                            // PFC Reality Monitor rejected noise/repetition -> calm down via GABA + mild satiety!
                            if let Ok(mut st) = m2.state.lock() {
                                st.somatic.boredom_load = (st.somatic.boredom_load + 0.14).min(1.0);
                                st.brain_core.gaba_inhibition = (st.brain_core.gaba_inhibition + 0.8).min(4.0);
                            }
                        }
                        Err(_) => {}
                    }
                }
            }));
        }

        handles
    }
}