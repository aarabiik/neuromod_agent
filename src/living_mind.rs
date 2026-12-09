//! Continuous Living Mind: Real-Time 1 Hz Autonomic Physiology + Autonomous Background Inner Thought Stream +
//! Persistent Lived Episodic Memory (ZERO fake pre-seeded pets, ZERO freeze between user requests).

use crate::memory::{BrainBridge, SomaticAffectCore};
use crate::qwen_bridge::{LivedTurnOutcome, QwenBridge};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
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
    pub source: String, // "диалог" | "тишина"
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
    pub last_user_epoch: AtomicU64,
    pub last_bg_thought_epoch: AtomicU64,
    pub started_epoch: u64,
    pub engine_name: String,
}

impl LivingMind {
    /// Load persisted lived state from `<state_dir>/living_state.json`, or start from a clean tabula rasa
    /// (ZERO fake pre-seeded dogs — memories and bonds grow purely from real conversations!).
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

        // Reload real lived episodes into RustBrain so hippocampal recall spans across restarts!
        if let Ok(mut b) = brain.lock() {
            for (i, ep) in persisted.episodes.iter().enumerate() {
                let id = format!("lived_ep_{i}");
                b.ingest(&id, &ep.summary);
            }
            for (i, th) in persisted.inner_stream.iter().rev().take(12).enumerate() {
                if !th.thought.trim().is_empty() {
                    let id = format!("lived_thought_boot_{i}");
                    b.ingest(&id, &th.thought);
                }
            }
        }
        persisted.somatic.recompute_symptoms();

        let now = now_epoch_secs();
        Arc::new(Self {
            state_path,
            state: Mutex::new(persisted),
            brain,
            qwen,
            llm_gate: Mutex::new(()),
            user_waiting: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            last_user_epoch: AtomicU64::new(now),
            last_bg_thought_epoch: AtomicU64::new(now),
            started_epoch: now,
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
        self.last_user_epoch.store(now_epoch_secs(), Ordering::Relaxed);
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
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
            }
        })
    }

    /// Return recent chat history + inner thoughts for `/api/history`.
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

    /// Commit a real lived dialogue turn into somatic physiology, persistent episodes, and `RustBrain`.
    pub fn commit_lived_turn(&self, user_msg: &str, out: &LivedTurnOutcome, is_creative: bool) {
        let now = now_epoch_secs();
        let thought = if !out.inner_thought.is_empty() {
            out.inner_thought.clone()
        } else {
            out.reply.chars().take(120).collect()
        };

        let (emo_ru, hr, intensity) = {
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

            let ep_summary = format!(
                "Собеседник сказал: «{}». Внутренний отклик: «{}».",
                user_msg.chars().take(180).collect::<String>(),
                thought.chars().take(180).collect::<String>()
            );
            st.episodes.push(LivedEpisode {
                ts: now,
                summary: ep_summary.clone(),
                emotion: emo_ru.clone(),
                intensity,
            });
            if st.episodes.len() > 200 {
                let drain = st.episodes.len() - 200;
                st.episodes.drain(..drain);
            }
            let ep_idx = st.episodes.len();
            drop(st);

            if let Ok(mut b) = self.brain.lock() {
                b.ingest(&format!("lived_ep_{ep_idx}_{now}"), &ep_summary);
            }
            (emo_ru, hr, intensity)
        };
        let _ = (emo_ru, hr, intensity);
        self.touch_user_activity();
        self.save_state();
    }

    /// Spawn the two continuous living threads:
    /// 1) `autonomic-1hz`: 1 Hz breathing HRV pulse & continuous multi-minute hormone ODEs (0% GPU).
    /// 2) `inner-mind-loop`: spontaneous background inner thoughts during silence (yields immediately to user!).
    pub fn spawn_living_loops(self: &Arc<Self>) -> Vec<JoinHandle<()>> {
        let mut handles = Vec::new();

        // Thread 1: Real-time 1 Hz Autonomic Body Clock
        let m1 = Arc::clone(self);
        handles.push(thread::spawn(move || {
            let mut ticks_200ms = 0u32;
            while !m1.shutdown.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(200));
                ticks_200ms += 1;
                if ticks_200ms >= 5 {
                    ticks_200ms = 0;
                    if let Ok(mut st) = m1.state.lock() {
                        st.somatic.tick_realtime(1.0);
                    }
                }
            }
        }));

        // Thread 2: Autonomous Background Inner Thought Stream (only when Qwen4 cortex is active)
        if self.qwen.is_some() {
            let m2 = Arc::clone(self);
            handles.push(thread::spawn(move || {
                let mut cycle = 0u64;
                while !m2.shutdown.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_secs(1));
                    if m2.shutdown.load(Ordering::Relaxed) || m2.user_waiting.load(Ordering::Relaxed) {
                        continue;
                    }
                    let now = now_epoch_secs();
                    let idle = now.saturating_sub(m2.last_user_epoch.load(Ordering::Relaxed));
                    let since_bg = now.saturating_sub(m2.last_bg_thought_epoch.load(Ordering::Relaxed));
                    // Trigger a quiet inner thought after 38s of user silence, spaced at least 55s apart
                    if idle < 38 || since_bg < 55 {
                        continue;
                    }
                    let Ok(_guard) = m2.llm_gate.try_lock() else {
                        continue;
                    };
                    if m2.shutdown.load(Ordering::Relaxed) || m2.user_waiting.load(Ordering::Relaxed) {
                        continue;
                    }
                    let Some(qb) = &m2.qwen else { continue };
                    cycle += 1;

                    let (som_snap, recent, mem_seed) = {
                        let st = m2.state.lock().unwrap();
                        let som_snap = st.somatic.clone();
                        let start = st.chat_log.len().saturating_sub(3);
                        let recent: Vec<(String, String)> = st.chat_log[start..]
                            .iter()
                            .map(|r| (r.user.clone(), r.assistant.clone()))
                            .collect();
                        let query_anchor = recent
                            .last()
                            .map(|(u, _)| u.clone())
                            .or_else(|| som_snap.rumination_topic.clone())
                            .unwrap_or_else(|| "жизнь память физика".to_string());
                        drop(st);

                        let mem_seed = m2.brain.lock().ok().and_then(|b| {
                            let assoc = b.divergent_associations(
                                &query_anchor,
                                som_snap.dominant.as_ru(),
                                4201 + cycle * 79,
                                2,
                            );
                            if assoc.len() >= 2 {
                                Some(format!("{} + {}", assoc[0], assoc[1]))
                            } else {
                                None
                            }
                        });
                        (som_snap, recent, mem_seed)
                    };

                    if let Ok((thought, dynamics, readout)) =
                        qb.spontaneous_inner_thought(&som_snap, &recent, mem_seed.as_deref())
                    {
                        if !thought.is_empty() && !m2.shutdown.load(Ordering::Relaxed) {
                            let ts = now_epoch_secs();
                            m2.last_bg_thought_epoch.store(ts, Ordering::Relaxed);
                            let mut st = m2.state.lock().unwrap();
                            st.somatic.apply_lived_experience(&readout, &dynamics, &thought, "тишина", None);
                            let emo = st.somatic.dominant.as_ru().to_string();
                            let hr = st.somatic.symptoms.heart_rate_bpm;
                            st.inner_stream.push(InnerThoughtRecord {
                                ts,
                                source: "тишина".to_string(),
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
                            drop(st);

                            if let Ok(mut b) = m2.brain.lock() {
                                b.ingest(&format!("lived_thought_{ts}"), &thought);
                            }
                            m2.save_state();
                            println!(
                                "[LivingMind • тишина] ({emo}, {:.0} уд/м, H={:.2}, S={:.2}) {thought}",
                                hr, dynamics.mean_entropy, dynamics.mean_surprisal
                            );
                        }
                    } else {
                        m2.last_bg_thought_epoch.store(now_epoch_secs(), Ordering::Relaxed);
                    }
                }
            }));
        }

        handles
    }
}