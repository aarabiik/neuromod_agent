//! AffectiveMemory: Atomic persistent episodic store with prioritized replay, adaptive forgetting, and Poison Marking.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: u64,
    pub created_at: f64,
    pub last_recalled_at: f64,
    pub input_text: String,
    pub tool_trace: String,
    pub output_text: String,
    pub reward: f32,
    pub emotion: [f32; 6],
    pub novelty: f32,
    pub threat: f32,
    pub strength: f32,
    pub recall_count: u64,
    pub verified: bool,
    pub is_anchor: bool,
    pub fail_count: u32,
    pub poisoned: bool,
    pub embedding: Option<Vec<f32>>,
}

impl Episode {
    pub fn full_training_text(&self) -> String {
        let mut parts = Vec::new();
        if !self.input_text.trim().is_empty() {
            parts.push(self.input_text.trim());
        }
        if !self.tool_trace.trim().is_empty() {
            parts.push(self.tool_trace.trim());
        }
        if !self.output_text.trim().is_empty() {
            parts.push(self.output_text.trim());
        }
        parts.join("\n")
    }
}

#[derive(Debug, Clone)]
pub struct SleepBatch {
    pub new_episodes: Vec<Episode>,
    pub anchors: Vec<Episode>,
    pub new_weights: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct MemoryStats {
    pub total: usize,
    pub trainable_new: usize,
    pub anchors: usize,
    pub poisoned: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedStore {
    next_id: u64,
    episodes: BTreeMap<u64, Episode>,
}

pub struct AffectiveMemory {
    store_path: Option<PathBuf>,
    next_id: u64,
    episodes: BTreeMap<u64, Episode>,
    pub w_novelty: f32,
    pub w_threat: f32,
    pub w_reward: f32,
    pub priority_eps: f32,
    pub tau_0: f64,
    pub kappa_e: f64,
    pub kappa_r: f64,
    pub min_strength: f32,
}

impl AffectiveMemory {
    pub fn in_memory() -> Self {
        Self::with_params(None, 3600.0, 0.05)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref().to_path_buf();
        if let Some(par) = p.parent() {
            fs::create_dir_all(par).map_err(|e| format!("Failed creating memory dir: {e}"))?;
        }
        let mut mem = Self::with_params(Some(p.clone()), 3600.0, 0.05);
        if p.exists() {
            let bytes = fs::read(&p).map_err(|e| format!("Failed reading memory store: {e}"))?;
            let loaded: PersistedStore =
                bincode::deserialize(&bytes).map_err(|e| format!("Corrupted memory store: {e}"))?;
            mem.next_id = loaded.next_id;
            mem.episodes = loaded.episodes;
        }
        Ok(mem)
    }

    pub fn with_params(store_path: Option<PathBuf>, tau_0: f64, min_strength: f32) -> Self {
        Self {
            store_path,
            next_id: 1,
            episodes: BTreeMap::new(),
            w_novelty: 1.0,
            w_threat: 1.2,
            w_reward: 1.5,
            priority_eps: 0.05,
            tau_0,
            kappa_e: 2.0,
            kappa_r: 0.5,
            min_strength,
        }
    }

    fn flush(&self) -> Result<(), String> {
        let Some(p) = &self.store_path else { return Ok(()); };
        let snap = PersistedStore {
            next_id: self.next_id,
            episodes: self.episodes.clone(),
        };
        let bytes = bincode::serialize(&snap).map_err(|e| e.to_string())?;
        let tmp = p.with_extension("mem.tmp");
        fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
        fs::rename(&tmp, p).map_err(|e| e.to_string())
    }

    pub fn compute_priority(&self, ep: &Episode) -> f32 {
        if !ep.verified || ep.poisoned {
            return 0.0;
        }
        let salience = self.w_novelty * ep.novelty.max(0.0)
            + self.w_threat * ep.threat.max(0.0)
            + self.w_reward * ep.reward.abs()
            + self.priority_eps;
        salience * ep.strength * 0.5f32.powi(ep.fail_count as i32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_episode(
        &mut self,
        input_text: impl Into<String>,
        tool_trace: impl Into<String>,
        output_text: impl Into<String>,
        reward: f32,
        emotion: [f32; 6],
        verified: bool,
        is_anchor: bool,
        strength: f32,
        embedding: Option<Vec<f32>>,
    ) -> u64 {
        let ts = unix_now_secs();
        let id = self.next_id;
        self.next_id += 1;
        let ep = Episode {
            id,
            created_at: ts,
            last_recalled_at: ts,
            input_text: input_text.into(),
            tool_trace: tool_trace.into(),
            output_text: output_text.into(),
            reward,
            emotion,
            novelty: emotion[3],
            threat: emotion[4],
            strength,
            recall_count: 0,
            verified: verified || is_anchor,
            is_anchor,
            fail_count: 0,
            poisoned: false,
            embedding,
        };
        self.episodes.insert(id, ep);
        let _ = self.flush();
        id
    }

    pub fn get_episode(&self, id: u64) -> Option<&Episode> {
        self.episodes.get(&id)
    }

    pub fn count_stats(&self) -> MemoryStats {
        let mut s = MemoryStats::default();
        s.total = self.episodes.len();
        for ep in self.episodes.values() {
            if ep.is_anchor {
                s.anchors += 1;
            } else if ep.verified && !ep.poisoned {
                s.trainable_new += 1;
            }
            if ep.poisoned {
                s.poisoned += 1;
            }
        }
        s
    }

    /// Prioritized sampling: strictly `verified && !poisoned && !is_anchor` + 25-30% golden anchors.
    pub fn sample_sleep_batch(&mut self, batch_size: usize, anchor_ratio: f32, seed: u64) -> SleepBatch {
        let mut rng = StdRng::seed_from_u64(seed);
        let ts = unix_now_secs();
        let n_anc_target = if batch_size > 1 {
            ((batch_size as f32) * anchor_ratio).round().max(1.0) as usize
        } else {
            0
        };
        let n_new_target = batch_size.saturating_sub(n_anc_target).max(1);

        // Hard Invariant #4: ONLY verified && !poisoned && !is_anchor
        let mut pool: Vec<(u64, f32)> = self
            .episodes
            .values()
            .filter(|e| e.verified && !e.poisoned && !e.is_anchor)
            .map(|e| (e.id, self.compute_priority(e)))
            .filter(|&(_, p)| p > 0.0)
            .collect();

        let mut selected_new_ids = Vec::new();
        let mut selected_weights = Vec::new();
        let k_new = n_new_target.min(pool.len());
        for _ in 0..k_new {
            let sum: f32 = pool.iter().map(|x| x.1).sum();
            if sum <= 0.0 {
                break;
            }
            let draw = rng.gen::<f32>() * sum;
            let mut acc = 0.0f32;
            let mut pick = pool.len() - 1;
            for (i, &(_, p)) in pool.iter().enumerate() {
                acc += p;
                if acc >= draw {
                    pick = i;
                    break;
                }
            }
            let (eid, w) = pool.remove(pick);
            selected_new_ids.push(eid);
            selected_weights.push(w);
        }

        let mut anchor_pool: Vec<u64> = self
            .episodes
            .values()
            .filter(|e| e.is_anchor)
            .map(|e| e.id)
            .collect();
        let mut selected_anc_ids = Vec::new();
        let k_anc = n_anc_target.min(anchor_pool.len());
        for _ in 0..k_anc {
            let pick = rng.gen_range(0..anchor_pool.len());
            selected_anc_ids.push(anchor_pool.remove(pick));
        }

        let mut new_episodes = Vec::with_capacity(selected_new_ids.len());
        for eid in selected_new_ids {
            if let Some(ep) = self.episodes.get_mut(&eid) {
                ep.recall_count += 1;
                ep.last_recalled_at = ts;
                new_episodes.push(ep.clone());
            }
        }
        let mut anchors = Vec::with_capacity(selected_anc_ids.len());
        for eid in selected_anc_ids {
            if let Some(ep) = self.episodes.get_mut(&eid) {
                ep.recall_count += 1;
                ep.last_recalled_at = ts;
                anchors.push(ep.clone());
            }
        }
        let _ = self.flush();
        SleepBatch { new_episodes, anchors, new_weights: selected_weights }
    }

    /// Hard Invariant #5 (Poison Marking): fail_count += 1; fail_count >= 2 => poisoned = true (anchors immune).
    pub fn mark_rollback_penalty(&mut self, episode_ids: &[u64]) -> Vec<u64> {
        let mut poisoned_now = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for &eid in episode_ids {
            if !seen.insert(eid) {
                continue;
            }
            if let Some(ep) = self.episodes.get_mut(&eid) {
                if ep.is_anchor {
                    continue;
                }
                ep.fail_count += 1;
                if ep.fail_count >= 2 {
                    ep.poisoned = true;
                    poisoned_now.push(eid);
                }
            }
        }
        let _ = self.flush();
        poisoned_now
    }

    /// Adaptive forgetting curve; anchors never decay or delete.
    pub fn apply_decay(&mut self, dt_override: Option<f64>) -> (usize, usize) {
        let now = unix_now_secs();
        let mut to_delete = Vec::new();
        let mut kept = 0usize;

        for (&eid, ep) in self.episodes.iter_mut() {
            if ep.is_anchor {
                kept += 1;
                continue;
            }
            let dt = dt_override.unwrap_or_else(|| (now - ep.last_recalled_at).max(0.0)).max(0.0);
            // Hard Invariant #9: lower-bound emotions at 0.0
            let emo_salience = (ep.novelty as f64).max(ep.threat as f64).max(0.0);
            let tau_eff = (self.tau_0
                * (1.0 + self.kappa_e * emo_salience + self.kappa_r * (1.0 + ep.recall_count as f64).ln()))
            .max(1e-6);
            let s_new = (ep.strength as f64) * (-dt / tau_eff).exp();
            if (s_new as f32) < self.min_strength {
                to_delete.push(eid);
            } else {
                ep.strength = s_new as f32;
                kept += 1;
            }
        }
        let deleted = to_delete.len();
        for eid in to_delete {
            self.episodes.remove(&eid);
        }
        let _ = self.flush();
        (kept, deleted)
    }
}