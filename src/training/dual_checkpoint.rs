//! Atomic Dual-Checkpoint synchronizing DualWeightLM (W_slow + W_fast), EndocrineCore, RustBrain, and EWC (Invariant #6).

use crate::memory::brain_bridge::BrainBridge;
use crate::memory::endocrine::{EndocrineCore, EndocrineSnapshot};
use crate::model::dual_weight_lm::DualWeightLM;
use crate::training::ewc::EWCState;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static CKPT_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct CheckpointRecord {
    pub checkpoint_id: String,
    pub path: PathBuf,
    pub created_at: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DualCheckpointPayload {
    checkpoint_id: String,
    created_at: f64,
    model: DualWeightLM,
    fast_weights: BTreeMap<usize, Vec<f32>>,
    endocrine: EndocrineSnapshot,
    rust_brain_json: String,
    ewc: EWCState,
    metadata: BTreeMap<String, String>,
}

pub struct DualCheckpointManager {
    pub checkpoint_dir: PathBuf,
    pub keep_in_memory: usize,
    mem_cache: HashMap<String, DualCheckpointPayload>,
    mem_order: VecDeque<String>,
}

impl DualCheckpointManager {
    pub fn new(checkpoint_dir: impl AsRef<Path>, keep_in_memory: usize) -> Result<Self, String> {
        let dir = checkpoint_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| format!("create checkpoint dir failed: {e}"))?;
        Ok(Self {
            checkpoint_dir: dir,
            keep_in_memory,
            mem_cache: HashMap::new(),
            mem_order: VecDeque::new(),
        })
    }

    pub fn checkpoint_path(&self, checkpoint_id: &str) -> PathBuf {
        self.checkpoint_dir.join(format!("dual_ckpt_{checkpoint_id}.bin"))
    }

    pub fn save(
        &mut self,
        model: &DualWeightLM,
        endocrine: &EndocrineCore,
        brain: &BrainBridge,
        ewc: &EWCState,
        checkpoint_id: Option<&str>,
        metadata: BTreeMap<String, String>,
    ) -> Result<CheckpointRecord, String> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let seq = CKPT_SEQ.fetch_add(1, Ordering::Relaxed);
        let cid = checkpoint_id
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("{}_{:04}", now as u64, seq));

        let payload = DualCheckpointPayload {
            checkpoint_id: cid.clone(),
            created_at: now,
            model: model.clone(),
            fast_weights: model.fast_weight_state(),
            endocrine: endocrine.snapshot(),
            rust_brain_json: brain.snapshot()?,
            ewc: ewc.clone(),
            metadata,
        };

        let path = self.checkpoint_path(&cid);
        let tmp = path.with_extension("bin.tmp");
        let encoded = bincode::serialize(&payload).map_err(|e| format!("bincode save error: {e}"))?;
        fs::write(&tmp, encoded).map_err(|e| format!("write tmp checkpoint failed: {e}"))?;
        fs::rename(&tmp, &path).map_err(|e| format!("atomic rename checkpoint failed: {e}"))?;

        if self.keep_in_memory > 0 {
            self.mem_cache.insert(cid.clone(), payload);
            self.mem_order.retain(|x| x != &cid);
            self.mem_order.push_back(cid.clone());
            while self.mem_order.len() > self.keep_in_memory {
                if let Some(old) = self.mem_order.pop_front() {
                    self.mem_cache.remove(&old);
                }
            }
        }

        Ok(CheckpointRecord {
            checkpoint_id: cid,
            path,
            created_at: now,
        })
    }

    fn load_payload(&self, checkpoint_id: &str) -> Result<DualCheckpointPayload, String> {
        if let Some(p) = self.mem_cache.get(checkpoint_id) {
            return Ok(p.clone());
        }
        let path = self.checkpoint_path(checkpoint_id);
        let bytes = fs::read(&path)
            .map_err(|e| format!("Dual checkpoint '{checkpoint_id}' not found at {}: {e}", path.display()))?;
        bincode::deserialize(&bytes).map_err(|e| format!("Corrupted checkpoint '{checkpoint_id}': {e}"))
    }

    /// Atomically restore DualWeightLM (W_slow + W_fast), EndocrineCore, RustBrain, and EWC.
    pub fn restore(
        &self,
        checkpoint_id: &str,
        model: &mut DualWeightLM,
        endocrine: &mut EndocrineCore,
        brain: &mut BrainBridge,
        ewc: &mut EWCState,
    ) -> Result<BTreeMap<String, String>, String> {
        let payload = self.load_payload(checkpoint_id)?;
        // Validate RustBrain restore before mutating the other components
        let mut restored_brain = brain.clone();
        restored_brain.restore(&payload.rust_brain_json)?;

        *brain = restored_brain;
        endocrine.restore(&payload.endocrine);
        *ewc = payload.ewc;
        *model = payload.model;
        model.ensure_rope();
        model.load_fast_weight_state_inplace(&payload.fast_weights);
        model.clear_hebbian_traces();
        Ok(payload.metadata)
    }

    pub fn list_checkpoints(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.checkpoint_dir) {
            for e in entries.flatten() {
                if let Some(stem) = e.path().file_stem().and_then(|s| s.to_str()) {
                    if let Some(cid) = stem.strip_prefix("dual_ckpt_") {
                        out.push(cid.to_string());
                    }
                }
            }
        }
        out.sort();
        out
    }
}