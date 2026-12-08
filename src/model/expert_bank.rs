//! SSD-backed `.safetensors` Expert Bank with LRU RAM cache, task router, and zero-reallocation swap.

use crate::model::config::DualWeightConfig;
use crate::model::dual_weight_lm::DualWeightLM;
use crate::model::plastic::ExpertSlotState;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const DEFAULT_EXPERT_NAMES: &[&str] = &["default", "coding", "reasoning", "dialogue"];

/// Pure-Rust standard HuggingFace `.safetensors` writer (F32 tensors + string metadata).
pub fn write_safetensors_f32(
    path: &Path,
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    metadata: &BTreeMap<String, String>,
) -> Result<(), String> {
    let mut header_map = Map::new();
    let mut meta_obj = Map::new();
    for (k, v) in metadata {
        meta_obj.insert(k.clone(), Value::String(v.clone()));
    }
    header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));

    let mut data_bytes: Vec<u8> = Vec::new();
    for (name, (shape, vals)) in tensors {
        let start = data_bytes.len();
        data_bytes.reserve(vals.len() * 4);
        for &v in vals {
            data_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let end = data_bytes.len();
        header_map.insert(
            name.clone(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header_map))
        .map_err(|e| format!("safetensors header encode error: {e}"))?;
    let header_len = header_bytes.len() as u64;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let tmp = path.with_extension("safetensors.tmp");
    {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("create tmp failed: {e}"))?;
        f.write_all(&header_len.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&header_bytes).map_err(|e| e.to_string())?;
        f.write_all(&data_bytes).map_err(|e| e.to_string())?;
        f.sync_all().ok();
    }
    fs::rename(&tmp, path).map_err(|e| format!("atomic rename failed: {e}"))?;
    Ok(())
}

/// Pure-Rust standard `.safetensors` reader returning `(tensors, metadata)`.
pub fn read_safetensors_f32(
    path: &Path,
) -> Result<(BTreeMap<String, (Vec<usize>, Vec<f32>)>, BTreeMap<String, String>), String> {
    let raw = fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    if raw.len() < 8 {
        return Err("Truncated safetensors file".to_string());
    }
    let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    if 8 + header_len > raw.len() {
        return Err("Corrupted safetensors header length".to_string());
    }
    let header: Map<String, Value> = serde_json::from_slice(&raw[8..8 + header_len])
        .map_err(|e| format!("Invalid safetensors JSON header: {e}"))?;
    let body = &raw[8 + header_len..];

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    for (k, v) in header {
        if k == "__metadata__" {
            if let Some(obj) = v.as_object() {
                for (mk, mv) in obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let dtype = v.get("dtype").and_then(|x| x.as_str()).unwrap_or("");
        if dtype != "F32" {
            return Err(format!("Unsupported dtype '{dtype}' for tensor '{k}'"));
        }
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("Missing shape for '{k}'"))?
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as usize))
            .collect();
        let offs = v
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("Missing data_offsets for '{k}'"))?;
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        if end > body.len() || end < start || (end - start) % 4 != 0 {
            return Err(format!("Invalid offsets [{start}, {end}] for '{k}'"));
        }
        let slice = &body[start..end];
        let mut floats = Vec::with_capacity(slice.len() / 4);
        for ch in slice.chunks_exact(4) {
            floats.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        tensors.insert(k, (shape, floats));
    }
    Ok((tensors, metadata))
}

pub struct ExpertBank {
    pub bank_dir: PathBuf,
    pub config: DualWeightConfig,
    pub max_cached: usize,
    cache: HashMap<String, BTreeMap<usize, ExpertSlotState>>,
    lru_order: VecDeque<String>,
    coding_re: Regex,
    reasoning_re: Regex,
    dialogue_re: Regex,
}

impl ExpertBank {
    pub fn new(bank_dir: impl AsRef<Path>, config: DualWeightConfig, max_cached: usize) -> Result<Self, String> {
        let dir = bank_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| format!("Failed creating expert bank dir: {e}"))?;
        Ok(Self {
            bank_dir: dir,
            config,
            max_cached: max_cached.max(1),
            cache: HashMap::new(),
            lru_order: VecDeque::new(),
            coding_re: Regex::new(
                r"(?i)(rust|python|code|fn |def |assert|script|algorithm|bug|test|json|код|функция|скрипт|алгоритм|программа)",
            )
            .unwrap(),
            reasoning_re: Regex::new(
                r"(?i)(why|prove|logic|calculate|derive|math|theorem|solve|почему|докажи|логика|вычисли|реши|объясни|задача)",
            )
            .unwrap(),
            dialogue_re: Regex::new(
                r"(?i)(hello|hi |hey|thanks|chat|привет|здравствуй|как дела|спасибо|расскажи о себе)",
            )
            .unwrap(),
        })
    }

    pub fn expert_path(&self, name: &str) -> PathBuf {
        let safe: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        self.bank_dir.join(format!("{safe}.safetensors"))
    }

    pub fn available_experts(&self) -> Vec<String> {
        let mut names = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.bank_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        names.push(stem.to_string());
                    }
                }
            }
        }
        names.sort();
        names
    }

    pub fn save_expert_weights(
        &mut self,
        name: &str,
        weights: &BTreeMap<usize, ExpertSlotState>,
    ) -> Result<PathBuf, String> {
        let mut flat = BTreeMap::new();
        let d = self.config.d_model;
        let de = self.config.d_expert;
        for (&layer_idx, slot) in weights {
            flat.insert(format!("layer_{layer_idx}.norm"), (vec![d], slot.norm.clone()));
            flat.insert(format!("layer_{layer_idx}.w_gate"), (vec![de, d], slot.w_gate.clone()));
            flat.insert(format!("layer_{layer_idx}.w_up"), (vec![de, d], slot.w_up.clone()));
            flat.insert(format!("layer_{layer_idx}.w_down"), (vec![d, de], slot.w_down.clone()));
            flat.insert(format!("layer_{layer_idx}.gate"), (vec![1], slot.gate.clone()));
        }
        let mut meta = BTreeMap::new();
        meta.insert("expert_name".to_string(), name.to_string());
        meta.insert("d_model".to_string(), d.to_string());
        meta.insert("d_expert".to_string(), de.to_string());
        meta.insert(
            "expert_layers".to_string(),
            serde_json::to_string(&self.config.expert_layers).unwrap(),
        );

        let path = self.expert_path(name);
        write_safetensors_f32(&path, &flat, &meta)?;
        self.cache.remove(name);
        self.lru_order.retain(|n| n != name);
        Ok(path)
    }

    pub fn save_expert_from_model(&mut self, name: &str, model: &DualWeightLM) -> Result<PathBuf, String> {
        self.save_expert_weights(name, &model.extract_expert_state())
    }

    pub fn ensure_default_experts(&mut self, model: &DualWeightLM) -> Result<Vec<String>, String> {
        let base = model.extract_expert_state();
        let mut created = Vec::new();
        for (idx, &name) in DEFAULT_EXPERT_NAMES.iter().enumerate() {
            if self.expert_path(name).exists() {
                continue;
            }
            if name == "default" {
                self.save_expert_weights(name, &base)?;
            } else {
                let mut rng = StdRng::seed_from_u64(1000 + (idx as u64) * 97);
                let mut perturbed = BTreeMap::new();
                for (&lidx, slot) in &base {
                    let jitter = |v: &[f32], rng: &mut StdRng| -> Vec<f32> {
                        v.iter().map(|&x| x + (rng.gen::<f32>() - 0.5) * 0.03).collect()
                    };
                    perturbed.insert(
                        lidx,
                        ExpertSlotState {
                            norm: slot.norm.clone(),
                            w_gate: jitter(&slot.w_gate, &mut rng),
                            w_up: jitter(&slot.w_up, &mut rng),
                            w_down: jitter(&slot.w_down, &mut rng),
                            gate: slot.gate.clone(),
                        },
                    );
                }
                self.save_expert_weights(name, &perturbed)?;
            }
            created.push(name.to_string());
        }
        Ok(created)
    }

    pub fn load_expert(&mut self, name: &str) -> Result<BTreeMap<usize, ExpertSlotState>, String> {
        if let Some(hit) = self.cache.get(name).cloned() {
            self.lru_order.retain(|n| n != name);
            self.lru_order.push_back(name.to_string());
            return Ok(hit);
        }

        let path = self.expert_path(name);
        let (flat, meta) = read_safetensors_f32(&path)?;
        if let Some(dm) = meta.get("d_model").and_then(|s| s.parse::<usize>().ok()) {
            if dm != self.config.d_model {
                return Err(format!("Expert '{name}' d_model mismatch: {dm} != {}", self.config.d_model));
            }
        }
        if let Some(de) = meta.get("d_expert").and_then(|s| s.parse::<usize>().ok()) {
            if de != self.config.d_expert {
                return Err(format!("Expert '{name}' d_expert mismatch: {de} != {}", self.config.d_expert));
            }
        }
        if let Some(layers_s) = meta.get("expert_layers") {
            let layers: Vec<usize> = serde_json::from_str(layers_s).unwrap_or_default();
            if layers != self.config.expert_layers {
                return Err(format!(
                    "Expert '{name}' layers mismatch: {layers:?} != {:?}",
                    self.config.expert_layers
                ));
            }
        }

        let mut nested = BTreeMap::new();
        for &lidx in &self.config.expert_layers {
            let get = |suffix: &str| -> Result<Vec<f32>, String> {
                flat.get(&format!("layer_{lidx}.{suffix}"))
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| format!("Missing tensor layer_{lidx}.{suffix} in expert '{name}'"))
            };
            nested.insert(
                lidx,
                ExpertSlotState {
                    norm: get("norm")?,
                    w_gate: get("w_gate")?,
                    w_up: get("w_up")?,
                    w_down: get("w_down")?,
                    gate: get("gate")?,
                },
            );
        }

        self.cache.insert(name.to_string(), nested.clone());
        self.lru_order.push_back(name.to_string());
        while self.lru_order.len() > self.max_cached {
            if let Some(old) = self.lru_order.pop_front() {
                self.cache.remove(&old);
            }
        }
        Ok(nested)
    }

    pub fn route_task(&self, task_text: &str) -> String {
        let avail = self.available_experts();
        let has = |k: &str| avail.iter().any(|x| x == k);
        if self.coding_re.is_match(task_text) && has("coding") {
            return "coding".to_string();
        }
        if self.reasoning_re.is_match(task_text) && has("reasoning") {
            return "reasoning".to_string();
        }
        if self.dialogue_re.is_match(task_text) && has("dialogue") {
            return "dialogue".to_string();
        }
        if has("default") {
            return "default".to_string();
        }
        avail.into_iter().next().unwrap_or_else(|| "default".to_string())
    }

    /// Select expert and swap strictly in-place BEFORE generation (Invariant #3).
    pub fn swap_for_task(
        &mut self,
        model: &mut DualWeightLM,
        task_text: &str,
        explicit_expert: Option<&str>,
    ) -> Result<String, String> {
        if self.available_experts().is_empty() {
            self.ensure_default_experts(model)?;
        }
        let chosen = explicit_expert
            .map(|s| s.to_string())
            .unwrap_or_else(|| self.route_task(task_text));
        if chosen == model.active_expert_name && self.cache.contains_key(&chosen) {
            return Ok(chosen);
        }
        let weights = self.load_expert(&chosen)?;
        model.swap_expert_inplace(&weights, &chosen)?;
        Ok(chosen)
    }
}