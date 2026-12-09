//! BrainBridge: direct native RustBrain wrapper + deterministic orthogonal projection kb_embed_dim -> d_model.

use crate::memory::rust_brain::RustBrain;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct KBHit {
    pub doc_id: String,
    pub text: String,
    pub score: f32,
    pub embedding: Vec<f32>,
}

/// Deterministic semi-orthogonal projection matrix `[in_dim, out_dim]` via Modified Gram-Schmidt QR.
fn build_orthogonal_projection(in_dim: usize, out_dim: usize, seed: u64) -> Vec<f32> {
    let max_d = in_dim.max(out_dim);
    let mut rng = StdRng::seed_from_u64(seed);
    // Generate max_d columns of length max_d
    let mut cols: Vec<Vec<f64>> = (0..max_d)
        .map(|_| {
            (0..max_d)
                .map(|_| {
                    let u1 = rng.gen::<f64>().max(1e-12);
                    let u2 = rng.gen::<f64>();
                    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
                })
                .collect()
        })
        .collect();

    // Modified Gram-Schmidt orthonormalization
    for j in 0..max_d {
        for i in 0..j {
            let dot: f64 = (0..max_d).map(|r| cols[i][r] * cols[j][r]).sum();
            for r in 0..max_d {
                cols[j][r] -= dot * cols[i][r];
            }
        }
        let norm: f64 = cols[j].iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
        for r in 0..max_d {
            cols[j][r] /= norm;
        }
    }

    let scale = if out_dim < in_dim {
        ((in_dim as f64) / (out_dim as f64)).sqrt()
    } else {
        1.0
    };
    let mut proj = vec![0.0f32; in_dim * out_dim];
    for r in 0..in_dim {
        for c in 0..out_dim {
            proj[r * out_dim + c] = (cols[c][r] * scale) as f32;
        }
    }
    proj
}

#[derive(Debug, Clone)]
pub struct BrainBridge {
    pub d_model: usize,
    pub kb_embed_dim: usize,
    pub brain: RustBrain,
    proj: Vec<f32>, // [kb_embed_dim, d_model]
}

impl BrainBridge {
    pub fn new(d_model: usize, kb_embed_dim: usize, projection_seed: u64) -> Self {
        Self {
            d_model,
            kb_embed_dim,
            brain: RustBrain::new(kb_embed_dim),
            proj: build_orthogonal_projection(kb_embed_dim, d_model, projection_seed),
        }
    }

    pub fn ingest(&mut self, doc_id: &str, text: &str) -> Vec<f32> {
        self.brain.ingest(doc_id, text)
    }

    pub fn query(&self, text: &str, top_k: usize) -> Vec<KBHit> {
        self.brain
            .query(text, top_k)
            .into_iter()
            .map(|(doc_id, text, score, embedding)| KBHit { doc_id, text, score, embedding })
            .collect()
    }

    pub fn reinforce(&mut self, concepts: &[String], reward: f32, lr: f32) -> usize {
        self.brain.reinforce(concepts, reward, lr)
    }

    pub fn sleep_consolidate(&mut self, decay: f32, prune_threshold: f32) -> (usize, usize) {
        self.brain.sleep_consolidate(decay, prune_threshold)
    }

    pub fn export_dmn_subgraph(&self, max_nodes: usize) -> (Vec<String>, Vec<(String, String, f32)>) {
        self.brain.export_dmn_subgraph(max_nodes)
    }

    pub fn snapshot(&self) -> Result<String, String> {
        self.brain.snapshot()
    }

    pub fn restore(&mut self, snapshot_json: &str) -> Result<(), String> {
        self.brain.restore(snapshot_json)
    }

    pub fn stats(&self) -> (usize, usize) {
        self.brain.stats()
    }

    pub fn max_similarity(&self, text: &str) -> f32 {
        self.brain.max_similarity(text)
    }

    pub fn divergent_associations(&self, seed_text: &str, emotion: &str, seed: u64, count: usize) -> Vec<String> {
        self.brain.divergent_associations(seed_text, emotion, seed, count)
    }

    pub fn embed_text(&self, text: &str) -> Vec<f32> {
        self.brain.embed_text(text)
    }

    pub fn load_event_driven_kb(&mut self, ebk_path: impl AsRef<Path>, max_docs: usize) -> Result<usize, String> {
        self.brain.load_event_driven_kb(ebk_path, max_docs)
    }

    pub fn project_embedding(&self, emb: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.d_model];
        let k = emb.len().min(self.kb_embed_dim);
        for i in 0..k {
            let v = emb[i];
            if v == 0.0 {
                continue;
            }
            let row = &self.proj[i * self.d_model..(i + 1) * self.d_model];
            for j in 0..self.d_model {
                out[j] += v * row[j];
            }
        }
        out
    }

    /// Convert KB hits into `(memory_kv [max_slots * d_model], memory_mask [max_slots])` for MemoryBridge.
    pub fn hits_to_memory_kv(&self, hits: &[KBHit], max_slots: usize) -> (Vec<f32>, Vec<bool>) {
        let m = max_slots.max(1);
        let mut kv = vec![0.0f32; m * self.d_model];
        let mut mask = vec![false; m];
        for (i, hit) in hits.iter().take(m).enumerate() {
            let projected = self.project_embedding(&hit.embedding);
            kv[i * self.d_model..(i + 1) * self.d_model].copy_from_slice(&projected);
            mask[i] = true;
        }
        (kv, mask)
    }
}