//! DualWeight-25M configuration enforcing Hard Invariant #1 (Layer 0 untouchable).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DualWeightConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub d_expert: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,

    pub emotion_dim: usize,
    pub film_hidden_dim: usize,

    pub memory_layers: Vec<usize>,
    pub fast_weight_layers: Vec<usize>,
    pub film_layers: Vec<usize>,
    pub expert_layers: Vec<usize>,

    // Oja / Hebbian fast-weight hyperparameters
    pub fast_lr: f32,
    pub fast_decay: f32,
    pub fast_oja_alpha: f32,
    pub fast_max_norm: f32,
    pub fast_trace_max_tokens: usize,

    // Special token IDs aligned with tokenizer_fsm.rs
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub pad_token_id: usize,
}

impl Default for DualWeightConfig {
    /// Full DualWeight-25M architecture (~25.8M W_slow trainable + 589,824 W_fast buffers).
    fn default() -> Self {
        Self {
            vocab_size: 32_768,
            d_model: 384,
            n_layers: 6,
            n_q_heads: 6,
            n_kv_heads: 2,
            head_dim: 64,
            d_ff: 1024,
            d_expert: 512,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            norm_eps: 1e-6,
            emotion_dim: 6,
            film_hidden_dim: 64,
            memory_layers: vec![1, 3, 5],
            fast_weight_layers: vec![2, 3, 4, 5],
            film_layers: vec![1, 2, 3, 4, 5],
            expert_layers: vec![3, 4, 5],
            fast_lr: 0.05,
            fast_decay: 0.995,
            fast_oja_alpha: 0.5,
            fast_max_norm: 1.5,
            fast_trace_max_tokens: 512,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
        }
    }
}

impl DualWeightConfig {
    /// Compact 6-layer config preserving the exact 6-layer topology for blazing-fast unit tests.
    pub fn small_for_tests(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 48,
            n_layers: 6,
            n_q_heads: 4,
            n_kv_heads: 2,
            head_dim: 12,
            d_ff: 96,
            d_expert: 48,
            max_seq_len: 256,
            film_hidden_dim: 24,
            ..Self::default()
        }
    }

    /// Dense Russian Conversational DualWeight (~7.1M active params, vocab 6144, d_model 256, 6 layers).
    /// Preserves Layer 0 invariant and full DualWeight topology while training at >10k tok/s on GTX 1060 6GB.
    pub fn conversational_ru(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 256,
            n_layers: 6,
            n_q_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            d_ff: 768,
            d_expert: 256,
            max_seq_len: 256,
            film_hidden_dim: 48,
            ..Self::default()
        }
    }

    /// STEM DualWeight (~19.5M active params, vocab 8192, d_model 384, 8 layers, GQA 6Q/2KV).
    /// Sized for deep Physics + Python + Russian training on GTX 1060 6GB (~3.5-4.5k tok/s).
    pub fn stem_20m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 384,
            n_layers: 8,
            n_q_heads: 6,
            n_kv_heads: 2,
            head_dim: 64,
            d_ff: 1152,
            d_expert: 384,
            max_seq_len: 256,
            film_hidden_dim: 64,
            memory_layers: vec![2, 5, 7],
            fast_weight_layers: vec![2, 4, 6, 7],
            film_layers: vec![1, 2, 3, 4, 5, 6, 7],
            expert_layers: vec![4, 6, 7],
            ..Self::default()
        }
    }
    /// Heavy 100M-parameter DualWeight architecture (12 layers, d_model=768, d_ff=2304, GQA 12Q/4KV).
    /// Fits in GTX 1060 6GB VRAM (~2.2 GB FP32 training state) for long-run pretraining on large corpora.
    pub fn scale_100m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 768,
            n_layers: 12,
            n_q_heads: 12,
            n_kv_heads: 4,
            head_dim: 64,
            d_ff: 2304,
            d_expert: 768,
            max_seq_len: 256,
            film_hidden_dim: 64,
            memory_layers: vec![3, 7, 11],
            fast_weight_layers: vec![4, 7, 9, 11],
            film_layers: vec![2, 4, 6, 8, 10, 11],
            expert_layers: vec![7, 9, 11],
            ..Self::default()
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_q_heads * self.head_dim != self.d_model {
            return Err(format!(
                "n_q_heads ({}) * head_dim ({}) != d_model ({})",
                self.n_q_heads, self.head_dim, self.d_model
            ));
        }
        if self.n_q_heads % self.n_kv_heads != 0 {
            return Err(format!(
                "n_q_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_q_heads, self.n_kv_heads
            ));
        }
        if self.n_layers < 2 {
            return Err("n_layers must be >= 2 so Layer 0 remains pure syntax".to_string());
        }

        // Hard Invariant #1: Layer 0 is strictly untouched
        for (name, layers) in [
            ("memory_layers", &self.memory_layers),
            ("fast_weight_layers", &self.fast_weight_layers),
            ("film_layers", &self.film_layers),
            ("expert_layers", &self.expert_layers),
        ] {
            if layers.contains(&0) {
                return Err(format!(
                    "Hard Invariant #1 violated: Layer 0 cannot be in {name} ({layers:?})"
                ));
            }
            for &idx in layers {
                if idx >= self.n_layers {
                    return Err(format!("Layer index {idx} in {name} >= n_layers ({})", self.n_layers));
                }
            }
        }
        Ok(())
    }
}