//! DualWeight-25M Language Model: 6-layer dual-weight transformer with exact forward/backward & Wake/Sleep API.

use crate::model::attn::{
    rand_normal, GqaCache, GqaGrads, GroupedQueryAttention, KvCacheLayer, MemoryBridge,
    MemoryBridgeCache, MemoryBridgeGrads, RMSNorm, SwiGLU, SwiGLUCache, SwiGLUGrads,
};
use crate::model::config::DualWeightConfig;
use crate::model::plastic::{
    ExpertSlotCache, ExpertSlotGrads, ExpertSlotState, FastWeightCache, FastWeightGrads,
    FastWeightPlasticProjection, FiLM6D, FiLM6DCache, FiLM6DGrads, SparseExpertSlot,
};
use crate::nn::{linear_bwd, linear_fwd, rmsnorm_bwd, RopeCache};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualWeightBlock {
    pub layer_idx: usize,
    pub norm1: RMSNorm,
    pub attn: GroupedQueryAttention,
    pub memory_bridge: Option<MemoryBridge>,
    pub fast_weight: Option<FastWeightPlasticProjection>,
    pub film: Option<FiLM6D>,
    pub norm2: RMSNorm,
    pub ffn: SwiGLU,
    pub expert_slot: Option<SparseExpertSlot>,
}

pub struct BlockCache {
    pub x_in: Vec<f32>,
    pub n1_inv_rms: Vec<f32>,
    pub gqa: GqaCache,
    pub mb: Option<MemoryBridgeCache>,
    pub fw: Option<FastWeightCache>,
    pub film: Option<FiLM6DCache>,
    pub x_pre_n2: Vec<f32>,
    pub n2_inv_rms: Vec<f32>,
    pub ffn: SwiGLUCache,
    pub expert: Option<ExpertSlotCache>,
}

pub struct BlockGrads {
    pub dnorm1: Vec<f32>,
    pub attn: GqaGrads,
    pub memory_bridge: Option<MemoryBridgeGrads>,
    pub fast_weight: Option<FastWeightGrads>,
    pub film: Option<FiLM6DGrads>,
    pub dnorm2: Vec<f32>,
    pub ffn: SwiGLUGrads,
    pub expert_slot: Option<ExpertSlotGrads>,
}

impl BlockGrads {
    pub fn zeros(b: &DualWeightBlock) -> Self {
        Self {
            dnorm1: vec![0.0; b.norm1.weight.len()],
            attn: GqaGrads::zeros(&b.attn),
            memory_bridge: b.memory_bridge.as_ref().map(MemoryBridgeGrads::zeros),
            fast_weight: b.fast_weight.as_ref().map(FastWeightGrads::zeros),
            film: b.film.as_ref().map(FiLM6DGrads::zeros),
            dnorm2: vec![0.0; b.norm2.weight.len()],
            ffn: SwiGLUGrads::zeros(&b.ffn),
            expert_slot: b.expert_slot.as_ref().map(ExpertSlotGrads::zeros),
        }
    }
    pub fn zero_out(&mut self) {
        self.dnorm1.fill(0.0);
        self.attn.zero_out();
        if let Some(m) = &mut self.memory_bridge { m.zero_out(); }
        if let Some(f) = &mut self.fast_weight { f.zero_out(); }
        if let Some(fi) = &mut self.film { fi.zero_out(); }
        self.dnorm2.fill(0.0);
        self.ffn.zero_out();
        if let Some(e) = &mut self.expert_slot { e.zero_out(); }
    }
}

impl DualWeightBlock {
    pub fn new<R: Rng>(rng: &mut R, layer_idx: usize, cfg: &DualWeightConfig) -> Self {
        let resid_std = 0.02 / (2.0 * cfg.n_layers as f32).sqrt();
        Self {
            layer_idx,
            norm1: RMSNorm::new(cfg.d_model, cfg.norm_eps),
            attn: GroupedQueryAttention::new(rng, cfg.d_model, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim, resid_std),
            memory_bridge: if cfg.memory_layers.contains(&layer_idx) {
                Some(MemoryBridge::new(rng, cfg.d_model, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps, resid_std))
            } else { None },
            fast_weight: if cfg.fast_weight_layers.contains(&layer_idx) {
                Some(FastWeightPlasticProjection::new(
                    rng, cfg.d_model, cfg.norm_eps, resid_std,
                    cfg.fast_lr, cfg.fast_decay, cfg.fast_oja_alpha, cfg.fast_max_norm, cfg.fast_trace_max_tokens,
                ))
            } else { None },
            film: if cfg.film_layers.contains(&layer_idx) {
                Some(FiLM6D::new(rng, cfg.d_model, cfg.emotion_dim, cfg.film_hidden_dim))
            } else { None },
            norm2: RMSNorm::new(cfg.d_model, cfg.norm_eps),
            ffn: SwiGLU::new(rng, cfg.d_model, cfg.d_ff, resid_std),
            expert_slot: if cfg.expert_layers.contains(&layer_idx) {
                Some(SparseExpertSlot::new(rng, cfg.d_model, cfg.d_expert, cfg.norm_eps, resid_std))
            } else { None },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_infer(
        &mut self, x: &[f32], batch: usize, seq_len: usize, rope: &RopeCache,
        emotion: Option<&[f32]>, memory_kv: Option<(&[f32], usize)>, memory_mask: Option<&[bool]>,
        attention_mask: Option<&[bool]>, kv_cache: Option<&mut KvCacheLayer>,
        use_fast_weights: bool, record_hebbian: bool,
    ) -> Vec<f32> {
        let rows = batch * seq_len;
        let (h1, _) = self.norm1.forward(x, rows);
        let a_out = self.attn.forward_infer(&h1, batch, seq_len, rope, attention_mask, kv_cache);
        let mut cur = vec![0.0f32; x.len()];
        for i in 0..x.len() { cur[i] = x[i] + a_out[i]; }

        if let Some(mb) = &self.memory_bridge {
            cur = mb.forward_infer(&cur, batch, seq_len, memory_kv, memory_mask);
        }
        if let Some(fw) = &mut self.fast_weight {
            cur = fw.forward_infer(&cur, rows, use_fast_weights, record_hebbian);
        }
        if let Some(film) = &self.film {
            cur = film.forward_infer(&cur, batch, seq_len, emotion);
        }
        let (h2, _) = self.norm2.forward(&cur, rows);
        let ffn_out = self.ffn.forward_infer(&h2, rows);
        for i in 0..cur.len() { cur[i] += ffn_out[i]; }
        if let Some(slot) = &self.expert_slot {
            cur = slot.forward_infer(&cur, rows);
        }
        cur
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_train(
        &self, x: &[f32], batch: usize, seq_len: usize, rope: &RopeCache,
        emotion: Option<&[f32]>, memory_kv: Option<(&[f32], usize)>, memory_mask: Option<&[bool]>,
        attention_mask: Option<&[bool]>, use_fast_weights: bool,
    ) -> (Vec<f32>, BlockCache) {
        let rows = batch * seq_len;
        let (h1, n1_inv_rms) = self.norm1.forward(x, rows);
        let (a_out, gqa) = self.attn.forward_train(&h1, batch, seq_len, rope, attention_mask);
        let mut cur = vec![0.0f32; x.len()];
        for i in 0..x.len() { cur[i] = x[i] + a_out[i]; }

        let mb = self.memory_bridge.as_ref().map(|m| {
            let (next, c) = m.forward_train(&cur, batch, seq_len, memory_kv, memory_mask);
            cur = next;
            c
        });
        let fw = self.fast_weight.as_ref().map(|f| {
            let (next, c) = f.forward_train(&cur, rows, use_fast_weights);
            cur = next;
            c
        });
        let film = self.film.as_ref().map(|fi| {
            let (next, c) = fi.forward_train(&cur, batch, seq_len, emotion);
            cur = next;
            c
        });

        let x_pre_n2 = cur.clone();
        let (h2, n2_inv_rms) = self.norm2.forward(&cur, rows);
        let (ffn_out, ffn) = self.ffn.forward_train(&h2, rows);
        for i in 0..cur.len() { cur[i] += ffn_out[i]; }

        let expert = self.expert_slot.as_ref().map(|slot| {
            let (next, c) = slot.forward_train(&cur, rows);
            cur = next;
            c
        });

        (cur, BlockCache {
            x_in: x.to_vec(), n1_inv_rms, gqa, mb, fw, film, x_pre_n2, n2_inv_rms, ffn, expert,
        })
    }

    pub fn backward(
        &self, dout: &[f32], cache: &BlockCache, batch: usize, seq_len: usize,
        rope: &RopeCache, grads: &mut BlockGrads,
    ) -> Vec<f32> {
        let rows = batch * seq_len;
        let d = self.norm1.weight.len();

        let dcur = if let (Some(slot), Some(ec), Some(eg)) =
            (&self.expert_slot, &cache.expert, &mut grads.expert_slot)
        {
            let mut dx = vec![0.0f32; dout.len()];
            slot.backward(dout, ec, rows, &mut dx, eg);
            dx
        } else {
            dout.to_vec()
        };

        let mut dh2 = vec![0.0f32; dcur.len()];
        self.ffn.backward(&dcur, &cache.ffn, rows, &mut dh2, &mut grads.ffn);
        let mut dx_pre_n2 = dcur;
        rmsnorm_bwd(&cache.x_pre_n2, &self.norm2.weight, &cache.n2_inv_rms, &dh2, &mut dx_pre_n2, &mut grads.dnorm2, rows, d);

        let mut dpost = dx_pre_n2;
        if let (Some(fi), Some(fc), Some(fg)) = (&self.film, &cache.film, &mut grads.film) {
            let mut prev = vec![0.0f32; dpost.len()];
            fi.backward(&dpost, fc, batch, seq_len, &mut prev, fg);
            dpost = prev;
        }
        if let (Some(fw), Some(fwc), Some(fwg)) = (&self.fast_weight, &cache.fw, &mut grads.fast_weight) {
            let mut prev = vec![0.0f32; dpost.len()];
            fw.backward(&dpost, fwc, rows, &mut prev, fwg);
            dpost = prev;
        }
        if let (Some(mb), Some(mbc), Some(mbg)) = (&self.memory_bridge, &cache.mb, &mut grads.memory_bridge) {
            let mut prev = vec![0.0f32; dpost.len()];
            mb.backward(&dpost, mbc, batch, seq_len, &mut prev, mbg);
            dpost = prev;
        }

        let mut dh1 = vec![0.0f32; dpost.len()];
        self.attn.backward(&dpost, &cache.gqa, batch, seq_len, rope, &mut dh1, &mut grads.attn);
        let mut dx_in = dpost;
        rmsnorm_bwd(&cache.x_in, &self.norm1.weight, &cache.n1_inv_rms, &dh1, &mut dx_in, &mut grads.dnorm1, rows, d);
        dx_in
    }
}

#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<KvCacheLayer>,
}
impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self { layers: (0..n_layers).map(|_| KvCacheLayer::default()).collect() }
    }
    pub fn clear(&mut self) { for l in &mut self.layers { l.clear(); } }
    pub fn seq_len(&self) -> usize { self.layers.first().map(|l| l.len).unwrap_or(0) }
}

pub struct BackwardTape {
    pub input_ids: Vec<usize>,
    pub batch: usize,
    pub seq_len: usize,
    pub blocks: Vec<BlockCache>,
    pub pre_final_norm: Vec<f32>,
    pub final_inv_rms: Vec<f32>,
    pub final_hidden: Vec<f32>,
}

pub struct ModelGrads {
    pub tok_emb: Vec<f32>,
    pub layers: Vec<BlockGrads>,
    pub final_norm: Vec<f32>,
}

impl ModelGrads {
    pub fn zeros(model: &DualWeightLM) -> Self {
        Self {
            tok_emb: vec![0.0; model.tok_emb.len()],
            layers: model.layers.iter().map(BlockGrads::zeros).collect(),
            final_norm: vec![0.0; model.final_norm.weight.len()],
        }
    }
    pub fn zero_out(&mut self) {
        self.tok_emb.fill(0.0);
        for l in &mut self.layers { l.zero_out(); }
        self.final_norm.fill(0.0);
    }
    pub fn scale(&mut self, factor: f32) {
        for s in self.grad_slices_mut() {
            for v in s.iter_mut() { *v *= factor; }
        }
    }
    pub fn grad_slices(&self) -> Vec<&[f32]> {
        let mut out: Vec<&[f32]> = vec![&self.tok_emb];
        for l in &self.layers {
            out.extend([&l.dnorm1[..], &l.attn.dq_proj, &l.attn.dk_proj, &l.attn.dv_proj, &l.attn.do_proj]);
            if let Some(m) = &l.memory_bridge {
                out.extend([&m.dq_norm[..], &m.dkv_norm, &m.dq_proj, &m.dk_proj, &m.dv_proj, &m.do_proj, &m.dgate]);
            }
            if let Some(f) = &l.fast_weight { out.extend([&f.dnorm[..], &f.dw_slow]); }
            if let Some(fi) = &l.film { out.extend([&fi.dfc1_w[..], &fi.dfc1_b, &fi.dfc2_w, &fi.dfc2_b]); }
            out.extend([&l.dnorm2[..], &l.ffn.dw_gate, &l.ffn.dw_up, &l.ffn.dw_down]);
            if let Some(e) = &l.expert_slot {
                out.extend([&e.dnorm[..], &e.ffn.dw_gate, &e.ffn.dw_up, &e.ffn.dw_down, &e.dgate]);
            }
        }
        out.push(&self.final_norm);
        out
    }
    pub fn grad_slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut out: Vec<&mut [f32]> = vec![&mut self.tok_emb];
        for l in &mut self.layers {
            out.push(&mut l.dnorm1);
            out.push(&mut l.attn.dq_proj);
            out.push(&mut l.attn.dk_proj);
            out.push(&mut l.attn.dv_proj);
            out.push(&mut l.attn.do_proj);
            if let Some(m) = &mut l.memory_bridge {
                out.push(&mut m.dq_norm); out.push(&mut m.dkv_norm);
                out.push(&mut m.dq_proj); out.push(&mut m.dk_proj);
                out.push(&mut m.dv_proj); out.push(&mut m.do_proj); out.push(&mut m.dgate);
            }
            if let Some(f) = &mut l.fast_weight { out.push(&mut f.dnorm); out.push(&mut f.dw_slow); }
            if let Some(fi) = &mut l.film {
                out.push(&mut fi.dfc1_w); out.push(&mut fi.dfc1_b);
                out.push(&mut fi.dfc2_w); out.push(&mut fi.dfc2_b);
            }
            out.push(&mut l.dnorm2);
            out.push(&mut l.ffn.dw_gate); out.push(&mut l.ffn.dw_up); out.push(&mut l.ffn.dw_down);
            if let Some(e) = &mut l.expert_slot {
                out.push(&mut e.dnorm); out.push(&mut e.ffn.dw_gate);
                out.push(&mut e.ffn.dw_up); out.push(&mut e.ffn.dw_down); out.push(&mut e.dgate);
            }
        }
        out.push(&mut self.final_norm);
        out
    }
}

#[derive(Debug, Clone)]
pub struct GenerateOptions {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub somatic_fog: f32,
    pub eos_token_id: Option<usize>,
    pub use_fast_weights: bool,
    pub record_hebbian: bool,
    pub greedy: bool,
    pub seed: u64,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 64, temperature: 0.7, top_p: 0.9, top_k: 0, repetition_penalty: 1.0, somatic_fog: 0.0,
            eos_token_id: None, use_fast_weights: true, record_hebbian: true, greedy: false, seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualWeightLM {
    pub config: DualWeightConfig,
    /// Weight-tied token embedding AND LM head `[vocab_size, d_model]`.
    pub tok_emb: Vec<f32>,
    pub layers: Vec<DualWeightBlock>,
    pub final_norm: RMSNorm,
    pub active_expert_name: String,
    #[serde(skip)]
    rope: Option<RopeCache>,
}

impl DualWeightLM {
    pub fn new(config: DualWeightConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(seed);
        let tok_emb = rand_normal(&mut rng, config.vocab_size * config.d_model, 0.02);
        let layers = (0..config.n_layers).map(|i| DualWeightBlock::new(&mut rng, i, &config)).collect();
        let final_norm = RMSNorm::new(config.d_model, config.norm_eps);
        let rope = RopeCache::new(config.max_seq_len, config.head_dim, config.rope_theta);
        Ok(Self { config, tok_emb, layers, final_norm, active_expert_name: "default".to_string(), rope: Some(rope) })
    }

    pub fn ensure_rope(&mut self) {
        if self.rope.is_none() {
            self.rope = Some(RopeCache::new(self.config.max_seq_len, self.config.head_dim, self.config.rope_theta));
        }
    }
    fn rope_ref(&self) -> RopeCache {
        self.rope.clone().unwrap_or_else(|| RopeCache::new(self.config.max_seq_len, self.config.head_dim, self.config.rope_theta))
    }

    /// Strict trainable W_slow slices (NEVER includes W_fast buffers — Hard Invariant #2!).
    pub fn param_slices(&self) -> Vec<&[f32]> {
        let mut out: Vec<&[f32]> = vec![&self.tok_emb];
        for l in &self.layers {
            out.extend([&l.norm1.weight[..], &l.attn.q_proj, &l.attn.k_proj, &l.attn.v_proj, &l.attn.o_proj]);
            if let Some(m) = &l.memory_bridge {
                out.extend([&m.q_norm.weight[..], &m.kv_norm.weight, &m.q_proj, &m.k_proj, &m.v_proj, &m.o_proj, &m.gate]);
            }
            if let Some(f) = &l.fast_weight { out.extend([&f.norm.weight[..], &f.w_slow]); }
            if let Some(fi) = &l.film { out.extend([&fi.fc1_w[..], &fi.fc1_b, &fi.fc2_w, &fi.fc2_b]); }
            out.extend([&l.norm2.weight[..], &l.ffn.w_gate, &l.ffn.w_up, &l.ffn.w_down]);
            if let Some(e) = &l.expert_slot {
                out.extend([&e.norm.weight[..], &e.ffn.w_gate, &e.ffn.w_up, &e.ffn.w_down, &e.gate]);
            }
        }
        out.push(&self.final_norm.weight);
        out
    }

    pub fn param_slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut out: Vec<&mut [f32]> = vec![&mut self.tok_emb];
        for l in &mut self.layers {
            out.push(&mut l.norm1.weight);
            out.push(&mut l.attn.q_proj); out.push(&mut l.attn.k_proj);
            out.push(&mut l.attn.v_proj); out.push(&mut l.attn.o_proj);
            if let Some(m) = &mut l.memory_bridge {
                out.push(&mut m.q_norm.weight); out.push(&mut m.kv_norm.weight);
                out.push(&mut m.q_proj); out.push(&mut m.k_proj);
                out.push(&mut m.v_proj); out.push(&mut m.o_proj); out.push(&mut m.gate);
            }
            if let Some(f) = &mut l.fast_weight { out.push(&mut f.norm.weight); out.push(&mut f.w_slow); }
            if let Some(fi) = &mut l.film {
                out.push(&mut fi.fc1_w); out.push(&mut fi.fc1_b);
                out.push(&mut fi.fc2_w); out.push(&mut fi.fc2_b);
            }
            out.push(&mut l.norm2.weight);
            out.push(&mut l.ffn.w_gate); out.push(&mut l.ffn.w_up); out.push(&mut l.ffn.w_down);
            if let Some(e) = &mut l.expert_slot {
                out.push(&mut e.norm.weight); out.push(&mut e.ffn.w_gate);
                out.push(&mut e.ffn.w_up); out.push(&mut e.ffn.w_down); out.push(&mut e.gate);
            }
        }
        out.push(&mut self.final_norm.weight);
        out
    }

    pub fn param_lens(&self) -> Vec<usize> { self.param_slices().iter().map(|s| s.len()).collect() }
    pub fn apply_decay_flags(&self) -> Vec<bool> { self.param_slices().iter().map(|s| s.len() > self.config.d_model * 2).collect() }
    pub fn trainable_param_count(&self) -> usize { self.param_slices().iter().map(|s| s.len()).sum() }
    pub fn fast_weight_param_count(&self) -> usize {
        self.layers.iter().filter_map(|l| l.fast_weight.as_ref()).map(|f| f.w_fast.len()).sum()
    }

    fn embed_lookup(&self, input_ids: &[usize]) -> Vec<f32> {
        let d = self.config.d_model;
        let mut x = vec![0.0f32; input_ids.len() * d];
        for (i, &tid) in input_ids.iter().enumerate() {
            let s = tid.min(self.config.vocab_size - 1);
            x[i * d..(i + 1) * d].copy_from_slice(&self.tok_emb[s * d..(s + 1) * d]);
        }
        x
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_infer(
        &mut self, input_ids: &[usize], batch: usize, seq_len: usize,
        emotion: Option<&[f32]>, memory_kv: Option<(&[f32], usize)>, memory_mask: Option<&[bool]>,
        attention_mask: Option<&[bool]>, mut kv_cache: Option<&mut KvCache>,
        use_fast_weights: bool, record_hebbian: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        self.ensure_rope();
        let rope = self.rope_ref();
        let rows = batch * seq_len;
        let mut x = self.embed_lookup(input_ids);
        for (idx, block) in self.layers.iter_mut().enumerate() {
            let lkv = kv_cache.as_deref_mut().map(|c| &mut c.layers[idx]);
            x = block.forward_infer(&x, batch, seq_len, &rope, emotion, memory_kv, memory_mask, attention_mask, lkv, use_fast_weights, record_hebbian);
        }
        let (hidden, _) = self.final_norm.forward(&x, rows);
        let logits = linear_fwd(&hidden, &self.tok_emb, rows, self.config.d_model, self.config.vocab_size);
        (logits, hidden)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_train(
        &self, input_ids: &[usize], batch: usize, seq_len: usize,
        emotion: Option<&[f32]>, memory_kv: Option<(&[f32], usize)>, memory_mask: Option<&[bool]>,
        attention_mask: Option<&[bool]>, use_fast_weights: bool,
    ) -> (Vec<f32>, Vec<f32>, BackwardTape) {
        let rope = self.rope_ref();
        let rows = batch * seq_len;
        let mut x = self.embed_lookup(input_ids);
        let mut blocks = Vec::with_capacity(self.layers.len());
        for block in &self.layers {
            let (next_x, cache) = block.forward_train(&x, batch, seq_len, &rope, emotion, memory_kv, memory_mask, attention_mask, use_fast_weights);
            x = next_x;
            blocks.push(cache);
        }
        let (final_hidden, final_inv_rms) = self.final_norm.forward(&x, rows);
        let logits = linear_fwd(&final_hidden, &self.tok_emb, rows, self.config.d_model, self.config.vocab_size);
        let tape = BackwardTape {
            input_ids: input_ids.to_vec(), batch, seq_len, blocks,
            pre_final_norm: x, final_inv_rms, final_hidden: final_hidden.clone(),
        };
        (logits, final_hidden, tape)
    }

    pub fn backward(&self, dlogits: &[f32], dhidden_extra: Option<&[f32]>, tape: &BackwardTape, grads: &mut ModelGrads) {
        let rope = self.rope_ref();
        let rows = tape.batch * tape.seq_len;
        let d = self.config.d_model;
        let mut dhidden = vec![0.0f32; rows * d];
        linear_bwd(&tape.final_hidden, &self.tok_emb, dlogits, &mut dhidden, &mut grads.tok_emb, rows, d, self.config.vocab_size);
        if let Some(extra) = dhidden_extra {
            for i in 0..dhidden.len() { dhidden[i] += extra[i]; }
        }
        let mut dx = vec![0.0f32; rows * d];
        rmsnorm_bwd(&tape.pre_final_norm, &self.final_norm.weight, &tape.final_inv_rms, &dhidden, &mut dx, &mut grads.final_norm, rows, d);
        for idx in (0..self.layers.len()).rev() {
            dx = self.layers[idx].backward(&dx, &tape.blocks[idx], tape.batch, tape.seq_len, &rope, &mut grads.layers[idx]);
        }
        for (i, &tid) in tape.input_ids.iter().enumerate() {
            let s = tid.min(self.config.vocab_size - 1);
            let dst = &mut grads.tok_emb[s * d..(s + 1) * d];
            let src = &dx[i * d..(i + 1) * d];
            for j in 0..d { dst[j] += src[j]; }
        }
    }

    pub fn apply_hebbian_update(&mut self, reward: f32, lr_override: Option<f32>) -> BTreeMap<usize, f32> {
        let mut norms = BTreeMap::new();
        for (idx, b) in self.layers.iter_mut().enumerate() {
            if let Some(fw) = &mut b.fast_weight { norms.insert(idx, fw.apply_hebbian_update(reward, lr_override)); }
        }
        norms
    }
    pub fn clear_hebbian_traces(&mut self) {
        for b in &mut self.layers { if let Some(fw) = &mut b.fast_weight { fw.clear_trace(); } }
    }
    pub fn reset_fast_weights(&mut self, keep_ratio: f32) {
        for b in &mut self.layers { if let Some(fw) = &mut b.fast_weight { fw.reset_fast_weights(keep_ratio); } }
    }
    pub fn fast_weight_norms(&self) -> BTreeMap<usize, f32> {
        self.layers.iter().enumerate().filter_map(|(i, b)| b.fast_weight.as_ref().map(|f| (i, f.w_fast_norm()))).collect()
    }
    pub fn fast_weight_state(&self) -> BTreeMap<usize, Vec<f32>> {
        self.layers.iter().enumerate().filter_map(|(i, b)| b.fast_weight.as_ref().map(|f| (i, f.w_fast.clone()))).collect()
    }
    pub fn load_fast_weight_state_inplace(&mut self, state: &BTreeMap<usize, Vec<f32>>) {
        for (idx, b) in self.layers.iter_mut().enumerate() {
            if let (Some(fw), Some(src)) = (&mut b.fast_weight, state.get(&idx)) {
                if src.len() == fw.w_fast.len() { fw.w_fast.copy_from_slice(src); }
            }
        }
    }
    pub fn expert_data_ptrs(&self) -> BTreeMap<usize, [usize; 5]> {
        self.layers.iter().enumerate().filter_map(|(i, b)| b.expert_slot.as_ref().map(|s| (i, s.parameter_ptrs()))).collect()
    }
    pub fn extract_expert_state(&self) -> BTreeMap<usize, ExpertSlotState> {
        self.layers.iter().enumerate().filter_map(|(i, b)| b.expert_slot.as_ref().map(|s| (i, s.export_weights()))).collect()
    }
    pub fn swap_expert_inplace(&mut self, weights: &BTreeMap<usize, ExpertSlotState>, expert_name: &str) -> Result<(), String> {
        for (idx, b) in self.layers.iter_mut().enumerate() {
            if let Some(slot) = &mut b.expert_slot {
                let src = weights.get(&idx).ok_or_else(|| format!("Missing expert weights for layer {idx}"))?;
                slot.swap_weights_inplace(src)?;
            }
        }
        self.active_expert_name = expert_name.to_string();
        Ok(())
    }

    pub fn generate<F>(
        &mut self, prompt_ids: &[usize], opts: &GenerateOptions,
        emotion: Option<&[f32]>, memory_kv: Option<(&[f32], usize)>, memory_mask: Option<&[bool]>,
        logits_processor: Option<F>,
    ) -> Vec<usize>
    where F: FnMut(&[usize], &mut [f32]) {
        self.generate_streaming(prompt_ids, opts, emotion, memory_kv, memory_mask, logits_processor, |_| {})
    }

    pub fn generate_streaming<F, CB>(
        &mut self, prompt_ids: &[usize], opts: &GenerateOptions,
        emotion: Option<&[f32]>, memory_kv: Option<(&[f32], usize)>, memory_mask: Option<&[bool]>,
        mut logits_processor: Option<F>,
        mut on_token: CB,
    ) -> Vec<usize>
    where
        F: FnMut(&[usize], &mut [f32]),
        CB: FnMut(usize),
    {
        if prompt_ids.is_empty() { return Vec::new(); }
        let eos_id = opts.eos_token_id.unwrap_or(self.config.eos_token_id);
        let max_len = self.config.max_seq_len;
        let start = prompt_ids.len().saturating_sub(max_len);
        let mut cur_ids = prompt_ids[start..].to_vec();
        let mut generated = Vec::with_capacity(opts.max_new_tokens);
        let mut kv_cache = KvCache::new(self.config.n_layers);
        let mut rng = StdRng::seed_from_u64(opts.seed);

        let (logits_all, _) = self.forward_infer(
            &cur_ids, 1, cur_ids.len(), emotion, memory_kv, memory_mask, None,
            Some(&mut kv_cache), opts.use_fast_weights, opts.record_hebbian,
        );
        let vocab = self.config.vocab_size;
        let mut next_logits = logits_all[(cur_ids.len() - 1) * vocab..].to_vec();

        for _ in 0..opts.max_new_tokens {
            // Somatic cognitive fog gently softens logit sharpness without corrupting Russian subword endings
            if opts.somatic_fog > 0.30 && logits_processor.is_none() {
                let fog_excess = (opts.somatic_fog - 0.30).clamp(0.0, 0.70);
                let damp = 1.0 - 0.08 * fog_excess;
                for v in &mut next_logits {
                    if v.is_finite() { *v *= damp; }
                }
            }
            if opts.repetition_penalty > 1.0 + 1e-4 && !generated.is_empty() {
                let win_start = generated.len().saturating_sub(64);
                for &tid in &generated[win_start..] {
                    if tid >= 11 && tid < next_logits.len() {
                        let v = next_logits[tid];
                        next_logits[tid] = if v > 0.0 { v / opts.repetition_penalty } else { v * opts.repetition_penalty };
                    }
                }
            }
            if let Some(proc) = logits_processor.as_mut() { proc(&generated, &mut next_logits); }
            let next_tok = sample_next_token(&next_logits, opts, eos_id, &mut rng);
            generated.push(next_tok);
            cur_ids.push(next_tok);
            on_token(next_tok);
            if next_tok == eos_id || cur_ids.len() >= max_len { break; }
            let (step_logits, _) = self.forward_infer(
                &[next_tok], 1, 1, emotion, memory_kv, memory_mask, None,
                Some(&mut kv_cache), opts.use_fast_weights, opts.record_hebbian,
            );
            next_logits = step_logits;
        }
        cur_ids
    }
}

fn sample_next_token<R: Rng>(logits: &[f32], opts: &GenerateOptions, eos_id: usize, rng: &mut R) -> usize {
    let mut best_id = eos_id;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val { best_val = v; best_id = i; }
    }
    if !best_val.is_finite() { return eos_id; }
    if opts.greedy || opts.temperature <= 1e-5 { return best_id; }

    let inv_t = 1.0 / opts.temperature.max(1e-5);
    let mut cands: Vec<(usize, f32)> = logits.iter().enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, ((v - best_val) * inv_t).exp()))
        .collect();
    if cands.is_empty() { return eos_id; }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if opts.top_k > 0 && cands.len() > opts.top_k {
        cands.truncate(opts.top_k);
    }
    let total: f32 = cands.iter().map(|x| x.1).sum();
    if total <= 0.0 || !total.is_finite() { return best_id; }
    let cutoff = opts.top_p.clamp(0.05, 1.0) * total;
    let mut kept_sum = 0.0f32;
    let mut keep_n = 0usize;
    for &(_, p) in &cands {
        kept_sum += p;
        keep_n += 1;
        if kept_sum >= cutoff { break; }
    }
    let draw: f32 = rng.gen::<f32>() * kept_sum;
    let mut acc = 0.0f32;
    for &(tid, p) in &cands[..keep_n] {
        acc += p;
        if acc >= draw { return tid; }
    }
    cands[keep_n - 1].0
}