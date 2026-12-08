//! EndocrineCore: 6D homeostatic emotion vector, cross-axis coupling M, synaptic fatigue, and adaptive sampling.

use serde::{Deserialize, Serialize};

pub const EMOTION_AXES: [&str; 6] = [
    "valence",
    "arousal",
    "dominance",
    "novelty",
    "threat",
    "attachment",
];

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndocrineSnapshot {
    pub state: [f32; 6],
    pub baseline: [f32; 6],
    pub fatigue: f32,
    pub fatigue_max: f32,
    pub step_count: u64,
}

fn default_coupling_matrix() -> [[f32; 6]; 6] {
    let mut m = [[0.0f32; 6]; 6];
    for i in 0..6 {
        m[i][i] = 1.0;
    }
    // Threat column (index 4): raises Arousal (+0.35), suppresses Valence (-0.35), Dominance (-0.25), Attachment (-0.35)
    m[0][4] = -0.35;
    m[1][4] = 0.35;
    m[2][4] = -0.25;
    m[5][4] = -0.35;
    // Secondary homeostatic couplings
    m[2][0] = 0.15;
    m[4][0] = -0.20;
    m[5][0] = 0.15;
    m[1][3] = 0.20;
    m[0][3] = 0.10;
    m[4][2] = -0.15;
    m
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndocrineCore {
    pub baseline: [f32; 6],
    pub gamma: f32,
    pub alpha: f32,
    pub coupling: [[f32; 6]; 6],
    pub fatigue_max: f32,
    pub c_novelty: f32,
    pub c_reward: f32,
    pub c_tokens: f32,
    pub state: [f32; 6],
    pub fatigue: f32,
    pub step_count: u64,
}

impl Default for EndocrineCore {
    fn default() -> Self {
        Self::new(10.0)
    }
}

impl EndocrineCore {
    pub fn new(fatigue_max: f32) -> Self {
        let baseline = [0.1, 0.0, 0.1, 0.2, -0.2, 0.1];
        Self {
            baseline,
            gamma: 0.85,
            alpha: 0.35,
            coupling: default_coupling_matrix(),
            fatigue_max,
            c_novelty: 0.6,
            c_reward: 0.8,
            c_tokens: 0.4,
            state: baseline,
            fatigue: 0.0,
            step_count: 0,
        }
    }

    pub fn valence(&self) -> f32 { self.state[0] }
    pub fn arousal(&self) -> f32 { self.state[1] }
    pub fn dominance(&self) -> f32 { self.state[2] }
    pub fn novelty(&self) -> f32 { self.state[3] }
    pub fn threat(&self) -> f32 { self.state[4] }
    pub fn attachment(&self) -> f32 { self.state[5] }

    /// State dynamics: e_t = clip(b + gamma * (e_{t-1} - b) + alpha * (M @ s_t), -1, 1)
    /// Fatigue: U_t = U_{t-1} + c_novelty * max(0, novelty_t) + c_reward * |reward_t| + c_tokens * (tokens_delta / 256)
    pub fn step(&mut self, stimulus: [f32; 6], reward: f32, tokens_delta: usize) -> [f32; 6] {
        let mut next = [0.0f32; 6];
        for i in 0..6 {
            let mut ms = 0.0f32;
            for j in 0..6 {
                ms += self.coupling[i][j] * stimulus[j];
            }
            let val = self.baseline[i] + self.gamma * (self.state[i] - self.baseline[i]) + self.alpha * ms;
            next[i] = val.clamp(-1.0, 1.0);
        }
        self.state = next;

        let r = reward.clamp(-1.0, 1.0);
        let inc = self.c_novelty * self.state[3].max(0.0)
            + self.c_reward * r.abs()
            + self.c_tokens * (tokens_delta as f32 / 256.0);
        self.fatigue = (self.fatigue + inc).max(0.0);
        self.step_count += 1;
        self.state
    }

    pub fn should_sleep(&self) -> bool {
        self.fatigue >= self.fatigue_max
    }

    pub fn reset_fatigue(&mut self, keep_ratio: f32) {
        self.fatigue = (self.fatigue * keep_ratio).max(0.0);
    }

    pub fn get_sampling_params(&self) -> SamplingParams {
        let threat_pos = self.threat().max(0.0);
        let arousal_pos = self.arousal().max(0.0);
        let novelty_pos = self.novelty().max(0.0);
        let valence_pos = self.valence().max(0.0);

        let caution = 0.65 * threat_pos + 0.35 * arousal_pos;
        let explore = 0.60 * novelty_pos + 0.40 * valence_pos;

        let temperature = (0.62 - 0.42 * caution + 0.38 * explore).clamp(0.20, 1.00);
        let top_p = (0.88 - 0.14 * caution + 0.08 * explore).clamp(0.70, 0.96);
        let max_new_tokens = (128.0 - 56.0 * caution + 64.0 * explore).round().clamp(48.0, 224.0) as usize;
        SamplingParams { temperature, top_p, max_new_tokens }
    }

    pub fn snapshot(&self) -> EndocrineSnapshot {
        EndocrineSnapshot {
            state: self.state,
            baseline: self.baseline,
            fatigue: self.fatigue,
            fatigue_max: self.fatigue_max,
            step_count: self.step_count,
        }
    }

    pub fn restore(&mut self, snap: &EndocrineSnapshot) {
        for i in 0..6 {
            self.state[i] = snap.state[i].clamp(-1.0, 1.0);
        }
        self.baseline = snap.baseline;
        self.fatigue = snap.fatigue.max(0.0);
        self.fatigue_max = snap.fatigue_max;
        self.step_count = snap.step_count;
    }
}