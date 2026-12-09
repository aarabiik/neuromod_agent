//! Functional Human Brain Architecture (`HumanBrainCore`) — 100% Pure Rust, 10 Hz Continuous Neural Dynamics.
//! ZERO timers, ZERO keyword trigger lists, ZERO interviewer prompts!
//!
//! Anatomical circuits coupled in a real closed-loop continuous ODE (`dt = 0.1s` / 10 Hz):
//! 1. `SpikingCortex` (Neocortex / DMN): Leaky Integrate-and-Fire (LIF) + Spike-Frequency Adaptation (`w_i`)
//!    neural assemblies over `RustBrain` concepts & lived episodes, with real online STDP (`LTP`/`LTD`).
//! 2. `Thalamus` + `GlobalWorkspace` (Baars/Dehaene): Winner-take-all lateral inhibition, `7 +/- 2` working memory
//!    slots (dynamically narrowed under high cortisol/noradrenaline = real cognitive fog!), and physics-based
//!    Global Ignition with biological post-ignition refractory hyperpolarization (NO wall-clock timer!).
//! 3. `Hippocampus`: Associative pattern completion & structural salience/rupture tracking from lived experience.
//! 4. Bidirectional Neuromodulation with `SomaticAffectCore` (Hypothalamus):
//!    - Cortisol lowers spike threshold & raises tonic rumination drive on ruptured/painful assemblies.
//!    - Dopamine scales synaptic gain & STDP plasticity (enabling spontaneous cross-domain leaps).
//!    - Noradrenaline sharpens thalamic lateral inhibition & baseline excitability.
//!    - Serotonin stabilizes leak & inhibitory damping.

use crate::memory::{BrainBridge, SomaticAffectCore};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// One macro cortical assembly (population of LIF neurons representing a concept or lived memory trace).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorticalAssembly {
    pub id: String,
    pub label: String,
    /// Full memory trace snippet if this assembly anchors a lived episodic memory.
    pub episode_trace: Option<String>,
    /// Membrane potential V_i(t) (rest = 0.0, base threshold = 1.0, reset = -0.25).
    pub v: f32,
    /// Spike-frequency adaptation current w_i(t) (prevents infinite self-firing, drives natural thought shifts).
    pub adaptation: f32,
    /// Remaining refractory time in seconds.
    pub refractory_s: f32,
    /// STDP eligibility trace e_i(t) decaying over ~20s.
    pub stdp_trace: f32,
    /// Learned affective valence [-1.0, +1.0] acquired strictly from lived experience (starts at 0.0).
    pub emotional_charge: f32,
    /// Structural salience / attachment weight [0.1, 1.0] grown through repeated lived co-activation.
    pub salience: f32,
    /// True if this high-salience assembly suffered an irreversible loss/rupture (drives real rumination).
    pub ruptured: bool,
    pub spike_count: u64,
}

impl CorticalAssembly {
    pub fn new(id: String, label: String, episode_trace: Option<String>) -> Self {
        Self {
            id,
            label,
            episode_trace,
            v: 0.0,
            adaptation: 0.0,
            refractory_s: 0.0,
            stdp_trace: 0.0,
            emotional_charge: 0.0,
            salience: 0.25,
            ruptured: false,
            spike_count: 0,
        }
    }
}

/// One active slot in the Prefrontal / Thalamic Global Workspace (`7 +/- 2` capacity).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceSlot {
    pub assembly_id: String,
    pub label: String,
    pub episode_trace: Option<String>,
    pub energy: f32,
    pub emotional_charge: f32,
}

/// Event emitted ONLY when a synchronized spike coalition physically crosses the Thalamic Global Ignition threshold!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalIgnitionEvent {
    pub tick: u64,
    pub workspace_energy: f32,
    pub threshold_crossed: f32,
    pub ignited_labels: Vec<String>,
    pub episode_traces: Vec<String>,
    pub mean_valence: f32,
    pub prediction_tension: f32,
}

/// Continuous deterministic xorshift64* PRNG for authentic thermal/synaptic membrane noise (`xi_i(t)`).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct NeuralNoiseRng {
    state: u64,
}

impl NeuralNoiseRng {
    fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Approximate zero-mean unit-variance Gaussian via Irwin-Hall (sum of 4 uniforms - 2) * sqrt(3).
    #[inline]
    fn next_normal(&mut self) -> f32 {
        let mut s = 0.0f32;
        for _ in 0..4 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
            s += u;
        }
        (s - 2.0) * 1.7320508
    }
}

/// Summary telemetry of one 10 Hz brain simulation step.
#[derive(Debug, Clone, Default)]
pub struct BrainTickReport {
    pub spikes_fired: usize,
    pub active_workspace_slots: usize,
    pub workspace_capacity: usize,
    pub workspace_energy: f32,
    pub ignition_threshold: f32,
    pub prediction_error: f32,
    pub stdp_updates: usize,
    pub ignition: Option<GlobalIgnitionEvent>,
}

/// Complete continuous Spiking Neocortex + Thalamus/GlobalWorkspace + Hippocampus + STDP engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HumanBrainCore {
    pub assemblies: BTreeMap<String, CorticalAssembly>,
    /// Directed cortical synapses `pre_id -> (post_id -> weight)` evolved via real online STDP!
    pub synapses: BTreeMap<String, BTreeMap<String, f32>>,
    /// Active Global Workspace (capacity dynamically modulated by cortisol/noradrenaline: 3..7 slots).
    pub workspace: Vec<WorkspaceSlot>,
    /// Integrated workspace excitation driving Thalamic Global Ignition (decays continuously, NO timer!).
    pub ignition_accumulator: f32,
    /// Dynamic Global Ignition threshold: jumps high right after ignition (global refractory) and relaxes slowly.
    pub ignition_threshold: f32,
    pub tick_count: u64,
    pub total_spikes: u64,
    pub total_ignitions: u64,
    pub total_stdp_updates: u64,
    pub last_firing_rate_hz: f32,
    pub last_prediction_error: f32,
    #[serde(default)]
    pub gaba_inhibition: f32,
    rng: NeuralNoiseRng,
}

impl Default for HumanBrainCore {
    fn default() -> Self {
        Self::new(0xD0A1_B4A1_CAFE_2026)
    }
}

impl HumanBrainCore {
    pub fn new(seed: u64) -> Self {
        Self {
            assemblies: BTreeMap::new(),
            synapses: BTreeMap::new(),
            workspace: Vec::new(),
            ignition_accumulator: 0.0,
            ignition_threshold: 2.35,
            tick_count: 0,
            total_spikes: 0,
            total_ignitions: 0,
            total_stdp_updates: 0,
            last_firing_rate_hz: 0.0,
            last_prediction_error: 0.0,
            gaba_inhibition: 0.0,
            rng: NeuralNoiseRng::new(seed),
        }
    }

    fn normalize_key(raw: &str) -> String {
        raw.to_lowercase()
            .replace('ё', "е")
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect()
    }

    /// Extract meaningful Russian/Latin content stems from text (filters tiny function words).
    pub fn extract_concepts(text: &str) -> Vec<String> {
        let stop = [
            "это", "как", "что", "или", "для", "при", "про", "без", "над", "под", "его", "она",
            "они", "меня", "тебя", "тебе", "мне", "мой", "моя", "твой", "твоя", "быть", "было",
            "были", "есть", "очень", "просто", "если", "когда", "тоже", "даже", "только", "уже",
            "еще", "тут", "там", "вот", "нужно", "может", "сейчас", "потом", "через", "всегда",
            "никогда", "пока", "после", "чтобы", "такой", "такая", "такие", "этот", "этого",
            "который", "которая", "которые", "которого", "которой", "котором", "которых", "которым", "один", "одна", "одно", "одного", "двух", "других", "другого", "например", "обычно", "собой", "себя", "своей", "своего", "всех", "всей", "всем", "этом", "этой", "этих", "таким", "таких", "сегодня", "вчера", "завтра", "дарова", "привет", "объясни", "расскажи", "коротко", "напиши", "помоги", "сделай", "скажи", "покажи", "потому", "значит",
        ];
        let mut out = Vec::new();
        for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
            let k = Self::normalize_key(raw);
            if k.chars().count() < 4 || stop.contains(&k.as_str()) {
                continue;
            }
            if !out.contains(&k) {
                out.push(k);
                if out.len() >= 10 {
                    break;
                }
            }
        }
        out
    }

    fn ensure_assembly(&mut self, id: &str, label: &str, trace: Option<String>) {
        if let Some(a) = self.assemblies.get_mut(id) {
            if a.episode_trace.is_none() && trace.is_some() {
                a.episode_trace = trace;
            }
            return;
        }
        // Cap live cortical population to 256 active assemblies (pruning lowest-salience quiet nodes)
        if self.assemblies.len() >= 256 {
            if let Some(weakest) = self
                .assemblies
                .iter()
                .filter(|(_, a)| !a.ruptured && a.salience < 0.65)
                .min_by(|a, b| a.1.salience.partial_cmp(&b.1.salience).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(k, _)| k.clone())
            {
                self.assemblies.remove(&weakest);
                self.synapses.remove(&weakest);
            }
        }
        self.assemblies.insert(
            id.to_string(),
            CorticalAssembly::new(id.to_string(), label.to_string(), trace),
        );
    }

    fn strengthen_synapse(&mut self, pre: &str, post: &str, delta: f32) {
        if pre == post || !self.assemblies.contains_key(pre) || !self.assemblies.contains_key(post) {
            return;
        }
        let w = self
            .synapses
            .entry(pre.to_string())
            .or_default()
            .entry(post.to_string())
            .or_insert(0.0);
        *w = (*w + delta).clamp(0.0, 1.25);
        self.total_stdp_updates += 1;
    }

    /// Hippocampal sensory encoding & pattern completion:
    /// Injects real depolarization current into activated concepts & recalled lived memories,
    /// computes genuine workspace prediction error (prior workspace vs newly activated pattern),
    /// and wires co-active assemblies via associative Hebbian LTP!
    /// Seed the basal cortical Default Mode Network (DMN) from real `RustBrain` knowledge hubs & synapses
    /// (ZERO fake pets/trauma — purely real long-term knowledge concepts so the cortex isn't an empty 0-neuron void!).
    pub fn bootstrap_from_rust_brain(&mut self, brain: &BrainBridge, max_nodes: usize) -> usize {
        if !self.assemblies.is_empty() {
            return 0;
        }
        let (nodes, edges) = brain.export_dmn_subgraph(max_nodes);
        if nodes.is_empty() {
            return 0;
        }
        for (i, word) in nodes.iter().enumerate() {
            self.ensure_assembly(word, word, None);
            if let Some(a) = self.assemblies.get_mut(word) {
                // Realistic basal resting DMN depolarization spread (subthreshold, ready for natural stochastic ignition)
                a.v = 0.25 + ((i % 7) as f32) * 0.085;
                a.salience = 0.42;
                a.stdp_trace = 0.22 + ((i % 5) as f32) * 0.07;
            }
        }
        for (u, v, w) in edges {
            self.strengthen_synapse(&u, &v, (w * 0.65).clamp(0.08, 0.55));
        }
        nodes.len()
    }
    pub fn receive_sensory_input(
        &mut self,
        text: &str,
        brain: &BrainBridge,
        emotional_valence: f32,
        rupture_signal: f32,
    ) -> (f32, Vec<String>) {
        let concepts = Self::extract_concepts(text);
        let prev_ws_ids: Vec<String> = self.workspace.iter().map(|s| s.assembly_id.clone()).collect();

        // 1. Activate directly perceived concepts + co-activation synapses
        let mut newly_activated = Vec::new();
        for c in &concepts {
            self.ensure_assembly(c, c, None);
            if let Some(a) = self.assemblies.get_mut(c) {
                a.v = (a.v + 1.08).min(1.75);
                a.salience = (a.salience + 0.06).min(1.0);
                a.stdp_trace = (a.stdp_trace + 0.65).min(1.5);
                if emotional_valence.abs() > 0.12 {
                    a.emotional_charge = (a.emotional_charge * 0.72 + emotional_valence * 0.45).clamp(-1.0, 1.0);
                }
                if rupture_signal > 0.35 && a.salience >= 0.30 {
                    a.ruptured = true;
                    a.emotional_charge = (a.emotional_charge - 0.55 * rupture_signal).clamp(-1.0, 1.0);
                }
            }
            newly_activated.push(c.clone());
        }

        // Wire sequential/co-occurring concepts bidirectionally (Hebb: "cells that fire together wire together")
        for i in 0..concepts.len() {
            for j in (i + 1)..concepts.len().min(i + 4) {
                self.strengthen_synapse(&concepts[i], &concepts[j], 0.14);
                self.strengthen_synapse(&concepts[j], &concepts[i], 0.10);
            }
        }

        // 2. Hippocampal CA3 pattern completion from lived episodes in RustBrain!
        let mut recalled_traces = Vec::new();
        for hit in brain.query(text, 6) {
            if (hit.doc_id.starts_with("lived_ep_")
                || hit.doc_id.starts_with("user_mem_")
                || hit.doc_id.starts_with("lived_thought_"))
                && hit.score >= 0.18
            {
                let ep_id = format!("mem_{}", hit.doc_id);
                let short_lbl: String = hit.text.chars().take(42).collect();
                self.ensure_assembly(&ep_id, &short_lbl, Some(hit.text.clone()));
                if let Some(a) = self.assemblies.get_mut(&ep_id) {
                    a.v = (a.v + 0.88 * hit.score.min(1.0)).min(1.65);
                    a.salience = (a.salience + 0.08).min(1.0);
                    a.stdp_trace = (a.stdp_trace + 0.5).min(1.5);
                }
                for c in concepts.iter().take(3) {
                    self.strengthen_synapse(c, &ep_id, 0.18);
                    self.strengthen_synapse(&ep_id, c, 0.18);
                }
                recalled_traces.push(hit.text);
                newly_activated.push(ep_id);
            }
        }

        // 3. Compute genuine Hippocampal Prediction Error: how much did this input diverge from active expectations?
        let overlap = if prev_ws_ids.is_empty() || newly_activated.is_empty() {
            0.0
        } else {
            let hits = newly_activated
                .iter()
                .filter(|id| prev_ws_ids.contains(id))
                .count() as f32;
            hits / (newly_activated.len().max(1) as f32)
        };
        let pred_err = if prev_ws_ids.is_empty() {
            0.15
        } else {
            ((1.0 - overlap) * 0.75 + rupture_signal * 0.55).clamp(0.0, 1.0)
        };
        self.last_prediction_error = pred_err;
        (pred_err, recalled_traces)
    }

    /// Inject the cortex's own verbalized thought back into `SpikingCortex` (closed thalamocortical loop!).
    pub fn reinject_thought_feedback(&mut self, thought: &str, valence: f32, rupture: f32, dopamine: f32) {
        let concepts = Self::extract_concepts(thought);
        let ltp_rate = 0.06 + 0.10 * dopamine;
        let mut touched = Vec::new();
        let mut new_added = 0usize;
        for c in &concepts {
            if !self.assemblies.contains_key(c) {
                if new_added >= 2 {
                    continue;
                }
                self.ensure_assembly(c, c, None);
                new_added += 1;
            }
            if let Some(a) = self.assemblies.get_mut(c) {
                if a.refractory_s <= 0.0 && self.gaba_inhibition < 1.2 {
                    a.v = (a.v + 0.18).min(0.95);
                }
                a.stdp_trace = (a.stdp_trace + 0.28).min(1.2);
                if valence.abs() > 0.14 {
                    a.emotional_charge = (a.emotional_charge * 0.78 + valence * 0.30).clamp(-1.0, 1.0);
                }
                if rupture > 0.35 {
                    a.ruptured = true;
                }
                touched.push(c.clone());
            }
        }
        for i in 0..touched.len() {
            for j in (i + 1)..touched.len().min(i + 3) {
                self.strengthen_synapse(&touched[i], &touched[j], ltp_rate);
                self.strengthen_synapse(&touched[j], &touched[i], ltp_rate * 0.65);
            }
        }
    }

    /// Advance the continuous LIF Spiking Neocortex + STDP + Thalamic Global Workspace by `dt_secs` (typically 0.1s at 10 Hz).
    /// Returns real spikes, workspace state, and `Some(GlobalIgnitionEvent)` ONLY when a coalition physically crosses threshold!
    pub fn step_neural_tick(&mut self, dt_secs: f32, somatic: &SomaticAffectCore) -> BrainTickReport {
        let dt = dt_secs.clamp(0.01, 0.5);
        self.tick_count += 1;

        let cort = somatic.chem.cortisol;
        let dopa = somatic.chem.dopamine;
        let nora = somatic.chem.noradrenaline;
        let sero = somatic.chem.serotonin;

        // Neuromodulated biophysical constants:
        let tau_m = 6.5 - 1.5 * nora; // faster membrane dynamics under arousal
        let leak_factor = (-dt / tau_m.max(1.5)).exp();
        let adapt_decay = (-dt / 14.0).exp();
        let trace_decay = (-dt / 18.0).exp();
        let syn_gain = 0.52 + 0.45 * dopa + 0.25 * nora;
        let noise_sigma = 0.055 + 0.045 * dopa + 0.03 * cort - 0.025 * sero;
        let ltp_lr = 0.04 + 0.09 * dopa;
        // GABAergic inhibitory interneuron pool decays with tau = 24s (Wilson-Cowan E/I balance)
        self.gaba_inhibition *= (-dt / 38.0).exp();
        let gaba_current = 0.24 * self.gaba_inhibition;

        // 1. Collect synaptic currents from assemblies that are currently strongly depolarized / recently active
        let ids: Vec<String> = self.assemblies.keys().cloned().collect();
        let mut syn_currents: HashMap<String, f32> = HashMap::new();
        for pre_id in &ids {
            let pre = &self.assemblies[pre_id];
            if pre.stdp_trace > 0.12 {
                if let Some(targets) = self.synapses.get(pre_id) {
                    let drive = pre.stdp_trace * 0.68 * syn_gain;
                    for (post_id, &w) in targets {
                        *syn_currents.entry(post_id.clone()).or_insert(0.0) += w * drive;
                    }
                }
            }
        }

        // 2. Integrate LIF membrane equations & detect spikes
        let mut spiked_ids = Vec::new();
        for id in &ids {
            let i_syn = syn_currents.get(id).copied().unwrap_or(0.0);
            let noise = self.rng.next_normal() * noise_sigma * dt.sqrt();
            let a = self.assemblies.get_mut(id).unwrap();

            a.stdp_trace *= trace_decay;
            a.adaptation *= adapt_decay;

            if a.refractory_s > 0.0 {
                a.refractory_s = (a.refractory_s - dt).max(0.0);
                a.v *= leak_factor;
                continue;
            }

            // Tonic drive from real biological neuromodulation:
            // - Ruptured / painful memories receive tonic cortisol rumination current (cannot stop thinking about loss!)
            // - High-salience lived memories carry gentle baseline DMN reverberation when dopamine/curiosity is alive
            let mut i_tonic = 0.032 * a.salience * (0.45 + dopa);
            if a.ruptured || a.emotional_charge < -0.25 {
                i_tonic += (0.26 * cort + 0.22 * somatic.grief_load) * a.salience;
            } else if a.emotional_charge > 0.25 {
                i_tonic += 0.045 * dopa * a.salience;
            }

            let dv = (i_syn + i_tonic - 0.42 * a.adaptation - gaba_current) * dt + noise;
            a.v = (a.v * leak_factor + dv).clamp(-0.6, 2.2);

            // Dynamic spike threshold: cortisol lowers threshold for painful/ruptured nodes; serotonin stabilizes!
            let mut v_th = 1.0 + 0.12 * (sero - 0.5) - 0.10 * (nora - 0.14);
            if a.ruptured || a.emotional_charge < -0.25 {
                v_th -= 0.22 * cort;
            }
            v_th = v_th.clamp(0.62, 1.25);

            if a.v >= v_th {
                a.v = -0.25; // reset potential
                a.adaptation = (a.adaptation + 0.55).min(2.0);
                a.refractory_s = 1.6 + 1.2 * sero; // assembly-level refractory period
                a.stdp_trace = (a.stdp_trace + 1.0).min(2.0);
                a.spike_count += 1;
                spiked_ids.push(id.clone());
            }
        }

        // 3. Propagate instant post-synaptic spike currents + online STDP (LTP!)
        let mut stdp_updates = 0usize;
        if !spiked_ids.is_empty() {
            self.total_spikes += spiked_ids.len() as u64;
            // Excitatory spikes recruit GABAergic interneurons proportionally (prevents cortical epilepsy!)
            self.gaba_inhibition = (self.gaba_inhibition + 0.05 * (spiked_ids.len() as f32)).min(3.5);
            let active_pre: Vec<(String, f32)> = self
                .assemblies
                .iter()
                .filter(|(_, a)| a.stdp_trace > 0.18)
                .map(|(k, a)| (k.clone(), a.stdp_trace))
                .collect();

            for post_id in &spiked_ids {
                // Instant EPSP propagation to downstream targets
                if let Some(targets) = self.synapses.get(post_id).cloned() {
                    for (dst, w) in targets {
                        if let Some(d) = self.assemblies.get_mut(&dst) {
                            if d.refractory_s <= 0.0 {
                                d.v = (d.v + w * 0.58 * syn_gain).min(2.0);
                            }
                        }
                    }
                }
                // Pre-before-Post STDP potentiation
                for (pre_id, pre_trace) in &active_pre {
                    if pre_id != post_id {
                        let w = self
                            .synapses
                            .entry(pre_id.clone())
                            .or_default()
                            .entry(post_id.clone())
                            .or_insert(0.0);
                        if *w > 0.01 || *pre_trace > 0.55 {
                            *w = (*w + ltp_lr * pre_trace.min(1.0) * 0.25).clamp(0.0, 1.25);
                            stdp_updates += 1;
                        }
                    }
                }
            }
            self.total_stdp_updates += stdp_updates as u64;
        }

        // Periodic gentle homeostatic synaptic decay (LTD) every 50 ticks (5s) so weights stay stable forever
        if self.tick_count % 50 == 0 {
            for targets in self.synapses.values_mut() {
                targets.retain(|_, w| {
                    *w *= 0.996;
                    *w > 0.015
                });
            }
        }

        // 4. Thalamic Global Workspace gating (7 +/- 2 capacity; narrows to 3 under high fog/cortisol!)
        let ws_capacity = (7.0 - 4.0 * somatic.symptoms.cognitive_fog).round().clamp(3.0, 7.0) as usize;
        let ws_decay = (-dt / 14.0).exp();
        for slot in &mut self.workspace {
            slot.energy *= ws_decay;
        }
        for sid in &spiked_ids {
            if let Some(a) = self.assemblies.get(sid) {
                let boost = 0.55 + 0.55 * a.salience + 0.35 * a.emotional_charge.abs();
                if let Some(slot) = self.workspace.iter_mut().find(|s| s.assembly_id == *sid) {
                    slot.energy = (slot.energy + boost).min(2.5);
                    slot.emotional_charge = a.emotional_charge;
                } else {
                    self.workspace.push(WorkspaceSlot {
                        assembly_id: a.id.clone(),
                        label: a.label.clone(),
                        episode_trace: a.episode_trace.clone(),
                        energy: boost,
                        emotional_charge: a.emotional_charge,
                    });
                }
            }
        }
        // Winner-take-all lateral inhibition in Thalamus
        self.workspace.retain(|s| s.energy > 0.14);
        self.workspace.sort_by(|a, b| b.energy.partial_cmp(&a.energy).unwrap_or(std::cmp::Ordering::Equal));
        if self.workspace.len() > ws_capacity {
            self.workspace.truncate(ws_capacity);
        }

        // 5. Physics-based Global Ignition (ZERO timers! Pure workspace energy vs biological refractory threshold!)
        let ws_energy: f32 = self.workspace.iter().take(4).map(|s| s.energy).sum();
        // Accumulator integrates sustained multi-node cortical synchrony and leaks when quiet
        self.ignition_accumulator = self.ignition_accumulator * (-dt / 8.0).exp() + (ws_energy * 0.14 * dt);
        if !spiked_ids.is_empty() {
            self.ignition_accumulator += 0.28 * (spiked_ids.len() as f32).min(3.0);
        }
        // Post-ignition global refractory threshold relaxes slowly back toward biological baseline.
        // Boredom/satiety & nocturnal melatonin organically RAISE the threshold so the mind knows when to rest in silence!
        let base_th = (2.45
            - 0.55 * cort
            - 0.20 * (dopa - 0.5).max(0.0)
            + 1.85 * somatic.boredom_load
            + 0.65 * (somatic.melatonin_level - 0.55).max(0.0))
            .clamp(1.65, 5.20);
        self.ignition_threshold += (base_th - self.ignition_threshold) * (1.0 - (-dt / 60.0).exp());

        let mut ignition = None;
        if self.ignition_accumulator >= self.ignition_threshold && self.workspace.len() >= 2 {
            let ignited_labels: Vec<String> = self.workspace.iter().take(3).map(|s| s.label.clone()).collect();
            let episode_traces: Vec<String> = self
                .workspace
                .iter()
                .filter_map(|s| s.episode_trace.clone())
                .take(2)
                .collect();
            let mean_valence = self.workspace.iter().take(3).map(|s| s.emotional_charge).sum::<f32>()
                / (self.workspace.len().min(3).max(1) as f32);

            let th_crossed = self.ignition_threshold;
            let energy_now = self.ignition_accumulator;
            // Global post-ignition hyperpolarization + strong local habituation (prevents epileptic loops on same cluster
            // and shifts subsequent spikes organically onto newly associated concepts!)
            self.ignition_accumulator = 0.0;
            self.ignition_threshold = 7.8;
            self.gaba_inhibition = (self.gaba_inhibition + 1.95).min(4.0);
            for slot in self.workspace.iter_mut().take(3) {
                slot.energy *= 0.18;
                if let Some(a) = self.assemblies.get_mut(&slot.assembly_id) {
                    a.adaptation = (a.adaptation + 1.65).min(3.0);
                    a.refractory_s = a.refractory_s.max(7.5);
                    a.v = -0.35;
                }
            }
            self.total_ignitions += 1;

            ignition = Some(GlobalIgnitionEvent {
                tick: self.tick_count,
                workspace_energy: energy_now,
                threshold_crossed: th_crossed,
                ignited_labels,
                episode_traces,
                mean_valence,
                prediction_tension: self.last_prediction_error,
            });
        }

        let inst_rate = (spiked_ids.len() as f32) / dt;
        self.last_firing_rate_hz = self.last_firing_rate_hz * 0.90 + inst_rate * 0.10;

        BrainTickReport {
            spikes_fired: spiked_ids.len(),
            active_workspace_slots: self.workspace.len(),
            workspace_capacity: ws_capacity,
            workspace_energy: self.ignition_accumulator,
            ignition_threshold: self.ignition_threshold,
            prediction_error: self.last_prediction_error,
            stdp_updates,
            ignition,
        }
    }

    pub fn synapse_count(&self) -> usize {
        self.synapses.values().map(|m| m.len()).sum()
    }
}