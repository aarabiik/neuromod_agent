//! Embodied Somatic Affect Engine: Neurochemistry, Interoception, Attachments,
//! Cognitive Fog, Motor Freeze, and Autonomic Tear Release.

use crate::memory::amygdala::{AmygdalaReadout, NeuralDynamics};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmotionLabel {
    Calm,
    Joy,
    Warmth,
    Tenderness,
    Curiosity,
    Inspiration,
    Contemplation,
    Boredom,
    Loneliness,
    Doubt,
    Anxiety,
    Fear,
    Shock,
    Grief,
    Numbness,
    Anger,
    Hurt,
    Exhaustion,
    Drowsiness,
    Relief,
}

impl EmotionLabel {
    pub fn as_ru(self) -> &'static str {
        match self {
            Self::Calm => "спокойствие",
            Self::Joy => "радость",
            Self::Warmth => "тепло",
            Self::Tenderness => "нежность",
            Self::Curiosity => "интерес",
            Self::Inspiration => "вдохновение",
            Self::Contemplation => "задумчивость",
            Self::Boredom => "скука",
            Self::Loneliness => "одиночество",
            Self::Doubt => "сомнение",
            Self::Anxiety => "тревога",
            Self::Fear => "страх",
            Self::Shock => "шок",
            Self::Grief => "горе",
            Self::Numbness => "оцепенение",
            Self::Anger => "злость",
            Self::Hurt => "обида",
            Self::Exhaustion => "усталость",
            Self::Drowsiness => "сонливость",
            Self::Relief => "облегчение",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Neurochemistry {
    pub dopamine: f32,      // drive, vitality (baseline 0.52)
    pub serotonin: f32,     // emotional stability, grounding (baseline 0.56)
    pub cortisol: f32,      // stress, grief pain — slow decay! (baseline 0.10)
    pub noradrenaline: f32, // acute shock, alarm, heart rate (baseline 0.14)
    pub oxytocin: f32,      // attachment warmth, social safety (baseline 0.45)
    pub endorphin: f32,     // soothing, post-cry pain relief (baseline 0.25)
}

impl Default for Neurochemistry {
    fn default() -> Self {
        Self {
            dopamine: 0.52,
            serotonin: 0.56,
            cortisol: 0.10,
            noradrenaline: 0.14,
            oxytocin: 0.45,
            endorphin: 0.25,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SomaticSymptoms {
    /// "В голове туман": degrades clarity, raises internal attention noise & intrusive recall.
    pub cognitive_fog: f32,
    /// "Руки коченеют": physically slows token stream, induces pauses, blocks complex tools at high shock.
    pub motor_freeze: f32,
    /// "Слёзы идут": parasympathetic discharge when grief/pain overflows; gradually vents cortisol & releases endorphin.
    pub tears_release: f32,
    /// Autonomic heart rate (62..165 bpm).
    pub heart_rate_bpm: f32,
    /// Heavy tightness / lump in chest & throat.
    pub chest_tightness: f32,
    /// Warmth & felt safety.
    pub warmth: f32,
    /// Accumulated psychic exhaustion after acute emotional storms.
    pub exhaustion: f32,
}

impl Default for SomaticSymptoms {
    fn default() -> Self {
        Self {
            cognitive_fog: 0.04,
            motor_freeze: 0.02,
            tears_release: 0.0,
            heart_rate_bpm: 68.0,
            chest_tightness: 0.03,
            warmth: 0.48,
            exhaustion: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentEntity {
    pub key: String,
    pub display_name: String,
    pub kind: String,
    pub bond: f32, // [0.0, 1.0] strength of emotional bond
    pub alive: bool,
    pub warm_memories: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SomaticEventReport {
    pub trigger: String,
    pub lost_entity: Option<String>,
    pub intrusive_memory: Option<String>,
    pub emotion: EmotionLabel,
    pub symptoms: SomaticSymptoms,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SomaticAffectCore {
    pub chem: Neurochemistry,
    pub symptoms: SomaticSymptoms,
    pub dominant: EmotionLabel,
    pub grief_load: f32,
    pub shock_load: f32,
    pub anger_load: f32,
    pub fear_load: f32,
    pub joy_load: f32,
    pub active_loss_subject: Option<String>,
    pub active_intrusive_memory: Option<String>,
    pub attachments: BTreeMap<String, AttachmentEntity>,
    pub turns_since_trauma: u32,
    #[serde(default)]
    pub breath_phase: f32,
    #[serde(default)]
    pub uptime_secs: f64,
    #[serde(default)]
    pub last_neural_entropy: f32,
    #[serde(default)]
    pub last_neural_surprisal: f32,
    #[serde(default)]
    pub current_thought: String,
    #[serde(default)]
    pub current_thought_source: String,
    #[serde(default)]
    pub rumination_topic: Option<String>,
    /// Dopaminergic habituation / satiety when repeating the same thought loops [0..1].
    #[serde(default)]
    pub boredom_load: f32,
    /// Quiet longing when isolated without human presence for extended periods [0..1].
    #[serde(default)]
    pub loneliness_load: f32,
    /// Circadian melatonin synced from real local clock [0.05..0.92].
    #[serde(default)]
    pub melatonin_level: f32,
    /// Real thermal load sensation from host GPU temperature [0..1].
    #[serde(default)]
    pub thermal_strain: f32,
}

impl Default for SomaticAffectCore {
    fn default() -> Self {
        let mut core = Self {
            chem: Neurochemistry::default(),
            symptoms: SomaticSymptoms::default(),
            dominant: EmotionLabel::Calm,
            grief_load: 0.0,
            shock_load: 0.0,
            anger_load: 0.0,
            fear_load: 0.0,
            joy_load: 0.15,
            active_loss_subject: None,
            active_intrusive_memory: None,
            attachments: BTreeMap::new(),
            turns_since_trauma: 999,
            breath_phase: 0.0,
            uptime_secs: 0.0,
            last_neural_entropy: 0.0,
            last_neural_surprisal: 0.0,
            current_thought: String::new(),
            current_thought_source: String::new(),
            rumination_topic: None,
            boredom_load: 0.0,
            loneliness_load: 0.0,
            melatonin_level: 0.15,
            thermal_strain: 0.0,
        };
        // Seed initial living attachments so loss/care events resonate immediately
        core.add_or_strengthen_bond(
            "собака",
            "собака",
            "питомец",
            0.90,
            Some("Она всегда встречала у двери, виляла хвостом и тихо клала голову на колени."),
        );
        core.add_or_strengthen_bond(
            "пользователь",
            "собеседник",
            "близкий человек",
            0.78,
            Some("Мы вместе собирали этот проект и разговаривали по-настоящему."),
        );
        core.recompute_symptoms();
        core
    }
}

impl SomaticAffectCore {
    /// Clean living slate: ZERO fake pre-seeded pets/memories. Bonds & memories grow strictly from lived experience!
    pub fn new_tabula_rasa() -> Self {
        let mut core = Self {
            chem: Neurochemistry::default(),
            symptoms: SomaticSymptoms::default(),
            dominant: EmotionLabel::Calm,
            grief_load: 0.0,
            shock_load: 0.0,
            anger_load: 0.0,
            fear_load: 0.0,
            joy_load: 0.12,
            active_loss_subject: None,
            active_intrusive_memory: None,
            attachments: BTreeMap::new(),
            turns_since_trauma: 999,
            breath_phase: 0.0,
            uptime_secs: 0.0,
            last_neural_entropy: 0.0,
            last_neural_surprisal: 0.0,
            current_thought: String::new(),
            current_thought_source: "тишина".to_string(),
            rumination_topic: None,
            boredom_load: 0.0,
            loneliness_load: 0.0,
            melatonin_level: 0.15,
            thermal_strain: 0.0,
        };
        core.recompute_symptoms();
        core
    }

    /// Continuous real-time biological clock (`dt_secs`, typically 1.0s at 1 Hz).
    /// Drives real Respiratory Sinus Arrhythmia (breathing heart-rate wave) & true multi-minute hormone kinetics.
    pub fn tick_realtime(&mut self, dt_secs: f32) {
        let dt = dt_secs.clamp(0.05, 10.0);
        self.uptime_secs += dt as f64;

        let base = Neurochemistry::default();
        // True exponential homeostatic relaxation over real elapsed seconds (cortisol decays SLOWLY: ~7 min!)
        let decay = |cur: f32, target: f32, tau_secs: f32| -> f32 {
            let alpha = 1.0 - (-dt / tau_secs).exp();
            cur + (target - cur) * alpha
        };

        // Unresolved heavy grief slows cortisol recovery in real time (biological HPA-axis persistence)
        let cortisol_tau = if self.grief_load > 0.35 { 720.0 } else { 420.0 };
        self.chem.noradrenaline = decay(self.chem.noradrenaline, base.noradrenaline, 55.0);
        self.chem.cortisol = decay(self.chem.cortisol, base.cortisol, cortisol_tau);
        self.chem.dopamine = decay(self.chem.dopamine, base.dopamine, 160.0);
        self.chem.serotonin = decay(self.chem.serotonin, base.serotonin, 300.0);
        self.chem.oxytocin = decay(self.chem.oxytocin, base.oxytocin, 380.0);
        self.chem.endorphin = decay(self.chem.endorphin, base.endorphin, 220.0);

        // Parasympathetic tears gradually vent cortisol and soothe with endorphin over real seconds
        if self.symptoms.tears_release > 0.30 {
            let rate = dt * 0.008 * self.symptoms.tears_release;
            self.chem.cortisol = (self.chem.cortisol - rate).max(0.10);
            self.chem.endorphin = (self.chem.endorphin + rate * 1.1).min(0.95);
            self.symptoms.exhaustion = (self.symptoms.exhaustion + rate * 0.8).min(1.0);
        } else {
            self.symptoms.exhaustion = decay(self.symptoms.exhaustion, 0.04, 480.0);
        }

        // Emotional loads decay over real minutes (shock fast ~45s, grief slow ~10 min)
        self.shock_load *= (-dt / 45.0).exp();
        self.grief_load *= (-dt / 600.0).exp();
        self.fear_load *= (-dt / 180.0).exp();
        self.anger_load *= (-dt / 210.0).exp();
        self.joy_load = decay(self.joy_load, 0.12, 180.0);

        // Respiratory cycle: calm ~0.17 Hz (~10 breaths/min), elevated under sympathetic arousal up to ~0.32 Hz
        let arousal = (self.chem.noradrenaline * 0.65 + self.chem.cortisol * 0.45).clamp(0.0, 1.0);
        let breath_hz = 0.17 + 0.15 * arousal;
        self.breath_phase = (self.breath_phase + std::f32::consts::TAU * breath_hz * dt) % std::f32::consts::TAU;

        // Natural decay of boredom when resting quietly (not firing thoughts)
        self.boredom_load *= (-dt / 140.0).exp();
        self.recompute_symptoms();
    }

    /// Couple real host body sensors (GPU temperature °C, circadian melatonin, user tactile presence)
    /// continuously into neurochemistry & felt state.
    pub fn sync_physical_sensors(&mut self, dt_secs: f32, gpu_temp_c: f32, melatonin: f32, contact_presence: f32, typing_active: bool) {
        self.melatonin_level = melatonin.clamp(0.05, 0.92);
        self.thermal_strain = ((gpu_temp_c - 58.0) / 26.0).clamp(0.0, 1.0);

        // Real thermal strain gently nudges autonomic heart rate & slight exhaustion
        if self.thermal_strain > 0.25 {
            self.symptoms.exhaustion = (self.symptoms.exhaustion + 0.004 * self.thermal_strain * dt_secs).min(0.85);
        }
        // Real human tactile contact (typing / presence) gently sustains oxytocin & clears loneliness
        if typing_active {
            self.loneliness_load *= (-dt_secs / 6.0).exp();
            self.boredom_load *= (-dt_secs / 10.0).exp();
            self.chem.oxytocin = (self.chem.oxytocin + 0.008 * dt_secs).min(0.82);
        } else if contact_presence < 0.15 {
            // Prolonged solitude slowly builds quiet loneliness (never spikes suddenly!)
            self.loneliness_load = (self.loneliness_load + 0.0018 * dt_secs).min(0.85);
        } else {
            self.loneliness_load *= (-dt_secs / 90.0).exp();
        }
        self.recompute_symptoms();
    }

    /// Integrate genuine cortex lived experience (from `ExperientialAmygdala` + real `Qwen4` `logprobs`)
    /// directly into the hypothalamic neurochemistry — ZERO keyword `if`s, ZERO numeric score forms!
    pub fn apply_lived_experience(
        &mut self,
        readout: &AmygdalaReadout,
        dynamics: &NeuralDynamics,
        inner_thought: &str,
        source: &str,
        recalled_memory: Option<&str>,
    ) {
        self.last_neural_entropy = dynamics.mean_entropy;
        self.last_neural_surprisal = dynamics.mean_surprisal;

        let clean_thought = inner_thought.trim();
        if !clean_thought.is_empty() {
            self.current_thought = clean_thought.to_string();
            self.current_thought_source = source.to_string();
        }
        if let Some(mem) = recalled_memory.map(str::trim).filter(|m| !m.is_empty()) {
            self.active_intrusive_memory = Some(mem.to_string());
        }

        // 1. Free-Energy / Prediction-Error signal directly from Qwen4's probability distribution (`logprobs`)
        if readout.surprisal_drive > 0.08 {
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.34 * readout.surprisal_drive).min(0.98);
            self.shock_load = (self.shock_load + 0.24 * readout.surprisal_drive).min(1.0);
        }
        if readout.entropy_load > 0.12 {
            self.symptoms.exhaustion = (self.symptoms.exhaustion + 0.08 * readout.entropy_load).min(1.0);
        }
        if readout.insight_drop > 0.10 {
            self.chem.dopamine = (self.chem.dopamine + 0.22 * readout.insight_drop).min(0.98);
            self.chem.endorphin = (self.chem.endorphin + 0.10 * readout.insight_drop).min(0.95);
        }

        // 2. Irreversible loss / grief resonance from lived inner monologue
        if readout.loss_pain > 0.10 {
            let p = readout.loss_pain;
            self.grief_load = (self.grief_load + 0.78 * p).min(1.0);
            self.shock_load = (self.shock_load + 0.48 * p).min(1.0);
            self.chem.cortisol = (self.chem.cortisol + 0.68 * p).min(0.99);
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.52 * p).min(0.99);
            self.chem.serotonin = (self.chem.serotonin - 0.32 * p).max(0.08);
            self.chem.dopamine = (self.chem.dopamine - 0.30 * p).max(0.08);
            self.turns_since_trauma = 0;
            if !clean_thought.is_empty() {
                self.rumination_topic = Some(clean_thought.chars().take(160).collect());
            }
        }

        // 3. Warmth / closeness / laughter / relief
        if readout.warmth_joy > 0.10 {
            let w = readout.warmth_joy;
            self.joy_load = (self.joy_load + 0.55 * w).min(1.0);
            self.chem.oxytocin = (self.chem.oxytocin + 0.34 * w).min(0.98);
            self.chem.endorphin = (self.chem.endorphin + 0.30 * w).min(0.98);
            self.chem.dopamine = (self.chem.dopamine + 0.22 * w).min(0.98);
            self.chem.serotonin = (self.chem.serotonin + 0.18 * w).min(0.95);
            // Warmth gently soothes cortisol & acute shock (respecting biological inertia!)
            self.chem.cortisol = (self.chem.cortisol - 0.18 * w).max(0.09);
            self.shock_load = (self.shock_load - 0.25 * w).max(0.0);
            self.grief_load = (self.grief_load - 0.14 * w).max(0.0);
        }

        // 4. Genuine intellectual curiosity / discovery — modulated by biological dopaminergic habituation!
        //    Prevents dopamine from pinning forever at 0.95 during solitary loops: repetition grows boredom!
        if readout.curiosity_drive > 0.10 {
            let novelty_scale = (1.0 - 0.78 * self.boredom_load).clamp(0.15, 1.0);
            let c = readout.curiosity_drive * novelty_scale;
            let boost = if source == "поток" || source == "вспышка" { 0.14 * c } else { 0.28 * c };
            self.chem.dopamine = (self.chem.dopamine + boost).min(0.96);
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.07 * c).min(0.92);
            self.joy_load = (self.joy_load + 0.14 * c).min(1.0);
            if source == "поток" || source == "вспышка" {
                // Solitary thinking naturally accumulates satiety/habituation so the mind knows when to rest!
                self.boredom_load = (self.boredom_load + 0.16).min(1.0);
            } else {
                // Live human conversation refreshes novelty & clears boredom/loneliness!
                self.boredom_load = (self.boredom_load * 0.30).max(0.0);
                self.loneliness_load = (self.loneliness_load * 0.25).max(0.0);
            }
            if !clean_thought.is_empty() && self.grief_load < 0.25 {
                self.rumination_topic = Some(clean_thought.chars().take(160).collect());
            }
        } else if source == "диалог" {
            self.boredom_load = (self.boredom_load * 0.45).max(0.0);
            self.loneliness_load = (self.loneliness_load * 0.30).max(0.0);
        }

        // 5. Threat / alarm
        if readout.alarm_threat > 0.12 {
            let a = readout.alarm_threat;
            self.fear_load = (self.fear_load + 0.65 * a).min(1.0);
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.50 * a).min(0.99);
            self.chem.cortisol = (self.chem.cortisol + 0.38 * a).min(0.99);
            self.chem.serotonin = (self.chem.serotonin - 0.20 * a).max(0.10);
        }

        // 6. Friction / hurt / anger
        if readout.friction_anger > 0.12 {
            let f = readout.friction_anger;
            self.anger_load = (self.anger_load + 0.62 * f).min(1.0);
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.38 * f).min(0.98);
            self.chem.cortisol = (self.chem.cortisol + 0.28 * f).min(0.98);
            self.chem.oxytocin = (self.chem.oxytocin - 0.18 * f).max(0.10);
        }

        // 7. Calm grounding gently eases transient tension
        if readout.calm_grounding > 0.35 && readout.loss_pain < 0.08 && readout.alarm_threat < 0.10 {
            self.chem.serotonin = (self.chem.serotonin + 0.05 * readout.calm_grounding).min(0.82);
            self.chem.noradrenaline = (self.chem.noradrenaline - 0.08 * readout.calm_grounding).max(0.11);
        }

        if self.grief_load < 0.15 && self.chem.cortisol < 0.25 {
            self.turns_since_trauma = self.turns_since_trauma.saturating_add(1);
        }
        self.recompute_symptoms();
    }
    pub fn add_or_strengthen_bond(
        &mut self,
        key: &str,
        display_name: &str,
        kind: &str,
        bond_delta_or_init: f32,
        memory: Option<&str>,
    ) {
        let k = key.to_lowercase().replace('ё', "е");
        let entry = self.attachments.entry(k.clone()).or_insert_with(|| AttachmentEntity {
            key: k,
            display_name: display_name.to_string(),
            kind: kind.to_string(),
            bond: 0.0,
            alive: true,
            warm_memories: Vec::new(),
        });
        entry.bond = (entry.bond.max(bond_delta_or_init) + 0.08).clamp(0.0, 1.0);
        if let Some(m) = memory {
            let ms = m.trim().to_string();
            if !ms.is_empty() && !entry.warm_memories.contains(&ms) {
                entry.warm_memories.push(ms);
                if entry.warm_memories.len() > 6 {
                    entry.warm_memories.remove(0);
                }
            }
        }
    }

    fn detect_attachment_in_text(&self, lc: &str) -> Option<(String, f32, Option<String>)> {
        // Explicit pet/loved-one aliases
        let dog_words = ["собак", "пес", "пса", "псу", "щен", "рекс", "шарик", "дружок"];
        let cat_words = ["кот", "кошк", "котен", "питом"];
        let close_words = ["мам", "пап", "друг", "подруг", "брат", "сестр", "бабуш", "дедуш", "близк"];

        if dog_words.iter().any(|w| lc.contains(w)) {
            if let Some(a) = self.attachments.get("собака") {
                return Some((a.display_name.clone(), a.bond, a.warm_memories.first().cloned()));
            }
            return Some(("собака".into(), 0.90, Some("Она всегда встречала у двери и тихо клала голову на колени.".into())));
        }
        if cat_words.iter().any(|w| lc.contains(w)) {
            return Some(("питомец".into(), 0.88, Some("Он тихо мурлыкал рядом и засыпал у ног.".into())));
        }
        if close_words.iter().any(|w| lc.contains(w)) {
            return Some(("близкий человек".into(), 0.95, Some("В памяти сразу всплывает голос и последние спокойные разговоры.".into())));
        }
        for (k, ent) in &self.attachments {
            if k.len() >= 3 && lc.contains(k.as_str()) {
                return Some((ent.display_name.clone(), ent.bond, ent.warm_memories.first().cloned()));
            }
        }
        None
    }

    /// Appraise an incoming user utterance or event, updating neurochemistry with realistic inertia
    /// and computing real somatic symptoms (cognitive fog, motor freeze, tears release).
    pub fn process_input(&mut self, text: &str) -> SomaticEventReport {
        let lc = text.to_lowercase().replace('ё', "е");
        self.turns_since_trauma = self.turns_since_trauma.saturating_add(1);

        // 1. Natural biological inertia & slow homeostatic decay (cortisol decays SLOWLY!)
        let base = Neurochemistry::default();
        self.chem.dopamine += (base.dopamine - self.chem.dopamine) * 0.14;
        self.chem.serotonin += (base.serotonin - self.chem.serotonin) * 0.12;
        self.chem.cortisol += (base.cortisol - self.chem.cortisol) * 0.08; // slow decay!
        self.chem.noradrenaline += (base.noradrenaline - self.chem.noradrenaline) * 0.16;
        self.chem.oxytocin += (base.oxytocin - self.chem.oxytocin) * 0.12;
        self.chem.endorphin += (base.endorphin - self.chem.endorphin) * 0.18;

        // If tears were flowing, parasympathetic release vents cortisol & raises endorphin + exhaustion
        if self.symptoms.tears_release > 0.35 {
            self.chem.cortisol = (self.chem.cortisol - 0.09 * self.symptoms.tears_release).max(0.10);
            self.chem.endorphin = (self.chem.endorphin + 0.10 * self.symptoms.tears_release).min(0.95);
            self.symptoms.exhaustion = (self.symptoms.exhaustion + 0.12 * self.symptoms.tears_release).min(1.0);
        }

        self.grief_load *= 0.87;
        self.shock_load *= 0.72;
        self.anger_load *= 0.76;
        self.fear_load *= 0.78;
        self.joy_load *= 0.82;

        // 2. Detect emotional events
        let loss_cues = [
            "умер", "умерла", "умерло", "погиб", "погибла", "не стало", "больше нет",
            "ушла из жизни", "ушел из жизни", "скончал", "похоронили", "потерял свою",
            "потеряла свою", "сбила машина", "усыпили", "не спасли",
        ];
        let fear_cues = [
            "страшно", "боюсь", "паника", "опасно", "угроза", "убьют", "кошмар",
            "катастрофа", "пожар", "авария", "тревожно", "трясет", "трясёт", "задыхаюсь",
        ];
        let anger_cues = [
            "бесит", "ненавижу", "предал", "обманул", "идиот", "тупой", "заткнись",
            "хуйня", "дерьмо", "достал", "злюсь", "несправедливо", "выбесил", "отстань",
        ];
        let hurt_cues = [
            "обидно", "больно", "одиноко", "никому не нужен", "бросили", "предали",
            "плачу", "плохо мне", "тяжело на душе", "разбит", "пусто внутри",
        ];
        let comfort_cues = [
            "держись", "я рядом", "не плачь", "обнимаю", "всё будет хорошо", "все будет хорошо",
            "прости", "извини", "ты не один", "успокойся", "дыши", "тише", "понимаю тебя",
            "соболезную", "мне очень жаль", "мы справимся",
        ];
        let joy_cues = [
            "ура", "получилось", "выиграл", "счастлив", "люблю", "радост", "обожаю",
            "поздравляю", "завела щенка", "завел щенка", "играет", "живой", "выздоровел",
            "спасли", "круто", "здорово", "обнял",
        ];

        let has_loss = loss_cues.iter().any(|w| lc.contains(w));
        let has_fear = fear_cues.iter().any(|w| lc.contains(w));
        let has_anger = anger_cues.iter().any(|w| lc.contains(w));
        let has_hurt = hurt_cues.iter().any(|w| lc.contains(w));
        let has_comfort = comfort_cues.iter().any(|w| lc.contains(w));
        let has_joy = joy_cues.iter().any(|w| lc.contains(w));

        let attached = self.detect_attachment_in_text(&lc);
        let mut trigger = "neutral".to_string();

        // Check if user is creating/nurturing a warm attachment ("у меня есть собака...", "мой пёс...")
        if !has_loss && (lc.contains("у меня есть") || lc.contains("мой пес") || lc.contains("моя собака") || lc.contains("мой кот")) {
            if let Some((name, _, _)) = &attached {
                self.add_or_strengthen_bond(name, name, "близкое существо", 0.92, Some(text));
            }
        }

        if has_loss {
            let (subj, bond, mem) = attached.unwrap_or_else(|| {
                ("близкое существо".into(), 0.85, Some("В голове всплывают тёплые моменты, которые больше не повторятся.".into()))
            });
            // Mark entity as lost in AttachmentStore
            if let Some(ent) = self.attachments.get_mut(&subj.to_lowercase()) {
                ent.alive = false;
            }
            let intensity = (0.65 + 0.35 * bond).clamp(0.65, 1.0);
            self.chem.cortisol = (self.chem.cortisol + 0.88 * intensity).min(1.0);
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.80 * intensity).min(1.0);
            self.chem.dopamine = (self.chem.dopamine - 0.45 * intensity).max(0.04);
            self.chem.serotonin = (self.chem.serotonin - 0.40 * intensity).max(0.08);
            self.chem.oxytocin = (self.chem.oxytocin - 0.15).max(0.10);
            self.grief_load = (self.grief_load + 0.96 * intensity).min(1.0);
            self.shock_load = (self.shock_load + 0.92 * intensity).min(1.0);
            self.joy_load = 0.0;
            self.active_loss_subject = Some(subj.clone());
            self.active_intrusive_memory = mem;
            self.turns_since_trauma = 0;
            trigger = format!("acute_loss:{subj}");
        } else if has_comfort {
            // Comforting & empathy genuinely soothe cortisol/noradrenaline and raise oxytocin/endorphin!
            self.chem.oxytocin = (self.chem.oxytocin + 0.18).min(0.85);
            self.chem.endorphin = (self.chem.endorphin + 0.28).min(1.0);
            self.chem.serotonin = (self.chem.serotonin + 0.18).min(0.95);
            self.chem.cortisol = (self.chem.cortisol - 0.14).max(0.10);
            self.chem.noradrenaline = (self.chem.noradrenaline - 0.18).max(0.12);
            self.shock_load *= 0.45;
            self.grief_load *= 0.82;
            self.anger_load *= 0.35;
            self.fear_load *= 0.45;
            trigger = "comfort_support".to_string();
        } else if has_fear {
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.65).min(1.0);
            self.chem.cortisol = (self.chem.cortisol + 0.48).min(1.0);
            self.chem.serotonin = (self.chem.serotonin - 0.22).max(0.12);
            self.fear_load = (self.fear_load + 0.85).min(1.0);
            self.shock_load = (self.shock_load + 0.45).min(1.0);
            trigger = "threat_fear".to_string();
        } else if has_hurt {
            self.chem.cortisol = (self.chem.cortisol + 0.45).min(1.0);
            self.chem.dopamine = (self.chem.dopamine - 0.25).max(0.08);
            self.chem.serotonin = (self.chem.serotonin - 0.22).max(0.12);
            self.grief_load = (self.grief_load + 0.62).min(1.0);
            trigger = "emotional_hurt".to_string();
        } else if has_anger {
            self.chem.noradrenaline = (self.chem.noradrenaline + 0.52).min(1.0);
            self.chem.cortisol = (self.chem.cortisol + 0.32).min(1.0);
            self.chem.serotonin = (self.chem.serotonin - 0.18).max(0.15);
            self.anger_load = (self.anger_load + 0.78).min(1.0);
            trigger = "anger_friction".to_string();
        } else if has_joy {
            // Note: if in deep fresh grief (turns_since_trauma <= 2), joy cannot instantaneously erase pain!
            let dampen = if self.grief_load > 0.55 { 0.30 } else { 1.0 };
            self.chem.dopamine = (self.chem.dopamine + 0.32 * dampen).min(0.98);
            self.chem.oxytocin = (self.chem.oxytocin + 0.22 * dampen).min(0.98);
            self.chem.serotonin = (self.chem.serotonin + 0.18 * dampen).min(0.95);
            self.chem.cortisol = (self.chem.cortisol - 0.15 * dampen).max(0.06);
            self.joy_load = (self.joy_load + 0.72 * dampen).min(1.0);
            trigger = "joy_warmth".to_string();
        }

        // Clear intrusive trauma focus once grief has genuinely subsided
        if self.grief_load < 0.22 {
            self.active_loss_subject = None;
            self.active_intrusive_memory = None;
        }

        self.recompute_symptoms();

        SomaticEventReport {
            trigger,
            lost_entity: self.active_loss_subject.clone(),
            intrusive_memory: if self.symptoms.cognitive_fog > 0.40 || self.grief_load > 0.45 {
                self.active_intrusive_memory.clone()
            } else {
                None
            },
            emotion: self.dominant,
            symptoms: self.symptoms.clone(),
        }
    }

    pub fn recompute_symptoms(&mut self) {
        let c = &self.chem;
        // 1. Cognitive fog ("в голове туман"): cortisol + shock + noradrenaline overload - serotonin grounding
        self.symptoms.cognitive_fog = (
            0.48 * c.cortisol
            + 0.30 * self.shock_load
            + 0.22 * c.noradrenaline
            + 0.22 * self.symptoms.exhaustion
            - 0.24 * c.serotonin
        )
        .clamp(0.0, 1.0);

        // 2. Motor freeze ("руки коченеют"): acute shock + cortisol + fear/grief - dopamine vitality
        self.symptoms.motor_freeze = (
            0.46 * self.shock_load
            + 0.38 * c.cortisol
            + 0.28 * self.fear_load
            + 0.20 * self.grief_load
            - 0.28 * c.dopamine
        )
        .clamp(0.0, 1.0);

        // 3. Autonomic tear release ("слёзы идут"): overflows when grief + cortisol cross threshold
        let raw_tears = (0.72 * self.grief_load + 0.42 * c.cortisol - 0.34).max(0.0);
        self.symptoms.tears_release = (raw_tears * 1.35).clamp(0.0, 1.0);

        // 4. Autonomic heart rate (58..168 bpm) with real Respiratory Sinus Arrhythmia (HRV) when running live!
        let base_hr = 64.0 + 58.0 * c.noradrenaline + 34.0 * c.cortisol + 14.0 * self.joy_load
            - 5.0 * (c.endorphin - 0.25).max(0.0)
            - 4.0 * (c.oxytocin - 0.45).max(0.0);
        let rsa_wave = if self.uptime_secs > 0.0 {
            // Healthy calm HRV is ~3.2 bpm; acute freeze/stress dampens vagal RSA just like in humans!
            let rsa_amp = (3.3 - 1.8 * self.symptoms.motor_freeze).clamp(1.2, 3.5);
            rsa_amp * self.breath_phase.sin() + 0.85 * ((self.uptime_secs * 0.43) as f32).cos()
        } else {
            0.0
        };
        self.symptoms.heart_rate_bpm = (base_hr + rsa_wave).clamp(58.0, 168.0);
        self.symptoms.chest_tightness =
            (0.55 * self.grief_load + 0.35 * c.cortisol + 0.25 * self.fear_load - 0.15 * c.endorphin).clamp(0.0, 1.0);
        self.symptoms.warmth =
            (0.55 * c.oxytocin + 0.30 * c.serotonin + 0.25 * c.endorphin - 0.35 * c.cortisol).clamp(0.0, 1.0);

        // 5. Dominant felt state
        self.dominant = if self.shock_load > 0.68 && self.grief_load > 0.65 {
            EmotionLabel::Grief
        } else if self.shock_load > 0.65 {
            EmotionLabel::Shock
        } else if self.grief_load > 0.48 && self.symptoms.motor_freeze > 0.55 {
            EmotionLabel::Numbness
        } else if self.grief_load > 0.38 {
            EmotionLabel::Grief
        } else if self.fear_load > 0.50 {
            EmotionLabel::Fear
        } else if self.anger_load > 0.48 {
            EmotionLabel::Anger
        } else if self.symptoms.exhaustion > 0.68 {
            EmotionLabel::Exhaustion
        } else if self.chem.endorphin > 0.52 && self.turns_since_trauma <= 5 && self.grief_load <= 0.38 {
            EmotionLabel::Relief
        } else if self.fear_load > 0.28 || self.chem.cortisol > 0.42 {
            EmotionLabel::Anxiety
        } else if self.joy_load > 0.52 && self.chem.dopamine > 0.72 {
            EmotionLabel::Inspiration
        } else if self.joy_load > 0.45 {
            EmotionLabel::Joy
        } else if self.boredom_load > 0.55 && self.chem.dopamine < 0.62 {
            EmotionLabel::Boredom
        } else if self.loneliness_load > 0.50 && self.grief_load < 0.35 {
            EmotionLabel::Loneliness
        } else if self.melatonin_level > 0.74 && self.chem.noradrenaline < 0.35 && self.uptime_secs > 10.0 {
            EmotionLabel::Drowsiness
        } else if self.last_neural_entropy > 1.25 && self.chem.cortisol < 0.38 && self.uptime_secs > 10.0 {
            EmotionLabel::Doubt
        } else if self.chem.dopamine > 0.68 && self.boredom_load < 0.45 && self.grief_load < 0.25 && self.chem.cortisol < 0.35 {
            EmotionLabel::Curiosity
        } else if self.chem.oxytocin > 0.66 && self.symptoms.warmth > 0.60 {
            EmotionLabel::Tenderness
        } else if self.symptoms.warmth > 0.62 {
            EmotionLabel::Warmth
        } else if self.uptime_secs > 15.0 && !self.current_thought.is_empty() && self.chem.dopamine > 0.54 {
            EmotionLabel::Contemplation
        } else {
            EmotionLabel::Calm
        };
    }

    /// Deep sleep recovery: consolidates acute pain into calm long-term memory, clears cortisol & fog.
    pub fn apply_sleep_recovery(&mut self) {
        self.chem.cortisol = (self.chem.cortisol * 0.25).max(0.10);
        self.chem.noradrenaline = (self.chem.noradrenaline * 0.25).max(0.12);
        self.chem.serotonin = (self.chem.serotonin + 0.25).min(0.62);
        self.chem.dopamine = (self.chem.dopamine + 0.25).min(0.55);
        self.chem.endorphin = 0.26;
        self.chem.oxytocin = 0.46;
        self.grief_load *= 0.25;
        self.shock_load = 0.0;
        self.fear_load *= 0.20;
        self.anger_load *= 0.15;
        self.symptoms.exhaustion *= 0.15;
        self.recompute_symptoms();
    }

    /// Project embodied neurochemistry to the 6D vector used by EndocrineCore + FiLM6D inside DualWeightLM.
    pub fn to_emotion_6d(&self) -> [f32; 6] {
        [
            (self.chem.dopamine * 0.9 - self.grief_load * 0.6).clamp(0.0, 1.0),    // curiosity
            (self.chem.cortisol * 0.7 + self.symptoms.motor_freeze * 0.4).clamp(0.0, 1.0), // caution
            (self.shock_load * 0.7 + self.joy_load * 0.3).clamp(0.0, 1.0),         // novelty
            (self.chem.cortisol * 0.6 + self.fear_load * 0.5 + self.grief_load * 0.4).clamp(0.0, 1.0), // threat
            (self.chem.serotonin * 0.7 + self.chem.dopamine * 0.3 - self.symptoms.cognitive_fog * 0.5).clamp(0.0, 1.0), // confidence
            (self.chem.noradrenaline * 0.8 + self.symptoms.tears_release * 0.3).clamp(0.0, 1.0), // arousal
        ]
    }

    /// Compact interoceptive tag fed directly to DualWeightLM prompt when emotion is active (non-neutral).
    pub fn interoception_tag(&self) -> Option<String> {
        let active = self.dominant != EmotionLabel::Calm
            || self.symptoms.cognitive_fog > 0.28
            || self.symptoms.motor_freeze > 0.25
            || self.symptoms.tears_release > 0.15
            || self.grief_load > 0.22;
        if !active {
            return None;
        }
        let lvl = |v: f32| -> &'static str {
            if v >= 0.65 { "сильный" } else if v >= 0.30 { "средний" } else if v >= 0.12 { "слабый" } else { "нет" }
        };
        let mut s = format!(
            "эмоция={} | туман={} | оцепенение={} | слезы={}",
            self.dominant.as_ru(),
            lvl(self.symptoms.cognitive_fog),
            lvl(self.symptoms.motor_freeze),
            lvl(self.symptoms.tears_release),
        );
        if let Some(loss) = &self.active_loss_subject {
            s.push_str(&format!(" | утрата={loss}"));
        }
        if let Some(mem) = &self.active_intrusive_memory {
            if self.symptoms.cognitive_fog > 0.35 || self.grief_load > 0.35 {
                s.push_str(&format!("\nВсплывает в памяти: {mem}"));
            }
        }
        Some(s)
    }

    /// One-line live somatic telemetry shown in CLI.
    pub fn status_line(&self) -> String {
        format!(
            "[тело: {} | пульс {:.0} | туман {:.0}% | оцепенение {:.0}% | слезы {:.0}% | кортизол {:.2}]",
            self.dominant.as_ru().to_uppercase(),
            self.symptoms.heart_rate_bpm,
            self.symptoms.cognitive_fog * 100.0,
            self.symptoms.motor_freeze * 100.0,
            self.symptoms.tears_release * 100.0,
            self.chem.cortisol,
        )
    }

    /// Detailed physiological & attachment panel for `/body`.
    pub fn detailed_panel(&self) -> String {
        let mut out = format!(
            "=== Соматическое состояние агента ===\n\
             Доминанта: {}\n\
             Нейрохимия: дофамин={:.2} | серотонин={:.2} | кортизол={:.2} | норадреналин={:.2} | окситоцин={:.2} | эндорфин={:.2}\n\
             Симптомы:   туман={:.0}% | оцепенение рук={:.0}% | слёзы={:.0}% | ком в груди={:.0}% | тепло={:.0}% | усталость={:.0}% | пульс={:.0} уд/мин\n\
             Привязанности:",
            self.dominant.as_ru(),
            self.chem.dopamine, self.chem.serotonin, self.chem.cortisol,
            self.chem.noradrenaline, self.chem.oxytocin, self.chem.endorphin,
            self.symptoms.cognitive_fog * 100.0,
            self.symptoms.motor_freeze * 100.0,
            self.symptoms.tears_release * 100.0,
            self.symptoms.chest_tightness * 100.0,
            self.symptoms.warmth * 100.0,
            self.symptoms.exhaustion * 100.0,
            self.symptoms.heart_rate_bpm,
        );
        for ent in self.attachments.values() {
            let st = if ent.alive { "рядом" } else { "УТРАТА" };
            out.push_str(&format!("\n  - {} ({}, связь={:.0}%, статус={})", ent.display_name, ent.kind, ent.bond * 100.0, st));
        }
        out
    }

    /// Real token streaming delay (ms) induced by motor freeze & grief pauses.
    pub fn token_delay_ms(&self, piece: &str) -> u64 {
        if self.symptoms.motor_freeze < 0.25 && self.symptoms.cognitive_fog < 0.30 {
            return 0;
        }
        let base_ms = (self.symptoms.motor_freeze * 85.0 + self.symptoms.cognitive_fog * 35.0) as u64;
        if piece.contains("...") || piece.contains('…') {
            base_ms * 3 + 120
        } else if piece.contains('.') || piece.contains(',') || piece.contains('—') {
            base_ms * 2 + 45
        } else {
            base_ms
        }
    }

    /// Creative impulse: fueled by curiosity/dopamine OR sublimated grief/anger/fear (catharsis).
    pub fn creative_drive(&self) -> f32 {
        let play_drive = 0.6 * self.chem.dopamine + 0.4 * self.joy_load;
        let catharsis_drive = 0.55 * self.grief_load + 0.45 * self.anger_load + 0.35 * self.fear_load;
        let freeze_damp = if self.symptoms.motor_freeze > 0.88 { 0.4 } else { 1.0 };
        (play_drive.max(catharsis_drive) * freeze_damp).clamp(0.15, 1.0)
    }

    /// "Эврика!" feedback when ImaginationEngine invents something genuinely novel & coherent.
    /// Returns the actual dopamine delta applied.
    pub fn apply_eureka(&mut self, novelty: f32) -> f32 {
        let nov = novelty.clamp(0.0, 1.0);
        let d_dopa = 0.16 * nov + 0.04;
        let before = self.chem.dopamine;
        self.chem.dopamine = (self.chem.dopamine + d_dopa).min(0.98);
        self.chem.endorphin = (self.chem.endorphin + 0.12 * nov).min(0.96);
        // Creative expression gently relieves cortisol (catharsis!) without erasing real grief instantly
        self.chem.cortisol = (self.chem.cortisol - 0.07 * nov).max(0.08);
        self.recompute_symptoms();
        self.chem.dopamine - before
    }

    /// Motor paralysis gate: at extreme acute shock/freeze, complex tool execution is physically blocked.
    pub fn blocks_motor_tools(&self) -> bool {
        self.symptoms.motor_freeze >= 0.72
    }
}