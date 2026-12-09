//! Pure-Rust Experiential Amygdala & Free-Energy (`logprobs`) Readout.
//! Bridges the Cortex (`Qwen4`'s unscripted inner experience `<inner>...</inner>` + real token `logprobs`)
//! directly to hypothalamic neurochemistry WITHOUT hardcoded user-keyword `if`s and WITHOUT numeric rating surveys!
//!
//! Two genuine neural pathways:
//! 1. Active Inference / Free-Energy signal from real `Qwen4` token probabilities (`logprobs` + `top_logprobs`):
//!    - Surprisal S_t = -ln(p_t) & Shannon entropy H_t = -sum p_i ln(p_i) -> sympathetic arousal / noradrenaline.
//!    - Entropy collapse (H_start - H_end > 0) -> uncertainty resolution -> dopamine ("Aha!").
//! 2. High-dimensional (2048D) purified contrastive experiential subspace projecting the cortex's lived inner thought
//!    onto orthogonal affective manifolds (loss/irreversibility, warmth/joy, curiosity/discovery, alarm, friction, calm).

use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

const DIM: usize = 2048;

/// Real neural probability telemetry computed directly from `Qwen4` `logprobs` during a turn or background thought.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NeuralDynamics {
    pub mean_surprisal: f32,
    pub peak_surprisal: f32,
    pub mean_entropy: f32,
    /// Positive when uncertainty collapses across the thought (insight / resolution -> dopamine).
    pub entropy_drop: f32,
    pub n_tokens: usize,
}

#[derive(Debug, Default)]
pub struct LogprobAccumulator {
    surprisals: Vec<f32>,
    entropies: Vec<f32>,
}

impl LogprobAccumulator {
    pub fn push_token(&mut self, chosen_logprob: f64, top_logprobs: &[f64]) {
        if !chosen_logprob.is_finite() {
            return;
        }
        let surprisal = (-chosen_logprob).clamp(0.0, 12.0) as f32;
        self.surprisals.push(surprisal);

        let mut h = 0.0f64;
        let mut p_sum = 0.0f64;
        for &lp in top_logprobs {
            if lp.is_finite() {
                let p = lp.exp().clamp(1e-9, 1.0);
                p_sum += p;
                h -= p * p.ln();
            }
        }
        let tail = (1.0 - p_sum).clamp(0.0, 1.0);
        if tail > 1e-4 {
            let p_eff = (tail / 8.0).max(1e-9);
            h -= tail * p_eff.ln();
        }
        self.entropies.push((h as f32).clamp(0.0, 5.0));
    }

    pub fn finish(&self) -> NeuralDynamics {
        let n = self.surprisals.len();
        if n == 0 {
            return NeuralDynamics::default();
        }
        let mean_surprisal = self.surprisals.iter().sum::<f32>() / n as f32;
        let peak_surprisal = self.surprisals.iter().copied().fold(0.0f32, f32::max);
        let mean_entropy = self.entropies.iter().sum::<f32>() / self.entropies.len().max(1) as f32;

        let entropy_drop = if self.entropies.len() >= 8 {
            let mid = self.entropies.len() / 2;
            let first = self.entropies[..mid].iter().sum::<f32>() / mid as f32;
            let second = self.entropies[mid..].iter().sum::<f32>() / (self.entropies.len() - mid) as f32;
            (first - second).clamp(-2.0, 2.0)
        } else {
            0.0
        };

        NeuralDynamics {
            mean_surprisal,
            peak_surprisal,
            mean_entropy,
            entropy_drop,
            n_tokens: n,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AmygdalaReadout {
    pub loss_pain: f32,
    pub warmth_joy: f32,
    pub curiosity_drive: f32,
    pub alarm_threat: f32,
    pub friction_anger: f32,
    pub calm_grounding: f32,
    pub surprisal_drive: f32,
    pub entropy_load: f32,
    pub insight_drop: f32,
}

fn hash_bucket(tag: u8, s: &str) -> (usize, f32) {
    let mut h = DefaultHasher::new();
    tag.hash(&mut h);
    s.hash(&mut h);
    let v = h.finish();
    let idx = (v as usize) % DIM;
    let sign = if ((v >> 32) & 1) == 0 { 1.0 } else { -1.0 };
    (idx, sign)
}

/// High-dimensional 2048D signed-hash embedding of Russian experiential text (word stems + char 3/4-grams).
fn embed_text(text: &str) -> [f32; DIM] {
    let mut v = [0.0f32; DIM];
    let norm: String = text
        .to_lowercase()
        .replace('ё', "е")
        .chars()
        .map(|c| if c.is_alphabetic() || c.is_whitespace() { c } else { ' ' })
        .collect();

    for word in norm.split_whitespace() {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() < 3 {
            continue;
        }
        let stem_len = if chars.len() >= 7 {
            chars.len() - 2
        } else if chars.len() >= 5 {
            chars.len() - 1
        } else {
            chars.len()
        };
        let stem: String = chars[..stem_len].iter().collect();
        let (i, s) = hash_bucket(1, &stem);
        v[i] += 2.6 * s;

        let padded: Vec<char> = std::iter::once('^')
            .chain(chars.iter().copied())
            .chain(std::iter::once('$'))
            .collect();
        for n in [3usize, 4usize] {
            if padded.len() >= n {
                let w = if n == 4 { 1.1 } else { 0.7 };
                for win in padded.windows(n) {
                    let g: String = win.iter().collect();
                    let (idx, sign) = hash_bucket(n as u8, &g);
                    v[idx] += w * sign;
                }
            }
        }
    }

    let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if nrm > 1e-8 {
        for x in &mut v {
            *x /= nrm;
        }
    }
    v
}

fn centroid(samples: &[&str]) -> [f32; DIM] {
    let mut acc = [0.0f32; DIM];
    for s in samples {
        let e = embed_text(s);
        for i in 0..DIM {
            acc[i] += e[i];
        }
    }
    let nrm = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
    if nrm > 1e-8 {
        for x in &mut acc {
            *x /= nrm;
        }
    }
    acc
}

fn dot(a: &[f32; DIM], b: &[f32; DIM]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..DIM {
        s += a[i] * b[i];
    }
    s
}

pub struct ExperientialAmygdala {
    loss_axis: [f32; DIM],
    warmth_axis: [f32; DIM],
    curiosity_axis: [f32; DIM],
    alarm_axis: [f32; DIM],
    friction_axis: [f32; DIM],
    calm_axis: [f32; DIM],
}

impl Default for ExperientialAmygdala {
    fn default() -> Self {
        Self::new()
    }
}

impl ExperientialAmygdala {
    pub fn new() -> Self {
        // Purified experiential manifolds: ZERO neutral/positive words leaking into negative manifolds!
        let loss_samples = [
            "невосполнимая утрата пустота больно сжимается грудь больше никогда не вернётся",
            "тяжёлая потеря горечь слёзы ком в горле невозможно вернуть ушло навсегда",
            "глубокая скорбь необратимость оборвалось навсегда опустело и ноет от боли",
            "грустно одиноко тоска сдавливает сердце тяжело дышать от утраты",
            "потерял близкого необратимо исчезло пустота внутри пронзительная боль и печаль",
            "оплакиваю ушедшее навсегда нигде больше не будет тяжело невыносимо горько",
            "слёзы подступают от потери пусто и больно не могу смириться с утратой",
            "трагическая утрата горе скорбь разбитое сердце тяжёлая безысходная печаль",
        ];
        let warmth_samples = [
            "забавно смешно весело улыбаюсь легко и тепло на душе приятно поддержать",
            "радостно светло напряжение отпустило стало легче дышать хорошее настроение",
            "искренняя благодарность нежность уютное тепло близость доверие и улыбка",
            "смеюсь про себя забавная история живой тёплый контакт радость и облегчение",
            "отлегло от сердца стало спокойнее теплее приятно делиться радостью и смехом",
            "весёлый живой момент улыбка и лёгкость здорово пообщаться по-человечески",
            "гордость благодарность нежное тепло приятно видеть что стало лучше и светлее",
            "добрый смешной рассказ хочется поддержать расспросить и разделить улыбку",
        ];
        let curiosity_samples = [
            "увлекательная задача интересная идея внезапно сложилась красивая связь гипотеза",
            "любопытно разобраться в сути физики механизма формулы алгоритма проверить решение",
            "неожиданная догадка эврика вдохновение хочется исследовать глубже найти закономерность",
            "интересный инженерный вопрос азарт поиска нового пути и свежего взгляда",
            "в голове щёлкнуло решение задачи ясность открытие новой неожиданной структуры",
            "захватывающая научная загадка тянет покрутить концепцию и довести до идеала",
            "любопытство исследование эксперимент проверка кода и красивая архитектура",
            "свежая мысль зацепила интересно соединить разные понятия и понять как работает",
        ];
        let alarm_samples = [
            "резкая тревога паника опасность страшно потерять контроль ощущение угрозы",
            "нарастает страх беспокойство холодок паники угроза беды и катастрофы",
            "внутренняя тревога опасение страшно ошибиться ситуация опасная и критическая",
            "напряжение от угрозы сильный страх волнение тревожный сигнал опасности",
            "испуг настороженность предчувствие беды паническое сжатие и тревожность",
            "опасность риск провала тревожит пугает не даёт успокоиться",
        ];
        let friction_samples = [
            "злость раздражение обида несправедливо задело за живое закипает гнев протест",
            "раздражает фальшь обман манипуляция хочется резко возразить поставить границу",
            "досада негодование гнев обидно и противно от грубости и давления",
            "злюсь от несправедливости внутренний конфликт жёсткий отпор и возмущение",
            "горькая обида раздражённость недовольство резкость и гневный протест",
            "бесит лицемерие и наглость злость и острое раздражение внутри",
        ];
        let calm_samples = [
            "обычный спокойный разговор ровное состояние ничего не тревожит всё ровно",
            "спокойная тихая пауза размышляю о пространстве форме времени без суеты",
            "ровный рабочий настрой просто пишу чистый код или отвечаю по делу",
            "тихое равновесие обычное приветствие ясная голова спокойное присутствие",
            "нейтральная повседневная мысль спокойное наблюдение без всплесков и напряжения",
            "разбираю техническую просьбу шаг за шагом спокойно ровно и сосредоточенно",
        ];

        Self {
            loss_axis: centroid(&loss_samples),
            warmth_axis: centroid(&warmth_samples),
            curiosity_axis: centroid(&curiosity_samples),
            alarm_axis: centroid(&alarm_samples),
            friction_axis: centroid(&friction_samples),
            calm_axis: centroid(&calm_samples),
        }
    }

    /// Project the cortex's lived inner thought + real `Qwen4` `logprobs` onto hypothalamic drive signals.
    pub fn read_experience(&self, inner_thought: &str, dynamics: &NeuralDynamics) -> AmygdalaReadout {
        let e = embed_text(inner_thought);
        let c_loss = dot(&e, &self.loss_axis);
        let c_warm = dot(&e, &self.warmth_axis);
        let c_cur = dot(&e, &self.curiosity_axis);
        let c_alarm = dot(&e, &self.alarm_axis);
        let c_fric = dot(&e, &self.friction_axis);
        let c_calm = dot(&e, &self.calm_axis);

        // Strict noise-floor + contrastive baseline so unrelated/neutral Russian prose produces ZERO false alarms!
        let activate = |raw: f32, floor: f32, comp: f32, gain: f32| -> f32 {
            if raw < floor {
                return 0.0;
            }
            let excess = (raw - comp).max(0.0);
            (excess * gain).clamp(0.0, 1.0)
        };

        // Negative affective circuits must clearly exceed BOTH the noise floor AND calm/warmth competitors!
        let pos_guard = c_calm.max(c_warm).max(c_cur * 0.85).max(0.08);
        let loss_pain = activate(c_loss, 0.14, pos_guard + 0.03, 3.2);
        let alarm_threat = activate(c_alarm, 0.14, pos_guard + 0.03, 3.0);
        let friction_anger = activate(c_fric, 0.14, pos_guard + 0.03, 3.0);

        let neg_guard = c_loss.max(c_alarm).max(c_fric).max(0.08);
        let warmth_joy = activate(c_warm, 0.12, c_calm.max(neg_guard) * 0.85 + 0.015, 3.0);
        let curiosity_drive = activate(c_cur, 0.12, c_calm.max(neg_guard) * 0.80 + 0.015, 2.8);

        let calm_grounding = (c_calm * 2.5 - (loss_pain + alarm_threat + friction_anger) * 0.6).clamp(0.0, 1.0);

        // Active Inference / Free-Energy signals directly from Qwen4's real token probability distribution:
        // Only genuinely elevated predictive surprise (mean_surprisal > 1.25 or peak > 3.2) fires noradrenaline.
        let surprisal_drive = if dynamics.n_tokens > 0 {
            (((dynamics.mean_surprisal - 1.25).max(0.0) * 0.42)
                + ((dynamics.peak_surprisal - 3.2).max(0.0) * 0.12))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let entropy_load = if dynamics.n_tokens > 0 {
            ((dynamics.mean_entropy - 1.05).max(0.0) * 0.50).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let insight_drop = if dynamics.n_tokens >= 8 {
            (dynamics.entropy_drop.max(0.0) * 0.85).clamp(0.0, 1.0)
        } else {
            0.0
        };

        AmygdalaReadout {
            loss_pain,
            warmth_joy,
            curiosity_drive,
            alarm_threat,
            friction_anger,
            calm_grounding,
            surprisal_drive,
            entropy_load,
            insight_drop,
        }
    }
}