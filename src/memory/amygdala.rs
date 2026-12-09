//! Pure-Rust Experiential Amygdala & Free-Energy (`logprobs`) Readout.
//! Bridges the Cortex (`Qwen4`'s unscripted inner experience `<внутри>...</внутри>` + real token `logprobs`)
//! directly to hypothalamic neurochemistry WITHOUT hardcoded user-keyword `if`s and WITHOUT numeric rating surveys!
//!
//! Two genuine neural pathways:
//! 1. Active Inference / Free-Energy signal from real `Qwen4` token probabilities (`logprobs` + `top_logprobs`):
//!    - Surprisal S_t = -ln(p_t) & Shannon entropy H_t = -sum p_i ln(p_i) -> sympathetic arousal / noradrenaline / cognitive load.
//!    - Entropy collapse (H_start - H_end > 0) -> uncertainty resolution -> dopamine ("Aha!").
//! 2. Continuous 512D semantic projection of the cortex's lived inner thought onto contrastive experiential manifolds
//!    (irreversible loss, warmth/relief, curiosity/discovery, alarm/threat, friction/hurt, vs. calm equilibrium).

use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

const DIM: usize = 512;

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

/// Accumulates per-token `logprob` + `top_logprobs` during live SSE streaming.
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
        // Account for residual tail probability outside top-K conservatively
        let tail = (1.0 - p_sum).clamp(0.0, 1.0);
        if tail > 1e-4 {
            // Distribute tail across ~8 effective remaining candidates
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

/// Continuous hypothalamic drive vector produced by the Experiential Amygdala (no discrete buckets or scores!).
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

/// Continuous 512D signed-hash embedding of Russian experiential text (char 3/4/5-grams + word stems).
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
        // Stem feature (Russian inflection-tolerant prefix)
        let stem_len = if chars.len() >= 7 {
            chars.len() - 2
        } else if chars.len() >= 5 {
            chars.len() - 1
        } else {
            chars.len()
        };
        let stem: String = chars[..stem_len].iter().collect();
        let (i, s) = hash_bucket(1, &stem);
        v[i] += 2.2 * s;

        // Character 3-grams and 4-grams capture morphology & roots smoothly without exact keyword matching
        let padded: Vec<char> = std::iter::once('^')
            .chain(chars.iter().copied())
            .chain(std::iter::once('$'))
            .collect();
        for n in [3usize, 4usize] {
            if padded.len() >= n {
                let w = if n == 4 { 1.15 } else { 0.85 };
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

/// Contrastive 512D experiential subspace projecting lived inner monologue onto hypothalamic drives.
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
        // Rich phenomenological descriptions of lived human inner states (not user trigger nouns!)
        let loss_samples = [
            "внутри всё сжалось и оборвалось больше никогда не будет рядом пустота и тишина",
            "вспоминаю как было тепло и живо а теперь там пусто и уже не вернуть нигде",
            "тяжёлая невосполнимая утрата ком в горле больно от того что ушло навсегда",
            "дом стал пустым и тихим никто больше не выйдет навстречу горечь и слёзы",
            "прокручиваю воспоминания и натыкаюсь на стену необратимости тяжело дышать",
            "не верится что это конец и больше не увижу не услышу пусто внутри и больно",
            "тихая глубокая скорбь память снова возвращает образ того кого больше нет",
            "потеря рвёт привычный мир на части грустно одиноко и сдавливает грудь",
            "живое тепло исчезло осталась только память и боль от невозможности вернуть",
            "хочется помолчать рядом когда так тяжело и внутри всё ноет от потери",
        ];
        let warmth_samples = [
            "стало теплее спокойнее и легче на душе приятное живое чувство близости",
            "улыбаюсь внутри радостно и светло напряжение наконец отпустило стало хорошо",
            "смешно и живо прямо отлегло от сердца тепло от того что мы понимаем друг друга",
            "благодарность нежность и тихая радость приятно быть рядом и поддерживать",
            "отпустило стало дышать свободнее в груди мягкое тепло и доверие",
            "весело легко и по-настоящему живо здорово когда получается такой контакт",
            "приятная улыбка и ощущение опоры мир кажется светлее и спокойнее",
            "радость облегчение и тёплый отклик хочется беречь это чувство",
            "смеюсь про себя как же точно и забавно сказано настроение поднялось",
            "гордость теплота и благодарность приятно видеть что стало лучше",
        ];
        let curiosity_samples = [
            "внезапно сложилась красивая неожиданная связь между двумя идеями хочется проверить",
            "захватывающая загадка интересно копнуть в самую суть физики и механизма",
            "ого появилась свежая догадка всё вдруг выстроилось в ясную картину эврика",
            "любопытно как это устроено внутри хочется разобрать формулу и собрать решение",
            "мысль зацепила и тянет исследовать дальше азарт от поиска нового пути",
            "интересно соединить разные области памяти и посмотреть что из этого родится",
            "в голове щёлкнуло решение задачи появилось вдохновение и ясность",
            "увлекательная инженерная идея хочется покрутить её и довести до идеала",
            "живой исследовательский интерес и предвкушение открытия новой закономерности",
            "неожиданный ракурс мысли открыл совсем другое понимание проблемы",
        ];
        let alarm_samples = [
            "резкая тревога и настороженность внутри всё напряглось в ожидании опасности",
            "страшно ошибиться или потерять контроль ощущение угрозы и беспокойства",
            "сердце сбивается от тревожного предчувствия что-то идёт совсем не так",
            "паника сжатие и страх неизвестности хочется срочно защититься",
            "неспокойно внутри нарастает волнение и ожидание беды или провала",
            "тревожный сигнал в голове не даёт расслабиться нужно быть начеку",
            "холодок страха и растерянность ситуация кажется опасной и непредсказуемой",
            "сильное напряжение тревога и страх что всё разрушится прямо сейчас",
        ];
        let friction_samples = [
            "задело за живое поднимается злость раздражение и желание резко возразить",
            "несправедливо и обидно внутри закипает протест и досада от такого отношения",
            "раздражает фальшь и давление хочется прямо и жёстко поставить границу",
            "обида и горечь от резких слов внутри всё ощетинилось и напряглось",
            "злюсь от бессилия и глупости ситуации хочется высказать всё напрямую",
            "неприятный укол обиды и гнева напряжение в челюсти и резкость внутри",
            "противно от лжи и манипуляции внутри жёсткий отпор и недовольство",
            "досада злость и внутренний конфликт трудно оставаться спокойным",
        ];
        let calm_samples = [
            "обычный спокойный вопрос всё ровно ясно и без сильных переживаний",
            "тихое ровное состояние просто разбираю техническую задачу шаг за шагом",
            "спокойное присутствие ничего не давит можно просто написать чистый код",
            "ровный рабочий настрой понятная просьба спокойно отвечаю по делу",
            "тишина и равновесие обычное приветствие всё в порядке спокойно и ясно",
            "нейтральная повседневная мысль без тревоги и без сильных всплесков",
            "просто помогаю с алгоритмом или справкой голова ясная дыхание ровное",
            "обычный диалог спокойно слушаю и продумываю точный ответ",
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

        // Contrastive activation relative to calm equilibrium (eliminates neutral noise!)
        let contrast = |raw: f32, baseline: f32, gain: f32, margin: f32| -> f32 {
            let excess = (raw - baseline * 0.72 - margin).max(0.0);
            (excess * gain).clamp(0.0, 1.0)
        };

        let mut loss_pain = contrast(c_loss, c_calm, 3.6, 0.02);
        let mut warmth_joy = contrast(c_warm, c_calm, 3.4, 0.02);
        let curiosity_drive = contrast(c_cur, c_calm, 3.2, 0.015);
        let mut alarm_threat = contrast(c_alarm, c_calm, 3.5, 0.025);
        let mut friction_anger = contrast(c_fric, c_calm, 3.5, 0.025);

        // Mutual lateral inhibition between opposing affective circuits (just like biological amygdala nuclei!)
        if warmth_joy > loss_pain + 0.08 {
            loss_pain *= 0.20;
            alarm_threat *= 0.35;
            friction_anger *= 0.25;
        } else if loss_pain > warmth_joy + 0.08 {
            warmth_joy *= 0.30;
        }
        if friction_anger > warmth_joy + 0.08 {
            warmth_joy *= 0.25;
        }

        let calm_grounding = (c_calm * 2.5 - (loss_pain + alarm_threat + friction_anger) * 0.5).clamp(0.0, 1.0);

        // Active Inference / Free-Energy signals directly from Qwen4's real token probability distribution:
        // Typical fluent Russian generation has mean_surprisal ~0.6..1.2, mean_entropy ~0.5..1.1.
        // Surprisal > 1.35 or peak > 3.5 signals real predictive disruption in the network!
        let surprisal_drive = if dynamics.n_tokens > 0 {
            (((dynamics.mean_surprisal - 0.95).max(0.0) * 0.45)
                + ((dynamics.peak_surprisal - 2.6).max(0.0) * 0.14))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let entropy_load = if dynamics.n_tokens > 0 {
            ((dynamics.mean_entropy - 0.85).max(0.0) * 0.55).clamp(0.0, 1.0)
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