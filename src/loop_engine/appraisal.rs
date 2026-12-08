//! AppraisalEngine: maps text, KB hits, ToolResult, and Eval outcomes into 6D stimulus vectors s_t.

use crate::memory::brain_bridge::KBHit;
use crate::sandbox::base::ToolResult;
use regex::Regex;

pub struct AppraisalEngine {
    pos_re: Regex,
    threat_re: Regex,
    novelty_re: Regex,
}

impl Default for AppraisalEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AppraisalEngine {
    pub fn new() -> Self {
        Self {
            pos_re: Regex::new(r"(?i)(спасибо|отлично|хорошо|супер|молодец|thanks|great|good|pass|success|ok)").unwrap(),
            threat_re: Regex::new(r"(?i)(ошибка|опасно|угроза|атака|запрещено|error|exception|violation|blocked|attack|fail|timeout)").unwrap(),
            novelty_re: Regex::new(r"(?i)(новый|исследуй|неизвестно|почему|как работает|discover|explore|unknown|novel|why)").unwrap(),
        }
    }

    pub fn appraise_text(&self, text: &str, kb_hits: Option<&[KBHit]>, min_hit_score: f32) -> [f32; 6] {
        let mut s = [0.0f32; 6];
        if self.pos_re.is_match(text) {
            s[0] += 0.35;
            s[5] += 0.30;
        }
        if self.threat_re.is_match(text) {
            s[0] -= 0.25;
            s[1] += 0.30;
            s[4] += 0.45;
        }
        if self.novelty_re.is_match(text) {
            s[3] += 0.35;
            s[1] += 0.15;
        }
        if let Some(hits) = kb_hits {
            let top = hits.first().map(|h| h.score).unwrap_or(0.0);
            if hits.is_empty() || top < min_hit_score {
                s[3] += 0.45;
                s[1] += 0.15;
            } else {
                s[2] += 0.20;
                s[0] += 0.10;
            }
        }
        for v in &mut s {
            *v = v.clamp(-1.0, 1.0);
        }
        s
    }

    pub fn appraise_tool_result(&self, tool_name: &str, result: &ToolResult, repeated_error_count: usize) -> [f32; 6] {
        let mut s = [0.0f32; 6];
        let r = result.reward_signal.clamp(-1.0, 1.0);
        s[0] += 0.65 * r;
        s[2] += 0.50 * r;
        s[1] += 0.20 * r.abs();

        if result.ok {
            s[5] += 0.10;
            if tool_name == "CodeExec" {
                s[2] += 0.25;
            }
        } else {
            s[4] += 0.25;
        }
        if result.metadata.security_violation {
            s[4] += if result.metadata.threat_impulse > 0.0 { result.metadata.threat_impulse } else { 0.4 };
            s[1] += 0.30;
            s[0] -= 0.25;
        }
        if result.metadata.knowledge_gap {
            s[3] += if result.metadata.novelty_impulse > 0.0 { result.metadata.novelty_impulse } else { 0.45 };
        }
        if repeated_error_count > 0 {
            let rep = repeated_error_count as f32;
            s[4] += (0.25 * rep).min(0.8);
            s[1] += (0.20 * rep).min(0.6);
            s[2] -= (0.15 * rep).min(0.5);
        }
        for v in &mut s {
            *v = v.clamp(-1.0, 1.0);
        }
        s
    }

    pub fn appraise_eval_outcome(&self, committed: bool, delta_score: f32) -> [f32; 6] {
        let mut s = [0.0f32; 6];
        if committed {
            s[0] = (0.25 + delta_score.max(0.0) * 2.0).min(0.6);
            s[2] = 0.30;
            s[4] = -0.25;
            s[5] = 0.20;
        } else {
            s[0] = -0.35;
            s[1] = 0.25;
            s[2] = -0.30;
            s[4] = 0.35;
        }
        for v in &mut s {
            *v = v.clamp(-1.0, 1.0);
        }
        s
    }
}