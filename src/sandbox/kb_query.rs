//! KBQuery tool: direct native zero-IPC query (and verified ingest) against RustBrain via BrainBridge.

use crate::memory::brain_bridge::BrainBridge;
use crate::model::tokenizer_fsm::ArgSpec;
use crate::sandbox::base::{BaseTool, ToolMeta, ToolResult};
use serde_json::Value;
use std::sync::{Arc, Mutex};

pub struct KBQueryTool {
    pub brain: Arc<Mutex<BrainBridge>>,
    pub min_hit_score: f32,
}

impl KBQueryTool {
    pub fn new(brain: Arc<Mutex<BrainBridge>>, min_hit_score: f32) -> Self {
        Self { brain, min_hit_score }
    }

    pub fn ingest_verified_fact(&self, doc_id: &str, text: &str, verified: bool) -> ToolResult {
        if !verified {
            return ToolResult::err("Rejected unverified KB ingest (Invariant #4).", -0.2);
        }
        let Ok(mut b) = self.brain.lock() else {
            return ToolResult::err("Brain lock poisoned", -0.2);
        };
        let emb = b.ingest(doc_id, text);
        let mut r = ToolResult::ok(format!("Ingested verified fact '{doc_id}' (dim={}).", emb.len()), 0.3);
        r.metadata.verified_oracle = true;
        r
    }
}

impl BaseTool for KBQueryTool {
    fn name(&self) -> &str { "KBQuery" }
    fn description(&self) -> &str { "Query the native Rust spiking knowledge base for relevant facts." }
    fn arg_specs(&self) -> Vec<ArgSpec> {
        vec![
            ArgSpec { name: "query".into(), arg_type: "string".into() },
            ArgSpec { name: "top_k".into(), arg_type: "integer".into() },
        ]
    }
    fn execute(&self, args: &Value) -> ToolResult {
        let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("").trim();
        let top_k = args.get("top_k").and_then(|v| v.as_i64()).unwrap_or(4).clamp(1, 10) as usize;
        if query.is_empty() {
            let mut r = ToolResult::err("Empty KB query", -0.1);
            r.metadata.knowledge_gap = true;
            return r;
        }
        let hits = match self.brain.lock() {
            Ok(b) => b.query(query, top_k),
            Err(_) => return ToolResult::err("Brain lock poisoned", -0.2),
        };
        let top_score = hits.first().map(|h| h.score).unwrap_or(0.0);
        let knowledge_gap = hits.is_empty() || top_score < self.min_hit_score;
        if knowledge_gap {
            let mut msg = "No strong KB matches found (knowledge gap detected).".to_string();
            if !hits.is_empty() {
                msg.push_str("\nWeak candidates:");
                for h in &hits {
                    let snippet: String = h.text.chars().take(160).collect();
                    msg.push_str(&format!("\n- [{}] ({:.2}): {}", h.doc_id, h.score, snippet));
                }
            }
            let mut meta = ToolMeta::default();
            meta.knowledge_gap = true;
            meta.novelty_impulse = 0.45;
            return ToolResult { ok: true, data: msg, truncated: false, reward_signal: 0.0, metadata: meta };
        }
        let lines: Vec<String> = hits
            .iter()
            .map(|h| format!("[{}] (score={:.2}): {}", h.doc_id, h.score, h.text))
            .collect();
        let mut meta = ToolMeta::default();
        meta.knowledge_gap = false;
        meta.verified_oracle = true;
        ToolResult { ok: true, data: lines.join("\n"), truncated: false, reward_signal: 0.3, metadata: meta }
    }
}