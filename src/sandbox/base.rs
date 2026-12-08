//! Unified BaseTool and ToolResult contracts for the isolated sandbox.

use crate::model::tokenizer_fsm::ArgSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolMeta {
    pub security_violation: bool,
    pub threat_impulse: f32,
    pub knowledge_gap: bool,
    pub novelty_impulse: f32,
    pub verified_oracle: bool,
    pub untrusted: bool,
    pub verified_target: bool,
    pub timeout: bool,
    pub exit_code: Option<i32>,
    pub backend: Option<String>,
    pub schema_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub ok: bool,
    pub data: String,
    pub truncated: bool,
    pub reward_signal: f32,
    pub metadata: ToolMeta,
}

impl ToolResult {
    pub fn ok(data: impl Into<String>, reward_signal: f32) -> Self {
        Self {
            ok: true,
            data: data.into(),
            truncated: false,
            reward_signal,
            metadata: ToolMeta::default(),
        }
    }

    pub fn err(data: impl Into<String>, reward_signal: f32) -> Self {
        Self {
            ok: false,
            data: data.into(),
            truncated: false,
            reward_signal,
            metadata: ToolMeta::default(),
        }
    }

    pub fn security_violation(msg: impl Into<String>) -> Self {
        let mut meta = ToolMeta::default();
        meta.security_violation = true;
        meta.threat_impulse = 0.4;
        Self {
            ok: false,
            data: format!("SECURITY_VIOLATION: {}", msg.into()),
            truncated: false,
            reward_signal: -0.3,
            metadata: meta,
        }
    }
}

pub trait BaseTool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn arg_specs(&self) -> Vec<ArgSpec>;
    fn execute(&self, args: &Value) -> ToolResult;
}