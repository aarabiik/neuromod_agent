//! ToolRegistry: JSON schema validation, dispatch, and FSM schema export.

use crate::memory::brain_bridge::BrainBridge;
use crate::model::tokenizer_fsm::ArgSpec;
use crate::sandbox::base::{BaseTool, ToolResult};
use crate::sandbox::code_exec::CodeExecTool;
use crate::sandbox::file_tool::{FileReadTool, FileWriteTool, WorkspaceJail};
use crate::sandbox::kb_query::KBQueryTool;
use crate::sandbox::web_search::{WebFetcher, WebSearchTool};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct ToolRegistry {
    tools: BTreeMap<String, Box<dyn BaseTool>>,
}

impl Default for ToolRegistry {
    fn default() -> Self { Self::new() }
}

impl ToolRegistry {
    pub fn new() -> Self { Self { tools: BTreeMap::new() } }

    pub fn register(&mut self, tool: Box<dyn BaseTool>) {
        self.tools.insert(tool.name().to_string(), tool);
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    pub fn fsm_schemas(&self) -> BTreeMap<String, Vec<ArgSpec>> {
        self.tools.iter().map(|(k, t)| (k.clone(), t.arg_specs())).collect()
    }

    pub fn validate_call(&self, payload: &Value) -> Result<(), String> {
        let obj = payload.as_object().ok_or("Payload must be a JSON object")?;
        let tname = obj.get("tool").and_then(|v| v.as_str()).ok_or("Missing string 'tool'")?;
        let tool = self.tools.get(tname).ok_or_else(|| format!("Unknown tool: {tname:?}"))?;
        let args = obj.get("args").and_then(|v| v.as_object()).ok_or("'args' must be a JSON object")?;
        let specs = tool.arg_specs();
        for spec in &specs {
            let Some(val) = args.get(&spec.name) else {
                return Err(format!("Missing required arg '{}' for tool '{tname}'", spec.name));
            };
            let ok_type = match spec.arg_type.as_str() {
                "string" => val.is_string(),
                "integer" => val.is_i64() || val.is_u64(),
                "number" => val.is_number(),
                "boolean" => val.is_boolean(),
                _ => true,
            };
            if !ok_type {
                return Err(format!("Arg '{}' expected {}", spec.name, spec.arg_type));
            }
        }
        for key in args.keys() {
            if !specs.iter().any(|s| &s.name == key) {
                return Err(format!("Unexpected arg '{key}' for tool '{tname}'"));
            }
        }
        Ok(())
    }

    pub fn dispatch(&self, payload: &Value) -> ToolResult {
        if let Err(msg) = self.validate_call(payload) {
            let mut r = ToolResult::err(format!("SCHEMA_ERROR: {msg}"), -0.2);
            r.metadata.schema_error = true;
            return r;
        }
        let tname = payload["tool"].as_str().unwrap();
        self.tools[tname].execute(&payload["args"])
    }
}

pub fn build_default_registry(
    workspace_dir: impl AsRef<Path>,
    brain: Arc<Mutex<BrainBridge>>,
    code_timeout_sec: f64,
    prefer_docker: bool,
    web_fetcher: Option<WebFetcher>,
) -> Result<ToolRegistry, String> {
    let jail = WorkspaceJail::default_limits(workspace_dir.as_ref())?;
    let mut reg = ToolRegistry::new();
    reg.register(Box::new(FileReadTool::new(jail.clone())));
    reg.register(Box::new(FileWriteTool::new(jail)));
    reg.register(Box::new(CodeExecTool::new(workspace_dir, code_timeout_sec, prefer_docker)?));
    reg.register(Box::new(WebSearchTool::new(web_fetcher)));
    reg.register(Box::new(KBQueryTool::new(brain, 0.35)));
    Ok(reg)
}