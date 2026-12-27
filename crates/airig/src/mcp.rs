//! `airig mcp`: a read-only MCP server on stdio (tech-design 3.3 and 5.4).
//!
//! Four tools: `detect_hardware`, `list_runnable`, `explain_entry`, `plan_install`. None of them
//! runs anything, downloads anything or writes anything. The plan comes from the same builder the
//! TUI uses (`rig_tui::plan::build`). stdout carries only protocol messages; notes go to stderr.

use std::path::PathBuf;

use rig_tui::{ack, plan};
use rig_types::{LIST_SCHEMA, ListDocument, ListEntry, Mode, OutputKind, Rig};
use rmcp::{
    ErrorData as McpError, ServerHandler, ServiceExt, handler::server::wrapper::Parameters,
    model::*, tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

/// Entries returned by `list_runnable` when the caller gives no limit.
const DEFAULT_LIMIT: usize = 20;
/// Shown when the disclaimer has not been accepted.
const NOT_ACCEPTED: &str = "airig: the disclaimer is not accepted yet. Accept it once with \
`airig --accept-disclaimer`, or run `airig` in a terminal and accept it there. Or start the \
server with `airig mcp --accept-disclaimer`.";

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct DetectArgs {
    /// Measure RAM bandwidth (about 2 s). Default false: no measurement.
    #[serde(default)]
    pub probe: bool,
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct Filters {
    /// "prose", "json" or "code". The speed used by min_tps. Default "prose".
    #[serde(default)]
    pub output_kind: Option<String>,
    /// Keep only entries at or above this many tokens per second for output_kind.
    #[serde(default)]
    pub min_tps: Option<f32>,
    /// One of "one_gpu", "layer_split", "partial_offload", "cpu".
    #[serde(default)]
    pub mode: Option<String>,
    /// Keep only entries whose model, weights, cache and overhead fit in this many GB.
    #[serde(default)]
    pub max_vram_gb: Option<f32>,
    /// Case-insensitive text matched against model, quant, engine and hf_id.
    #[serde(default)]
    pub search: Option<String>,
    /// At most this many entries. Default 20.
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
pub struct ListArgs {
    #[serde(default)]
    pub filters: Filters,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
pub struct IdArgs {
    /// The entry id from list_runnable.
    pub id: String,
}

/// The MCP server. Cheap to clone; every tool call reads the rig and the catalog afresh.
#[derive(Clone)]
pub struct AirigMcp {
    demo: bool,
    pack: Option<PathBuf>,
    ack_path: Option<PathBuf>,
}

#[tool_router]
impl AirigMcp {
    fn gate(&self) -> Result<(), String> {
        match &self.ack_path {
            Some(p) if ack::is_current(p) => Ok(()),
            _ => Err(NOT_ACCEPTED.into()),
        }
    }

    /// The rig. Without `probe` the RAM bandwidth is not measured (`--no-probe` semantics).
    fn rig(&self, probe: bool) -> Rig {
        if self.demo {
            return rig_tui::demo_document().rig;
        }
        super::detect_rig(!probe, true)
    }

    /// The list for this machine. Never probes: the list tools stay fast and read-only.
    fn document(&self) -> Result<ListDocument, String> {
        if self.demo {
            return Ok(rig_tui::demo_document());
        }
        super::real_list(true, self.pack.as_deref(), false).map(|(doc, _)| doc)
    }

    fn respond(
        &self,
        f: impl FnOnce(&Self) -> Result<Value, String>,
    ) -> Result<CallToolResult, McpError> {
        match self.gate().and_then(|()| f(self)) {
            Ok(v) => Ok(CallToolResult::success(vec![ContentBlock::json(v)?])),
            Err(msg) => Ok(CallToolResult::error(vec![ContentBlock::text(msg)])),
        }
    }

    fn list(&self, f: &Filters) -> Result<Value, String> {
        let doc = self.document()?;
        let kind = parse_kind(f.output_kind.as_deref())?;
        let mode = f.mode.as_deref().map(parse_mode).transpose()?;
        let search = f.search.as_ref().map(|s| s.to_lowercase());
        let limit = f.limit.unwrap_or(DEFAULT_LIMIT);
        let mut entries = Vec::new();
        let ids = plan::entry_ids(&doc);
        for (e, id) in doc.entries.iter().zip(&ids) {
            if entries.len() >= limit {
                break;
            }
            if mode.as_ref().is_some_and(|m| e.mode != *m) {
                continue;
            }
            if let Some(min) = f.min_tps {
                match e.speed.get(kind).tok_s {
                    Some(t) if t >= min => {}
                    _ => continue,
                }
            }
            if f.max_vram_gb.is_some_and(|max| vram_gb(e) > max) {
                continue;
            }
            if let Some(s) = &search {
                let hit = [&e.model, &e.quant, &e.engine, &e.hf_id]
                    .iter()
                    .any(|x| x.to_lowercase().contains(s));
                if !hit {
                    continue;
                }
            }
            entries.push(entry_json(e, id)?);
        }
        Ok(json!({ "schema": LIST_SCHEMA, "output_kind": kind_name(kind), "entries": entries }))
    }

    fn explain(&self, id: &str) -> Result<Value, String> {
        let doc = self.document()?;
        let e = find(&doc, id)?;
        Ok(json!({
            "id": plan::id_of(&doc, e),
            "model": e.model,
            "quant": e.quant,
            "engine": e.engine,
            "mode": e.mode.label(),
            "mode_reason": e.why,
            "context": e.context,
            "vram": e.vram,
            "vram_per_gpu": e.vram_per_gpu,
            "speed": e.speed,
            "basis": e.basis,
            "sources": e.sources,
            "alternatives": e.alternatives,
            "other_engines_4bit": e.engines,
        }))
    }

    fn plan_doc(&self, id: &str) -> Result<Value, String> {
        let doc = self.document()?;
        let e = find(&doc, id)?;
        let p = plan::build(&doc, e)?;
        Ok(plan::plan_json(&p, &plan::id_of(&doc, e)))
    }

    #[tool(
        description = "Detect this machine: GPUs, CPU, RAM, OS, driver and installed engines. \
                       RAM bandwidth is measured only when probe is true.",
        annotations(read_only_hint = true)
    )]
    fn detect_hardware(
        &self,
        Parameters(args): Parameters<DetectArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.respond(|s| serde_json::to_value(s.rig(args.probe)).map_err(|e| e.to_string()))
    }

    #[tool(
        description = "List the models this rig can run, best first (schema airig-list/1). \
                       Each entry has an id for explain_entry and plan_install.",
        annotations(read_only_hint = true)
    )]
    fn list_runnable(
        &self,
        Parameters(args): Parameters<ListArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.respond(|s| s.list(&args.filters))
    }

    #[tool(
        description = "Explain one entry: why this mode, the VRAM breakdown, the speed basis, \
                       tier and interval, the sources and the alternatives.",
        annotations(read_only_hint = true)
    )]
    fn explain_entry(
        &self,
        Parameters(args): Parameters<IdArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.respond(|s| s.explain(&args.id))
    }

    #[tool(
        description = "The install plan for one entry (schema airig-plan/1): steps with exact \
                       commands, URLs, sizes and sha256 or 'not pinned yet'. Plan only: nothing \
                       is executed.",
        annotations(read_only_hint = true)
    )]
    fn plan_install(
        &self,
        Parameters(args): Parameters<IdArgs>,
    ) -> Result<CallToolResult, McpError> {
        self.respond(|s| s.plan_doc(&args.id))
    }
}

impl AirigMcp {
    fn new(demo: bool, pack: Option<PathBuf>, ack_path: Option<PathBuf>) -> Self {
        Self {
            demo,
            pack,
            ack_path,
        }
    }
}

#[tool_handler]
impl ServerHandler for AirigMcp {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::from_build_env())
            .with_instructions(
                "airig: read-only tools about this machine and the models it can run. \
                 Nothing is installed or downloaded by these tools.",
            )
    }
}

/// Runs the MCP server on stdin and stdout until the client closes stdin.
pub fn run(demo: bool, pack: Option<PathBuf>, allow_install: bool) -> Result<(), String> {
    if allow_install {
        return Err(
            "--allow-install is not available yet: this version has no execute tool".into(),
        );
    }
    let server = AirigMcp::new(demo, pack, ack::default_ack_path());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    rt.block_on(async {
        let service = server
            .serve(rmcp::transport::stdio())
            .await
            .map_err(|e| e.to_string())?;
        service.waiting().await.map_err(|e| e.to_string())?;
        Ok(())
    })
}

fn find<'a>(doc: &'a ListDocument, id: &str) -> Result<&'a ListEntry, String> {
    doc.entries
        .iter()
        .zip(plan::entry_ids(doc))
        .find(|(_, x)| *x == id)
        .map(|(e, _)| e)
        .ok_or_else(|| format!("no entry with id {id}: call list_runnable for the ids"))
}

fn parse_kind(s: Option<&str>) -> Result<OutputKind, String> {
    match s.unwrap_or("prose") {
        "prose" => Ok(OutputKind::Prose),
        "json" => Ok(OutputKind::Json),
        "code" => Ok(OutputKind::Code),
        other => Err(format!(
            "unknown output_kind {other}: use prose, json or code"
        )),
    }
}

fn kind_name(k: OutputKind) -> &'static str {
    match k {
        OutputKind::Prose => "prose",
        OutputKind::Json => "json",
        OutputKind::Code => "code",
    }
}

fn parse_mode(s: &str) -> Result<Mode, String> {
    Mode::ALL
        .into_iter()
        .find(|m| m.label() == s)
        .ok_or_else(|| {
            format!("unknown mode {s}: use one_gpu, layer_split, partial_offload or cpu")
        })
}

/// Weights, cache and overhead in GB, as the list counts them.
fn vram_gb(e: &ListEntry) -> f32 {
    (e.vram.weights_mb + e.vram.kv_mb + e.vram.overhead_mb) as f32 / 1024.0
}

/// One list entry as JSON, with its `id` added.
fn entry_json(e: &ListEntry, id: &str) -> Result<Value, String> {
    let mut v = serde_json::to_value(e).map_err(|x| x.to_string())?;
    if let Value::Object(m) = &mut v {
        m.insert("id".into(), json!(id));
    }
    Ok(v)
}
