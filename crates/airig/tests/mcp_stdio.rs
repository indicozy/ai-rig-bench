//! Spawns `airig mcp --demo --accept-disclaimer` and talks JSON-RPC 2.0 over stdio.
//! Uses the demo fixture and never probes, so no GPU or memory measurement runs.

use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::{Value, json};

fn call(lines: &[Value]) -> Vec<Value> {
    // The acceptance is written to a config dir under the target dir, not the user's ~/.config.
    let cfg = concat!(env!("CARGO_TARGET_TMPDIR"), "/mcp-config");
    std::fs::create_dir_all(cfg).expect("create test config dir");
    let mut child = Command::new(env!("CARGO_BIN_EXE_airig"))
        .args(["mcp", "--demo", "--accept-disclaimer"])
        .env("XDG_CONFIG_HOME", cfg)
        .env("HOME", cfg)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn airig mcp");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write request");
        }
    } // dropping stdin closes it, and the server exits after the last reply.
    let out = child.wait_with_output().expect("wait for airig mcp");
    assert!(
        out.status.success(),
        "airig mcp failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("stdout is UTF-8");
    stdout
        .lines()
        .map(|l| {
            serde_json::from_str::<Value>(l)
                .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {l}"))
        })
        .collect()
}

fn reply(msgs: &[Value], id: u64) -> &Value {
    let m = msgs
        .iter()
        .find(|m| m["id"] == json!(id))
        .unwrap_or_else(|| panic!("no reply for id {id} in {msgs:?}"));
    assert_eq!(m["jsonrpc"], "2.0", "reply {id} is not JSON-RPC 2.0");
    assert!(m.get("error").is_none(), "reply {id} is an error: {m}");
    &m["result"]
}

#[test]
fn stdio_initialize_list_and_call() {
    let msgs = call(&[
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "airig-test", "version": "0.0.0"}
        }}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "list_runnable",
            "arguments": {"filters": {"limit": 3}}
        }}),
    ]);

    let init = reply(&msgs, 1);
    assert!(
        init["capabilities"]["tools"].is_object(),
        "server must advertise tools: {init}"
    );

    let mut names: Vec<&str> = reply(&msgs, 2)["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "detect_hardware",
            "explain_entry",
            "list_runnable",
            "plan_install"
        ]
    );

    let call = reply(&msgs, 3);
    assert_ne!(call["isError"], json!(true), "list_runnable failed: {call}");
    let text = call["content"][0]["text"].as_str().expect("text content");
    let doc: Value = serde_json::from_str(text).expect("tool content is JSON");
    assert_eq!(doc["schema"], "airig-list/1");
    assert_eq!(doc["entries"].as_array().expect("entries array").len(), 3);
}
