//! The Agent prompt (tech-design 5.4): a Markdown document built from the same plan as the
//! Install plan screen. Pure text; the TUI shows it and `c` would copy it.

use std::fmt::Write;

use rig_types::{ListDocument, ListEntry, Mode, OutputKind};

use crate::plan::{self, EngineState, Plan, Step};

/// Markdown prompt for a coding agent that should install `e` on the rig in `doc`.
pub fn agent_prompt(doc: &ListDocument, e: &ListEntry, plan: &Plan) -> String {
    let rig = &doc.rig;
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Install {} {} on this rig with airig\n",
        e.model, e.quant
    );
    let _ = writeln!(
        md,
        "Goal: run {} {} through {} on this machine, then report the measured speed. \
         Follow the steps below exactly. Or run `airig mcp` to let your agent ask directly.\n",
        e.model, e.quant, e.engine
    );

    md.push_str("## Rig\n\n");
    // Identical cards are grouped: "2 x NVIDIA GeForce RTX 5060 Ti (16 GB)".
    let mut groups: Vec<(String, u32, usize)> = Vec::new();
    for g in &rig.gpus {
        match groups.last_mut() {
            Some(last) if last.0 == g.name && last.1 == g.vram_mb => last.2 += 1,
            _ => groups.push((g.name.clone(), g.vram_mb, 1)),
        }
    }
    let gpus: Vec<String> = groups
        .iter()
        .map(|(name, mb, n)| format!("{n} x {name} ({} GB)", crate::ui::whole_gb(*mb)))
        .collect();
    let _ = writeln!(md, "- GPUs: {}", gpus.join(", "));
    let _ = writeln!(
        md,
        "- CPU: {} ({} cores, {} threads), RAM {:.0} GB",
        rig.cpu.name, rig.cpu.cores, rig.cpu.threads, rig.ram_gb
    );
    let _ = writeln!(md, "- OS: {}", rig.os);
    if let Some(driver) = &rig.driver {
        let _ = writeln!(md, "- Driver: {driver}");
    }
    let engine = match &plan.engine_state {
        EngineState::Installed { version: Some(v) } => format!("installed, version {v}"),
        EngineState::Installed { version: None } => "installed".to_string(),
        EngineState::Missing => "missing".to_string(),
    };
    let _ = writeln!(md, "- {} engine: {engine}", plan.engine);
    match plan.disk_free_gb {
        Some(free) => {
            let _ = writeln!(
                md,
                "- Disk: {:.1} GB needed, {:.1} GB free",
                plan.disk_needed_gb, free
            );
        }
        None => {
            let _ = writeln!(
                md,
                "- Disk: {:.1} GB needed, free space not measured",
                plan.disk_needed_gb
            );
        }
    }

    md.push_str("\n## Chosen configuration\n\n");
    let _ = writeln!(
        md,
        "- Model: {} {}, file {:.1} GB",
        e.model, e.quant, e.file_size_gb
    );
    let _ = writeln!(md, "- Engine: {}", e.engine);
    let _ = writeln!(md, "- Mode: {}", mode_words(e.mode));
    let _ = writeln!(md, "- Context: {} tokens", plan.context);
    let prose = e.speed.get(OutputKind::Prose);
    let expected = match prose.tok_s {
        Some(v) => format!("about {v:.0} tok/s prose ({} tier)", prose.tier.label()),
        None => format!("no measured speed yet ({} tier)", prose.tier.label()),
    };
    let _ = writeln!(md, "- Expected speed: {expected}");

    md.push_str("\n## Steps\n\n");
    for (i, step) in plan.steps.iter().enumerate() {
        let n = i + 1;
        match step {
            Step::Download {
                url,
                dest,
                size_gb,
                sha256,
                ..
            } => {
                let _ = writeln!(
                    md,
                    "{n}. Download the GGUF file ({size_gb:.1} GB) to `{dest}`:\n"
                );
                md.push_str("```sh\n");
                let shell_dest = dest.replacen("~", "$HOME", 1);
                let _ = writeln!(md, "mkdir -p \"$(dirname \"{shell_dest}\")\"");
                let _ = writeln!(md, "curl -fL -o \"{shell_dest}\" '{url}'");
                if sha256 == crate::plan::NOT_PINNED {
                    let _ = writeln!(md, "sha256sum \"{shell_dest}\"   # no pinned hash yet: record it");
                } else {
                    let _ = writeln!(md, "sha256sum \"{shell_dest}\"   # must print {sha256}");
                }
                md.push_str("```\n\n");
            }
            Step::WriteFile { path, content, .. } => {
                let _ = writeln!(md, "{n}. Write `{path}` with exactly this content:\n");
                md.push_str("```ini\n");
                for line in content {
                    let _ = writeln!(md, "{line}");
                }
                md.push_str("```\n\n");
            }
            Step::Run { argv } => {
                let _ = writeln!(md, "{n}. Run:\n\n```sh\n{}\n```\n", argv.join(" "));
            }
            Step::EnginePull { tag } => {
                let _ = writeln!(
                    md,
                    "{n}. Pull the model into Ollama:\n\n```sh\nollama pull {tag}\n```\n"
                );
            }
            Step::Extract { src, dest } => {
                let _ = writeln!(md, "{n}. Unpack `{src}` into `{dest}` (the installer checks every entry).\n");
            }
            Step::Health { url } => {
                let _ = writeln!(
                    md,
                    "{n}. Check that it answers:\n\n```sh\ncurl -fsS '{url}'\n```\n"
                );
            }
        }
    }
    md.push_str("## Checks\n\n");
    md.push_str(
        "- The sha256 of the file must match exactly. On a mismatch, stop and delete the file.\n",
    );
    md.push_str("- The health check must return a success status before you measure anything.\n");
    md.push_str("- Speed: keep one 20-second generation running and read the tok/s from the engine's own timing output in the service log (`journalctl --user -u <service>`).\n\n");

    md.push_str("## Rules\n\n");
    md.push_str("- Do not use sudo or any command that needs administrator rights. If one is needed, stop and show the user the vendor's instruction.\n");
    md.push_str("- Verify the sha256 of every download before you use it.\n");
    md.push_str("- Never pipe a download into a shell.\n");
    md.push_str("- Touch only `~/.local/share/airig/` and `~/.config/systemd/user/`, plus the Ollama model list when the engine is Ollama.\n");
    md.push_str("- Ask before running any command that is not listed here.\n\n");

    md.push_str("## Rollback\n\n");
    for item in &plan.uninstall {
        let _ = writeln!(md, "- Remove {item}.");
    }
    md.push_str("\n## Report back\n\n");
    md.push_str("- The measured tok/s for prose, and the model file name with its sha256.\n");
    md.push_str("- Any step that failed, with the exact error text.\n");

    md.push_str("\n## Plan for machines\n\n");
    md.push_str("The same plan as JSON (airig-plan/1), for machine reading.\n\n");
    let json = plan::plan_json(plan, &plan::id_of(doc, e));
    md.push_str("```json\n");
    md.push_str(&serde_json::to_string_pretty(&json).expect("plan JSON serialises"));
    md.push_str("\n```\n");
    md
}

pub(crate) fn mode_words(mode: Mode) -> &'static str {
    match mode {
        Mode::OneGpu => "one GPU",
        Mode::LayerSplit => "layer split across all GPUs",
        Mode::PartialOffload => "GPU plus RAM offload",
        Mode::Cpu => "CPU only",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_block_equals_plan_install_output() {
        let doc = crate::demo_document();
        let idx = (0..doc.entries.len())
            .find(|&i| plan::build(&doc, &doc.entries[i]).is_ok())
            .expect("a demo entry has a plan");
        let e = &doc.entries[idx];
        let p = plan::build(&doc, e).unwrap();
        let md = agent_prompt(&doc, e, &p);

        let open = "```json\n";
        let start = md.rfind(open).expect("prompt has a json block") + open.len();
        let body = md[start..].strip_suffix("```\n").expect("the json block ends the prompt");
        let parsed: serde_json::Value = serde_json::from_str(body).expect("block parses");

        // `plan_install` for this id is exactly `plan_json` with the same id.
        let id = plan::entry_ids(&doc)[idx].clone();
        assert_eq!(parsed["id"], id.as_str());
        assert_eq!(parsed, plan::plan_json(&p, &id));
    }
}
