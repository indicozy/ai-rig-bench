//! Estimated adjustments: detected rig limits turned into named, visible corrections to an entry.
//! Range widening only lowers `interval.low` of the prose speed; `tok_s` never changes.

use rig_types::{Adjustment, Gpu, ListEntry, Mode, Rig, OTHER_INTEGRATED, OTHER_NEXT_TO_NVIDIA, OTHER_NO_MEMORY};

/// Range low end is multiplied by this when a limit is active (rules 1, 2 and 4).
pub const POWER_CAP_LOW: f32 = 0.85;
/// Dual-channel DDR when the channel count is unknown.
const DEFAULT_RAM_CHANNELS: f64 = 2.0;
/// Bytes per transfer on a 64-bit DDR channel.
const RAM_BYTES_PER_TRANSFER: f64 = 8.0;
const POWER_EVIDENCE: &str = "one card model, capped and clock-limited runs lost 8-18% decode, 33-39% prompt reading (docs/seed/2026-12-16-power-150w-vs-180w.md)";
const CPU_EVIDENCE: &str = "estimated: CPU clock limits lower the CPU share of offloaded layers; no runs on this rig behind the 15%";

/// RAM bandwidth in GB/s from the configured speed, channels and bytes per transfer. None when the
/// speed is unknown. A probed read rate (`rig.measured`) takes precedence in the caller.
pub fn ram_bandwidth_gbs(rig: &Rig) -> Option<f64> {
    let channels = rig.ram_channels.map_or(DEFAULT_RAM_CHANNELS, f64::from);
    rig.ram_speed_mts.map(|m| f64::from(m) * channels * RAM_BYTES_PER_TRANSFER / 1000.0)
}

/// Adds the estimated adjustments of `rig` to one entry. `used` names the GPUs the entry places
/// layers or weights on. Each range widening happens at most once per cause group.
pub fn adjust_entry(rig: &Rig, entry: &mut ListEntry, used: &[&str], mode: Mode) {
    let gpus: Vec<&Gpu> = rig.gpus.iter().filter(|g| used.contains(&g.name.as_str())).collect();
    let has_range = entry.speed.prose.interval.is_some();
    let mut out = Vec::new();

    // 1: GPU power limit below 95% of the factory limit (one adjustment, one widening).
    let mut gpu_widened = false;
    if let Some(g) = gpus.iter().find(|g| {
        g.power_limit_w > 0 && g.power_default_limit_w > 0
            && (g.power_limit_w as f32) < 0.95 * g.power_default_limit_w as f32
    }) {
        let applied = has_range;
        out.push(Adjustment {
            cause: format!("GPU power limit {} W of {} W on {}", g.power_limit_w, g.power_default_limit_w, g.name),
            effect: if applied { "range widened down 15%" } else { "no range shown, point estimate unchanged" }.to_string(),
            evidence: POWER_EVIDENCE.to_string(),
            applied,
        });
        gpu_widened = applied;
    }

    // 2: GPU clock limit active (same rule, not stacked with 1).
    if let Some(g) = gpus.iter().find(|g| !g.clock_limits.is_empty()) {
        let applied = has_range && !gpu_widened;
        out.push(Adjustment {
            cause: format!("GPU clock limit on {}: {}", g.name, g.clock_limits.join(", ")),
            effect: if gpu_widened {
                "included in the range widened above".to_string()
            } else if applied {
                "range widened down 15%".to_string()
            } else {
                "no range shown, point estimate unchanged".to_string()
            },
            evidence: POWER_EVIDENCE.to_string(),
            applied,
        });
        gpu_widened |= applied;
    }

    let offload = matches!(mode, Mode::PartialOffload | Mode::Cpu);
    let mut cpu_widened = false;

    // 3: RAM bandwidth from the speed formula (offload and CPU modes; a probe wins).
    if offload && rig.measured.is_none() {
        if let Some(bw) = ram_bandwidth_gbs(rig) {
            let modules = if rig.ram_modules.is_empty() { "modules unknown".to_string() } else { format!("{} module(s)", rig.ram_modules.len()) };
            let channels = rig.ram_channels.map_or("2 channels assumed".to_string(), |c| format!("{c} channel(s)"));
            out.push(Adjustment {
                cause: format!(
                    "RAM {} MT/s, {modules}, {channels}",
                    rig.ram_speed_mts.unwrap_or_default()
                ),
                effect: format!("RAM bandwidth ~{bw:.0} GB/s from speed x channels"),
                evidence: "estimated: speed x channels x 8 bytes per transfer; a probed read rate replaces it".to_string(),
                applied: true,
            });
        }
    }

    // 4: CPU turbo off or powersave governor (offload and CPU modes; never twice).
    if offload {
        let mut causes = Vec::new();
        if let Some(cs) = &rig.cpu_state {
            if cs.turbo == Some(false) {
                causes.push("CPU turbo off".to_string());
            }
            if cs.governor.as_deref() == Some("powersave") {
                causes.push("CPU governor powersave".to_string());
            }
        }
        if !causes.is_empty() {
            let applied = has_range;
            out.push(Adjustment {
                cause: causes.join(", "),
                effect: if applied { "range widened down 15%" } else { "no range shown, point estimate unchanged" }.to_string(),
                evidence: CPU_EVIDENCE.to_string(),
                applied,
            });
            cpu_widened = applied;
        }
    }

    // 5: PCIe link at x4 or narrower: slower load only.
    for g in &gpus {
        if let Some(w) = g.pcie_width_current.filter(|w| *w <= 4 && *w > 0) {
            out.push(Adjustment {
                cause: format!("PCIe x{w} link on {}", g.name),
                effect: "slower model load, same speed once loaded".to_string(),
                evidence: "link width read at detection time".to_string(),
                applied: false,
            });
        }
    }

    // Apply the widening once for everything that widened (1/2 and 4 are separate causes).
    if let Some(iv) = entry.speed.prose.interval.as_mut() {
        if gpu_widened {
            iv.low *= POWER_CAP_LOW;
        }
        if cpu_widened {
            iv.low *= POWER_CAP_LOW;
        }
    }
    entry.adjustments = out;
}

/// Rig-wide lines: limits in force and the memory clock, which no catalog reference covers yet.
pub fn rig_notes(rig: &Rig) -> Vec<String> {
    let mut parts = Vec::new();
    for g in &rig.gpus {
        if g.power_limit_w > 0 && g.power_default_limit_w > 0
            && (g.power_limit_w as f32) < 0.95 * g.power_default_limit_w as f32
        {
            let p = format!("GPU power {}/{} W", g.power_limit_w, g.power_default_limit_w);
            if !parts.contains(&p) {
                parts.push(p);
            }
        }
    }
    if let Some(cs) = &rig.cpu_state {
        if cs.turbo == Some(false) {
            parts.push("CPU turbo off".to_string());
        }
        if cs.governor.as_deref() == Some("powersave") {
            parts.push("CPU governor powersave".to_string());
        }
    }
    let mut notes = Vec::new();
    if !parts.is_empty() {
        let n = parts.len();
        notes.push(format!("{n} limit{} on this rig: {}", if n == 1 { "" } else { "s" }, parts.join(" · ")));
    }
    for g in &rig.gpus {
        if let Some(mhz) = g.clock_mem_max_mhz {
            let n = format!("{} memory clock max {mhz} MHz: no reference clock in the catalog yet, not used", g.name);
            if !notes.contains(&n) {
                notes.push(n);
            }
        }
    }
    amd_notes(rig, &mut notes);
    notes
}

/// Notes for AMD cards and for AMD cards that are listed but not used. None of them fires on a
/// rig without AMD fields.
fn amd_notes(rig: &Rig, notes: &mut Vec<String>) {
    let mut push = |n: String| {
        if !notes.contains(&n) {
            notes.push(n);
        }
    };
    for o in &rig.other_gpus {
        let n = match o.reason.as_str() {
            OTHER_INTEGRATED => {
                let mem = match (o.vram_mb, o.shared_mb) {
                    (Some(v), Some(s)) => format!(" ({:.1} GB reserved, {:.1} GB shared)", f64::from(v) / 1024.0, f64::from(s) / 1024.0),
                    _ => String::new(),
                };
                format!("built-in AMD graphics not supported yet: {}{mem}", o.name)
            }
            OTHER_NO_MEMORY => format!("{} found, but its memory size cannot be read: not used", o.name),
            OTHER_NEXT_TO_NVIDIA => format!("{} found: not used next to NVIDIA cards in this version", o.name),
            _ => continue,
        };
        push(n);
    }
    let amd: Vec<&Gpu> = rig.gpus.iter().filter(|g| g.vendor.as_deref() == Some("amd")).collect();
    if amd.is_empty() {
        return;
    }
    if !rig.vulkan_loader {
        push("libvulkan.so.1 not found: these speeds need the Vulkan loader and the Mesa Vulkan driver".to_string());
    }
    if amd.len() >= 2 && amd.iter().any(|g| g.name != amd[0].name || g.vram_mb != amd[0].vram_mb) {
        push("two different AMD cards: a one-card install may start on either; check with `llama-server --list-devices`".to_string());
    }
    for g in &amd {
        if g.name.starts_with("AMD Radeon (1002:") {
            push("unknown AMD card: speeds are not shown. Please send the output of `airig detect --raw`".to_string());
        }
    }
}
